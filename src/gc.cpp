#include "gc.hpp"

namespace litorch {

RcObject::RcObject() {
    GcRuntime::instance().on_alloc(this);
}

RcObject::~RcObject() {
    GcRuntime::instance().on_destroy(this);
}

void RcObject::release() {
    GcRuntime::instance().on_release(this);
}

GcRuntime& GcRuntime::instance() {
    static GcRuntime rt;
    return rt;
}

void GcRuntime::on_alloc(RcObject* obj) {
    (void)obj;
    ++stats_.total_allocs;
    ++stats_.live_objects;
    if (stats_.live_objects > stats_.peak_live_objects) {
        stats_.peak_live_objects = stats_.live_objects;
    }
}

void GcRuntime::on_destroy(RcObject* obj) {
    if (obj->buffered_) {
        remove_purple(obj);
    }
    ++stats_.total_frees;
    if (stats_.live_objects > 0) {
        --stats_.live_objects;
    }
}

void GcRuntime::add_purple(RcObject* obj) {
    if (obj->buffered_) return;
    obj->buffered_ = true;
    obj->purple_prev_ = purple_tail_;
    obj->purple_next_ = nullptr;
    if (purple_tail_) {
        purple_tail_->purple_next_ = obj;
    } else {
        purple_head_ = obj;
    }
    purple_tail_ = obj;
    ++stats_.purple_count;
}

void GcRuntime::remove_purple(RcObject* obj) {
    if (!obj->buffered_) return;
    if (obj->purple_prev_) {
        obj->purple_prev_->purple_next_ = obj->purple_next_;
    } else {
        purple_head_ = obj->purple_next_;
    }
    if (obj->purple_next_) {
        obj->purple_next_->purple_prev_ = obj->purple_prev_;
    } else {
        purple_tail_ = obj->purple_prev_;
    }
    obj->purple_prev_ = nullptr;
    obj->purple_next_ = nullptr;
    obj->buffered_ = false;
    if (stats_.purple_count > 0) {
        --stats_.purple_count;
    }
}

void GcRuntime::possible_root(RcObject* obj) {
    if (obj->color_ != GcColor::Purple) {
        obj->color_ = GcColor::Purple;
        if (!obj->buffered_) {
            add_purple(obj);
        }
    }
    if (stats_.auto_cycle_collect &&
        !in_cycle_collect_ &&
        !in_free_loop_ &&
        stats_.purple_count >= stats_.cycle_threshold) {
        collect_cycles();
    }
}

void GcRuntime::release_zero(RcObject* obj) {
    if (obj->buffered_) {
        remove_purple(obj);
    }
    obj->dying_ = true;
    free_queue_.push_back(obj);
    if (in_free_loop_) {
        return;
    }
    in_free_loop_ = true;
    while (!free_queue_.empty()) {
        RcObject* cur = free_queue_.back();
        free_queue_.pop_back();
        cur->clear_children();
        delete cur;
    }
    in_free_loop_ = false;
}

void GcRuntime::on_release(RcObject* obj) {
    --obj->refcount_;
    if (obj->dying_) {
        return;
    }
    if (obj->refcount_ == 0) {
        release_zero(obj);
    } else if (obj->is_cyclic_container()) {
        possible_root(obj);
    }
}

void GcRuntime::mark_gray(RcObject* root) {
    if (root->color_ == GcColor::Gray) return;
    root->color_ = GcColor::Gray;
    std::vector<RcObject*> stack;
    stack.push_back(root);
    while (!stack.empty()) {
        RcObject* cur = stack.back();
        stack.pop_back();
        cur->trace_children([&](RcObject* child) {
            if (!child || !child->is_cyclic_container()) return;
            --child->refcount_;
            if (child->color_ != GcColor::Gray) {
                child->color_ = GcColor::Gray;
                stack.push_back(child);
            }
        });
    }
}

void GcRuntime::scan_black(RcObject* root) {
    root->color_ = GcColor::Black;
    std::vector<RcObject*> stack;
    stack.push_back(root);
    while (!stack.empty()) {
        RcObject* cur = stack.back();
        stack.pop_back();
        cur->trace_children([&](RcObject* child) {
            if (!child || !child->is_cyclic_container()) return;
            ++child->refcount_;
            if (child->color_ != GcColor::Black) {
                child->color_ = GcColor::Black;
                stack.push_back(child);
            }
        });
    }
}

void GcRuntime::scan(RcObject* root) {
    std::vector<RcObject*> stack;
    stack.push_back(root);
    while (!stack.empty()) {
        RcObject* cur = stack.back();
        stack.pop_back();
        if (cur->color_ == GcColor::Gray) {
            if (cur->refcount_ > 0) {
                scan_black(cur);
            } else {
                cur->color_ = GcColor::White;
                cur->trace_children([&](RcObject* child) {
                    if (child && child->is_cyclic_container()) {
                        stack.push_back(child);
                    }
                });
            }
        }
    }
}

void GcRuntime::collect_white(RcObject* root, std::vector<RcObject*>& garbage) {
    std::vector<RcObject*> stack;
    stack.push_back(root);
    while (!stack.empty()) {
        RcObject* cur = stack.back();
        stack.pop_back();
        if (cur->color_ == GcColor::White) {
            cur->color_ = GcColor::Black;
            if (cur->buffered_) {
                remove_purple(cur);
            }
            garbage.push_back(cur);
            cur->trace_children([&](RcObject* child) {
                if (child && child->is_cyclic_container() && child->color_ == GcColor::White) {
                    stack.push_back(child);
                }
            });
        }
    }
}

uint64_t GcRuntime::collect_cycles() {
    if (in_cycle_collect_ || in_free_loop_) return 0;
    if (!purple_head_) return 0;

    in_cycle_collect_ = true;
    ++stats_.cycle_collections;

    // 1. Detach current purple buffer into local roots list.
    std::vector<RcObject*> roots;
    while (purple_head_) {
        RcObject* s = purple_head_;
        remove_purple(s);
        if (s->color_ == GcColor::Purple && s->refcount_ > 0) {
            roots.push_back(s);
        }
    }

    // 2. MarkGray
    for (RcObject* s : roots) {
        if (s->color_ == GcColor::Purple) {
            mark_gray(s);
        }
    }

    // 3. ScanRoots
    for (RcObject* s : roots) {
        scan(s);
    }

    // 4. CollectWhite
    std::vector<RcObject*> garbage;
    for (RcObject* s : roots) {
        collect_white(s, garbage);
    }

    // 5. Restore trial-decremented refcounts on all edges out of garbage nodes
    // so live external objects keep exact refcounts when clear_children() runs.
    for (RcObject* g : garbage) {
        g->trace_children([](RcObject* child) {
            if (child && child->is_cyclic_container()) {
                ++child->refcount_;
            }
        });
    }

    for (RcObject* g : garbage) {
        g->dying_ = true;
    }

    // 6. Clear children (drops references to live objects and immediately frees leaf children like Tensors).
    for (RcObject* g : garbage) {
        g->clear_children();
    }

    // 7. Destroy all cyclic garbage objects.
    uint64_t freed = garbage.size();
    for (RcObject* g : garbage) {
        delete g;
    }

    stats_.cycles_freed += freed;
    in_cycle_collect_ = false;
    return freed;
}

}  // namespace litorch
