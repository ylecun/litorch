#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace litorch {

enum class GcColor : uint8_t {
    Black = 0,  // In use or free
    Gray,       // Possible member of a cycle (trial-decremented)
    White,      // Confirmed member of a garbage cycle
    Purple,     // Possible root of a garbage cycle
};

struct GcStats {
    uint64_t total_allocs = 0;
    uint64_t total_frees = 0;
    uint64_t live_objects = 0;
    uint64_t peak_live_objects = 0;
    uint64_t cycle_collections = 0;
    uint64_t cycles_freed = 0;
    uint64_t purple_count = 0;
    bool auto_cycle_collect = true;
    uint64_t cycle_threshold = 4096;
};

class RcObject {
public:
    RcObject();
    virtual ~RcObject();

    RcObject(const RcObject&) = delete;
    RcObject& operator=(const RcObject&) = delete;

    inline int64_t refcount() const { return refcount_; }

    inline void retain() {
        ++refcount_;
        color_ = GcColor::Black;
    }

    void release();

    // True for object types that can hold references to other RcObjects.
    virtual bool is_cyclic_container() const { return false; }

    // Invoke fn on every direct RcObject* child held by this object.
    virtual void trace_children(const std::function<void(RcObject*)>& fn) const {
        (void)fn;
    }

    // Release all child references held by this object.
    virtual void clear_children() {}

private:
    friend class GcRuntime;

    int64_t refcount_ = 1;
    GcColor color_ = GcColor::Black;
    bool buffered_ = false;
    bool dying_ = false;

    // Intrusive doubly-linked list for the Bacon-Rajan purple buffer.
    RcObject* purple_prev_ = nullptr;
    RcObject* purple_next_ = nullptr;
};

class GcRuntime {
public:
    static GcRuntime& instance();

    void on_alloc(RcObject* obj);
    void on_destroy(RcObject* obj);
    void on_release(RcObject* obj);

    // Run synchronous Bacon-Rajan cycle collection on buffered possible roots.
    // Returns the number of cyclic objects reclaimed.
    uint64_t collect_cycles();

    const GcStats& stats() const { return stats_; }
    void set_auto_cycle_collect(bool enabled) { stats_.auto_cycle_collect = enabled; }
    void set_cycle_threshold(uint64_t threshold) { stats_.cycle_threshold = threshold; }

private:
    GcRuntime() = default;

    void add_purple(RcObject* obj);
    void remove_purple(RcObject* obj);
    void possible_root(RcObject* obj);
    void release_zero(RcObject* obj);

    void mark_gray(RcObject* root);
    void scan(RcObject* root);
    void scan_black(RcObject* root);
    void collect_white(RcObject* root, std::vector<RcObject*>& garbage);

    GcStats stats_;
    RcObject* purple_head_ = nullptr;
    RcObject* purple_tail_ = nullptr;

    bool in_free_loop_ = false;
    bool in_cycle_collect_ = false;
    std::vector<RcObject*> free_queue_;
};

// Intrusive reference-counted smart pointer for RcObject subclasses.
template <typename T>
class Rc {
public:
    Rc() : ptr_(nullptr) {}
    Rc(std::nullptr_t) : ptr_(nullptr) {}

    // Takes ownership of an already-retained pointer (e.g., freshly `new`ed object with rc=1).
    static Rc adopt(T* raw) {
        Rc r;
        r.ptr_ = raw;
        return r;
    }

    // Retains a borrowed raw pointer.
    static Rc borrow(T* raw) {
        Rc r;
        r.ptr_ = raw;
        if (r.ptr_) r.ptr_->retain();
        return r;
    }

    Rc(const Rc& other) : ptr_(other.ptr_) {
        if (ptr_) ptr_->retain();
    }

    Rc(Rc&& other) noexcept : ptr_(other.ptr_) {
        other.ptr_ = nullptr;
    }

    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    Rc(const Rc<U>& other) : ptr_(other.get()) {
        if (ptr_) ptr_->retain();
    }

    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    Rc(Rc<U>&& other) noexcept : ptr_(other.detach()) {}

    ~Rc() {
        if (ptr_) ptr_->release();
    }

    Rc& operator=(const Rc& other) {
        if (this != &other) {
            T* old = ptr_;
            ptr_ = other.ptr_;
            if (ptr_) ptr_->retain();
            if (old) old->release();
        }
        return *this;
    }

    Rc& operator=(Rc&& other) noexcept {
        if (this != &other) {
            T* old = ptr_;
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
            if (old) old->release();
        }
        return *this;
    }

    Rc& operator=(std::nullptr_t) {
        reset();
        return *this;
    }

    void reset() {
        if (ptr_) {
            T* old = ptr_;
            ptr_ = nullptr;
            old->release();
        }
    }

    T* detach() {
        T* raw = ptr_;
        ptr_ = nullptr;
        return raw;
    }

    T* get() const { return ptr_; }
    T* operator->() const { return ptr_; }
    T& operator*() const { return *ptr_; }
    explicit operator bool() const { return ptr_ != nullptr; }

    bool operator==(const Rc& other) const { return ptr_ == other.ptr_; }
    bool operator!=(const Rc& other) const { return ptr_ != other.ptr_; }

private:
    T* ptr_;
};

template <typename T, typename... Args>
Rc<T> make_rc(Args&&... args) {
    return Rc<T>::adopt(new T(std::forward<Args>(args)...));
}

}  // namespace litorch
