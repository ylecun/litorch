#include "trace.hpp"

#include "eval.hpp"
#include "torch_hooks.hpp"
#include "vm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace litorch {

thread_local bool g_vm_trace_active = false;
thread_local bool g_vm_profile_active = false;

namespace {

struct ProfileEntry {
    uint64_t calls = 0;
    uint64_t total_ns = 0;
    uint64_t self_ns = 0;
};

struct ProfileFrame {
    std::string name;
    std::chrono::steady_clock::time_point start;
    uint64_t child_ns = 0;
};

thread_local std::unordered_map<std::string, ProfileEntry> g_prof_table;
thread_local std::vector<ProfileFrame> g_prof_stack;

}  // namespace

void vm_profile_enter(const std::string& fn_name) {
    g_prof_stack.push_back(ProfileFrame{
        fn_name.empty() ? "<anonymous>" : fn_name,
        std::chrono::steady_clock::now(),
        0
    });
}

void vm_profile_exit() {
    if (g_prof_stack.empty()) return;
    auto now = std::chrono::steady_clock::now();
    ProfileFrame top = std::move(g_prof_stack.back());
    g_prof_stack.pop_back();
    uint64_t elapsed = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - top.start).count());
    uint64_t self = (elapsed > top.child_ns) ? (elapsed - top.child_ns) : 0;
    auto& e = g_prof_table[top.name];
    e.calls += 1;
    e.total_ns += elapsed;
    e.self_ns += self;
    if (!g_prof_stack.empty()) {
        g_prof_stack.back().child_ns += elapsed;
    }
}

namespace {

// ==================== JSON Serialization Helpers ====================

std::string json_escape(const std::string& s, size_t max_len = 0) {
    std::string out;
    out.reserve(std::min(s.size(), max_len ? max_len : s.size()) + 4);
    out.push_back('"');
    size_t limit = (max_len > 0 && s.size() > max_len) ? max_len : s.size();
    for (size_t i = 0; i < limit; ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    if (max_len > 0 && s.size() > max_len) {
        out += "...";
    }
    out.push_back('"');
    return out;
}

std::string json_double(double d) {
    if (std::isnan(d)) return "\"NaN\"";
    if (std::isinf(d)) return d > 0 ? "\"Inf\"" : "\"-Inf\"";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", d);
    return std::string(buf);
}

std::string val_to_json_impl(const Val& v,
                             const TraceConfig& cfg,
                             size_t depth,
                             std::unordered_set<const void*>& seen) {
    if (v.is_nil()) return "[]";
    if (v.is_void()) return "null";
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    if (v.is_int()) return std::to_string(v.as_int());
    if (v.is_float()) return json_double(v.as_float());
    if (v.is_string()) return json_escape(v.as_string()->value(), cfg.max_str_len);
    if (v.is_symbol()) {
        return "{\"_sym\":" + json_escape(v.as_symbol()->name(), cfg.max_str_len) + "}";
    }
    if (v.is_tensor()) {
        return trace_tensor_to_json(v, cfg);
    }
    if (v.is_box()) {
        return val_to_json_impl(v.as_box()->value(), cfg, depth, seen);
    }

    if (depth >= cfg.max_depth) {
        return json_escape(v.to_repr(), cfg.max_str_len);
    }

    if (v.is_cons()) {
        const void* ptr = v.as_heap();
        if (seen.count(ptr)) return "\"<cycle>\"";
        seen.insert(ptr);
        std::string out = "[";
        Val cur = v;
        size_t count = 0;
        while (cur.is_cons() && count < cfg.max_list_len) {
            if (count > 0) out.push_back(',');
            out += val_to_json_impl(cur.as_cons()->car(), cfg, depth + 1, seen);
            cur = cur.as_cons()->cdr();
            ++count;
        }
        if (cur.is_cons()) {
            out += ",\"...\"";
        } else if (!cur.is_nil()) {
            out += ",{\"_dot\":" + val_to_json_impl(cur, cfg, depth + 1, seen) + "}";
        }
        out.push_back(']');
        seen.erase(ptr);
        return out;
    }

    if (v.is_vector()) {
        const void* ptr = v.as_heap();
        if (seen.count(ptr)) return "\"<cycle>\"";
        seen.insert(ptr);
        const auto& elems = v.as_vector()->elems();
        std::string out = "{\"_vec\":[";
        size_t lim = std::min(elems.size(), cfg.max_list_len);
        for (size_t i = 0; i < lim; ++i) {
            if (i > 0) out.push_back(',');
            out += val_to_json_impl(elems[i], cfg, depth + 1, seen);
        }
        if (elems.size() > lim) out += ",\"...\"";
        out += "]}";
        seen.erase(ptr);
        return out;
    }

    if (v.is_dict()) {
        const void* ptr = v.as_heap();
        if (seen.count(ptr)) return "\"<cycle>\"";
        seen.insert(ptr);
        std::string out = "{\"_dict\":{";
        size_t count = 0;
        for (const auto& kv : v.as_dict()->map()) {
            if (count >= cfg.max_list_len) break;
            if (count > 0) out.push_back(',');
            std::string kstr = kv.first.is_string() ? kv.first.as_string()->value()
                             : (kv.first.is_symbol() ? kv.first.as_symbol()->name() : kv.first.to_repr());
            out += json_escape(kstr, cfg.max_str_len);
            out.push_back(':');
            out += val_to_json_impl(kv.second, cfg, depth + 1, seen);
            ++count;
        }
        out += "}}";
        seen.erase(ptr);
        return out;
    }

    if (v.is_instance()) {
        InstanceObj* inst = v.as_instance();
        const void* ptr = inst;
        if (seen.count(ptr)) {
            return "{\"_obj\":" + json_escape(inst->cls()->name()) + ",\"_cycle\":true}";
        }
        seen.insert(ptr);
        std::string out = "{\"_obj\":" + json_escape(inst->cls()->name()) + ",\"fields\":{";
        size_t count = 0;
        inst->for_each_field([&](SymbolObj* name, const Val& val) {
            if (count >= cfg.max_list_len) return;
            if (count > 0) out.push_back(',');
            out += json_escape(name->name());
            out.push_back(':');
            out += val_to_json_impl(val, cfg, depth + 1, seen);
            ++count;
        });
        out += "}}";
        seen.erase(ptr);
        return out;
    }

    return json_escape(v.to_repr(), cfg.max_str_len);
}

std::string frame_to_json(const TraceFrameSnapshot& f, const TraceConfig& cfg) {
    std::string out = "{\"fn\":" + json_escape(f.fn_name) +
                      ",\"depth\":" + std::to_string(f.depth) +
                      ",\"pc\":" + std::to_string(f.pc);
    if (!f.source_file.empty()) {
        out += ",\"file\":" + json_escape(f.source_file);
    }
    out += ",\"locals\":{";
    for (size_t i = 0; i < f.locals.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += json_escape(f.locals[i].name) + ":" + f.locals[i].json;
    }
    out.push_back('}');

    if (cfg.include_upvalues && !f.upvalues.empty()) {
        out += ",\"upvalues\":{";
        for (size_t i = 0; i < f.upvalues.size(); ++i) {
            if (i > 0) out.push_back(',');
            out += json_escape(f.upvalues[i].name) + ":" + f.upvalues[i].json;
        }
        out.push_back('}');
    }

    if (cfg.include_self_fields && !f.self_class.empty()) {
        out += ",\"self_class\":" + json_escape(f.self_class) + ",\"self_fields\":{";
        for (size_t i = 0; i < f.self_fields.size(); ++i) {
            if (i > 0) out.push_back(',');
            out += json_escape(f.self_fields[i].name) + ":" + f.self_fields[i].json;
        }
        out.push_back('}');
    }
    out.push_back('}');
    return out;
}

std::string state_to_json(const TraceStateSnapshot& s, const TraceConfig& cfg) {
    std::string out = "{\"call_stack\":[";
    for (size_t i = 0; i < s.frames.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += frame_to_json(s.frames[i], cfg);
    }
    out.push_back(']');
    if (cfg.include_stack && !s.operand_stack.empty()) {
        out += ",\"operand_stack\":[";
        for (size_t i = 0; i < s.operand_stack.size(); ++i) {
            if (i > 0) out.push_back(',');
            out += s.operand_stack[i];
        }
        out.push_back(']');
    }
    if (s.has_return_value) {
        out += ",\"return_value\":" + s.return_value_json;
    }
    out.push_back('}');
    return out;
}

std::string diff_var_list_json(const std::string& prefix,
                               const std::vector<TraceVarEntry>& before,
                               const std::vector<TraceVarEntry>& after,
                               bool& any_written) {
    std::unordered_map<std::string, std::string> bmap;
    for (const auto& e : before) bmap[e.name] = e.json;
    std::unordered_map<std::string, std::string> amap;
    for (const auto& e : after) amap[e.name] = e.json;

    std::string out;
    for (const auto& e : after) {
        auto it = bmap.find(e.name);
        if (it == bmap.end()) {
            if (any_written) out.push_back(',');
            any_written = true;
            out += json_escape(prefix + e.name) + ":{\"op\":\"add\",\"after\":" + e.json + "}";
        } else if (it->second != e.json) {
            if (any_written) out.push_back(',');
            any_written = true;
            out += json_escape(prefix + e.name) + ":{\"op\":\"set\",\"before\":" + it->second +
                   ",\"after\":" + e.json + "}";
        }
    }
    for (const auto& e : before) {
        if (amap.find(e.name) == amap.end()) {
            if (any_written) out.push_back(',');
            any_written = true;
            out += json_escape(prefix + e.name) + ":{\"op\":\"del\",\"before\":" + e.json + "}";
        }
    }
    return out;
}

std::string compute_delta_json(const TraceStateSnapshot& s0, const TraceStateSnapshot& s1) {
    std::string event = "step";
    if (s1.frames.size() > s0.frames.size()) {
        event = "call";
    } else if (s1.frames.size() < s0.frames.size()) {
        event = "return";
    } else if (!s0.frames.empty() && !s1.frames.empty() &&
               s0.frames.back().fn_name != s1.frames.back().fn_name) {
        event = "tail_call";
    }

    std::string out = "{\"event\":" + json_escape(event) + ",\"changes\":{";
    bool any = false;
    if (!s0.frames.empty() && !s1.frames.empty() && s0.frames.size() == s1.frames.size() &&
        s0.frames.back().fn_name == s1.frames.back().fn_name) {
        out += diff_var_list_json("locals.", s0.frames.back().locals, s1.frames.back().locals, any);
        out += diff_var_list_json("self.", s0.frames.back().self_fields, s1.frames.back().self_fields, any);
        out += diff_var_list_json("upval.", s0.frames.back().upvalues, s1.frames.back().upvalues, any);
    } else if (event == "call" && !s1.frames.empty()) {
        out += json_escape("callee") + ":" + json_escape(s1.frames.back().fn_name);
        any = true;
    } else if (event == "return" && !s0.frames.empty()) {
        out += json_escape("returned_from") + ":" + json_escape(s0.frames.back().fn_name);
        any = true;
        if (s1.has_return_value) {
            out += ",\"return_value\":" + s1.return_value_json;
        }
    }
    out += "}}";
    return out;
}

// ==================== Native LiTorch S-expr Conversion (for 'format 'sexpr) ====================

Val var_entries_to_dict(const std::vector<TraceVarEntry>& vs) {
    Val d = make_dict();
    auto* dm = d.as_dict();
    for (const auto& e : vs) {
        dm->set_sym(e.name, e.raw);
    }
    return d;
}

Val state_to_sexpr(const TraceStateSnapshot& s, const TraceConfig& cfg) {
    Val d = make_dict();
    auto* dm = d.as_dict();
    Val frames_list = Val::nil();
    for (size_t i = s.frames.size(); i > 0; --i) {
        const auto& f = s.frames[i - 1];
        Val fd = make_dict();
        auto* fm = fd.as_dict();
        fm->set_sym("fn", make_string(f.fn_name));
        fm->set_sym("depth", Val::make_int(static_cast<int64_t>(f.depth)));
        fm->set_sym("pc", Val::make_int(static_cast<int64_t>(f.pc)));
        fm->set_sym("locals", var_entries_to_dict(f.locals));
        if (cfg.include_upvalues && !f.upvalues.empty()) {
            fm->set_sym("upvalues", var_entries_to_dict(f.upvalues));
        }
        if (cfg.include_self_fields && !f.self_class.empty()) {
            fm->set_sym("self-class", make_string(f.self_class));
            fm->set_sym("self-fields", var_entries_to_dict(f.self_fields));
        }
        frames_list = make_cons(std::move(fd), std::move(frames_list));
    }
    dm->set_sym("call-stack", std::move(frames_list));
    if (cfg.include_stack && !s.operand_stack_raw.empty()) {
        Val st_list = Val::nil();
        for (size_t i = s.operand_stack_raw.size(); i > 0; --i) {
            st_list = make_cons(s.operand_stack_raw[i - 1], std::move(st_list));
        }
        dm->set_sym("operand-stack", std::move(st_list));
    }
    if (s.has_return_value) {
        dm->set_sym("return-value", s.return_value_raw);
    }
    return d;
}

// ==================== Active Trace Session (thread-local) ====================

struct TraceSession {
    TraceConfig cfg;
    size_t root_base_frame_depth = 0;
    bool has_pending = false;
    TraceStateSnapshot pending;
    size_t step_count = 0;
    bool truncated = false;
    std::ofstream ofs;
    std::vector<std::string> jsonl_records;
    std::vector<Val> sexpr_records;

    void emit_transition(const TraceStateSnapshot& s0, const TraceStateSnapshot& s1) {
        if (step_count >= cfg.max_steps) {
            truncated = true;
            g_vm_trace_active = false;
            return;
        }
        size_t t = step_count++;

        if (cfg.format == TraceOutputFormat::Jsonl) {
            std::string line = "{\"t\":" + std::to_string(t) +
                               ",\"state_t\":" + state_to_json(s0, cfg) +
                               ",\"instruction\":{\"fn\":" + json_escape(s0.top_fn) +
                               ",\"pc\":" + std::to_string(s0.top_pc);
            if (!s0.top_file.empty()) {
                line += ",\"file\":" + json_escape(s0.top_file);
            }
            if (!s0.top_source.empty()) {
                line += ",\"source\":" + json_escape(s0.top_source, cfg.max_str_len);
            }
            if (!s0.top_op.empty()) {
                line += ",\"op\":" + json_escape(s0.top_op);
            }
            line += "},\"state_t1\":" + state_to_json(s1, cfg);
            if (cfg.emit_diff) {
                line += ",\"delta\":" + compute_delta_json(s0, s1);
            }
            line.push_back('}');

            if (ofs.is_open()) {
                ofs << line << '\n';
            } else {
                jsonl_records.push_back(std::move(line));
            }
        } else {
            Val rec = make_dict();
            auto* rm = rec.as_dict();
            rm->set_sym("t", Val::make_int(static_cast<int64_t>(t)));
            rm->set_sym("state-t", state_to_sexpr(s0, cfg));
            Val instr = make_dict();
            auto* im = instr.as_dict();
            im->set_sym("fn", make_string(s0.top_fn));
            im->set_sym("pc", Val::make_int(static_cast<int64_t>(s0.top_pc)));
            im->set_sym("source", make_string(s0.top_source));
            im->set_sym("op", make_string(s0.top_op));
            rm->set_sym("instruction", std::move(instr));
            rm->set_sym("state-t1", state_to_sexpr(s1, cfg));
            if (cfg.emit_diff) {
                rm->set_sym("delta-json", make_string(compute_delta_json(s0, s1)));
            }
            sexpr_records.push_back(std::move(rec));
        }

        if (step_count >= cfg.max_steps) {
            truncated = true;
            g_vm_trace_active = false;
        }
    }
};

thread_local TraceSession* g_session = nullptr;

std::string sym_or_str(const Val& v, const char* who) {
    if (v.is_symbol()) return v.as_symbol()->name();
    if (v.is_string()) return v.as_string()->value();
    throw LispError(std::string(who) + ": expected symbol or string");
}

}  // namespace

std::string trace_val_to_json(const Val& v, const TraceConfig& cfg, size_t depth) {
    std::unordered_set<const void*> seen;
    return val_to_json_impl(v, cfg, depth, seen);
}

void vm_trace_before_op(size_t base_frame_depth) {
    TraceSession* sess = g_session;
    if (!sess) return;
    if (sess->step_count >= sess->cfg.max_steps) {
        sess->truncated = true;
        g_vm_trace_active = false;
        return;
    }

    // Use the session's root base depth so nested VM calls (e.g. through C++ apply_proc)
    // keep the full call stack from the traced thunk root!
    size_t root_depth = std::min(sess->root_base_frame_depth, base_frame_depth);

    if (sess->cfg.mode == TraceMode::Source && sess->has_pending) {
        TraceTopLocation loc;
        if (vm_peek_trace_location(root_depth, loc)) {
            // Collapse intermediate opcodes within the same source expression moving forward linearly
            if (loc.frame_depth == sess->pending.frame_depth &&
                loc.proto == sess->pending.top_proto &&
                loc.source_id == sess->pending.top_source_id &&
                loc.source_id >= 0 &&
                loc.pc > sess->pending.top_pc) {
                return;
            }
        }
    }

    TraceStateSnapshot cur;
    vm_capture_trace_snapshot(root_depth, cur, sess->cfg);

    if (sess->has_pending) {
        sess->emit_transition(sess->pending, cur);
    }
    if (g_vm_trace_active) {
        sess->pending = std::move(cur);
        sess->has_pending = true;
    } else {
        sess->has_pending = false;
    }
}

void vm_trace_on_exit_call(size_t base_frame_depth, const Val& return_val) {
    TraceSession* sess = g_session;
    if (!sess || !sess->has_pending) return;
    // Only flush final return when unwinding the outermost traced thunk frame
    if (base_frame_depth > sess->root_base_frame_depth) return;

    TraceStateSnapshot end_snap;
    end_snap.frame_depth = 0;
    end_snap.has_return_value = true;
    end_snap.return_value_json = trace_val_to_json(return_val, sess->cfg);
    if (sess->cfg.format == TraceOutputFormat::Sexpr) {
        end_snap.return_value_raw = return_val;
    }
    sess->emit_transition(sess->pending, end_snap);
    sess->has_pending = false;
}

void register_trace(EnvObj* env) {
    auto def = [env](const char* name, BuiltinFn fn, const char* doc) {
        Val b = make_builtin(name, std::move(fn));
        b.as_builtin()->set_doc(doc);
        env->define(intern_symbol(name), std::move(b));
    };

    def("trace-active?",
        [](const std::vector<Val>& args, EnvObj*) -> Val {
            if (!args.empty()) throw LispError("trace-active?: expects 0 arguments");
            return Val::make_bool(g_vm_trace_active);
        },
        "Return #t if the VM execution tracer is currently recording a trace.");

    def("trace-run",
        [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
            if (args.empty()) {
                throw LispError(
                    "trace-run: expects (trace-run thunk ['mode 'source|'bytecode|'both] "
                    "['output path] ['format 'jsonl|'sexpr] ['diff? #t] ['max-steps N] "
                    "['tensor-mode 'summary|'values|'shape] ['tensor-max-elems N] ['include-stack? #t])");
            }
            if (g_session != nullptr) {
                throw LispError("trace-run: nested tracing is not supported");
            }

            Val thunk = args[0];
            TraceConfig cfg;
            for (size_t i = 1; i + 1 < args.size(); i += 2) {
                std::string k = sym_or_str(args[i], "trace-run option key");
                const Val& v = args[i + 1];
                if (k == "mode") {
                    std::string m = sym_or_str(v, "trace-run 'mode");
                    if (m == "source") cfg.mode = TraceMode::Source;
                    else if (m == "bytecode") cfg.mode = TraceMode::Bytecode;
                    else if (m == "both") cfg.mode = TraceMode::Both;
                    else throw LispError("trace-run: unknown mode '" + m + "' (use 'source, 'bytecode, or 'both)");
                } else if (k == "output") {
                    if (v.is_string()) cfg.output_path = v.as_string()->value();
                    else if (!v.is_bool() || v.as_bool()) throw LispError("trace-run: 'output expects string or #f");
                } else if (k == "format") {
                    std::string f = sym_or_str(v, "trace-run 'format");
                    if (f == "jsonl") cfg.format = TraceOutputFormat::Jsonl;
                    else if (f == "sexpr") cfg.format = TraceOutputFormat::Sexpr;
                    else throw LispError("trace-run: unknown format '" + f + "' (use 'jsonl or 'sexpr)");
                } else if (k == "diff?") {
                    cfg.emit_diff = v.is_truthy();
                } else if (k == "max-steps") {
                    cfg.max_steps = static_cast<size_t>(std::max<int64_t>(1, v.as_int()));
                } else if (k == "tensor-mode") {
                    std::string tm = sym_or_str(v, "trace-run 'tensor-mode");
                    if (tm == "summary") cfg.tensor_mode = TraceTensorMode::Summary;
                    else if (tm == "values") cfg.tensor_mode = TraceTensorMode::Values;
                    else if (tm == "shape") cfg.tensor_mode = TraceTensorMode::Shape;
                    else throw LispError("trace-run: unknown tensor-mode '" + tm + "'");
                } else if (k == "tensor-max-elems") {
                    cfg.tensor_max_elems = static_cast<size_t>(std::max<int64_t>(1, v.as_int()));
                } else if (k == "include-stack?") {
                    cfg.include_stack = v.is_truthy();
                } else if (k == "include-upvalues?") {
                    cfg.include_upvalues = v.is_truthy();
                } else if (k == "include-self?") {
                    cfg.include_self_fields = v.is_truthy();
                } else if (k == "max-list-len") {
                    cfg.max_list_len = static_cast<size_t>(std::max<int64_t>(1, v.as_int()));
                } else {
                    throw LispError("trace-run: unknown option '" + k + "'");
                }
            }

            // Default stack inclusion: true in bytecode/both, optional in source
            TraceSession sess;
            sess.cfg = cfg;
            sess.root_base_frame_depth = vm_frame_count();
            if (!cfg.output_path.empty()) {
                sess.ofs.open(cfg.output_path, std::ios::out | std::ios::trunc);
                if (!sess.ofs.is_open()) {
                    throw LispError("trace-run: failed to open output file: " + cfg.output_path);
                }
            }

            struct SessionGuard {
                SessionGuard(TraceSession* s) {
                    g_session = s;
                    g_vm_trace_active = true;
                }
                ~SessionGuard() {
                    g_vm_trace_active = false;
                    if (g_session && g_session->ofs.is_open()) {
                        g_session->ofs.flush();
                        g_session->ofs.close();
                    }
                    g_session = nullptr;
                }
            } guard(&sess);

            Val result = apply_proc(thunk, {}, call_env);

            // Flush any final pending step if thunk was a non-VM callable or didn't flush on exit
            if (sess.has_pending && sess.step_count < sess.cfg.max_steps) {
                TraceStateSnapshot end_snap;
                end_snap.frame_depth = 0;
                end_snap.has_return_value = true;
                end_snap.return_value_json = trace_val_to_json(result, sess.cfg);
                if (sess.cfg.format == TraceOutputFormat::Sexpr) {
                    end_snap.return_value_raw = result;
                }
                sess.emit_transition(sess.pending, end_snap);
                sess.has_pending = false;
            }

            // Build result dict
            Val out = make_dict();
            auto* om = out.as_dict();
            om->set_sym("result", std::move(result));
            om->set_sym("steps", Val::make_int(static_cast<int64_t>(sess.step_count)));
            om->set_sym("truncated?", Val::make_bool(sess.truncated));
            const char* mode_name = (cfg.mode == TraceMode::Source)
                                        ? "source"
                                        : (cfg.mode == TraceMode::Bytecode ? "bytecode" : "both");
            om->set_sym("mode", Val::borrow(intern_symbol(mode_name)));
            if (!cfg.output_path.empty()) {
                om->set_sym("output", make_string(cfg.output_path));
                om->set_sym("trace", Val::nil());
            } else {
                om->set_sym("output", Val::make_bool(false));
                Val lst = Val::nil();
                if (cfg.format == TraceOutputFormat::Jsonl) {
                    for (size_t i = sess.jsonl_records.size(); i > 0; --i) {
                        lst = make_cons(make_string(sess.jsonl_records[i - 1]), std::move(lst));
                    }
                } else {
                    for (size_t i = sess.sexpr_records.size(); i > 0; --i) {
                        lst = make_cons(sess.sexpr_records[i - 1], std::move(lst));
                    }
                }
                om->set_sym("trace", std::move(lst));
            }
            return out;
        },
        "Execute zero-arg `thunk` under the C++ VM Code World Model (CWM) tracer, recording\n"
        "(state_t, instruction, state_t1, delta) transitions.\n"
        "Options:\n"
        "  'mode 'source|'bytecode|'both     (default 'source)\n"
        "  'output \"trace.jsonl\"|#f          (stream JSONL to file, or return in memory)\n"
        "  'format 'jsonl|'sexpr             (default 'jsonl)\n"
        "  'diff? #t|#f                      (include compact state delta, default #t)\n"
        "  'max-steps 10000                  (safety cap on recorded transitions)\n"
        "  'tensor-mode 'summary|'values|'shape (default 'summary)\n"
        "  'tensor-max-elems 16              (exact element dump threshold in 'values mode)\n"
        "  'include-stack? #t|#f             (include VM operand stack, default #t)\n"
        "Returns a dict with keys 'result, 'steps, 'truncated?, 'mode, 'output, and 'trace.");

    def("vm-profile-start!",
        [](const std::vector<Val>&, EnvObj*) -> Val {
            g_prof_table.clear();
            g_prof_stack.clear();
            g_vm_profile_active = true;
            return Val::make_bool(true);
        },
        "Reset and start the lightweight C++ VM function profiler.");

    def("vm-profile-stop!",
        [](const std::vector<Val>&, EnvObj*) -> Val {
            while (!g_prof_stack.empty()) vm_profile_exit();
            g_vm_profile_active = false;
            return Val::make_bool(true);
        },
        "Stop the C++ VM function profiler.");

    def("vm-profile-stats",
        [](const std::vector<Val>&, EnvObj*) -> Val {
            std::vector<std::pair<std::string, ProfileEntry>> rows(g_prof_table.begin(), g_prof_table.end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
                return a.second.total_ns > b.second.total_ns;
            });
            std::vector<Val> out;
            out.reserve(rows.size());
            for (const auto& kv : rows) {
                Val d = make_dict();
                auto* dm = d.as_dict();
                dm->set_sym("name",     make_string(kv.first));
                dm->set_sym("calls",    Val::make_int(static_cast<int64_t>(kv.second.calls)));
                dm->set_sym("total-ms", Val::make_float(static_cast<double>(kv.second.total_ns) * 1e-6));
                dm->set_sym("self-ms",  Val::make_float(static_cast<double>(kv.second.self_ns) * 1e-6));
                out.push_back(std::move(d));
            }
            return vec_to_list(out);
        },
        "Return sorted list of profiled VM function dicts (`name`, `calls`, `total-ms`, `self-ms`).");
}

}  // namespace litorch
