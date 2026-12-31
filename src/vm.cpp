#include "vm.hpp"
#include "debug.hpp"
#include "eval.hpp"
#include "trace.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <unordered_set>

namespace litorch {

// Hook called from value.cpp::get_object_doc()
std::string vm_closure_get_doc(VmClosureObj* cl) {
    return cl ? cl->doc() : "";
}

std::string ProtoObj::format_signature(size_t skip_params) const {
    std::string out = "(";
    out += name.empty() ? "lambda" : name;
    for (size_t i = skip_params; i < param_names.size(); ++i) {
        out += " " + param_names[i]->name();
    }
    if (rest_name) {
        out += " . " + rest_name->name();
    }
    out += ")";
    return out;
}

// Active compile-time context exposed to macros (e.g. `dwim`) during bytecode compilation.
thread_local Val g_compile_macro_context = Val::make_bool(false);

Val vm_current_compile_context() {
    return g_compile_macro_context;
}

namespace {

// ==================== Symbol Singletons ====================

struct Syms {
    SymbolObj* quote = intern_symbol("quote");
    SymbolObj* quasiquote = intern_symbol("quasiquote");
    SymbolObj* unquote = intern_symbol("unquote");
    SymbolObj* unquote_splicing = intern_symbol("unquote-splicing");
    SymbolObj* if_s = intern_symbol("if");
    SymbolObj* begin = intern_symbol("begin");
    SymbolObj* define = intern_symbol("define");
    SymbolObj* set = intern_symbol("set!");
    SymbolObj* setq = intern_symbol("setq");
    SymbolObj* lambda = intern_symbol("lambda");
    SymbolObj* lambda_u = intern_symbol("λ");
    SymbolObj* let = intern_symbol("let");
    SymbolObj* let_star = intern_symbol("let*");
    SymbolObj* letrec = intern_symbol("letrec");
    SymbolObj* letrec_star = intern_symbol("letrec*");
    SymbolObj* cond = intern_symbol("cond");
    SymbolObj* else_s = intern_symbol("else");
    SymbolObj* arrow = intern_symbol("=>");
    SymbolObj* case_s = intern_symbol("case");
    SymbolObj* and_s = intern_symbol("and");
    SymbolObj* or_s = intern_symbol("or");
    SymbolObj* when_s = intern_symbol("when");
    SymbolObj* unless_s = intern_symbol("unless");
    SymbolObj* do_s = intern_symbol("do");
    SymbolObj* try_s = intern_symbol("try");
    SymbolObj* catch_s = intern_symbol("catch");
    SymbolObj* define_macro = intern_symbol("define-macro");
    SymbolObj* define_class = intern_symbol("define-class");
    SymbolObj* define_method = intern_symbol("define-method");
    SymbolObj* help = intern_symbol("help");
    SymbolObj* doc = intern_symbol("doc");
    SymbolObj* eval_s = intern_symbol("eval");
    SymbolObj* load_s = intern_symbol("load");
    SymbolObj* super_s = intern_symbol("super");
    SymbolObj* break_s = intern_symbol("break");
    SymbolObj* add = intern_symbol("+");
    SymbolObj* sub = intern_symbol("-");
    SymbolObj* mul = intern_symbol("*");
    SymbolObj* div = intern_symbol("/");
    SymbolObj* lt = intern_symbol("<");
    SymbolObj* le = intern_symbol("<=");
    SymbolObj* gt = intern_symbol(">");
    SymbolObj* ge = intern_symbol(">=");
    SymbolObj* num_eq = intern_symbol("=");
    SymbolObj* not_s = intern_symbol("not");
    SymbolObj* zero_p = intern_symbol("zero?");
    SymbolObj* null_p = intern_symbol("null?");
    SymbolObj* cons_s = intern_symbol("cons");
    SymbolObj* car_s = intern_symbol("car");
    SymbolObj* cdr_s = intern_symbol("cdr");
    SymbolObj* eq_p = intern_symbol("eq?");
};

const Syms& syms() {
    static Syms s;
    return s;
}

void parse_formals_vm(const Val& formals,
                      std::vector<SymbolObj*>& params,
                      SymbolObj*& rest_param,
                      const char* ctx) {
    params.clear();
    rest_param = nullptr;
    Val cur = formals;
    while (cur.is_cons()) {
        ConsObj* c = cur.as_cons();
        if (!c->car().is_symbol()) {
            throw LispError(std::string(ctx) + ": parameter name must be a symbol");
        }
        params.push_back(c->car().as_symbol());
        cur = c->cdr();
    }
    if (cur.is_symbol()) {
        rest_param = cur.as_symbol();
    } else if (!cur.is_nil()) {
        throw LispError(std::string(ctx) + ": invalid formal parameter list");
    }
}

std::string extract_doc_vm(Val& body) {
    if (body.is_cons() && body.as_cons()->car().is_string() && body.as_cons()->cdr().is_cons()) {
        std::string d = body.as_cons()->car().as_string()->value();
        body = body.as_cons()->cdr();
        return d;
    }
    return "";
}

bool formals_contain(const Val& formals, SymbolObj* target) {
    Val cur = formals;
    while (cur.is_cons()) {
        if (cur.as_cons()->car().is_symbol() && cur.as_cons()->car().as_symbol() == target) return true;
        cur = cur.as_cons()->cdr();
    }
    return cur.is_symbol() && cur.as_symbol() == target;
}

// Check if `sym` is either (a) captured inside a nested lambda AND mutated anywhere,
// or (b) mutated inside a nested lambda.
struct VarUsage {
    bool mutated = false;
    bool used_in_inner_lambda = false;
};

void scan_var_usage(const Val& expr, SymbolObj* target, bool in_lambda,
                    EnvObj* env, bool macro_as_lambda, VarUsage& u) {
    const auto& S = syms();
    if (expr.is_symbol()) {
        SymbolObj* s = expr.as_symbol();
        if (s == target && in_lambda) {
            u.used_in_inner_lambda = true;
        } else {
            std::vector<SymbolObj*> parts;
            if (split_dotted_symbol(s, parts) && parts[0] == target && in_lambda) {
                u.used_in_inner_lambda = true;
            }
        }
        return;
    }
    if (!expr.is_cons()) return;

    Val head = expr.as_cons()->car();
    Val rest = expr.as_cons()->cdr();
    if (head.is_symbol()) {
        SymbolObj* h = head.as_symbol();
        if (h == S.quote) return;
        if (h == S.set && rest.is_cons()) {
            if (rest.as_cons()->car().is_symbol()) {
                SymbolObj* ts = rest.as_cons()->car().as_symbol();
                std::vector<SymbolObj*> parts;
                if (split_dotted_symbol(ts, parts)) {
                    if (parts[0] == target && in_lambda) u.used_in_inner_lambda = true;
                } else if (ts == target) {
                    u.mutated = true;
                    if (in_lambda) u.used_in_inner_lambda = true;
                }
            }
            if (rest.as_cons()->cdr().is_cons()) {
                scan_var_usage(rest.as_cons()->cdr().as_cons()->car(), target, in_lambda, env, macro_as_lambda, u);
            }
            return;
        }
        if (h == S.setq) {
            Val cur = rest;
            while (cur.is_cons() && cur.as_cons()->cdr().is_cons()) {
                if (cur.as_cons()->car().is_symbol()) {
                    SymbolObj* ts = cur.as_cons()->car().as_symbol();
                    std::vector<SymbolObj*> parts;
                    if (split_dotted_symbol(ts, parts)) {
                        if (parts[0] == target && in_lambda) u.used_in_inner_lambda = true;
                    } else if (ts == target) {
                        u.mutated = true;
                        if (in_lambda) u.used_in_inner_lambda = true;
                    }
                }
                scan_var_usage(cur.as_cons()->cdr().as_cons()->car(), target, in_lambda, env, macro_as_lambda, u);
                cur = cur.as_cons()->cdr().as_cons()->cdr();
            }
            return;
        }
        if ((h == S.lambda || h == S.lambda_u) && rest.is_cons()) {
            Val formals = rest.as_cons()->car();
            if (formals_contain(formals, target)) return;  // shadowed
            Val cur = rest.as_cons()->cdr();
            while (cur.is_cons()) {
                scan_var_usage(cur.as_cons()->car(), target, true, env, macro_as_lambda, u);
                cur = cur.as_cons()->cdr();
            }
            return;
        }
        if (h == S.let && rest.is_cons()) {
            Val first = rest.as_cons()->car();
            Val after = rest.as_cons()->cdr();
            bool is_named = first.is_symbol();
            bool shadowed = false;
            Val bindings = first;
            Val body = after;
            if (is_named) {
                if (first.as_symbol() == target) shadowed = true;
                if (!after.is_cons()) return;
                bindings = after.as_cons()->car();
                body = after.as_cons()->cdr();
            }
            Val bcur = bindings;
            while (bcur.is_cons()) {
                Val bf = bcur.as_cons()->car();
                if (bf.is_cons()) {
                    if (bf.as_cons()->car().is_symbol() && bf.as_cons()->car().as_symbol() == target) {
                        shadowed = true;
                    }
                    if (bf.as_cons()->cdr().is_cons()) {
                        scan_var_usage(bf.as_cons()->cdr().as_cons()->car(), target, in_lambda, env, macro_as_lambda, u);
                    }
                }
                bcur = bcur.as_cons()->cdr();
            }
            if (!shadowed) {
                bool body_in_lam = in_lambda || (macro_as_lambda && is_named);
                Val cur = body;
                while (cur.is_cons()) {
                    scan_var_usage(cur.as_cons()->car(), target, body_in_lam, env, macro_as_lambda, u);
                    cur = cur.as_cons()->cdr();
                }
            }
            return;
        }
        if (h == S.let_star && rest.is_cons()) {
            Val bcur = rest.as_cons()->car();
            bool shadowed = false;
            while (bcur.is_cons()) {
                Val bf = bcur.as_cons()->car();
                if (bf.is_cons()) {
                    if (!shadowed && bf.as_cons()->cdr().is_cons()) {
                        scan_var_usage(bf.as_cons()->cdr().as_cons()->car(), target, in_lambda, env, macro_as_lambda, u);
                    }
                    if (bf.as_cons()->car().is_symbol() && bf.as_cons()->car().as_symbol() == target) {
                        shadowed = true;
                    }
                }
                bcur = bcur.as_cons()->cdr();
            }
            if (!shadowed) {
                Val cur = rest.as_cons()->cdr();
                while (cur.is_cons()) {
                    scan_var_usage(cur.as_cons()->car(), target, in_lambda, env, macro_as_lambda, u);
                    cur = cur.as_cons()->cdr();
                }
            }
            return;
        }
        if ((h == S.letrec || h == S.letrec_star) && rest.is_cons()) {
            Val bcur = rest.as_cons()->car();
            while (bcur.is_cons()) {
                Val bf = bcur.as_cons()->car();
                if (bf.is_cons() && bf.as_cons()->car().is_symbol() && bf.as_cons()->car().as_symbol() == target) {
                    return;  // shadowed in both inits and body
                }
                bcur = bcur.as_cons()->cdr();
            }
            bcur = rest.as_cons()->car();
            while (bcur.is_cons()) {
                Val bf = bcur.as_cons()->car();
                if (bf.is_cons() && bf.as_cons()->cdr().is_cons()) {
                    scan_var_usage(bf.as_cons()->cdr().as_cons()->car(), target, in_lambda, env, macro_as_lambda, u);
                }
                bcur = bcur.as_cons()->cdr();
            }
            Val cur = rest.as_cons()->cdr();
            while (cur.is_cons()) {
                scan_var_usage(cur.as_cons()->car(), target, in_lambda, env, macro_as_lambda, u);
                cur = cur.as_cons()->cdr();
            }
            return;
        }
        if (h == S.define && rest.is_cons()) {
            Val target_spec = rest.as_cons()->car();
            Val val_rest = rest.as_cons()->cdr();
            if (target_spec.is_cons()) {
                Val fn_head = target_spec.as_cons()->car();
                Val formals = target_spec.as_cons()->cdr();
                bool shadowed = formals_contain(formals, target);
                while (fn_head.is_cons()) {
                    if (formals_contain(fn_head.as_cons()->cdr(), target)) shadowed = true;
                    fn_head = fn_head.as_cons()->car();
                }
                if (!shadowed) {
                    Val cur = val_rest;
                    while (cur.is_cons()) {
                        scan_var_usage(cur.as_cons()->car(), target, true, env, macro_as_lambda, u);
                        cur = cur.as_cons()->cdr();
                    }
                }
            } else if (val_rest.is_cons()) {
                scan_var_usage(val_rest.as_cons()->car(), target, in_lambda, env, macro_as_lambda, u);
            }
            return;
        }
        if (h == S.define_class || h == S.define_method) {
            Val cur = rest;
            while (cur.is_cons()) {
                scan_var_usage(cur.as_cons()->car(), target, true, env, macro_as_lambda, u);
                cur = cur.as_cons()->cdr();
            }
            return;
        }
        // Macro calls may expand into lambdas/closures (e.g. `no-grad`, `for`, `while`).
        if (macro_as_lambda && env) {
            Val maybe_mac;
            if (env->lookup(h, maybe_mac) && maybe_mac.is_macro()) {
                Val cur = rest;
                while (cur.is_cons()) {
                    scan_var_usage(cur.as_cons()->car(), target, true, env, macro_as_lambda, u);
                    cur = cur.as_cons()->cdr();
                }
                return;
            }
        }
    }

    Val cur = expr;
    while (cur.is_cons()) {
        scan_var_usage(cur.as_cons()->car(), target, in_lambda, env, macro_as_lambda, u);
        cur = cur.as_cons()->cdr();
    }
}

bool var_needs_box(const Val& body_list, SymbolObj* sym, EnvObj* env) {
    VarUsage u;
    Val cur = body_list;
    while (cur.is_cons()) {
        scan_var_usage(cur.as_cons()->car(), sym, false, env, true, u);
        if (u.mutated && u.used_in_inner_lambda) return true;
        cur = cur.as_cons()->cdr();
    }
    return false;
}

bool var_used_in_lambda(const Val& body_list, SymbolObj* sym, EnvObj* env) {
    VarUsage u;
    Val cur = body_list;
    while (cur.is_cons()) {
        scan_var_usage(cur.as_cons()->car(), sym, false, env, false, u);
        if (u.used_in_inner_lambda) return true;
        cur = cur.as_cons()->cdr();
    }
    return false;
}

// Check if a named-let loop variable ONLY appears as tail-position calls of exact arity.
bool check_tail_only_loop(const Val& expr, SymbolObj* loop_sym, size_t arity, bool in_tail);

bool check_tail_only_seq(const Val& seq, SymbolObj* loop_sym, size_t arity, bool in_tail) {
    Val cur = seq;
    while (cur.is_cons()) {
        bool is_last = cur.as_cons()->cdr().is_nil();
        if (!check_tail_only_loop(cur.as_cons()->car(), loop_sym, arity, in_tail && is_last)) {
            return false;
        }
        cur = cur.as_cons()->cdr();
    }
    return true;
}

bool check_tail_only_loop(const Val& expr, SymbolObj* loop_sym, size_t arity, bool in_tail) {
    const auto& S = syms();
    if (expr.is_symbol()) {
        SymbolObj* s = expr.as_symbol();
        if (s == loop_sym) return false;
        std::vector<SymbolObj*> parts;
        if (split_dotted_symbol(s, parts) && parts[0] == loop_sym) return false;
        return true;
    }
    if (!expr.is_cons()) return true;

    Val head = expr.as_cons()->car();
    Val rest = expr.as_cons()->cdr();

    if (head.is_symbol()) {
        SymbolObj* h = head.as_symbol();
        if (h == loop_sym) {
            if (!in_tail) return false;
            size_t cnt = 0;
            Val cur = rest;
            while (cur.is_cons()) {
                if (!check_tail_only_loop(cur.as_cons()->car(), loop_sym, arity, false)) return false;
                ++cnt;
                cur = cur.as_cons()->cdr();
            }
            return cur.is_nil() && cnt == arity;
        }
        if (h == S.quote) return true;
        if (h == S.if_s) {
            auto items = list_to_vec(rest, "if");
            if (items.size() < 2 || items.size() > 3) return false;
            if (!check_tail_only_loop(items[0], loop_sym, arity, false)) return false;
            if (!check_tail_only_loop(items[1], loop_sym, arity, in_tail)) return false;
            if (items.size() == 3 && !check_tail_only_loop(items[2], loop_sym, arity, in_tail)) return false;
            return true;
        }
        if (h == S.begin) {
            return check_tail_only_seq(rest, loop_sym, arity, in_tail);
        }
        if (h == S.when_s || h == S.unless_s) {
            if (!rest.is_cons()) return false;
            if (!check_tail_only_loop(rest.as_cons()->car(), loop_sym, arity, false)) return false;
            return check_tail_only_seq(rest.as_cons()->cdr(), loop_sym, arity, in_tail);
        }
        if (h == S.and_s || h == S.or_s) {
            return check_tail_only_seq(rest, loop_sym, arity, in_tail);
        }
        if (h == S.cond) {
            Val cur = rest;
            while (cur.is_cons()) {
                Val cl = cur.as_cons()->car();
                if (!cl.is_cons()) return false;
                Val test = cl.as_cons()->car();
                Val acts = cl.as_cons()->cdr();
                if (!(test.is_symbol() && test.as_symbol() == S.else_s)) {
                    if (!check_tail_only_loop(test, loop_sym, arity, false)) return false;
                }
                if (acts.is_cons() && acts.as_cons()->car().is_symbol() &&
                    acts.as_cons()->car().as_symbol() == S.arrow) {
                    if (!check_tail_only_seq(acts.as_cons()->cdr(), loop_sym, arity, false)) return false;
                } else if (!check_tail_only_seq(acts, loop_sym, arity, in_tail)) {
                    return false;
                }
                cur = cur.as_cons()->cdr();
            }
            return true;
        }
        if (h == S.let && rest.is_cons()) {
            Val first = rest.as_cons()->car();
            Val after = rest.as_cons()->cdr();
            if (first.is_symbol()) {
                // nested named let
                if (first.as_symbol() == loop_sym) return true;  // shadowed
                if (!after.is_cons()) return false;
                Val bcur = after.as_cons()->car();
                while (bcur.is_cons()) {
                    Val bf = bcur.as_cons()->car();
                    if (bf.is_cons() && bf.as_cons()->cdr().is_cons()) {
                        if (!check_tail_only_loop(bf.as_cons()->cdr().as_cons()->car(), loop_sym, arity, false))
                            return false;
                    }
                    bcur = bcur.as_cons()->cdr();
                }
                // inside nested named let, not directly tail of outer loop unless we allow — conservative: false if used
                return check_tail_only_seq(after.as_cons()->cdr(), loop_sym, arity, false);
            }
            bool shadowed = false;
            Val bcur = first;
            while (bcur.is_cons()) {
                Val bf = bcur.as_cons()->car();
                if (bf.is_cons()) {
                    if (bf.as_cons()->car().is_symbol() && bf.as_cons()->car().as_symbol() == loop_sym) {
                        shadowed = true;
                    }
                    if (bf.as_cons()->cdr().is_cons()) {
                        if (!check_tail_only_loop(bf.as_cons()->cdr().as_cons()->car(), loop_sym, arity, false))
                            return false;
                    }
                }
                bcur = bcur.as_cons()->cdr();
            }
            return shadowed || check_tail_only_seq(after, loop_sym, arity, in_tail);
        }
        if (h == S.let_star && rest.is_cons()) {
            bool shadowed = false;
            Val bcur = rest.as_cons()->car();
            while (bcur.is_cons()) {
                Val bf = bcur.as_cons()->car();
                if (bf.is_cons()) {
                    if (!shadowed && bf.as_cons()->cdr().is_cons()) {
                        if (!check_tail_only_loop(bf.as_cons()->cdr().as_cons()->car(), loop_sym, arity, false))
                            return false;
                    }
                    if (bf.as_cons()->car().is_symbol() && bf.as_cons()->car().as_symbol() == loop_sym) {
                        shadowed = true;
                    }
                }
                bcur = bcur.as_cons()->cdr();
            }
            return shadowed || check_tail_only_seq(rest.as_cons()->cdr(), loop_sym, arity, in_tail);
        }
        if ((h == S.lambda || h == S.lambda_u) && rest.is_cons()) {
            if (formals_contain(rest.as_cons()->car(), loop_sym)) return true;
            return check_tail_only_seq(rest.as_cons()->cdr(), loop_sym, arity, false);
        }
        if (h == S.set || h == S.setq || h == S.define) {
            // Check all subexpressions in non-tail position
            return check_tail_only_seq(rest, loop_sym, arity, false);
        }
    }

    // Normal call: neither operator nor args are in tail position
    return check_tail_only_seq(expr, loop_sym, arity, false);
}

// ==================== Bytecode Compiler ====================

struct LocalSlot {
    SymbolObj* name;
    uint16_t slot;
    bool is_boxed;
    size_t debug_idx;
};

struct LoopTarget {
    SymbolObj* name;
    uint16_t first_slot;
    uint16_t arity;
    size_t start_ip;
};

class Compiler {
public:
    Compiler(Compiler* parent, EnvObj* compile_env, bool is_method, bool is_top_level = false)
        : parent_(parent),
          compile_env_(compile_env),
          proto_(make_rc<ProtoObj>()),
          is_top_level_(is_top_level) {
        proto_->is_method = is_method;
    }

    Rc<ProtoObj> compile_body_fn(const std::vector<SymbolObj*>& params,
                                 SymbolObj* rest_param,
                                 const Val& body,
                                 const std::string& name,
                                 const std::string& doc,
                                 const std::string& source_file) {
        proto_->name = name;
        proto_->doc = doc;
        proto_->source_file = source_file;
        if (body.is_cons() && body.as_cons()->line() > 0) {
            proto_->source_line = body.as_cons()->line();
            current_line_ = proto_->source_line;
        }
        proto_->param_names = params;
        proto_->rest_name = rest_param;
        proto_->source_body = body;
        proto_->num_params = static_cast<uint16_t>(params.size());
        proto_->has_rest = (rest_param != nullptr);

        // Declare fixed params
        for (SymbolObj* p : params) {
            bool box = var_needs_box(body, p, compile_env_);
            uint16_t s = add_local(p, box);
            if (box) emit(Op::BOX_LOCAL, s);
        }
        if (rest_param) {
            bool box = var_needs_box(body, rest_param, compile_env_);
            uint16_t s = add_local(rest_param, box);
            if (box) emit(Op::BOX_LOCAL, s);
        }

        compile_seq(body, true);
        emit(Op::RETURN);
        pop_locals(0);
        proto_->num_locals = max_locals_;
        return proto_;
    }

    Rc<ProtoObj> compile_single_expr(const Val& expr) {
        proto_->source_file = current_source_file();
        if (expr.is_cons() && expr.as_cons()->line() > 0) {
            proto_->source_line = expr.as_cons()->line();
            current_line_ = proto_->source_line;
        }
        compile_expr(expr, true);
        emit(Op::RETURN);
        pop_locals(0);
        proto_->num_locals = max_locals_;
        return proto_;
    }

private:
    uint16_t add_local(SymbolObj* sym, bool is_boxed) {
        uint16_t s = next_slot_++;
        if (next_slot_ > max_locals_) max_locals_ = next_slot_;
        size_t dbg_idx = proto_->local_debug.size();
        uint32_t pc = static_cast<uint32_t>(proto_->code.size());
        proto_->local_debug.push_back(LocalDebugInfo{sym, s, pc, 0xFFFFFFFFu, is_boxed});
        locals_.push_back(LocalSlot{sym, s, is_boxed, dbg_idx});
        return s;
    }

    void pop_locals(size_t target_size) {
        uint32_t pc = static_cast<uint32_t>(proto_->code.size());
        for (size_t i = target_size; i < locals_.size(); ++i) {
            proto_->local_debug[locals_[i].debug_idx].end_pc = pc;
        }
        locals_.resize(target_size);
    }

    int find_local(SymbolObj* sym) const {
        for (int i = static_cast<int>(locals_.size()) - 1; i >= 0; --i) {
            if (locals_[i].name == sym) return i;
        }
        return -1;
    }

    // Resolve an upvalue recursively through enclosing Compiler frames.
    // Returns index into proto_->upvalues, or -1 if free (global/field).
    int resolve_upvalue(SymbolObj* sym, bool& out_boxed) {
        if (!parent_) return -1;
        int loc = parent_->find_local(sym);
        if (loc >= 0) {
            const auto& l = parent_->locals_[loc];
            out_boxed = l.is_boxed;
            return add_upvalue(sym, l.slot, true, l.is_boxed);
        }
        bool parent_boxed = false;
        int up = parent_->resolve_upvalue(sym, parent_boxed);
        if (up >= 0) {
            out_boxed = parent_boxed;
            return add_upvalue(sym, static_cast<uint16_t>(up), false, parent_boxed);
        }
        return -1;
    }

    int add_upvalue(SymbolObj* sym, uint16_t idx, bool from_local, bool is_boxed) {
        for (size_t i = 0; i < proto_->upvalues.size(); ++i) {
            const auto& u = proto_->upvalues[i];
            if (u.index == idx && u.from_local == from_local) {
                return static_cast<int>(i);
            }
        }
        proto_->upvalues.push_back(UpvalueDesc{idx, from_local, is_boxed});
        proto_->upvalue_names.push_back(sym);
        return static_cast<int>(proto_->upvalues.size() - 1);
    }

    uint16_t add_const(Val v) {
        for (size_t i = 0; i < proto_->constants.size(); ++i) {
            if (proto_->constants[i].eq(v)) return static_cast<uint16_t>(i);
        }
        proto_->constants.push_back(std::move(v));
        return static_cast<uint16_t>(proto_->constants.size() - 1);
    }

    uint16_t add_global(SymbolObj* sym) {
        for (size_t i = 0; i < proto_->global_caches.size(); ++i) {
            if (proto_->global_caches[i].sym == sym) return static_cast<uint16_t>(i);
        }
        proto_->global_caches.push_back(GlobalCache{sym, nullptr, nullptr, 0, 0, 0});
        return static_cast<uint16_t>(proto_->global_caches.size() - 1);
    }

    bool is_in_method_scope() const {
        for (const Compiler* c = this; c != nullptr; c = c->parent_) {
            if (c->proto_->is_method) return true;
        }
        return false;
    }

    void mark_enclosing_method_uses_super() {
        for (Compiler* c = this; c != nullptr; c = c->parent_) {
            if (c->proto_->is_method) {
                c->proto_->uses_super = true;
                return;
            }
        }
    }

    size_t emit(Op op, uint16_t b = 0, uint8_t a = 0) {
        proto_->code.push_back(encode_op(op, b, a));
        proto_->pc_to_source.push_back(current_source_id_);
        proto_->pc_to_line.push_back(current_line_);
        return proto_->code.size() - 1;
    }

    size_t emit_s16(Op op, int16_t b, uint8_t a = 0) {
        proto_->code.push_back(encode_op_s16(op, b, a));
        proto_->pc_to_source.push_back(current_source_id_);
        proto_->pc_to_line.push_back(current_line_);
        return proto_->code.size() - 1;
    }

    int32_t record_source_expr(const Val& expr) {
        std::string s = expr.to_repr();
        if (s.size() > 240) {
            s.resize(237);
            s += "...";
        }
        int32_t id = static_cast<int32_t>(proto_->source_exprs.size());
        proto_->source_exprs.push_back(std::move(s));
        return id;
    }

    struct SourceScope {
        Compiler& comp;
        int32_t prev_id;
        uint32_t prev_line;
        SourceScope(Compiler& c, const Val& expr)
            : comp(c), prev_id(c.current_source_id_), prev_line(c.current_line_) {
            comp.current_source_id_ = comp.record_source_expr(expr);
            if (expr.is_cons() && expr.as_cons()->line() > 0) {
                comp.current_line_ = expr.as_cons()->line();
            }
        }
        ~SourceScope() {
            comp.current_source_id_ = prev_id;
            comp.current_line_ = prev_line;
        }
    };

    void patch_jump(size_t jump_idx) {
        int32_t offset = static_cast<int32_t>(proto_->code.size()) - static_cast<int32_t>(jump_idx + 1);
        if (offset < -32768 || offset > 32767) {
            throw LispError("compiler: jump offset overflow");
        }
        uint32_t orig = proto_->code[jump_idx];
        proto_->code[jump_idx] = encode_op_s16(decode_op(orig), static_cast<int16_t>(offset), decode_a(orig));
    }

    bool is_unshadowed_global(SymbolObj* sym) {
        if (find_local(sym) >= 0) return false;
        bool dummy = false;
        if (resolve_upvalue(sym, dummy) >= 0) return false;
        return !is_in_method_scope();
    }

    void emit_var_get(SymbolObj* sym) {
        const auto& S = syms();
        if (sym == S.super_s || sym == S.eval_s || sym == S.break_s) {
            mark_enclosing_method_uses_super();
        }
        int loc = find_local(sym);
        if (loc >= 0) {
            const auto& l = locals_[loc];
            emit(l.is_boxed ? Op::GET_LOCAL_BOX : Op::GET_LOCAL, l.slot);
            return;
        }
        bool boxed = false;
        int up = resolve_upvalue(sym, boxed);
        if (up >= 0) {
            emit(boxed ? Op::GET_UPVAL_BOX : Op::GET_UPVAL, static_cast<uint16_t>(up));
            return;
        }
        uint16_t g = add_global(sym);
        emit(is_in_method_scope() ? Op::GET_METHOD_VAR : Op::GET_GLOBAL, g);
    }

    void emit_var_set(SymbolObj* sym, bool pop_after) {
        const auto& S = syms();
        if (sym == S.super_s) {
            mark_enclosing_method_uses_super();
        }
        int loc = find_local(sym);
        if (loc >= 0) {
            const auto& l = locals_[loc];
            if (l.is_boxed) {
                emit(pop_after ? Op::SET_LOCAL_BOX_POP : Op::SET_LOCAL_BOX, l.slot);
            } else {
                emit(pop_after ? Op::SET_LOCAL_POP : Op::SET_LOCAL, l.slot);
            }
            return;
        }
        bool boxed = false;
        int up = resolve_upvalue(sym, boxed);
        if (up >= 0) {
            if (!boxed) {
                throw LispError("compiler internal error: mutating unboxed upvalue " + sym->name());
            }
            emit(pop_after ? Op::SET_UPVAL_BOX_POP : Op::SET_UPVAL_BOX, static_cast<uint16_t>(up));
            return;
        }
        uint16_t g = add_global(sym);
        emit(is_in_method_scope() ? Op::SET_METHOD_VAR : Op::SET_GLOBAL, g);
        if (pop_after) emit(Op::POP);
    }

    bool is_local_scope() const {
        return !is_top_level_ || parent_ != nullptr || local_scope_depth_ > 0;
    }

    bool is_unshadowed_syntax(SymbolObj* sym) {
        if (find_local(sym) >= 0) return false;
        bool dummy = false;
        if (resolve_upvalue(sym, dummy) >= 0) return false;
        return true;
    }

    struct ScopeDepthGuard {
        int& depth;
        explicit ScopeDepthGuard(int& d) : depth(d) { ++depth; }
        ~ScopeDepthGuard() { --depth; }
    };

    bool try_expand_macro(const Val& expr, Val& out_expanded) {
        if (!expr.is_cons() || !expr.as_cons()->car().is_symbol()) return false;
        SymbolObj* h = expr.as_cons()->car().as_symbol();
        if (!compile_env_ || !is_unshadowed_syntax(h)) return false;

        Val maybe_mac;
        if (!compile_env_->lookup(h, maybe_mac) || !maybe_mac.is_macro()) return false;

        MacroObj* m = maybe_mac.as_macro();
        Val ctx_val = Val::make_bool(false);
        if (is_local_scope() || !locals_.empty() || !pending_define_names_.empty()) {
            ctx_val = make_dict();
            auto* cm = ctx_val.as_dict();
            cm->set_sym("fn-name", make_string(proto_->name));
            cm->set_sym("is-method", Val::make_bool(proto_->is_method));
            std::vector<Val> pvals;
            size_t skip = proto_->is_method ? 2 : 0;  // skip implicit self/super
            for (size_t pi = skip; pi < proto_->param_names.size(); ++pi) {
                pvals.push_back(Val::borrow(proto_->param_names[pi]));
            }
            cm->set_sym("params", vec_to_list(pvals));
            cm->set_sym("rest-param", proto_->rest_name ? Val::borrow(proto_->rest_name) : Val::make_bool(false));
            std::vector<Val> lvals;
            std::unordered_set<SymbolObj*> seen_l;
            for (SymbolObj* pn : pending_define_names_) {
                if (pn && seen_l.insert(pn).second) {
                    lvals.push_back(Val::borrow(pn));
                }
            }
            for (const Compiler* cc = this; cc != nullptr; cc = cc->parent_) {
                for (const auto& ls : cc->locals_) {
                    if (ls.name && seen_l.insert(ls.name).second) {
                        lvals.push_back(Val::borrow(ls.name));
                    }
                }
            }
            cm->set_sym("locals", vec_to_list(lvals));
        }

        Val prev_ctx = g_compile_macro_context;
        struct CtxGuard {
            Val prev;
            ~CtxGuard() { g_compile_macro_context = std::move(prev); }
        } ctx_guard{std::move(prev_ctx)};
        g_compile_macro_context = std::move(ctx_val);

        out_expanded = expand_macro(m, expr.as_cons()->cdr());
        return true;
    }

    struct InternalDef {
        bool is_class = false;
        bool is_fn = false;
        SymbolObj* name = nullptr;
        Val raw_form;
        Val rhs_expr;
        Val formals;
        Val fn_body;
        std::string fn_doc;
        uint16_t slot = 0;
    };

    bool parse_internal_def_form(const Val& form, InternalDef& out) {
        const auto& S = syms();
        if (!form.is_cons() || !form.as_cons()->car().is_symbol()) return false;
        SymbolObj* h = form.as_cons()->car().as_symbol();
        Val rest = form.as_cons()->cdr();

        if (h == S.define && is_unshadowed_syntax(h)) {
            if (!rest.is_cons()) throw LispError("define: missing target");
            Val target = rest.as_cons()->car();
            Val val_rest = rest.as_cons()->cdr();
            out = InternalDef{};
            out.raw_form = form;
            if (target.is_symbol()) {
                auto items = list_to_vec(val_rest, "define");
                if (items.size() != 1 && items.size() != 2) {
                    throw LispError("define: expects (define symbol expr [\"docstring\"])");
                }
                if (items.size() == 2 && !items[1].is_string()) {
                    throw LispError("define: 3rd argument must be a docstring");
                }
                out.is_fn = false;
                out.name = target.as_symbol();
                out.rhs_expr = items[0];
                return true;
            }
            if (target.is_cons()) {
                Val fn_head = target.as_cons()->car();
                Val formals = target.as_cons()->cdr();
                Val body = val_rest;
                if (!body.is_cons()) throw LispError("define: empty function body");
                std::string fdoc = extract_doc_vm(body);
                while (fn_head.is_cons()) {
                    body = make_cons(make_cons(Val::borrow(S.lambda), make_cons(formals, body)), Val::nil());
                    formals = fn_head.as_cons()->cdr();
                    fn_head = fn_head.as_cons()->car();
                }
                if (!fn_head.is_symbol()) {
                    throw LispError("define: function name must be a symbol");
                }
                out.is_fn = true;
                out.name = fn_head.as_symbol();
                out.formals = formals;
                out.fn_body = body;
                out.fn_doc = std::move(fdoc);
                return true;
            }
            throw LispError("define: invalid target");
        }

        if (h == S.define_class && is_unshadowed_syntax(h)) {
            if (!rest.is_cons() || !rest.as_cons()->car().is_symbol()) {
                throw LispError("define-class: class name must be a symbol");
            }
            out = InternalDef{};
            out.is_class = true;
            out.name = rest.as_cons()->car().as_symbol();
            out.raw_form = form;
            return true;
        }
        return false;
    }

    void emit_internal_def_init(const InternalDef& d) {
        SourceScope src_scope(*this, d.raw_form);
        if (d.is_class) {
            if (is_in_method_scope()) mark_enclosing_method_uses_super();
            // a = 3: bit 0 = return defined ClassObj, bit 1 = build frame env for lexical captures
            emit(Op::EXEC_SPECIAL, add_const(d.raw_form), 3);
            emit(Op::SET_LOCAL_BOX_POP, d.slot);
        } else if (d.is_fn) {
            std::vector<SymbolObj*> params;
            SymbolObj* rest_param = nullptr;
            parse_formals_vm(d.formals, params, rest_param, "define");
            Compiler sub(this, compile_env_, false, false);
            Rc<ProtoObj> sub_proto = sub.compile_body_fn(
                params, rest_param, d.fn_body, d.name->name(), d.fn_doc, current_source_file());
            uint16_t cidx = add_const(Val::from_rc(std::move(sub_proto)));
            emit(Op::CLOSURE, cidx);
            emit(Op::SET_LOCAL_BOX_POP, d.slot);
        } else {
            compile_expr(d.rhs_expr, false);
            emit(Op::SET_LOCAL_BOX_POP, d.slot);
        }
    }

    void compile_define_form(const Val& rest) {
        const auto& S = syms();
        if (!rest.is_cons()) throw LispError("define: missing target");
        Val target = rest.as_cons()->car();
        Val val_rest = rest.as_cons()->cdr();

        if (target.is_symbol()) {
            auto items = list_to_vec(val_rest, "define");
            if (items.size() != 1 && items.size() != 2) {
                throw LispError("define: expects (define symbol expr [\"docstring\"])");
            }
            Val doc_val = Val::make_bool(false);
            if (items.size() == 2) {
                if (!items[1].is_string()) {
                    throw LispError("define: 3rd argument must be a docstring");
                }
                doc_val = items[1];
            }
            compile_expr(items[0], false);
            uint16_t cidx = add_const(make_cons(target, doc_val));
            emit(Op::DEFINE_GLOBAL, cidx);
            return;
        }

        if (target.is_cons()) {
            Val fn_head = target.as_cons()->car();
            Val formals = target.as_cons()->cdr();
            Val body = val_rest;
            if (!body.is_cons()) throw LispError("define: empty function body");
            std::string fdoc = extract_doc_vm(body);
            while (fn_head.is_cons()) {
                body = make_cons(make_cons(Val::borrow(S.lambda), make_cons(formals, body)), Val::nil());
                formals = fn_head.as_cons()->cdr();
                fn_head = fn_head.as_cons()->car();
            }
            if (!fn_head.is_symbol()) {
                throw LispError("define: function name must be a symbol");
            }
            SymbolObj* fn_sym = fn_head.as_symbol();
            std::vector<SymbolObj*> params;
            SymbolObj* rest_param = nullptr;
            parse_formals_vm(formals, params, rest_param, "define");
            Compiler sub(this, compile_env_, false, false);
            Rc<ProtoObj> sub_proto = sub.compile_body_fn(
                params, rest_param, body, fn_sym->name(), fdoc, current_source_file());
            uint16_t pidx = add_const(Val::from_rc(std::move(sub_proto)));
            emit(Op::CLOSURE, pidx);
            uint16_t sidx = add_const(make_cons(Val::borrow(fn_sym), Val::make_bool(false)));
            emit(Op::DEFINE_GLOBAL, sidx);
            return;
        }

        throw LispError("define: invalid target");
    }

    void compile_seq(const Val& seq, bool in_tail) {
        if (seq.is_nil()) {
            emit(Op::OP_VOID);
            return;
        }
        if (!is_local_scope()) {
            Val cur = seq;
            while (cur.is_cons()) {
                bool is_last = cur.as_cons()->cdr().is_nil();
                compile_expr(cur.as_cons()->car(), in_tail && is_last);
                if (!is_last) emit(Op::POP);
                cur = cur.as_cons()->cdr();
            }
            if (!cur.is_nil()) throw LispError("sequence: improper list");
            return;
        }

        // In local scopes, support R5RS/R7RS internal `define` (including mutually recursive
        // leading definitions and mid-body definitions) and local `define-class`.
        const auto& S = syms();
        std::vector<Val> queue;
        {
            Val cur = seq;
            while (cur.is_cons()) {
                queue.push_back(cur.as_cons()->car());
                cur = cur.as_cons()->cdr();
            }
            if (!cur.is_nil()) throw LispError("sequence: improper list");
        }

        std::vector<InternalDef> leading_defs;
        std::vector<Val> body_forms;
        size_t prev_pending_sz = pending_define_names_.size();
        struct PendingGuard {
            std::vector<SymbolObj*>& v;
            size_t prev_sz;
            ~PendingGuard() { v.resize(prev_sz); }
        } pending_guard{pending_define_names_, prev_pending_sz};

        size_t qi = 0;
        while (qi < queue.size()) {
            Val f = queue[qi++];
            // Expand leading unshadowed macros once to detect macro-generated defines
            Val expanded;
            while (try_expand_macro(f, expanded)) {
                f = std::move(expanded);
            }
            // Splice leading unshadowed `(begin ...)` forms
            if (f.is_cons() && f.as_cons()->car().is_symbol() &&
                f.as_cons()->car().as_symbol() == S.begin &&
                is_unshadowed_syntax(S.begin)) {
                auto inner = list_to_vec(f.as_cons()->cdr(), "begin");
                queue.insert(queue.begin() + static_cast<ptrdiff_t>(qi), inner.begin(), inner.end());
                continue;
            }
            InternalDef d;
            if (parse_internal_def_form(f, d)) {
                pending_define_names_.push_back(d.name);
                leading_defs.push_back(std::move(d));
                continue;
            }
            // First non-definition expression ends the leading definition prefix;
            // keep `f` (already macro-expanded once) followed by remaining untouched forms.
            body_forms.push_back(std::move(f));
            while (qi < queue.size()) {
                body_forms.push_back(std::move(queue[qi++]));
            }
            break;
        }
        pending_define_names_.resize(prev_pending_sz);

        size_t prev_loc_sz = locals_.size();
        uint16_t prev_slot = next_slot_;
        std::unordered_map<SymbolObj*, uint16_t> seq_def_slots;

        auto alloc_seq_def_slot = [&](SymbolObj* sym) -> uint16_t {
            auto it = seq_def_slots.find(sym);
            if (it != seq_def_slots.end()) return it->second;
            uint16_t s = add_local(sym, true);
            emit(Op::OP_VOID);
            emit(Op::SET_LOCAL_POP, s);
            emit(Op::BOX_LOCAL, s);
            seq_def_slots[sym] = s;
            return s;
        };

        // 1. Pre-allocate boxed slots for all leading internal definitions (mutual recursion)
        for (auto& d : leading_defs) {
            d.slot = alloc_seq_def_slot(d.name);
        }
        // 2. Initialize each leading internal definition in order
        for (const auto& d : leading_defs) {
            emit_internal_def_init(d);
        }

        // 3. Compile remaining body forms (also allowing mid-sequence internal defines)
        if (body_forms.empty()) {
            emit(Op::OP_VOID);
        } else {
            for (size_t i = 0; i < body_forms.size(); ++i) {
                bool is_last = (i + 1 == body_forms.size());
                Val f = body_forms[i];
                // Expand macros before checking mid-sequence internal define
                Val expanded;
                while (try_expand_macro(f, expanded)) {
                    f = std::move(expanded);
                }
                InternalDef mid;
                if (parse_internal_def_form(f, mid)) {
                    mid.slot = alloc_seq_def_slot(mid.name);
                    emit_internal_def_init(mid);
                    if (is_last) emit(Op::OP_VOID);
                } else {
                    compile_expr(f, in_tail && is_last);
                    if (!is_last) emit(Op::POP);
                }
            }
        }

        if (!in_tail && next_slot_ > prev_slot) {
            emit_clear_scope(prev_slot, next_slot_);
        }
        pop_locals(prev_loc_sz);
        next_slot_ = prev_slot;
    }

    void compile_quasiquote(const Val& form, int depth) {
        const auto& S = syms();
        if (form.is_vector()) {
            const auto& elems = form.as_vector()->elems();
            // Build list then convert to vector
            Val as_list = vec_to_list(elems);
            compile_quasiquote(as_list, depth);
            emit(Op::LIST_TO_VEC);
            return;
        }
        if (!form.is_cons()) {
            emit_literal(form);
            return;
        }
        ConsObj* c = form.as_cons();
        if (c->car().is_symbol()) {
            SymbolObj* h = c->car().as_symbol();
            if (h == S.unquote) {
                if (depth == 1) {
                    compile_expr(c->cdr().as_cons()->car(), false);
                    return;
                }
                emit_literal(c->car());
                compile_quasiquote(c->cdr().as_cons()->car(), depth - 1);
                emit(Op::NIL);
                emit(Op::CONS2);
                emit(Op::CONS2);
                return;
            }
            if (h == S.quasiquote) {
                emit_literal(c->car());
                compile_quasiquote(c->cdr().as_cons()->car(), depth + 1);
                emit(Op::NIL);
                emit(Op::CONS2);
                emit(Op::CONS2);
                return;
            }
        }

        // Walk list collecting pieces for cons/append
        std::vector<std::pair<bool, Val>> parts;  // (is_splicing, expr)
        Val cur = form;
        while (cur.is_cons()) {
            Val el = cur.as_cons()->car();
            if (depth == 1 && el.is_cons() && el.as_cons()->car().is_symbol() &&
                el.as_cons()->car().as_symbol() == S.unquote_splicing) {
                parts.emplace_back(true, el.as_cons()->cdr().as_cons()->car());
            } else {
                parts.emplace_back(false, el);
            }
            cur = cur.as_cons()->cdr();
        }
        compile_qq_list(parts, 0, cur, depth);
    }

    void compile_qq_list(const std::vector<std::pair<bool, Val>>& parts, size_t idx, const Val& tail, int depth) {
        if (idx == parts.size()) {
            if (tail.is_nil()) emit(Op::NIL);
            else compile_quasiquote(tail, depth);
            return;
        }
        if (parts[idx].first) {
            compile_expr(parts[idx].second, false);          // list to splice
            compile_qq_list(parts, idx + 1, tail, depth);    // rest
            emit(Op::LIST_APPEND);                           // append(list, rest)
        } else {
            compile_quasiquote(parts[idx].second, depth);    // car
            compile_qq_list(parts, idx + 1, tail, depth);    // cdr
            emit(Op::CONS2);                                 // cons(car, cdr)
        }
    }

    void emit_literal(const Val& v) {
        if (v.is_nil()) { emit(Op::NIL); return; }
        if (v.is_void()) { emit(Op::OP_VOID); return; }
        if (v.is_bool()) { emit(v.as_bool() ? Op::OP_TRUE : Op::OP_FALSE); return; }
        if (v.is_int() && v.as_int() >= -32768 && v.as_int() <= 32767) {
            emit_s16(Op::INT16, static_cast<int16_t>(v.as_int()));
            return;
        }
        emit(Op::OP_CONST, add_const(v));
    }

    void compile_dot_chain(const std::vector<SymbolObj*>& parts, size_t count) {
        if (count == 1) {
            emit_var_get(parts[0]);
            return;
        }
        emit_literal(dot_get_builtin());
        compile_dot_chain(parts, count - 1);
        emit_literal(Val::borrow(parts[count - 1]));
        emit(Op::CALL, 2);
    }

    void compile_expr(const Val& expr, bool in_tail) {
        const auto& S = syms();

        if (!expr.is_cons()) {
            if (expr.is_symbol()) {
                SymbolObj* sym = expr.as_symbol();
                std::vector<SymbolObj*> parts;
                if (split_dotted_symbol(sym, parts)) {
                    compile_dot_chain(parts, parts.size());
                } else {
                    emit_var_get(sym);
                }
            } else {
                emit_literal(expr);
            }
            return;
        }

        SourceScope src_scope(*this, expr);
        Val head = expr.as_cons()->car();
        Val rest = expr.as_cons()->cdr();

        if (head.is_symbol()) {
            SymbolObj* h = head.as_symbol();

            // Check compile-time macro expansion if not locally shadowed!
            {
                Val expanded;
                if (try_expand_macro(expr, expanded)) {
                    compile_expr(expanded, in_tail);
                    return;
                }
            }

            if (h == S.define && is_unshadowed_syntax(h)) {
                compile_define_form(rest);
                return;
            }

            if ((h == S.define_class || h == S.define_method || h == S.define_macro ||
                 h == S.help || h == S.doc) && is_unshadowed_syntax(h)) {
                if (is_in_method_scope()) mark_enclosing_method_uses_super();
                uint8_t flags = (is_local_scope() || !locals_.empty() || is_in_method_scope()) ? 2 : 0;
                emit(Op::EXEC_SPECIAL, add_const(expr), flags);
                return;
            }

            if (h == S.quote) {
                auto items = list_to_vec(rest, "quote");
                if (items.size() != 1) throw LispError("quote: expects 1 argument");
                emit_literal(items[0]);
                return;
            }

            if (h == S.quasiquote) {
                auto items = list_to_vec(rest, "quasiquote");
                if (items.size() != 1) throw LispError("quasiquote: expects 1 argument");
                compile_quasiquote(items[0], 1);
                return;
            }

            if (h == S.if_s) {
                auto items = list_to_vec(rest, "if");
                if (items.size() != 2 && items.size() != 3) throw LispError("if: expects 2 or 3 arguments");
                compile_expr(items[0], false);
                size_t jf = emit_s16(Op::JUMP_IF_FALSE, 0);
                compile_expr(items[1], in_tail);
                if (in_tail) {
                    emit(Op::RETURN);
                    patch_jump(jf);
                    if (items.size() == 3) {
                        compile_expr(items[2], true);
                    } else {
                        emit(Op::OP_VOID);
                    }
                } else {
                    size_t je = emit_s16(Op::JUMP, 0);
                    patch_jump(jf);
                    if (items.size() == 3) {
                        compile_expr(items[2], false);
                    } else {
                        emit(Op::OP_VOID);
                    }
                    patch_jump(je);
                }
                return;
            }

            if (h == S.begin) {
                compile_seq(rest, in_tail);
                return;
            }

            if (h == S.when_s) {
                if (!rest.is_cons()) throw LispError("when: missing condition");
                compile_expr(rest.as_cons()->car(), false);
                size_t jf = emit_s16(Op::JUMP_IF_FALSE, 0);
                compile_seq(rest.as_cons()->cdr(), in_tail);
                size_t je = emit_s16(Op::JUMP, 0);
                patch_jump(jf);
                emit(Op::OP_VOID);
                patch_jump(je);
                return;
            }

            if (h == S.unless_s) {
                if (!rest.is_cons()) throw LispError("unless: missing condition");
                compile_expr(rest.as_cons()->car(), false);
                size_t jf = emit_s16(Op::JUMP_IF_FALSE, 0);
                emit(Op::OP_VOID);
                size_t je = emit_s16(Op::JUMP, 0);
                patch_jump(jf);
                compile_seq(rest.as_cons()->cdr(), in_tail);
                patch_jump(je);
                return;
            }

            if (h == S.and_s) {
                auto items = list_to_vec(rest, "and");
                if (items.empty()) { emit(Op::OP_TRUE); return; }
                std::vector<size_t> exits;
                for (size_t i = 0; i + 1 < items.size(); ++i) {
                    compile_expr(items[i], false);
                    exits.push_back(emit_s16(Op::JUMP_IF_FALSE_KEEP, 0));
                }
                compile_expr(items.back(), in_tail);
                for (size_t j : exits) patch_jump(j);
                return;
            }

            if (h == S.or_s) {
                auto items = list_to_vec(rest, "or");
                if (items.empty()) { emit(Op::OP_FALSE); return; }
                std::vector<size_t> exits;
                for (size_t i = 0; i + 1 < items.size(); ++i) {
                    compile_expr(items[i], false);
                    exits.push_back(emit_s16(Op::JUMP_IF_TRUE_KEEP, 0));
                }
                compile_expr(items.back(), in_tail);
                for (size_t j : exits) patch_jump(j);
                return;
            }

            if (h == S.set) {
                auto items = list_to_vec(rest, "set!");
                if (items.size() != 2 || !items[0].is_symbol()) {
                    throw LispError("set!: expects (set! symbol expr)");
                }
                SymbolObj* ts = items[0].as_symbol();
                std::vector<SymbolObj*> parts;
                if (split_dotted_symbol(ts, parts)) {
                    emit_literal(dot_set_builtin());
                    compile_dot_chain(parts, parts.size() - 1);
                    emit_literal(Val::borrow(parts.back()));
                    compile_expr(items[1], false);
                    emit(Op::CALL, 3);
                    emit(Op::POP);
                    emit(Op::OP_VOID);
                    return;
                }
                compile_expr(items[1], false);
                emit_var_set(ts, true);
                emit(Op::OP_VOID);
                return;
            }

            if (h == S.setq) {
                auto items = list_to_vec(rest, "setq");
                if (items.size() < 2 || (items.size() % 2) != 0) {
                    throw LispError("setq: expects one or more (symbol expr) pairs");
                }
                for (size_t i = 0; i < items.size(); i += 2) {
                    if (!items[i].is_symbol()) throw LispError("setq: target must be a symbol");
                    SymbolObj* ts = items[i].as_symbol();
                    bool is_last = (i + 2 == items.size());
                    std::vector<SymbolObj*> parts;
                    if (split_dotted_symbol(ts, parts)) {
                        emit_literal(dot_set_builtin());
                        compile_dot_chain(parts, parts.size() - 1);
                        emit_literal(Val::borrow(parts.back()));
                        compile_expr(items[i + 1], false);
                        emit(Op::CALL, 3);
                        if (!is_last) emit(Op::POP);
                    } else {
                        compile_expr(items[i + 1], false);
                        emit_var_set(ts, !is_last);
                    }
                }
                return;
            }

            if (h == S.lambda || h == S.lambda_u) {
                if (!rest.is_cons()) throw LispError("lambda: missing formals and body");
                Val formals = rest.as_cons()->car();
                Val body = rest.as_cons()->cdr();
                if (!body.is_cons()) throw LispError("lambda: empty body");
                std::string ldoc = extract_doc_vm(body);
                std::vector<SymbolObj*> params;
                SymbolObj* rest_param = nullptr;
                parse_formals_vm(formals, params, rest_param, "lambda");
                Compiler sub(this, compile_env_, false);
                Rc<ProtoObj> sub_proto = sub.compile_body_fn(params, rest_param, body, "", ldoc, current_source_file());
                uint16_t cidx = add_const(Val::from_rc(std::move(sub_proto)));
                emit(Op::CLOSURE, cidx);
                return;
            }

            if (h == S.let) {
                compile_let(rest, in_tail);
                return;
            }

            if (h == S.let_star) {
                compile_let_star(rest, in_tail);
                return;
            }

            if (h == S.letrec || h == S.letrec_star) {
                compile_letrec(rest, in_tail);
                return;
            }

            if (h == S.cond) {
                compile_cond(rest, in_tail);
                return;
            }

            if (h == S.case_s) {
                compile_case(rest, in_tail);
                return;
            }

            if (h == S.do_s) {
                compile_do(rest, in_tail);
                return;
            }

            if (h == S.try_s) {
                compile_try(rest, in_tail);
                return;
            }

            // Fast-path named-let tail jump (check_tail_only_seq already verified tail-only usage!)
            for (int li = static_cast<int>(loops_.size()) - 1; li >= 0; --li) {
                if (loops_[li].name == h) {
                    auto args = list_to_vec(rest, h->name().c_str());
                    if (args.size() == loops_[li].arity) {
                        for (const auto& a : args) compile_expr(a, false);
                        for (int k = static_cast<int>(args.size()) - 1; k >= 0; --k) {
                            emit(Op::SET_LOCAL_POP, static_cast<uint16_t>(loops_[li].first_slot + k));
                        }
                        int32_t offset = static_cast<int32_t>(loops_[li].start_ip) -
                                         static_cast<int32_t>(proto_->code.size() + 1);
                        emit_s16(Op::JUMP, static_cast<int16_t>(offset));
                        return;
                    }
                }
            }

            // Fast specialized primitive opcodes (only when unshadowed global!)
            if (try_compile_fast_prim(h, rest)) {
                return;
            }

            // Dotted method/callable-field call: `(obj.method args...)` or `(a.b.method args...)`
            {
                std::vector<SymbolObj*> parts;
                if (split_dotted_symbol(h, parts)) {
                    emit_literal(dot_call_builtin());
                    compile_dot_chain(parts, parts.size() - 1);
                    emit_literal(Val::borrow(parts.back()));
                    auto args = list_to_vec(rest, h->name().c_str());
                    for (const auto& a : args) {
                        compile_expr(a, false);
                    }
                    emit(in_tail ? Op::TAIL_CALL : Op::CALL, static_cast<uint16_t>(2 + args.size()));
                    return;
                }
            }
        }

        // Standard procedure call
        compile_expr(head, false);
        auto args = list_to_vec(rest, "procedure call");
        for (const auto& a : args) {
            compile_expr(a, false);
        }
        emit(in_tail ? Op::TAIL_CALL : Op::CALL, static_cast<uint16_t>(args.size()));
    }

    bool try_compile_fast_prim(SymbolObj* h, const Val& rest) {
        const auto& S = syms();
        if (!is_unshadowed_global(h)) return false;

        auto args = list_to_vec(rest, h->name().c_str());
        auto is_s16 = [](const Val& v) {
            return v.is_int() && v.as_int() >= -32768 && v.as_int() <= 32767;
        };

        if (args.size() == 1) {
            if (h == S.sub) { compile_expr(args[0], false); emit(Op::NEG1); return true; }
            if (h == S.not_s) { compile_expr(args[0], false); emit(Op::NOT1); return true; }
            if (h == S.zero_p) { compile_expr(args[0], false); emit(Op::ZERO_P1); return true; }
            if (h == S.null_p) { compile_expr(args[0], false); emit(Op::NULL_P1); return true; }
            if (h == S.car_s) { compile_expr(args[0], false); emit(Op::CAR1); return true; }
            if (h == S.cdr_s) { compile_expr(args[0], false); emit(Op::CDR1); return true; }
            return false;
        }
        auto get_unboxed_local = [&](const Val& v) -> int {
            if (!v.is_symbol()) return -1;
            int idx = find_local(v.as_symbol());
            if (idx >= 0 && !locals_[idx].is_boxed && locals_[idx].slot <= 255) {
                return static_cast<int>(locals_[idx].slot);
            }
            return -1;
        };

        if (args.size() == 2) {
            if (h == S.add) {
                int s0 = get_unboxed_local(args[0]);
                int s1 = get_unboxed_local(args[1]);
                if (s0 >= 0 && is_s16(args[1])) {
                    emit_s16(Op::ADD_LOCAL_IMM, static_cast<int16_t>(args[1].as_int()), static_cast<uint8_t>(s0));
                    return true;
                }
                if (s0 >= 0 && s1 >= 0) {
                    emit(Op::ADD_LOCAL_LOCAL, static_cast<uint16_t>(s1), static_cast<uint8_t>(s0));
                    return true;
                }
                if (is_s16(args[1])) {
                    compile_expr(args[0], false);
                    emit_s16(Op::ADD_IMM, static_cast<int16_t>(args[1].as_int()));
                    return true;
                }
                compile_expr(args[0], false);
                compile_expr(args[1], false);
                emit(Op::ADD2);
                return true;
            }
            if (h == S.sub) {
                int s0 = get_unboxed_local(args[0]);
                if (s0 >= 0 && is_s16(args[1])) {
                    emit_s16(Op::SUB_LOCAL_IMM, static_cast<int16_t>(args[1].as_int()), static_cast<uint8_t>(s0));
                    return true;
                }
                if (is_s16(args[1])) {
                    compile_expr(args[0], false);
                    emit_s16(Op::SUB_IMM, static_cast<int16_t>(args[1].as_int()));
                    return true;
                }
                compile_expr(args[0], false);
                compile_expr(args[1], false);
                emit(Op::SUB2);
                return true;
            }
            if (h == S.mul) {
                compile_expr(args[0], false);
                compile_expr(args[1], false);
                emit(Op::MUL2);
                return true;
            }
            if (h == S.div) {
                compile_expr(args[0], false);
                compile_expr(args[1], false);
                emit(Op::DIV2);
                return true;
            }
            if (h == S.lt) {
                int s0 = get_unboxed_local(args[0]);
                if (s0 >= 0 && is_s16(args[1])) {
                    emit_s16(Op::LT_LOCAL_IMM, static_cast<int16_t>(args[1].as_int()), static_cast<uint8_t>(s0));
                    return true;
                }
                if (is_s16(args[1])) {
                    compile_expr(args[0], false);
                    emit_s16(Op::LT_IMM, static_cast<int16_t>(args[1].as_int()));
                    return true;
                }
                compile_expr(args[0], false);
                compile_expr(args[1], false);
                emit(Op::LT2);
                return true;
            }
            if (h == S.le) { compile_expr(args[0], false); compile_expr(args[1], false); emit(Op::LE2); return true; }
            if (h == S.gt) { compile_expr(args[0], false); compile_expr(args[1], false); emit(Op::GT2); return true; }
            if (h == S.ge) { compile_expr(args[0], false); compile_expr(args[1], false); emit(Op::GE2); return true; }
            if (h == S.num_eq) {
                int s0 = get_unboxed_local(args[0]);
                if (s0 >= 0 && is_s16(args[1])) {
                    emit_s16(Op::EQ_LOCAL_IMM, static_cast<int16_t>(args[1].as_int()), static_cast<uint8_t>(s0));
                    return true;
                }
                if (is_s16(args[1])) {
                    compile_expr(args[0], false);
                    emit_s16(Op::EQ_IMM, static_cast<int16_t>(args[1].as_int()));
                    return true;
                }
                compile_expr(args[0], false);
                compile_expr(args[1], false);
                emit(Op::NUM_EQ2);
                return true;
            }
            if (h == S.cons_s) { compile_expr(args[0], false); compile_expr(args[1], false); emit(Op::CONS2); return true; }
            if (h == S.eq_p) { compile_expr(args[0], false); compile_expr(args[1], false); emit(Op::EQ_P2); return true; }
        }
        return false;
    }

    void emit_clear_scope(uint16_t first_slot, uint16_t end_slot) {
        while (first_slot < end_slot) {
            uint8_t chunk = static_cast<uint8_t>(std::min<uint16_t>(255, end_slot - first_slot));
            emit(Op::CLEAR_LOCALS, first_slot, chunk);
            first_slot += chunk;
        }
    }

    void compile_let(const Val& rest, bool in_tail) {
        if (!rest.is_cons()) throw LispError("let: missing bindings and body");
        Val first = rest.as_cons()->car();
        Val after = rest.as_cons()->cdr();

        SymbolObj* loop_name = nullptr;
        Val bindings_val;
        Val body;
        if (first.is_symbol()) {
            loop_name = first.as_symbol();
            if (!after.is_cons()) throw LispError("named let: missing bindings");
            bindings_val = after.as_cons()->car();
            body = after.as_cons()->cdr();
        } else {
            bindings_val = first;
            body = after;
        }
        if (!body.is_cons()) throw LispError("let: empty body");

        auto binding_forms = list_to_vec(bindings_val, "let bindings");
        std::vector<SymbolObj*> names;
        std::vector<Val> init_exprs;
        for (const auto& bf : binding_forms) {
            auto pair = list_to_vec(bf, "let binding");
            if (pair.size() != 2 || !pair[0].is_symbol()) {
                throw LispError("let: each binding must be (symbol expr)");
            }
            names.push_back(pair[0].as_symbol());
            init_exprs.push_back(pair[1]);
        }

        if (loop_name != nullptr) {
            // Fast loop optimization: compile tail-only named let to direct JUMP loop!
            bool any_var_captured = false;
            for (SymbolObj* nm : names) {
                if (var_used_in_lambda(body, nm, compile_env_)) { any_var_captured = true; break; }
            }
            if (!any_var_captured && check_tail_only_seq(body, loop_name, names.size(), true)) {
                size_t prev_loc_sz = locals_.size();
                uint16_t prev_slot = next_slot_;

                // Evaluate all initializers in outer scope
                for (const auto& ie : init_exprs) compile_expr(ie, false);
                uint16_t first_slot = next_slot_;
                for (SymbolObj* nm : names) add_local(nm, false);
                for (int i = static_cast<int>(names.size()) - 1; i >= 0; --i) {
                    emit(Op::SET_LOCAL_POP, static_cast<uint16_t>(first_slot + i));
                }

                size_t start_ip = proto_->code.size();
                loops_.push_back(LoopTarget{loop_name, first_slot, static_cast<uint16_t>(names.size()), start_ip});
                {
                    ScopeDepthGuard sg(local_scope_depth_);
                    compile_seq(body, in_tail);
                }
                loops_.pop_back();

                if (!in_tail && next_slot_ > prev_slot) {
                    emit_clear_scope(prev_slot, next_slot_);
                }
                pop_locals(prev_loc_sz);
                next_slot_ = prev_slot;
                return;
            }

            // General named let: desugar to boxed recursive closure
            size_t prev_loc_sz = locals_.size();
            uint16_t prev_slot = next_slot_;
            uint16_t lslot = add_local(loop_name, true);
            emit(Op::OP_VOID);
            emit(Op::SET_LOCAL_POP, lslot);
            emit(Op::BOX_LOCAL, lslot);

            Compiler sub(this, compile_env_, false);
            Rc<ProtoObj> sub_proto = sub.compile_body_fn(names, nullptr, body, loop_name->name(), "", current_source_file());
            uint16_t cidx = add_const(Val::from_rc(std::move(sub_proto)));
            emit(Op::CLOSURE, cidx);
            emit(Op::SET_LOCAL_BOX, lslot);  // leaves closure on stack as callee!
            for (const auto& ie : init_exprs) compile_expr(ie, false);
            emit(in_tail ? Op::TAIL_CALL : Op::CALL, static_cast<uint16_t>(init_exprs.size()));
            if (!in_tail && next_slot_ > prev_slot) {
                emit_clear_scope(prev_slot, next_slot_);
            }
            pop_locals(prev_loc_sz);
            next_slot_ = prev_slot;
            return;
        }

        // Standard parallel let
        size_t prev_loc_sz = locals_.size();
        uint16_t prev_slot = next_slot_;
        for (const auto& ie : init_exprs) compile_expr(ie, false);
        std::vector<uint16_t> slots;
        std::vector<bool> boxed;
        for (SymbolObj* nm : names) {
            bool b = var_needs_box(body, nm, compile_env_);
            slots.push_back(add_local(nm, b));
            boxed.push_back(b);
        }
        for (int i = static_cast<int>(names.size()) - 1; i >= 0; --i) {
            emit(Op::SET_LOCAL_POP, slots[i]);
            if (boxed[i]) emit(Op::BOX_LOCAL, slots[i]);
        }
        {
            ScopeDepthGuard sg(local_scope_depth_);
            compile_seq(body, in_tail);
        }
        if (!in_tail && next_slot_ > prev_slot) {
            emit_clear_scope(prev_slot, next_slot_);
        }
        pop_locals(prev_loc_sz);
        next_slot_ = prev_slot;
    }

    void compile_let_star(const Val& rest, bool in_tail) {
        if (!rest.is_cons()) throw LispError("let*: missing bindings and body");
        auto binding_forms = list_to_vec(rest.as_cons()->car(), "let* bindings");
        Val body = rest.as_cons()->cdr();
        if (!body.is_cons()) throw LispError("let*: empty body");

        size_t prev_loc_sz = locals_.size();
        uint16_t prev_slot = next_slot_;

        for (size_t i = 0; i < binding_forms.size(); ++i) {
            auto pair = list_to_vec(binding_forms[i], "let* binding");
            if (pair.size() != 2 || !pair[0].is_symbol()) {
                throw LispError("let*: each binding must be (symbol expr)");
            }
            compile_expr(pair[1], false);
            SymbolObj* nm = pair[0].as_symbol();
            // Check usage in remaining initializers and body
            Val rem = body;
            for (int j = static_cast<int>(binding_forms.size()) - 1; j > static_cast<int>(i); --j) {
                auto jp = list_to_vec(binding_forms[j], "let*");
                rem = make_cons(jp[1], rem);
            }
            bool b = var_needs_box(rem, nm, compile_env_);
            uint16_t s = add_local(nm, b);
            emit(Op::SET_LOCAL_POP, s);
            if (b) emit(Op::BOX_LOCAL, s);
        }

        {
            ScopeDepthGuard sg(local_scope_depth_);
            compile_seq(body, in_tail);
        }
        if (!in_tail && next_slot_ > prev_slot) {
            emit_clear_scope(prev_slot, next_slot_);
        }
        pop_locals(prev_loc_sz);
        next_slot_ = prev_slot;
    }

    void compile_letrec(const Val& rest, bool in_tail) {
        if (!rest.is_cons()) throw LispError("letrec: missing bindings and body");
        auto binding_forms = list_to_vec(rest.as_cons()->car(), "letrec bindings");
        Val body = rest.as_cons()->cdr();
        if (!body.is_cons()) throw LispError("letrec: empty body");

        size_t prev_loc_sz = locals_.size();
        uint16_t prev_slot = next_slot_;

        std::vector<SymbolObj*> names;
        std::vector<Val> init_exprs;
        std::vector<uint16_t> slots;
        for (const auto& bf : binding_forms) {
            auto pair = list_to_vec(bf, "letrec binding");
            if (pair.size() != 2 || !pair[0].is_symbol()) {
                throw LispError("letrec: each binding must be (symbol expr)");
            }
            names.push_back(pair[0].as_symbol());
            init_exprs.push_back(pair[1]);
            uint16_t s = add_local(pair[0].as_symbol(), true);  // always boxed for mutual recursion
            slots.push_back(s);
            emit(Op::OP_VOID);
            emit(Op::SET_LOCAL_POP, s);
            emit(Op::BOX_LOCAL, s);
        }

        for (size_t i = 0; i < names.size(); ++i) {
            compile_expr(init_exprs[i], false);
            emit(Op::SET_LOCAL_BOX_POP, slots[i]);
        }

        {
            ScopeDepthGuard sg(local_scope_depth_);
            compile_seq(body, in_tail);
        }
        if (!in_tail && next_slot_ > prev_slot) {
            emit_clear_scope(prev_slot, next_slot_);
        }
        pop_locals(prev_loc_sz);
        next_slot_ = prev_slot;
    }

    void compile_cond(const Val& rest, bool in_tail) {
        const auto& S = syms();
        auto clauses = list_to_vec(rest, "cond");
        std::vector<size_t> end_jumps;
        bool has_else = false;

        for (const auto& cl : clauses) {
            if (!cl.is_cons()) throw LispError("cond: clause must be a list");
            Val test = cl.as_cons()->car();
            Val acts = cl.as_cons()->cdr();
            if (test.is_symbol() && test.as_symbol() == S.else_s) {
                compile_seq(acts, in_tail);
                has_else = true;
                break;
            }
            compile_expr(test, false);
            if (acts.is_nil()) {
                end_jumps.push_back(emit_s16(Op::JUMP_IF_TRUE_KEEP, 0));
            } else if (acts.is_cons() && acts.as_cons()->car().is_symbol() &&
                       acts.as_cons()->car().as_symbol() == S.arrow) {
                auto ar = list_to_vec(acts.as_cons()->cdr(), "cond =>");
                if (ar.size() != 1) throw LispError("cond =>: expects 1 recipient");
                // Save test result in a temporary slot
                uint16_t tmp = next_slot_++;
                if (next_slot_ > max_locals_) max_locals_ = next_slot_;
                emit(Op::DUP);
                size_t jf = emit_s16(Op::JUMP_IF_FALSE, 0);
                emit(Op::SET_LOCAL_POP, tmp);
                compile_expr(ar[0], false);
                emit(Op::GET_LOCAL, tmp);
                emit(Op::CLEAR_LOCALS, tmp, 1);
                emit(in_tail ? Op::TAIL_CALL : Op::CALL, 1);
                end_jumps.push_back(emit_s16(Op::JUMP, 0));
                patch_jump(jf);
                emit(Op::POP);
                --next_slot_;
            } else {
                size_t jf = emit_s16(Op::JUMP_IF_FALSE, 0);
                compile_seq(acts, in_tail);
                if (in_tail) {
                    emit(Op::RETURN);
                } else {
                    end_jumps.push_back(emit_s16(Op::JUMP, 0));
                }
                patch_jump(jf);
            }
        }
        if (!has_else) emit(Op::OP_VOID);
        for (size_t j : end_jumps) patch_jump(j);
    }

    void compile_case(const Val& rest, bool in_tail) {
        const auto& S = syms();
        if (!rest.is_cons()) throw LispError("case: missing key expression");
        compile_expr(rest.as_cons()->car(), false);
        uint16_t key_slot = next_slot_++;
        if (next_slot_ > max_locals_) max_locals_ = next_slot_;
        emit(Op::SET_LOCAL_POP, key_slot);

        auto clauses = list_to_vec(rest.as_cons()->cdr(), "case");
        std::vector<size_t> end_jumps;
        bool has_else = false;
        SymbolObj* eq_sym = intern_symbol("equal?");
        uint16_t eq_g = add_global(eq_sym);

        for (const auto& cl : clauses) {
            if (!cl.is_cons()) throw LispError("case: clause must be a list");
            Val datums = cl.as_cons()->car();
            Val acts = cl.as_cons()->cdr();
            if (datums.is_symbol() && datums.as_symbol() == S.else_s) {
                emit(Op::CLEAR_LOCALS, key_slot, 1);
                compile_seq(acts, in_tail);
                has_else = true;
                break;
            }
            auto dvec = list_to_vec(datums, "case datums");
            std::vector<size_t> match_jumps;
            for (const auto& d : dvec) {
                emit(Op::GET_GLOBAL, eq_g);
                emit(Op::GET_LOCAL, key_slot);
                emit_literal(d);
                emit(Op::CALL, 2);
                match_jumps.push_back(emit_s16(Op::JUMP_IF_TRUE_KEEP, 0));
            }
            size_t no_match = emit_s16(Op::JUMP, 0);
            for (size_t mj : match_jumps) patch_jump(mj);
            emit(Op::POP);  // pop #t from JUMP_IF_TRUE_KEEP
            emit(Op::CLEAR_LOCALS, key_slot, 1);
            compile_seq(acts, in_tail);
            end_jumps.push_back(emit_s16(Op::JUMP, 0));
            patch_jump(no_match);
        }
        if (!has_else) {
            emit(Op::CLEAR_LOCALS, key_slot, 1);
            emit(Op::OP_VOID);
        }
        for (size_t j : end_jumps) patch_jump(j);
        --next_slot_;
    }

    void compile_do(const Val& rest, bool in_tail) {
        if (!rest.is_cons() || !rest.as_cons()->cdr().is_cons()) {
            throw LispError("do: invalid syntax");
        }
        auto var_specs = list_to_vec(rest.as_cons()->car(), "do vars");
        Val test_clause = rest.as_cons()->cdr().as_cons()->car();
        Val body = rest.as_cons()->cdr().as_cons()->cdr();
        Val test_expr = test_clause.as_cons()->car();
        Val res_exprs = test_clause.as_cons()->cdr();

        size_t prev_loc_sz = locals_.size();
        uint16_t prev_slot = next_slot_;

        std::vector<SymbolObj*> names;
        std::vector<Val> steps;
        std::vector<bool> has_step;
        std::vector<uint16_t> slots;

        for (const auto& vs : var_specs) {
            auto sp = list_to_vec(vs, "do var spec");
            if ((sp.size() != 2 && sp.size() != 3) || !sp[0].is_symbol()) {
                throw LispError("do: var spec must be (var init [step])");
            }
            compile_expr(sp[1], false);
            names.push_back(sp[0].as_symbol());
            if (sp.size() == 3) { steps.push_back(sp[2]); has_step.push_back(true); }
            else { steps.push_back(Val::nil()); has_step.push_back(false); }
        }
        for (SymbolObj* nm : names) slots.push_back(add_local(nm, false));
        for (int i = static_cast<int>(names.size()) - 1; i >= 0; --i) {
            emit(Op::SET_LOCAL_POP, slots[i]);
        }

        size_t loop_top = proto_->code.size();
        {
            ScopeDepthGuard sg(local_scope_depth_);
            compile_expr(test_expr, false);
            size_t j_body = emit_s16(Op::JUMP_IF_FALSE, 0);
            compile_seq(res_exprs, in_tail);
            size_t j_exit = emit_s16(Op::JUMP, 0);

            patch_jump(j_body);
            if (!body.is_nil()) {
                compile_seq(body, false);
                emit(Op::POP);
            }
            for (size_t i = 0; i < names.size(); ++i) {
                if (has_step[i]) compile_expr(steps[i], false);
            }
            for (int i = static_cast<int>(names.size()) - 1; i >= 0; --i) {
                if (has_step[i]) emit(Op::SET_LOCAL_POP, slots[i]);
            }
            int32_t back = static_cast<int32_t>(loop_top) - static_cast<int32_t>(proto_->code.size() + 1);
            emit_s16(Op::JUMP, static_cast<int16_t>(back));

            patch_jump(j_exit);
        }
        if (!in_tail && next_slot_ > prev_slot) {
            emit_clear_scope(prev_slot, next_slot_);
        }
        pop_locals(prev_loc_sz);
        next_slot_ = prev_slot;
    }

    void compile_try(const Val& rest, bool in_tail) {
        const auto& S = syms();
        auto items = list_to_vec(rest, "try");
        if (items.size() != 2 || !items[1].is_cons() ||
            !items[1].as_cons()->car().is_symbol() ||
            items[1].as_cons()->car().as_symbol() != S.catch_s) {
            throw LispError("try: expects (try expr (catch err-sym body...))");
        }
        Val cr = items[1].as_cons()->cdr();
        if (!cr.is_cons() || !cr.as_cons()->car().is_symbol()) {
            throw LispError("try: catch expects error symbol");
        }
        SymbolObj* err_sym = cr.as_cons()->car().as_symbol();
        Val handler_body = cr.as_cons()->cdr();

        size_t push_h = emit_s16(Op::PUSH_HANDLER, 0);
        compile_expr(items[0], false);
        emit(Op::POP_HANDLER);
        size_t j_done = emit_s16(Op::JUMP, 0);

        patch_jump(push_h);
        // Handler target: VM has pushed error string onto the stack!
        size_t prev_loc_sz = locals_.size();
        uint16_t prev_slot = next_slot_;
        bool b = var_needs_box(handler_body, err_sym, compile_env_);
        uint16_t eslot = add_local(err_sym, b);
        emit(Op::SET_LOCAL_POP, eslot);
        if (b) emit(Op::BOX_LOCAL, eslot);
        {
            ScopeDepthGuard sg(local_scope_depth_);
            compile_seq(handler_body, in_tail);
        }
        if (!in_tail && next_slot_ > prev_slot) {
            emit_clear_scope(prev_slot, next_slot_);
        }
        pop_locals(prev_loc_sz);
        next_slot_ = prev_slot;
        patch_jump(j_done);
    }

    Compiler* parent_;
    EnvObj* compile_env_;
    Rc<ProtoObj> proto_;
    bool is_top_level_ = false;
    int local_scope_depth_ = 0;
    std::vector<SymbolObj*> pending_define_names_;
    std::vector<LocalSlot> locals_;
    std::vector<LoopTarget> loops_;
    uint16_t next_slot_ = 0;
    uint16_t max_locals_ = 0;
    int32_t current_source_id_ = -1;
    uint32_t current_line_ = 0;
};

// ==================== Stack VM Execution Engine ====================

struct CallFrame {
    VmClosureObj* closure = nullptr;
    ProtoObj* proto = nullptr;
    EnvObj* root_env = nullptr;
    const uint32_t* ip = nullptr;
    size_t fp = 0;
    size_t callee_idx = 0;
    Rc<InstanceObj> bound_self;
};

struct ExceptionHandler {
    size_t frame_depth;
    size_t stack_sp;
    const uint32_t* catch_ip;
};

struct VmState {
    std::vector<Val> stack;
    size_t sp = 0;
    std::vector<CallFrame> frames;
    size_t frame_sp = 0;
    std::vector<ExceptionHandler> handlers;

    VmState() {
        stack.resize(65536);
        frames.resize(4096);
    }

    static constexpr size_t kMaxVmStack  = 1048576;
    static constexpr size_t kMaxVmFrames = 16384;

    inline void ensure_stack(size_t needed) {
        if (needed > stack.size()) {
            if (needed > kMaxVmStack) {
                throw LispError("VM value stack overflow (maximum stack size exceeded)");
            }
            stack.resize(std::min(kMaxVmStack, std::max(needed, stack.size() * 2)));
        }
    }

    inline void ensure_frames(size_t needed) {
        if (needed > frames.size()) {
            if (needed > kMaxVmFrames) {
                throw LispError("VM call stack overflow (maximum recursion depth exceeded; use tail recursion)");
            }
            frames.resize(std::min(kMaxVmFrames, std::max(needed, frames.size() * 2)));
        }
    }
};

VmState& vm_state() {
    static thread_local VmState st;
    return st;
}

inline bool checked_add_i64(int64_t a, int64_t b, int64_t& out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_add_overflow(a, b, &out);
#else
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return false;
    out = a + b;
    return true;
#endif
}

inline bool checked_sub_i64(int64_t a, int64_t b, int64_t& out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_sub_overflow(a, b, &out);
#else
    if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) return false;
    out = a - b;
    return true;
#endif
}

inline bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_mul_overflow(a, b, &out);
#else
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > 0) {
        if (b > 0) { if (a > INT64_MAX / b) return false; }
        else       { if (b < INT64_MIN / a) return false; }
    } else {
        if (b > 0) { if (a < INT64_MIN / b) return false; }
        else       { if (a < INT64_MAX / b) return false; }
    }
    out = a * b;
    return true;
#endif
}

inline Val vm_resolve_global(GlobalCache& cache, EnvObj* env) {
    const uint64_t cur_epoch = EnvObj::global_shape_epoch();
    if (cache.cached_env == env && cache.slot_ptr != nullptr && cache.shape_epoch == cur_epoch) {
        return *cache.slot_ptr;
    }
    // Walk env chain; cache direct pointer if found cleanly without bound_self shadowing
    EnvObj* cur = env;
    bool saw_bound_self = false;
    while (cur) {
        cur->mark_cached();
        if (cur->bound_self()) {
            saw_bound_self = true;
            if (cur->bound_self()->has_field(cache.sym)) {
                return cur->bound_self()->get_field(cache.sym);
            }
        }
        if (Val* slot = cur->find_local_slot(cache.sym)) {
            if (!saw_bound_self) {
                cache.cached_env = env;
                cache.slot_ptr = slot;
                cache.shape_epoch = cur_epoch;
            }
            return *slot;
        }
        cur = cur->parent();
    }
    throw LispError("unbound variable: " + cache.sym->name());
}

inline void vm_set_global(GlobalCache& cache, EnvObj* env, const Val& val) {
    env->set(cache.sym, val);
}

inline Val vm_call_fallback_prim(EnvObj* env, SymbolObj* sym, const std::vector<Val>& args) {
    Val fn = env->get(sym);
    return apply_proc(fn, args, env);
}

}  // namespace

// ==================== Public Compiler & VM Entry Points ====================

Val compile_function(const std::vector<SymbolObj*>& params,
                     SymbolObj* rest_param,
                     const Val& body,
                     const Rc<EnvObj>& env,
                     const std::string& name,
                     const std::string& doc,
                     const std::string& source_file,
                     bool is_method) {
    Compiler comp(nullptr, env.get(), is_method, false);
    Rc<ProtoObj> proto = comp.compile_body_fn(params, rest_param, body, name, doc, source_file);
    return Val::adopt(new VmClosureObj(std::move(proto), env));
}

Val compile_and_eval(const Val& expr, const Rc<EnvObj>& env) {
    Compiler comp(nullptr, env.get(), false, true);
    Rc<ProtoObj> proto = comp.compile_single_expr(expr);
    Rc<VmClosureObj> thunk = make_rc<VmClosureObj>(std::move(proto), env);
    return vm_call(thunk.get(), {}, nullptr);
}

static std::vector<ErrorFrame> capture_error_trace() {
    auto bt = vm_backtrace();
    std::vector<ErrorFrame> out;
    out.reserve(bt.size());
    for (auto& f : bt) {
        out.push_back(ErrorFrame{
            std::move(f.name),
            std::move(f.source_file),
            f.line,
            std::move(f.source_expr)
        });
    }
    return out;
}

Val vm_call(VmClosureObj* entry_cl, const std::vector<Val>& args, InstanceObj* bound_self) {
    VmState& vm = vm_state();
    const size_t base_frame_depth = vm.frame_sp;
    const size_t base_sp = vm.sp;
    const size_t base_handler_depth = vm.handlers.size();

    // Ensure clean stack teardown even if an uncaught LispError escapes vm_call.
    struct Guard {
        VmState& vm;
        size_t base_frame_depth;
        size_t base_sp;
        size_t base_handler_depth;
        ~Guard() {
            for (size_t i = base_sp; i < vm.sp; ++i) {
                if (vm.stack[i].is_heap()) vm.stack[i] = Val::nil();
            }
            vm.sp = base_sp;
            for (size_t i = base_frame_depth; i < vm.frame_sp; ++i) {
                vm.frames[i].bound_self.reset();
            }
            vm.frame_sp = base_frame_depth;
            vm.handlers.resize(base_handler_depth);
        }
    } guard{vm, base_frame_depth, base_sp, base_handler_depth};

    ProtoObj* entry_proto = entry_cl->proto();
    if (!entry_proto->has_rest) {
        if (args.size() != entry_proto->num_params) {
            LispError err("arity error" + (entry_proto->name.empty() ? "" : " in " + entry_proto->name) +
                          ": expected " + std::to_string(entry_proto->num_params) +
                          " argument(s), got " + std::to_string(args.size()));
            if (vm.frame_sp > 0) err.set_trace(capture_error_trace());
            throw err;
        }
    } else if (args.size() < entry_proto->num_params) {
        LispError err("arity error" + (entry_proto->name.empty() ? "" : " in " + entry_proto->name) +
                      ": expected at least " + std::to_string(entry_proto->num_params) +
                      " argument(s), got " + std::to_string(args.size()));
        if (vm.frame_sp > 0) err.set_trace(capture_error_trace());
        throw err;
    }

    vm.ensure_stack(base_sp + 1 + args.size() + entry_proto->num_locals + 64);
    vm.ensure_frames(base_frame_depth + 2);
    vm.stack[base_sp] = Val::borrow(entry_cl);
    size_t fp = base_sp + 1;
    for (size_t i = 0; i < entry_proto->num_params; ++i) {
        vm.stack[fp + i] = args[i];
    }
    if (entry_proto->has_rest) {
        Val rest_list = Val::nil();
        for (size_t i = args.size(); i > entry_proto->num_params; --i) {
            rest_list = make_cons(args[i - 1], std::move(rest_list));
        }
        vm.stack[fp + entry_proto->num_params] = std::move(rest_list);
    }
    vm.sp = fp + entry_proto->num_locals;

    CallFrame& init_f = vm.frames[vm.frame_sp++];
    init_f.closure = entry_cl;
    init_f.proto = entry_proto;
    init_f.root_env = entry_cl->root_env();
    init_f.ip = entry_proto->code.data();
    init_f.fp = fp;
    init_f.callee_idx = base_sp;
    init_f.bound_self = bound_self ? Rc<InstanceObj>::borrow(bound_self) : entry_cl->bound_self_rc();

    // Hot cached frame registers
    CallFrame* frame = &vm.frames[vm.frame_sp - 1];
    VmClosureObj* cl = frame->closure;
    ProtoObj* proto = frame->proto;
    EnvObj* env = cl->env();
    EnvObj* root_env = frame->root_env;
    const uint32_t* ip = frame->ip;
    size_t cur_fp = frame->fp;
    Val* stack = vm.stack.data();
    size_t sp = vm.sp;
    const auto& S = syms();

    auto sync_to_vm = [&]() {
        frame->ip = ip;
        vm.sp = sp;
    };
    auto reload_from_vm = [&]() {
        frame = &vm.frames[vm.frame_sp - 1];
        cl = frame->closure;
        proto = frame->proto;
        env = cl->env();
        root_env = frame->root_env;
        ip = frame->ip;
        cur_fp = frame->fp;
        stack = vm.stack.data();
        sp = vm.sp;
    };

    while (true) {
        try {
#if defined(__GNUC__)
            static void* kDispatch[] = {
                &&L_CONST, &&L_INT16, &&L_NIL, &&L_TRUE, &&L_FALSE, &&L_VOID, &&L_POP, &&L_DUP,
                &&L_GET_LOCAL, &&L_SET_LOCAL, &&L_SET_LOCAL_POP, &&L_BOX_LOCAL,
                &&L_GET_LOCAL_BOX, &&L_SET_LOCAL_BOX, &&L_SET_LOCAL_BOX_POP, &&L_CLEAR_LOCALS,
                &&L_GET_UPVAL, &&L_GET_UPVAL_BOX, &&L_SET_UPVAL_BOX, &&L_SET_UPVAL_BOX_POP,
                &&L_GET_GLOBAL, &&L_SET_GLOBAL, &&L_GET_METHOD_VAR, &&L_SET_METHOD_VAR,
                &&L_JUMP, &&L_JUMP_IF_FALSE, &&L_JUMP_IF_FALSE_KEEP, &&L_JUMP_IF_TRUE_KEEP,
                &&L_CLOSURE, &&L_CALL, &&L_TAIL_CALL, &&L_RETURN,
                &&L_ADD2, &&L_SUB2, &&L_MUL2, &&L_DIV2, &&L_NEG1, &&L_ADD_IMM, &&L_SUB_IMM,
                &&L_LT2, &&L_LE2, &&L_GT2, &&L_GE2, &&L_NUM_EQ2, &&L_LT_IMM, &&L_EQ_IMM,
                &&L_ADD_LOCAL_IMM, &&L_SUB_LOCAL_IMM, &&L_LT_LOCAL_IMM, &&L_EQ_LOCAL_IMM, &&L_ADD_LOCAL_LOCAL,
                &&L_NOT1, &&L_ZERO_P1, &&L_NULL_P1, &&L_CONS2, &&L_CAR1, &&L_CDR1, &&L_EQ_P2,
                &&L_PUSH_HANDLER, &&L_POP_HANDLER,
                &&L_BUILD_LIST, &&L_LIST_APPEND, &&L_LIST_TO_VEC,
                &&L_DEFINE_GLOBAL, &&L_EXEC_SPECIAL,
            };
            uint32_t instr;
            #define VM_TRACE_CHECK() \
                do { \
                    if (__builtin_expect(g_vm_trace_active, 0)) { \
                        sync_to_vm(); \
                        vm_trace_before_op(base_frame_depth); \
                        reload_from_vm(); \
                    } \
                } while (0)
            #define VM_DISPATCH_FAST() do { VM_TRACE_CHECK(); instr = *ip++; goto *kDispatch[instr & 0xFFu]; } while (0)
            #define VM_DISPATCH() goto vm_next_op
            #define VM_CASE(NAME) L_##NAME:
            VM_DISPATCH_FAST();
            vm_next_op:
            VM_TRACE_CHECK();
            instr = *ip++;
            goto *kDispatch[instr & 0xFFu];
#else
            while (true) {
                if (__builtin_expect(g_vm_trace_active, 0)) {
                    sync_to_vm();
                    vm_trace_before_op(base_frame_depth);
                    reload_from_vm();
                }
                uint32_t instr = *ip++;
                switch (decode_op(instr)) {
            #define VM_DISPATCH_FAST() break
            #define VM_DISPATCH() break
            #define VM_CASE(NAME) case Op::NAME:
#endif

            VM_CASE(OP_CONST) {
                stack[sp++] = proto->constants[decode_b(instr)];
                VM_DISPATCH_FAST();
            }
            VM_CASE(INT16) {
                stack[sp++].assign_int_nonheap(decode_s16(instr));
                VM_DISPATCH_FAST();
            }
            VM_CASE(NIL) { stack[sp++] = Val::nil(); VM_DISPATCH_FAST(); }
            VM_CASE(OP_TRUE) { stack[sp++].assign_bool_nonheap(true); VM_DISPATCH_FAST(); }
            VM_CASE(OP_FALSE) { stack[sp++].assign_bool_nonheap(false); VM_DISPATCH_FAST(); }
            VM_CASE(OP_VOID) { stack[sp++] = Val::make_void(); VM_DISPATCH_FAST(); }
            VM_CASE(POP) { if (stack[--sp].is_heap()) stack[sp] = Val::nil(); VM_DISPATCH_FAST(); }
            VM_CASE(DUP) { stack[sp] = stack[sp - 1]; ++sp; VM_DISPATCH_FAST(); }

            VM_CASE(GET_LOCAL) {
                const Val& src = stack[cur_fp + decode_b(instr)];
                Val& dst = stack[sp++];
                if (__builtin_expect(!dst.is_heap() && !src.is_heap(), 1)) {
                    dst.copy_nonheap(src);
                } else {
                    dst = src;
                }
                VM_DISPATCH_FAST();
            }
            VM_CASE(SET_LOCAL) {
                Val& dst = stack[cur_fp + decode_b(instr)];
                const Val& src = stack[sp - 1];
                if (__builtin_expect(!dst.is_heap() && !src.is_heap(), 1)) {
                    dst.copy_nonheap(src);
                } else {
                    dst = src;
                }
                VM_DISPATCH_FAST();
            }
            VM_CASE(SET_LOCAL_POP) {
                Val& dst = stack[cur_fp + decode_b(instr)];
                Val& src = stack[--sp];
                if (__builtin_expect(!dst.is_heap() && !src.is_heap(), 1)) {
                    dst.copy_nonheap(src);
                } else {
                    dst = std::move(src);
                }
                VM_DISPATCH_FAST();
            }
            VM_CASE(BOX_LOCAL) {
                size_t slot = cur_fp + decode_b(instr);
                stack[slot] = Val::adopt(new BoxObj(std::move(stack[slot])));
                VM_DISPATCH_FAST();
            }
            VM_CASE(GET_LOCAL_BOX) {
                stack[sp++] = stack[cur_fp + decode_b(instr)].as_box()->value();
                VM_DISPATCH_FAST();
            }
            VM_CASE(SET_LOCAL_BOX) {
                stack[cur_fp + decode_b(instr)].as_box()->set(stack[sp - 1]);
                VM_DISPATCH_FAST();
            }
            VM_CASE(SET_LOCAL_BOX_POP) {
                stack[cur_fp + decode_b(instr)].as_box()->set(std::move(stack[--sp]));
                VM_DISPATCH_FAST();
            }
            VM_CASE(CLEAR_LOCALS) {
                size_t first = cur_fp + decode_b(instr);
                size_t cnt = decode_a(instr);
                for (size_t i = 0; i < cnt; ++i) {
                    if (stack[first + i].is_heap()) stack[first + i] = Val::nil();
                }
                VM_DISPATCH_FAST();
            }

            VM_CASE(GET_UPVAL) {
                stack[sp++] = cl->upvalues()[decode_b(instr)];
                VM_DISPATCH_FAST();
            }
            VM_CASE(GET_UPVAL_BOX) {
                stack[sp++] = cl->upvalues()[decode_b(instr)].as_box()->value();
                VM_DISPATCH_FAST();
            }
            VM_CASE(SET_UPVAL_BOX) {
                cl->upvalues()[decode_b(instr)].as_box()->set(stack[sp - 1]);
                VM_DISPATCH_FAST();
            }
            VM_CASE(SET_UPVAL_BOX_POP) {
                cl->upvalues()[decode_b(instr)].as_box()->set(std::move(stack[--sp]));
                VM_DISPATCH_FAST();
            }

            VM_CASE(GET_GLOBAL) {
                auto& cache = proto->global_caches[decode_b(instr)];
                if (__builtin_expect(cache.cached_env == env && cache.slot_ptr != nullptr &&
                                     cache.shape_epoch == EnvObj::global_shape_epoch(), 1)) {
                    stack[sp++] = *cache.slot_ptr;
                    VM_DISPATCH_FAST();
                }
                sync_to_vm();
                stack[sp++] = vm_resolve_global(cache, env);
                VM_DISPATCH_FAST();
            }
            VM_CASE(SET_GLOBAL) {
                sync_to_vm();
                vm_set_global(proto->global_caches[decode_b(instr)], env, stack[sp - 1]);
                VM_DISPATCH_FAST();
            }
            VM_CASE(GET_METHOD_VAR) {
                auto& cache = proto->global_caches[decode_b(instr)];
                InstanceObj* bself = frame->bound_self.get();
                if (__builtin_expect(bself != nullptr, 1)) {
                    ClassObj* bcls = bself->cls();
                    uint64_t lid = bcls->layout_id();
                    if (__builtin_expect(cache.cached_cls_id == lid, 1)) {
                        if (cache.cached_field_slot != GlobalCache::kNoFieldSlot) {
                            stack[sp++] = bself->slot_get(cache.cached_field_slot);
                            VM_DISPATCH_FAST();
                        }
                    } else {
                        int32_t slot = bcls->find_field_slot(cache.sym);
                        cache.cached_cls_id = lid;
                        if (slot >= 0) {
                            cache.cached_field_slot = static_cast<uint32_t>(slot);
                            stack[sp++] = bself->slot_get(static_cast<uint32_t>(slot));
                            VM_DISPATCH_FAST();
                        }
                        cache.cached_field_slot = GlobalCache::kNoFieldSlot;
                    }
                    if (__builtin_expect(bself->has_extra_field(cache.sym), 0)) {
                        stack[sp++] = bself->get_field(cache.sym);
                        VM_DISPATCH_FAST();
                    }
                }
                if (__builtin_expect(cache.cached_env == env && cache.slot_ptr != nullptr &&
                                     cache.shape_epoch == EnvObj::global_shape_epoch(), 1)) {
                    stack[sp++] = *cache.slot_ptr;
                } else {
                    sync_to_vm();
                    stack[sp++] = vm_resolve_global(cache, env);
                }
                VM_DISPATCH_FAST();
            }
            VM_CASE(SET_METHOD_VAR) {
                auto& cache = proto->global_caches[decode_b(instr)];
                InstanceObj* bself = frame->bound_self.get();
                if (__builtin_expect(bself != nullptr, 1)) {
                    ClassObj* bcls = bself->cls();
                    uint64_t lid = bcls->layout_id();
                    if (__builtin_expect(cache.cached_cls_id == lid, 1)) {
                        if (cache.cached_field_slot != GlobalCache::kNoFieldSlot) {
                            bself->slot_set(cache.cached_field_slot, stack[sp - 1]);
                            VM_DISPATCH_FAST();
                        }
                    } else {
                        int32_t slot = bcls->find_field_slot(cache.sym);
                        cache.cached_cls_id = lid;
                        if (slot >= 0) {
                            cache.cached_field_slot = static_cast<uint32_t>(slot);
                            bself->slot_set(static_cast<uint32_t>(slot), stack[sp - 1]);
                            VM_DISPATCH_FAST();
                        }
                        cache.cached_field_slot = GlobalCache::kNoFieldSlot;
                    }
                    if (__builtin_expect(bself->has_extra_field(cache.sym), 0)) {
                        bself->set_field(cache.sym, stack[sp - 1]);
                        VM_DISPATCH_FAST();
                    }
                }
                sync_to_vm();
                vm_set_global(cache, env, stack[sp - 1]);
                VM_DISPATCH_FAST();
            }

            VM_CASE(JUMP) {
                int16_t off = decode_s16(instr);
                ip += off;
                if (__builtin_expect(off <= 0 && g_sigint_requested != 0, 0)) {
                    sync_to_vm();
                    handle_pending_sigint(env, true);
                    reload_from_vm();
                }
                VM_DISPATCH_FAST();
            }
            VM_CASE(JUMP_IF_FALSE) {
                Val& top = stack[--sp];
                bool truthy = top.is_truthy();
                if (top.is_heap()) top = Val::nil();
                if (!truthy) ip += decode_s16(instr);
                VM_DISPATCH_FAST();
            }
            VM_CASE(JUMP_IF_FALSE_KEEP) {
                if (!stack[sp - 1].is_truthy()) {
                    ip += decode_s16(instr);
                } else {
                    if (stack[--sp].is_heap()) stack[sp] = Val::nil();
                }
                VM_DISPATCH_FAST();
            }
            VM_CASE(JUMP_IF_TRUE_KEEP) {
                if (stack[sp - 1].is_truthy()) {
                    ip += decode_s16(instr);
                } else {
                    if (stack[--sp].is_heap()) stack[sp] = Val::nil();
                }
                VM_DISPATCH_FAST();
            }

            VM_CASE(CLOSURE) {
                ProtoObj* sub_p = proto->constants[decode_b(instr)].as_proto();
                std::vector<Val> uvs;
                uvs.reserve(sub_p->upvalues.size());
                for (const auto& ud : sub_p->upvalues) {
                    if (ud.from_local) {
                        uvs.push_back(stack[cur_fp + ud.index]);
                    } else {
                        uvs.push_back(cl->upvalues()[ud.index]);
                    }
                }
                stack[sp++] = Val::adopt(new VmClosureObj(
                    Rc<ProtoObj>::borrow(sub_p), cl->env_rc(), std::move(uvs), frame->bound_self));
                VM_DISPATCH();
            }

            VM_CASE(CALL) {
                if (__builtin_expect(g_sigint_requested != 0, 0)) {
                    sync_to_vm();
                    handle_pending_sigint(env, true);
                    reload_from_vm();
                }
                uint16_t argc = decode_b(instr);
                size_t callee_idx = sp - argc - 1;
                Val& callee = stack[callee_idx];
                if (__builtin_expect(callee.is_vm_closure(), 1)) {
                    VmClosureObj* ncl = callee.as_vm_closure();
                    ProtoObj* np = ncl->proto();
                    if (__builtin_expect(!np->has_rest && argc == np->num_params, 1)) {
                        frame->ip = ip;
                        size_t nfp = callee_idx + 1;
                        size_t needed = nfp + np->num_locals + 64;
                        if (__builtin_expect(needed > vm.stack.size(), 0)) {
                            vm.sp = sp;
                            vm.ensure_stack(needed);
                            stack = vm.stack.data();
                        }
                        if (__builtin_expect(vm.frame_sp + 1 >= vm.frames.size(), 0)) {
                            vm.ensure_frames(vm.frame_sp + 64);
                        }
                        CallFrame& nf = vm.frames[vm.frame_sp++];
                        nf.closure = ncl;
                        nf.proto = np;
                        nf.root_env = ncl->root_env();
                        nf.ip = np->code.data();
                        nf.fp = nfp;
                        nf.callee_idx = callee_idx;
                        if (__builtin_expect(ncl->bound_self() != nullptr, 0)) {
                            nf.bound_self = ncl->bound_self_rc();
                        }
                        frame = &nf;
                        cl = ncl;
                        proto = np;
                        env = ncl->env();
                        root_env = nf.root_env;
                        ip = nf.ip;
                        cur_fp = nfp;
                        sp = nfp + np->num_locals;
                        if (__builtin_expect(g_vm_profile_active, 0)) vm_profile_enter(np->name);
                        VM_DISPATCH_FAST();
                    }
                    // Variadic or arity check
                    if (!np->has_rest || argc < np->num_params) {
                        sync_to_vm();
                        throw LispError("arity error" + (np->name.empty() ? "" : " in " + np->name) +
                                        ": expected " + std::to_string(np->num_params) +
                                        " argument(s), got " + std::to_string(argc));
                    }
                    Val rest_list = Val::nil();
                    for (size_t i = argc; i > np->num_params; --i) {
                        rest_list = make_cons(std::move(stack[callee_idx + i]), std::move(rest_list));
                        stack[callee_idx + i] = Val::nil();
                    }
                    stack[callee_idx + 1 + np->num_params] = std::move(rest_list);
                    frame->ip = ip;
                    size_t nfp = callee_idx + 1;
                    if (nfp + np->num_locals + 64 > vm.stack.size()) {
                        vm.sp = sp;
                        vm.ensure_stack(nfp + np->num_locals + 64);
                        stack = vm.stack.data();
                    }
                    if (vm.frame_sp + 1 >= vm.frames.size()) {
                        vm.ensure_frames(vm.frame_sp + 64);
                    }
                    CallFrame& nf = vm.frames[vm.frame_sp++];
                    nf.closure = ncl;
                    nf.proto = np;
                    nf.root_env = ncl->root_env();
                    nf.ip = np->code.data();
                    nf.fp = nfp;
                    nf.callee_idx = callee_idx;
                    nf.bound_self = ncl->bound_self_rc();
                    frame = &nf;
                    cl = ncl;
                    proto = np;
                    env = ncl->env();
                    root_env = nf.root_env;
                    ip = nf.ip;
                    cur_fp = nfp;
                    sp = nfp + np->num_locals;
                    VM_DISPATCH();
                } else {
                    // External call (builtin, FFI, tensor, class, instance, super)
                    std::vector<Val> call_args;
                    call_args.reserve(argc);
                    for (uint16_t i = 0; i < argc; ++i) {
                        call_args.push_back(std::move(stack[callee_idx + 1 + i]));
                        stack[callee_idx + 1 + i] = Val::nil();
                    }
                    Val fn_val = std::move(stack[callee_idx]);
                    stack[callee_idx] = Val::nil();
                    sp = callee_idx;
                    sync_to_vm();
                    Val res = apply_proc(fn_val, call_args, env);
                    reload_from_vm();
                    stack[sp++] = std::move(res);
                    VM_DISPATCH();
                }
            }

            VM_CASE(TAIL_CALL) {
                if (__builtin_expect(g_sigint_requested != 0, 0)) {
                    sync_to_vm();
                    handle_pending_sigint(env, true);
                    reload_from_vm();
                }
                uint16_t argc = decode_b(instr);
                size_t callee_idx = sp - argc - 1;
                Val& callee = stack[callee_idx];
                if (__builtin_expect(callee.is_vm_closure(), 1)) {
                    VmClosureObj* ncl = callee.as_vm_closure();
                    ProtoObj* np = ncl->proto();
                    if (!np->has_rest) {
                        if (argc != np->num_params) {
                            sync_to_vm();
                            throw LispError("arity error" + (np->name.empty() ? "" : " in " + np->name));
                        }
                    } else if (argc < np->num_params) {
                        sync_to_vm();
                        throw LispError("arity error" + (np->name.empty() ? "" : " in " + np->name));
                    }

                    Val keep_ncl = std::move(stack[callee_idx]);
                    size_t dst_fp = cur_fp;
                    if (!np->has_rest) {
                        for (uint16_t i = 0; i < argc; ++i) {
                            stack[dst_fp + i] = std::move(stack[callee_idx + 1 + i]);
                        }
                    } else {
                        Val rest_list = Val::nil();
                        for (size_t i = argc; i > np->num_params; --i) {
                            rest_list = make_cons(std::move(stack[callee_idx + i]), std::move(rest_list));
                        }
                        for (uint16_t i = 0; i < np->num_params; ++i) {
                            stack[dst_fp + i] = std::move(stack[callee_idx + 1 + i]);
                        }
                        stack[dst_fp + np->num_params] = std::move(rest_list);
                    }
                    size_t new_sp = dst_fp + np->num_locals;
                    size_t arg_end = dst_fp + np->num_params + (np->has_rest ? 1 : 0);
                    for (size_t i = arg_end; i < sp; ++i) {
                        if (stack[i].is_heap()) stack[i] = Val::nil();
                    }
                    stack[frame->callee_idx] = std::move(keep_ncl);

                    if (new_sp + 64 > vm.stack.size()) {
                        vm.sp = new_sp;
                        vm.ensure_stack(new_sp + 64);
                        stack = vm.stack.data();
                    }
                    frame->closure = ncl;
                    frame->proto = np;
                    frame->root_env = ncl->root_env();
                    frame->bound_self = ncl->bound_self_rc();
                    cl = ncl;
                    proto = np;
                    env = ncl->env();
                    root_env = frame->root_env;
                    ip = np->code.data();
                    sp = new_sp;
                    VM_DISPATCH();
                } else {
                    std::vector<Val> call_args;
                    call_args.reserve(argc);
                    for (uint16_t i = 0; i < argc; ++i) {
                        call_args.push_back(std::move(stack[callee_idx + 1 + i]));
                        stack[callee_idx + 1 + i] = Val::nil();
                    }
                    Val fn_val = std::move(stack[callee_idx]);
                    stack[callee_idx] = Val::nil();
                    sp = callee_idx;
                    sync_to_vm();
                    Val res = apply_proc(fn_val, call_args, env);
                    reload_from_vm();
                    size_t ret_slot = frame->callee_idx;
                    for (size_t i = ret_slot + 1; i < sp; ++i) {
                        if (stack[i].is_heap()) stack[i] = Val::nil();
                    }
                    frame->bound_self.reset();
                    --vm.frame_sp;
                    if (vm.frame_sp == base_frame_depth) {
                        stack[ret_slot] = Val::nil();
                        vm.sp = base_sp;
                        if (__builtin_expect(g_vm_trace_active, 0)) {
                            vm_trace_on_exit_call(base_frame_depth, res);
                        }
                        return res;
                    }
                    stack[ret_slot] = std::move(res);
                    vm.sp = ret_slot + 1;
                    reload_from_vm();
                    VM_DISPATCH();
                }
            }

            VM_CASE(RETURN) {
                if (__builtin_expect(g_vm_profile_active, 0)) vm_profile_exit();
                size_t ret_slot = frame->callee_idx;
                size_t res_idx = --sp;
                for (size_t i = cur_fp; i < res_idx; ++i) {
                    if (__builtin_expect(stack[i].is_heap(), 0)) stack[i] = Val::nil();
                }
                if (__builtin_expect(frame->bound_self.get() != nullptr, 0)) {
                    frame->bound_self.reset();
                }
                --vm.frame_sp;
                if (__builtin_expect(vm.frame_sp == base_frame_depth, 0)) {
                    Val res = std::move(stack[res_idx]);
                    stack[ret_slot] = Val::nil();
                    vm.sp = base_sp;
                    if (__builtin_expect(g_vm_trace_active, 0)) {
                        vm_trace_on_exit_call(base_frame_depth, res);
                    }
                    return res;
                }
                stack[ret_slot] = std::move(stack[res_idx]);
                sp = ret_slot + 1;
                frame = &vm.frames[vm.frame_sp - 1];
                cl = frame->closure;
                proto = frame->proto;
                env = cl->env();
                root_env = frame->root_env;
                ip = frame->ip;
                cur_fp = frame->fp;
                VM_DISPATCH_FAST();
            }

            // ==================== Fast Arithmetic & Comparison Ops ====================
            VM_CASE(ADD2) {
                Val& a = stack[sp - 2];
                Val& b = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    if (__builtin_expect(a.is_int() && b.is_int(), 1)) {
                        int64_t res = 0;
                        if (__builtin_expect(checked_add_i64(a.as_int(), b.as_int(), res), 1)) {
                            a.assign_int_nonheap(res);
                        } else {
                            a.assign_float_nonheap(static_cast<double>(a.as_int()) + static_cast<double>(b.as_int()));
                        }
                        --sp;
                        VM_DISPATCH_FAST();
                    }
                    if (a.is_number() && b.is_number()) {
                        a.assign_float_nonheap(a.as_number() + b.as_number());
                        --sp;
                        VM_DISPATCH_FAST();
                    }
                }
                Val va = std::move(a), vb = std::move(b);
                a = Val::nil(); b = Val::nil(); sp -= 2;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.add, {va, vb});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(SUB2) {
                Val& a = stack[sp - 2];
                Val& b = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    if (__builtin_expect(a.is_int() && b.is_int(), 1)) {
                        int64_t res = 0;
                        if (__builtin_expect(checked_sub_i64(a.as_int(), b.as_int(), res), 1)) {
                            a.assign_int_nonheap(res);
                        } else {
                            a.assign_float_nonheap(static_cast<double>(a.as_int()) - static_cast<double>(b.as_int()));
                        }
                        --sp;
                        VM_DISPATCH_FAST();
                    }
                    if (a.is_number() && b.is_number()) {
                        a.assign_float_nonheap(a.as_number() - b.as_number());
                        --sp;
                        VM_DISPATCH_FAST();
                    }
                }
                Val va = std::move(a), vb = std::move(b);
                a = Val::nil(); b = Val::nil(); sp -= 2;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.sub, {va, vb});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(MUL2) {
                Val& a = stack[sp - 2];
                Val& b = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    if (__builtin_expect(a.is_int() && b.is_int(), 1)) {
                        int64_t res = 0;
                        if (__builtin_expect(checked_mul_i64(a.as_int(), b.as_int(), res), 1)) {
                            a.assign_int_nonheap(res);
                        } else {
                            a.assign_float_nonheap(static_cast<double>(a.as_int()) * static_cast<double>(b.as_int()));
                        }
                        --sp;
                        VM_DISPATCH_FAST();
                    }
                    if (a.is_number() && b.is_number()) {
                        a.assign_float_nonheap(a.as_number() * b.as_number());
                        --sp;
                        VM_DISPATCH_FAST();
                    }
                }
                Val va = std::move(a), vb = std::move(b);
                a = Val::nil(); b = Val::nil(); sp -= 2;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.mul, {va, vb});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(DIV2) {
                Val& a = stack[sp - 2];
                Val& b = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    if (a.is_int() && b.is_int()) {
                        int64_t ia = a.as_int();
                        int64_t ib = b.as_int();
                        if (ib == 0) { sync_to_vm(); throw LispError("/: division by zero"); }
                        if (ia == INT64_MIN && ib == -1) {
                            a.assign_float_nonheap(-static_cast<double>(ia));
                        } else if (ia % ib == 0) {
                            a.assign_int_nonheap(ia / ib);
                        } else {
                            a.assign_float_nonheap(static_cast<double>(ia) / static_cast<double>(ib));
                        }
                        --sp;
                        VM_DISPATCH_FAST();
                    }
                    if (a.is_number() && b.is_number()) {
                        double db = b.as_number();
                        if (db == 0.0) { sync_to_vm(); throw LispError("/: division by zero"); }
                        a.assign_float_nonheap(a.as_number() / db);
                        --sp;
                        VM_DISPATCH_FAST();
                    }
                }
                Val va = std::move(a), vb = std::move(b);
                a = Val::nil(); b = Val::nil(); sp -= 2;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.div, {va, vb});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(NEG1) {
                Val& a = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    if (a.is_int()) {
                        int64_t ia = a.as_int();
                        if (__builtin_expect(ia != INT64_MIN, 1)) {
                            a.assign_int_nonheap(-ia);
                        } else {
                            a.assign_float_nonheap(-static_cast<double>(ia));
                        }
                        VM_DISPATCH_FAST();
                    }
                    if (a.is_float()) { a.assign_float_nonheap(-a.as_float()); VM_DISPATCH_FAST(); }
                }
                Val va = std::move(a); a = Val::nil(); --sp;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.sub, {va});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(ADD_IMM) {
                int16_t imm = decode_s16(instr);
                Val& a = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    if (__builtin_expect(a.is_int(), 1)) {
                        int64_t res = 0;
                        if (__builtin_expect(checked_add_i64(a.as_int(), imm, res), 1)) {
                            a.assign_int_nonheap(res);
                        } else {
                            a.assign_float_nonheap(static_cast<double>(a.as_int()) + static_cast<double>(imm));
                        }
                        VM_DISPATCH_FAST();
                    }
                    if (a.is_float()) {
                        a.assign_float_nonheap(a.as_float() + imm);
                        VM_DISPATCH_FAST();
                    }
                }
                Val va = std::move(a); a = Val::nil(); --sp;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.add, {va, Val::make_int(imm)});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(SUB_IMM) {
                int16_t imm = decode_s16(instr);
                Val& a = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    if (__builtin_expect(a.is_int(), 1)) {
                        int64_t res = 0;
                        if (__builtin_expect(checked_sub_i64(a.as_int(), imm, res), 1)) {
                            a.assign_int_nonheap(res);
                        } else {
                            a.assign_float_nonheap(static_cast<double>(a.as_int()) - static_cast<double>(imm));
                        }
                        VM_DISPATCH_FAST();
                    }
                    if (a.is_float()) {
                        a.assign_float_nonheap(a.as_float() - imm);
                        VM_DISPATCH_FAST();
                    }
                }
                Val va = std::move(a); a = Val::nil(); --sp;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.sub, {va, Val::make_int(imm)});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            #define VM_CMP2(NAME, OP, SYM) \
                VM_CASE(NAME) { \
                    Val& a = stack[sp - 2]; \
                    Val& b = stack[sp - 1]; \
                    if (__builtin_expect(root_env->prim_epoch() == 0, 1)) { \
                        if (__builtin_expect(a.is_int() && b.is_int(), 1)) { \
                            a.assign_bool_nonheap(a.as_int() OP b.as_int()); \
                            --sp; \
                            VM_DISPATCH_FAST(); \
                        } \
                        if (a.is_number() && b.is_number()) { \
                            a.assign_bool_nonheap(a.as_number() OP b.as_number()); \
                            --sp; \
                            VM_DISPATCH_FAST(); \
                        } \
                    } \
                    Val va = std::move(a), vb = std::move(b); \
                    a = Val::nil(); b = Val::nil(); sp -= 2; \
                    sync_to_vm(); \
                    Val r = vm_call_fallback_prim(env, SYM, {va, vb}); \
                    reload_from_vm(); \
                    stack[sp++] = std::move(r); \
                    VM_DISPATCH(); \
                }

            VM_CMP2(LT2, <, S.lt)
            VM_CMP2(LE2, <=, S.le)
            VM_CMP2(GT2, >, S.gt)
            VM_CMP2(GE2, >=, S.ge)
            VM_CMP2(NUM_EQ2, ==, S.num_eq)
            #undef VM_CMP2

            VM_CASE(LT_IMM) {
                int16_t imm = decode_s16(instr);
                Val& a = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    if (__builtin_expect(a.is_int(), 1)) {
                        a.assign_bool_nonheap(a.as_int() < imm);
                        VM_DISPATCH_FAST();
                    }
                    if (a.is_float()) {
                        a.assign_bool_nonheap(a.as_float() < imm);
                        VM_DISPATCH_FAST();
                    }
                }
                Val va = std::move(a); a = Val::nil(); --sp;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.lt, {va, Val::make_int(imm)});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(EQ_IMM) {
                int16_t imm = decode_s16(instr);
                Val& a = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    if (__builtin_expect(a.is_int(), 1)) {
                        a.assign_bool_nonheap(a.as_int() == imm);
                        VM_DISPATCH_FAST();
                    }
                    if (a.is_float()) {
                        a.assign_bool_nonheap(a.as_float() == imm);
                        VM_DISPATCH_FAST();
                    }
                }
                Val va = std::move(a); a = Val::nil(); --sp;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.num_eq, {va, Val::make_int(imm)});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(ADD_LOCAL_IMM) {
                const Val& a = stack[cur_fp + decode_a(instr)];
                int16_t imm = decode_s16(instr);
                if (__builtin_expect(root_env->prim_epoch() == 0 && a.is_int(), 1)) {
                    int64_t res = 0;
                    if (__builtin_expect(checked_add_i64(a.as_int(), imm, res), 1)) {
                        stack[sp++].assign_int_nonheap(res);
                    } else {
                        stack[sp++].assign_float_nonheap(static_cast<double>(a.as_int()) + static_cast<double>(imm));
                    }
                    VM_DISPATCH_FAST();
                }
                if (root_env->prim_epoch() == 0 && a.is_float()) {
                    stack[sp++].assign_float_nonheap(a.as_float() + imm);
                    VM_DISPATCH_FAST();
                }
                Val va = a;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.add, {va, Val::make_int(imm)});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(SUB_LOCAL_IMM) {
                const Val& a = stack[cur_fp + decode_a(instr)];
                int16_t imm = decode_s16(instr);
                if (__builtin_expect(root_env->prim_epoch() == 0 && a.is_int(), 1)) {
                    int64_t res = 0;
                    if (__builtin_expect(checked_sub_i64(a.as_int(), imm, res), 1)) {
                        stack[sp++].assign_int_nonheap(res);
                    } else {
                        stack[sp++].assign_float_nonheap(static_cast<double>(a.as_int()) - static_cast<double>(imm));
                    }
                    VM_DISPATCH_FAST();
                }
                if (root_env->prim_epoch() == 0 && a.is_float()) {
                    stack[sp++].assign_float_nonheap(a.as_float() - imm);
                    VM_DISPATCH_FAST();
                }
                Val va = a;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.sub, {va, Val::make_int(imm)});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(LT_LOCAL_IMM) {
                const Val& a = stack[cur_fp + decode_a(instr)];
                int16_t imm = decode_s16(instr);
                if (__builtin_expect(root_env->prim_epoch() == 0 && a.is_int(), 1)) {
                    stack[sp++].assign_bool_nonheap(a.as_int() < imm);
                    VM_DISPATCH_FAST();
                }
                if (root_env->prim_epoch() == 0 && a.is_float()) {
                    stack[sp++].assign_bool_nonheap(a.as_float() < imm);
                    VM_DISPATCH_FAST();
                }
                Val va = a;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.lt, {va, Val::make_int(imm)});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(EQ_LOCAL_IMM) {
                const Val& a = stack[cur_fp + decode_a(instr)];
                int16_t imm = decode_s16(instr);
                if (__builtin_expect(root_env->prim_epoch() == 0 && a.is_int(), 1)) {
                    stack[sp++].assign_bool_nonheap(a.as_int() == imm);
                    VM_DISPATCH_FAST();
                }
                if (root_env->prim_epoch() == 0 && a.is_float()) {
                    stack[sp++].assign_bool_nonheap(a.as_float() == imm);
                    VM_DISPATCH_FAST();
                }
                Val va = a;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.num_eq, {va, Val::make_int(imm)});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(ADD_LOCAL_LOCAL) {
                const Val& a = stack[cur_fp + decode_a(instr)];
                const Val& b = stack[cur_fp + decode_b(instr)];
                if (__builtin_expect(root_env->prim_epoch() == 0 && a.is_int() && b.is_int(), 1)) {
                    int64_t res = 0;
                    if (__builtin_expect(checked_add_i64(a.as_int(), b.as_int(), res), 1)) {
                        stack[sp++].assign_int_nonheap(res);
                    } else {
                        stack[sp++].assign_float_nonheap(static_cast<double>(a.as_int()) + static_cast<double>(b.as_int()));
                    }
                    VM_DISPATCH_FAST();
                }
                if (root_env->prim_epoch() == 0 && a.is_number() && b.is_number()) {
                    stack[sp++].assign_float_nonheap(a.as_number() + b.as_number());
                    VM_DISPATCH_FAST();
                }
                Val va = a, vb = b;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.add, {va, vb});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(NOT1) {
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    stack[sp - 1] = Val::make_bool(!stack[sp - 1].is_truthy());
                    VM_DISPATCH_FAST();
                }
                Val va = std::move(stack[--sp]); stack[sp] = Val::nil();
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.not_s, {va});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(ZERO_P1) {
                Val& a = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0 && a.is_number(), 1)) {
                    a.assign_bool_nonheap(a.is_int() ? (a.as_int() == 0) : (a.as_float() == 0.0));
                    VM_DISPATCH_FAST();
                }
                Val va = std::move(a); a = Val::nil(); --sp;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.zero_p, {va});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(NULL_P1) {
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    stack[sp - 1] = Val::make_bool(stack[sp - 1].is_nil());
                    VM_DISPATCH_FAST();
                }
                Val va = std::move(stack[--sp]); stack[sp] = Val::nil();
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.null_p, {va});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(CONS2) {
                Val d = std::move(stack[--sp]); stack[sp] = Val::nil();
                Val a = std::move(stack[--sp]); stack[sp] = Val::nil();
                stack[sp++] = make_cons(std::move(a), std::move(d));
                VM_DISPATCH();
            }

            VM_CASE(CAR1) {
                Val& a = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0 && a.is_cons(), 1)) {
                    Val res = a.as_cons()->car();
                    a = std::move(res);
                    VM_DISPATCH();
                }
                Val va = std::move(a); a = Val::nil(); --sp;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.car_s, {va});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(CDR1) {
                Val& a = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0 && a.is_cons(), 1)) {
                    Val res = a.as_cons()->cdr();
                    a = std::move(res);
                    VM_DISPATCH();
                }
                Val va = std::move(a); a = Val::nil(); --sp;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.cdr_s, {va});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(EQ_P2) {
                Val& a = stack[sp - 2];
                Val& b = stack[sp - 1];
                if (__builtin_expect(root_env->prim_epoch() == 0, 1)) {
                    bool res = a.eq(b);
                    a = Val::make_bool(res);
                    if (b.is_heap()) b = Val::nil();
                    --sp;
                    VM_DISPATCH_FAST();
                }
                Val va = std::move(a), vb = std::move(b);
                a = Val::nil(); b = Val::nil(); sp -= 2;
                sync_to_vm();
                Val r = vm_call_fallback_prim(env, S.eq_p, {va, vb});
                reload_from_vm();
                stack[sp++] = std::move(r);
                VM_DISPATCH();
            }

            VM_CASE(PUSH_HANDLER) {
                vm.handlers.push_back(ExceptionHandler{
                    vm.frame_sp, sp, ip + decode_s16(instr)
                });
                VM_DISPATCH_FAST();
            }

            VM_CASE(POP_HANDLER) {
                vm.handlers.pop_back();
                VM_DISPATCH_FAST();
            }

            VM_CASE(BUILD_LIST) {
                uint16_t cnt = decode_b(instr);
                Val lst = Val::nil();
                for (uint16_t i = 0; i < cnt; ++i) {
                    lst = make_cons(std::move(stack[--sp]), std::move(lst));
                    stack[sp] = Val::nil();
                }
                stack[sp++] = std::move(lst);
                VM_DISPATCH();
            }

            VM_CASE(LIST_APPEND) {
                Val tail = std::move(stack[--sp]); stack[sp] = Val::nil();
                Val lst = std::move(stack[--sp]); stack[sp] = Val::nil();
                auto vec = list_to_vec(lst, "unquote-splicing");
                Val res = std::move(tail);
                for (auto it = vec.rbegin(); it != vec.rend(); ++it) {
                    res = make_cons(*it, std::move(res));
                }
                stack[sp++] = std::move(res);
                VM_DISPATCH();
            }

            VM_CASE(LIST_TO_VEC) {
                Val lst = std::move(stack[--sp]); stack[sp] = Val::nil();
                stack[sp++] = make_vector(list_to_vec(lst, "quasiquote vector"));
                VM_DISPATCH();
            }

            VM_CASE(DEFINE_GLOBAL) {
                Val val = std::move(stack[--sp]); stack[sp] = Val::nil();
                ConsObj* spec = proto->constants[decode_b(instr)].as_cons();
                SymbolObj* sym = spec->car().as_symbol();
                const Val& doc_val = spec->cdr();
                if (val.is_vm_closure() && val.as_vm_closure()->name().empty()) {
                    val.as_vm_closure()->set_name(sym->name());
                }
                if (env->is_protected_local(sym) ||
                    (!env->parent() && EnvObj::is_reserved_syntax_keyword(sym))) {
                    sync_to_vm();
                    env->define(sym, val);  // throws protection error before setting docs
                }
                if (doc_val.is_string()) {
                    const std::string& d = doc_val.as_string()->value();
                    if (val.is_vm_closure() && val.as_vm_closure()->doc().empty()) {
                        val.as_vm_closure()->set_doc(d);
                    }
                    set_symbol_doc(sym, d, current_source_file());
                }
                sync_to_vm();
                env->define(sym, std::move(val));
                stack[sp++] = Val::make_void();
                VM_DISPATCH();
            }

            VM_CASE(EXEC_SPECIAL) {
                uint8_t flags = decode_a(instr);
                bool ret_val = (flags & 1) != 0;
                bool use_frame_env = (flags & 2) != 0;
                Val form = proto->constants[decode_b(instr)];
                sync_to_vm();
                Val res;
                if (!use_frame_env) {
                    res = exec_special_form(form, cl->env_rc(), ret_val);
                } else {
                    auto dbg = vm_build_frame_env(vm.frame_sp - 1);
                    res = exec_special_form(form, dbg.env, ret_val);
                    vm_sync_frame_env(dbg);
                }
                reload_from_vm();
                stack[sp++] = std::move(res);
                VM_DISPATCH();
            }

#if !defined(__GNUC__)
                }  // switch
            }  // inner while
#endif
        } catch (const BreakAbortError&) {
            throw;
        } catch (LispError& e) {
            if (vm.frame_sp > base_frame_depth) {
                frame->ip = ip;
                vm.sp = sp;
            }
            if (vm.handlers.size() > base_handler_depth) {
                ExceptionHandler h = vm.handlers.back();
                vm.handlers.pop_back();
                for (size_t i = h.stack_sp; i < vm.sp; ++i) {
                    if (vm.stack[i].is_heap()) vm.stack[i] = Val::nil();
                }
                for (size_t i = h.frame_depth; i < vm.frame_sp; ++i) {
                    vm.frames[i].bound_self.reset();
                }
                vm.frame_sp = h.frame_depth;
                vm.sp = h.stack_sp;
                reload_from_vm();
                ip = h.catch_ip;
                stack[sp++] = make_string(e.what());
                continue;
            }
            if (!e.has_trace()) {
                e.set_trace(capture_error_trace());
            }
            throw;
        } catch (const std::exception& e) {
            if (vm.frame_sp > base_frame_depth) {
                frame->ip = ip;
                vm.sp = sp;
            }
            if (vm.handlers.size() > base_handler_depth) {
                ExceptionHandler h = vm.handlers.back();
                vm.handlers.pop_back();
                for (size_t i = h.stack_sp; i < vm.sp; ++i) {
                    if (vm.stack[i].is_heap()) vm.stack[i] = Val::nil();
                }
                for (size_t i = h.frame_depth; i < vm.frame_sp; ++i) {
                    vm.frames[i].bound_self.reset();
                }
                vm.frame_sp = h.frame_depth;
                vm.sp = h.stack_sp;
                reload_from_vm();
                ip = h.catch_ip;
                stack[sp++] = make_string(e.what());
                continue;
            }
            LispError wrapped(e.what());
            wrapped.set_trace(capture_error_trace());
            throw wrapped;
        }
    }
}

std::string disassemble_instruction(const ProtoObj* p, size_t i) {
    static const char* kNames[] = {
        "CONST", "INT16", "NIL", "TRUE", "FALSE", "VOID", "POP", "DUP",
        "GET_LOCAL", "SET_LOCAL", "SET_LOCAL_POP", "BOX_LOCAL",
        "GET_LOCAL_BOX", "SET_LOCAL_BOX", "SET_LOCAL_BOX_POP", "CLEAR_LOCALS",
        "GET_UPVAL", "GET_UPVAL_BOX", "SET_UPVAL_BOX", "SET_UPVAL_BOX_POP",
        "GET_GLOBAL", "SET_GLOBAL", "GET_METHOD_VAR", "SET_METHOD_VAR",
        "JUMP", "JUMP_IF_FALSE", "JUMP_IF_FALSE_KEEP", "JUMP_IF_TRUE_KEEP",
        "CLOSURE", "CALL", "TAIL_CALL", "RETURN",
        "ADD2", "SUB2", "MUL2", "DIV2", "NEG1", "ADD_IMM", "SUB_IMM",
        "LT2", "LE2", "GT2", "GE2", "NUM_EQ2", "LT_IMM", "EQ_IMM",
        "ADD_LOCAL_IMM", "SUB_LOCAL_IMM", "LT_LOCAL_IMM", "EQ_LOCAL_IMM", "ADD_LOCAL_LOCAL",
        "NOT1", "ZERO_P1", "NULL_P1", "CONS2", "CAR1", "CDR1", "EQ_P2",
        "PUSH_HANDLER", "POP_HANDLER",
        "BUILD_LIST", "LIST_APPEND", "LIST_TO_VEC",
        "DEFINE_GLOBAL", "EXEC_SPECIAL",
    };
    if (!p || i >= p->code.size()) return "";
    uint32_t ins = p->code[i];
    Op op = decode_op(ins);
    uint8_t a = decode_a(ins);
    uint16_t b = decode_b(ins);
    int16_t s = decode_s16(ins);
    std::string out = kNames[static_cast<size_t>(op)];
    switch (op) {
        case Op::OP_CONST:
        case Op::CLOSURE:
        case Op::EXEC_SPECIAL:
            out += " #" + std::to_string(b) + " (" + p->constants[b].to_repr() + ")";
            break;
        case Op::DEFINE_GLOBAL:
            out += " " + p->constants[b].as_cons()->car().as_symbol()->name();
            break;
        case Op::GET_GLOBAL:
        case Op::SET_GLOBAL:
        case Op::GET_METHOD_VAR:
        case Op::SET_METHOD_VAR:
            out += " " + p->global_caches[b].sym->name();
            break;
        case Op::ADD_LOCAL_IMM:
        case Op::SUB_LOCAL_IMM:
        case Op::LT_LOCAL_IMM:
        case Op::EQ_LOCAL_IMM:
            out += " local[" + std::to_string(a) + "], " + std::to_string(s);
            break;
        case Op::ADD_LOCAL_LOCAL:
            out += " local[" + std::to_string(a) + "], local[" + std::to_string(b) + "]";
            break;
        case Op::INT16:
        case Op::ADD_IMM:
        case Op::SUB_IMM:
        case Op::LT_IMM:
        case Op::EQ_IMM:
            out += " " + std::to_string(s);
            break;
        case Op::JUMP:
        case Op::JUMP_IF_FALSE:
        case Op::JUMP_IF_FALSE_KEEP:
        case Op::JUMP_IF_TRUE_KEEP:
        case Op::PUSH_HANDLER:
            out += " -> " + std::to_string(static_cast<int>(i) + 1 + s);
            break;
        case Op::CLEAR_LOCALS:
            out += " slot=" + std::to_string(b) + " count=" + std::to_string(a);
            break;
        case Op::GET_LOCAL:
        case Op::SET_LOCAL:
        case Op::SET_LOCAL_POP:
        case Op::BOX_LOCAL:
        case Op::GET_LOCAL_BOX:
        case Op::SET_LOCAL_BOX:
        case Op::SET_LOCAL_BOX_POP:
        case Op::GET_UPVAL:
        case Op::GET_UPVAL_BOX:
        case Op::SET_UPVAL_BOX:
        case Op::SET_UPVAL_BOX_POP:
        case Op::CALL:
        case Op::TAIL_CALL:
        case Op::BUILD_LIST:
            out += " " + std::to_string(b);
            break;
        default:
            break;
    }
    return out;
}

std::string disassemble_closure(VmClosureObj* cl) {
    ProtoObj* p = cl->proto();
    std::string out = "Disassembly of " + p->format_signature() +
                      " (params=" + std::to_string(p->num_params) +
                      ", locals=" + std::to_string(p->num_locals) +
                      ", upvals=" + std::to_string(p->upvalues.size()) + "):\n";
    for (size_t i = 0; i < p->code.size(); ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "  %04zu  ", i);
        out += buf;
        out += disassemble_instruction(p, i);
        out += "\n";
    }
    return out;
}

// ==================== Debugger / Break REPL Inspection API ====================

size_t vm_frame_count() {
    return vm_state().frame_sp;
}

std::vector<VmFrameSummary> vm_backtrace() {
    VmState& vm = vm_state();
    std::vector<VmFrameSummary> out;
    out.reserve(vm.frame_sp);
    for (size_t i = 0; i < vm.frame_sp; ++i) {
        const CallFrame& f = vm.frames[i];
        uint32_t pc = 0;
        uint32_t line = 0;
        std::string sexpr;
        if (f.proto && f.ip && !f.proto->code.empty()) {
            const uint32_t* base = f.proto->code.data();
            if (f.ip >= base) pc = static_cast<uint32_t>(f.ip - base);
            uint32_t instr_pc = (pc > 0) ? (pc - 1) : 0;
            if (instr_pc >= f.proto->code.size()) {
                instr_pc = static_cast<uint32_t>(f.proto->code.size() - 1);
            }
            if (instr_pc < f.proto->pc_to_line.size() && f.proto->pc_to_line[instr_pc] > 0) {
                line = f.proto->pc_to_line[instr_pc];
            } else {
                line = f.proto->source_line;
            }
            if (instr_pc < f.proto->pc_to_source.size()) {
                int32_t sid = f.proto->pc_to_source[instr_pc];
                if (sid >= 0 && static_cast<size_t>(sid) < f.proto->source_exprs.size()) {
                    sexpr = f.proto->source_exprs[static_cast<size_t>(sid)];
                }
            }
        } else if (f.proto) {
            line = f.proto->source_line;
        }
        out.push_back(VmFrameSummary{
            i,
            f.proto ? f.proto->name : "",
            f.proto ? f.proto->source_file : "",
            pc,
            line,
            std::move(sexpr)
        });
    }
    return out;
}

VmDebugContext vm_build_frame_env(size_t frame_idx) {
    VmState& vm = vm_state();
    VmDebugContext ctx;
    ctx.frame_idx = frame_idx;
    if (frame_idx >= vm.frame_sp) {
        return ctx;
    }

    const CallFrame& f = vm.frames[frame_idx];
    VmClosureObj* cl = f.closure;
    ProtoObj* p = f.proto;
    Rc<EnvObj> base_env = cl ? cl->env_rc() : nullptr;

    // Preserve OOP `self` field scope: locals -> upvalues -> self fields -> enclosing/global env
    Rc<EnvObj> upval_env = make_rc<EnvObj>(base_env, f.bound_self);
    Rc<EnvObj> frame_env = make_rc<EnvObj>(upval_env, nullptr);

    // 1. Bind captured upvalues in `upval_env`
    if (cl && p) {
        size_t nu = std::min(cl->upvalues().size(), p->upvalue_names.size());
        for (size_t i = 0; i < nu; ++i) {
            SymbolObj* sym = p->upvalue_names[i];
            if (!sym) continue;
            Val v = cl->upvalues()[i];
            bool boxed = (i < p->upvalues.size()) && p->upvalues[i].is_boxed;
            if (boxed && v.is_box()) {
                v = v.as_box()->value();
                ctx.upval_syms.push_back(sym);
                ctx.upval_indices.push_back(i);
                ctx.upval_vals.push_back(v);
            }
            upval_env->define(sym, std::move(v));
        }
    }

    // 2. Bind active locals at the frame's current PC (in declaration order so inner scopes shadow outer)
    uint32_t pc = 0;
    if (p && f.ip && !p->code.empty()) {
        const uint32_t* base = p->code.data();
        if (f.ip >= base) pc = static_cast<uint32_t>(f.ip - base);
    }
    if (p) {
        // Track last active entry per symbol (innermost shadowing)
        std::vector<const LocalDebugInfo*> active;
        for (const auto& info : p->local_debug) {
            if (info.start_pc <= pc && pc <= info.end_pc) {
                active.push_back(&info);
            }
        }
        // Build map of symbol -> innermost LocalDebugInfo so sync writes back cleanly
        std::unordered_map<SymbolObj*, const LocalDebugInfo*> sym_to_info;
        std::vector<SymbolObj*> sym_order;
        for (const auto* info : active) {
            if (!sym_to_info.count(info->name)) {
                sym_order.push_back(info->name);
            }
            sym_to_info[info->name] = info;
        }
        for (SymbolObj* sym : sym_order) {
            const LocalDebugInfo* info = sym_to_info[sym];
            size_t abs_slot = f.fp + info->slot;
            if (abs_slot >= vm.stack.size()) continue;
            Val v = vm.stack[abs_slot];
            if (info->is_boxed && v.is_box()) {
                v = v.as_box()->value();
            }
            frame_env->define(sym, v);
            ctx.local_syms.push_back(sym);
            ctx.local_slots.push_back(info->slot);
            ctx.local_boxed.push_back(info->is_boxed);
            ctx.local_vals.push_back(std::move(v));
        }
    }

    ctx.env = std::move(frame_env);
    return ctx;
}

void vm_sync_frame_env(VmDebugContext& ctx) {
    VmState& vm = vm_state();
    if (!ctx.env || ctx.frame_idx >= vm.frame_sp) return;
    const CallFrame& f = vm.frames[ctx.frame_idx];

    // Write back any mutated local variable to the live VM stack slot (or BoxObj)
    for (size_t i = 0; i < ctx.local_syms.size(); ++i) {
        Val* slot_val = ctx.env->find_local_slot(ctx.local_syms[i]);
        if (!slot_val) continue;
        if (!slot_val->eq(ctx.local_vals[i])) {
            size_t abs_slot = f.fp + ctx.local_slots[i];
            if (abs_slot < vm.stack.size()) {
                if (ctx.local_boxed[i] && vm.stack[abs_slot].is_box()) {
                    vm.stack[abs_slot].as_box()->set(*slot_val);
                } else {
                    vm.stack[abs_slot] = *slot_val;
                }
            }
            ctx.local_vals[i] = *slot_val;
        }
    }

    // Write back any mutated boxed upvalue (stored in parent `upval_env`)
    if (f.closure && ctx.env->parent()) {
        EnvObj* upval_env = ctx.env->parent();
        auto& uvs = f.closure->upvalues_mut();
        for (size_t i = 0; i < ctx.upval_syms.size(); ++i) {
            Val* slot_val = upval_env->find_local_slot(ctx.upval_syms[i]);
            if (!slot_val) continue;
            if (!slot_val->eq(ctx.upval_vals[i])) {
                size_t uidx = ctx.upval_indices[i];
                if (uidx < uvs.size() && uvs[uidx].is_box()) {
                    uvs[uidx].as_box()->set(*slot_val);
                }
                ctx.upval_vals[i] = *slot_val;
            }
        }
    }
}

void vm_print_frame_locals(size_t frame_idx) {
    VmState& vm = vm_state();
    if (frame_idx >= vm.frame_sp) {
        std::cout << "  (no active frame)\n" << std::flush;
        return;
    }
    const CallFrame& f = vm.frames[frame_idx];
    VmDebugContext ctx = vm_build_frame_env(frame_idx);
    bool any = false;

    if (f.bound_self) {
        std::cout << "  self (" << f.bound_self->cls()->name() << "):\n";
        f.bound_self->for_each_field([&](SymbolObj* sym, const Val& val) {
            std::cout << "    " << sym->name() << " = " << val.to_repr() << "\n";
            any = true;
        });
    }
    if (f.closure && f.proto) {
        size_t nu = std::min(f.closure->upvalues().size(), f.proto->upvalue_names.size());
        if (nu > 0) {
            std::cout << "  upvalues:\n";
            for (size_t i = 0; i < nu; ++i) {
                SymbolObj* sym = f.proto->upvalue_names[i];
                if (!sym) continue;
                Val v = f.closure->upvalues()[i];
                bool boxed = (i < f.proto->upvalues.size()) && f.proto->upvalues[i].is_boxed;
                if (boxed && v.is_box()) v = v.as_box()->value();
                std::cout << "    " << sym->name() << " = " << v.to_repr() << "\n";
                any = true;
            }
        }
    }
    if (!ctx.local_syms.empty()) {
        std::cout << "  locals:\n";
        for (size_t i = 0; i < ctx.local_syms.size(); ++i) {
            std::cout << "    " << ctx.local_syms[i]->name() << " = " << ctx.local_vals[i].to_repr() << "\n";
            any = true;
        }
    }
    if (!any) {
        std::cout << "  (no local bindings in this frame)\n";
    }
    std::cout << std::flush;
}

// ==================== Execution Tracer VM Snapshotter ====================

bool vm_peek_trace_location(size_t base_frame_depth, TraceTopLocation& out) {
    VmState& vm = vm_state();
    if (vm.frame_sp <= base_frame_depth) return false;
    const CallFrame& f = vm.frames[vm.frame_sp - 1];
    ProtoObj* p = f.proto;
    if (!p || !f.ip || p->code.empty()) return false;
    const uint32_t* base = p->code.data();
    uint32_t pc = (f.ip >= base) ? static_cast<uint32_t>(f.ip - base) : 0;
    out.frame_depth = vm.frame_sp - base_frame_depth;
    out.proto = p;
    out.pc = pc;
    out.source_id = (pc < p->pc_to_source.size()) ? p->pc_to_source[pc] : -1;
    return true;
}

void vm_capture_trace_snapshot(size_t base_frame_depth, TraceStateSnapshot& out, const TraceConfig& cfg) {
    VmState& vm = vm_state();
    if (vm.frame_sp <= base_frame_depth) {
        out.frame_depth = 0;
        return;
    }
    const bool keep_raw = (cfg.format == TraceOutputFormat::Sexpr);
    out.frame_depth = vm.frame_sp - base_frame_depth;
    out.frames.reserve(out.frame_depth);

    for (size_t fi = base_frame_depth; fi < vm.frame_sp; ++fi) {
        const CallFrame& f = vm.frames[fi];
        ProtoObj* p = f.proto;
        uint32_t pc = 0;
        if (p && f.ip && !p->code.empty()) {
            const uint32_t* base = p->code.data();
            if (f.ip >= base) pc = static_cast<uint32_t>(f.ip - base);
        }

        TraceFrameSnapshot fs;
        fs.fn_name = (p && !p->name.empty()) ? p->name : "<lambda>";
        fs.source_file = p ? p->source_file : "";
        fs.pc = pc;
        fs.depth = fi - base_frame_depth;

        // Active locals at current PC (innermost shadowing preserved)
        if (p) {
            std::unordered_map<SymbolObj*, const LocalDebugInfo*> sym_to_info;
            std::vector<SymbolObj*> sym_order;
            for (const auto& info : p->local_debug) {
                if (info.start_pc <= pc && pc <= info.end_pc) {
                    if (!sym_to_info.count(info.name)) {
                        sym_order.push_back(info.name);
                    }
                    sym_to_info[info.name] = &info;
                }
            }
            for (SymbolObj* sym : sym_order) {
                const LocalDebugInfo* info = sym_to_info[sym];
                size_t abs_slot = f.fp + info->slot;
                if (abs_slot >= vm.stack.size()) continue;
                Val v = vm.stack[abs_slot];
                if (info->is_boxed && v.is_box()) v = v.as_box()->value();
                TraceVarEntry entry;
                entry.name = sym->name();
                entry.json = trace_val_to_json(v, cfg);
                if (keep_raw) entry.raw = std::move(v);
                fs.locals.push_back(std::move(entry));
            }
        }

        // Captured upvalues
        if (cfg.include_upvalues && f.closure && p) {
            size_t nu = std::min(f.closure->upvalues().size(), p->upvalue_names.size());
            for (size_t i = 0; i < nu; ++i) {
                SymbolObj* sym = p->upvalue_names[i];
                if (!sym) continue;
                Val v = f.closure->upvalues()[i];
                bool boxed = (i < p->upvalues.size()) && p->upvalues[i].is_boxed;
                if (boxed && v.is_box()) v = v.as_box()->value();
                TraceVarEntry entry;
                entry.name = sym->name();
                entry.json = trace_val_to_json(v, cfg);
                if (keep_raw) entry.raw = std::move(v);
                fs.upvalues.push_back(std::move(entry));
            }
        }

        // OOP `self` fields (sorted deterministically by field name for reproducible CWM tokens!)
        if (cfg.include_self_fields && f.bound_self) {
            fs.self_class = f.bound_self->cls()->name();
            std::vector<std::pair<std::string, Val>> fvec;
            fvec.reserve(f.bound_self->field_count());
            f.bound_self->for_each_field([&](SymbolObj* sym, const Val& val) {
                fvec.emplace_back(sym->name(), val);
            });
            std::sort(fvec.begin(), fvec.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            for (auto& kv : fvec) {
                TraceVarEntry entry;
                entry.name = std::move(kv.first);
                entry.json = trace_val_to_json(kv.second, cfg);
                if (keep_raw) entry.raw = std::move(kv.second);
                fs.self_fields.push_back(std::move(entry));
            }
        }

        out.frames.push_back(std::move(fs));
    }

    // Active top-frame instruction metadata + operand stack
    const CallFrame& top = vm.frames[vm.frame_sp - 1];
    ProtoObj* tp = top.proto;
    uint32_t tpc = 0;
    if (tp && top.ip && !tp->code.empty()) {
        const uint32_t* base = tp->code.data();
        if (top.ip >= base) tpc = static_cast<uint32_t>(top.ip - base);
    }
    out.top_proto = tp;
    out.top_pc = tpc;
    out.top_fn = (tp && !tp->name.empty()) ? tp->name : "<lambda>";
    out.top_file = tp ? tp->source_file : "";
    out.top_source_id = (tp && tpc < tp->pc_to_source.size()) ? tp->pc_to_source[tpc] : -1;
    if (tp && out.top_source_id >= 0 && static_cast<size_t>(out.top_source_id) < tp->source_exprs.size()) {
        out.top_source = tp->source_exprs[out.top_source_id];
    }
    out.top_op = disassemble_instruction(tp, tpc);

    if (cfg.include_stack && tp) {
        size_t op_base = top.fp + tp->num_locals;
        if (vm.sp > op_base) {
            size_t start = (vm.sp - op_base > cfg.max_stack_items) ? (vm.sp - cfg.max_stack_items) : op_base;
            for (size_t si = start; si < vm.sp; ++si) {
                out.operand_stack.push_back(trace_val_to_json(vm.stack[si], cfg));
                if (keep_raw) out.operand_stack_raw.push_back(vm.stack[si]);
            }
        }
    }
}

}  // namespace litorch
