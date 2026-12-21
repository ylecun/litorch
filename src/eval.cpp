#include "eval.hpp"
#include "debug.hpp"
#include "platform.hpp"
#include "trace.hpp"
#include "reader.hpp"
#include "remote.hpp"
#include "torch_hooks.hpp"
#include "vm.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#if !defined(_WIN32)
#  include <unistd.h>
#endif

namespace litorch {

namespace {

// Parse formal parameter list:
//   sym                 -> params=[], rest=sym
//   (a b c)             -> params=[a,b,c], rest=nullptr
//   (a b . rest)        -> params=[a,b], rest=rest
void parse_formals(const Val& formals,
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

Rc<EnvObj> bind_params(const std::vector<SymbolObj*>& params,
                       SymbolObj* rest_param,
                       const std::vector<Val>& args,
                       const Rc<EnvObj>& parent_env,
                       const std::string& name) {
    if (rest_param == nullptr) {
        if (args.size() != params.size()) {
            throw LispError("arity error" + (name.empty() ? "" : " in " + name) +
                            ": expected " + std::to_string(params.size()) +
                            " argument(s), got " + std::to_string(args.size()));
        }
    } else {
        if (args.size() < params.size()) {
            throw LispError("arity error" + (name.empty() ? "" : " in " + name) +
                            ": expected at least " + std::to_string(params.size()) +
                            " argument(s), got " + std::to_string(args.size()));
        }
    }
    Rc<EnvObj> frame = make_rc<EnvObj>(parent_env);
    for (size_t i = 0; i < params.size(); ++i) {
        frame->define(params[i], args[i]);
    }
    if (rest_param != nullptr) {
        Val rest_list = Val::nil();
        for (size_t i = args.size(); i > params.size(); --i) {
            rest_list = make_cons(args[i - 1], std::move(rest_list));
        }
        frame->define(rest_param, std::move(rest_list));
    }
    return frame;
}

Val eval_quasiquote(const Val& form, const Rc<EnvObj>& env, int depth) {
    static SymbolObj* sym_qq = intern_symbol("quasiquote");
    static SymbolObj* sym_uq = intern_symbol("unquote");
    static SymbolObj* sym_uqs = intern_symbol("unquote-splicing");

    if (form.is_vector()) {
        const auto& elems = form.as_vector()->elems();
        std::vector<Val> out;
        for (const auto& el : elems) {
            if (depth == 1 && el.is_cons() && el.as_cons()->car().is_symbol() &&
                el.as_cons()->car().as_symbol() == sym_uqs) {
                Val args = el.as_cons()->cdr();
                if (!args.is_cons() || !args.as_cons()->cdr().is_nil()) {
                    throw LispError("unquote-splicing: expects 1 argument");
                }
                Val spliced = eval(args.as_cons()->car(), env);
                auto vec = list_to_vec(spliced, "unquote-splicing");
                out.insert(out.end(), vec.begin(), vec.end());
            } else {
                out.push_back(eval_quasiquote(el, env, depth));
            }
        }
        return make_vector(std::move(out));
    }

    if (!form.is_cons()) {
        return form;
    }

    ConsObj* c = form.as_cons();
    if (c->car().is_symbol()) {
        SymbolObj* head = c->car().as_symbol();
        if (head == sym_uq) {
            if (!c->cdr().is_cons() || !c->cdr().as_cons()->cdr().is_nil()) {
                throw LispError("unquote: expects 1 argument");
            }
            if (depth == 1) {
                return eval(c->cdr().as_cons()->car(), env);
            }
            return make_cons(c->car(),
                             make_cons(eval_quasiquote(c->cdr().as_cons()->car(), env, depth - 1),
                                       Val::nil()));
        }
        if (head == sym_qq) {
            if (!c->cdr().is_cons() || !c->cdr().as_cons()->cdr().is_nil()) {
                throw LispError("quasiquote: expects 1 argument");
            }
            return make_cons(c->car(),
                             make_cons(eval_quasiquote(c->cdr().as_cons()->car(), env, depth + 1),
                                       Val::nil()));
        }
    }

    // Walk list elements handling unquote-splicing
    std::vector<Val> items;
    Val cur = form;
    Val tail = Val::nil();
    while (cur.is_cons()) {
        ConsObj* cell = cur.as_cons();
        const Val& el = cell->car();
        if (depth == 1 && el.is_cons() && el.as_cons()->car().is_symbol() &&
            el.as_cons()->car().as_symbol() == sym_uqs) {
            Val args = el.as_cons()->cdr();
            if (!args.is_cons() || !args.as_cons()->cdr().is_nil()) {
                throw LispError("unquote-splicing: expects 1 argument");
            }
            Val spliced = eval(args.as_cons()->car(), env);
            auto vec = list_to_vec(spliced, "unquote-splicing");
            items.insert(items.end(), vec.begin(), vec.end());
        } else {
            items.push_back(eval_quasiquote(el, env, depth));
        }
        cur = cell->cdr();
    }
    if (!cur.is_nil()) {
        tail = eval_quasiquote(cur, env, depth);
    }
    Val res = std::move(tail);
    for (auto it = items.rbegin(); it != items.rend(); ++it) {
        res = make_cons(*it, std::move(res));
    }
    return res;
}

// Extract optional leading docstring literal when body has >= 2 forms.
std::string extract_docstring(Val& body) {
    if (body.is_cons() && body.as_cons()->car().is_string() && body.as_cons()->cdr().is_cons()) {
        std::string doc = body.as_cons()->car().as_string()->value();
        body = body.as_cons()->cdr();
        return doc;
    }
    return "";
}

std::string first_line(const std::string& s) {
    auto pos = s.find('\n');
    return (pos == std::string::npos) ? s : s.substr(0, pos);
}

std::string to_lower_str(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

void print_class_help(ClassObj* cls) {
    std::cout << "Class: " << cls->name();
    if (cls->parent()) {
        std::cout << "  (inherits " << cls->parent()->name() << ")";
    }
    std::cout << "\n";
    if (!cls->source_file().empty()) {
        std::cout << "Defined in: " << cls->source_file() << "\n";
    }
    if (!cls->doc().empty()) {
        std::cout << "\n" << cls->doc() << "\n";
    }
    auto fields = cls->all_fields();
    if (!fields.empty()) {
        std::cout << "\nFields:";
        for (const auto& f : fields) {
            std::cout << " " << f.name->name();
        }
        std::cout << "\n";
    }
    auto mnames = cls->all_method_names();
    std::sort(mnames.begin(), mnames.end(), [](SymbolObj* a, SymbolObj* b) {
        return a->name() < b->name();
    });
    if (!mnames.empty()) {
        std::cout << "\nMethods:\n";
        for (SymbolObj* mn : mnames) {
            ClassObj* owner = nullptr;
            const MethodEntry* entry = cls->lookup_method(mn, &owner);
            std::string sig = "(" + mn->name() + " ...)";
            std::string mdoc;
            if (entry && entry->proc.is_vm_closure()) {
                VmClosureObj* cl = entry->proc.as_vm_closure();
                size_t skip = entry->inject_super ? 2 : 1;
                sig = "(" + mn->name();
                for (size_t i = skip; i < cl->proto()->param_names.size(); ++i) {
                    sig += " " + cl->proto()->param_names[i]->name();
                }
                if (cl->proto()->rest_name) sig += " . " + cl->proto()->rest_name->name();
                sig += ")";
                mdoc = cl->doc();
            } else if (entry && entry->proc.is_closure()) {
                ClosureObj* cl = entry->proc.as_closure();
                size_t skip = entry->inject_super ? 2 : 1;
                std::string raw_sig = cl->format_signature(skip);
                // Replace Class.method prefix with just method name for clarity
                auto dot = cl->name().rfind('.');
                std::string short_name = (dot == std::string::npos) ? mn->name() : cl->name().substr(dot + 1);
                sig = "(" + short_name;
                for (size_t i = skip; i < cl->params().size(); ++i) {
                    sig += " " + cl->params()[i]->name();
                }
                if (cl->rest_param()) sig += " . " + cl->rest_param()->name();
                sig += ")";
                mdoc = cl->doc();
            }
            std::cout << "  " << sig;
            if (owner && owner != cls) {
                std::cout << "  [" << owner->name() << "]";
            }
            if (!mdoc.empty()) {
                std::cout << "\n      " << first_line(mdoc);
            }
            std::cout << "\n";
        }
    }
    std::cout << std::flush;
}

void print_method_help(ClassObj* cls, SymbolObj* mname) {
    ClassObj* owner = nullptr;
    const MethodEntry* entry = cls->lookup_method(mname, &owner);
    if (!entry) {
        std::cout << "Class '" << cls->name() << "' has no method '" << mname->name() << "'.\n" << std::flush;
        return;
    }
    std::cout << "Method: " << cls->name() << "." << mname->name();
    if (owner && owner != cls) {
        std::cout << "  (inherited from " << owner->name() << ")";
    }
    std::cout << "\n";
    if (entry->proc.is_vm_closure()) {
        VmClosureObj* cl = entry->proc.as_vm_closure();
        size_t skip = entry->inject_super ? 2 : 1;
        std::cout << "Signature: (" << mname->name();
        for (size_t i = skip; i < cl->proto()->param_names.size(); ++i) {
            std::cout << " " << cl->proto()->param_names[i]->name();
        }
        if (cl->proto()->rest_name) std::cout << " . " << cl->proto()->rest_name->name();
        std::cout << ")\n";
        if (!cl->source_file().empty()) {
            std::cout << "Defined in: " << cl->source_file() << "\n";
        }
        if (!cl->doc().empty()) {
            std::cout << "\n" << cl->doc() << "\n";
        } else {
            std::cout << "\n(no docstring)\n";
        }
    } else if (entry->proc.is_closure()) {
        ClosureObj* cl = entry->proc.as_closure();
        size_t skip = entry->inject_super ? 2 : 1;
        std::cout << "Signature: (" << mname->name();
        for (size_t i = skip; i < cl->params().size(); ++i) {
            std::cout << " " << cl->params()[i]->name();
        }
        if (cl->rest_param()) std::cout << " . " << cl->rest_param()->name();
        std::cout << ")\n";
        if (!cl->source_file().empty()) {
            std::cout << "Defined in: " << cl->source_file() << "\n";
        }
        if (!cl->doc().empty()) {
            std::cout << "\n" << cl->doc() << "\n";
        } else {
            std::cout << "\n(no docstring)\n";
        }
    } else if (entry->proc.is_builtin()) {
        const auto& d = entry->proc.as_builtin()->doc();
        std::cout << "\n" << (d.empty() ? "(no docstring)" : d) << "\n";
    }
    std::cout << std::flush;
}

void run_apropos(const std::string& pattern, EnvObj* env) {
    std::string needle = to_lower_str(pattern);
    std::vector<std::pair<std::string, std::string>> hits;
    std::unordered_map<std::string, bool> seen;

    // Collect from global/enclosing env chain
    for (EnvObj* cur = env; cur != nullptr; cur = cur->parent()) {
        for (const auto& kv : cur->bindings()) {
            const std::string& name = kv.first->name();
            if (seen.count(name)) continue;
            std::string doc = get_object_doc(kv.second);
            if (doc.empty()) doc = get_symbol_doc(kv.first);
            if (to_lower_str(name).find(needle) != std::string::npos ||
                to_lower_str(doc).find(needle) != std::string::npos) {
                seen[name] = true;
                hits.emplace_back(name, first_line(doc));
            }
        }
    }
    // Collect special forms / documented topics not bound as runtime values
    for (const auto& kv : all_symbol_docs()) {
        const std::string& name = kv.first->name();
        if (seen.count(name)) continue;
        if (to_lower_str(name).find(needle) != std::string::npos ||
            to_lower_str(kv.second).find(needle) != std::string::npos) {
            seen[name] = true;
            hits.emplace_back(name, first_line(kv.second));
        }
    }

    std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    if (hits.empty()) {
        std::cout << "No symbols matching \"" << pattern << "\".\n" << std::flush;
        return;
    }
    std::cout << "Symbols matching \"" << pattern << "\" (" << hits.size() << "):\n";
    for (const auto& h : hits) {
        std::cout << "  " << h.first;
        if (!h.second.empty()) {
            std::cout << " — " << h.second;
        }
        std::cout << "\n";
    }
    std::cout << std::flush;
}

void print_help_overview() {
    std::cout << "LiTorch Online Help\n"
              << "===================\n"
              << "Usage:\n"
              << "  (help symb)              Show documentation for a function, macro, class, special form, or variable\n"
              << "  (help Class method)      Show documentation for a class method (e.g. (help Window set-layout!))\n"
              << "  (help \"keyword\")         Search symbols & docstrings matching \"keyword\"\n"
              << "  (apropos \"keyword\")      List all matching symbols and one-line summaries\n"
              << "  (doc symb)               Return docstring as a string (or () if undocumented)\n"
              << "  (set-doc! 'symb \"...\")   Attach documentation to a symbol from any .scm file\n\n"
              << "Standard Library Topics (core runtime & lib/) — try (help <topic>):\n"
              << "  Language & VM  : language   oop   packages   match   compiler   ffi   gc\n"
              << "  DL & Systems   : tensor   nnlib   data   profile   openvino   remote\n"
              << "  Vision & Audio : image   video   audio\n\n"
              << "Bundled Package Topics (packages/, via (import \"<pkg>\") or ./lipip):\n"
              << "  Deep Learning  : jepa   diffusion   fixedpoint   llm   rl\n"
              << "  Compiler & AI  : dl_compiler (dl_opt, shape_verify, ad_compile)   sym   control   prob   z3\n"
              << "                   gofai   lean   proof_world_model   trace   dwim   translate   optim   faiss\n"
              << "  IDE & GUI      : ide   gui\n"
              << "  3D & CAD       : gl3d   opencsg   cgal\n"
              << "  Sim & Games    : mujoco   raylib\n"
              << "  Audio & Music  : music   modular   eurorack_gui   analog_synth\n"
              << "                   neural_synth   jazz_composer   jazz_chords\n"
              << "  System         : os   remote_session\n\n"
              << "Writing docstrings in .scm files:\n"
              << "  (define (f x) \"Docstring here.\" (* x x))\n"
              << "  (define PI 3.14159 \"Docstring for a variable.\")\n"
              << "  (define-class Foo () \"Class docstring.\" (method (bar x) \"Method doc.\" x))\n"
              << "  (define-native (g (n int64) -> int64) \"Native doc.\" (+ n 1))\n"
              << std::flush;
}

SymbolObj* unwrap_sym_form(const Val& form) {
    static SymbolObj* sym_quote = intern_symbol("quote");
    if (form.is_symbol()) return form.as_symbol();
    if (form.is_cons() && form.as_cons()->car().is_symbol() &&
        form.as_cons()->car().as_symbol() == sym_quote &&
        form.as_cons()->cdr().is_cons() &&
        form.as_cons()->cdr().as_cons()->car().is_symbol()) {
        return form.as_cons()->cdr().as_cons()->car().as_symbol();
    }
    return nullptr;
}

// Evaluate all expressions in a body list except the last, returning the last expression for TCO.
Val eval_body_prefix(const Val& body_list, const Rc<EnvObj>& env, const char* ctx) {
    if (!body_list.is_cons()) {
        throw LispError(std::string(ctx) + ": empty body");
    }
    Val cur = body_list;
    while (cur.as_cons()->cdr().is_cons()) {
        (void)eval(cur.as_cons()->car(), env);
        cur = cur.as_cons()->cdr();
    }
    if (!cur.as_cons()->cdr().is_nil()) {
        throw LispError(std::string(ctx) + ": improper body list");
    }
    return cur.as_cons()->car();
}

}  // namespace

Val apply_proc(const Val& proc, const std::vector<Val>& args, EnvObj* call_env) {
    if (proc.is_vm_closure()) {
        return vm_call(proc.as_vm_closure(), args, nullptr);
    }
    if (proc.is_builtin()) {
        return proc.as_builtin()->call(args, call_env);
    }
    if (proc.is_closure()) {
        ClosureObj* cl = proc.as_closure();
        Rc<EnvObj> frame = bind_params(cl->params(), cl->rest_param(), args, cl->env(), cl->name());
        Val last = eval_body_prefix(cl->body(), frame, cl->name().empty() ? "lambda" : cl->name().c_str());
        return eval(std::move(last), std::move(frame));
    }
    if (proc.is_ffi_func()) {
        return ffi_call_func(proc.as_ffi_func(), args);
    }
    if (proc.is_tensor()) {
        return tensor_dispatch(proc.as_tensor(), args);
    }
    if (proc.is_optimizer()) {
        return optimizer_dispatch(proc.as_optimizer(), args);
    }
    if (proc.is_class()) {
        return instantiate_class(proc.as_class(), args, call_env);
    }
    if (proc.is_instance()) {
        return instance_dispatch(proc.as_instance(), args, call_env);
    }
    if (proc.is_super()) {
        return super_dispatch(proc.as_super(), args, call_env);
    }
    throw LispError("cannot call non-procedure of type " + proc.type_name() + ": " + proc.to_repr());
}

namespace {

Val invoke_method_entry(InstanceObj* inst,
                        ClassObj* owner,
                        const MethodEntry& entry,
                        const std::vector<Val>& user_args,
                        EnvObj* call_env) {
    std::vector<Val> call_args;
    call_args.reserve(user_args.size() + 2);
    call_args.push_back(Val::borrow(inst));
    if (entry.inject_super) {
        if (owner && owner->parent()) {
            call_args.push_back(Val::adopt(
                new SuperObj(Rc<InstanceObj>::borrow(inst), Rc<ClassObj>::borrow(owner->parent()))));
        } else {
            call_args.push_back(Val::nil());
        }
    }
    for (const auto& a : user_args) {
        call_args.push_back(a);
    }
    if (entry.proc.is_vm_closure()) {
        return vm_call(entry.proc.as_vm_closure(), call_args, inst);
    }
    if (entry.proc.is_closure()) {
        ClosureObj* cl = entry.proc.as_closure();
        // Insert an instance-slot frame between the method's lexical definition env
        // and the method's parameter frame so fields of `self` can be read directly
        // and mutated via `(setq field val)` or `(set! field val)`.
        Rc<EnvObj> slot_env = make_rc<EnvObj>(cl->env(), Rc<InstanceObj>::borrow(inst));
        Rc<EnvObj> frame = bind_params(cl->params(), cl->rest_param(), call_args, slot_env, cl->name());
        Val last = eval_body_prefix(cl->body(), frame, cl->name().empty() ? "method" : cl->name().c_str());
        return eval(std::move(last), std::move(frame));
    }
    return apply_proc(entry.proc, call_args, call_env);
}

}  // namespace

Val instantiate_class(ClassObj* cls, const std::vector<Val>& args, EnvObj* call_env) {
    static SymbolObj* sym_init = intern_symbol("init");
    Rc<InstanceObj> inst = make_rc<InstanceObj>(Rc<ClassObj>::borrow(cls));
    auto all_f = cls->all_fields();
    for (const auto& f : all_f) {
        if (!f.default_thunk.is_nil()) {
            inst->set_field(f.name, apply_proc(f.default_thunk, {}, call_env));
        } else {
            inst->set_field(f.name, Val::nil());
        }
    }

    ClassObj* owner = nullptr;
    if (const MethodEntry* init_entry = cls->lookup_method(sym_init, &owner)) {
        (void)invoke_method_entry(inst.get(), owner, *init_entry, args, call_env);
    } else if (!args.empty()) {
        if (args.size() > all_f.size()) {
            throw LispError("constructor for " + cls->name() + ": expected at most " +
                            std::to_string(all_f.size()) + " argument(s), got " +
                            std::to_string(args.size()));
        }
        for (size_t i = 0; i < args.size(); ++i) {
            inst->set_field(all_f[i].name, args[i]);
        }
    }
    return Val::from_rc(std::move(inst));
}

Val instance_dispatch(InstanceObj* inst, const std::vector<Val>& args, EnvObj* call_env) {
    static SymbolObj* sym_call = intern_symbol("call");
    static SymbolObj* sym_class = intern_symbol("class");

    if (!args.empty() && args[0].is_symbol()) {
        SymbolObj* sym = args[0].as_symbol();
        ClassObj* owner = nullptr;
        if (const MethodEntry* entry = inst->cls()->lookup_method(sym, &owner)) {
            std::vector<Val> m_args(args.begin() + 1, args.end());
            return invoke_method_entry(inst, owner, *entry, m_args, call_env);
        }
        if (args.size() == 1 && inst->has_field(sym)) {
            return inst->get_field(sym);
        }
        if (args.size() == 1 && sym == sym_class) {
            return Val::borrow(inst->cls());
        }
    }

    // Callable object fallback: if class defines `call`, forward all arguments to it.
    ClassObj* call_owner = nullptr;
    if (const MethodEntry* call_entry = inst->cls()->lookup_method(sym_call, &call_owner)) {
        return invoke_method_entry(inst, call_owner, *call_entry, args, call_env);
    }

    if (!args.empty() && args[0].is_symbol()) {
        throw LispError("instance of " + inst->cls()->name() + " has no method or field '" +
                        args[0].as_symbol()->name() + "'");
    }
    throw LispError("instance of " + inst->cls()->name() +
                    " is not callable (pass a method symbol or define a 'call method)");
}

Val super_dispatch(SuperObj* sup, const std::vector<Val>& args, EnvObj* call_env) {
    if (args.empty() || !args[0].is_symbol()) {
        throw LispError("super: expects (super 'method args...)");
    }
    if (!sup->start_cls()) {
        throw LispError("super: class has no superclass");
    }
    SymbolObj* sym = args[0].as_symbol();
    ClassObj* owner = nullptr;
    const MethodEntry* entry = sup->start_cls()->lookup_method(sym, &owner);
    if (!entry) {
        throw LispError("super: superclass " + sup->start_cls()->name() +
                        " has no method '" + sym->name() + "'");
    }
    std::vector<Val> m_args(args.begin() + 1, args.end());
    return invoke_method_entry(sup->self(), owner, *entry, m_args, call_env);
}

// ==================== Dot-Notation Support ====================
// Enables:
//   - `(obj.method arg1 arg2)`  -> method dispatch (or callable field call)
//   - `obj.field`               -> field read (or bound method / tensor property / dict key)
//   - `a.b.c` / `(a.b.m arg)`   -> arbitrary chaining
//   - `(set! obj.field val)` / `(setq obj.field val ...)` -> field/dict mutation

bool split_dotted_symbol(SymbolObj* sym, std::vector<SymbolObj*>& parts) {
    parts.clear();
    if (!sym) return false;
    const std::string& s = sym->name();
    size_t dot = s.find('.');
    if (dot == std::string::npos) return false;
    if (dot == 0 || s.back() == '.') return false;

    size_t start = 0;
    while (true) {
        size_t next = s.find('.', start);
        if (next == std::string::npos) {
            if (start >= s.size()) return false;
            parts.push_back(intern_symbol(s.substr(start)));
            break;
        }
        if (next == start) return false;  // consecutive dots like ".." or "..."
        parts.push_back(intern_symbol(s.substr(start, next - start)));
        start = next + 1;
    }
    return parts.size() >= 2;
}

namespace {

bool is_val_callable_0arg(const Val& v) {
    if (v.is_vm_closure() || v.is_closure() || v.is_builtin() || v.is_ffi_func() || v.is_class()) {
        return true;
    }
    if (v.is_instance()) {
        static SymbolObj* sym_call = intern_symbol("call");
        return v.as_instance()->cls()->lookup_method(sym_call) != nullptr;
    }
    return false;
}

bool is_tensor_zero_arg_prop(const std::string& name) {
    return name == "shape" || name == "ndim" || name == "numel" || name == "dtype" ||
           name == "device" || name == "strides" || name == "contiguous?" ||
           name == "requires-grad?" || name == "grad" || name == "grad-fn?" ||
           name == "is-leaf?" || name == "T";
}

SymbolObj* normalize_tensor_member(SymbolObj* member) {
    if (member->name() == "T") {
        static SymbolObj* sym_t = intern_symbol("t");
        return sym_t;
    }
    return member;
}

}  // namespace

Val dot_get(const Val& obj, SymbolObj* member, EnvObj* call_env) {
    static SymbolObj* sym_class = intern_symbol("class");

    if (obj.is_instance()) {
        InstanceObj* inst = obj.as_instance();
        if (inst->has_field(member)) {
            return inst->get_field(member);
        }
        if (member == sym_class) {
            return Val::borrow(inst->cls());
        }
        if (inst->cls()->lookup_method(member) != nullptr) {
            Rc<InstanceObj> bound_inst = Rc<InstanceObj>::borrow(inst);
            return Val::adopt(new BuiltinObj(
                inst->cls()->name() + "." + member->name(),
                [bound_inst, member](const std::vector<Val>& args, EnvObj* env) -> Val {
                    std::vector<Val> msg;
                    msg.reserve(args.size() + 1);
                    msg.push_back(Val::borrow(member));
                    for (const auto& a : args) msg.push_back(a);
                    return instance_dispatch(bound_inst.get(), msg, env);
                }));
        }
        throw LispError("instance of " + inst->cls()->name() +
                        " has no field or method '" + member->name() + "'");
    }

    if (obj.is_tensor()) {
        TensorObj* t = obj.as_tensor();
        SymbolObj* m = normalize_tensor_member(member);
        if (is_tensor_zero_arg_prop(member->name())) {
            return tensor_dispatch(t, {Val::borrow(m)});
        }
        Val bound_obj = obj;
        return Val::adopt(new BuiltinObj(
            "tensor." + member->name(),
            [bound_obj, m](const std::vector<Val>& args, EnvObj*) -> Val {
                std::vector<Val> msg;
                msg.reserve(args.size() + 1);
                msg.push_back(Val::borrow(m));
                for (const auto& a : args) msg.push_back(a);
                return tensor_dispatch(bound_obj.as_tensor(), msg);
            }));
    }

    if (obj.is_dict()) {
        const auto& m = obj.as_dict()->map();
        auto it = m.find(member->name());
        if (it != m.end()) return it->second;
        throw LispError("dict has no key '" + member->name() + "'");
    }

    if (obj.is_env()) {
        EnvObj* mod = obj.as_env();
        if (Val* slot = mod->find_local_slot(member)) {
            return *slot;
        }
        throw LispError("module '" + (mod->is_module() ? mod->module_name() : "env") +
                        "' has no attribute '" + member->name() + "'");
    }

    if (obj.is_optimizer()) {
        OptimizerObj* opt = obj.as_optimizer();
        if (member->name() == "lr") {
            return optimizer_dispatch(opt, {Val::borrow(member)});
        }
        Val bound_obj = obj;
        return Val::adopt(new BuiltinObj(
            "optimizer." + member->name(),
            [bound_obj, member](const std::vector<Val>& args, EnvObj*) -> Val {
                std::vector<Val> msg;
                msg.reserve(args.size() + 1);
                msg.push_back(Val::borrow(member));
                for (const auto& a : args) msg.push_back(a);
                return optimizer_dispatch(bound_obj.as_optimizer(), msg);
            }));
    }

    if (obj.is_super()) {
        Rc<SuperObj> bound_sup = Rc<SuperObj>::borrow(obj.as_super());
        return Val::adopt(new BuiltinObj(
            "super." + member->name(),
            [bound_sup, member](const std::vector<Val>& args, EnvObj* env) -> Val {
                std::vector<Val> msg;
                msg.reserve(args.size() + 1);
                msg.push_back(Val::borrow(member));
                for (const auto& a : args) msg.push_back(a);
                return super_dispatch(bound_sup.get(), msg, env);
            }));
    }

    (void)call_env;
    throw LispError("cannot access '." + member->name() + "' on value of type " + obj.type_name());
}

Val dot_call(const Val& obj, SymbolObj* member, const std::vector<Val>& user_args, EnvObj* call_env) {
    static SymbolObj* sym_class = intern_symbol("class");

    if (obj.is_instance()) {
        InstanceObj* inst = obj.as_instance();
        ClassObj* owner = nullptr;
        if (const MethodEntry* entry = inst->cls()->lookup_method(member, &owner)) {
            return invoke_method_entry(inst, owner, *entry, user_args, call_env);
        }
        if (inst->has_field(member)) {
            Val fval = inst->get_field(member);
            if (!user_args.empty() || is_val_callable_0arg(fval)) {
                return apply_proc(fval, user_args, call_env);
            }
            return fval;
        }
        if (user_args.empty() && member == sym_class) {
            return Val::borrow(inst->cls());
        }
        throw LispError("instance of " + inst->cls()->name() +
                        " has no method or field '" + member->name() + "'");
    }

    if (obj.is_tensor()) {
        SymbolObj* m = normalize_tensor_member(member);
        std::vector<Val> msg;
        msg.reserve(user_args.size() + 1);
        msg.push_back(Val::borrow(m));
        for (const auto& a : user_args) msg.push_back(a);
        return tensor_dispatch(obj.as_tensor(), msg);
    }

    if (obj.is_optimizer()) {
        std::vector<Val> msg;
        msg.reserve(user_args.size() + 1);
        msg.push_back(Val::borrow(member));
        for (const auto& a : user_args) msg.push_back(a);
        return optimizer_dispatch(obj.as_optimizer(), msg);
    }

    if (obj.is_super()) {
        std::vector<Val> msg;
        msg.reserve(user_args.size() + 1);
        msg.push_back(Val::borrow(member));
        for (const auto& a : user_args) msg.push_back(a);
        return super_dispatch(obj.as_super(), msg, call_env);
    }

    if (obj.is_dict()) {
        const auto& m = obj.as_dict()->map();
        auto it = m.find(member->name());
        if (it != m.end()) {
            if (!user_args.empty() || is_val_callable_0arg(it->second)) {
                return apply_proc(it->second, user_args, call_env);
            }
            return it->second;
        }
        throw LispError("dict has no key '" + member->name() + "'");
    }

    if (obj.is_env()) {
        EnvObj* mod = obj.as_env();
        if (Val* slot = mod->find_local_slot(member)) {
            if (!user_args.empty() || is_val_callable_0arg(*slot)) {
                return apply_proc(*slot, user_args, call_env);
            }
            return *slot;
        }
        throw LispError("module '" + (mod->is_module() ? mod->module_name() : "env") +
                        "' has no attribute '" + member->name() + "'");
    }

    throw LispError("cannot call '." + member->name() + "' on value of type " + obj.type_name());
}

Val dot_set(const Val& obj, SymbolObj* member, const Val& value) {
    if (obj.is_instance()) {
        obj.as_instance()->set_field(member, value);
        return value;
    }
    if (obj.is_dict()) {
        obj.as_dict()->map()[member->name()] = value;
        return value;
    }
    if (obj.is_env()) {
        obj.as_env()->define(member, value);
        return value;
    }
    throw LispError("cannot set '." + member->name() + "' on value of type " + obj.type_name());
}

const Val& dot_get_builtin() {
    static Val fn = Val::adopt(new BuiltinObj("%dot-get", [](const std::vector<Val>& args, EnvObj* env) -> Val {
        if (args.size() != 2 || !args[1].is_symbol()) {
            throw LispError("%dot-get: expects (obj member-symbol)");
        }
        return dot_get(args[0], args[1].as_symbol(), env);
    }));
    return fn;
}

const Val& dot_call_builtin() {
    static Val fn = Val::adopt(new BuiltinObj("%dot-call", [](const std::vector<Val>& args, EnvObj* env) -> Val {
        if (args.size() < 2 || !args[1].is_symbol()) {
            throw LispError("%dot-call: expects (obj member-symbol args...)");
        }
        std::vector<Val> user_args(args.begin() + 2, args.end());
        return dot_call(args[0], args[1].as_symbol(), user_args, env);
    }));
    return fn;
}

const Val& dot_set_builtin() {
    static Val fn = Val::adopt(new BuiltinObj("%dot-set!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3 || !args[1].is_symbol()) {
            throw LispError("%dot-set!: expects (obj member-symbol value)");
        }
        return dot_set(args[0], args[1].as_symbol(), args[2]);
    }));
    return fn;
}

Val eval(Val expr, Rc<EnvObj> env) {
    static SymbolObj* sym_quote = intern_symbol("quote");
    static SymbolObj* sym_quasiquote = intern_symbol("quasiquote");
    static SymbolObj* sym_if = intern_symbol("if");
    static SymbolObj* sym_begin = intern_symbol("begin");
    static SymbolObj* sym_define = intern_symbol("define");
    static SymbolObj* sym_set = intern_symbol("set!");
    static SymbolObj* sym_setq = intern_symbol("setq");
    static SymbolObj* sym_lambda = intern_symbol("lambda");
    static SymbolObj* sym_lambda_u = intern_symbol("λ");
    static SymbolObj* sym_let = intern_symbol("let");
    static SymbolObj* sym_let_star = intern_symbol("let*");
    static SymbolObj* sym_letrec = intern_symbol("letrec");
    static SymbolObj* sym_letrec_star = intern_symbol("letrec*");
    static SymbolObj* sym_cond = intern_symbol("cond");
    static SymbolObj* sym_else = intern_symbol("else");
    static SymbolObj* sym_arrow = intern_symbol("=>");
    static SymbolObj* sym_case = intern_symbol("case");
    static SymbolObj* sym_and = intern_symbol("and");
    static SymbolObj* sym_or = intern_symbol("or");
    static SymbolObj* sym_when = intern_symbol("when");
    static SymbolObj* sym_unless = intern_symbol("unless");
    static SymbolObj* sym_do = intern_symbol("do");
    static SymbolObj* sym_define_macro = intern_symbol("define-macro");
    static SymbolObj* sym_define_class = intern_symbol("define-class");
    static SymbolObj* sym_define_method = intern_symbol("define-method");
    static SymbolObj* sym_fields = intern_symbol("fields");
    static SymbolObj* sym_field_kw = intern_symbol("field");
    static SymbolObj* sym_doc_kw = intern_symbol("doc");
    static SymbolObj* sym_help = intern_symbol("help");
    static SymbolObj* sym_constructor = intern_symbol("constructor");
    static SymbolObj* sym_init = intern_symbol("init");
    static SymbolObj* sym_method = intern_symbol("method");
    static SymbolObj* sym_self = intern_symbol("self");
    static SymbolObj* sym_super = intern_symbol("super");
    static SymbolObj* sym_try = intern_symbol("try");
    static SymbolObj* sym_catch = intern_symbol("catch");

    while (true) {
        handle_pending_sigint(env.get(), false);

        // Self-evaluating literals
        if (!expr.is_cons()) {
            if (expr.is_symbol()) {
                SymbolObj* sym = expr.as_symbol();
                std::vector<SymbolObj*> parts;
                if (split_dotted_symbol(sym, parts)) {
                    Val cur = env->get(parts[0]);
                    for (size_t i = 1; i < parts.size(); ++i) {
                        cur = dot_get(cur, parts[i], env.get());
                    }
                    return cur;
                }
                return env->get(sym);
            }
            return expr;
        }

        ConsObj* form = expr.as_cons();
        Val head = form->car();
        Val rest = form->cdr();

        // Check special forms when head is a symbol
        if (head.is_symbol()) {
            SymbolObj* sym = head.as_symbol();

            if (sym == sym_quote) {
                auto items = list_to_vec(rest, "quote");
                if (items.size() != 1) throw LispError("quote: expects 1 argument");
                return items[0];
            }

            if (sym == sym_quasiquote) {
                auto items = list_to_vec(rest, "quasiquote");
                if (items.size() != 1) throw LispError("quasiquote: expects 1 argument");
                return eval_quasiquote(items[0], env, 1);
            }

            if (sym == sym_if) {
                auto items = list_to_vec(rest, "if");
                if (items.size() != 2 && items.size() != 3) {
                    throw LispError("if: expects 2 or 3 arguments");
                }
                Val cond_val = eval(items[0], env);
                if (cond_val.is_truthy()) {
                    expr = items[1];
                    continue;
                } else if (items.size() == 3) {
                    expr = items[2];
                    continue;
                } else {
                    return Val::make_void();
                }
            }

            if (sym == sym_begin) {
                if (rest.is_nil()) return Val::make_void();
                expr = eval_body_prefix(rest, env, "begin");
                continue;
            }

            if (sym == sym_define) {
                if (!rest.is_cons()) throw LispError("define: missing target");
                Val target = rest.as_cons()->car();
                Val body = rest.as_cons()->cdr();

                // (define sym expr ["docstring"])
                if (target.is_symbol()) {
                    auto items = list_to_vec(body, "define");
                    if (items.size() != 1 && !(items.size() == 2 && items[1].is_string())) {
                        throw LispError("define: expects (define sym expr [\"docstring\"])");
                    }
                    Val val = eval(items[0], env);
                    if (val.is_closure() && val.as_closure()->name().empty()) {
                        val.as_closure()->set_name(target.as_symbol()->name());
                    } else if (val.is_vm_closure() && val.as_vm_closure()->name().empty()) {
                        val.as_vm_closure()->set_name(target.as_symbol()->name());
                    }
                    if (env->is_protected_local(target.as_symbol()) ||
                        (!env->parent() && EnvObj::is_reserved_syntax_keyword(target.as_symbol()))) {
                        env->define(target.as_symbol(), val); // throws clear protection error before touching docs
                    }
                    if (items.size() == 2) {
                        std::string d = items[1].as_string()->value();
                        if (val.is_closure() && val.as_closure()->doc().empty()) {
                            val.as_closure()->set_doc(d);
                        } else if (val.is_vm_closure() && val.as_vm_closure()->doc().empty()) {
                            val.as_vm_closure()->set_doc(d);
                        }
                        set_symbol_doc(target.as_symbol(), std::move(d));
                    }
                    env->define(target.as_symbol(), val);
                    return Val::make_void();
                }

                // (define (name args...) ["docstring"] body...) and nested curried (define ((name a) b) body...)
                if (target.is_cons()) {
                    Val cur_target = target;
                    Val cur_body = body;
                    if (!cur_body.is_cons()) {
                        throw LispError("define: function body cannot be empty");
                    }
                    std::string fn_doc = extract_docstring(cur_body);
                    while (cur_target.is_cons()) {
                        Val fn_head = cur_target.as_cons()->car();
                        Val fn_params = cur_target.as_cons()->cdr();
                        if (fn_head.is_symbol()) {
                            std::vector<SymbolObj*> params;
                            SymbolObj* rest_param = nullptr;
                            parse_formals(fn_params, params, rest_param, "define");
                            Val cl = can_compile_expr(cur_body, env.get())
                                ? compile_function(params, rest_param, cur_body, env,
                                                   fn_head.as_symbol()->name(), fn_doc, current_source_file(), false)
                                : Val::adopt(new ClosureObj(
                                      std::move(params), rest_param, cur_body, env,
                                      fn_head.as_symbol()->name(), std::move(fn_doc), current_source_file()));
                            env->define(fn_head.as_symbol(), std::move(cl));
                            return Val::make_void();
                        }
                        // Curried: wrap into (lambda fn_params cur_body...)
                        Val lam = make_cons(make_symbol("lambda"), make_cons(fn_params, cur_body));
                        cur_body = make_cons(lam, Val::nil());
                        cur_target = fn_head;
                    }
                    throw LispError("define: invalid function signature");
                }
                throw LispError("define: target must be a symbol or list");
            }

            if (sym == sym_set) {
                auto items = list_to_vec(rest, "set!");
                if (items.size() != 2 || !items[0].is_symbol()) {
                    throw LispError("set!: expects (set! symbol expr)");
                }
                SymbolObj* target_sym = items[0].as_symbol();
                Val val = eval(items[1], env);
                std::vector<SymbolObj*> parts;
                if (split_dotted_symbol(target_sym, parts)) {
                    Val cur = env->get(parts[0]);
                    for (size_t j = 1; j + 1 < parts.size(); ++j) {
                        cur = dot_get(cur, parts[j], env.get());
                    }
                    (void)dot_set(cur, parts.back(), val);
                    return Val::make_void();
                }
                env->set(target_sym, val);
                return Val::make_void();
            }

            if (sym == sym_setq) {
                auto items = list_to_vec(rest, "setq");
                if (items.size() < 2 || (items.size() % 2) != 0) {
                    throw LispError("setq: expects one or more (symbol expr) pairs");
                }
                Val last = Val::make_void();
                for (size_t i = 0; i < items.size(); i += 2) {
                    if (!items[i].is_symbol()) {
                        throw LispError("setq: target must be a symbol, got " + items[i].type_name());
                    }
                    SymbolObj* target_sym = items[i].as_symbol();
                    last = eval(items[i + 1], env);
                    std::vector<SymbolObj*> parts;
                    if (split_dotted_symbol(target_sym, parts)) {
                        Val cur = env->get(parts[0]);
                        for (size_t j = 1; j + 1 < parts.size(); ++j) {
                            cur = dot_get(cur, parts[j], env.get());
                        }
                        (void)dot_set(cur, parts.back(), last);
                    } else {
                        env->set(target_sym, last);
                    }
                }
                return last;
            }

            if (sym == sym_lambda || sym == sym_lambda_u) {
                if (!rest.is_cons()) throw LispError("lambda: missing formals and body");
                Val formals = rest.as_cons()->car();
                Val body = rest.as_cons()->cdr();
                if (!body.is_cons()) throw LispError("lambda: empty body");
                std::string lam_doc = extract_docstring(body);
                std::vector<SymbolObj*> params;
                SymbolObj* rest_param = nullptr;
                parse_formals(formals, params, rest_param, "lambda");
                if (can_compile_expr(body, env.get())) {
                    return compile_function(params, rest_param, body, env, "", lam_doc, current_source_file(), false);
                }
                return Val::adopt(new ClosureObj(
                    std::move(params), rest_param, body, env, "", std::move(lam_doc), current_source_file()));
            }

            if (sym == sym_let) {
                if (can_compile_expr(expr, env.get())) {
                    return compile_and_eval(expr, env);
                }
                if (!rest.is_cons()) throw LispError("let: missing bindings and body");
                Val first = rest.as_cons()->car();
                Val after_first = rest.as_cons()->cdr();

                SymbolObj* loop_name = nullptr;
                Val bindings_val;
                Val body;
                if (first.is_symbol()) {
                    // Named let: (let loop ((x e1) ...) body...)
                    loop_name = first.as_symbol();
                    if (!after_first.is_cons()) throw LispError("named let: missing bindings");
                    bindings_val = after_first.as_cons()->car();
                    body = after_first.as_cons()->cdr();
                } else {
                    bindings_val = first;
                    body = after_first;
                }
                if (!body.is_cons()) throw LispError("let: empty body");

                auto binding_forms = list_to_vec(bindings_val, "let bindings");
                std::vector<SymbolObj*> names;
                std::vector<Val> values;
                names.reserve(binding_forms.size());
                values.reserve(binding_forms.size());

                // Evaluate all init expressions in outer lexical env!
                for (const auto& bf : binding_forms) {
                    auto pair = list_to_vec(bf, "let binding");
                    if (pair.size() != 2 || !pair[0].is_symbol()) {
                        throw LispError("let: each binding must be (symbol expr)");
                    }
                    names.push_back(pair[0].as_symbol());
                    values.push_back(eval(pair[1], env));
                }

                if (loop_name != nullptr) {
                    Rc<EnvObj> loop_env = make_rc<EnvObj>(env);
                    Val cl = Val::adopt(new ClosureObj(names, nullptr, body, loop_env, loop_name->name()));
                    loop_env->define(loop_name, cl);
                    Rc<EnvObj> call_env = make_rc<EnvObj>(loop_env);
                    for (size_t i = 0; i < names.size(); ++i) {
                        call_env->define(names[i], std::move(values[i]));
                    }
                    expr = eval_body_prefix(body, call_env, "let");
                    env = std::move(call_env);
                    continue;
                } else {
                    Rc<EnvObj> child = make_rc<EnvObj>(env);
                    for (size_t i = 0; i < names.size(); ++i) {
                        child->define(names[i], std::move(values[i]));
                    }
                    expr = eval_body_prefix(body, child, "let");
                    env = std::move(child);
                    continue;
                }
            }

            if (sym == sym_let_star) {
                if (!rest.is_cons()) throw LispError("let*: missing bindings and body");
                auto binding_forms = list_to_vec(rest.as_cons()->car(), "let* bindings");
                Val body = rest.as_cons()->cdr();
                if (!body.is_cons()) throw LispError("let*: empty body");

                Rc<EnvObj> cur_env = env;
                for (const auto& bf : binding_forms) {
                    auto pair = list_to_vec(bf, "let* binding");
                    if (pair.size() != 2 || !pair[0].is_symbol()) {
                        throw LispError("let*: each binding must be (symbol expr)");
                    }
                    Val v = eval(pair[1], cur_env);
                    Rc<EnvObj> next_env = make_rc<EnvObj>(cur_env);
                    next_env->define(pair[0].as_symbol(), std::move(v));
                    cur_env = std::move(next_env);
                }
                expr = eval_body_prefix(body, cur_env, "let*");
                env = std::move(cur_env);
                continue;
            }

            if (sym == sym_letrec || sym == sym_letrec_star) {
                if (!rest.is_cons()) throw LispError("letrec: missing bindings and body");
                auto binding_forms = list_to_vec(rest.as_cons()->car(), "letrec bindings");
                Val body = rest.as_cons()->cdr();
                if (!body.is_cons()) throw LispError("letrec: empty body");

                Rc<EnvObj> child = make_rc<EnvObj>(env);
                std::vector<SymbolObj*> names;
                std::vector<Val> init_exprs;
                for (const auto& bf : binding_forms) {
                    auto pair = list_to_vec(bf, "letrec binding");
                    if (pair.size() != 2 || !pair[0].is_symbol()) {
                        throw LispError("letrec: each binding must be (symbol expr)");
                    }
                    names.push_back(pair[0].as_symbol());
                    init_exprs.push_back(pair[1]);
                    child->define(pair[0].as_symbol(), Val::make_void());
                }
                for (size_t i = 0; i < names.size(); ++i) {
                    Val v = eval(init_exprs[i], child);
                    if (v.is_closure() && v.as_closure()->name().empty()) {
                        v.as_closure()->set_name(names[i]->name());
                    }
                    child->define(names[i], std::move(v));
                }
                expr = eval_body_prefix(body, child, "letrec");
                env = std::move(child);
                continue;
            }

            if (sym == sym_cond) {
                auto clauses = list_to_vec(rest, "cond");
                bool matched = false;
                for (const auto& cl : clauses) {
                    if (!cl.is_cons()) throw LispError("cond: clause must be a list");
                    Val test = cl.as_cons()->car();
                    Val actions = cl.as_cons()->cdr();
                    if (test.is_symbol() && test.as_symbol() == sym_else) {
                        if (actions.is_nil()) throw LispError("cond: empty else clause");
                        expr = eval_body_prefix(actions, env, "cond");
                        matched = true;
                        break;
                    }
                    Val test_val = eval(test, env);
                    if (test_val.is_truthy()) {
                        if (actions.is_nil()) {
                            return test_val;
                        }
                        if (actions.is_cons() && actions.as_cons()->car().is_symbol() &&
                            actions.as_cons()->car().as_symbol() == sym_arrow) {
                            auto arrow_rest = list_to_vec(actions.as_cons()->cdr(), "cond =>");
                            if (arrow_rest.size() != 1) throw LispError("cond =>: expects 1 recipient procedure");
                            Val proc = eval(arrow_rest[0], env);
                            return apply_proc(proc, {test_val}, env.get());
                        }
                        expr = eval_body_prefix(actions, env, "cond");
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
                return Val::make_void();
            }

            if (sym == sym_case) {
                if (!rest.is_cons()) throw LispError("case: missing key expression");
                Val key = eval(rest.as_cons()->car(), env);
                auto clauses = list_to_vec(rest.as_cons()->cdr(), "case");
                bool matched = false;
                for (const auto& cl : clauses) {
                    if (!cl.is_cons()) throw LispError("case: clause must be a list");
                    Val datums = cl.as_cons()->car();
                    Val actions = cl.as_cons()->cdr();
                    if (datums.is_symbol() && datums.as_symbol() == sym_else) {
                        expr = eval_body_prefix(actions, env, "case");
                        matched = true;
                        break;
                    }
                    auto dvec = list_to_vec(datums, "case datums");
                    for (const auto& d : dvec) {
                        if (key.equal(d)) {
                            expr = eval_body_prefix(actions, env, "case");
                            matched = true;
                            break;
                        }
                    }
                    if (matched) break;
                }
                if (matched) continue;
                return Val::make_void();
            }

            if (sym == sym_and) {
                if (rest.is_nil()) return Val::make_bool(true);
                Val cur = rest;
                bool tail_jump = false;
                while (cur.is_cons()) {
                    if (cur.as_cons()->cdr().is_nil()) {
                        expr = cur.as_cons()->car();
                        tail_jump = true;
                        break;
                    }
                    Val v = eval(cur.as_cons()->car(), env);
                    if (!v.is_truthy()) return v;
                    cur = cur.as_cons()->cdr();
                }
                if (tail_jump) continue;
                throw LispError("and: improper list");
            }

            if (sym == sym_or) {
                if (rest.is_nil()) return Val::make_bool(false);
                Val cur = rest;
                bool tail_jump = false;
                while (cur.is_cons()) {
                    if (cur.as_cons()->cdr().is_nil()) {
                        expr = cur.as_cons()->car();
                        tail_jump = true;
                        break;
                    }
                    Val v = eval(cur.as_cons()->car(), env);
                    if (v.is_truthy()) return v;
                    cur = cur.as_cons()->cdr();
                }
                if (tail_jump) continue;
                throw LispError("or: improper list");
            }

            if (sym == sym_when) {
                if (!rest.is_cons()) throw LispError("when: missing condition");
                Val test_val = eval(rest.as_cons()->car(), env);
                if (test_val.is_truthy()) {
                    if (rest.as_cons()->cdr().is_nil()) return Val::make_void();
                    expr = eval_body_prefix(rest.as_cons()->cdr(), env, "when");
                    continue;
                }
                return Val::make_void();
            }

            if (sym == sym_unless) {
                if (!rest.is_cons()) throw LispError("unless: missing condition");
                Val test_val = eval(rest.as_cons()->car(), env);
                if (!test_val.is_truthy()) {
                    if (rest.as_cons()->cdr().is_nil()) return Val::make_void();
                    expr = eval_body_prefix(rest.as_cons()->cdr(), env, "unless");
                    continue;
                }
                return Val::make_void();
            }

            if (sym == sym_do) {
                // (do ((var init [step]) ...) (test result...) body...)
                if (!rest.is_cons() || !rest.as_cons()->cdr().is_cons()) {
                    throw LispError("do: expects (do (vars...) (test results...) body...)");
                }
                auto var_specs = list_to_vec(rest.as_cons()->car(), "do vars");
                Val test_clause = rest.as_cons()->cdr().as_cons()->car();
                Val body = rest.as_cons()->cdr().as_cons()->cdr();
                if (!test_clause.is_cons()) throw LispError("do: invalid test clause");
                Val test_expr = test_clause.as_cons()->car();
                Val result_exprs = test_clause.as_cons()->cdr();

                std::vector<SymbolObj*> names;
                std::vector<Val> step_exprs;
                std::vector<bool> has_step;
                Rc<EnvObj> loop_env = make_rc<EnvObj>(env);
                for (const auto& vs : var_specs) {
                    auto spec = list_to_vec(vs, "do var spec");
                    if ((spec.size() != 2 && spec.size() != 3) || !spec[0].is_symbol()) {
                        throw LispError("do: var spec must be (var init [step])");
                    }
                    names.push_back(spec[0].as_symbol());
                    loop_env->define(spec[0].as_symbol(), eval(spec[1], env));
                    if (spec.size() == 3) {
                        step_exprs.push_back(spec[2]);
                        has_step.push_back(true);
                    } else {
                        step_exprs.push_back(Val::nil());
                        has_step.push_back(false);
                    }
                }

                while (true) {
                    Val cond_val = eval(test_expr, loop_env);
                    if (cond_val.is_truthy()) {
                        if (result_exprs.is_nil()) return Val::make_void();
                        expr = eval_body_prefix(result_exprs, loop_env, "do");
                        env = std::move(loop_env);
                        break;
                    }
                    Val cur = body;
                    while (cur.is_cons()) {
                        (void)eval(cur.as_cons()->car(), loop_env);
                        cur = cur.as_cons()->cdr();
                    }
                    std::vector<Val> next_vals(names.size());
                    for (size_t i = 0; i < names.size(); ++i) {
                        if (has_step[i]) {
                            next_vals[i] = eval(step_exprs[i], loop_env);
                        } else {
                            next_vals[i] = loop_env->get(names[i]);
                        }
                    }
                    Rc<EnvObj> next_env = make_rc<EnvObj>(env);
                    for (size_t i = 0; i < names.size(); ++i) {
                        next_env->define(names[i], std::move(next_vals[i]));
                    }
                    loop_env = std::move(next_env);
                }
                continue;
            }

            if (sym == sym_define_macro) {
                if (!rest.is_cons()) throw LispError("define-macro: missing signature");
                Val sig = rest.as_cons()->car();
                Val body = rest.as_cons()->cdr();
                if (!sig.is_cons() || !sig.as_cons()->car().is_symbol()) {
                    throw LispError("define-macro: expects (define-macro (name args...) body...)");
                }
                SymbolObj* name = sig.as_cons()->car().as_symbol();
                std::vector<SymbolObj*> params;
                SymbolObj* rest_param = nullptr;
                parse_formals(sig.as_cons()->cdr(), params, rest_param, "define-macro");
                if (!body.is_cons()) throw LispError("define-macro: empty body");
                std::string mdoc = extract_docstring(body);
                Val m = Val::adopt(new MacroObj(
                    std::move(params), rest_param, body, env, name->name(), std::move(mdoc), current_source_file()));
                env->define(name, std::move(m));
                return Val::make_void();
            }

            if (sym == sym_define_class) {
                // (define-class Name (Super) ["docstring"] clauses...)
                // or (define-class Name () clauses...)
                // or (define-class Name Super clauses...)
                if (!rest.is_cons() || !rest.as_cons()->car().is_symbol()) {
                    throw LispError("define-class: expects (define-class Name (Super) clauses...)");
                }
                SymbolObj* cls_name = rest.as_cons()->car().as_symbol();
                Val after_name = rest.as_cons()->cdr();
                if (!after_name.is_cons()) {
                    throw LispError("define-class: missing superclass clause");
                }
                Val super_clause = after_name.as_cons()->car();
                Val clauses_val = after_name.as_cons()->cdr();

                std::string cls_doc;
                if (clauses_val.is_cons() && clauses_val.as_cons()->car().is_string()) {
                    cls_doc = clauses_val.as_cons()->car().as_string()->value();
                    clauses_val = clauses_val.as_cons()->cdr();
                }

                Rc<ClassObj> parent_rc = nullptr;
                if (super_clause.is_nil()) {
                    parent_rc = nullptr;
                } else if (super_clause.is_cons()) {
                    auto supers = list_to_vec(super_clause, "define-class superclass");
                    if (supers.size() > 1) {
                        throw LispError("define-class: single inheritance supports at most 1 superclass");
                    }
                    if (supers.size() == 1) {
                        Val pval = eval(supers[0], env);
                        if (!pval.is_class()) {
                            throw LispError("define-class: superclass must be a class, got " + pval.type_name());
                        }
                        parent_rc = Rc<ClassObj>::borrow(pval.as_class());
                    }
                } else {
                    Val pval = eval(super_clause, env);
                    if (!pval.is_nil()) {
                        if (!pval.is_class()) {
                            throw LispError("define-class: superclass must be a class, got " + pval.type_name());
                        }
                        parent_rc = Rc<ClassObj>::borrow(pval.as_class());
                    }
                }

                Rc<ClassObj> cls = make_rc<ClassObj>(
                    cls_name->name(), std::move(parent_rc), std::move(cls_doc), current_source_file());
                // Bind class name in env before building methods so methods can reference the class lexically.
                env->define(cls_name, Val::from_rc(cls));

                auto clauses = list_to_vec(clauses_val, "define-class clauses");
                for (const auto& cl : clauses) {
                    if (!cl.is_cons() || !cl.as_cons()->car().is_symbol()) {
                        throw LispError("define-class: invalid clause " + cl.to_repr());
                    }
                    SymbolObj* kind = cl.as_cons()->car().as_symbol();
                    Val cbody = cl.as_cons()->cdr();

                    if (kind == sym_doc_kw) {
                        auto ds = list_to_vec(cbody, "define-class doc");
                        if (ds.size() != 1 || !ds[0].is_string()) {
                            throw LispError("define-class: (doc \"...\") expects 1 string");
                        }
                        cls->set_doc(ds[0].as_string()->value());
                    } else if (kind == sym_fields || kind == sym_field_kw) {
                        auto fspecs = list_to_vec(cbody, "define-class fields");
                        for (const auto& fs : fspecs) {
                            if (fs.is_symbol()) {
                                cls->add_field(fs.as_symbol(), Val::nil());
                            } else if (fs.is_cons()) {
                                auto pair = list_to_vec(fs, "define-class field spec");
                                if (pair.size() != 2 || !pair[0].is_symbol()) {
                                    throw LispError("define-class: field spec must be name or (name default-expr)");
                                }
                                SymbolObj* fname = pair[0].as_symbol();
                                Val thunk = Val::adopt(new ClosureObj(
                                    {}, nullptr, make_cons(pair[1], Val::nil()), env,
                                    cls_name->name() + "." + fname->name() + "-default"));
                                cls->add_field(fname, std::move(thunk));
                            } else {
                                throw LispError("define-class: invalid field spec " + fs.to_repr());
                            }
                        }
                    } else if (kind == sym_constructor || kind == sym_init) {
                        if (!cbody.is_cons()) throw LispError("define-class: constructor missing formals and body");
                        Val formals = cbody.as_cons()->car();
                        Val mbody = cbody.as_cons()->cdr();
                        if (!mbody.is_cons()) throw LispError("define-class: empty constructor body");
                        std::string mdoc = extract_docstring(mbody);
                        std::vector<SymbolObj*> user_params;
                        SymbolObj* rest_param = nullptr;
                        parse_formals(formals, user_params, rest_param, "constructor");
                        std::vector<SymbolObj*> params;
                        params.reserve(user_params.size() + 2);
                        params.push_back(sym_self);
                        params.push_back(sym_super);
                        params.insert(params.end(), user_params.begin(), user_params.end());
                        Val mcl = can_compile_expr(mbody, env.get())
                            ? compile_function(params, rest_param, mbody, env,
                                               cls_name->name() + ".init", mdoc, current_source_file(), true)
                            : Val::adopt(new ClosureObj(
                                  std::move(params), rest_param, mbody, env,
                                  cls_name->name() + ".init", std::move(mdoc), current_source_file()));
                        cls->add_method(sym_init, std::move(mcl), true);
                    } else if (kind == sym_method) {
                        if (!cbody.is_cons() || !cbody.as_cons()->car().is_cons()) {
                            throw LispError("define-class: method expects (method (name args...) body...)");
                        }
                        Val sig = cbody.as_cons()->car();
                        Val mbody = cbody.as_cons()->cdr();
                        if (!sig.as_cons()->car().is_symbol()) {
                            throw LispError("define-class: method name must be a symbol");
                        }
                        if (!mbody.is_cons()) throw LispError("define-class: empty method body");
                        std::string mdoc = extract_docstring(mbody);
                        SymbolObj* mname = sig.as_cons()->car().as_symbol();
                        std::vector<SymbolObj*> user_params;
                        SymbolObj* rest_param = nullptr;
                        parse_formals(sig.as_cons()->cdr(), user_params, rest_param, "method");
                        std::vector<SymbolObj*> params;
                        params.reserve(user_params.size() + 2);
                        params.push_back(sym_self);
                        params.push_back(sym_super);
                        params.insert(params.end(), user_params.begin(), user_params.end());
                        Val mcl = can_compile_expr(mbody, env.get())
                            ? compile_function(params, rest_param, mbody, env,
                                               cls_name->name() + "." + mname->name(), mdoc, current_source_file(), true)
                            : Val::adopt(new ClosureObj(
                                  std::move(params), rest_param, mbody, env,
                                  cls_name->name() + "." + mname->name(), std::move(mdoc), current_source_file()));
                        cls->add_method(mname, std::move(mcl), true);
                    } else {
                        throw LispError("define-class: unknown clause '" + kind->name() +
                                        "' (expected doc, fields, constructor, init, or method)");
                    }
                }
                return Val::make_void();
            }

            if (sym == sym_define_method) {
                // (define-method (ClassName method-name args...) ["docstring"] body...)
                if (!rest.is_cons() || !rest.as_cons()->car().is_cons()) {
                    throw LispError("define-method: expects (define-method (Class method args...) body...)");
                }
                Val sig = rest.as_cons()->car();
                Val mbody = rest.as_cons()->cdr();
                if (!mbody.is_cons()) throw LispError("define-method: empty body");
                std::string mdoc = extract_docstring(mbody);
                Val cls_expr = sig.as_cons()->car();
                Val after_cls = sig.as_cons()->cdr();
                if (!after_cls.is_cons() || !after_cls.as_cons()->car().is_symbol()) {
                    throw LispError("define-method: expects (define-method (Class method args...) body...)");
                }
                Val cls_val = eval(cls_expr, env);
                if (!cls_val.is_class()) {
                    throw LispError("define-method: target must be a class, got " + cls_val.type_name());
                }
                ClassObj* cls = cls_val.as_class();
                SymbolObj* mname = after_cls.as_cons()->car().as_symbol();
                std::vector<SymbolObj*> user_params;
                SymbolObj* rest_param = nullptr;
                parse_formals(after_cls.as_cons()->cdr(), user_params, rest_param, "define-method");
                std::vector<SymbolObj*> params;
                params.reserve(user_params.size() + 2);
                params.push_back(sym_self);
                params.push_back(sym_super);
                params.insert(params.end(), user_params.begin(), user_params.end());
                Val mcl = can_compile_expr(mbody, env.get())
                    ? compile_function(params, rest_param, mbody, env,
                                       cls->name() + "." + mname->name(), mdoc, current_source_file(), true)
                    : Val::adopt(new ClosureObj(
                          std::move(params), rest_param, mbody, env,
                          cls->name() + "." + mname->name(), std::move(mdoc), current_source_file()));
                cls->add_method(mname, std::move(mcl), true);
                return Val::make_void();
            }

            if (sym == sym_help) {
                auto items = list_to_vec(rest, "help");
                if (items.empty()) {
                    print_help_overview();
                    return Val::make_void();
                }
                if (items.size() == 1) {
                    if (items[0].is_string()) {
                        run_apropos(items[0].as_string()->value(), env.get());
                        return Val::make_void();
                    }
                    SymbolObj* target_sym = unwrap_sym_form(items[0]);
                    Val bound_val;
                    bool is_bound = false;
                    if (target_sym) {
                        is_bound = env->lookup(target_sym, bound_val);
                        if (!is_bound) {
                            std::vector<SymbolObj*> parts;
                            if (split_dotted_symbol(target_sym, parts) && env->lookup(parts[0], bound_val)) {
                                try {
                                    for (size_t i = 1; i < parts.size(); ++i) {
                                        bound_val = dot_get(bound_val, parts[i], env.get());
                                    }
                                    is_bound = true;
                                } catch (...) {
                                    is_bound = false;
                                }
                            }
                        }
                    } else {
                        bound_val = eval(items[0], env);
                        is_bound = true;
                    }

                    if (is_bound && bound_val.is_env() && bound_val.as_env()->is_module()) {
                        EnvObj* mod = bound_val.as_env();
                        std::cout << "Module: " << mod->module_name() << "\n";
                        if (!mod->module_file().empty()) {
                            std::cout << "File:   " << mod->module_file() << "\n";
                        }
                        if (Val* dv = mod->find_local_slot(intern_symbol("__doc__"))) {
                            if (dv->is_string() && !dv->as_string()->value().empty()) {
                                std::cout << "\n" << dv->as_string()->value() << "\n";
                            }
                        }
                        std::vector<std::string> names;
                        for (const auto& kv : mod->bindings()) {
                            const std::string& nm = kv.first->name();
                            if (!nm.empty() && nm[0] != '%' && nm.rfind("__", 0) != 0) {
                                names.push_back(nm);
                            }
                        }
                        std::sort(names.begin(), names.end());
                        std::cout << "\nAttributes (" << names.size() << "):";
                        for (size_t i = 0; i < names.size(); ++i) {
                            if (i % 5 == 0) std::cout << "\n  ";
                            std::cout << names[i] << "  ";
                        }
                        std::cout << "\n" << std::flush;
                        return Val::make_void();
                    }

                    if (is_bound && bound_val.is_class()) {
                        print_class_help(bound_val.as_class());
                        return Val::make_void();
                    }
                    if (is_bound && bound_val.is_instance()) {
                        InstanceObj* inst = bound_val.as_instance();
                        std::cout << "Instance of " << inst->cls()->name() << ": " << inst->to_repr() << "\n\n";
                        print_class_help(inst->cls());
                        return Val::make_void();
                    }
                    if (is_bound && bound_val.is_vm_closure()) {
                        VmClosureObj* cl = bound_val.as_vm_closure();
                        std::cout << "Procedure (compiled): " << cl->format_signature() << "\n";
                        if (!cl->source_file().empty()) {
                            std::cout << "Defined in: " << cl->source_file() << "\n";
                        }
                        std::string d = cl->doc();
                        if (d.empty() && target_sym) d = get_symbol_doc(target_sym);
                        std::cout << "\n" << (d.empty() ? "(no docstring)" : d) << "\n" << std::flush;
                        return Val::make_void();
                    }
                    if (is_bound && bound_val.is_closure()) {
                        ClosureObj* cl = bound_val.as_closure();
                        std::cout << "Procedure: " << cl->format_signature() << "\n";
                        if (!cl->source_file().empty()) {
                            std::cout << "Defined in: " << cl->source_file() << "\n";
                        }
                        std::string d = cl->doc();
                        if (d.empty() && target_sym) d = get_symbol_doc(target_sym);
                        std::cout << "\n" << (d.empty() ? "(no docstring)" : d) << "\n" << std::flush;
                        return Val::make_void();
                    }
                    if (is_bound && bound_val.is_macro()) {
                        MacroObj* m = bound_val.as_macro();
                        std::cout << "Macro: " << m->format_signature() << "\n";
                        if (!m->source_file().empty()) {
                            std::cout << "Defined in: " << m->source_file() << "\n";
                        }
                        std::string d = m->doc();
                        if (d.empty() && target_sym) d = get_symbol_doc(target_sym);
                        std::cout << "\n" << (d.empty() ? "(no docstring)" : d) << "\n" << std::flush;
                        return Val::make_void();
                    }
                    if (is_bound && bound_val.is_builtin()) {
                        BuiltinObj* b = bound_val.as_builtin();
                        std::cout << "Primitive: " << b->name() << "\n";
                        std::string d = b->doc();
                        if (d.empty() && target_sym) d = get_symbol_doc(target_sym);
                        std::cout << "\n" << (d.empty() ? "(no docstring)" : d) << "\n" << std::flush;
                        return Val::make_void();
                    }
                    if (is_bound && bound_val.is_tensor()) {
                        std::cout << "Tensor: " << bound_val.to_repr() << "\n";
                        std::string d = get_symbol_doc(intern_symbol("tensor"));
                        if (!d.empty()) std::cout << "\n" << d << "\n";
                        std::cout << "\nTip: Call (t 'methods) for all Tensor methods, or (help tensor matmul).\n"
                                  << std::flush;
                        return Val::make_void();
                    }
                    if (target_sym) {
                        std::string d = get_symbol_doc(target_sym);
                        std::string src = get_symbol_doc_source(target_sym);
                        if (is_bound) {
                            std::cout << "Variable: " << target_sym->name()
                                      << "  (type: " << bound_val.type_name()
                                      << ", value: " << bound_val.to_repr() << ")\n";
                            if (!src.empty()) std::cout << "Defined in: " << src << "\n";
                            std::cout << "\n" << (d.empty() ? "(no docstring)" : d) << "\n" << std::flush;
                            return Val::make_void();
                        }
                        if (!d.empty()) {
                            std::cout << "Special form / Topic: " << target_sym->name() << "\n\n"
                                      << d << "\n" << std::flush;
                            return Val::make_void();
                        }
                        std::cout << "No documentation found for '" << target_sym->name()
                                  << "'. Try (apropos \"" << target_sym->name() << "\").\n" << std::flush;
                        return Val::make_void();
                    }
                    std::cout << "Value (" << bound_val.type_name() << "): " << bound_val.to_repr() << "\n"
                              << std::flush;
                    return Val::make_void();
                }
                if (items.size() == 2) {
                    SymbolObj* mname = unwrap_sym_form(items[1]);
                    if (!mname) throw LispError("help: method name must be a symbol");
                    SymbolObj* tsym = unwrap_sym_form(items[0]);
                    if (tsym && tsym->name() == "tensor") {
                        SymbolObj* fn1 = intern_symbol("tensor-" + mname->name());
                        SymbolObj* fn2 = intern_symbol("nn-" + mname->name());
                        std::string d = get_symbol_doc(fn1);
                        if (d.empty()) d = get_symbol_doc(fn2);
                        std::cout << "Tensor method: (t '" << mname->name() << " ...)\n\n"
                                  << (d.empty() ? "(no docstring)" : d) << "\n" << std::flush;
                        return Val::make_void();
                    }
                    Val target = tsym ? env->get(tsym) : eval(items[0], env);
                    if (target.is_class()) {
                        print_method_help(target.as_class(), mname);
                        return Val::make_void();
                    }
                    if (target.is_instance()) {
                        print_method_help(target.as_instance()->cls(), mname);
                        return Val::make_void();
                    }
                    if (target.is_tensor()) {
                        SymbolObj* fn1 = intern_symbol("tensor-" + mname->name());
                        SymbolObj* fn2 = intern_symbol("nn-" + mname->name());
                        std::string d = get_symbol_doc(fn1);
                        if (d.empty()) d = get_symbol_doc(fn2);
                        std::cout << "Tensor method: (t '" << mname->name() << " ...)\n\n"
                                  << (d.empty() ? "(no docstring)" : d) << "\n" << std::flush;
                        return Val::make_void();
                    }
                    throw LispError("help: first argument must be a class, instance, or tensor");
                }
                throw LispError("help: expects 0, 1, or 2 arguments");
            }

            if (sym == sym_doc_kw) {
                auto items = list_to_vec(rest, "doc");
                if (items.size() == 1) {
                    SymbolObj* target_sym = unwrap_sym_form(items[0]);
                    Val v;
                    bool bound = false;
                    if (target_sym) {
                        bound = env->lookup(target_sym, v);
                    } else {
                        v = eval(items[0], env);
                        bound = true;
                    }
                    std::string d;
                    if (bound) d = get_object_doc(v);
                    if (d.empty() && target_sym) d = get_symbol_doc(target_sym);
                    return d.empty() ? Val::nil() : make_string(std::move(d));
                }
                if (items.size() == 2) {
                    SymbolObj* mname = unwrap_sym_form(items[1]);
                    if (!mname) throw LispError("doc: method name must be a symbol");
                    SymbolObj* tsym = unwrap_sym_form(items[0]);
                    Val target = tsym ? env->get(tsym) : eval(items[0], env);
                    ClassObj* cls = target.is_class() ? target.as_class()
                                  : (target.is_instance() ? target.as_instance()->cls() : nullptr);
                    if (!cls) throw LispError("doc: first argument must be a class or instance");
                    const MethodEntry* entry = cls->lookup_method(mname);
                    if (!entry) return Val::nil();
                    std::string d = get_object_doc(entry->proc);
                    return d.empty() ? Val::nil() : make_string(std::move(d));
                }
                throw LispError("doc: expects 1 or 2 arguments");
            }

            if (sym == sym_try) {
                // (try expr (catch err-sym handler-body...))
                auto items = list_to_vec(rest, "try");
                if (items.size() != 2 || !items[1].is_cons()) {
                    throw LispError("try: expects (try expr (catch err-sym body...))");
                }
                Val catch_form = items[1];
                if (!catch_form.as_cons()->car().is_symbol() ||
                    catch_form.as_cons()->car().as_symbol() != sym_catch) {
                    throw LispError("try: second clause must be (catch err-sym body...)");
                }
                Val catch_rest = catch_form.as_cons()->cdr();
                if (!catch_rest.is_cons() || !catch_rest.as_cons()->car().is_symbol()) {
                    throw LispError("try: catch expects an error variable symbol");
                }
                SymbolObj* err_sym = catch_rest.as_cons()->car().as_symbol();
                Val handler_body = catch_rest.as_cons()->cdr();
                if (!handler_body.is_cons()) throw LispError("try: empty catch body");

                try {
                    return eval(items[0], env);
                } catch (const BreakAbortError&) {
                    throw;
                } catch (const LispError& e) {
                    Rc<EnvObj> catch_env = make_rc<EnvObj>(env);
                    catch_env->define(err_sym, make_string(e.what()));
                    expr = eval_body_prefix(handler_body, catch_env, "catch");
                    env = std::move(catch_env);
                    continue;
                } catch (const std::exception& e) {
                    Rc<EnvObj> catch_env = make_rc<EnvObj>(env);
                    catch_env->define(err_sym, make_string(e.what()));
                    expr = eval_body_prefix(handler_body, catch_env, "catch");
                    env = std::move(catch_env);
                    continue;
                }
            }
        }

        // Dotted call syntax: `(obj.method args...)` or `(a.b.method args...)`
        if (head.is_symbol()) {
            std::vector<SymbolObj*> parts;
            if (split_dotted_symbol(head.as_symbol(), parts)) {
                Val recv = env->get(parts[0]);
                for (size_t i = 1; i + 1 < parts.size(); ++i) {
                    recv = dot_get(recv, parts[i], env.get());
                }
                std::vector<Val> args;
                Val cur = rest;
                while (cur.is_cons()) {
                    args.push_back(eval(cur.as_cons()->car(), env));
                    cur = cur.as_cons()->cdr();
                }
                if (!cur.is_nil()) {
                    throw LispError("procedure call: improper argument list");
                }
                return dot_call(recv, parts.back(), args, env.get());
            }
        }

        // Evaluate operator
        Val op = eval(head, env);

        // Macro expansion (unevaluated arguments -> evaluate resulting form in tail position)
        if (op.is_macro()) {
            MacroObj* m = op.as_macro();
            auto raw_args = list_to_vec(rest, m->name().c_str());
            Rc<EnvObj> m_env = bind_params(m->params(), m->rest_param(), raw_args, m->env(), m->name());
            Val last = eval_body_prefix(m->body(), m_env, m->name().c_str());
            expr = eval(std::move(last), std::move(m_env));
            continue;
        }

        // Evaluate arguments
        std::vector<Val> args;
        Val cur = rest;
        while (cur.is_cons()) {
            args.push_back(eval(cur.as_cons()->car(), env));
            cur = cur.as_cons()->cdr();
        }
        if (!cur.is_nil()) {
            throw LispError("procedure call: improper argument list");
        }

        // Proper tail-call optimization for Scheme closures!
        if (op.is_closure()) {
            ClosureObj* cl = op.as_closure();
            Rc<EnvObj> call_env = bind_params(cl->params(), cl->rest_param(), args, cl->env(), cl->name());
            expr = eval_body_prefix(cl->body(), call_env, cl->name().empty() ? "lambda" : cl->name().c_str());
            env = std::move(call_env);
            continue;
        }

        return apply_proc(op, args, env.get());
    }
}

Val eval_string(const std::string& code, Rc<EnvObj> env, const std::string& filename) {
    ScopedSourceFile src_guard(filename);
    auto forms = read_all(code, filename);
    Val result = Val::make_void();
    for (auto& f : forms) {
        result = eval(std::move(f), env);
    }
    return result;
}

static thread_local std::vector<EnvObj*> g_load_env_stack;

EnvObj* current_load_env() {
    return g_load_env_stack.empty() ? nullptr : g_load_env_stack.back();
}

Val load_file_in_env(const std::string& path, Rc<EnvObj> env) {
    struct EnvGuard {
        explicit EnvGuard(EnvObj* e) { g_load_env_stack.push_back(e); }
        ~EnvGuard() { g_load_env_stack.pop_back(); }
    };
    EnvGuard guard(env.get());
    return load_file(path, std::move(env));
}

Val load_file(const std::string& path, Rc<EnvObj> env) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw LispError("load: cannot open file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return eval_string(oss.str(), std::move(env), path);
}

void print_apropos(const std::string& pattern, EnvObj* env) {
    run_apropos(pattern, env);
}

static ReplEventHook g_repl_event_hook = nullptr;

void set_repl_event_hook(ReplEventHook hook) {
    g_repl_event_hook = hook;
}

ReplEventHook get_repl_event_hook() {
    return g_repl_event_hook;
}

Interpreter::Interpreter(bool load_prelude) : global_env_(make_rc<EnvObj>(nullptr)) {
    register_builtins(global_env_.get());
    register_ffi(global_env_.get());
    register_torch_loader(global_env_.get());
    register_remote(global_env_.get());
    register_debug(global_env_.get());
    register_trace(global_env_.get());
    global_env_->enable_prim_tracking();

    if (load_prelude) {
        std::string exe_dir;
        {
            std::string exe = get_executable_path();
            if (!exe.empty()) {
                exe_dir = std::filesystem::path(exe).parent_path().string();
            }
        }
        auto try_load_lib = [&](const std::string& rel_a, const std::string& rel_b) {
            std::vector<std::string> candidates = {rel_a, rel_b};
            if (!exe_dir.empty()) {
                candidates.push_back(exe_dir + "/" + rel_a);
                candidates.push_back(exe_dir + "/../" + rel_a);
                candidates.push_back(exe_dir + "/../../" + rel_a);
            }
            for (const std::string& path : candidates) {
                std::ifstream ifs(path);
                if (ifs.good()) {
                    std::ostringstream oss;
                    oss << ifs.rdbuf();
                    eval_string(oss.str(), global_env_, path);
                    Val lf;
                    if (global_env_->lookup(intern_symbol("*loaded-files*"), lf) && lf.is_dict()) {
                        lf.as_dict()->map()[path] = Val::make_bool(true);
                    }
                    break;
                }
            }
        };
        try_load_lib("lib/prelude.scm", "../lib/prelude.scm");
        try_load_lib("lib/docs.scm", "../lib/docs.scm");
        try_load_lib("lib/compiler.scm", "../lib/compiler.scm");
        try_load_lib("lib/pretty.scm", "../lib/pretty.scm");
        try_load_lib("lib/infix.scm", "../lib/infix.scm");
        try_load_lib("lib/match.scm", "../lib/match.scm");
        try_load_lib("lib/pkg.scm", "../lib/pkg.scm");
    }

    // Protect all core language keywords, builtins, and startup macros against accidental trashing.
    global_env_->protect_all_core_bindings();
}

Interpreter::~Interpreter() {
    global_env_.reset();
    GcRuntime::instance().collect_cycles();
}

Val Interpreter::eval_code(const std::string& code, const std::string& filename) {
    return eval_string(code, global_env_, filename);
}

Val Interpreter::eval_file(const std::string& path) {
    return load_file(path, global_env_);
}

}  // namespace litorch
