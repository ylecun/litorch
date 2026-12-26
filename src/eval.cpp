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
              << "Bundled Package Topics (packages/, via (import \"<pkg>\")):\n"
              << "  Deep Learning  : jepa   diffusion   fixedpoint\n"
              << "  Compiler & GPU : dl_compiler (dl_opt, shape_verify, ad_compile)   triton   sym   z3\n"
              << "  AI & Translate : trace   dwim   translate   py_compat\n"
              << "  IDE, GUI, Plot : ide   gui   plot\n"
              << "  System         : os   remote_session   vecmath\n\n"
              << "Sibling Repository Packages (install via `./lipip install <pkg>` or `(list-packages)`):\n"
              << "  litorch-math     : nummath  optim  pde  sat  combopt  graph  nevergrad  symreg\n"
              << "                     prob  gofai  lean  proof_world_model  faiss\n"
              << "  litorch-modelzoo : modelzoo  llm  vision  vlm  speech  genmodels  detection\n"
              << "  litorch-cad      : gl3d  opencsg  cgal\n"
              << "  litorch-sim      : mujoco  raylib  control  rl\n\n"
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

}  // namespace

Val apply_proc(const Val& proc, const std::vector<Val>& args, EnvObj* call_env) {
    if (proc.is_vm_closure()) {
        return vm_call(proc.as_vm_closure(), args, nullptr);
    }
    if (proc.is_builtin()) {
        return proc.as_builtin()->call(args, call_env);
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
        bool need_super = true;
        if (entry.proc.is_vm_closure()) {
            need_super = entry.proc.as_vm_closure()->proto()->uses_super;
        }
        if (need_super && owner && owner->parent()) {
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
    return apply_proc(entry.proc, call_args, call_env);
}

}  // namespace

Val instantiate_class(ClassObj* cls, const std::vector<Val>& args, EnvObj* call_env) {
    static SymbolObj* sym_init = intern_symbol("init");
    Rc<InstanceObj> inst = make_rc<InstanceObj>(Rc<ClassObj>::borrow(cls));
    const auto& all_f = cls->resolved_fields();
    for (size_t i = 0; i < all_f.size(); ++i) {
        if (!all_f[i].default_thunk.is_nil()) {
            inst->slot_set(static_cast<uint32_t>(i), apply_proc(all_f[i].default_thunk, {}, call_env));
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
            inst->slot_set(static_cast<uint32_t>(i), args[i]);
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
    if (v.is_vm_closure() || v.is_builtin() || v.is_ffi_func() || v.is_class()) {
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
        if (auto it = m.find(Val::borrow(member)); it != m.end()) return it->second;
        if (auto it = m.find(make_string(member->name())); it != m.end()) return it->second;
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
        auto it = m.find(Val::borrow(member));
        if (it == m.end()) it = m.find(make_string(member->name()));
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
        auto& m = obj.as_dict()->map();
        Val sym_k = Val::borrow(member);
        if (m.count(sym_k)) {
            m[sym_k] = value;
        } else {
            Val str_k = make_string(member->name());
            if (m.count(str_k)) m[str_k] = value;
            else m[sym_k] = value;
        }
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

Val expand_macro(MacroObj* m, const Val& rest) {
    auto raw_args = list_to_vec(rest, m->name().c_str());
    if (!m->expander().is_vm_closure()) {
        Val exp = compile_function(m->params(), m->rest_param(), m->body(), m->env(),
                                   m->name(), m->doc(), m->source_file(), false);
        m->set_expander(std::move(exp));
    }
    return vm_call(m->expander().as_vm_closure(), raw_args, nullptr);
}

Val exec_special_form(const Val& form, Rc<EnvObj> env, bool return_defined_val) {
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

    if (!form.is_cons() || !form.as_cons()->car().is_symbol()) {
        throw LispError("internal error: invalid special form");
    }
    SymbolObj* sym = form.as_cons()->car().as_symbol();
    Val rest = form.as_cons()->cdr();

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
                                Val thunk = compile_function(
                                    {}, nullptr, make_cons(pair[1], Val::nil()), env,
                                    cls_name->name() + "." + fname->name() + "-default",
                                    "", current_source_file(), false);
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
                        Val mcl = compile_function(params, rest_param, mbody, env,
                                                   cls_name->name() + ".init", mdoc, current_source_file(), true);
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
                        Val mcl = compile_function(params, rest_param, mbody, env,
                                                   cls_name->name() + "." + mname->name(), mdoc, current_source_file(), true);
                        cls->add_method(mname, std::move(mcl), true);
                    } else {
                        throw LispError("define-class: unknown clause '" + kind->name() +
                                        "' (expected doc, fields, constructor, init, or method)");
                    }
                }
                return return_defined_val ? Val::from_rc(std::move(cls)) : Val::make_void();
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
                Val mcl = compile_function(params, rest_param, mbody, env,
                                           cls->name() + "." + mname->name(), mdoc, current_source_file(), true);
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

    throw LispError("unknown special form: " + sym->name());
}

Val eval(Val expr, Rc<EnvObj> env) {
    static SymbolObj* sym_begin = intern_symbol("begin");
    handle_pending_sigint(env.get(), false);

    // Self-evaluating non-symbol literals
    if (!expr.is_cons() && !expr.is_symbol()) {
        return expr;
    }

    // Expand top-level macros and splice top-level `begin` sequentially so forms like
    // `(begin (define-macro (m x) ...) (m 1))` execute each definition before compiling the next.
    while (expr.is_cons() && expr.as_cons()->car().is_symbol()) {
        SymbolObj* h = expr.as_cons()->car().as_symbol();
        if (h == sym_begin) {
            Val cur = expr.as_cons()->cdr();
            if (cur.is_nil()) return Val::make_void();
            Val res = Val::make_void();
            while (cur.is_cons()) {
                res = eval(cur.as_cons()->car(), env);
                cur = cur.as_cons()->cdr();
            }
            if (!cur.is_nil()) {
                throw LispError("begin: improper list");
            }
            return res;
        }
        Val maybe_mac;
        if (env->lookup(h, maybe_mac) && maybe_mac.is_macro()) {
            expr = expand_macro(maybe_mac.as_macro(), expr.as_cons()->cdr());
            continue;
        }
        break;
    }

    return compile_and_eval(expr, std::move(env));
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
                        lf.as_dict()->set_str(path, Val::make_bool(true));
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
