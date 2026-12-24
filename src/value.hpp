#pragma once

#include "gc.hpp"
#include "platform.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Guard against macOS SDK / Objective-C++ macros (#define Nil nullptr / #define nil nullptr
// in <objc/objc.h> and <MacTypes.h>) colliding with ValKind::Nil and Val::nil().
#ifdef Nil
#pragma push_macro("Nil")
#undef Nil
#define LITORCH_RESTORE_MACRO_NIL_UPPER 1
#endif
#ifdef nil
#pragma push_macro("nil")
#undef nil
#define LITORCH_RESTORE_MACRO_NIL_LOWER 1
#endif

namespace litorch {

enum class ValKind : uint8_t {
    Nil = 0,
    Void,
    Bool,
    Int,
    Float,
    Char,
    // Heap-allocated (RcObject*)
    Symbol,
    String,
    Cons,
    Vector,
    Dict,
    Env,
    // Slot 12 formerly ValKind::Closure (retired when eval.cpp collapsed into the VM);
    // keep subsequent discriminants stable for ABI compatibility with native plugins.
    Macro = Env + 2,
    Builtin,
    Tensor,
    Optimizer,
    Pointer,
    FFILib,
    FFIFunc,
    FFICallback,
    Class,
    Instance,
    Super,
    Box,
    Proto,
    VmClosure,
};

class HeapObject;
class SymbolObj;
class StringObj;
class ConsObj;
class VectorObj;
class DictObj;
class EnvObj;
class MacroObj;
class BuiltinObj;
class TensorObj;
class OptimizerObj;
class PointerObj;
class FFILibObj;
class FFIFuncObj;
class FFICallbackObj;
class ClassObj;
class InstanceObj;
class SuperObj;
class BoxObj;
class ProtoObj;
class VmClosureObj;

class Val;

struct ErrorFrame {
    std::string fn_name;
    std::string source_file;
    uint32_t line = 0;
    std::string source_expr;
};

// ---------------- Runtime Binary ABI Fingerprint ----------------
// Exported automatically by every native extension (.so/.dylib/.dll) via
// `litorch_abi_info()` and verified at dlopen time by `ffi-load-extension`
// and `torch-load!` to prevent silent crashes from mismatched headers or
// mixed CPU/XPU/CUDA libtorch builds.

constexpr uint32_t kLitorchAbiVersion = 3;

#if defined(LITORCH_WITH_XPU) && LITORCH_WITH_XPU
inline constexpr const char* kCurrentTorchBackend = "xpu";
#elif defined(LITORCH_WITH_CUDA) && LITORCH_WITH_CUDA
inline constexpr const char* kCurrentTorchBackend = "cuda";
#elif defined(__APPLE__)
inline constexpr const char* kCurrentTorchBackend = "mps";
#else
inline constexpr const char* kCurrentTorchBackend = "cpu";
#endif

#ifdef LITORCH_TORCH_PREFIX
inline constexpr const char* kCurrentTorchPrefix = LITORCH_TORCH_PREFIX;
#else
inline constexpr const char* kCurrentTorchPrefix = "";
#endif

struct LitorchAbiInfo {
    uint32_t abi_version;
    uint32_t val_size;
    uint32_t cons_size;
    uint32_t dict_size;
    uint32_t instance_size;
    uint32_t valkind_builtin;
    uint32_t valkind_tensor;
    uint32_t valkind_vm_closure;
    uint32_t cxx11_abi;
    const char* torch_backend;  // "xpu", "cuda", "mps", "cpu", or "core" (non-torch ext)
    const char* torch_prefix;   // LITORCH_TORCH_PREFIX or ""
};

// Implemented in value.cpp (host) and inline helper make_current_abi_info() below.
const LitorchAbiInfo& host_abi_info();
std::string litorch_abi_fingerprint_str();
void validate_extension_abi(const LitorchAbiInfo* ext_info, const std::string& path);

class LispError : public std::runtime_error {
public:
    explicit LispError(const std::string& msg) : std::runtime_error(msg) {}

    bool has_trace() const { return trace_captured_; }
    const std::vector<ErrorFrame>& trace() const { return trace_; }
    void set_trace(std::vector<ErrorFrame> frames) {
        trace_ = std::move(frames);
        trace_captured_ = true;
    }

    std::string format_with_trace() const {
        std::string out = what();
        if (!trace_.empty()) {
            out += "\nStack trace (most recent call first):";
            size_t n = trace_.size();
            for (size_t rev = 0; rev < n; ++rev) {
                const auto& f = trace_[n - 1 - rev];
                out += "\n  #" + std::to_string(rev) + "  " +
                       (f.fn_name.empty() ? "<top-level>" : f.fn_name);
                if (!f.source_file.empty()) {
                    out += "  at " + f.source_file;
                    if (f.line > 0) {
                        out += ":" + std::to_string(f.line);
                    }
                } else if (f.line > 0) {
                    out += "  at line " + std::to_string(f.line);
                }
                if (!f.source_expr.empty()) {
                    std::string ex = f.source_expr;
                    if (ex.size() > 80) {
                        ex.resize(77);
                        ex += "...";
                    }
                    out += "  in " + ex;
                }
            }
        }
        return out;
    }

private:
    std::vector<ErrorFrame> trace_;
    bool trace_captured_ = false;
};

class HeapObject : public RcObject {
public:
    explicit HeapObject(ValKind kind) : kind_(kind) {}
    ValKind kind() const { return kind_; }

    virtual std::string type_name() const = 0;
    virtual std::string to_repr() const = 0;
    virtual std::string to_display() const { return to_repr(); }
    virtual bool equal_to(const HeapObject* other) const { return this == other; }

private:
    ValKind kind_;
};

// Lightweight 16-byte tagged Lisp value with automatic intrusive reference counting.
class Val {
public:
    Val() : kind_(ValKind::Nil), i_(0) {}

    static Val nil() { return Val(); }
    static Val make_nil() { return Val(); }
    static Val make_void() {
        Val v;
        v.kind_ = ValKind::Void;
        return v;
    }
    static Val make_bool(bool b) {
        Val v;
        v.kind_ = ValKind::Bool;
        v.b_ = b;
        return v;
    }
    static Val make_int(int64_t n) {
        Val v;
        v.kind_ = ValKind::Int;
        v.i_ = n;
        return v;
    }
    static Val make_float(double d) {
        Val v;
        v.kind_ = ValKind::Float;
        v.f_ = d;
        return v;
    }
    static Val make_char(char c) {
        Val v;
        v.kind_ = ValKind::Char;
        v.c_ = c;
        return v;
    }

    // Adopt a freshly allocated HeapObject* (refcount already 1).
    static Val adopt(HeapObject* obj) {
        Val v;
        v.kind_ = obj->kind();
        v.obj_ = obj;
        return v;
    }

    // Borrow an existing HeapObject* (increments refcount).
    static Val borrow(HeapObject* obj) {
        Val v;
        v.kind_ = obj->kind();
        v.obj_ = obj;
        if (obj) obj->retain();
        return v;
    }

    template <typename T>
    static Val from_rc(const Rc<T>& rc) {
        return borrow(rc.get());
    }

    template <typename T>
    static Val from_rc(Rc<T>&& rc) {
        return adopt(rc.detach());
    }

    Val(const Val& other) : kind_(other.kind_), i_(other.i_) {
        if (is_heap() && obj_) {
            obj_->retain();
        }
    }

    Val(Val&& other) noexcept : kind_(other.kind_), i_(other.i_) {
        other.kind_ = ValKind::Nil;
        other.i_ = 0;
    }

    ~Val() {
        if (is_heap() && obj_) {
            obj_->release();
        }
    }

    Val& operator=(const Val& other) {
        if (this != &other) {
            HeapObject* old = is_heap() ? obj_ : nullptr;
            kind_ = other.kind_;
            i_ = other.i_;
            if (is_heap() && obj_) {
                obj_->retain();
            }
            if (old) old->release();
        }
        return *this;
    }

    Val& operator=(Val&& other) noexcept {
        if (this != &other) {
            HeapObject* old = is_heap() ? obj_ : nullptr;
            kind_ = other.kind_;
            i_ = other.i_;
            other.kind_ = ValKind::Nil;
            other.i_ = 0;
            if (old) old->release();
        }
        return *this;
    }

    inline void assign_int_nonheap(int64_t n) {
        kind_ = ValKind::Int;
        i_ = n;
    }
    inline void assign_float_nonheap(double d) {
        kind_ = ValKind::Float;
        f_ = d;
    }
    inline void assign_bool_nonheap(bool b) {
        kind_ = ValKind::Bool;
        b_ = b;
    }
    inline void copy_nonheap(const Val& other) {
        kind_ = other.kind_;
        i_ = other.i_;
    }

    inline ValKind kind() const { return kind_; }
    inline bool is_heap() const { return static_cast<uint8_t>(kind_) >= static_cast<uint8_t>(ValKind::Symbol); }

    inline bool is_nil() const { return kind_ == ValKind::Nil; }
    inline bool is_void() const { return kind_ == ValKind::Void; }
    inline bool is_bool() const { return kind_ == ValKind::Bool; }
    inline bool is_int() const { return kind_ == ValKind::Int; }
    inline bool is_float() const { return kind_ == ValKind::Float; }
    inline bool is_number() const { return kind_ == ValKind::Int || kind_ == ValKind::Float; }
    inline bool is_char() const { return kind_ == ValKind::Char; }
    inline bool is_symbol() const { return kind_ == ValKind::Symbol; }
    inline bool is_string() const { return kind_ == ValKind::String; }
    inline bool is_cons() const { return kind_ == ValKind::Cons; }
    inline bool is_vector() const { return kind_ == ValKind::Vector; }
    inline bool is_dict() const { return kind_ == ValKind::Dict; }
    inline bool is_env() const { return kind_ == ValKind::Env; }
    inline bool is_macro() const { return kind_ == ValKind::Macro; }
    inline bool is_builtin() const { return kind_ == ValKind::Builtin; }
    inline bool is_tensor() const { return kind_ == ValKind::Tensor; }
    inline bool is_optimizer() const { return kind_ == ValKind::Optimizer; }
    inline bool is_pointer() const { return kind_ == ValKind::Pointer; }
    inline bool is_ffi_lib() const { return kind_ == ValKind::FFILib; }
    inline bool is_ffi_func() const { return kind_ == ValKind::FFIFunc; }
    inline bool is_ffi_callback() const { return kind_ == ValKind::FFICallback; }
    inline bool is_class() const { return kind_ == ValKind::Class; }
    inline bool is_instance() const { return kind_ == ValKind::Instance; }
    inline bool is_super() const { return kind_ == ValKind::Super; }
    inline bool is_box() const { return kind_ == ValKind::Box; }
    inline bool is_proto() const { return kind_ == ValKind::Proto; }
    inline bool is_vm_closure() const { return kind_ == ValKind::VmClosure; }

    inline bool is_procedure() const {
        return is_vm_closure() || is_builtin() || is_ffi_func() || is_class() || is_super();
    }

    // Scheme truthiness: ONLY #f is false; everything else (including '() and 0) is true!
    inline bool is_truthy() const {
        return !(kind_ == ValKind::Bool && !b_);
    }

    inline bool as_bool() const { return b_; }
    inline int64_t as_int() const { return i_; }
    inline double as_float() const { return f_; }
    inline char as_char() const { return c_; }
    inline double as_number() const {
        if (kind_ == ValKind::Int) return static_cast<double>(i_);
        if (kind_ == ValKind::Float) return f_;
        throw LispError("expected a number, got " + type_name());
    }
    inline HeapObject* as_heap() const { return is_heap() ? obj_ : nullptr; }

    SymbolObj* as_symbol() const;
    StringObj* as_string() const;
    ConsObj* as_cons() const;
    VectorObj* as_vector() const;
    DictObj* as_dict() const;
    EnvObj* as_env() const;
    MacroObj* as_macro() const;
    BuiltinObj* as_builtin() const;
    TensorObj* as_tensor() const;
    OptimizerObj* as_optimizer() const;
    PointerObj* as_pointer() const;
    FFILibObj* as_ffi_lib() const;
    FFIFuncObj* as_ffi_func() const;
    FFICallbackObj* as_ffi_callback() const;
    ClassObj* as_class() const;
    InstanceObj* as_instance() const;
    SuperObj* as_super() const;
    BoxObj* as_box() const;
    ProtoObj* as_proto() const;
    VmClosureObj* as_vm_closure() const;

    std::string type_name() const;
    std::string to_repr() const;
    std::string to_display() const;

    bool eq(const Val& other) const;
    bool eqv(const Val& other) const;
    bool equal(const Val& other) const;

private:
    ValKind kind_;
    union {
        bool b_;
        int64_t i_;
        double f_;
        char c_;
        HeapObject* obj_;
    };
};

// ---------------- Concrete HeapObject Subclasses ----------------

class SymbolObj : public HeapObject {
public:
    explicit SymbolObj(std::string name)
        : HeapObject(ValKind::Symbol), name_(std::move(name)) {}

    const std::string& name() const { return name_; }
    std::string type_name() const override { return "symbol"; }
    std::string to_repr() const override { return name_; }

private:
    std::string name_;
};

// Global interned symbol table.
SymbolObj* intern_symbol(const std::string& name);
Val make_symbol(const std::string& name);

class StringObj : public HeapObject {
public:
    explicit StringObj(std::string s)
        : HeapObject(ValKind::String), value_(std::move(s)) {}

    const std::string& value() const { return value_; }
    std::string& value_mut() { return value_; }

    std::string type_name() const override { return "string"; }
    std::string to_repr() const override;
    std::string to_display() const override { return value_; }
    bool equal_to(const HeapObject* other) const override;

private:
    std::string value_;
};

inline Val make_string(std::string s) {
    return Val::adopt(new StringObj(std::move(s)));
}

class ConsObj : public HeapObject {
public:
    ConsObj(Val car, Val cdr)
        : HeapObject(ValKind::Cons), car_(std::move(car)), cdr_(std::move(cdr)) {}

    const Val& car() const { return car_; }
    const Val& cdr() const { return cdr_; }
    void set_car(Val v) { car_ = std::move(v); }
    void set_cdr(Val v) { cdr_ = std::move(v); }
    uint32_t line() const { return line_; }
    uint32_t col() const { return col_; }
    void set_loc(uint32_t line, uint32_t col) { line_ = line; col_ = col; }

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        if (car_.is_heap()) fn(car_.as_heap());
        if (cdr_.is_heap()) fn(cdr_.as_heap());
    }
    void clear_children() override {
        car_ = Val::nil();
        cdr_ = Val::nil();
    }

    std::string type_name() const override { return "pair"; }
    std::string to_repr() const override;
    std::string to_display() const override;
    bool equal_to(const HeapObject* other) const override;

private:
    Val car_;
    Val cdr_;
    uint32_t line_ = 0;
    uint32_t col_ = 0;
};

inline Val make_cons(Val car, Val cdr) {
    return Val::adopt(new ConsObj(std::move(car), std::move(cdr)));
}

class VectorObj : public HeapObject {
public:
    explicit VectorObj(std::vector<Val> elems)
        : HeapObject(ValKind::Vector), elems_(std::move(elems)) {}

    const std::vector<Val>& elems() const { return elems_; }
    std::vector<Val>& elems_mut() { return elems_; }

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        for (const auto& v : elems_) {
            if (v.is_heap()) fn(v.as_heap());
        }
    }
    void clear_children() override {
        elems_.clear();
    }

    std::string type_name() const override { return "vector"; }
    std::string to_repr() const override;
    bool equal_to(const HeapObject* other) const override;

private:
    std::vector<Val> elems_;
};

inline Val make_vector(std::vector<Val> elems) {
    return Val::adopt(new VectorObj(std::move(elems)));
}

struct ValKeyHash {
    size_t operator()(const Val& v) const noexcept;
};

struct ValKeyEq {
    bool operator()(const Val& a, const Val& b) const noexcept;
};

class DictObj : public HeapObject {
public:
    using MapType = std::unordered_map<Val, Val, ValKeyHash, ValKeyEq>;

    DictObj() : HeapObject(ValKind::Dict) {}

    MapType& map() { return map_; }
    const MapType& map() const { return map_; }

    void set(const Val& key, Val val) { map_[key] = std::move(val); }
    void set_sym(const char* name, Val val) { map_[make_symbol(name)] = std::move(val); }
    void set_sym(const std::string& name, Val val) { map_[make_symbol(name)] = std::move(val); }
    void set_str(const std::string& s, Val val) { map_[make_string(s)] = std::move(val); }

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        for (const auto& kv : map_) {
            if (kv.first.is_heap()) fn(kv.first.as_heap());
            if (kv.second.is_heap()) fn(kv.second.as_heap());
        }
    }
    void clear_children() override {
        map_.clear();
    }

    std::string type_name() const override { return "dict"; }
    std::string to_repr() const override;
    bool equal_to(const HeapObject* other) const override;

private:
    MapType map_;
};

inline Val make_dict() {
    return Val::adopt(new DictObj());
}

// Scheme lexical environment frame (optionally bound to an InstanceObj for direct field access).
class EnvObj : public HeapObject {
public:
    explicit EnvObj(Rc<EnvObj> parent = nullptr, Rc<InstanceObj> bound_self = nullptr);
    ~EnvObj() override;

    EnvObj* parent() const { return parent_.get(); }
    InstanceObj* bound_self() const { return bound_self_.get(); }

    void define(SymbolObj* sym, Val val);
    void define(const std::string& name, Val val);

    // Internal C++ bypass (e.g. startup init & lazy PyTorch autoload replacement); keeps protection state.
    void define_force(SymbolObj* sym, Val val);
    void define_force(const std::string& name, Val val);

    // Symbol protection (prevents accidental define/set!/setq trashing of core language bindings).
    void protect(SymbolObj* sym);
    void protect(const std::string& name);
    void unprotect(SymbolObj* sym);
    void unprotect(const std::string& name);
    bool is_protected_local(SymbolObj* sym) const;
    bool is_protected(SymbolObj* sym) const;
    void protect_all_core_bindings();
    const std::unordered_set<SymbolObj*>& protected_symbols() const { return protected_; }

    static bool is_reserved_syntax_keyword(SymbolObj* sym);

    bool lookup(SymbolObj* sym, Val& out) const;
    Val get(SymbolObj* sym) const;
    void set(SymbolObj* sym, Val val);

    // Returns stable pointer to Val slot in this frame (for VM inline global cache).
    Val* find_local_slot(SymbolObj* sym);

    // Global primitive override tracking (so VM fast opcodes stay 100% sound if user redefines +,-,etc.).
    void enable_prim_tracking() { track_prims_ = true; }
    uint64_t prim_epoch() const { return prim_epoch_; }

    // Global environment shape epoch for sound VM inline global caching (invalidated when any
    // cache-observed EnvObj adds a new binding key, clears its bindings, or is destroyed).
    static uint64_t global_shape_epoch() { return g_shape_epoch_; }
    static void bump_global_shape_epoch() { ++g_shape_epoch_; }
    void mark_cached() { observed_by_cache_ = true; }

    // Tracks whether on-demand PyTorch builtins have been registered in this root environment.
    bool torch_registered() const { return torch_registered_; }
    void mark_torch_registered() { torch_registered_ = true; }

    const std::unordered_map<SymbolObj*, Val>& bindings() const { return bindings_; }

    // First-class Python-style module metadata (a module is an isolated EnvObj).
    bool is_module() const { return is_module_; }
    const std::string& module_name() const { return module_name_; }
    const std::string& module_file() const { return module_file_; }
    void mark_as_module(std::string name, std::string file) {
        is_module_ = true;
        module_name_ = std::move(name);
        module_file_ = std::move(file);
    }
    void set_module_file(std::string file) { module_file_ = std::move(file); }

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override;
    void clear_children() override;

    std::string type_name() const override { return is_module_ ? "module" : "environment"; }
    std::string to_repr() const override {
        if (is_module_) {
            if (!module_file_.empty()) {
                return "#<module " + module_name_ + " (" + module_file_ + ")>";
            }
            return "#<module " + module_name_ + ">";
        }
        return "#<environment>";
    }

private:
    static uint64_t g_shape_epoch_;

    Rc<EnvObj> parent_;
    Rc<InstanceObj> bound_self_;
    std::unordered_map<SymbolObj*, Val> bindings_;
    std::unordered_set<SymbolObj*> protected_;
    bool track_prims_ = false;
    uint64_t prim_epoch_ = 0;
    bool observed_by_cache_ = false;
    bool torch_registered_ = false;
    bool is_module_ = false;
    std::string module_name_;
    std::string module_file_;
};

// Mutable single-slot box used for captured mutable lexical variables in compiled VM closures.
class BoxObj : public HeapObject {
public:
    explicit BoxObj(Val v = Val::nil()) : HeapObject(ValKind::Box), val_(std::move(v)) {}

    Val& value() { return val_; }
    const Val& value() const { return val_; }
    void set(Val v) { val_ = std::move(v); }

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        if (val_.is_heap()) fn(val_.as_heap());
    }
    void clear_children() override {
        val_ = Val::nil();
    }

    std::string type_name() const override { return "box"; }
    std::string to_repr() const override { return "#<box " + val_.to_repr() + ">"; }

private:
    Val val_;
};

class MacroObj : public HeapObject {
public:
    MacroObj(std::vector<SymbolObj*> params,
             SymbolObj* rest_param,
             Val body,
             Rc<EnvObj> env,
             std::string name = "",
             std::string doc = "",
             std::string source_file = "")
        : HeapObject(ValKind::Macro),
          params_(std::move(params)),
          rest_param_(rest_param),
          body_(std::move(body)),
          env_(std::move(env)),
          name_(std::move(name)),
          doc_(std::move(doc)),
          source_file_(std::move(source_file)) {}

    const std::vector<SymbolObj*>& params() const { return params_; }
    SymbolObj* rest_param() const { return rest_param_; }
    const Val& body() const { return body_; }
    const Rc<EnvObj>& env() const { return env_; }
    const Val& expander() const { return expander_; }
    void set_expander(Val v) { expander_ = std::move(v); }
    const std::string& name() const { return name_; }
    const std::string& doc() const { return doc_; }
    void set_doc(std::string d) { doc_ = std::move(d); }
    const std::string& source_file() const { return source_file_; }
    void set_source_file(std::string f) { source_file_ = std::move(f); }
    std::string format_signature() const;

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        if (body_.is_heap()) fn(body_.as_heap());
        if (env_) fn(env_.get());
        if (expander_.is_heap()) fn(expander_.as_heap());
    }
    void clear_children() override {
        body_ = Val::nil();
        env_.reset();
        expander_ = Val::nil();
    }

    std::string type_name() const override { return "macro"; }
    std::string to_repr() const override {
        if (name_.empty()) return "#<macro>";
        return "#<macro:" + name_ + ">";
    }

private:
    std::vector<SymbolObj*> params_;
    SymbolObj* rest_param_;
    Val body_;
    Rc<EnvObj> env_;
    Val expander_;
    std::string name_;
    std::string doc_;
    std::string source_file_;
};

using BuiltinFn = std::function<Val(const std::vector<Val>&, EnvObj*)>;

class BuiltinObj : public HeapObject {
public:
    BuiltinObj(std::string name, BuiltinFn fn, std::string doc = "")
        : HeapObject(ValKind::Builtin), name_(std::move(name)), fn_(std::move(fn)), doc_(std::move(doc)) {}

    const std::string& name() const { return name_; }
    const std::string& doc() const { return doc_; }
    void set_doc(std::string d) { doc_ = std::move(d); }
    Val call(const std::vector<Val>& args, EnvObj* env) const { return fn_(args, env); }

    std::string type_name() const override { return "primitive"; }
    std::string to_repr() const override { return "#<primitive:" + name_ + ">"; }

private:
    std::string name_;
    BuiltinFn fn_;
    std::string doc_;
};

inline Val make_builtin(std::string name, BuiltinFn fn) {
    return Val::adopt(new BuiltinObj(std::move(name), std::move(fn)));
}

// Raw C/C++ pointer wrapper for FFI with optional custom finalizer (deterministic refcounted cleanup!).
class PointerObj : public HeapObject {
public:
    PointerObj(void* ptr, std::string tag = "void*", std::function<void(void*)> finalizer = nullptr)
        : HeapObject(ValKind::Pointer),
          ptr_(ptr),
          tag_(std::move(tag)),
          finalizer_(std::move(finalizer)) {}

    ~PointerObj() override {
        release_ptr();
    }

    void* ptr() const { return ptr_; }
    const std::string& tag() const { return tag_; }

    void release_ptr() {
        if (ptr_ && finalizer_) {
            auto fin = std::move(finalizer_);
            void* p = ptr_;
            ptr_ = nullptr;
            finalizer_ = nullptr;
            fin(p);
        } else {
            ptr_ = nullptr;
            finalizer_ = nullptr;
        }
    }

    std::string type_name() const override { return "pointer"; }
    std::string to_repr() const override;
    bool equal_to(const HeapObject* other) const override;

private:
    void* ptr_;
    std::string tag_;
    std::function<void(void*)> finalizer_;
};

// ---------------- Object / Class System ----------------

struct FieldSpec {
    SymbolObj* name;
    Val default_thunk;  // 0-arg VmClosureObj to evaluate default per instance, or nil
};

struct MethodEntry {
    Val proc;
    bool inject_super = true;  // true for define-class/define-method (self super ...), false for raw (self ...)
};

class ClassObj : public HeapObject {
public:
    ClassObj(std::string name, Rc<ClassObj> parent = nullptr, std::string doc = "", std::string source_file = "")
        : HeapObject(ValKind::Class),
          name_(std::move(name)),
          parent_(std::move(parent)),
          doc_(std::move(doc)),
          source_file_(std::move(source_file)),
          layout_id_(next_layout_id()) {}

    const std::string& name() const { return name_; }
    ClassObj* parent() const { return parent_.get(); }
    const Rc<ClassObj>& parent_rc() const { return parent_; }
    const std::string& doc() const { return doc_; }
    void set_doc(std::string d) { doc_ = std::move(d); }
    const std::string& source_file() const { return source_file_; }
    void set_source_file(std::string f) { source_file_ = std::move(f); }

    void add_field(SymbolObj* sym, Val default_thunk = Val::nil());
    void add_method(SymbolObj* sym, Val proc, bool inject_super = true);

    const std::vector<FieldSpec>& own_fields() const { return fields_; }
    const std::unordered_map<SymbolObj*, MethodEntry>& own_methods() const { return methods_; }

    // Cached flat field layout (superclass first, deduplicated; subclass overrides default).
    const std::vector<FieldSpec>& resolved_fields() const {
        if (layout_dirty_) rebuild_layout();
        return resolved_fields_;
    }
    size_t num_fields() const {
        if (layout_dirty_) rebuild_layout();
        return resolved_fields_.size();
    }
    int32_t find_field_slot(SymbolObj* sym) const {
        if (layout_dirty_) rebuild_layout();
        auto it = field_index_.find(sym);
        return (it != field_index_.end()) ? static_cast<int32_t>(it->second) : -1;
    }
    uint64_t layout_id() const {
        if (layout_dirty_) rebuild_layout();
        return layout_id_;
    }

    // All fields in inheritance order (superclass first, deduplicated; subclass overrides default).
    std::vector<FieldSpec> all_fields() const;

    // All method names including inherited ones.
    std::vector<SymbolObj*> all_method_names() const;

    // Lookup method walking superclass chain; returns nullptr if not found.
    const MethodEntry* lookup_method(SymbolObj* sym, ClassObj** out_owner = nullptr) const;

    bool is_subclass_of(const ClassObj* ancestor) const;

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        if (parent_) fn(parent_.get());
        for (const auto& f : fields_) {
            if (f.default_thunk.is_heap()) fn(f.default_thunk.as_heap());
        }
        for (const auto& f : resolved_fields_) {
            if (f.default_thunk.is_heap()) fn(f.default_thunk.as_heap());
        }
        for (const auto& kv : methods_) {
            if (kv.second.proc.is_heap()) fn(kv.second.proc.as_heap());
        }
    }
    void clear_children() override {
        parent_.reset();
        fields_.clear();
        resolved_fields_.clear();
        field_index_.clear();
        methods_.clear();
        layout_dirty_ = true;
    }

    std::string type_name() const override { return "class"; }
    std::string to_repr() const override { return "#<class:" + name_ + ">"; }

private:
    static uint64_t next_layout_id();
    void rebuild_layout() const;

    std::string name_;
    Rc<ClassObj> parent_;
    std::string doc_;
    std::string source_file_;
    std::vector<FieldSpec> fields_;
    std::unordered_map<SymbolObj*, MethodEntry> methods_;
    mutable std::vector<FieldSpec> resolved_fields_;
    mutable std::unordered_map<SymbolObj*, uint32_t> field_index_;
    mutable uint64_t layout_id_ = 0;
    mutable bool layout_dirty_ = true;
};

class InstanceObj : public HeapObject {
public:
    explicit InstanceObj(Rc<ClassObj> cls)
        : HeapObject(ValKind::Instance), cls_(std::move(cls)) {
        if (cls_) {
            slots_.resize(cls_->num_fields(), Val::nil());
        }
    }

    ClassObj* cls() const { return cls_.get(); }
    const Rc<ClassObj>& cls_rc() const { return cls_; }

    inline const Val& slot_get(uint32_t idx) const {
        if (idx < slots_.size()) return slots_[idx];
        static const Val kNil;
        return kNil;
    }
    inline void slot_set(uint32_t idx, Val val) {
        if (idx >= slots_.size()) slots_.resize(idx + 1, Val::nil());
        slots_[idx] = std::move(val);
    }

    bool has_extra_field(SymbolObj* sym) const {
        return extra_fields_ && extra_fields_->count(sym) > 0;
    }
    bool has_field(SymbolObj* sym) const {
        if (cls_ && cls_->find_field_slot(sym) >= 0) return true;
        return has_extra_field(sym);
    }
    Val get_field(SymbolObj* sym) const;
    void set_field(SymbolObj* sym, Val val);
    size_t field_count() const {
        return slots_.size() + (extra_fields_ ? extra_fields_->size() : 0);
    }

    template <typename Fn>
    void for_each_field(Fn&& fn) const {
        if (cls_) {
            const auto& rf = cls_->resolved_fields();
            size_t n = std::min(rf.size(), slots_.size());
            for (size_t i = 0; i < n; ++i) {
                fn(rf[i].name, slots_[i]);
            }
        }
        if (extra_fields_) {
            for (const auto& kv : *extra_fields_) {
                fn(kv.first, kv.second);
            }
        }
    }

    bool is_a(const ClassObj* target) const { return cls_ && cls_->is_subclass_of(target); }

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        if (cls_) fn(cls_.get());
        for (const auto& v : slots_) {
            if (v.is_heap()) fn(v.as_heap());
        }
        if (extra_fields_) {
            for (const auto& kv : *extra_fields_) {
                if (kv.second.is_heap()) fn(kv.second.as_heap());
            }
        }
    }
    void clear_children() override {
        slots_.clear();
        if (extra_fields_) extra_fields_->clear();
        cls_.reset();
    }

    std::string type_name() const override { return cls_ ? cls_->name() : "instance"; }
    std::string to_repr() const override;
    bool equal_to(const HeapObject* other) const override;

private:
    Rc<ClassObj> cls_;
    std::vector<Val> slots_;
    std::unique_ptr<std::unordered_map<SymbolObj*, Val>> extra_fields_;
};

// Super-method dispatcher bound to a specific instance and superclass starting point.
class SuperObj : public HeapObject {
public:
    SuperObj(Rc<InstanceObj> self, Rc<ClassObj> start_cls)
        : HeapObject(ValKind::Super), self_(std::move(self)), start_cls_(std::move(start_cls)) {}

    InstanceObj* self() const { return self_.get(); }
    ClassObj* start_cls() const { return start_cls_.get(); }

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        if (self_) fn(self_.get());
        if (start_cls_) fn(start_cls_.get());
    }
    void clear_children() override {
        self_.reset();
        start_cls_.reset();
    }

    std::string type_name() const override { return "super"; }
    std::string to_repr() const override {
        return "#<super:" + (start_cls_ ? start_cls_->name() : "none") + ">";
    }

private:
    Rc<InstanceObj> self_;
    Rc<ClassObj> start_cls_;
};

// Helper list utilities.
std::vector<Val> list_to_vec(const Val& list, const char* context = "list");
Val vec_to_list(const std::vector<Val>& vec);
bool is_proper_list(const Val& v);
size_t list_length(const Val& v);

// ---------------- Online Documentation Registry ----------------

void set_symbol_doc(SymbolObj* sym, std::string doc, std::string source_file = "");
std::string get_symbol_doc(SymbolObj* sym);
std::string get_symbol_doc_source(SymbolObj* sym);
const std::unordered_map<SymbolObj*, std::string>& all_symbol_docs();
std::string get_object_doc(const Val& v);

// Track the currently loading .scm filename for automatic "Defined in:" attribution.
const std::string& current_source_file();
class ScopedSourceFile {
public:
    explicit ScopedSourceFile(std::string filename);
    ~ScopedSourceFile();
private:
    std::string prev_;
};

inline LitorchAbiInfo make_current_abi_info(const char* torch_backend = kCurrentTorchBackend,
                                            const char* torch_prefix  = kCurrentTorchPrefix) {
    return LitorchAbiInfo{
        kLitorchAbiVersion,
        static_cast<uint32_t>(sizeof(Val)),
        static_cast<uint32_t>(sizeof(ConsObj)),
        static_cast<uint32_t>(sizeof(DictObj)),
        static_cast<uint32_t>(sizeof(InstanceObj)),
        static_cast<uint32_t>(ValKind::Builtin),
        static_cast<uint32_t>(ValKind::Tensor),
        static_cast<uint32_t>(ValKind::VmClosure),
#ifdef _GLIBCXX_USE_CXX11_ABI
        static_cast<uint32_t>(_GLIBCXX_USE_CXX11_ABI),
#else
        1u,
#endif
        torch_backend,
        torch_prefix
    };
}

}  // namespace litorch

#ifdef LITORCH_RESTORE_MACRO_NIL_LOWER
#pragma pop_macro("nil")
#undef LITORCH_RESTORE_MACRO_NIL_LOWER
#endif
#ifdef LITORCH_RESTORE_MACRO_NIL_UPPER
#pragma pop_macro("Nil")
#undef LITORCH_RESTORE_MACRO_NIL_UPPER
#endif
