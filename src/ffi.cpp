#include "ffi.hpp"
#include "eval.hpp"
#include "platform.hpp"
#include "torch_hooks.hpp"

#include <cstring>
#include <cstdlib>
#include <sstream>

namespace litorch {

namespace {

FFIType parse_ffi_type(const Val& v) {
    std::string name;
    if (v.is_symbol()) name = v.as_symbol()->name();
    else if (v.is_string()) name = v.as_string()->value();
    else throw LispError("FFI type must be a symbol or string, got " + v.type_name());

    if (name == "void") return FFIType::Void;
    if (name == "bool") return FFIType::Bool;
    if (name == "int8" || name == "i8" || name == "char" || name == "schar") return FFIType::Int8;
    if (name == "uint8" || name == "u8" || name == "uchar" || name == "byte") return FFIType::UInt8;
    if (name == "int16" || name == "i16" || name == "short") return FFIType::Int16;
    if (name == "uint16" || name == "u16" || name == "ushort") return FFIType::UInt16;
    if (name == "int32" || name == "i32" || name == "int") return FFIType::Int32;
    if (name == "uint32" || name == "u32" || name == "uint") return FFIType::UInt32;
    if (name == "int64" || name == "i64" || name == "long" || name == "ssize_t") return FFIType::Int64;
    if (name == "uint64" || name == "u64" || name == "ulong" || name == "size_t") return FFIType::UInt64;
    if (name == "float" || name == "float32" || name == "f32") return FFIType::Float;
    if (name == "double" || name == "float64" || name == "f64") return FFIType::Double;
    if (name == "string" || name == "cstr" || name == "char*") return FFIType::String;
    if (name == "pointer" || name == "ptr" || name == "void*") return FFIType::Pointer;
    throw LispError("unknown FFI type: " + name);
}

ffi_type* to_libffi_type(FFIType t) {
    switch (t) {
        case FFIType::Void: return &ffi_type_void;
        case FFIType::Bool: return &ffi_type_uint8;
        case FFIType::Int8: return &ffi_type_sint8;
        case FFIType::UInt8: return &ffi_type_uint8;
        case FFIType::Int16: return &ffi_type_sint16;
        case FFIType::UInt16: return &ffi_type_uint16;
        case FFIType::Int32: return &ffi_type_sint32;
        case FFIType::UInt32: return &ffi_type_uint32;
        case FFIType::Int64: return &ffi_type_sint64;
        case FFIType::UInt64: return &ffi_type_uint64;
        case FFIType::Float: return &ffi_type_float;
        case FFIType::Double: return &ffi_type_double;
        case FFIType::String: return &ffi_type_pointer;
        case FFIType::Pointer: return &ffi_type_pointer;
    }
    return &ffi_type_void;
}

size_t ffi_type_size(FFIType t) {
    switch (t) {
        case FFIType::Void: return 0;
        case FFIType::Bool:
        case FFIType::Int8:
        case FFIType::UInt8: return 1;
        case FFIType::Int16:
        case FFIType::UInt16: return 2;
        case FFIType::Int32:
        case FFIType::UInt32:
        case FFIType::Float: return 4;
        case FFIType::Int64:
        case FFIType::UInt64:
        case FFIType::Double:
        case FFIType::String:
        case FFIType::Pointer: return 8;
    }
    return 0;
}

union ArgSlot {
    uint8_t u8;
    int8_t i8;
    uint16_t u16;
    int16_t i16;
    uint32_t u32;
    int32_t i32;
    uint64_t u64;
    int64_t i64;
    float f32;
    double f64;
    void* ptr;
    const char* cstr;
};

union RetSlot {
    ffi_arg u;
    ffi_sarg s;
    float f32;
    double f64;
    void* ptr;
};

void* extract_ptr(const Val& v, const char* ctx) {
    if (v.is_pointer()) return v.as_pointer()->ptr();
    if (v.is_ffi_callback()) return v.as_ffi_callback()->code_ptr();
    if (v.is_int() && v.as_int() == 0) return nullptr;
    if (v.is_nil()) return nullptr;
    throw LispError(std::string(ctx) + ": expected pointer, got " + v.type_name());
}

void marshal_val_to_slot(const Val& v, FFIType t, ArgSlot& slot, std::vector<std::string>& str_bufs) {
    switch (t) {
        case FFIType::Void:
            throw LispError("FFI: void cannot be an argument type");
        case FFIType::Bool:
            slot.u8 = v.is_truthy() ? 1 : 0;
            break;
        case FFIType::Int8:
            slot.i8 = static_cast<int8_t>(v.is_char() ? v.as_char() : static_cast<int64_t>(v.as_number()));
            break;
        case FFIType::UInt8:
            slot.u8 = static_cast<uint8_t>(v.is_char() ? static_cast<unsigned char>(v.as_char())
                                                       : static_cast<uint64_t>(v.as_number()));
            break;
        case FFIType::Int16:
            slot.i16 = static_cast<int16_t>(v.as_number());
            break;
        case FFIType::UInt16:
            slot.u16 = static_cast<uint16_t>(v.as_number());
            break;
        case FFIType::Int32:
            slot.i32 = static_cast<int32_t>(v.as_number());
            break;
        case FFIType::UInt32:
            slot.u32 = static_cast<uint32_t>(v.as_number());
            break;
        case FFIType::Int64:
            slot.i64 = v.is_int() ? v.as_int() : static_cast<int64_t>(v.as_number());
            break;
        case FFIType::UInt64:
            slot.u64 = v.is_int() ? static_cast<uint64_t>(v.as_int()) : static_cast<uint64_t>(v.as_number());
            break;
        case FFIType::Float:
            slot.f32 = static_cast<float>(v.as_number());
            break;
        case FFIType::Double:
            slot.f64 = v.as_number();
            break;
        case FFIType::String:
            if (v.is_string()) {
                str_bufs.push_back(v.as_string()->value());
                slot.cstr = str_bufs.back().c_str();
            } else if (v.is_pointer()) {
                slot.cstr = static_cast<const char*>(v.as_pointer()->ptr());
            } else if (v.is_nil()) {
                slot.cstr = nullptr;
            } else {
                throw LispError("FFI: expected string or pointer, got " + v.type_name());
            }
            break;
        case FFIType::Pointer:
            if (v.is_string()) {
                str_bufs.push_back(v.as_string()->value());
                slot.ptr = const_cast<char*>(str_bufs.back().c_str());
            } else {
                slot.ptr = extract_ptr(v, "FFI");
            }
            break;
    }
}

Val unmarshal_ret_slot(const RetSlot& ret, FFIType t) {
    switch (t) {
        case FFIType::Void: return Val::make_void();
        case FFIType::Bool: return Val::make_bool(ret.u != 0);
        case FFIType::Int8: return Val::make_int(static_cast<int8_t>(ret.s));
        case FFIType::UInt8: return Val::make_int(static_cast<uint8_t>(ret.u));
        case FFIType::Int16: return Val::make_int(static_cast<int16_t>(ret.s));
        case FFIType::UInt16: return Val::make_int(static_cast<uint16_t>(ret.u));
        case FFIType::Int32: return Val::make_int(static_cast<int32_t>(ret.s));
        case FFIType::UInt32: return Val::make_int(static_cast<uint32_t>(ret.u));
        case FFIType::Int64: return Val::make_int(static_cast<int64_t>(ret.s));
        case FFIType::UInt64: return Val::make_int(static_cast<int64_t>(ret.u));
        case FFIType::Float: return Val::make_float(static_cast<double>(ret.f32));
        case FFIType::Double: return Val::make_float(ret.f64);
        case FFIType::String: {
            const char* s = static_cast<const char*>(ret.ptr);
            return s ? make_string(std::string(s)) : Val::nil();
        }
        case FFIType::Pointer:
            return Val::adopt(new PointerObj(ret.ptr, "void*"));
    }
    return Val::make_void();
}

Val unmarshal_c_arg(void* raw, FFIType t) {
    switch (t) {
        case FFIType::Void: return Val::make_void();
        case FFIType::Bool: return Val::make_bool(*static_cast<uint8_t*>(raw) != 0);
        case FFIType::Int8: return Val::make_int(*static_cast<int8_t*>(raw));
        case FFIType::UInt8: return Val::make_int(*static_cast<uint8_t*>(raw));
        case FFIType::Int16: return Val::make_int(*static_cast<int16_t*>(raw));
        case FFIType::UInt16: return Val::make_int(*static_cast<uint16_t*>(raw));
        case FFIType::Int32: return Val::make_int(*static_cast<int32_t*>(raw));
        case FFIType::UInt32: return Val::make_int(*static_cast<uint32_t*>(raw));
        case FFIType::Int64: return Val::make_int(*static_cast<int64_t*>(raw));
        case FFIType::UInt64: return Val::make_int(static_cast<int64_t>(*static_cast<uint64_t*>(raw)));
        case FFIType::Float: return Val::make_float(*static_cast<float*>(raw));
        case FFIType::Double: return Val::make_float(*static_cast<double*>(raw));
        case FFIType::String: {
            const char* s = *static_cast<const char**>(raw);
            return s ? make_string(std::string(s)) : Val::nil();
        }
        case FFIType::Pointer:
            return Val::adopt(new PointerObj(*static_cast<void**>(raw), "void*"));
    }
    return Val::make_void();
}

void write_callback_ret(void* ret_ptr, const Val& val, FFIType t) {
    switch (t) {
        case FFIType::Void: break;
        case FFIType::Bool: *static_cast<ffi_arg*>(ret_ptr) = val.is_truthy() ? 1 : 0; break;
        case FFIType::Int8: *static_cast<ffi_sarg*>(ret_ptr) = static_cast<int8_t>(val.as_number()); break;
        case FFIType::UInt8: *static_cast<ffi_arg*>(ret_ptr) = static_cast<uint8_t>(val.as_number()); break;
        case FFIType::Int16: *static_cast<ffi_sarg*>(ret_ptr) = static_cast<int16_t>(val.as_number()); break;
        case FFIType::UInt16: *static_cast<ffi_arg*>(ret_ptr) = static_cast<uint16_t>(val.as_number()); break;
        case FFIType::Int32: *static_cast<ffi_sarg*>(ret_ptr) = static_cast<int32_t>(val.as_number()); break;
        case FFIType::UInt32: *static_cast<ffi_arg*>(ret_ptr) = static_cast<uint32_t>(val.as_number()); break;
        case FFIType::Int64: *static_cast<int64_t*>(ret_ptr) = val.is_int() ? val.as_int() : static_cast<int64_t>(val.as_number()); break;
        case FFIType::UInt64: *static_cast<uint64_t*>(ret_ptr) = static_cast<uint64_t>(val.as_number()); break;
        case FFIType::Float: *static_cast<float*>(ret_ptr) = static_cast<float>(val.as_number()); break;
        case FFIType::Double: *static_cast<double*>(ret_ptr) = val.as_number(); break;
        case FFIType::Pointer: *static_cast<void**>(ret_ptr) = extract_ptr(val, "ffi-callback return"); break;
        case FFIType::String: {
            static thread_local std::string last_cb_str;
            if (val.is_string()) {
                last_cb_str = val.as_string()->value();
                *static_cast<const char**>(ret_ptr) = last_cb_str.c_str();
            } else {
                *static_cast<const char**>(ret_ptr) = nullptr;
            }
            break;
        }
    }
}

void ffi_callback_trampoline(ffi_cif* cif, void* ret, void** args, void* user_data) {
    (void)cif;
    auto* cb = static_cast<FFICallbackObj*>(user_data);
    std::vector<Val> lisp_args;
    lisp_args.reserve(cb->arg_types().size());
    for (size_t i = 0; i < cb->arg_types().size(); ++i) {
        lisp_args.push_back(unmarshal_c_arg(args[i], cb->arg_types()[i]));
    }
    Val res = apply_proc(cb->proc(), lisp_args, cb->env());
    write_callback_ret(ret, res, cb->ret_type());
}

// Keep loaded C++ extension handles alive for the process lifetime so their code stays mapped.
std::vector<void*>& loaded_extensions() {
    static std::vector<void*> handles;
    return handles;
}

}  // namespace

// ---------------- FFILibObj ----------------

FFILibObj::FFILibObj(void* handle, std::string path, bool owned)
    : HeapObject(ValKind::FFILib), handle_(handle), path_(std::move(path)), owned_(owned) {}

FFILibObj::~FFILibObj() {
    if (handle_ && owned_) {
        dl_close_lib(handle_);
        handle_ = nullptr;
    }
}

void* FFILibObj::lookup_symbol(const std::string& name) const {
    std::string err;
    void* sym = dl_find_sym(handle_, name.c_str(), err);
    if (!err.empty()) {
        throw LispError("ffi-sym: could not resolve '" + name + "': " + err);
    }
    return sym;
}

// ---------------- FFIFuncObj ----------------

FFIFuncObj::FFIFuncObj(Rc<FFILibObj> lib,
                       std::string name,
                       void* fn_ptr,
                       FFIType ret_type,
                       std::vector<FFIType> arg_types,
                       bool variadic)
    : HeapObject(ValKind::FFIFunc),
      lib_(std::move(lib)),
      name_(std::move(name)),
      fn_ptr_(fn_ptr),
      ret_type_(ret_type),
      arg_types_(std::move(arg_types)),
      variadic_(variadic) {
    ffi_arg_types_.reserve(arg_types_.size());
    for (FFIType t : arg_types_) {
        ffi_arg_types_.push_back(to_libffi_type(t));
    }
    if (!variadic_) {
        ffi_status st = ffi_prep_cif(
            &cif_,
            FFI_DEFAULT_ABI,
            static_cast<unsigned int>(ffi_arg_types_.size()),
            to_libffi_type(ret_type_),
            ffi_arg_types_.empty() ? nullptr : ffi_arg_types_.data());
        if (st != FFI_OK) {
            throw LispError("ffi-fn: ffi_prep_cif failed for " + name_);
        }
    }
}

// ---------------- FFICallbackObj ----------------

FFICallbackObj::FFICallbackObj(FFIType ret_type,
                               std::vector<FFIType> arg_types,
                               Val proc,
                               Rc<EnvObj> env)
    : HeapObject(ValKind::FFICallback),
      ret_type_(ret_type),
      arg_types_(std::move(arg_types)),
      proc_(std::move(proc)),
      env_(std::move(env)) {
    ffi_arg_types_.reserve(arg_types_.size());
    for (FFIType t : arg_types_) {
        ffi_arg_types_.push_back(to_libffi_type(t));
    }
    ffi_status st = ffi_prep_cif(
        &cif_,
        FFI_DEFAULT_ABI,
        static_cast<unsigned int>(ffi_arg_types_.size()),
        to_libffi_type(ret_type_),
        ffi_arg_types_.empty() ? nullptr : ffi_arg_types_.data());
    if (st != FFI_OK) {
        throw LispError("ffi-callback: ffi_prep_cif failed");
    }
    closure_ = static_cast<ffi_closure*>(ffi_closure_alloc(sizeof(ffi_closure), &code_ptr_));
    if (!closure_) {
        throw LispError("ffi-callback: ffi_closure_alloc failed");
    }
    st = ffi_prep_closure_loc(closure_, &cif_, ffi_callback_trampoline, this, code_ptr_);
    if (st != FFI_OK) {
        ffi_closure_free(closure_);
        closure_ = nullptr;
        code_ptr_ = nullptr;
        throw LispError("ffi-callback: ffi_prep_closure_loc failed");
    }
}

FFICallbackObj::~FFICallbackObj() {
    if (closure_) {
        ffi_closure_free(closure_);
        closure_ = nullptr;
        code_ptr_ = nullptr;
    }
}

std::string FFICallbackObj::to_repr() const {
    std::ostringstream oss;
    oss << "#<ffi-callback " << code_ptr_ << ">";
    return oss.str();
}

// ---------------- Calling an FFIFuncObj ----------------

Val ffi_call_func(FFIFuncObj* fn, const std::vector<Val>& args) {
    const auto& fixed_types = fn->arg_types();
    if (!fn->is_variadic()) {
        if (args.size() != fixed_types.size()) {
            throw LispError("FFI call '" + fn->name() + "': expected " +
                            std::to_string(fixed_types.size()) + " arg(s), got " +
                            std::to_string(args.size()));
        }
    } else {
        if (args.size() < fixed_types.size()) {
            throw LispError("FFI variadic call '" + fn->name() + "': expected at least " +
                            std::to_string(fixed_types.size()) + " arg(s), got " +
                            std::to_string(args.size()));
        }
    }

    size_t total_n = args.size();
    std::vector<FFIType> call_types = fixed_types;
    std::vector<ffi_type*> var_ffi_types;
    ffi_cif var_cif{};
    ffi_cif* active_cif = fn->cif();

    if (fn->is_variadic()) {
        for (size_t i = fixed_types.size(); i < total_n; ++i) {
            if (args[i].is_int()) call_types.push_back(FFIType::Int64);
            else if (args[i].is_float()) call_types.push_back(FFIType::Double);
            else if (args[i].is_string()) call_types.push_back(FFIType::String);
            else if (args[i].is_pointer() || args[i].is_ffi_callback()) call_types.push_back(FFIType::Pointer);
            else if (args[i].is_bool()) call_types.push_back(FFIType::Int32);
            else throw LispError("FFI variadic call: unsupported argument type " + args[i].type_name());
        }
        var_ffi_types.reserve(total_n);
        for (FFIType t : call_types) var_ffi_types.push_back(to_libffi_type(t));
        ffi_status st = ffi_prep_cif_var(
            &var_cif,
            FFI_DEFAULT_ABI,
            static_cast<unsigned int>(fixed_types.size()),
            static_cast<unsigned int>(total_n),
            to_libffi_type(fn->ret_type()),
            var_ffi_types.empty() ? nullptr : var_ffi_types.data());
        if (st != FFI_OK) {
            throw LispError("FFI variadic call: ffi_prep_cif_var failed");
        }
        active_cif = &var_cif;
    }

    std::vector<ArgSlot> slots(total_n);
    std::vector<void*> arg_ptrs(total_n);
    std::vector<std::string> str_bufs;
    str_bufs.reserve(total_n);

    for (size_t i = 0; i < total_n; ++i) {
        marshal_val_to_slot(args[i], call_types[i], slots[i], str_bufs);
        arg_ptrs[i] = &slots[i];
    }

    RetSlot ret{};
    ffi_call(active_cif, FFI_FN(fn->fn_ptr()), &ret, arg_ptrs.empty() ? nullptr : arg_ptrs.data());
    return unmarshal_ret_slot(ret, fn->ret_type());
}

// ---------------- Register FFI Builtins ----------------

void register_ffi(EnvObj* env) {
    auto def = [&](const std::string& name, BuiltinFn fn) {
        env->define(name, make_builtin(name, std::move(fn)));
    };

    auto dlopen_with_torch_fallback = [](const char* cpath, bool now_binding, EnvObj* call_env, std::string& err_out) -> void* {
        std::string first_err;
        void* handle = dl_open_lib(cpath, /*global_scope=*/false, now_binding, first_err);
        if (handle) return handle;
        if (cpath && !torch_is_loaded() &&
            (first_err.find("undefined symbol") != std::string::npos ||
             first_err.find("Symbol not found") != std::string::npos ||
             first_err.find("TensorObj") != std::string::npos ||
             first_err.find("torch") != std::string::npos ||
             first_err.find("specified module could not be found") != std::string::npos)) {
            try {
                ensure_torch_loaded(call_env);
                std::string err2;
                handle = dl_open_lib(cpath, /*global_scope=*/false, now_binding, err2);
                if (handle) return handle;
                if (!err2.empty()) {
                    err_out = err2;
                    return nullptr;
                }
            } catch (...) {
                // Fall through and report original dlopen error
            }
        }
#if defined(__APPLE__)
        if (cpath) {
            std::string sp(cpath);
            auto pos = sp.find(".so");
            if (pos != std::string::npos &&
                (pos + 3 == sp.size() || sp[pos + 3] == '.')) {
                std::string dylib_cand = sp.substr(0, pos) + ".dylib";
                std::string err_dy;
                handle = dl_open_lib(dylib_cand.c_str(), /*global_scope=*/false, now_binding, err_dy);
                if (handle) return handle;
            }
        }
#endif
        err_out = first_err;
        return nullptr;
    };

    // (ffi-open [path]) — open a shared library, or current process when path is #f / "" / omitted
    def("ffi-open", [dlopen_with_torch_fallback](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        if (args.size() > 1) throw LispError("ffi-open: expects 0 or 1 argument");
        std::string path;
        const char* cpath = nullptr;
        bool owned = false;
        if (args.size() == 1 && args[0].is_truthy() && !args[0].is_nil()) {
            path = resolve_native_lib_path(args[0].as_string()->value());
            if (!path.empty()) {
                cpath = path.c_str();
                owned = true;
            }
        }
        std::string err;
        void* handle = dlopen_with_torch_fallback(cpath, /*now_binding=*/false, call_env, err);
        if (!handle) {
            throw LispError("ffi-open: failed to open '" + path + "': " + err);
        }
        return Val::adopt(new FFILibObj(handle, path, owned));
    });

    // (ffi-sym lib name) -> pointer
    def("ffi-sym", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("ffi-sym: expects (ffi-sym lib name)");
        void* p = args[0].as_ffi_lib()->lookup_symbol(args[1].as_string()->value());
        return Val::adopt(new PointerObj(p, "sym:" + args[1].as_string()->value()));
    });

    // (ffi-fn lib name ret-type arg-types-list)
    def("ffi-fn", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 4) {
            throw LispError("ffi-fn: expects (ffi-fn lib name ret-type arg-types)");
        }
        FFILibObj* lib = args[0].as_ffi_lib();
        std::string name = args[1].as_string()->value();
        FFIType ret = parse_ffi_type(args[2]);
        auto type_vals = list_to_vec(args[3], "ffi-fn arg-types");
        std::vector<FFIType> arg_types;
        arg_types.reserve(type_vals.size());
        for (const auto& tv : type_vals) arg_types.push_back(parse_ffi_type(tv));
        void* sym = lib->lookup_symbol(name);
        return Val::adopt(new FFIFuncObj(Rc<FFILibObj>::borrow(lib), name, sym, ret, std::move(arg_types), false));
    });

    // (ffi-fn-variadic lib name ret-type fixed-arg-types-list)
    def("ffi-fn-variadic", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 4) {
            throw LispError("ffi-fn-variadic: expects (ffi-fn-variadic lib name ret-type fixed-arg-types)");
        }
        FFILibObj* lib = args[0].as_ffi_lib();
        std::string name = args[1].as_string()->value();
        FFIType ret = parse_ffi_type(args[2]);
        auto type_vals = list_to_vec(args[3], "ffi-fn-variadic arg-types");
        std::vector<FFIType> arg_types;
        for (const auto& tv : type_vals) arg_types.push_back(parse_ffi_type(tv));
        void* sym = lib->lookup_symbol(name);
        return Val::adopt(new FFIFuncObj(Rc<FFILibObj>::borrow(lib), name, sym, ret, std::move(arg_types), true));
    });

    // (ffi-callback ret-type arg-types proc) -> FFICallbackObj (passable directly as a C function pointer!)
    def("ffi-callback", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        if (args.size() != 3) {
            throw LispError("ffi-callback: expects (ffi-callback ret-type arg-types proc)");
        }
        FFIType ret = parse_ffi_type(args[0]);
        auto type_vals = list_to_vec(args[1], "ffi-callback arg-types");
        std::vector<FFIType> arg_types;
        for (const auto& tv : type_vals) arg_types.push_back(parse_ffi_type(tv));
        return Val::adopt(new FFICallbackObj(ret, std::move(arg_types), args[2], Rc<EnvObj>::borrow(call_env)));
    });

    def("ffi-callback-ptr", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ffi-callback-ptr: expects 1 argument");
        return Val::adopt(new PointerObj(args[0].as_ffi_callback()->code_ptr(), "fn*"));
    });

    // (ffi-sizeof type)
    def("ffi-sizeof", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ffi-sizeof: expects 1 argument");
        return Val::make_int(static_cast<int64_t>(ffi_type_size(parse_ffi_type(args[0]))));
    });

    // Memory management (with deterministic refcounted cleanup!)
    def("ffi-alloc", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1 || !args[0].is_int() || args[0].as_int() < 0) {
            throw LispError("ffi-alloc: expects non-negative byte count");
        }
        size_t n = static_cast<size_t>(args[0].as_int());
        void* p = std::calloc(1, n == 0 ? 1 : n);
        if (!p) throw LispError("ffi-alloc: out of memory");
        return Val::adopt(new PointerObj(p, "malloc", [](void* mem) { std::free(mem); }));
    });

    def("ffi-free", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ffi-free: expects 1 pointer argument");
        args[0].as_pointer()->release_ptr();
        return Val::make_void();
    });

    def("ffi-null", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("ffi-null: expects 0 arguments");
        return Val::adopt(new PointerObj(nullptr, "null"));
    });

    def("ffi-null?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ffi-null?: expects 1 argument");
        return Val::make_bool(args[0].as_pointer()->ptr() == nullptr);
    });

    def("ffi-ptr-add", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2 || !args[1].is_int()) {
            throw LispError("ffi-ptr-add: expects (ffi-ptr-add ptr byte-offset)");
        }
        void* base = extract_ptr(args[0], "ffi-ptr-add");
        char* shifted = static_cast<char*>(base) + args[1].as_int();
        return Val::adopt(new PointerObj(shifted, "offset*"));
    });

    // (ffi-peek ptr type [byte-offset])
    def("ffi-peek", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2 && args.size() != 3) {
            throw LispError("ffi-peek: expects (ffi-peek ptr type [byte-offset])");
        }
        void* base = extract_ptr(args[0], "ffi-peek");
        if (!base) throw LispError("ffi-peek: null pointer dereference");
        FFIType t = parse_ffi_type(args[1]);
        int64_t off = (args.size() == 3) ? args[2].as_int() : 0;
        char* p = static_cast<char*>(base) + off;
        return unmarshal_c_arg(p, t);
    });

    // (ffi-poke! ptr type val [byte-offset])
    def("ffi-poke!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3 && args.size() != 4) {
            throw LispError("ffi-poke!: expects (ffi-poke! ptr type val [byte-offset])");
        }
        void* base = extract_ptr(args[0], "ffi-poke!");
        if (!base) throw LispError("ffi-poke!: null pointer dereference");
        FFIType t = parse_ffi_type(args[1]);
        int64_t off = (args.size() == 4) ? args[3].as_int() : 0;
        char* p = static_cast<char*>(base) + off;
        switch (t) {
            case FFIType::Bool: { uint8_t v = args[2].is_truthy() ? 1 : 0; std::memcpy(p, &v, 1); break; }
            case FFIType::Int8: { int8_t v = static_cast<int8_t>(args[2].as_number()); std::memcpy(p, &v, 1); break; }
            case FFIType::UInt8: { uint8_t v = static_cast<uint8_t>(args[2].as_number()); std::memcpy(p, &v, 1); break; }
            case FFIType::Int16: { int16_t v = static_cast<int16_t>(args[2].as_number()); std::memcpy(p, &v, 2); break; }
            case FFIType::UInt16: { uint16_t v = static_cast<uint16_t>(args[2].as_number()); std::memcpy(p, &v, 2); break; }
            case FFIType::Int32: { int32_t v = static_cast<int32_t>(args[2].as_number()); std::memcpy(p, &v, 4); break; }
            case FFIType::UInt32: { uint32_t v = static_cast<uint32_t>(args[2].as_number()); std::memcpy(p, &v, 4); break; }
            case FFIType::Int64: { int64_t v = args[2].is_int() ? args[2].as_int() : static_cast<int64_t>(args[2].as_number()); std::memcpy(p, &v, 8); break; }
            case FFIType::UInt64: { uint64_t v = static_cast<uint64_t>(args[2].as_number()); std::memcpy(p, &v, 8); break; }
            case FFIType::Float: { float v = static_cast<float>(args[2].as_number()); std::memcpy(p, &v, 4); break; }
            case FFIType::Double: { double v = args[2].as_number(); std::memcpy(p, &v, 8); break; }
            case FFIType::Pointer: { void* v = extract_ptr(args[2], "ffi-poke!"); std::memcpy(p, &v, sizeof(void*)); break; }
            default: throw LispError("ffi-poke!: unsupported type");
        }
        return Val::make_void();
    });

    // (ffi-string ptr) -> Scheme string from C char*
    def("ffi-string", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ffi-string: expects 1 pointer argument");
        void* p = extract_ptr(args[0], "ffi-string");
        if (!p) return Val::nil();
        return make_string(std::string(static_cast<const char*>(p)));
    });

    // (ffi-c-string str) -> malloc'd null-terminated C string PointerObj
    def("ffi-c-string", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("ffi-c-string: expects 1 string argument");
        const std::string& s = args[0].as_string()->value();
        char* buf = static_cast<char*>(std::malloc(s.size() + 1));
        if (!buf) throw LispError("ffi-c-string: out of memory");
        std::memcpy(buf, s.c_str(), s.size() + 1);
        return Val::adopt(new PointerObj(buf, "char*", [](void* mem) { std::free(mem); }));
    });

    // (ffi-load-extension path) — loads a compiled C++ extension .so calling `extern "C" void litorch_init(EnvObj*)`
    def("ffi-load-extension", [dlopen_with_torch_fallback](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        if (args.size() != 1) {
            throw LispError("ffi-load-extension: expects (ffi-load-extension path)");
        }
        std::string path = resolve_native_lib_path(args[0].as_string()->value());
        if (path.find("liblitorch_torch") != std::string::npos ||
            path.find("litorch_torch") != std::string::npos) {
            ensure_torch_loaded(call_env, path);
            return Val::make_bool(true);
        }
        std::string dl_err;
        void* handle = dlopen_with_torch_fallback(path.c_str(), /*now_binding=*/true, call_env, dl_err);
        if (!handle) {
            throw LispError("ffi-load-extension: failed to load '" + path + "': " + dl_err);
        }
        // Validate runtime binary ABI fingerprint before invoking any symbol in the extension.
        {
            using AbiFn = const LitorchAbiInfo* (*)();
            std::string abi_err;
            auto abi_fn = reinterpret_cast<AbiFn>(dl_find_sym(handle, "litorch_abi_info", abi_err));
            if (abi_fn) {
                try {
                    validate_extension_abi(abi_fn(), path);
                } catch (...) {
                    dl_close_lib(handle);
                    throw;
                }
            } else {
                const char* strict = std::getenv("LITORCH_STRICT_ABI");
                if (strict && std::string(strict) == "1") {
                    dl_close_lib(handle);
                    throw LispError("ABI mismatch loading '" + path +
                                    "': extension does not export litorch_abi_info (LITORCH_STRICT_ABI=1). "
                                    "Rebuild against current LiTorch headers.");
                }
            }
        }
        using InitFn = void (*)(EnvObj*);
        std::string sym_err;
        auto init_fn = reinterpret_cast<InitFn>(dl_find_sym(handle, "litorch_init", sym_err));
        if (!sym_err.empty() || !init_fn) {
            dl_close_lib(handle);
            throw LispError("ffi-load-extension: symbol 'litorch_init' not found in '" + path + "'");
        }
        loaded_extensions().push_back(handle);
        EnvObj* target_env = call_env;
        while (target_env && target_env->parent()) {
            target_env = target_env->parent();
        }
        EnvObj* mod_env = current_load_env();
        if (mod_env && mod_env != target_env) {
            // Run litorch_init once into a staging env, then mirror bindings into both
            // the active module namespace and root global env (so re-load guards & dot-access both work).
            Rc<EnvObj> staging = make_rc<EnvObj>(nullptr);
            init_fn(staging.get());
            for (const auto& kv : staging->bindings()) {
                target_env->define(kv.first, kv.second);
                mod_env->define(kv.first, kv.second);
            }
        } else {
            init_fn(target_env);
        }
        return Val::make_bool(true);
    });
}

}  // namespace litorch
