#pragma once

#include "value.hpp"

#include <ffi.h>
#include <string>
#include <vector>

namespace litorch {

enum class FFIType : uint8_t {
    Void,
    Bool,
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float,
    Double,
    String,
    Pointer,
};

class FFILibObj : public HeapObject {
public:
    FFILibObj(void* handle, std::string path, bool owned = true);
    ~FFILibObj() override;

    void* handle() const { return handle_; }
    const std::string& path() const { return path_; }
    void* lookup_symbol(const std::string& name) const;

    std::string type_name() const override { return "ffi-library"; }
    std::string to_repr() const override {
        return "#<ffi-library:" + (path_.empty() ? "<self>" : path_) + ">";
    }

private:
    void* handle_;
    std::string path_;
    bool owned_;
};

class FFIFuncObj : public HeapObject {
public:
    FFIFuncObj(Rc<FFILibObj> lib,
               std::string name,
               void* fn_ptr,
               FFIType ret_type,
               std::vector<FFIType> arg_types,
               bool variadic = false);

    const std::string& name() const { return name_; }
    void* fn_ptr() const { return fn_ptr_; }
    FFIType ret_type() const { return ret_type_; }
    const std::vector<FFIType>& arg_types() const { return arg_types_; }
    bool is_variadic() const { return variadic_; }
    ffi_cif* cif() { return &cif_; }

    std::string type_name() const override { return "ffi-function"; }
    std::string to_repr() const override { return "#<ffi-function:" + name_ + ">"; }

private:
    Rc<FFILibObj> lib_;
    std::string name_;
    void* fn_ptr_;
    FFIType ret_type_;
    std::vector<FFIType> arg_types_;
    std::vector<ffi_type*> ffi_arg_types_;
    ffi_cif cif_{};
    bool variadic_;
};

class FFICallbackObj : public HeapObject {
public:
    FFICallbackObj(FFIType ret_type,
                   std::vector<FFIType> arg_types,
                   Val proc,
                   Rc<EnvObj> env);
    ~FFICallbackObj() override;

    void* code_ptr() const { return code_ptr_; }
    FFIType ret_type() const { return ret_type_; }
    const std::vector<FFIType>& arg_types() const { return arg_types_; }
    const Val& proc() const { return proc_; }
    EnvObj* env() const { return env_.get(); }

    bool is_cyclic_container() const override { return true; }
    void trace_children(const std::function<void(RcObject*)>& fn) const override {
        if (proc_.is_heap()) fn(proc_.as_heap());
        if (env_) fn(env_.get());
    }
    void clear_children() override {
        proc_ = Val::nil();
        env_.reset();
    }

    std::string type_name() const override { return "ffi-callback"; }
    std::string to_repr() const override;

private:
    FFIType ret_type_;
    std::vector<FFIType> arg_types_;
    std::vector<ffi_type*> ffi_arg_types_;
    ffi_cif cif_{};
    ffi_closure* closure_ = nullptr;
    void* code_ptr_ = nullptr;
    Val proc_;
    Rc<EnvObj> env_;
};

Val ffi_call_func(FFIFuncObj* fn, const std::vector<Val>& args);
void register_ffi(EnvObj* env);

}  // namespace litorch
