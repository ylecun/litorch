#pragma once

// Public C++ Foreign Function Interface (FFI) header for LiTorch (with PyTorch Tensor support).
//
// Write a native C++ extension shared library (.so) and load it from Scheme via:
//   (ffi-load-extension "./my_ext.so")
//
// Example C++ extension:
//   #include "litorch_ffi.hpp"
//   extern "C" void litorch_init(litorch::EnvObj* env) {
//       litorch::ffi::register_fn(env, "cpp-add", [](double a, double b) { return a + b; });
//       litorch::ffi::register_fn(env, "cpp-scale-tensor",
//           [](const torch::Tensor& t, double s) { return t * s; });
//   }

#ifndef LITORCH_FFI_HAS_TORCH
#  define LITORCH_FFI_HAS_TORCH 1
#endif
#include "litorch_ffi_core.hpp"
#include "../src/tensor.hpp"

namespace litorch {
namespace ffi {

template <>
struct Marshal<torch::Tensor> {
    static torch::Tensor from_val(const Val& v) { return v.as_tensor()->tensor(); }
    static Val to_val(torch::Tensor t) { return make_tensor(std::move(t)); }
};

}  // namespace ffi
}  // namespace litorch
