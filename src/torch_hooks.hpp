#pragma once

#include "builtins.hpp"
#include "trace.hpp"
#include "value.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace litorch {

struct RemoteTensorWire {
    uint8_t dtype_code = 0;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

struct TorchHooks {
    Val (*tensor_dispatch)(TensorObj* tensor, const std::vector<Val>& args) = nullptr;
    Val (*optimizer_dispatch)(OptimizerObj* opt, const std::vector<Val>& args) = nullptr;
    Val (*tensor_unary_op)(TensorUnaryOp op, const Val& a, const char* name) = nullptr;
    Val (*tensor_binary_op)(TensorBinaryOp op, const Val& a, const Val& b, const char* name) = nullptr;
    Val (*tensor_reduce_op)(TensorBinaryOp op, const std::vector<Val>& args, const char* name) = nullptr;
    Val (*tensor_cmp_chain)(TensorBinaryOp op, const std::vector<Val>& args, const char* name) = nullptr;
    Val (*tensor_global_min)(const Val& a, const char* name) = nullptr;
    Val (*tensor_global_max)(const Val& a, const char* name) = nullptr;
    void (*remote_encode_tensor)(const Val& v, RemoteTensorWire& out) = nullptr;
    Val (*remote_decode_tensor)(uint8_t dtype_code, const std::vector<int64_t>& shape,
                                const void* data, size_t nbytes) = nullptr;
    std::string (*trace_tensor_to_json)(const Val& v, const TraceConfig& cfg) = nullptr;
    void (*register_tensor)(EnvObj* env) = nullptr;
};

// Called by liblitorch_torch.so to register its C++ dispatch hooks into the host binary.
void set_torch_hooks(const TorchHooks& hooks);
const TorchHooks& get_torch_hooks();

// Returns true once liblitorch_torch.so has been loaded and its hooks installed.
bool torch_is_loaded();

// Returns the resolved path of the loaded liblitorch_torch.so (empty if not loaded).
const std::string& torch_loaded_path();

// Load liblitorch_torch.so on demand (with RTLD_NOW | RTLD_GLOBAL) if not already loaded,
// and register all tensor/torch builtins into the root environment of `env` (if provided).
bool ensure_torch_loaded(EnvObj* env = nullptr, const std::string& explicit_path = "");

// Register `(torch-load! [path])`, `(torch-loaded?)`, and `(%torch-install-autoloads! syms)`.
void register_torch_loader(EnvObj* env);

// Core hook-dispatching wrappers used by remote.cpp and trace.cpp (zero <torch/torch.h> dependency).
void remote_encode_tensor(const Val& v, RemoteTensorWire& out);
Val remote_decode_tensor(uint8_t dtype_code, const std::vector<int64_t>& shape,
                         const void* data, size_t nbytes, EnvObj* env = nullptr);
std::string trace_tensor_to_json(const Val& v, const TraceConfig& cfg);

}  // namespace litorch
