#include "tensor.hpp"
#include "builtins.hpp"
#include "eval.hpp"
#include "torch_hooks.hpp"

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/SDPBackend.h>
#include <ATen/autocast_mode.h>
#include <ATen/ops/_foreach_add.h>
#include <ATen/ops/_foreach_copy.h>
#include <ATen/ops/_foreach_mul.h>
#include <ATen/ops/_foreach_norm.h>
#include <ATen/ops/_foreach_zero.h>
#include <ATen/ops/_fused_adam.h>
#include <ATen/ops/_fused_adamw.h>
#include <ATen/ops/_scaled_mm.h>
#include <torch/fft.h>
#include <torch/nn/functional.h>
#include <torch/optim/adam.h>
#include <torch/optim/adamw.h>
#include <torch/optim/sgd.h>
#include <torch/serialize.h>
#if defined(LITORCH_WITH_CUDA) && LITORCH_WITH_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#endif
#if defined(__has_include) && __has_include(<torch/xpu.h>)
#include <torch/xpu.h>
#define LITORCH_HAS_XPU_HEADER 1
#endif
#if defined(__APPLE__) && defined(__has_include) && __has_include(<torch/mps.h>)
#include <torch/mps.h>
#define LITORCH_HAS_MPS_HEADER 1
#endif

#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace litorch {

namespace {

std::string sym_or_str(const Val& v, const char* ctx) {
    if (v.is_symbol()) return v.as_symbol()->name();
    if (v.is_string()) return v.as_string()->value();
    throw LispError(std::string(ctx) + ": expected symbol or string, got " + v.type_name());
}

torch::ScalarType parse_dtype(const Val& v) {
    std::string s = sym_or_str(v, "dtype");
    if (s == "float32" || s == "float" || s == "f32") return torch::kFloat32;
    if (s == "float64" || s == "double" || s == "f64") return torch::kFloat64;
    if (s == "float16" || s == "half" || s == "f16") return torch::kFloat16;
    if (s == "bfloat16" || s == "bf16") return torch::kBFloat16;
    if (s == "float8_e4m3fn" || s == "fp8_e4m3" || s == "e4m3") return torch::kFloat8_e4m3fn;
    if (s == "float8_e5m2" || s == "fp8_e5m2" || s == "e5m2") return torch::kFloat8_e5m2;
    if (s == "int8" || s == "i8") return torch::kInt8;
    if (s == "uint8" || s == "u8" || s == "byte") return torch::kUInt8;
    if (s == "int16" || s == "i16" || s == "short") return torch::kInt16;
    if (s == "int32" || s == "i32" || s == "int") return torch::kInt32;
    if (s == "int64" || s == "i64" || s == "long") return torch::kInt64;
    if (s == "bool") return torch::kBool;
    if (s == "complex64" || s == "c64") return torch::kComplexFloat;
    if (s == "complex128" || s == "c128") return torch::kComplexDouble;
    throw LispError("unknown tensor dtype: " + s);
}

std::string dtype_to_name(torch::ScalarType dt) {
    switch (dt) {
        case torch::kFloat32: return "float32";
        case torch::kFloat64: return "float64";
        case torch::kFloat16: return "float16";
        case torch::kBFloat16: return "bfloat16";
        case torch::kFloat8_e4m3fn: return "float8_e4m3fn";
        case torch::kFloat8_e5m2: return "float8_e5m2";
        case torch::kInt8: return "int8";
        case torch::kUInt8: return "uint8";
        case torch::kInt16: return "int16";
        case torch::kInt32: return "int32";
        case torch::kInt64: return "int64";
        case torch::kBool: return "bool";
        case torch::kComplexFloat: return "complex64";
        case torch::kComplexDouble: return "complex128";
        default: return c10::toString(dt);
    }
}

torch::Device parse_device(const Val& v) {
    return torch::Device(sym_or_str(v, "device"));
}

std::vector<int64_t> parse_int_list(const Val& v, const char* ctx) {
    if (v.is_int()) return {v.as_int()};
    std::vector<int64_t> out;
    if (v.is_vector()) {
        for (const auto& el : v.as_vector()->elems()) {
            if (!el.is_int()) throw LispError(std::string(ctx) + ": expected integer in shape/dims");
            out.push_back(el.as_int());
        }
        return out;
    }
    auto items = list_to_vec(v, ctx);
    out.reserve(items.size());
    for (const auto& el : items) {
        if (!el.is_int()) throw LispError(std::string(ctx) + ": expected integer in shape/dims");
        out.push_back(el.as_int());
    }
    return out;
}

Val int_list_to_val(c10::IntArrayRef arr) {
    std::vector<Val> out;
    out.reserve(arr.size());
    for (int64_t x : arr) out.push_back(Val::make_int(x));
    return vec_to_list(out);
}

torch::TensorOptions parse_tensor_options(const std::vector<Val>& args,
                                          size_t start_idx,
                                          torch::ScalarType default_dtype,
                                          bool* has_explicit_dtype = nullptr) {
    torch::TensorOptions opts = torch::TensorOptions().dtype(default_dtype);
    if (has_explicit_dtype) *has_explicit_dtype = false;
    for (size_t i = start_idx; i < args.size();) {
        std::string key = sym_or_str(args[i], "tensor option");
        if (i + 1 >= args.size()) {
            throw LispError("tensor option '" + key + "' missing value");
        }
        const Val& val = args[i + 1];
        if (key == "dtype" || key == ":dtype") {
            opts = opts.dtype(parse_dtype(val));
            if (has_explicit_dtype) *has_explicit_dtype = true;
        } else if (key == "device" || key == ":device") {
            opts = opts.device(parse_device(val));
        } else if (key == "requires-grad" || key == ":requires-grad") {
            opts = opts.requires_grad(val.is_truthy());
        } else {
            throw LispError("unknown tensor option: " + key);
        }
        i += 2;
    }
    return opts;
}

const torch::Tensor& expect_tensor(const char* name, const Val& v) {
    if (!v.is_tensor()) {
        throw LispError(std::string(name) + ": expected tensor, got " + v.type_name());
    }
    return v.as_tensor()->tensor();
}

torch::Tensor as_tensor_or_scalar(const Val& v, const torch::Tensor& like) {
    if (v.is_tensor()) return v.as_tensor()->tensor();
    if (v.is_int()) return torch::scalar_tensor(v.as_int(), like.options());
    if (v.is_float()) return torch::scalar_tensor(v.as_float(), like.options());
    if (v.is_bool()) return torch::scalar_tensor(v.as_bool(), like.options().dtype(torch::kBool));
    throw LispError("expected tensor or scalar, got " + v.type_name());
}

// Recursively infer shape and flatten nested Scheme lists/vectors into double buffer.
struct NestedData {
    std::vector<int64_t> shape;
    std::vector<double> floats;
    std::vector<int64_t> ints;
    std::vector<uint8_t> bools;
    bool all_bool = true;
    bool any_float = false;
};

void collect_nested(const Val& v, NestedData& out, size_t depth) {
    if (v.is_cons() || v.is_nil() || v.is_vector()) {
        std::vector<Val> elems = v.is_vector() ? v.as_vector()->elems() : list_to_vec(v, "tensor");
        int64_t len = static_cast<int64_t>(elems.size());
        if (depth == out.shape.size()) {
            out.shape.push_back(len);
        } else if (out.shape[depth] != len) {
            throw LispError("tensor: ragged nested sequence (inconsistent dimensions)");
        }
        for (const auto& el : elems) {
            collect_nested(el, out, depth + 1);
        }
        return;
    }
    if (depth != out.shape.size()) {
        throw LispError("tensor: inconsistent nesting depth");
    }
    if (v.is_bool()) {
        out.bools.push_back(v.as_bool() ? 1 : 0);
        out.ints.push_back(v.as_bool() ? 1 : 0);
        out.floats.push_back(v.as_bool() ? 1.0 : 0.0);
    } else if (v.is_int()) {
        out.all_bool = false;
        out.ints.push_back(v.as_int());
        out.floats.push_back(static_cast<double>(v.as_int()));
    } else if (v.is_float()) {
        out.all_bool = false;
        out.any_float = true;
        out.floats.push_back(v.as_float());
    } else {
        throw LispError("tensor: unsupported element type " + v.type_name());
    }
}

torch::Tensor val_to_tensor(const Val& data, const std::vector<Val>& opt_args, size_t opt_start) {
    if (data.is_tensor()) {
        bool has_dt = false;
        auto opts = parse_tensor_options(opt_args, opt_start, data.as_tensor()->tensor().scalar_type(), &has_dt);
        torch::Tensor t = data.as_tensor()->tensor().clone();
        if (has_dt || opts.device() != t.device()) {
            t = t.to(opts.device(), opts.dtype().toScalarType());
        }
        if (opts.requires_grad()) t.set_requires_grad(true);
        return t;
    }

    NestedData nd;
    collect_nested(data, nd, 0);

    torch::ScalarType inferred = torch::kFloat32;
    if (nd.floats.empty()) {
        inferred = torch::kFloat32;
    } else if (nd.all_bool) {
        inferred = torch::kBool;
    } else if (nd.any_float) {
        inferred = torch::kFloat32;
    } else {
        inferred = torch::kInt64;
    }

    bool has_dt = false;
    auto opts = parse_tensor_options(opt_args, opt_start, inferred, &has_dt);
    torch::ScalarType target_dt = has_dt ? opts.dtype().toScalarType() : inferred;

    torch::Tensor t;
    if (nd.floats.empty()) {
        t = torch::empty(nd.shape, torch::TensorOptions().dtype(target_dt));
    } else if (target_dt == torch::kBool && nd.all_bool) {
        t = torch::from_blob(nd.bools.data(), nd.shape, torch::kBool).clone();
    } else if (!nd.any_float && (target_dt == torch::kInt64 || target_dt == torch::kInt32 ||
                                 target_dt == torch::kInt16 || target_dt == torch::kInt8 ||
                                 target_dt == torch::kUInt8)) {
        t = torch::from_blob(nd.ints.data(), nd.shape, torch::kInt64).clone().to(target_dt);
    } else {
        t = torch::from_blob(nd.floats.data(), nd.shape, torch::kFloat64).clone().to(target_dt);
    }

    if (opts.device() != t.device()) {
        t = t.to(opts.device());
    }
    if (opts.requires_grad()) {
        t.set_requires_grad(true);
    }
    return t;
}

Val scalar_tensor_to_val(const torch::Tensor& t) {
    if (t.numel() != 1) {
        throw LispError("tensor-item: tensor must have exactly 1 element, got " + std::to_string(t.numel()));
    }
    torch::Tensor cpu = t.detach().cpu();
    switch (cpu.scalar_type()) {
        case torch::kBool: return Val::make_bool(cpu.item<bool>());
        case torch::kInt8:
        case torch::kUInt8:
        case torch::kInt16:
        case torch::kInt32:
        case torch::kInt64:
            return Val::make_int(cpu.item<int64_t>());
        default:
            return Val::make_float(cpu.item<double>());
    }
}

Val tensor_to_nested_list(const torch::Tensor& t) {
    torch::Tensor cpu = t.detach().cpu();
    if (cpu.dim() == 0) {
        return scalar_tensor_to_val(cpu);
    }
    int64_t n = cpu.size(0);
    std::vector<Val> elems;
    elems.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        elems.push_back(tensor_to_nested_list(cpu[i]));
    }
    return vec_to_list(elems);
}

// Wrap any PyTorch operation so c10::Error becomes LispError cleanly.
template <typename Fn>
BuiltinFn torch_wrap(const char* name, Fn&& fn) {
    return [name, fn = std::forward<Fn>(fn)](const std::vector<Val>& args, EnvObj* env) -> Val {
        try {
            return fn(args, env);
        } catch (const LispError&) {
            throw;
        } catch (const c10::Error& e) {
            throw LispError(std::string(name) + ": PyTorch error: " + e.what_without_backtrace());
        } catch (const std::exception& e) {
            throw LispError(std::string(name) + ": " + e.what());
        }
    };
}

// Helper for reductions: (op t [dim] [keepdim])
Val run_reduction(const char* name,
                  const std::vector<Val>& args,
                  const std::function<torch::Tensor(const torch::Tensor&)>& full_fn,
                  const std::function<torch::Tensor(const torch::Tensor&, int64_t, bool)>& dim_fn) {
    if (args.empty() || args.size() > 3) {
        throw LispError(std::string(name) + ": expects (t [dim] [keepdim])");
    }
    const auto& t = expect_tensor(name, args[0]);
    if (args.size() == 1) {
        return make_tensor(full_fn(t));
    }
    int64_t dim = args[1].as_int();
    bool keepdim = (args.size() == 3) ? args[2].is_truthy() : false;
    return make_tensor(dim_fn(t, dim, keepdim));
}

// Method registry for OOP dispatch on TensorObj: (t 'method args...)
std::unordered_map<std::string, BuiltinFn>& tensor_methods() {
    static std::unordered_map<std::string, BuiltinFn> methods;
    return methods;
}

#if defined(LITORCH_WITH_CUDA) && LITORCH_WITH_CUDA
// Active only during `torch-make-cuda-graph` warmup+capture so closed-over constant CPU tensors
// (e.g. `(sample-y 'to (out 'device))` in `auto-tune-model` probes) are uploaded once during
// warmup and reused without triggering `cudaStreamSynchronize` during stream capture.
thread_local std::unordered_map<const c10::TensorImpl*, torch::Tensor>* g_cuda_graph_cpu_consts = nullptr;
#endif

}  // namespace

// ---------------- TensorObj Formatting & Equality ----------------

std::string TensorObj::to_repr() const {
    std::ostringstream oss;
    oss << "#<tensor shape=(";
    for (int64_t i = 0; i < tensor_.dim(); ++i) {
        if (i > 0) oss << " ";
        oss << tensor_.size(i);
    }
    oss << ") dtype=" << dtype_to_name(tensor_.scalar_type())
        << " device=" << tensor_.device().str();
    if (tensor_.requires_grad()) oss << " requires_grad=#t";
    if (tensor_.numel() <= 16) {
        oss << " data=" << tensor_to_nested_list(tensor_).to_repr();
    }
    oss << ">";
    return oss.str();
}

bool TensorObj::equal_to(const HeapObject* other) const {
    if (other->kind() != ValKind::Tensor) return false;
    const auto& o = static_cast<const TensorObj*>(other)->tensor_;
    return torch::equal(tensor_, o);
}

// ---------------- PyTorch / NumPy `[...]` Slice Indexing ----------------

static bool is_slice_spec(const Val& v) {
    static SymbolObj* sym_slice_spec = intern_symbol("%slice-spec");
    return v.is_cons() && v.as_cons()->car().is_symbol() &&
           v.as_cons()->car().as_symbol() == sym_slice_spec;
}

static bool is_unset_bound(const Val& v) {
    return v.is_nil() || (v.is_bool() && !v.as_bool());
}

static Val tensor_apply_slice_spec(TensorObj* tensor_obj, const Val& spec_val, const Val* rhs) {
    static SymbolObj* sym_slice = intern_symbol("slice");
    static SymbolObj* sym_ellipsis = intern_symbol("...");
    static SymbolObj* sym_None = intern_symbol("None");
    static SymbolObj* sym_none = intern_symbol("none");

    auto items = list_to_vec(spec_val.as_cons()->cdr(), "tensor slice");
    if (items.empty()) {
        if (rhs) {
            torch::Tensor& t = tensor_obj->tensor_mut();
            if (rhs->is_tensor()) t.copy_(rhs->as_tensor()->tensor());
            else t.fill_(rhs->as_number());
            return Val::make_void();
        }
        return make_tensor(tensor_obj->tensor());
    }

    const torch::Tensor& base_t = tensor_obj->tensor();
    const int64_t ndim = base_t.dim();

    // Count how many source dimensions are explicitly consumed so Ellipsis (`...`) can
    // map exact dimension indices for negative-step slices.
    int64_t consumed = 0;
    int ellipsis_count = 0;
    for (const auto& it : items) {
        if (it.is_symbol()) {
            SymbolObj* s = it.as_symbol();
            if (s == sym_ellipsis) {
                ++ellipsis_count;
            } else if (s == sym_None || s == sym_none) {
                // inserts a new axis, consumes 0 source dims
            } else {
                ++consumed;
            }
        } else if (it.is_tensor() && it.as_tensor()->tensor().scalar_type() == torch::kBool) {
            consumed += it.as_tensor()->tensor().dim();
        } else {
            ++consumed;
        }
    }
    if (ellipsis_count > 1) {
        throw LispError("tensor slice: at most one '...' ellipsis is allowed");
    }
    int64_t ellipsis_dims = (ellipsis_count == 1) ? std::max<int64_t>(0, ndim - consumed) : 0;

    std::vector<torch::indexing::TensorIndex> indices;
    indices.reserve(items.size());
    std::vector<int64_t> flip_dims;
    int64_t cur_dim = 0;

    for (const auto& it : items) {
        if (it.is_int()) {
            indices.emplace_back(it.as_int());
            ++cur_dim;
        } else if (it.is_bool()) {
            indices.emplace_back(it.as_bool());
            ++cur_dim;
        } else if (it.is_tensor()) {
            const torch::Tensor& idx_t = it.as_tensor()->tensor();
            indices.emplace_back(idx_t);
            cur_dim += (idx_t.scalar_type() == torch::kBool) ? idx_t.dim() : 1;
        } else if (it.is_symbol()) {
            SymbolObj* s = it.as_symbol();
            if (s == sym_ellipsis) {
                indices.emplace_back(torch::indexing::Ellipsis);
                cur_dim += ellipsis_dims;
            } else if (s == sym_None || s == sym_none) {
                indices.emplace_back(torch::indexing::None);
            } else {
                throw LispError("tensor slice: unexpected symbol '" + s->name() + "'");
            }
        } else if (it.is_cons() && it.as_cons()->car().is_symbol() &&
                   it.as_cons()->car().as_symbol() == sym_slice) {
            auto parts = list_to_vec(it.as_cons()->cdr(), "slice");
            if (parts.size() != 3) {
                throw LispError("tensor slice: malformed slice descriptor");
            }
            bool has_start = !is_unset_bound(parts[0]);
            bool has_end = !is_unset_bound(parts[1]);
            bool has_step = !is_unset_bound(parts[2]);
            int64_t step = has_step ? parts[2].as_int() : 1;
            if (step == 0) {
                throw LispError("tensor slice: step cannot be 0");
            }
            if (step > 0) {
                c10::optional<int64_t> s_opt = has_start ? c10::optional<int64_t>(parts[0].as_int()) : c10::nullopt;
                c10::optional<int64_t> e_opt = has_end ? c10::optional<int64_t>(parts[1].as_int()) : c10::nullopt;
                indices.emplace_back(torch::indexing::Slice(s_opt, e_opt, step));
            } else {
                // Negative step (NumPy-compatible, e.g. [::-1], [5:1:-2]): flip dim then apply positive slice
                if (cur_dim >= ndim) {
                    throw LispError("tensor slice: too many indices for tensor of dimension " + std::to_string(ndim));
                }
                int64_t N = base_t.size(cur_dim);
                int64_t s = has_start ? parts[0].as_int() : (N - 1);
                int64_t e = has_end ? parts[1].as_int() : (-1);
                if (has_start) {
                    if (s < 0) s += N;
                    if (s >= N) s = N - 1;
                    if (s < -1) s = -1;
                }
                if (has_end) {
                    if (e < 0) e += N;
                    if (e >= N) e = N - 1;
                    if (e < -1) e = -1;
                }
                flip_dims.push_back(cur_dim);
                int64_t fs = (N - 1) - s;
                int64_t fe = (N - 1) - e;
                if (fs < 0) fs = 0;
                if (fs > N) fs = N;
                if (fe < 0) fe = 0;
                if (fe > N) fe = N;
                if (fs >= fe) {
                    indices.emplace_back(torch::indexing::Slice(0, 0, 1));
                } else {
                    indices.emplace_back(torch::indexing::Slice(fs, fe, -step));
                }
            }
            ++cur_dim;
        } else {
            throw LispError("tensor slice: unsupported index element of type " + it.type_name());
        }
    }

    try {
        if (rhs) {
            if (!flip_dims.empty()) {
                throw LispError("tensor slice assignment: negative step is not supported for in-place assignment");
            }
            torch::Tensor& t_mut = tensor_obj->tensor_mut();
            if (rhs->is_tensor()) {
                t_mut.index_put_(indices, rhs->as_tensor()->tensor());
            } else if (rhs->is_bool()) {
                t_mut.index_put_(indices, rhs->as_bool());
            } else {
                t_mut.index_put_(indices, rhs->as_number());
            }
            return Val::make_void();
        }
        torch::Tensor src = flip_dims.empty() ? base_t : base_t.flip(flip_dims);
        return make_tensor(src.index(indices));
    } catch (const LispError&) {
        throw;
    } catch (const c10::Error& e) {
        throw LispError(std::string("tensor slice: PyTorch error: ") + e.what_without_backtrace());
    }
}

// ---------------- OOP Method Dispatch ----------------

static Val tensor_dispatch_impl(TensorObj* tensor, const std::vector<Val>& args) {
    if (args.empty()) {
        throw LispError("tensor method call: expected method name symbol or [...] slice, e.g. (t 'shape) or (t [2:6, :])");
    }
    // PyTorch / NumPy bracket slicing: (t [2:6, :]) or in-place assignment (t [2:6, :] rhs)
    if (is_slice_spec(args[0])) {
        if (args.size() > 2) {
            throw LispError("tensor slice: expects (t [...]) or (t [...] rhs-val)");
        }
        return tensor_apply_slice_spec(tensor, args[0], (args.size() == 2) ? &args[1] : nullptr);
    }
    std::string method = sym_or_str(args[0], "tensor method");
    if (method == "methods") {
        std::vector<Val> names;
        for (const auto& kv : tensor_methods()) {
            names.push_back(make_symbol(kv.first));
        }
        return vec_to_list(names);
    }
    auto it = tensor_methods().find(method);
    if (it == tensor_methods().end()) {
        throw LispError("tensor has no method '" + method + "'");
    }
    std::vector<Val> call_args;
    call_args.reserve(args.size());
    call_args.push_back(Val::borrow(tensor));
    for (size_t i = 1; i < args.size(); ++i) {
        call_args.push_back(args[i]);
    }
    return it->second(call_args, nullptr);
}

static void optim_set_lr_impl(OptimizerObj* opt, double lr) {
    opt->set_lr_cached(lr);
    for (auto& g : opt->opt()->param_groups()) {
        g.options().set_lr(lr);
    }
}

static double optim_get_lr_impl(OptimizerObj* opt) {
    return opt->lr();
}

static void optim_set_wd_impl(OptimizerObj* opt, double wd) {
    opt->set_wd_cached(wd);
    for (auto& g : opt->opt()->param_groups()) {
        auto& o = g.options();
        if (auto* sgd = dynamic_cast<torch::optim::SGDOptions*>(&o)) {
            sgd->weight_decay(wd);
        } else if (auto* adam = dynamic_cast<torch::optim::AdamOptions*>(&o)) {
            adam->weight_decay(wd);
        } else if (auto* adamw = dynamic_cast<torch::optim::AdamWOptions*>(&o)) {
            adamw->weight_decay(wd);
        }
    }
}

static void optim_set_momentum_impl(OptimizerObj* opt, double m) {
    opt->set_momentum_cached(m);
    for (auto& g : opt->opt()->param_groups()) {
        if (auto* sgd = dynamic_cast<torch::optim::SGDOptions*>(&g.options())) {
            sgd->momentum(m);
        }
    }
}

static void optim_zero_grad_impl(OptimizerObj* opt) {
    torch::NoGradGuard ng;
    const auto& pvals = opt->param_vals();
    if (pvals.empty()) return;
    // Group defined gradients by (device, dtype) and launch multi-tensor _foreach_zero_
    struct GroupKey {
        c10::DeviceType dev_type;
        c10::DeviceIndex dev_idx;
        at::ScalarType dtype;
        bool operator==(const GroupKey& o) const {
            return dev_type == o.dev_type && dev_idx == o.dev_idx && dtype == o.dtype;
        }
    };
    struct GroupVec {
        GroupKey key;
        std::vector<torch::Tensor> grads;
    };
    std::vector<GroupVec> groups;
    groups.reserve(2);
    for (const auto& pv : pvals) {
        if (!pv.is_tensor()) continue;
        auto& g = pv.as_tensor()->tensor_mut().mutable_grad();
        if (!g.defined()) continue;
        GroupKey k{g.device().type(), g.device().index(), g.scalar_type()};
        bool found = false;
        for (auto& gv : groups) {
            if (gv.key == k) {
                gv.grads.push_back(g);
                found = true;
                break;
            }
        }
        if (!found) {
            groups.push_back(GroupVec{k, {g}});
        }
    }
    for (auto& gv : groups) {
        at::_foreach_zero_(gv.grads);
    }
}

static void optim_sync_master_impl(OptimizerObj* opt) {
    torch::NoGradGuard ng;
    const auto& pvals = opt->param_vals();
    auto& states = opt->fused_states();
    for (size_t i = 0; i < states.size() && i < pvals.size(); ++i) {
        if (states[i].master_param.defined() && pvals[i].is_tensor()) {
            states[i].master_param.copy_(pvals[i].as_tensor()->tensor());
        }
    }
}

static void optim_reset_state_impl(OptimizerObj* opt) {
    torch::NoGradGuard ng;
    const auto& pvals = opt->param_vals();
    auto& states = opt->fused_states();
    for (size_t i = 0; i < states.size(); ++i) {
        auto& st = states[i];
        if (st.master_param.defined() && i < pvals.size() && pvals[i].is_tensor()) {
            st.master_param.copy_(pvals[i].as_tensor()->tensor());
        }
        if (st.exp_avg.defined()) st.exp_avg.zero_();
        if (st.exp_avg_sq.defined()) st.exp_avg_sq.zero_();
        if (st.step.defined()) st.step.zero_();
    }
    if (opt->opt()) {
        opt->opt()->state().clear();
    }
}

static void optim_step_master_fallback(OptimizerObj* opt, bool is_adamw) {
    torch::NoGradGuard ng;
    const auto& pvals = opt->param_vals();
    auto& states = opt->fused_states();
    if (states.size() < pvals.size()) states.resize(pvals.size());
    const double lr = opt->lr();
    const double b1 = opt->beta1();
    const double b2 = opt->beta2();
    const double eps = opt->eps();
    const double wd = opt->weight_decay();

    for (size_t i = 0; i < pvals.size(); ++i) {
        if (!pvals[i].is_tensor()) continue;
        torch::Tensor& p = pvals[i].as_tensor()->tensor_mut();
        const torch::Tensor& g = p.grad();
        if (!g.defined()) continue;
        const bool use_master = (p.scalar_type() == torch::kBFloat16 || p.scalar_type() == torch::kFloat16);
        auto& st = states[i];
        torch::Tensor work_p = use_master ? st.master_param : p;
        if (!st.step.defined() || st.exp_avg.device() != p.device() ||
            (use_master && (!st.master_param.defined() || st.master_param.device() != p.device()))) {
            if (use_master) {
                st.master_param = p.detach().to(torch::kFloat32);
                work_p = st.master_param;
            }
            st.exp_avg = torch::zeros_like(work_p, torch::MemoryFormat::Preserve);
            st.exp_avg_sq = torch::zeros_like(work_p, torch::MemoryFormat::Preserve);
            st.step = torch::zeros({}, p.options().dtype(torch::kFloat32));
        }
        st.step.add_(1.0f);
        int64_t t_step = std::max<int64_t>(1, static_cast<int64_t>(st.step.item<float>()));
        torch::Tensor gf = use_master ? g.to(torch::kFloat32) : g;
        if (wd != 0.0) {
            if (is_adamw) {
                work_p.mul_(1.0 - lr * wd);
            } else {
                gf = gf.add(work_p, wd);
            }
        }
        st.exp_avg.mul_(b1).add_(gf, 1.0 - b1);
        st.exp_avg_sq.mul_(b2).addcmul_(gf, gf, 1.0 - b2);
        double bc1 = 1.0 - std::pow(b1, static_cast<double>(t_step));
        double bc2 = 1.0 - std::pow(b2, static_cast<double>(t_step));
        double step_size = lr / bc1;
        torch::Tensor denom = st.exp_avg_sq.sqrt().div_(std::sqrt(bc2)).add_(eps);
        work_p.addcdiv_(st.exp_avg, denom, -step_size);
        if (use_master) {
            p.copy_(work_p);
        }
    }
}

static void optim_step_impl(OptimizerObj* opt) {
    const std::string& kind = opt->opt_kind();
    const bool is_adamw = (kind == "AdamW");
    const bool is_adam = (kind == "Adam");
    if (!is_adamw && !is_adam) {
        opt->opt()->step();
        return;
    }

    const auto& pvals = opt->param_vals();
    if (pvals.empty()) return;

    bool any_low_prec = false;
    for (const auto& pv : pvals) {
        if (!pv.is_tensor()) continue;
        auto st = pv.as_tensor()->tensor().scalar_type();
        if (st == torch::kBFloat16 || st == torch::kFloat16) {
            any_low_prec = true;
            break;
        }
    }

    if (opt->fused_disabled()) {
        if (any_low_prec) {
            optim_step_master_fallback(opt, is_adamw);
        } else {
            opt->opt()->step();
        }
        return;
    }

    torch::NoGradGuard ng;
    struct GroupKey {
        torch::Device dev;
        at::ScalarType live_dtype;
        bool use_master;
    };
    struct FusedGroup {
        GroupKey key;
        std::vector<torch::Tensor> live_params;
        std::vector<torch::Tensor> master_params;
        std::vector<torch::Tensor> raw_grads;
        std::vector<torch::Tensor> fp32_grads;
        std::vector<torch::Tensor> exp_avgs;
        std::vector<torch::Tensor> exp_avg_sqs;
        std::vector<torch::Tensor> max_exp_avg_sqs;
        std::vector<torch::Tensor> steps;
    };

    // Verify all active parameters are eligible for multi-tensor _fused_adam(w)_
    for (const auto& pv : pvals) {
        if (!pv.is_tensor()) continue;
        const auto& p = pv.as_tensor()->tensor();
        const auto& g = p.grad();
        if (!g.defined()) continue;
        if (!p.is_floating_point() || p.is_complex() || g.is_sparse() || g.device() != p.device()) {
            opt->disable_fused();
            if (any_low_prec) optim_step_master_fallback(opt, is_adamw);
            else opt->opt()->step();
            return;
        }
        const bool is_lp = (p.scalar_type() == torch::kBFloat16 || p.scalar_type() == torch::kFloat16);
        if (!is_lp && g.scalar_type() != p.scalar_type()) {
            opt->disable_fused();
            if (any_low_prec) optim_step_master_fallback(opt, is_adamw);
            else opt->opt()->step();
            return;
        }
    }

    auto& states = opt->fused_states();
    if (states.size() < pvals.size()) states.resize(pvals.size());

    std::vector<FusedGroup> groups;
    groups.reserve(2);
    for (size_t i = 0; i < pvals.size(); ++i) {
        if (!pvals[i].is_tensor()) continue;
        torch::Tensor& p = pvals[i].as_tensor()->tensor_mut();
        const torch::Tensor& g = p.grad();
        if (!g.defined()) continue;

        const bool use_master = (p.scalar_type() == torch::kBFloat16 || p.scalar_type() == torch::kFloat16);
        auto& st = states[i];
        if (use_master) {
            if (!st.step.defined() || !st.master_param.defined() ||
                st.master_param.device() != p.device() || st.master_param.sizes() != p.sizes()) {
                st.master_param = p.detach().to(torch::kFloat32);
                st.grad_fp32 = torch::empty_like(st.master_param, torch::MemoryFormat::Preserve);
                st.exp_avg = torch::zeros_like(st.master_param, torch::MemoryFormat::Preserve);
                st.exp_avg_sq = torch::zeros_like(st.master_param, torch::MemoryFormat::Preserve);
                st.step = torch::zeros({}, p.options().dtype(torch::kFloat32));
            }
        } else {
            if (!st.step.defined() || st.exp_avg.device() != p.device() || st.exp_avg.scalar_type() != p.scalar_type()) {
                st.master_param = torch::Tensor();
                st.grad_fp32 = torch::Tensor();
                st.exp_avg = torch::zeros_like(p, torch::MemoryFormat::Preserve);
                st.exp_avg_sq = torch::zeros_like(p, torch::MemoryFormat::Preserve);
                st.step = torch::zeros({}, p.options().dtype(torch::kFloat32));
            }
        }

        at::ScalarType g_key_dt = use_master ? g.scalar_type() : p.scalar_type();
        size_t gidx = groups.size();
        for (size_t j = 0; j < groups.size(); ++j) {
            if (groups[j].key.dev == p.device() &&
                groups[j].key.live_dtype == g_key_dt &&
                groups[j].key.use_master == use_master) {
                gidx = j;
                break;
            }
        }
        if (gidx == groups.size()) {
            FusedGroup fg{GroupKey{p.device(), g_key_dt, use_master}, {}, {}, {}, {}, {}, {}, {}, {}};
            fg.live_params.reserve(pvals.size());
            if (use_master) {
                fg.master_params.reserve(pvals.size());
                fg.fp32_grads.reserve(pvals.size());
            }
            fg.raw_grads.reserve(pvals.size());
            fg.exp_avgs.reserve(pvals.size());
            fg.exp_avg_sqs.reserve(pvals.size());
            fg.steps.reserve(pvals.size());
            groups.push_back(std::move(fg));
        }
        auto& fg = groups[gidx];
        fg.live_params.push_back(p);
        fg.raw_grads.push_back(g);
        if (use_master) {
            fg.master_params.push_back(st.master_param);
            fg.fp32_grads.push_back(st.grad_fp32);
        }
        fg.exp_avgs.push_back(st.exp_avg);
        fg.exp_avg_sqs.push_back(st.exp_avg_sq);
        fg.steps.push_back(st.step);
    }

    if (groups.empty()) return;

    auto run_groups = [&]() {
        for (auto& fg : groups) {
            at::TensorList opt_params = fg.key.use_master ? at::TensorList(fg.master_params) : at::TensorList(fg.live_params);
            at::TensorList opt_grads = fg.raw_grads;
            if (fg.key.use_master) {
                if (fg.key.live_dtype == torch::kFloat32) {
                    opt_grads = fg.raw_grads;
                } else {
                    at::_foreach_copy_(fg.fp32_grads, fg.raw_grads);
                    opt_grads = fg.fp32_grads;
                }
            }
            at::_foreach_add_(fg.steps, 1.0);
            if (fg.key.dev.is_cuda()) {
                const torch::Tensor& lr_t = opt->cuda_lr_tensor(fg.key.dev);
                if (is_adamw) {
                    at::_fused_adamw_(opt_params, opt_grads, fg.exp_avgs, fg.exp_avg_sqs,
                                      fg.max_exp_avg_sqs, fg.steps, lr_t,
                                      opt->beta1(), opt->beta2(), opt->weight_decay(), opt->eps(),
                                      /*amsgrad=*/false, /*maximize=*/false);
                } else {
                    at::_fused_adam_(opt_params, opt_grads, fg.exp_avgs, fg.exp_avg_sqs,
                                     fg.max_exp_avg_sqs, fg.steps, lr_t,
                                     opt->beta1(), opt->beta2(), opt->weight_decay(), opt->eps(),
                                     /*amsgrad=*/false, /*maximize=*/false);
                }
            } else {
                if (is_adamw) {
                    at::_fused_adamw_(opt_params, opt_grads, fg.exp_avgs, fg.exp_avg_sqs,
                                      fg.max_exp_avg_sqs, fg.steps, opt->lr(),
                                      opt->beta1(), opt->beta2(), opt->weight_decay(), opt->eps(),
                                      /*amsgrad=*/false, /*maximize=*/false);
                } else {
                    at::_fused_adam_(opt_params, opt_grads, fg.exp_avgs, fg.exp_avg_sqs,
                                     fg.max_exp_avg_sqs, fg.steps, opt->lr(),
                                     opt->beta1(), opt->beta2(), opt->weight_decay(), opt->eps(),
                                     /*amsgrad=*/false, /*maximize=*/false);
                }
            }
            if (fg.key.use_master) {
                at::_foreach_copy_(fg.live_params, fg.master_params);
            }
        }
    };

    if (!opt->fused_verified()) {
        try {
            run_groups();
            opt->mark_fused_verified();
        } catch (...) {
            // Backend lacks _fused_adam(w)_ kernel (e.g. XPU/MPS): cleanly fall back with FP32 master weights
            opt->disable_fused();
            states.clear();
            if (any_low_prec) {
                optim_step_master_fallback(opt, is_adamw);
            } else {
                opt->opt()->step();
            }
        }
    } else {
        run_groups();
    }
}

static Val optimizer_dispatch_impl(OptimizerObj* opt, const std::vector<Val>& args) {
    if (args.empty()) {
        throw LispError("optimizer method call: expected 'step!, 'zero-grad!, 'reset-state!, 'params, 'kind, 'lr, 'set-lr!, 'set-weight-decay!, or 'set-momentum!");
    }
    std::string method = sym_or_str(args[0], "optimizer method");
    if (method == "step!") {
        optim_step_impl(opt);
        return Val::make_void();
    }
    if (method == "zero-grad!") {
        optim_zero_grad_impl(opt);
        return Val::make_void();
    }
    if (method == "reset-state!") {
        optim_reset_state_impl(opt);
        return Val::make_void();
    }
    if (method == "sync-master!") {
        optim_sync_master_impl(opt);
        return Val::make_void();
    }
    if (method == "params") {
        return vec_to_list(opt->param_vals());
    }
    if (method == "kind") {
        return make_string(opt->opt_kind());
    }
    if (method == "lr") {
        return Val::make_float(optim_get_lr_impl(opt));
    }
    if (method == "set-lr!") {
        if (args.size() != 2) throw LispError("optimizer 'set-lr!: expects 1 numeric argument");
        optim_set_lr_impl(opt, args[1].as_number());
        return Val::make_void();
    }
    if (method == "set-weight-decay!") {
        if (args.size() != 2) throw LispError("optimizer 'set-weight-decay!: expects 1 numeric argument");
        optim_set_wd_impl(opt, args[1].as_number());
        return Val::make_void();
    }
    if (method == "set-momentum!") {
        if (args.size() != 2) throw LispError("optimizer 'set-momentum!: expects 1 numeric argument");
        optim_set_momentum_impl(opt, args[1].as_number());
        return Val::make_void();
    }
    throw LispError("optimizer has no method '" + method + "'");
}

// ---------------- Register Full PyTorch Interface ----------------

static void register_tensor_impl(EnvObj* env) {
    auto def = [&](const char* name, auto fn) {
        env->define_force(name, make_builtin(name, torch_wrap(name, std::move(fn))));
        env->protect(name);
    };
    auto def_method = [&](const char* fn_name, const char* method_name, auto fn) {
        BuiltinFn wrapped = torch_wrap(fn_name, std::move(fn));
        env->define_force(fn_name, make_builtin(fn_name, wrapped));
        env->protect(fn_name);
        tensor_methods()[method_name] = std::move(wrapped);
    };

    // ==================== 1. Creation & Factories ====================
    def("tensor", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty()) throw LispError("tensor: expects at least 1 argument");
        return make_tensor(val_to_tensor(args[0], args, 1));
    });

    def("tensor-zeros", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty()) throw LispError("tensor-zeros: expects shape");
        auto shape = parse_int_list(args[0], "tensor-zeros");
        auto opts = parse_tensor_options(args, 1, torch::kFloat32);
        return make_tensor(torch::zeros(shape, opts));
    });

    def("tensor-ones", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty()) throw LispError("tensor-ones: expects shape");
        auto shape = parse_int_list(args[0], "tensor-ones");
        auto opts = parse_tensor_options(args, 1, torch::kFloat32);
        return make_tensor(torch::ones(shape, opts));
    });

    def("tensor-empty", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty()) throw LispError("tensor-empty: expects shape");
        auto shape = parse_int_list(args[0], "tensor-empty");
        auto opts = parse_tensor_options(args, 1, torch::kFloat32);
        return make_tensor(torch::empty(shape, opts));
    });

    def("tensor-full", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2) throw LispError("tensor-full: expects (shape fill-value [opts...])");
        auto shape = parse_int_list(args[0], "tensor-full");
        auto opts = parse_tensor_options(args, 2, args[1].is_int() ? torch::kInt64 : torch::kFloat32);
        torch::Scalar fill = args[1].is_int() ? torch::Scalar(args[1].as_int()) : torch::Scalar(args[1].as_number());
        return make_tensor(torch::full(shape, fill, opts));
    });

    def("tensor-eye", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty()) throw LispError("tensor-eye: expects (n [m] [opts...])");
        int64_t n = args[0].as_int();
        size_t opt_idx = 1;
        int64_t m = n;
        if (args.size() >= 2 && args[1].is_int()) {
            m = args[1].as_int();
            opt_idx = 2;
        }
        auto opts = parse_tensor_options(args, opt_idx, torch::kFloat32);
        return make_tensor(torch::eye(n, m, opts));
    });

    def("tensor-arange", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty()) throw LispError("tensor-arange: expects (end) or (start end [step] [opts...])");
        size_t num_nums = 0;
        while (num_nums < args.size() && args[num_nums].is_number()) ++num_nums;
        bool any_float = false;
        for (size_t i = 0; i < num_nums; ++i) if (args[i].is_float()) any_float = true;
        auto opts = parse_tensor_options(args, num_nums, any_float ? torch::kFloat32 : torch::kInt64);
        if (num_nums == 1) {
            return make_tensor(torch::arange(args[0].as_number(), opts));
        } else if (num_nums == 2) {
            return make_tensor(torch::arange(args[0].as_number(), args[1].as_number(), opts));
        } else if (num_nums == 3) {
            return make_tensor(torch::arange(args[0].as_number(), args[1].as_number(), args[2].as_number(), opts));
        }
        throw LispError("tensor-arange: expected 1..3 numeric arguments");
    });

    def("tensor-linspace", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 3) throw LispError("tensor-linspace: expects (start end steps [opts...])");
        auto opts = parse_tensor_options(args, 3, torch::kFloat32);
        return make_tensor(torch::linspace(args[0].as_number(), args[1].as_number(), args[2].as_int(), opts));
    });

    def("tensor-logspace", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 3) throw LispError("tensor-logspace: expects (start end steps [opts...])");
        auto opts = parse_tensor_options(args, 3, torch::kFloat32);
        return make_tensor(torch::logspace(args[0].as_number(), args[1].as_number(), args[2].as_int(), 10.0, opts));
    });

    def("tensor-rand", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty()) throw LispError("tensor-rand: expects shape");
        auto shape = parse_int_list(args[0], "tensor-rand");
        auto opts = parse_tensor_options(args, 1, torch::kFloat32);
        return make_tensor(torch::rand(shape, opts));
    });

    def("tensor-randn", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty()) throw LispError("tensor-randn: expects shape");
        auto shape = parse_int_list(args[0], "tensor-randn");
        auto opts = parse_tensor_options(args, 1, torch::kFloat32);
        return make_tensor(torch::randn(shape, opts));
    });

    def("tensor-randint", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 3) throw LispError("tensor-randint: expects (low high shape [opts...])");
        int64_t low = args[0].as_int();
        int64_t high = args[1].as_int();
        auto shape = parse_int_list(args[2], "tensor-randint");
        auto opts = parse_tensor_options(args, 3, torch::kInt64);
        return make_tensor(torch::randint(low, high, shape, opts));
    });

    def("tensor-randperm", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty()) throw LispError("tensor-randperm: expects (n [opts...])");
        auto opts = parse_tensor_options(args, 1, torch::kInt64);
        return make_tensor(torch::randperm(args[0].as_int(), opts));
    });

    def("tensor-zeros-like", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-zeros-like: expects 1 tensor");
        return make_tensor(torch::zeros_like(expect_tensor("tensor-zeros-like", args[0])));
    });
    def("tensor-ones-like", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-ones-like: expects 1 tensor");
        return make_tensor(torch::ones_like(expect_tensor("tensor-ones-like", args[0])));
    });
    def("tensor-full-like", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-full-like: expects (t fill-val)");
        return make_tensor(torch::full_like(expect_tensor("tensor-full-like", args[0]), args[1].as_number()));
    });
    def("tensor-rand-like", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-rand-like: expects 1 tensor");
        return make_tensor(torch::rand_like(expect_tensor("tensor-rand-like", args[0])));
    });
    def("tensor-randn-like", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-randn-like: expects 1 tensor");
        return make_tensor(torch::randn_like(expect_tensor("tensor-randn-like", args[0])));
    });

    // Zero-copy view from raw C/C++ FFI pointer!
    def("tensor-from-ptr", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("tensor-from-ptr: expects (ptr shape dtype)");
        void* ptr = args[0].as_pointer()->ptr();
        if (!ptr) throw LispError("tensor-from-ptr: null pointer");
        auto shape = parse_int_list(args[1], "tensor-from-ptr");
        auto dt = parse_dtype(args[2]);
        return make_tensor(torch::from_blob(ptr, shape, torch::TensorOptions().dtype(dt)).clone());
    });

    def("torch-manual-seed!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("torch-manual-seed!: expects 1 integer seed");
        torch::manual_seed(static_cast<uint64_t>(args[0].as_int()));
        return Val::make_void();
    });

    // ==================== 2. Metadata & Conversion ====================
    def_method("tensor-shape", "shape", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-shape: expects 1 tensor");
        return int_list_to_val(expect_tensor("tensor-shape", args[0]).sizes());
    });
    def_method("tensor-size", "size", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() == 1) return int_list_to_val(expect_tensor("tensor-size", args[0]).sizes());
        if (args.size() == 2) return Val::make_int(expect_tensor("tensor-size", args[0]).size(args[1].as_int()));
        throw LispError("tensor-size: expects (t [dim])");
    });
    def_method("tensor-ndim", "ndim", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-ndim: expects 1 tensor");
        return Val::make_int(expect_tensor("tensor-ndim", args[0]).dim());
    });
    def_method("tensor-numel", "numel", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-numel: expects 1 tensor");
        return Val::make_int(expect_tensor("tensor-numel", args[0]).numel());
    });
    def_method("tensor-dtype", "dtype", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-dtype: expects 1 tensor");
        return make_symbol(dtype_to_name(expect_tensor("tensor-dtype", args[0]).scalar_type()));
    });
    def_method("tensor-device", "device", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-device: expects 1 tensor");
        return make_symbol(expect_tensor("tensor-device", args[0]).device().str());
    });
    def_method("tensor-strides", "strides", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-strides: expects 1 tensor");
        return int_list_to_val(expect_tensor("tensor-strides", args[0]).strides());
    });
    def_method("tensor-contiguous?", "contiguous?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-contiguous?: expects 1 tensor");
        return Val::make_bool(expect_tensor("tensor-contiguous?", args[0]).is_contiguous());
    });
    def_method("tensor-requires-grad?", "requires-grad?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-requires-grad?: expects 1 tensor");
        return Val::make_bool(expect_tensor("tensor-requires-grad?", args[0]).requires_grad());
    });
    def_method("tensor-is-leaf?", "is-leaf?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-is-leaf?: expects 1 tensor");
        return Val::make_bool(expect_tensor("tensor-is-leaf?", args[0]).is_leaf());
    });
    def_method("tensor-item", "item", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-item: expects 1 tensor");
        return scalar_tensor_to_val(expect_tensor("tensor-item", args[0]));
    });
    def_method("tensor->list", "->list", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor->list: expects 1 tensor");
        return tensor_to_nested_list(expect_tensor("tensor->list", args[0]));
    });
    def_method("tensor-clone", "clone", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-clone: expects 1 tensor");
        return make_tensor(expect_tensor("tensor-clone", args[0]).clone());
    });
    def_method("tensor-detach", "detach", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-detach: expects 1 tensor");
        return make_tensor(expect_tensor("tensor-detach", args[0]).detach());
    });
    def_method("tensor-contiguous", "contiguous", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-contiguous: expects 1 tensor");
        return make_tensor(expect_tensor("tensor-contiguous", args[0]).contiguous());
    });
    def_method("tensor-to", "to", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) {
            throw LispError("tensor-to: expects (t dtype-or-device [dtype])");
        }
        torch::Tensor t = expect_tensor("tensor-to", args[0]);
        for (size_t i = 1; i < args.size(); ++i) {
            std::string s = sym_or_str(args[i], "tensor-to");
            if (s.rfind("cpu", 0) == 0 || s.rfind("cuda", 0) == 0 || s.rfind("xpu", 0) == 0 ||
                s.rfind("mps", 0) == 0 || s.rfind("meta", 0) == 0) {
                torch::Device target_dev(s);
#if defined(LITORCH_WITH_CUDA) && LITORCH_WITH_CUDA
                if (g_cuda_graph_cpu_consts && t.is_cpu() && target_dev.is_cuda()) {
                    const c10::TensorImpl* key = t.unsafeGetTensorImpl();
                    auto it = g_cuda_graph_cpu_consts->find(key);
                    if (it != g_cuda_graph_cpu_consts->end() &&
                        it->second.device().type() == target_dev.type() &&
                        (!target_dev.has_index() || it->second.device().index() == target_dev.index())) {
                        t = it->second;
                    } else {
                        t = t.to(target_dev);
                        (*g_cuda_graph_cpu_consts)[key] = t;
                    }
                    continue;
                }
#endif
                t = t.to(target_dev);
            } else {
                t = t.to(parse_dtype(args[i]));
            }
        }
        return make_tensor(std::move(t));
    });
    def_method("tensor-data-ptr", "data-ptr", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-data-ptr: expects 1 tensor");
        const auto& t = expect_tensor("tensor-data-ptr", args[0]);
        if (!t.is_contiguous()) {
            throw LispError("tensor-data-ptr: tensor must be contiguous (call tensor-contiguous first)");
        }
        return Val::adopt(new PointerObj(t.data_ptr(), "tensor*"));
    });

    // ==================== 3. Indexing & Slicing ====================
    def_method("tensor-ref", "ref", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2) throw LispError("tensor-ref: expects (t idx1 [idx2 ...])");
        torch::Tensor t = expect_tensor("tensor-ref", args[0]);
        for (size_t i = 1; i < args.size(); ++i) {
            t = t.select(0, args[i].as_int());
        }
        return make_tensor(std::move(t));
    });
    def_method("tensor-set!", "set!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 3) throw LispError("tensor-set!: expects (t idx1 [idx2 ...] val)");
        torch::Tensor t = expect_tensor("tensor-set!", args[0]);
        for (size_t i = 1; i + 1 < args.size(); ++i) {
            t = t.select(0, args[i].as_int());
        }
        const Val& rhs = args.back();
        if (rhs.is_tensor()) {
            t.copy_(rhs.as_tensor()->tensor());
        } else {
            t.fill_(rhs.as_number());
        }
        return Val::make_void();
    });
    def_method("tensor-slice", "slice", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 4 || args.size() > 5) {
            throw LispError("tensor-slice: expects (t dim start end [step])");
        }
        const auto& t = expect_tensor("tensor-slice", args[0]);
        int64_t dim = args[1].as_int();
        c10::optional<int64_t> start = args[2].is_nil() || (args[2].is_bool() && !args[2].as_bool())
                                           ? c10::nullopt
                                           : c10::optional<int64_t>(args[2].as_int());
        c10::optional<int64_t> end = args[3].is_nil() || (args[3].is_bool() && !args[3].as_bool())
                                         ? c10::nullopt
                                         : c10::optional<int64_t>(args[3].as_int());
        int64_t step = (args.size() == 5) ? args[4].as_int() : 1;
        return make_tensor(t.slice(dim, start, end, step));
    });
    def_method("tensor-select", "select", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("tensor-select: expects (t dim index)");
        return make_tensor(expect_tensor("tensor-select", args[0]).select(args[1].as_int(), args[2].as_int()));
    });
    def_method("tensor-narrow", "narrow", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 4) throw LispError("tensor-narrow: expects (t dim start length)");
        return make_tensor(expect_tensor("tensor-narrow", args[0]).narrow(
            args[1].as_int(), args[2].as_int(), args[3].as_int()));
    });
    def_method("tensor-index-select", "index-select", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("tensor-index-select: expects (t dim index-tensor)");
        return make_tensor(expect_tensor("tensor-index-select", args[0]).index_select(
            args[1].as_int(), expect_tensor("tensor-index-select", args[2])));
    });
    def_method("tensor-gather", "gather", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("tensor-gather: expects (t dim index-tensor)");
        return make_tensor(expect_tensor("tensor-gather", args[0]).gather(
            args[1].as_int(), expect_tensor("tensor-gather", args[2])));
    });
    def_method("tensor-masked-select", "masked-select", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-masked-select: expects (t mask)");
        return make_tensor(expect_tensor("tensor-masked-select", args[0]).masked_select(
            expect_tensor("tensor-masked-select", args[1])));
    });
    def_method("tensor-masked-fill", "masked-fill", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("tensor-masked-fill: expects (t mask val)");
        return make_tensor(expect_tensor("tensor-masked-fill", args[0]).masked_fill(
            expect_tensor("tensor-masked-fill", args[1]), args[2].as_number()));
    });
    def("tensor-where", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("tensor-where: expects (cond x y)");
        const auto& cond = expect_tensor("tensor-where", args[0]);
        const auto& x = expect_tensor("tensor-where", args[1]);
        torch::Tensor y = as_tensor_or_scalar(args[2], x);
        return make_tensor(torch::where(cond, x, y));
    });
    def_method("tensor-nonzero", "nonzero", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-nonzero: expects 1 tensor");
        return make_tensor(expect_tensor("tensor-nonzero", args[0]).nonzero());
    });

    // ==================== 4. Shape Manipulation ====================
    def_method("tensor-reshape", "reshape", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-reshape: expects (t shape)");
        return make_tensor(expect_tensor("tensor-reshape", args[0]).reshape(parse_int_list(args[1], "tensor-reshape")));
    });
    def_method("tensor-view", "view", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-view: expects (t shape)");
        return make_tensor(expect_tensor("tensor-view", args[0]).view(parse_int_list(args[1], "tensor-view")));
    });
    def_method("tensor-transpose", "transpose", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("tensor-transpose: expects (t dim0 dim1)");
        return make_tensor(expect_tensor("tensor-transpose", args[0]).transpose(args[1].as_int(), args[2].as_int()));
    });
    def_method("tensor-t", "t", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-t: expects 1 2D tensor");
        return make_tensor(expect_tensor("tensor-t", args[0]).t());
    });
    def_method("tensor-permute", "permute", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-permute: expects (t dims)");
        return make_tensor(expect_tensor("tensor-permute", args[0]).permute(parse_int_list(args[1], "tensor-permute")));
    });
    def_method("tensor-squeeze", "squeeze", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() == 1) return make_tensor(expect_tensor("tensor-squeeze", args[0]).squeeze());
        if (args.size() == 2) return make_tensor(expect_tensor("tensor-squeeze", args[0]).squeeze(args[1].as_int()));
        throw LispError("tensor-squeeze: expects (t [dim])");
    });
    def_method("tensor-unsqueeze", "unsqueeze", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-unsqueeze: expects (t dim)");
        return make_tensor(expect_tensor("tensor-unsqueeze", args[0]).unsqueeze(args[1].as_int()));
    });
    def_method("tensor-flatten", "flatten", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 3) throw LispError("tensor-flatten: expects (t [start-dim] [end-dim])");
        int64_t start = (args.size() >= 2) ? args[1].as_int() : 0;
        int64_t end = (args.size() == 3) ? args[2].as_int() : -1;
        return make_tensor(expect_tensor("tensor-flatten", args[0]).flatten(start, end));
    });
    def_method("tensor-expand", "expand", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-expand: expects (t shape)");
        return make_tensor(expect_tensor("tensor-expand", args[0]).expand(parse_int_list(args[1], "tensor-expand")));
    });
    def_method("tensor-repeat", "repeat", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-repeat: expects (t repeats)");
        return make_tensor(expect_tensor("tensor-repeat", args[0]).repeat(parse_int_list(args[1], "tensor-repeat")));
    });
    def("tensor-cat", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 1 || args.size() > 2) throw LispError("tensor-cat: expects (tensor-list [dim])");
        auto vals = list_to_vec(args[0], "tensor-cat");
        std::vector<torch::Tensor> ts;
        ts.reserve(vals.size());
        for (const auto& v : vals) ts.push_back(expect_tensor("tensor-cat", v));
        int64_t dim = (args.size() == 2) ? args[1].as_int() : 0;
        return make_tensor(torch::cat(ts, dim));
    });
    def("tensor-stack", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 1 || args.size() > 2) throw LispError("tensor-stack: expects (tensor-list [dim])");
        auto vals = list_to_vec(args[0], "tensor-stack");
        std::vector<torch::Tensor> ts;
        ts.reserve(vals.size());
        for (const auto& v : vals) ts.push_back(expect_tensor("tensor-stack", v));
        int64_t dim = (args.size() == 2) ? args[1].as_int() : 0;
        return make_tensor(torch::stack(ts, dim));
    });
    def_method("tensor-split", "split", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) throw LispError("tensor-split: expects (t split-size [dim])");
        int64_t dim = (args.size() == 3) ? args[2].as_int() : 0;
        auto parts = expect_tensor("tensor-split", args[0]).split(args[1].as_int(), dim);
        std::vector<Val> out;
        for (auto& p : parts) out.push_back(make_tensor(std::move(p)));
        return vec_to_list(out);
    });
    def_method("tensor-chunk", "chunk", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) throw LispError("tensor-chunk: expects (t chunks [dim])");
        int64_t dim = (args.size() == 3) ? args[2].as_int() : 0;
        auto parts = expect_tensor("tensor-chunk", args[0]).chunk(args[1].as_int(), dim);
        std::vector<Val> out;
        for (auto& p : parts) out.push_back(make_tensor(std::move(p)));
        return vec_to_list(out);
    });
    def_method("tensor-flip", "flip", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-flip: expects (t dims)");
        return make_tensor(expect_tensor("tensor-flip", args[0]).flip(parse_int_list(args[1], "tensor-flip")));
    });
    def_method("tensor-roll", "roll", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) throw LispError("tensor-roll: expects (t shifts [dims])");
        auto shifts = parse_int_list(args[1], "tensor-roll");
        if (args.size() == 2) return make_tensor(expect_tensor("tensor-roll", args[0]).roll(shifts));
        auto dims = parse_int_list(args[2], "tensor-roll");
        return make_tensor(expect_tensor("tensor-roll", args[0]).roll(shifts, dims));
    });
    def_method("tensor-unfold", "unfold", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 4) throw LispError("tensor-unfold: expects (t dim size step)");
        return make_tensor(expect_tensor("tensor-unfold", args[0])
                               .unfold(args[1].as_int(), args[2].as_int(), args[3].as_int()));
    });

    // ==================== 5. Elementwise Math & In-Place Ops ====================
    def_method("tensor-add", "add", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-add: expects 2 args");
        const auto& a = expect_tensor("tensor-add", args[0]);
        if (args[1].is_tensor()) return make_tensor(torch::add(a, args[1].as_tensor()->tensor()));
        return make_tensor(torch::add(a, args[1].as_number()));
    });
    def_method("tensor-sub", "sub", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-sub: expects 2 args");
        const auto& a = expect_tensor("tensor-sub", args[0]);
        if (args[1].is_tensor()) return make_tensor(torch::sub(a, args[1].as_tensor()->tensor()));
        return make_tensor(torch::sub(a, args[1].as_number()));
    });
    def_method("tensor-mul", "mul", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-mul: expects 2 args");
        const auto& a = expect_tensor("tensor-mul", args[0]);
        if (args[1].is_tensor()) return make_tensor(torch::mul(a, args[1].as_tensor()->tensor()));
        return make_tensor(torch::mul(a, args[1].as_number()));
    });
    def_method("tensor-div", "div", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-div: expects 2 args");
        const auto& a = expect_tensor("tensor-div", args[0]);
        if (args[1].is_tensor()) return make_tensor(torch::div(a, args[1].as_tensor()->tensor()));
        return make_tensor(torch::div(a, args[1].as_number()));
    });
    def_method("tensor-floor-div", "floor-div", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-floor-div: expects 2 args");
        const auto& a = expect_tensor("tensor-floor-div", args[0]);
        return make_tensor(torch::div(a, as_tensor_or_scalar(args[1], a), "floor"));
    });
    def_method("tensor-remainder", "remainder", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-remainder: expects 2 args");
        const auto& a = expect_tensor("tensor-remainder", args[0]);
        if (args[1].is_tensor()) return make_tensor(torch::remainder(a, args[1].as_tensor()->tensor()));
        return make_tensor(torch::remainder(a, args[1].as_number()));
    });
    def_method("tensor-pow", "pow", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-pow: expects 2 args");
        const auto& a = expect_tensor("tensor-pow", args[0]);
        if (args[1].is_tensor()) return make_tensor(torch::pow(a, args[1].as_tensor()->tensor()));
        return make_tensor(torch::pow(a, args[1].as_number()));
    });
    def_method("tensor-clamp", "clamp", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 3) throw LispError("tensor-clamp: expects (t min max)");
        const auto& t = expect_tensor("tensor-clamp", args[0]);
        c10::optional<at::Scalar> lo = args[1].is_number() ? c10::optional<at::Scalar>(args[1].as_number()) : c10::nullopt;
        c10::optional<at::Scalar> hi = args[2].is_number() ? c10::optional<at::Scalar>(args[2].as_number()) : c10::nullopt;
        return make_tensor(torch::clamp(t, lo, hi));
    });

    // In-place operations
    def_method("tensor-add!", "add!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-add!: expects 2 args");
        auto& a = args[0].as_tensor()->tensor_mut();
        if (args[1].is_tensor()) a.add_(args[1].as_tensor()->tensor());
        else a.add_(args[1].as_number());
        return args[0];
    });
    def_method("tensor-sub!", "sub!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-sub!: expects 2 args");
        auto& a = args[0].as_tensor()->tensor_mut();
        if (args[1].is_tensor()) a.sub_(args[1].as_tensor()->tensor());
        else a.sub_(args[1].as_number());
        return args[0];
    });
    def_method("tensor-mul!", "mul!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-mul!: expects 2 args");
        auto& a = args[0].as_tensor()->tensor_mut();
        if (args[1].is_tensor()) a.mul_(args[1].as_tensor()->tensor());
        else a.mul_(args[1].as_number());
        return args[0];
    });
    def_method("tensor-div!", "div!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-div!: expects 2 args");
        auto& a = args[0].as_tensor()->tensor_mut();
        if (args[1].is_tensor()) a.div_(args[1].as_tensor()->tensor());
        else a.div_(args[1].as_number());
        return args[0];
    });
    def_method("tensor-zero!", "zero!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-zero!: expects 1 tensor");
        args[0].as_tensor()->tensor_mut().zero_();
        return args[0];
    });
    def_method("tensor-fill!", "fill!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-fill!: expects (t val)");
        args[0].as_tensor()->tensor_mut().fill_(args[1].as_number());
        return args[0];
    });
    def_method("tensor-copy!", "copy!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-copy!: expects (dst src)");
        args[0].as_tensor()->tensor_mut().copy_(expect_tensor("tensor-copy!", args[1]));
        return args[0];
    });

    // Unary math helpers
    #define DEF_UNARY(FN_NAME, METHOD_NAME, EXPR) \
        def_method(FN_NAME, METHOD_NAME, [](const std::vector<Val>& args, EnvObj*) -> Val { \
            if (args.size() != 1) throw LispError(std::string(FN_NAME) + ": expects 1 tensor"); \
            const auto& t = expect_tensor(FN_NAME, args[0]); \
            return make_tensor(EXPR); \
        })

    DEF_UNARY("tensor-neg", "neg", torch::neg(t));
    DEF_UNARY("tensor-abs", "abs", torch::abs(t));
    DEF_UNARY("tensor-reciprocal", "reciprocal", torch::reciprocal(t));
    DEF_UNARY("tensor-exp", "exp", torch::exp(t));
    DEF_UNARY("tensor-expm1", "expm1", torch::expm1(t));
    DEF_UNARY("tensor-log", "log", torch::log(t));
    DEF_UNARY("tensor-log2", "log2", torch::log2(t));
    DEF_UNARY("tensor-log10", "log10", torch::log10(t));
    DEF_UNARY("tensor-log1p", "log1p", torch::log1p(t));
    DEF_UNARY("tensor-sqrt", "sqrt", torch::sqrt(t));
    DEF_UNARY("tensor-rsqrt", "rsqrt", torch::rsqrt(t));
    DEF_UNARY("tensor-sin", "sin", torch::sin(t));
    DEF_UNARY("tensor-cos", "cos", torch::cos(t));
    DEF_UNARY("tensor-tan", "tan", torch::tan(t));
    DEF_UNARY("tensor-asin", "asin", torch::asin(t));
    DEF_UNARY("tensor-acos", "acos", torch::acos(t));
    DEF_UNARY("tensor-atan", "atan", torch::atan(t));
    DEF_UNARY("tensor-sinh", "sinh", torch::sinh(t));
    DEF_UNARY("tensor-cosh", "cosh", torch::cosh(t));
    DEF_UNARY("tensor-tanh", "tanh", torch::tanh(t));
    DEF_UNARY("tensor-sigmoid", "sigmoid", torch::sigmoid(t));
    DEF_UNARY("tensor-floor", "floor", torch::floor(t));
    DEF_UNARY("tensor-ceil", "ceil", torch::ceil(t));
    DEF_UNARY("tensor-round", "round", torch::round(t));
    DEF_UNARY("tensor-trunc", "trunc", torch::trunc(t));
    DEF_UNARY("tensor-sign", "sign", torch::sign(t));
    DEF_UNARY("tensor-erf", "erf", torch::erf(t));
    DEF_UNARY("tensor-lgamma", "lgamma", torch::lgamma(t));
    DEF_UNARY("tensor-isnan", "isnan", torch::isnan(t));
    DEF_UNARY("tensor-isinf", "isinf", torch::isinf(t));
    DEF_UNARY("tensor-logical-not", "logical-not", torch::logical_not(t));
    #undef DEF_UNARY

    def("tensor-atan2", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-atan2: expects 2 tensors");
        return make_tensor(torch::atan2(expect_tensor("tensor-atan2", args[0]),
                                        expect_tensor("tensor-atan2", args[1])));
    });

    // ==================== 6. Comparisons & Logic ====================
    #define DEF_CMP(FN_NAME, METHOD_NAME, TORCH_FN) \
        def_method(FN_NAME, METHOD_NAME, [](const std::vector<Val>& args, EnvObj*) -> Val { \
            if (args.size() != 2) throw LispError(std::string(FN_NAME) + ": expects 2 args"); \
            const auto& a = expect_tensor(FN_NAME, args[0]); \
            if (args[1].is_tensor()) return make_tensor(TORCH_FN(a, args[1].as_tensor()->tensor())); \
            return make_tensor(TORCH_FN(a, args[1].as_number())); \
        })

    DEF_CMP("tensor-eq", "eq", torch::eq);
    DEF_CMP("tensor-ne", "ne", torch::ne);
    DEF_CMP("tensor-lt", "lt", torch::lt);
    DEF_CMP("tensor-le", "le", torch::le);
    DEF_CMP("tensor-gt", "gt", torch::gt);
    DEF_CMP("tensor-ge", "ge", torch::ge);
    #undef DEF_CMP

    def_method("tensor-allclose?", "allclose?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) throw LispError("tensor-allclose?: expects (a b [rtol] [atol])");
        double rtol = (args.size() >= 3) ? args[2].as_number() : 1e-5;
        double atol = (args.size() == 4) ? args[3].as_number() : 1e-8;
        return Val::make_bool(torch::allclose(
            expect_tensor("tensor-allclose?", args[0]),
            expect_tensor("tensor-allclose?", args[1]), rtol, atol));
    });
    def_method("tensor-equal?", "equal?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-equal?: expects 2 tensors");
        return Val::make_bool(torch::equal(expect_tensor("tensor-equal?", args[0]),
                                           expect_tensor("tensor-equal?", args[1])));
    });
    def("tensor-logical-and", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-logical-and: expects 2 tensors");
        return make_tensor(torch::logical_and(expect_tensor("tensor-logical-and", args[0]),
                                              expect_tensor("tensor-logical-and", args[1])));
    });
    def("tensor-logical-or", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-logical-or: expects 2 tensors");
        return make_tensor(torch::logical_or(expect_tensor("tensor-logical-or", args[0]),
                                             expect_tensor("tensor-logical-or", args[1])));
    });
    def("tensor-maximum", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-maximum: expects 2 tensors");
        return make_tensor(torch::maximum(expect_tensor("tensor-maximum", args[0]),
                                          expect_tensor("tensor-maximum", args[1])));
    });
    def("tensor-minimum", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-minimum: expects 2 tensors");
        return make_tensor(torch::minimum(expect_tensor("tensor-minimum", args[0]),
                                          expect_tensor("tensor-minimum", args[1])));
    });

    // ==================== 7. Reductions & Sorting ====================
    def_method("tensor-sum", "sum", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return run_reduction("tensor-sum", args,
                             [](const torch::Tensor& t) { return t.sum(); },
                             [](const torch::Tensor& t, int64_t d, bool kd) { return t.sum(d, kd); });
    });
    def_method("tensor-mean", "mean", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return run_reduction("tensor-mean", args,
                             [](const torch::Tensor& t) { return t.mean(); },
                             [](const torch::Tensor& t, int64_t d, bool kd) { return t.mean(d, kd); });
    });
    def_method("tensor-prod", "prod", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return run_reduction("tensor-prod", args,
                             [](const torch::Tensor& t) { return t.prod(); },
                             [](const torch::Tensor& t, int64_t d, bool kd) { return t.prod(d, kd); });
    });
    def_method("tensor-std", "std", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return run_reduction("tensor-std", args,
                             [](const torch::Tensor& t) { return t.std(); },
                             [](const torch::Tensor& t, int64_t d, bool kd) { return t.std(d, true, kd); });
    });
    def_method("tensor-var", "var", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return run_reduction("tensor-var", args,
                             [](const torch::Tensor& t) { return t.var(); },
                             [](const torch::Tensor& t, int64_t d, bool kd) { return t.var(d, true, kd); });
    });
    def_method("tensor-min", "min", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() == 1) return make_tensor(expect_tensor("tensor-min", args[0]).min());
        if (args.size() == 2 || args.size() == 3) {
            bool kd = (args.size() == 3) ? args[2].is_truthy() : false;
            auto tup = expect_tensor("tensor-min", args[0]).min(args[1].as_int(), kd);
            return vec_to_list({make_tensor(std::get<0>(tup)), make_tensor(std::get<1>(tup))});
        }
        throw LispError("tensor-min: expects (t [dim] [keepdim])");
    });
    def_method("tensor-max", "max", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() == 1) return make_tensor(expect_tensor("tensor-max", args[0]).max());
        if (args.size() == 2 || args.size() == 3) {
            bool kd = (args.size() == 3) ? args[2].is_truthy() : false;
            auto tup = expect_tensor("tensor-max", args[0]).max(args[1].as_int(), kd);
            return vec_to_list({make_tensor(std::get<0>(tup)), make_tensor(std::get<1>(tup))});
        }
        throw LispError("tensor-max: expects (t [dim] [keepdim])");
    });
    def_method("tensor-argmin", "argmin", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return run_reduction("tensor-argmin", args,
                             [](const torch::Tensor& t) { return t.argmin(); },
                             [](const torch::Tensor& t, int64_t d, bool kd) { return t.argmin(d, kd); });
    });
    def_method("tensor-argmax", "argmax", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return run_reduction("tensor-argmax", args,
                             [](const torch::Tensor& t) { return t.argmax(); },
                             [](const torch::Tensor& t, int64_t d, bool kd) { return t.argmax(d, kd); });
    });
    def_method("tensor-cumsum", "cumsum", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-cumsum: expects (t dim)");
        return make_tensor(expect_tensor("tensor-cumsum", args[0]).cumsum(args[1].as_int()));
    });
    def_method("tensor-cumprod", "cumprod", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-cumprod: expects (t dim)");
        return make_tensor(expect_tensor("tensor-cumprod", args[0]).cumprod(args[1].as_int()));
    });
    def_method("tensor-all", "all", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return run_reduction("tensor-all", args,
                             [](const torch::Tensor& t) { return t.all(); },
                             [](const torch::Tensor& t, int64_t d, bool kd) { return t.all(d, kd); });
    });
    def_method("tensor-any", "any", [](const std::vector<Val>& args, EnvObj*) -> Val {
        return run_reduction("tensor-any", args,
                             [](const torch::Tensor& t) { return t.any(); },
                             [](const torch::Tensor& t, int64_t d, bool kd) { return t.any(d, kd); });
    });
    def_method("tensor-norm", "norm", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 4) throw LispError("tensor-norm: expects (t [p] [dim] [keepdim])");
        const auto& t = expect_tensor("tensor-norm", args[0]);
        if (args.size() == 1) return make_tensor(torch::norm(t));
        double p = args[1].as_number();
        if (args.size() == 2) return make_tensor(torch::norm(t, p));
        int64_t dim = args[2].as_int();
        bool kd = (args.size() == 4) ? args[3].is_truthy() : false;
        return make_tensor(torch::norm(t, p, dim, kd));
    });
    def_method("tensor-topk", "topk", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) throw LispError("tensor-topk: expects (t k [dim] [largest?])");
        int64_t k = args[1].as_int();
        int64_t dim = (args.size() >= 3) ? args[2].as_int() : -1;
        bool largest = (args.size() == 4) ? args[3].is_truthy() : true;
        auto tup = expect_tensor("tensor-topk", args[0]).topk(k, dim, largest);
        return vec_to_list({make_tensor(std::get<0>(tup)), make_tensor(std::get<1>(tup))});
    });
    def_method("tensor-sort", "sort", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 3) throw LispError("tensor-sort: expects (t [dim] [descending?])");
        int64_t dim = (args.size() >= 2) ? args[1].as_int() : -1;
        bool desc = (args.size() == 3) ? args[2].is_truthy() : false;
        auto tup = expect_tensor("tensor-sort", args[0]).sort(dim, desc);
        return vec_to_list({make_tensor(std::get<0>(tup)), make_tensor(std::get<1>(tup))});
    });
    def_method("tensor-argsort", "argsort", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 3) throw LispError("tensor-argsort: expects (t [dim] [descending?])");
        int64_t dim = (args.size() >= 2) ? args[1].as_int() : -1;
        bool desc = (args.size() == 3) ? args[2].is_truthy() : false;
        return make_tensor(expect_tensor("tensor-argsort", args[0]).argsort(dim, desc));
    });
    def_method("tensor-unique", "unique", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-unique: expects 1 tensor");
        auto tup = at::_unique(expect_tensor("tensor-unique", args[0]), true, false);
        return make_tensor(std::get<0>(tup));
    });

    // ==================== 8. Linear Algebra ====================
    def_method("tensor-matmul", "matmul", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-matmul: expects 2 tensors");
        return make_tensor(torch::matmul(expect_tensor("tensor-matmul", args[0]),
                                         expect_tensor("tensor-matmul", args[1])));
    });
    def_method("tensor-mm", "mm", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-mm: expects 2 tensors");
        return make_tensor(torch::mm(expect_tensor("tensor-mm", args[0]),
                                     expect_tensor("tensor-mm", args[1])));
    });
    def_method("tensor-bmm", "bmm", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-bmm: expects 2 3D tensors");
        return make_tensor(torch::bmm(expect_tensor("tensor-bmm", args[0]),
                                      expect_tensor("tensor-bmm", args[1])));
    });
    def_method("tensor-mv", "mv", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-mv: expects (mat vec)");
        return make_tensor(torch::mv(expect_tensor("tensor-mv", args[0]),
                                     expect_tensor("tensor-mv", args[1])));
    });
    def_method("tensor-dot", "dot", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-dot: expects 2 1D tensors");
        return make_tensor(torch::dot(expect_tensor("tensor-dot", args[0]),
                                      expect_tensor("tensor-dot", args[1])));
    });
    def("tensor-outer", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-outer: expects 2 1D tensors");
        return make_tensor(torch::outer(expect_tensor("tensor-outer", args[0]),
                                        expect_tensor("tensor-outer", args[1])));
    });
    def("tensor-einsum", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2) throw LispError("tensor-einsum: expects (equation tensor1 ...)");
        std::string eq = args[0].as_string()->value();
        std::vector<torch::Tensor> ts;
        for (size_t i = 1; i < args.size(); ++i) ts.push_back(expect_tensor("tensor-einsum", args[i]));
        return make_tensor(torch::einsum(eq, ts));
    });
    def("tensor-kron", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-kron: expects 2 tensors");
        return make_tensor(torch::kron(expect_tensor("tensor-kron", args[0]),
                                       expect_tensor("tensor-kron", args[1])));
    });
    def_method("tensor-trace", "trace", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-trace: expects 1 2D tensor");
        return make_tensor(torch::trace(expect_tensor("tensor-trace", args[0])));
    });
    def_method("tensor-diag", "diag", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("tensor-diag: expects (t [diagonal])");
        int64_t diag = (args.size() == 2) ? args[1].as_int() : 0;
        return make_tensor(torch::diag(expect_tensor("tensor-diag", args[0]), diag));
    });
    def_method("tensor-tril", "tril", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("tensor-tril: expects (t [diagonal])");
        int64_t diag = (args.size() == 2) ? args[1].as_int() : 0;
        return make_tensor(torch::tril(expect_tensor("tensor-tril", args[0]), diag));
    });
    def_method("tensor-triu", "triu", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("tensor-triu: expects (t [diagonal])");
        int64_t diag = (args.size() == 2) ? args[1].as_int() : 0;
        return make_tensor(torch::triu(expect_tensor("tensor-triu", args[0]), diag));
    });

    def("linalg-inv", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("linalg-inv: expects 1 tensor");
        return make_tensor(torch::linalg_inv(expect_tensor("linalg-inv", args[0])));
    });
    def("linalg-pinv", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("linalg-pinv: expects 1 tensor");
        return make_tensor(torch::linalg_pinv(expect_tensor("linalg-pinv", args[0])));
    });
    def("linalg-det", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("linalg-det: expects 1 tensor");
        return make_tensor(torch::linalg_det(expect_tensor("linalg-det", args[0])));
    });
    def("linalg-slogdet", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("linalg-slogdet: expects 1 tensor");
        auto tup = torch::linalg_slogdet(expect_tensor("linalg-slogdet", args[0]));
        return vec_to_list({make_tensor(std::get<0>(tup)), make_tensor(std::get<1>(tup))});
    });
    def("linalg-solve", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("linalg-solve: expects (A B)");
        return make_tensor(torch::linalg_solve(expect_tensor("linalg-solve", args[0]),
                                               expect_tensor("linalg-solve", args[1])));
    });
    def("linalg-lstsq", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("linalg-lstsq: expects (A B)");
        auto tup = torch::linalg_lstsq(expect_tensor("linalg-lstsq", args[0]),
                                       expect_tensor("linalg-lstsq", args[1]),
                                       c10::nullopt, c10::nullopt);
        return vec_to_list({make_tensor(std::get<0>(tup)),
                            make_tensor(std::get<1>(tup)),
                            make_tensor(std::get<2>(tup)),
                            make_tensor(std::get<3>(tup))});
    });
    def("linalg-cholesky", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("linalg-cholesky: expects 1 tensor");
        return make_tensor(torch::linalg_cholesky(expect_tensor("linalg-cholesky", args[0])));
    });
    def("linalg-qr", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("linalg-qr: expects 1 tensor");
        auto tup = torch::linalg_qr(expect_tensor("linalg-qr", args[0]));
        return vec_to_list({make_tensor(std::get<0>(tup)), make_tensor(std::get<1>(tup))});
    });
    def("linalg-svd", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("linalg-svd: expects (A [full-matrices?])");
        bool full = (args.size() == 2) ? args[1].is_truthy() : true;
        auto tup = torch::linalg_svd(expect_tensor("linalg-svd", args[0]), full);
        return vec_to_list({make_tensor(std::get<0>(tup)),
                            make_tensor(std::get<1>(tup)),
                            make_tensor(std::get<2>(tup))});
    });
    def("linalg-eigh", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("linalg-eigh: expects 1 symmetric tensor");
        auto tup = torch::linalg_eigh(expect_tensor("linalg-eigh", args[0]));
        return vec_to_list({make_tensor(std::get<0>(tup)), make_tensor(std::get<1>(tup))});
    });
    def("linalg-matrix-rank", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("linalg-matrix-rank: expects 1 tensor");
        return make_tensor(torch::linalg_matrix_rank(expect_tensor("linalg-matrix-rank", args[0])));
    });
    def("linalg-norm", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("linalg-norm: expects 1 tensor");
        return make_tensor(torch::linalg_vector_norm(expect_tensor("linalg-norm", args[0])));
    });

    // ==================== 9. FFT ====================
    def("fft-fft", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("fft-fft: expects (t [dim])");
        int64_t dim = (args.size() == 2) ? args[1].as_int() : -1;
        return make_tensor(torch::fft::fft(expect_tensor("fft-fft", args[0]), c10::nullopt, dim));
    });
    def("fft-ifft", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("fft-ifft: expects (t [dim])");
        int64_t dim = (args.size() == 2) ? args[1].as_int() : -1;
        return make_tensor(torch::fft::ifft(expect_tensor("fft-ifft", args[0]), c10::nullopt, dim));
    });
    def("fft-rfft", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("fft-rfft: expects (t [dim])");
        int64_t dim = (args.size() == 2) ? args[1].as_int() : -1;
        return make_tensor(torch::fft::rfft(expect_tensor("fft-rfft", args[0]), c10::nullopt, dim));
    });
    def("fft-irfft", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 3) throw LispError("fft-irfft: expects (t [n] [dim])");
        c10::optional<int64_t> n = (args.size() >= 2 && args[1].is_int())
                                       ? c10::optional<int64_t>(args[1].as_int()) : c10::nullopt;
        int64_t dim = (args.size() == 3) ? args[2].as_int() : -1;
        return make_tensor(torch::fft::irfft(expect_tensor("fft-irfft", args[0]), n, dim));
    });
    def("fft-fft2", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("fft-fft2: expects 1 tensor");
        return make_tensor(torch::fft::fft2(expect_tensor("fft-fft2", args[0])));
    });
    def("fft-ifft2", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("fft-ifft2: expects 1 tensor");
        return make_tensor(torch::fft::ifft2(expect_tensor("fft-ifft2", args[0])));
    });
    def("fft-fftshift", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("fft-fftshift: expects (t [dims])");
        const auto& t = expect_tensor("fft-fftshift", args[0]);
        if (args.size() == 1) return make_tensor(torch::fft::fftshift(t));
        auto dims = parse_int_list(args[1], "fft-fftshift");
        return make_tensor(torch::fft::fftshift(t, dims));
    });
    def("fft-ifftshift", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("fft-ifftshift: expects (t [dims])");
        const auto& t = expect_tensor("fft-ifftshift", args[0]);
        if (args.size() == 1) return make_tensor(torch::fft::ifftshift(t));
        auto dims = parse_int_list(args[1], "fft-ifftshift");
        return make_tensor(torch::fft::ifftshift(t, dims));
    });
    def_method("tensor-real", "real", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-real: expects 1 tensor");
        return make_tensor(torch::real(expect_tensor("tensor-real", args[0])));
    });
    def_method("tensor-imag", "imag", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-imag: expects 1 tensor");
        return make_tensor(torch::imag(expect_tensor("tensor-imag", args[0])));
    });
    def_method("tensor-angle", "angle", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-angle: expects 1 tensor");
        return make_tensor(torch::angle(expect_tensor("tensor-angle", args[0])));
    });
    def_method("tensor-conj", "conj", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-conj: expects 1 tensor");
        return make_tensor(torch::conj(expect_tensor("tensor-conj", args[0])).resolve_conj());
    });
    def("tensor-complex", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-complex: expects (real imag)");
        return make_tensor(torch::complex(expect_tensor("tensor-complex", args[0]),
                                          expect_tensor("tensor-complex", args[1])));
    });
    def("tensor-polar", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-polar: expects (abs angle)");
        return make_tensor(torch::polar(expect_tensor("tensor-polar", args[0]),
                                        expect_tensor("tensor-polar", args[1])));
    });
    def_method("tensor-histc", "histc", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 4) {
            throw LispError("tensor-histc: expects (t [bins] [min] [max])");
        }
        const auto& t = expect_tensor("tensor-histc", args[0]);
        int64_t bins = (args.size() >= 2) ? args[1].as_int() : 100;
        double lo = (args.size() >= 3) ? args[2].as_number() : 0.0;
        double hi = (args.size() >= 4) ? args[3].as_number() : 0.0;
        return make_tensor(torch::histc(t, bins, lo, hi));
    });

    // ==================== 10. Neural Network Functional Ops ====================
    namespace F = torch::nn::functional;

    def_method("nn-relu", "relu", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("nn-relu: expects 1 tensor");
        return make_tensor(torch::relu(expect_tensor("nn-relu", args[0])));
    });
    def_method("nn-leaky-relu", "leaky-relu", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("nn-leaky-relu: expects (t [negative-slope])");
        double slope = (args.size() == 2) ? args[1].as_number() : 0.01;
        return make_tensor(F::leaky_relu(expect_tensor("nn-leaky-relu", args[0]),
                                         F::LeakyReLUFuncOptions().negative_slope(slope)));
    });
    def_method("nn-gelu", "gelu", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("nn-gelu: expects 1 tensor");
        return make_tensor(torch::gelu(expect_tensor("nn-gelu", args[0])));
    });
    def_method("nn-silu", "silu", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("nn-silu: expects 1 tensor");
        return make_tensor(torch::silu(expect_tensor("nn-silu", args[0])));
    });
    def_method("nn-elu", "elu", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 2) throw LispError("nn-elu: expects (t [alpha])");
        double alpha = (args.size() == 2) ? args[1].as_number() : 1.0;
        return make_tensor(torch::elu(expect_tensor("nn-elu", args[0]), alpha));
    });
    def("nn-sigmoid", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("nn-sigmoid: expects 1 tensor");
        return make_tensor(torch::sigmoid(expect_tensor("nn-sigmoid", args[0])));
    });
    def("nn-tanh", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("nn-tanh: expects 1 tensor");
        return make_tensor(torch::tanh(expect_tensor("nn-tanh", args[0])));
    });
    def_method("nn-softmax", "softmax", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-softmax: expects (t dim)");
        return make_tensor(torch::softmax(expect_tensor("nn-softmax", args[0]), args[1].as_int()));
    });
    def_method("nn-log-softmax", "log-softmax", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-log-softmax: expects (t dim)");
        return make_tensor(torch::log_softmax(expect_tensor("nn-log-softmax", args[0]), args[1].as_int()));
    });
    def_method("nn-softplus", "softplus", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("nn-softplus: expects 1 tensor");
        return make_tensor(F::softplus(expect_tensor("nn-softplus", args[0])));
    });

    def("nn-linear", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) throw LispError("nn-linear: expects (input weight [bias])");
        const auto& inp = expect_tensor("nn-linear", args[0]);
        const auto& w = expect_tensor("nn-linear", args[1]);
        if (args.size() == 3 && args[2].is_tensor()) {
            return make_tensor(F::linear(inp, w, args[2].as_tensor()->tensor()));
        }
        return make_tensor(F::linear(inp, w));
    });

    def("nn-conv1d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 7) {
            throw LispError("nn-conv1d: expects (input weight [bias] [stride] [padding] [dilation] [groups])");
        }
        const auto& inp = expect_tensor("nn-conv1d", args[0]);
        const auto& w = expect_tensor("nn-conv1d", args[1]);
        c10::optional<torch::Tensor> bias =
            (args.size() >= 3 && args[2].is_tensor()) ? c10::optional<torch::Tensor>(args[2].as_tensor()->tensor())
                                                      : c10::nullopt;
        int64_t stride = (args.size() >= 4) ? args[3].as_int() : 1;
        int64_t padding = (args.size() >= 5) ? args[4].as_int() : 0;
        int64_t dilation = (args.size() >= 6) ? args[5].as_int() : 1;
        int64_t groups = (args.size() == 7) ? args[6].as_int() : 1;
        return make_tensor(torch::conv1d(inp, w, bias, {stride}, {padding}, {dilation}, groups));
    });

    def("nn-conv2d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 7) {
            throw LispError("nn-conv2d: expects (input weight [bias] [stride] [padding] [dilation] [groups])");
        }
        const auto& inp = expect_tensor("nn-conv2d", args[0]);
        const auto& w = expect_tensor("nn-conv2d", args[1]);
        c10::optional<torch::Tensor> bias =
            (args.size() >= 3 && args[2].is_tensor()) ? c10::optional<torch::Tensor>(args[2].as_tensor()->tensor())
                                                      : c10::nullopt;
        auto stride = (args.size() >= 4) ? parse_int_list(args[3], "nn-conv2d stride") : std::vector<int64_t>{1, 1};
        if (stride.size() == 1) stride.push_back(stride[0]);
        auto padding = (args.size() >= 5) ? parse_int_list(args[4], "nn-conv2d padding") : std::vector<int64_t>{0, 0};
        if (padding.size() == 1) padding.push_back(padding[0]);
        auto dilation = (args.size() >= 6) ? parse_int_list(args[5], "nn-conv2d dilation") : std::vector<int64_t>{1, 1};
        if (dilation.size() == 1) dilation.push_back(dilation[0]);
        int64_t groups = (args.size() == 7) ? args[6].as_int() : 1;
        return make_tensor(torch::conv2d(inp, w, bias, stride, padding, dilation, groups));
    });

    def("nn-conv3d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 7) {
            throw LispError("nn-conv3d: expects (input weight [bias] [stride] [padding] [dilation] [groups])");
        }
        const auto& inp = expect_tensor("nn-conv3d", args[0]);
        const auto& w = expect_tensor("nn-conv3d", args[1]);
        c10::optional<torch::Tensor> bias =
            (args.size() >= 3 && args[2].is_tensor()) ? c10::optional<torch::Tensor>(args[2].as_tensor()->tensor())
                                                      : c10::nullopt;
        auto stride = (args.size() >= 4) ? parse_int_list(args[3], "nn-conv3d stride") : std::vector<int64_t>{1, 1, 1};
        if (stride.size() == 1) stride = {stride[0], stride[0], stride[0]};
        auto padding = (args.size() >= 5) ? parse_int_list(args[4], "nn-conv3d padding") : std::vector<int64_t>{0, 0, 0};
        if (padding.size() == 1) padding = {padding[0], padding[0], padding[0]};
        auto dilation = (args.size() >= 6) ? parse_int_list(args[5], "nn-conv3d dilation") : std::vector<int64_t>{1, 1, 1};
        if (dilation.size() == 1) dilation = {dilation[0], dilation[0], dilation[0]};
        int64_t groups = (args.size() == 7) ? args[6].as_int() : 1;
        return make_tensor(torch::conv3d(inp, w, bias, stride, padding, dilation, groups));
    });

    def("nn-conv-transpose2d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 6) {
            throw LispError("nn-conv-transpose2d: expects (input weight [bias] [stride] [padding] [output-padding])");
        }
        const auto& inp = expect_tensor("nn-conv-transpose2d", args[0]);
        const auto& w = expect_tensor("nn-conv-transpose2d", args[1]);
        c10::optional<torch::Tensor> bias =
            (args.size() >= 3 && args[2].is_tensor()) ? c10::optional<torch::Tensor>(args[2].as_tensor()->tensor())
                                                      : c10::nullopt;
        auto stride = (args.size() >= 4) ? parse_int_list(args[3], "nn-conv-transpose2d stride") : std::vector<int64_t>{1, 1};
        if (stride.size() == 1) stride.push_back(stride[0]);
        auto padding = (args.size() >= 5) ? parse_int_list(args[4], "nn-conv-transpose2d padding") : std::vector<int64_t>{0, 0};
        if (padding.size() == 1) padding.push_back(padding[0]);
        auto out_pad = (args.size() == 6) ? parse_int_list(args[5], "nn-conv-transpose2d output-padding") : std::vector<int64_t>{0, 0};
        if (out_pad.size() == 1) out_pad.push_back(out_pad[0]);
        return make_tensor(torch::conv_transpose2d(inp, w, bias, stride, padding, out_pad));
    });

    def("nn-max-pool1d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("nn-max-pool1d: expects (input kernel-size [stride] [padding])");
        }
        int64_t ks = args[1].as_int();
        int64_t st = (args.size() >= 3) ? args[2].as_int() : ks;
        int64_t pd = (args.size() == 4) ? args[3].as_int() : 0;
        return make_tensor(torch::max_pool1d(expect_tensor("nn-max-pool1d", args[0]), {ks}, {st}, {pd}));
    });

    def("nn-avg-pool1d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("nn-avg-pool1d: expects (input kernel-size [stride] [padding])");
        }
        int64_t ks = args[1].as_int();
        int64_t st = (args.size() >= 3) ? args[2].as_int() : ks;
        int64_t pd = (args.size() == 4) ? args[3].as_int() : 0;
        return make_tensor(torch::avg_pool1d(expect_tensor("nn-avg-pool1d", args[0]), {ks}, {st}, {pd}));
    });

    def("nn-max-pool2d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("nn-max-pool2d: expects (input kernel-size [stride] [padding])");
        }
        auto ks = parse_int_list(args[1], "nn-max-pool2d");
        if (ks.size() == 1) ks.push_back(ks[0]);
        auto stride = (args.size() >= 3) ? parse_int_list(args[2], "nn-max-pool2d") : ks;
        if (stride.size() == 1) stride.push_back(stride[0]);
        auto pad = (args.size() == 4) ? parse_int_list(args[3], "nn-max-pool2d") : std::vector<int64_t>{0, 0};
        if (pad.size() == 1) pad.push_back(pad[0]);
        return make_tensor(torch::max_pool2d(expect_tensor("nn-max-pool2d", args[0]), ks, stride, pad));
    });

    def("nn-max-pool3d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("nn-max-pool3d: expects (input kernel-size [stride] [padding])");
        }
        auto ks = parse_int_list(args[1], "nn-max-pool3d");
        if (ks.size() == 1) ks = {ks[0], ks[0], ks[0]};
        auto stride = (args.size() >= 3) ? parse_int_list(args[2], "nn-max-pool3d") : ks;
        if (stride.size() == 1) stride = {stride[0], stride[0], stride[0]};
        auto pad = (args.size() == 4) ? parse_int_list(args[3], "nn-max-pool3d") : std::vector<int64_t>{0, 0, 0};
        if (pad.size() == 1) pad = {pad[0], pad[0], pad[0]};
        return make_tensor(torch::max_pool3d(expect_tensor("nn-max-pool3d", args[0]), ks, stride, pad));
    });

    def("nn-avg-pool3d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("nn-avg-pool3d: expects (input kernel-size [stride] [padding])");
        }
        auto ks = parse_int_list(args[1], "nn-avg-pool3d");
        if (ks.size() == 1) ks = {ks[0], ks[0], ks[0]};
        auto stride = (args.size() >= 3) ? parse_int_list(args[2], "nn-avg-pool3d") : ks;
        if (stride.size() == 1) stride = {stride[0], stride[0], stride[0]};
        auto pad = (args.size() == 4) ? parse_int_list(args[3], "nn-avg-pool3d") : std::vector<int64_t>{0, 0, 0};
        if (pad.size() == 1) pad = {pad[0], pad[0], pad[0]};
        return make_tensor(torch::avg_pool3d(expect_tensor("nn-avg-pool3d", args[0]), ks, stride, pad));
    });

    def("nn-group-norm", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 5) {
            throw LispError("nn-group-norm: expects (input num-groups [weight] [bias] [eps])");
        }
        const auto& inp = expect_tensor("nn-group-norm", args[0]);
        int64_t ng = args[1].as_int();
        c10::optional<torch::Tensor> w =
            (args.size() >= 3 && args[2].is_tensor()) ? c10::optional<torch::Tensor>(args[2].as_tensor()->tensor()) : c10::nullopt;
        c10::optional<torch::Tensor> b =
            (args.size() >= 4 && args[3].is_tensor()) ? c10::optional<torch::Tensor>(args[3].as_tensor()->tensor()) : c10::nullopt;
        double eps = (args.size() == 5) ? args[4].as_number() : 1e-5;
        return make_tensor(torch::group_norm(inp, ng, w, b, eps));
    });

    def("nn-avg-pool2d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("nn-avg-pool2d: expects (input kernel-size [stride] [padding])");
        }
        auto ks = parse_int_list(args[1], "nn-avg-pool2d");
        if (ks.size() == 1) ks.push_back(ks[0]);
        auto stride = (args.size() >= 3) ? parse_int_list(args[2], "nn-avg-pool2d") : ks;
        if (stride.size() == 1) stride.push_back(stride[0]);
        auto pad = (args.size() == 4) ? parse_int_list(args[3], "nn-avg-pool2d") : std::vector<int64_t>{0, 0};
        if (pad.size() == 1) pad.push_back(pad[0]);
        return make_tensor(torch::avg_pool2d(expect_tensor("nn-avg-pool2d", args[0]), ks, stride, pad));
    });

    def("nn-adaptive-avg-pool2d", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-adaptive-avg-pool2d: expects (input output-size)");
        auto os = parse_int_list(args[1], "nn-adaptive-avg-pool2d");
        if (os.size() == 1) os.push_back(os[0]);
        return make_tensor(torch::adaptive_avg_pool2d(expect_tensor("nn-adaptive-avg-pool2d", args[0]), os));
    });

    def("nn-layer-norm", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 5) {
            throw LispError("nn-layer-norm: expects (input normalized-shape [weight] [bias] [eps])");
        }
        auto shape = parse_int_list(args[1], "nn-layer-norm");
        c10::optional<torch::Tensor> w =
            (args.size() >= 3 && args[2].is_tensor()) ? c10::optional<torch::Tensor>(args[2].as_tensor()->tensor()) : c10::nullopt;
        c10::optional<torch::Tensor> b =
            (args.size() >= 4 && args[3].is_tensor()) ? c10::optional<torch::Tensor>(args[3].as_tensor()->tensor()) : c10::nullopt;
        double eps = (args.size() == 5) ? args[4].as_number() : 1e-5;
        return make_tensor(torch::layer_norm(expect_tensor("nn-layer-norm", args[0]), shape, w, b, eps));
    });

    def("nn-batch-norm", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 3 || args.size() > 8) {
            throw LispError("nn-batch-norm: expects (input running-mean running-var [weight] [bias] [training?] [momentum] [eps])");
        }
        const auto& inp = expect_tensor("nn-batch-norm", args[0]);
        c10::optional<torch::Tensor> rm = args[1].is_tensor() ? c10::optional<torch::Tensor>(args[1].as_tensor()->tensor()) : c10::nullopt;
        c10::optional<torch::Tensor> rv = args[2].is_tensor() ? c10::optional<torch::Tensor>(args[2].as_tensor()->tensor()) : c10::nullopt;
        c10::optional<torch::Tensor> w = (args.size() >= 4 && args[3].is_tensor()) ? c10::optional<torch::Tensor>(args[3].as_tensor()->tensor()) : c10::nullopt;
        c10::optional<torch::Tensor> b = (args.size() >= 5 && args[4].is_tensor()) ? c10::optional<torch::Tensor>(args[4].as_tensor()->tensor()) : c10::nullopt;
        bool training = (args.size() >= 6) ? args[5].is_truthy() : false;
        double momentum = (args.size() >= 7) ? args[6].as_number() : 0.1;
        double eps = (args.size() == 8) ? args[7].as_number() : 1e-5;
        return make_tensor(torch::batch_norm(inp, w, b, rm, rv, training, momentum, eps, true));
    });

    def("nn-dropout", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 3) throw LispError("nn-dropout: expects (input [p] [training?])");
        double p = (args.size() >= 2) ? args[1].as_number() : 0.5;
        bool training = (args.size() == 3) ? args[2].is_truthy() : true;
        return make_tensor(torch::dropout(expect_tensor("nn-dropout", args[0]), p, training));
    });

    def("nn-embedding", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-embedding: expects (indices weight)");
        return make_tensor(torch::embedding(expect_tensor("nn-embedding", args[1]),
                                            expect_tensor("nn-embedding", args[0])));
    });

    def("nn-scaled-dot-product-attention", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 3 || args.size() > 6) {
            throw LispError("nn-scaled-dot-product-attention: expects (q k v [attn-mask] [is-causal?] [dropout-p])");
        }
        c10::optional<torch::Tensor> mask =
            (args.size() >= 4 && args[3].is_tensor()) ? c10::optional<torch::Tensor>(args[3].as_tensor()->tensor()) : c10::nullopt;
        bool causal = (args.size() >= 5) ? args[4].is_truthy() : false;
        double dp = (args.size() == 6) ? args[5].as_number() : 0.0;
        return make_tensor(at::scaled_dot_product_attention(
            expect_tensor("nn-scaled-dot-product-attention", args[0]),
            expect_tensor("nn-scaled-dot-product-attention", args[1]),
            expect_tensor("nn-scaled-dot-product-attention", args[2]),
            mask, dp, causal));
    });

    // Zero-copy fused QKV split + head transpose + SDPA + output merge:
    // Avoids all 4 `.contiguous()` HBM round-trips and 15+ VM->C++ hops per Transformer layer!
    def("nn-qkv-sdpa", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 5) {
            throw LispError("nn-qkv-sdpa: expects (qkv n-head [attn-mask] [is-causal?] [dropout-p])");
        }
        const auto& qkv = expect_tensor("nn-qkv-sdpa", args[0]);
        if (qkv.dim() != 3) {
            throw LispError("nn-qkv-sdpa: qkv must have shape [B, T, 3*C]");
        }
        int64_t B = qkv.size(0);
        int64_t T = qkv.size(1);
        int64_t three_C = qkv.size(2);
        int64_t H = args[1].as_int();
        if (H <= 0 || (three_C % (3 * H)) != 0) {
            throw LispError("nn-qkv-sdpa: 3*C must be divisible by 3*n-head");
        }
        int64_t C = three_C / 3;
        int64_t D = C / H;
        c10::optional<torch::Tensor> mask =
            (args.size() >= 3 && args[2].is_tensor()) ? c10::optional<torch::Tensor>(args[2].as_tensor()->tensor()) : c10::nullopt;
        bool causal = (args.size() >= 4) ? args[3].is_truthy() : true;
        double dp = (args.size() == 5) ? args[4].as_number() : 0.0;

        auto parts = qkv.chunk(3, -1);
        auto q = parts[0].view({B, T, H, D}).transpose(1, 2);
        auto k = parts[1].view({B, T, H, D}).transpose(1, 2);
        auto v = parts[2].view({B, T, H, D}).transpose(1, 2);
        auto y = at::scaled_dot_product_attention(q, k, v, mask, dp, causal);
        return make_tensor(y.transpose(1, 2).reshape({B, T, C}));
    });

    def("nn-mha-sdpa", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 4 || args.size() > 7) {
            throw LispError("nn-mha-sdpa: expects (q-lin k-lin v-lin n-head [attn-mask] [is-causal?] [dropout-p])");
        }
        const auto& ql = expect_tensor("nn-mha-sdpa", args[0]);
        const auto& kl = expect_tensor("nn-mha-sdpa", args[1]);
        const auto& vl = expect_tensor("nn-mha-sdpa", args[2]);
        int64_t H = args[3].as_int();
        int64_t B = ql.size(0);
        int64_t Tq = ql.size(1);
        int64_t Tk = kl.size(1);
        int64_t C = ql.size(2);
        int64_t D = C / H;
        c10::optional<torch::Tensor> mask =
            (args.size() >= 5 && args[4].is_tensor()) ? c10::optional<torch::Tensor>(args[4].as_tensor()->tensor()) : c10::nullopt;
        bool causal = (args.size() >= 6) ? args[5].is_truthy() : false;
        double dp = (args.size() == 7) ? args[6].as_number() : 0.0;

        auto q = ql.reshape({B, Tq, H, D}).transpose(1, 2);
        auto k = kl.reshape({B, Tk, H, D}).transpose(1, 2);
        auto v = vl.reshape({B, Tk, H, D}).transpose(1, 2);
        auto y = at::scaled_dot_product_attention(q, k, v, mask, dp, causal);
        return make_tensor(y.transpose(1, 2).reshape({B, Tq, C}));
    });

    def("nn-pad", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("nn-pad: expects (input pad-list [value | mode [value]])");
        }
        auto pad = parse_int_list(args[1], "nn-pad");
        const auto& x = expect_tensor("nn-pad", args[0]);
        if (args.size() == 2) {
            return make_tensor(torch::constant_pad_nd(x, pad, 0.0));
        }
        if (args[2].is_number()) {
            return make_tensor(torch::constant_pad_nd(x, pad, args[2].as_number()));
        }
        std::string mode = sym_or_str(args[2], "nn-pad mode");
        double val = (args.size() == 4) ? args[3].as_number() : 0.0;
        auto opts = F::PadFuncOptions(pad).value(val);
        if (mode == "constant") opts = opts.mode(torch::kConstant);
        else if (mode == "reflect") opts = opts.mode(torch::kReflect);
        else if (mode == "replicate") opts = opts.mode(torch::kReplicate);
        else if (mode == "circular") opts = opts.mode(torch::kCircular);
        else throw LispError("nn-pad: unknown mode '" + mode + "' (expected constant/reflect/replicate/circular)");
        return make_tensor(F::pad(x, opts));
    });

    def("nn-interpolate", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("nn-interpolate: expects (input size [mode] [align-corners?])");
        }
        const auto& x = expect_tensor("nn-interpolate", args[0]);
        auto sz = parse_int_list(args[1], "nn-interpolate size");
        std::string mode = (args.size() >= 3) ? sym_or_str(args[2], "nn-interpolate mode") : "bilinear";
        auto opts = F::InterpolateFuncOptions().size(sz);
        if (mode == "nearest") {
            opts = opts.mode(torch::kNearest);
        } else if (mode == "area") {
            opts = opts.mode(torch::kArea);
        } else if (mode == "bilinear") {
            bool ac = (args.size() >= 4) ? args[3].is_truthy() : false;
            opts = opts.mode(torch::kBilinear).align_corners(ac);
        } else if (mode == "bicubic") {
            bool ac = (args.size() >= 4) ? args[3].is_truthy() : false;
            opts = opts.mode(torch::kBicubic).align_corners(ac);
        } else {
            throw LispError("nn-interpolate: unknown mode '" + mode + "' (expected nearest/bilinear/bicubic/area)");
        }
        return make_tensor(F::interpolate(x, opts));
    });

    def("nn-affine-grid", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) {
            throw LispError("nn-affine-grid: expects (theta size [align-corners?])");
        }
        const auto& theta = expect_tensor("nn-affine-grid", args[0]);
        auto sz = parse_int_list(args[1], "nn-affine-grid size");
        bool ac = (args.size() >= 3) ? args[2].is_truthy() : false;
        return make_tensor(F::affine_grid(theta, sz, ac));
    });

    def("nn-grid-sample", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 5) {
            throw LispError("nn-grid-sample: expects (input grid [mode] [padding-mode] [align-corners?])");
        }
        const auto& x = expect_tensor("nn-grid-sample", args[0]);
        const auto& grid = expect_tensor("nn-grid-sample", args[1]);
        std::string mode = (args.size() >= 3) ? sym_or_str(args[2], "nn-grid-sample mode") : "bilinear";
        std::string pmode = (args.size() >= 4) ? sym_or_str(args[3], "nn-grid-sample padding-mode") : "zeros";
        bool ac = (args.size() >= 5) ? args[4].is_truthy() : false;
        int64_t mode_i = 0;
        if (mode == "bilinear") mode_i = 0;
        else if (mode == "nearest") mode_i = 1;
        else if (mode == "bicubic") mode_i = 2;
        else throw LispError("nn-grid-sample: unknown mode '" + mode + "' (expected bilinear/nearest/bicubic)");
        int64_t pad_i = 0;
        if (pmode == "zeros") pad_i = 0;
        else if (pmode == "border") pad_i = 1;
        else if (pmode == "reflection") pad_i = 2;
        else throw LispError("nn-grid-sample: unknown padding-mode '" + pmode + "' (expected zeros/border/reflection)");
        return make_tensor(torch::grid_sampler(x, grid, mode_i, pad_i, ac));
    });

    def("nn-unfold", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 5) {
            throw LispError("nn-unfold: expects (input kernel-size [dilation] [padding] [stride])");
        }
        const auto& x = expect_tensor("nn-unfold", args[0]);
        auto to_pair = [](const Val& v, const char* ctx) -> torch::ExpandingArray<2> {
            if (v.is_int()) return {v.as_int(), v.as_int()};
            auto xs = parse_int_list(v, ctx);
            if (xs.size() == 1) return {xs[0], xs[0]};
            if (xs.size() == 2) return {xs[0], xs[1]};
            throw LispError(std::string(ctx) + ": expected int or 2-element list");
        };
        auto opts = F::UnfoldFuncOptions(to_pair(args[1], "nn-unfold kernel"));
        if (args.size() >= 3) opts = opts.dilation(to_pair(args[2], "nn-unfold dilation"));
        if (args.size() >= 4) opts = opts.padding(to_pair(args[3], "nn-unfold padding"));
        if (args.size() >= 5) opts = opts.stride(to_pair(args[4], "nn-unfold stride"));
        return make_tensor(F::unfold(x, opts));
    });

    // Losses
    def("nn-mse-loss", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-mse-loss: expects (input target)");
        return make_tensor(F::mse_loss(expect_tensor("nn-mse-loss", args[0]),
                                       expect_tensor("nn-mse-loss", args[1])));
    });
    def("nn-l1-loss", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-l1-loss: expects (input target)");
        return make_tensor(F::l1_loss(expect_tensor("nn-l1-loss", args[0]),
                                      expect_tensor("nn-l1-loss", args[1])));
    });
    def("nn-smooth-l1-loss", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-smooth-l1-loss: expects (input target)");
        return make_tensor(F::smooth_l1_loss(expect_tensor("nn-smooth-l1-loss", args[0]),
                                             expect_tensor("nn-smooth-l1-loss", args[1])));
    });
    def("nn-cross-entropy", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-cross-entropy: expects (logits target)");
        return make_tensor(F::cross_entropy(expect_tensor("nn-cross-entropy", args[0]),
                                            expect_tensor("nn-cross-entropy", args[1])));
    });
    def("nn-nll-loss", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-nll-loss: expects (log-probs target)");
        return make_tensor(F::nll_loss(expect_tensor("nn-nll-loss", args[0]),
                                       expect_tensor("nn-nll-loss", args[1])));
    });
    def("nn-bce-loss", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-bce-loss: expects (input target)");
        return make_tensor(F::binary_cross_entropy(expect_tensor("nn-bce-loss", args[0]),
                                                   expect_tensor("nn-bce-loss", args[1])));
    });
    def("nn-bce-with-logits-loss", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-bce-with-logits-loss: expects (logits target)");
        return make_tensor(F::binary_cross_entropy_with_logits(
            expect_tensor("nn-bce-with-logits-loss", args[0]),
            expect_tensor("nn-bce-with-logits-loss", args[1])));
    });
    def("nn-kl-div-loss", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("nn-kl-div-loss: expects (input target)");
        return make_tensor(F::kl_div(expect_tensor("nn-kl-div-loss", args[0]),
                                     expect_tensor("nn-kl-div-loss", args[1]),
                                     F::KLDivFuncOptions().reduction(torch::kBatchMean)));
    });
    def("nn-cosine-similarity", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) throw LispError("nn-cosine-similarity: expects (x1 x2 [dim])");
        int64_t dim = (args.size() == 3) ? args[2].as_int() : 1;
        return make_tensor(torch::cosine_similarity(expect_tensor("nn-cosine-similarity", args[0]),
                                                    expect_tensor("nn-cosine-similarity", args[1]), dim));
    });

    // ==================== 11. Autograd ====================
    def_method("tensor-requires-grad!", "requires-grad!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-requires-grad!: expects (t bool)");
        args[0].as_tensor()->tensor_mut().set_requires_grad(args[1].is_truthy());
        return args[0];
    });
    def_method("tensor-backward!", "backward!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || args.size() > 3) {
            throw LispError("tensor-backward!: expects (t [grad-tensor] [retain-graph?])");
        }
        auto& t = args[0].as_tensor()->tensor_mut();
        torch::Tensor grad = (args.size() >= 2 && args[1].is_tensor()) ? args[1].as_tensor()->tensor() : torch::Tensor();
        bool retain = (args.size() == 3) ? args[2].is_truthy() : false;
        t.backward(grad, retain);
        return Val::make_void();
    });
    def_method("tensor-grad", "grad", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-grad: expects 1 tensor");
        const auto& g = expect_tensor("tensor-grad", args[0]).grad();
        if (!g.defined()) return Val::nil();
        return make_tensor(g);
    });
    def_method("tensor-zero-grad!", "zero-grad!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-zero-grad!: expects 1 tensor");
        auto& g = args[0].as_tensor()->tensor_mut().mutable_grad();
        if (g.defined()) g.zero_();
        return Val::make_void();
    });
    def_method("tensor-retain-grad!", "retain-grad!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-retain-grad!: expects 1 tensor");
        args[0].as_tensor()->tensor_mut().retain_grad();
        return args[0];
    });
    def_method("tensor-grad-fn?", "grad-fn?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-grad-fn?: expects 1 tensor");
        return Val::make_bool(expect_tensor("tensor-grad-fn?", args[0]).grad_fn() != nullptr);
    });

    def("with-no-grad", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        if (args.size() != 1) throw LispError("with-no-grad: expects 1 thunk procedure");
        torch::NoGradGuard guard;
        return apply_proc(args[0], {}, call_env);
    });

    def("with-enable-grad", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        if (args.size() != 1) throw LispError("with-enable-grad: expects 1 thunk procedure");
        torch::AutoGradMode guard(true);
        return apply_proc(args[0], {}, call_env);
    });

    def("autograd-grad", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 5) {
            throw LispError("autograd-grad: expects (outputs inputs [grad-outputs] [retain-graph?] [create-graph?])");
        }
        auto to_tvec = [](const Val& v, const char* ctx) -> std::vector<torch::Tensor> {
            if (v.is_tensor()) return {v.as_tensor()->tensor()};
            auto items = list_to_vec(v, ctx);
            std::vector<torch::Tensor> out;
            for (const auto& it : items) out.push_back(expect_tensor(ctx, it));
            return out;
        };
        auto outputs = to_tvec(args[0], "autograd-grad outputs");
        auto inputs = to_tvec(args[1], "autograd-grad inputs");
        std::vector<torch::Tensor> grad_outputs;
        if (args.size() >= 3 && !args[2].is_nil() && !(args[2].is_bool() && !args[2].as_bool())) {
            grad_outputs = to_tvec(args[2], "autograd-grad grad-outputs");
        }
        bool retain = (args.size() >= 4) ? args[3].is_truthy() : false;
        bool create = (args.size() == 5) ? args[4].is_truthy() : false;
        auto grads = torch::autograd::grad(outputs, inputs, grad_outputs, retain, create);
        std::vector<Val> out;
        for (auto& g : grads) out.push_back(g.defined() ? make_tensor(std::move(g)) : Val::nil());
        return vec_to_list(out);
    });

    // Custom PyTorch autograd.Function bridge for Scheme and define-native kernels:
    //   (autograd-function forward-fn backward-fn) -> callable procedure
    //   (autograd-save! ctx t1 t2 ...)             -> saves tensors via PyTorch save_for_backward
    //   (autograd-saved ctx)                       -> returns list of saved tensors in backward
    def("autograd-save!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty() || !args[0].is_dict()) {
            throw LispError("autograd-save!: expects (ctx t1 t2 ...)");
        }
        std::vector<Val> ts;
        ts.reserve(args.size() - 1);
        for (size_t i = 1; i < args.size(); ++i) {
            (void)expect_tensor("autograd-save!", args[i]);
            ts.push_back(args[i]);
        }
        args[0].as_dict()->set_sym("saved-tensors", vec_to_list(ts));
        return Val::make_void();
    });

    def("autograd-saved", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1 || !args[0].is_dict()) {
            throw LispError("autograd-saved: expects (ctx)");
        }
        const auto& m = args[0].as_dict()->map();
        auto it = m.find(make_symbol("saved-tensors"));
        if (it != m.end()) return it->second;
        return Val::nil();
    });

    def("autograd-function", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) {
            throw LispError("autograd-function: expects (forward-fn backward-fn)");
        }
        Val fwd_fn = args[0];
        Val bwd_fn = args[1];

        static std::mutex g_autograd_lisp_mutex;

        struct LispAutogradPayload : public torch::CustomClassHolder {
            Val fwd_fn;
            Val bwd_fn;
            Val ctx_dict;
            std::vector<Val> all_args;
            std::vector<size_t> tensor_arg_indices;
            size_t num_all_args = 0;
            bool multi_output = false;
            bool has_saved_tensors = false;
            Rc<EnvObj> call_env;

            ~LispAutogradPayload() override {
                std::lock_guard<std::mutex> lock(g_autograd_lisp_mutex);
                fwd_fn = Val::nil();
                bwd_fn = Val::nil();
                ctx_dict = Val::nil();
                all_args.clear();
                call_env.reset();
            }
        };

        struct LispAutogradOp : public torch::autograd::Function<LispAutogradOp> {
            static torch::autograd::variable_list forward(
                torch::autograd::AutogradContext* ctx,
                c10::intrusive_ptr<LispAutogradPayload> payload,
                const at::TensorList& /*tensor_inputs*/) {
                std::vector<Val> fwd_args;
                fwd_args.reserve(1 + payload->all_args.size());
                fwd_args.push_back(payload->ctx_dict);
                for (const auto& a : payload->all_args) fwd_args.push_back(a);

                Val res = apply_proc(payload->fwd_fn, fwd_args, payload->call_env.get());
                // Release forward-only refs immediately
                payload->fwd_fn = Val::nil();
                payload->all_args.clear();

                // Transfer any 'saved-tensors list into PyTorch's AutogradContext for version checks
                auto& dmap = payload->ctx_dict.as_dict()->map();
                auto sit = dmap.find(make_symbol("saved-tensors"));
                if (sit != dmap.end()) {
                    auto items = list_to_vec(sit->second, "autograd-function saved-tensors");
                    torch::autograd::variable_list to_save;
                    to_save.reserve(items.size());
                    for (const auto& it : items) {
                        to_save.push_back(expect_tensor("autograd-function saved-tensors", it));
                    }
                    ctx->save_for_backward(std::move(to_save));
                    dmap.erase(sit);
                    payload->has_saved_tensors = true;
                }

                torch::autograd::variable_list outputs;
                if (res.is_tensor()) {
                    payload->multi_output = false;
                    outputs.push_back(res.as_tensor()->tensor());
                } else if (res.is_cons()) {
                    payload->multi_output = true;
                    auto items = list_to_vec(res, "autograd-function forward output");
                    if (items.empty()) {
                        throw LispError("autograd-function: forward must return at least one tensor");
                    }
                    outputs.reserve(items.size());
                    for (const auto& it : items) {
                        outputs.push_back(expect_tensor("autograd-function forward output", it));
                    }
                } else {
                    throw LispError("autograd-function: forward must return a tensor or list of tensors, got " +
                                    res.type_name());
                }

                ctx->saved_data["payload"] = at::IValue::make_capsule(payload);
                return outputs;
            }

            static torch::autograd::variable_list backward(
                torch::autograd::AutogradContext* ctx,
                torch::autograd::variable_list grad_outputs) {
                std::lock_guard<std::mutex> lock(g_autograd_lisp_mutex);
                auto payload = c10::static_intrusive_pointer_cast<LispAutogradPayload>(
                    ctx->saved_data["payload"].toCapsule());

                if (payload->has_saved_tensors) {
                    auto saved_vars = ctx->get_saved_variables();
                    std::vector<Val> sv;
                    sv.reserve(saved_vars.size());
                    for (auto& v : saved_vars) {
                        sv.push_back(v.defined() ? make_tensor(std::move(v)) : Val::make_bool(false));
                    }
                    payload->ctx_dict.as_dict()->set_sym("saved-tensors", vec_to_list(sv));
                }

                std::vector<Val> bwd_args;
                bwd_args.reserve(1 + grad_outputs.size());
                bwd_args.push_back(payload->ctx_dict);
                for (auto& g : grad_outputs) {
                    bwd_args.push_back(g.defined() ? make_tensor(std::move(g)) : Val::make_bool(false));
                }

                Val gres = apply_proc(payload->bwd_fn, bwd_args, payload->call_env.get());

                const size_t K = payload->tensor_arg_indices.size();
                torch::autograd::variable_list out_grads(1 + K);  // index 0 = undefined (payload)

                auto to_opt_tensor = [](const Val& v) -> torch::Tensor {
                    if (v.is_tensor()) return v.as_tensor()->tensor();
                    if (v.is_nil() || (v.is_bool() && !v.as_bool())) return torch::Tensor();
                    throw LispError("autograd-function: backward gradient must be tensor, #f, or (), got " +
                                    v.type_name());
                };

                if (gres.is_tensor() || gres.is_nil() || (gres.is_bool() && !gres.as_bool())) {
                    if (K != 1) {
                        throw LispError("autograd-function: backward returned a single gradient for " +
                                        std::to_string(K) + " tensor inputs (return a list of gradients)");
                    }
                    out_grads[1] = to_opt_tensor(gres);
                } else if (gres.is_cons()) {
                    auto glist = list_to_vec(gres, "autograd-function backward output");
                    if (glist.size() == K) {
                        for (size_t i = 0; i < K; ++i) {
                            out_grads[1 + i] = to_opt_tensor(glist[i]);
                        }
                    } else if (glist.size() == payload->num_all_args) {
                        for (size_t i = 0; i < K; ++i) {
                            out_grads[1 + i] = to_opt_tensor(glist[payload->tensor_arg_indices[i]]);
                        }
                    } else {
                        throw LispError("autograd-function: backward returned " +
                                        std::to_string(glist.size()) + " gradients, expected " +
                                        std::to_string(K) + " (tensor inputs) or " +
                                        std::to_string(payload->num_all_args) + " (all inputs)");
                    }
                } else {
                    throw LispError("autograd-function: backward must return a tensor, #f, or list of gradients, got " +
                                    gres.type_name());
                }

                return out_grads;
            }
        };

        return make_builtin("autograd-fn", torch_wrap("autograd-function",
            [fwd_fn, bwd_fn](const std::vector<Val>& call_args, EnvObj* call_env) -> Val {
                auto payload = c10::make_intrusive<LispAutogradPayload>();
                payload->fwd_fn = fwd_fn;
                payload->bwd_fn = bwd_fn;
                payload->ctx_dict = Val::adopt(new DictObj());
                payload->all_args = call_args;
                payload->num_all_args = call_args.size();
                payload->call_env = Rc<EnvObj>::borrow(call_env);

                std::vector<torch::Tensor> tensor_inputs;
                for (size_t i = 0; i < call_args.size(); ++i) {
                    if (call_args[i].is_tensor()) {
                        payload->tensor_arg_indices.push_back(i);
                        tensor_inputs.push_back(call_args[i].as_tensor()->tensor());
                    }
                }
                if (tensor_inputs.empty()) {
                    throw LispError("autograd-function: call requires at least one tensor argument");
                }

                auto outs = LispAutogradOp::apply(payload, at::TensorList(tensor_inputs));
                if (payload->multi_output) {
                    std::vector<Val> out_vals;
                    out_vals.reserve(outs.size());
                    for (auto& t : outs) out_vals.push_back(make_tensor(std::move(t)));
                    return vec_to_list(out_vals);
                }
                return make_tensor(std::move(outs[0]));
            }));
    });

    // ==================== 12. Optimizers ====================
    def("optim-sgd", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 4) {
            throw LispError("optim-sgd: expects (params-list lr [momentum] [weight-decay])");
        }
        auto pvals = list_to_vec(args[0], "optim-sgd");
        std::vector<torch::Tensor> params;
        for (const auto& pv : pvals) params.push_back(expect_tensor("optim-sgd", pv));
        double lr = args[1].as_number();
        double mom = (args.size() >= 3) ? args[2].as_number() : 0.0;
        double wd = (args.size() == 4) ? args[3].as_number() : 0.0;
        auto opts = torch::optim::SGDOptions(lr);
        if (args.size() >= 3) opts.momentum(mom);
        if (args.size() == 4) opts.weight_decay(wd);
        auto opt = std::make_unique<torch::optim::SGD>(params, opts);
        return Val::adopt(new OptimizerObj("SGD", std::move(opt), std::move(pvals),
                                           lr, 0.9, 0.999, 1e-8, wd, mom));
    });

    def("optim-adam", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 6) {
            throw LispError("optim-adam: expects (params-list lr [beta1] [beta2] [eps] [weight-decay])");
        }
        auto pvals = list_to_vec(args[0], "optim-adam");
        std::vector<torch::Tensor> params;
        for (const auto& pv : pvals) params.push_back(expect_tensor("optim-adam", pv));
        double lr = args[1].as_number();
        auto opts = torch::optim::AdamOptions(lr);
        double b1 = (args.size() >= 3) ? args[2].as_number() : 0.9;
        double b2 = (args.size() >= 4) ? args[3].as_number() : 0.999;
        double eps = (args.size() >= 5) ? args[4].as_number() : 1e-8;
        double wd = (args.size() == 6) ? args[5].as_number() : 0.0;
        opts.betas(std::make_tuple(b1, b2));
        opts.eps(eps);
        opts.weight_decay(wd);
        auto opt = std::make_unique<torch::optim::Adam>(params, opts);
        return Val::adopt(new OptimizerObj("Adam", std::move(opt), std::move(pvals),
                                           lr, b1, b2, eps, wd, 0.0));
    });

    def("optim-adamw", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 6) {
            throw LispError("optim-adamw: expects (params-list lr [beta1] [beta2] [eps] [weight-decay])");
        }
        auto pvals = list_to_vec(args[0], "optim-adamw");
        std::vector<torch::Tensor> params;
        for (const auto& pv : pvals) params.push_back(expect_tensor("optim-adamw", pv));
        double lr = args[1].as_number();
        auto opts = torch::optim::AdamWOptions(lr);
        double b1 = (args.size() >= 3) ? args[2].as_number() : 0.9;
        double b2 = (args.size() >= 4) ? args[3].as_number() : 0.999;
        double eps = (args.size() >= 5) ? args[4].as_number() : 1e-8;
        double wd = (args.size() == 6) ? args[5].as_number() : 0.0;
        opts.betas(std::make_tuple(b1, b2));
        opts.eps(eps);
        opts.weight_decay(wd);
        auto opt = std::make_unique<torch::optim::AdamW>(params, opts);
        return Val::adopt(new OptimizerObj("AdamW", std::move(opt), std::move(pvals),
                                           lr, b1, b2, eps, wd, 0.0));
    });

    def("optim-step!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("optim-step!: expects 1 optimizer");
        optim_step_impl(args[0].as_optimizer());
        return Val::make_void();
    });
    def("optim-zero-grad!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("optim-zero-grad!: expects 1 optimizer");
        optim_zero_grad_impl(args[0].as_optimizer());
        return Val::make_void();
    });

    // Fast multi-tensor global L2 gradient norm clipping:
    //   (torch-clip-grad-norm! params-list max-norm [sync-return?=#t])
    // When `sync-return?` is #f (e.g. inside CUDA Graph capture), performs 0 host-GPU syncs!
    def("torch-clip-grad-norm!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 2 || args.size() > 3) {
            throw LispError("torch-clip-grad-norm!: expects (params-list max-norm [sync-return?])");
        }
        auto pvals = list_to_vec(args[0], "torch-clip-grad-norm!");
        double max_norm = args[1].as_number();
        bool sync_ret = (args.size() == 3) ? args[2].is_truthy() : true;
        torch::NoGradGuard ng;
        std::vector<torch::Tensor> grads;
        grads.reserve(pvals.size());
        for (const auto& pv : pvals) {
            if (!pv.is_tensor()) continue;
            const auto& g = pv.as_tensor()->tensor().grad();
            if (g.defined()) grads.push_back(g);
        }
        if (grads.empty()) {
            return sync_ret ? Val::make_float(0.0) : Val::make_void();
        }
        auto norms = at::_foreach_norm(grads, 2.0);
        torch::Tensor total_norm = torch::linalg_vector_norm(torch::stack(norms), 2.0);
        torch::Tensor clip_coef = torch::clamp_max(max_norm / (total_norm + 1e-6), 1.0);
        at::_foreach_mul_(grads, clip_coef);
        return sync_ret ? Val::make_float(total_norm.item<double>()) : make_tensor(total_norm);
    });
    def("optim-lr", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("optim-lr: expects 1 optimizer");
        return Val::make_float(optim_get_lr_impl(args[0].as_optimizer()));
    });
    def("optim-set-lr!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("optim-set-lr!: expects (opt lr)");
        optim_set_lr_impl(args[0].as_optimizer(), args[1].as_number());
        return Val::make_void();
    });
    def("optim-set-weight-decay!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("optim-set-weight-decay!: expects (opt wd)");
        optim_set_wd_impl(args[0].as_optimizer(), args[1].as_number());
        return Val::make_void();
    });
    def("optim-set-momentum!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("optim-set-momentum!: expects (opt momentum)");
        optim_set_momentum_impl(args[0].as_optimizer(), args[1].as_number());
        return Val::make_void();
    });

    // ==================== 13. Serialization & Runtime Info ====================
    def("tensor-save", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 2) throw LispError("tensor-save: expects (tensor path)");
        torch::save(expect_tensor("tensor-save", args[0]), args[1].as_string()->value());
        return Val::make_void();
    });
    def("tensor-load", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("tensor-load: expects (path)");
        torch::Tensor t;
        torch::load(t, args[0].as_string()->value());
        return make_tensor(std::move(t));
    });
    def("torch-version", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-version: expects 0 args");
        return make_string(TORCH_VERSION);
    });
    def("torch-config", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-config: expects 0 args");
        return make_string(torch::show_config());
    });
    def("torch-cuda-available?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-cuda-available?: expects 0 args");
        return Val::make_bool(torch::cuda::is_available());
    });
    def("torch-cuda-device-count", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-cuda-device-count: expects 0 args");
        return Val::make_int(static_cast<int64_t>(torch::cuda::device_count()));
    });
    def("torch-cuda-capability", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() > 1) throw LispError("torch-cuda-capability: expects 0 or 1 integer device index");
#if defined(LITORCH_WITH_CUDA) && LITORCH_WITH_CUDA
        if (!torch::cuda::is_available()) return Val::nil();
        c10::DeviceIndex idx = args.empty() ? c10::cuda::current_device()
                                            : static_cast<c10::DeviceIndex>(args[0].as_int());
        cudaDeviceProp* prop = at::cuda::getDeviceProperties(idx);
        if (!prop) return Val::nil();
        return vec_to_list({Val::make_int(prop->major), Val::make_int(prop->minor)});
#else
        return Val::nil();
#endif
    });
    def("torch-fp8-available?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-fp8-available?: expects 0 args");
#if defined(LITORCH_WITH_CUDA) && LITORCH_WITH_CUDA
        if (!torch::cuda::is_available()) return Val::make_bool(false);
        cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
        if (!prop) return Val::make_bool(false);
        int sm = prop->major * 10 + prop->minor;
        return Val::make_bool(sm >= 89);
#else
        return Val::make_bool(false);
#endif
    });
    def("torch-sdp-priority", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-sdp-priority: expects 0 args");
        auto ord = at::globalContext().sDPPriorityOrder();
        std::vector<Val> out;
        out.reserve(ord.size());
        for (auto b : ord) {
            switch (b) {
                case at::SDPBackend::cudnn_attention:     out.push_back(make_symbol("cudnn")); break;
                case at::SDPBackend::flash_attention:     out.push_back(make_symbol("flash")); break;
                case at::SDPBackend::efficient_attention: out.push_back(make_symbol("efficient")); break;
                case at::SDPBackend::math:                out.push_back(make_symbol("math")); break;
                case at::SDPBackend::overrideable:        out.push_back(make_symbol("overrideable")); break;
                default:                                  out.push_back(make_symbol("unknown")); break;
            }
        }
        return vec_to_list(out);
    });
    def("torch-sdp-priority!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("torch-sdp-priority!: expects 1 list of backend symbols");
        auto items = list_to_vec(args[0], "torch-sdp-priority!");
        std::vector<int64_t> ord;
        ord.reserve(static_cast<size_t>(at::num_sdp_backends));
        auto add_unique = [&](int64_t v) {
            for (int64_t x : ord) {
                if (x == v) return;
            }
            ord.push_back(v);
        };
        for (const auto& it : items) {
            std::string s = sym_or_str(it, "torch-sdp-priority!");
            if (s == "cudnn") add_unique(static_cast<int64_t>(at::SDPBackend::cudnn_attention));
            else if (s == "flash") add_unique(static_cast<int64_t>(at::SDPBackend::flash_attention));
            else if (s == "efficient") add_unique(static_cast<int64_t>(at::SDPBackend::efficient_attention));
            else if (s == "math") add_unique(static_cast<int64_t>(at::SDPBackend::math));
            else if (s == "overrideable") add_unique(static_cast<int64_t>(at::SDPBackend::overrideable));
            else throw LispError("torch-sdp-priority!: unknown SDP backend '" + s + "'");
        }
        add_unique(static_cast<int64_t>(at::SDPBackend::cudnn_attention));
        add_unique(static_cast<int64_t>(at::SDPBackend::flash_attention));
        add_unique(static_cast<int64_t>(at::SDPBackend::efficient_attention));
        add_unique(static_cast<int64_t>(at::SDPBackend::math));
        if (static_cast<int>(ord.size()) < static_cast<int>(at::num_sdp_backends)) {
            add_unique(static_cast<int64_t>(at::SDPBackend::overrideable));
        }
        at::globalContext().setSDPPriorityOrder(ord);
        return Val::make_void();
    });
    def("torch-enable-hopper-sdp!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() > 1) throw LispError("torch-enable-hopper-sdp!: expects 0 or 1 boolean");
        bool en = args.empty() ? true : args[0].is_truthy();
#if defined(LITORCH_WITH_CUDA) && LITORCH_WITH_CUDA
        if (!torch::cuda::is_available()) return Val::make_bool(false);
        cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
        if (!prop || prop->major < 9) return Val::make_bool(false);
        at::globalContext().setSDPUseCuDNN(en);
        std::vector<int64_t> ord;
        if (en) {
            ord = {
                static_cast<int64_t>(at::SDPBackend::cudnn_attention),
                static_cast<int64_t>(at::SDPBackend::flash_attention),
                static_cast<int64_t>(at::SDPBackend::efficient_attention),
                static_cast<int64_t>(at::SDPBackend::math),
                static_cast<int64_t>(at::SDPBackend::overrideable),
            };
        } else {
            ord = {
                static_cast<int64_t>(at::SDPBackend::flash_attention),
                static_cast<int64_t>(at::SDPBackend::efficient_attention),
                static_cast<int64_t>(at::SDPBackend::math),
                static_cast<int64_t>(at::SDPBackend::cudnn_attention),
                static_cast<int64_t>(at::SDPBackend::overrideable),
            };
        }
        ord.resize(static_cast<size_t>(at::num_sdp_backends));
        at::globalContext().setSDPPriorityOrder(ord);
        return Val::make_bool(en);
#else
        (void)en;
        return Val::make_bool(false);
#endif
    });
    def("torch-scaled-mm", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() < 4 || args.size() > 7) {
            throw LispError("torch-scaled-mm: expects (a b scale-a scale-b [bias] [out-dtype] [fast-accum?])");
        }
        const auto& a = expect_tensor("torch-scaled-mm", args[0]);
        const auto& b = expect_tensor("torch-scaled-mm", args[1]);
        const auto& sa = expect_tensor("torch-scaled-mm", args[2]);
        const auto& sb = expect_tensor("torch-scaled-mm", args[3]);
        std::optional<torch::Tensor> bias = std::nullopt;
        if (args.size() >= 5 && args[4].is_tensor()) {
            bias = args[4].as_tensor()->tensor();
        }
        std::optional<at::ScalarType> out_dt = torch::kBFloat16;
        if (args.size() >= 6 && !args[5].is_nil() && !(args[5].is_bool() && !args[5].as_bool())) {
            out_dt = parse_dtype(args[5]);
        }
        bool fast_accum = (args.size() >= 7) ? args[6].is_truthy() : true;
        return make_tensor(at::_scaled_mm(a, b, sa, sb, bias, std::nullopt, out_dt, fast_accum));
    });
    def("torch-cuda-synchronize!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-cuda-synchronize!: expects 0 args");
        if (torch::cuda::is_available()) torch::cuda::synchronize();
        return Val::make_void();
    });
    def("torch-xpu-available?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-xpu-available?: expects 0 args");
#ifdef LITORCH_HAS_XPU_HEADER
        return Val::make_bool(torch::xpu::is_available());
#else
        return Val::make_bool(false);
#endif
    });
    def("torch-xpu-device-count", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-xpu-device-count: expects 0 args");
#ifdef LITORCH_HAS_XPU_HEADER
        return Val::make_int(static_cast<int64_t>(torch::xpu::device_count()));
#else
        return Val::make_int(0);
#endif
    });
    def("torch-xpu-synchronize!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() > 1) throw LispError("torch-xpu-synchronize!: expects 0 or 1 integer device index");
#ifdef LITORCH_HAS_XPU_HEADER
        int64_t idx = args.empty() ? 0 : args[0].as_int();
        if (torch::xpu::is_available()) torch::xpu::synchronize(idx);
#endif
        return Val::make_void();
    });
    def("torch-mps-available?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-mps-available?: expects 0 args");
#ifdef LITORCH_HAS_MPS_HEADER
        return Val::make_bool(torch::mps::is_available());
#else
        return Val::make_bool(false);
#endif
    });
    def("torch-mps-synchronize!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-mps-synchronize!: expects 0 args");
#ifdef LITORCH_HAS_MPS_HEADER
        if (torch::mps::is_available()) torch::mps::synchronize();
#endif
        return Val::make_void();
    });
    def("torch-mkldnn-available?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-mkldnn-available?: expects 0 args");
        return Val::make_bool(at::hasMKLDNN());
    });
    def("torch-openmp-available?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-openmp-available?: expects 0 args");
        return Val::make_bool(at::hasOpenMP());
    });
    def("torch-devices", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-devices: expects 0 args");
        std::vector<Val> devs;
        devs.push_back(make_symbol("cpu"));
        if (torch::cuda::is_available()) devs.push_back(make_symbol("cuda"));
#ifdef LITORCH_HAS_XPU_HEADER
        if (torch::xpu::is_available()) devs.push_back(make_symbol("xpu"));
#endif
#ifdef LITORCH_HAS_MPS_HEADER
        if (torch::mps::is_available()) devs.push_back(make_symbol("mps"));
#endif
        return vec_to_list(devs);
    });
    def("torch-default-device", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-default-device: expects 0 args");
        if (torch::cuda::is_available()) return make_symbol("cuda");
#ifdef LITORCH_HAS_XPU_HEADER
        if (torch::xpu::is_available()) return make_symbol("xpu");
#endif
#ifdef LITORCH_HAS_MPS_HEADER
        if (torch::mps::is_available()) return make_symbol("mps");
#endif
        return make_symbol("cpu");
    });
    def("torch-num-threads", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-num-threads: expects 0 args");
        return Val::make_int(torch::get_num_threads());
    });
    def("torch-set-num-threads!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("torch-set-num-threads!: expects 1 integer");
        torch::set_num_threads(static_cast<int>(args[0].as_int()));
        return Val::make_void();
    });
    def("torch-autocast-enabled?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        at::DeviceType dt = at::kCPU;
        if (!args.empty()) {
            std::string d = sym_or_str(args[0], "torch-autocast-enabled?");
            if (d.rfind("cuda", 0) == 0) dt = at::kCUDA;
            else if (d.rfind("xpu", 0) == 0) dt = at::kXPU;
            else if (d.rfind("mps", 0) == 0) dt = at::kMPS;
            else dt = at::kCPU;
        }
        return Val::make_bool(at::autocast::is_autocast_enabled(dt));
    });
    def("torch-autocast-dtype", [](const std::vector<Val>& args, EnvObj*) -> Val {
        at::DeviceType dt = at::kCPU;
        if (!args.empty()) {
            std::string d = sym_or_str(args[0], "torch-autocast-dtype");
            if (d.rfind("cuda", 0) == 0) dt = at::kCUDA;
            else if (d.rfind("xpu", 0) == 0) dt = at::kXPU;
            else if (d.rfind("mps", 0) == 0) dt = at::kMPS;
            else dt = at::kCPU;
        }
        return make_symbol(dtype_to_name(at::autocast::get_autocast_dtype(dt)));
    });
    def("torch-autocast-call", [](const std::vector<Val>& args, EnvObj* call_env) -> Val {
        if (args.size() != 3) {
            throw LispError("torch-autocast-call: expects (device dtype thunk)");
        }
        std::string d = sym_or_str(args[0], "torch-autocast-call");
        at::DeviceType dev_type = at::kCPU;
        if (d.rfind("cuda", 0) == 0) dev_type = at::kCUDA;
        else if (d.rfind("xpu", 0) == 0) dev_type = at::kXPU;
        else if (d.rfind("mps", 0) == 0) dev_type = at::kMPS;
        else if (d.rfind("cpu", 0) == 0) dev_type = at::kCPU;
        else throw LispError("torch-autocast-call: unsupported device '" + d + "'");

        at::ScalarType amp_dtype = parse_dtype(args[1]);
        bool prev_enabled = at::autocast::is_autocast_enabled(dev_type);
        at::ScalarType prev_dtype = at::autocast::get_autocast_dtype(dev_type);
        at::autocast::increment_nesting();
        struct AutocastGuard {
            at::DeviceType dt;
            bool pe;
            at::ScalarType pd;
            ~AutocastGuard() {
                if (at::autocast::decrement_nesting() == 0) {
                    at::autocast::clear_cache();
                }
                at::autocast::set_autocast_enabled(dt, pe);
                at::autocast::set_autocast_dtype(dt, pd);
            }
        } guard{dev_type, prev_enabled, prev_dtype};
        at::autocast::set_autocast_dtype(dev_type, amp_dtype);
        at::autocast::set_autocast_enabled(dev_type, true);
        return apply_proc(args[2], {}, call_env);
    });

    // ==================== 14. CUDA Graphs ====================
    def("torch-cuda-graphs-available?", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("torch-cuda-graphs-available?: expects 0 args");
#if defined(LITORCH_WITH_CUDA) && LITORCH_WITH_CUDA
        return Val::make_bool(torch::cuda::is_available());
#else
        return Val::make_bool(false);
#endif
    });

    // (torch-make-cuda-graph fn ['warmup 3] ['params param-list] ['optimizer opt])
    // Returns a callable that captures `fn` into a native `at::cuda::CUDAGraph` on its first
    // fixed-shape CUDA invocation and replays the entire GPU graph in <5 us on every subsequent call.
    // Falls back transparently to eager execution on CPU/MPS/XPU, mismatched tail-batch shapes, or
    // non-capturable host syncs.
    def("torch-make-cuda-graph", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.empty()) {
            throw LispError("torch-make-cuda-graph: expects (fn ['warmup 3] ['params list] ['optimizer opt])");
        }
        Val fn = args[0];
        int warmup_iters = 3;
        std::vector<Val> restore_param_vals;
        Val opt_val = Val::nil();
        for (size_t i = 1; i < args.size(); i += 2) {
            if (i + 1 >= args.size()) {
                throw LispError("torch-make-cuda-graph: option missing value");
            }
            std::string k = sym_or_str(args[i], "torch-make-cuda-graph option");
            if (k == "warmup" || k == ":warmup") {
                warmup_iters = std::max<int>(1, static_cast<int>(args[i + 1].as_int()));
            } else if (k == "params" || k == ":params") {
                if (args[i + 1].is_cons()) {
                    restore_param_vals = list_to_vec(args[i + 1], "torch-make-cuda-graph params");
                }
            } else if (k == "optimizer" || k == ":optimizer") {
                if (args[i + 1].is_optimizer()) opt_val = args[i + 1];
            } else {
                throw LispError("torch-make-cuda-graph: unknown option '" + k + "'");
            }
        }

#if defined(LITORCH_WITH_CUDA) && LITORCH_WITH_CUDA
        struct CudaGraphState {
            bool captured = false;
            bool failed = false;
            c10::DeviceIndex dev_idx = 0;
            std::unique_ptr<at::cuda::CUDAGraph> graph;
            std::vector<torch::Tensor> static_inputs;
            std::vector<std::vector<int64_t>> input_shapes;
            std::vector<at::ScalarType> input_dtypes;
            bool multi_output = false;
            std::vector<torch::Tensor> static_outputs;
            std::unordered_map<const c10::TensorImpl*, torch::Tensor> captured_constants;
        };
        auto st = std::make_shared<CudaGraphState>();

        return make_builtin("cuda-graphed-fn", torch_wrap("cuda-graphed-fn",
            [fn, warmup_iters, restore_param_vals, opt_val, st](const std::vector<Val>& call_args, EnvObj* call_env) -> Val {
                if (st->failed || call_args.empty() || !torch::cuda::is_available()) {
                    return apply_proc(fn, call_args, call_env);
                }
                for (const auto& a : call_args) {
                    if (!a.is_tensor() || !a.as_tensor()->tensor().is_cuda()) {
                        return apply_proc(fn, call_args, call_env);
                    }
                }

                // Fast replay path when input shapes/dtypes/device match captured graph!
                if (st->captured) {
                    if (call_args.size() != st->static_inputs.size()) {
                        return apply_proc(fn, call_args, call_env);
                    }
                    for (size_t i = 0; i < call_args.size(); ++i) {
                        const auto& t = call_args[i].as_tensor()->tensor();
                        if (t.device().index() != st->dev_idx ||
                            t.scalar_type() != st->input_dtypes[i] ||
                            t.sizes().vec() != st->input_shapes[i]) {
                            // Mismatched shape (e.g. final partial batch): run eagerly without invalidating graph
                            return apply_proc(fn, call_args, call_env);
                        }
                    }
                    {
                        c10::cuda::CUDAGuard dev_guard(st->dev_idx);
                        torch::NoGradGuard ng;
                        for (size_t i = 0; i < call_args.size(); ++i) {
                            const auto& src = call_args[i].as_tensor()->tensor();
                            if (src.data_ptr() != st->static_inputs[i].data_ptr()) {
                                st->static_inputs[i].copy_(src, /*non_blocking=*/true);
                            }
                        }
                        st->graph->replay();
                    }
                    if (st->multi_output) {
                        std::vector<Val> outs;
                        outs.reserve(st->static_outputs.size());
                        for (const auto& o : st->static_outputs) outs.push_back(make_tensor(o));
                        return vec_to_list(outs);
                    }
                    if (st->static_outputs.empty()) return Val::make_void();
                    return make_tensor(st->static_outputs[0]);
                }

                // Initial Warmup + Capture on side stream
                c10::DeviceIndex dev_idx = call_args[0].as_tensor()->tensor().device().index();
                if (dev_idx < 0) dev_idx = static_cast<c10::DeviceIndex>(c10::cuda::current_device());
                c10::cuda::CUDAGuard dev_guard(dev_idx);

                // Optional parameter snapshot so warmup+capture + 1 replay advances weights by exactly 1 step!
                std::vector<torch::Tensor> saved_params;
                const bool do_restore = !restore_param_vals.empty();
                if (do_restore) {
                    torch::NoGradGuard ng;
                    saved_params.reserve(restore_param_vals.size());
                    for (const auto& pv : restore_param_vals) {
                        if (pv.is_tensor()) {
                            saved_params.push_back(pv.as_tensor()->tensor().detach().clone());
                        }
                    }
                }

                try {
                    st->dev_idx = dev_idx;
                    st->static_inputs.clear();
                    st->input_shapes.clear();
                    st->input_dtypes.clear();
                    std::vector<Val> static_arg_vals;
                    static_arg_vals.reserve(call_args.size());
                    {
                        torch::NoGradGuard ng;
                        for (const auto& a : call_args) {
                            const auto& src = a.as_tensor()->tensor();
                            torch::Tensor cl = src.detach().clone();
                            cl.set_requires_grad(src.requires_grad());
                            st->input_shapes.push_back(src.sizes().vec());
                            st->input_dtypes.push_back(src.scalar_type());
                            st->static_inputs.push_back(cl);
                            static_arg_vals.push_back(make_tensor(cl));
                        }
                    }

                    torch::cuda::synchronize(dev_idx);
                    at::autocast::clear_cache();
                    st->captured_constants.clear();
                    struct ConstCacheScope {
                        std::unordered_map<const c10::TensorImpl*, torch::Tensor>* prev;
                        explicit ConstCacheScope(std::unordered_map<const c10::TensorImpl*, torch::Tensor>* m)
                            : prev(g_cuda_graph_cpu_consts) {
                            g_cuda_graph_cpu_consts = m;
                        }
                        ~ConstCacheScope() { g_cuda_graph_cpu_consts = prev; }
                    } const_scope(&st->captured_constants);

                    at::cuda::CUDAStream cap_stream = at::cuda::getStreamFromPool(false, dev_idx);
                    Val out_val = Val::make_void();
                    {
                        at::cuda::CUDAStreamGuard stream_guard(cap_stream);
                        for (int w = 0; w < warmup_iters; ++w) {
                            (void)apply_proc(fn, static_arg_vals, call_env);
                        }
                        cap_stream.synchronize();
                        at::autocast::clear_cache();

                        st->graph = std::make_unique<at::cuda::CUDAGraph>();
                        st->graph->capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
                        try {
                            out_val = apply_proc(fn, static_arg_vals, call_env);
                        } catch (...) {
                            cudaGraph_t abandoned = nullptr;
                            (void)cudaStreamEndCapture(cap_stream.stream(), &abandoned);
                            if (abandoned) (void)cudaGraphDestroy(abandoned);
                            (void)cudaGetLastError();
                            throw;
                        }
                        st->graph->capture_end();
                        cap_stream.synchronize();
                    }

                    st->static_outputs.clear();
                    if (out_val.is_tensor()) {
                        st->multi_output = false;
                        st->static_outputs.push_back(out_val.as_tensor()->tensor());
                    } else if (out_val.is_cons()) {
                        st->multi_output = true;
                        auto items = list_to_vec(out_val, "torch-make-cuda-graph output");
                        for (const auto& it : items) {
                            st->static_outputs.push_back(expect_tensor("torch-make-cuda-graph output", it));
                        }
                    } else {
                        st->multi_output = false;
                    }
                    st->captured = true;

                    if (do_restore) {
                        torch::NoGradGuard ng;
                        size_t k = 0;
                        for (const auto& pv : restore_param_vals) {
                            if (pv.is_tensor() && k < saved_params.size()) {
                                pv.as_tensor()->tensor_mut().copy_(saved_params[k++]);
                            }
                        }
                        if (opt_val.is_optimizer()) {
                            optim_reset_state_impl(opt_val.as_optimizer());
                        }
                    }
                    // CUDA stream capture only records kernels without executing them, so always
                    // replay once to populate `static_outputs` (and execute step 1) on the first call!
                    st->graph->replay();

                    if (st->multi_output) {
                        std::vector<Val> outs;
                        outs.reserve(st->static_outputs.size());
                        for (const auto& o : st->static_outputs) outs.push_back(make_tensor(o));
                        return vec_to_list(outs);
                    }
                    if (st->static_outputs.empty()) return Val::make_void();
                    return make_tensor(st->static_outputs[0]);
                } catch (...) {
                    // Cleanly restore parameters if capture failed (e.g. non-capturable host sync inside fn)
                    // and fall back to eager execution!
                    st->captured = false;
                    st->failed = true;
                    st->graph.reset();
                    st->static_inputs.clear();
                    st->static_outputs.clear();
                    st->captured_constants.clear();
                    torch::cuda::synchronize(dev_idx);
                    if (do_restore) {
                        torch::NoGradGuard ng;
                        size_t k = 0;
                        for (const auto& pv : restore_param_vals) {
                            if (pv.is_tensor() && k < saved_params.size()) {
                                pv.as_tensor()->tensor_mut().copy_(saved_params[k++]);
                            }
                        }
                        if (opt_val.is_optimizer()) {
                            optim_reset_state_impl(opt_val.as_optimizer());
                        }
                    }
                    return apply_proc(fn, call_args, call_env);
                }
            }));
#else
        (void)warmup_iters;
        (void)restore_param_vals;
        (void)opt_val;
        return fn;
#endif
    });
}

// ==================== PyTorch-Semantics Overloaded Operators ====================
namespace {

at::Scalar to_torch_scalar(const Val& v, const char* name) {
    if (v.is_int()) return at::Scalar(v.as_int());
    if (v.is_float()) return at::Scalar(v.as_float());
    if (v.is_bool()) return at::Scalar(v.as_bool());
    throw LispError(std::string(name) + ": expected number or tensor, got " + v.type_name());
}

double val_as_double(const Val& v, const char* name) {
    if (v.is_int()) return static_cast<double>(v.as_int());
    if (v.is_float()) return v.as_float();
    if (v.is_bool()) return v.as_bool() ? 1.0 : 0.0;
    throw LispError(std::string(name) + ": expected number or tensor, got " + v.type_name());
}

int64_t floor_div_int(int64_t a, int64_t b, const char* name) {
    if (b == 0) throw LispError(std::string(name) + ": division by zero");
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

Val scalar_binary_step(TensorBinaryOp op, const Val& a, const Val& b, const char* name) {
    switch (op) {
        case TensorBinaryOp::Add:
            if (a.is_int() && b.is_int()) return Val::make_int(a.as_int() + b.as_int());
            return Val::make_float(val_as_double(a, name) + val_as_double(b, name));
        case TensorBinaryOp::Sub:
            if (a.is_int() && b.is_int()) return Val::make_int(a.as_int() - b.as_int());
            return Val::make_float(val_as_double(a, name) - val_as_double(b, name));
        case TensorBinaryOp::Mul:
            if (a.is_int() && b.is_int()) return Val::make_int(a.as_int() * b.as_int());
            return Val::make_float(val_as_double(a, name) * val_as_double(b, name));
        case TensorBinaryOp::Div: {
            double db = val_as_double(b, name);
            if (db == 0.0) throw LispError(std::string(name) + ": division by zero");
            if (a.is_int() && b.is_int() && (a.as_int() % b.as_int() == 0)) {
                return Val::make_int(a.as_int() / b.as_int());
            }
            return Val::make_float(val_as_double(a, name) / db);
        }
        case TensorBinaryOp::FloorDiv: {
            if (a.is_int() && b.is_int()) return Val::make_int(floor_div_int(a.as_int(), b.as_int(), name));
            double db = val_as_double(b, name);
            if (db == 0.0) throw LispError(std::string(name) + ": division by zero");
            return Val::make_float(std::floor(val_as_double(a, name) / db));
        }
        case TensorBinaryOp::Min: {
            double da = val_as_double(a, name), db = val_as_double(b, name);
            if (a.is_int() && b.is_int()) return Val::make_int(std::min(a.as_int(), b.as_int()));
            return Val::make_float(std::min(da, db));
        }
        case TensorBinaryOp::Max: {
            double da = val_as_double(a, name), db = val_as_double(b, name);
            if (a.is_int() && b.is_int()) return Val::make_int(std::max(a.as_int(), b.as_int()));
            return Val::make_float(std::max(da, db));
        }
        case TensorBinaryOp::BitwiseAnd:
            if (a.is_bool() && b.is_bool()) return Val::make_bool(a.as_bool() && b.as_bool());
            if (a.is_int() && b.is_int()) return Val::make_int(a.as_int() & b.as_int());
            throw LispError(std::string(name) + ": expected integer, boolean, or tensor");
        case TensorBinaryOp::BitwiseOr:
            if (a.is_bool() && b.is_bool()) return Val::make_bool(a.as_bool() || b.as_bool());
            if (a.is_int() && b.is_int()) return Val::make_int(a.as_int() | b.as_int());
            throw LispError(std::string(name) + ": expected integer, boolean, or tensor");
        case TensorBinaryOp::BitwiseXor:
            if (a.is_bool() && b.is_bool()) return Val::make_bool(a.as_bool() != b.as_bool());
            if (a.is_int() && b.is_int()) return Val::make_int(a.as_int() ^ b.as_int());
            throw LispError(std::string(name) + ": expected integer, boolean, or tensor");
        default:
            throw LispError(std::string(name) + ": unsupported scalar reduction");
    }
}

bool scalar_cmp_step(TensorBinaryOp op, const Val& a, const Val& b, const char* name) {
    double da = val_as_double(a, name);
    double db = val_as_double(b, name);
    switch (op) {
        case TensorBinaryOp::Eq: return da == db;
        case TensorBinaryOp::Ne: return da != db;
        case TensorBinaryOp::Lt: return da < db;
        case TensorBinaryOp::Le: return da <= db;
        case TensorBinaryOp::Gt: return da > db;
        case TensorBinaryOp::Ge: return da >= db;
        default: throw LispError(std::string(name) + ": invalid comparison op");
    }
}

torch::Tensor eval_tensor_binary(TensorBinaryOp op, const Val& a, const Val& b, const char* name) {
    const bool at_flag = a.is_tensor();
    const bool bt_flag = b.is_tensor();

    if (op == TensorBinaryOp::Matmul) {
        if (!at_flag || !bt_flag) {
            throw LispError(std::string(name) + ": matrix multiplication requires tensors");
        }
        return torch::matmul(a.as_tensor()->tensor(), b.as_tensor()->tensor());
    }

    if (at_flag && bt_flag) {
        const auto& ta = a.as_tensor()->tensor();
        const auto& tb = b.as_tensor()->tensor();
        switch (op) {
            case TensorBinaryOp::Add:           return torch::add(ta, tb);
            case TensorBinaryOp::Sub:           return torch::sub(ta, tb);
            case TensorBinaryOp::Mul:           return torch::mul(ta, tb);
            case TensorBinaryOp::Div:           return torch::div(ta, tb);
            case TensorBinaryOp::FloorDiv:      return torch::div(ta, tb, "floor");
            case TensorBinaryOp::TruncDiv:      return torch::div(ta, tb, "trunc");
            case TensorBinaryOp::Remainder:     return torch::remainder(ta, tb);
            case TensorBinaryOp::Fmod:          return torch::fmod(ta, tb);
            case TensorBinaryOp::Pow:           return torch::pow(ta, tb);
            case TensorBinaryOp::Min:           return torch::minimum(ta, tb);
            case TensorBinaryOp::Max:           return torch::maximum(ta, tb);
            case TensorBinaryOp::Atan2:         return torch::atan2(ta, tb);
            case TensorBinaryOp::Eq:            return torch::eq(ta, tb);
            case TensorBinaryOp::Ne:            return torch::ne(ta, tb);
            case TensorBinaryOp::Lt:            return torch::lt(ta, tb);
            case TensorBinaryOp::Le:            return torch::le(ta, tb);
            case TensorBinaryOp::Gt:            return torch::gt(ta, tb);
            case TensorBinaryOp::Ge:            return torch::ge(ta, tb);
            case TensorBinaryOp::BitwiseAnd:    return torch::bitwise_and(ta, tb);
            case TensorBinaryOp::BitwiseOr:     return torch::bitwise_or(ta, tb);
            case TensorBinaryOp::BitwiseXor:    return torch::bitwise_xor(ta, tb);
            case TensorBinaryOp::BitwiseLshift: return torch::bitwise_left_shift(ta, tb);
            case TensorBinaryOp::BitwiseRshift: return torch::bitwise_right_shift(ta, tb);
            default: break;
        }
    } else if (at_flag) {
        const auto& ta = a.as_tensor()->tensor();
        at::Scalar sb = to_torch_scalar(b, name);
        switch (op) {
            case TensorBinaryOp::Add:           return torch::add(ta, sb);
            case TensorBinaryOp::Sub:           return torch::sub(ta, sb);
            case TensorBinaryOp::Mul:           return torch::mul(ta, sb);
            case TensorBinaryOp::Div:           return torch::div(ta, sb);
            case TensorBinaryOp::FloorDiv:      return torch::div(ta, sb, "floor");
            case TensorBinaryOp::TruncDiv:      return torch::div(ta, sb, "trunc");
            case TensorBinaryOp::Remainder:     return torch::remainder(ta, sb);
            case TensorBinaryOp::Fmod:          return torch::fmod(ta, sb);
            case TensorBinaryOp::Pow:           return torch::pow(ta, sb);
            case TensorBinaryOp::Min:           return torch::minimum(ta, at::native::wrapped_scalar_tensor(sb));
            case TensorBinaryOp::Max:           return torch::maximum(ta, at::native::wrapped_scalar_tensor(sb));
            case TensorBinaryOp::Atan2:         return torch::atan2(ta, at::native::wrapped_scalar_tensor(sb));
            case TensorBinaryOp::Eq:            return torch::eq(ta, sb);
            case TensorBinaryOp::Ne:            return torch::ne(ta, sb);
            case TensorBinaryOp::Lt:            return torch::lt(ta, sb);
            case TensorBinaryOp::Le:            return torch::le(ta, sb);
            case TensorBinaryOp::Gt:            return torch::gt(ta, sb);
            case TensorBinaryOp::Ge:            return torch::ge(ta, sb);
            case TensorBinaryOp::BitwiseAnd:    return torch::bitwise_and(ta, sb);
            case TensorBinaryOp::BitwiseOr:     return torch::bitwise_or(ta, sb);
            case TensorBinaryOp::BitwiseXor:    return torch::bitwise_xor(ta, sb);
            case TensorBinaryOp::BitwiseLshift: return torch::bitwise_left_shift(ta, sb);
            case TensorBinaryOp::BitwiseRshift: return torch::bitwise_right_shift(ta, sb);
            default: break;
        }
    } else if (bt_flag) {
        const auto& tb = b.as_tensor()->tensor();
        at::Scalar sa = to_torch_scalar(a, name);
        switch (op) {
            case TensorBinaryOp::Add:           return torch::add(tb, sa);
            case TensorBinaryOp::Sub:           return torch::rsub(tb, sa);
            case TensorBinaryOp::Mul:           return torch::mul(tb, sa);
            case TensorBinaryOp::Div:           return torch::div(at::native::wrapped_scalar_tensor(sa), tb);
            case TensorBinaryOp::FloorDiv:      return torch::div(at::native::wrapped_scalar_tensor(sa), tb, "floor");
            case TensorBinaryOp::TruncDiv:      return torch::div(at::native::wrapped_scalar_tensor(sa), tb, "trunc");
            case TensorBinaryOp::Remainder:     return torch::remainder(sa, tb);
            case TensorBinaryOp::Fmod:          return torch::fmod(at::native::wrapped_scalar_tensor(sa), tb);
            case TensorBinaryOp::Pow:           return torch::pow(sa, tb);
            case TensorBinaryOp::Min:           return torch::minimum(at::native::wrapped_scalar_tensor(sa), tb);
            case TensorBinaryOp::Max:           return torch::maximum(at::native::wrapped_scalar_tensor(sa), tb);
            case TensorBinaryOp::Atan2:         return torch::atan2(at::native::wrapped_scalar_tensor(sa), tb);
            case TensorBinaryOp::Eq:            return torch::eq(tb, sa);
            case TensorBinaryOp::Ne:            return torch::ne(tb, sa);
            case TensorBinaryOp::Lt:            return torch::gt(tb, sa);
            case TensorBinaryOp::Le:            return torch::ge(tb, sa);
            case TensorBinaryOp::Gt:            return torch::lt(tb, sa);
            case TensorBinaryOp::Ge:            return torch::le(tb, sa);
            case TensorBinaryOp::BitwiseAnd:    return torch::bitwise_and(tb, sa);
            case TensorBinaryOp::BitwiseOr:     return torch::bitwise_or(tb, sa);
            case TensorBinaryOp::BitwiseXor:    return torch::bitwise_xor(tb, sa);
            case TensorBinaryOp::BitwiseLshift: return torch::bitwise_left_shift(sa, tb);
            case TensorBinaryOp::BitwiseRshift: return torch::bitwise_right_shift(sa, tb);
            default: break;
        }
    }
    throw LispError(std::string(name) + ": expected tensor operand");
}

}  // namespace

static Val tensor_unary_op_impl(TensorUnaryOp op, const Val& a, const char* name) {
    try {
        const auto& t = expect_tensor(name, a);
        switch (op) {
            case TensorUnaryOp::Neg:        return make_tensor(torch::neg(t));
            case TensorUnaryOp::Reciprocal: return make_tensor(torch::reciprocal(t));
            case TensorUnaryOp::Abs:        return make_tensor(torch::abs(t));
            case TensorUnaryOp::Sqrt:       return make_tensor(torch::sqrt(t));
            case TensorUnaryOp::Exp:        return make_tensor(torch::exp(t));
            case TensorUnaryOp::Log:        return make_tensor(torch::log(t));
            case TensorUnaryOp::Sin:        return make_tensor(torch::sin(t));
            case TensorUnaryOp::Cos:        return make_tensor(torch::cos(t));
            case TensorUnaryOp::Tan:        return make_tensor(torch::tan(t));
            case TensorUnaryOp::Asin:       return make_tensor(torch::asin(t));
            case TensorUnaryOp::Acos:       return make_tensor(torch::acos(t));
            case TensorUnaryOp::Atan:       return make_tensor(torch::atan(t));
            case TensorUnaryOp::Sinh:       return make_tensor(torch::sinh(t));
            case TensorUnaryOp::Cosh:       return make_tensor(torch::cosh(t));
            case TensorUnaryOp::Tanh:       return make_tensor(torch::tanh(t));
            case TensorUnaryOp::Floor:      return make_tensor(torch::floor(t));
            case TensorUnaryOp::Ceil:       return make_tensor(torch::ceil(t));
            case TensorUnaryOp::Round:      return make_tensor(torch::round(t));
            case TensorUnaryOp::Trunc:      return make_tensor(torch::trunc(t));
            case TensorUnaryOp::BitwiseNot: return make_tensor(torch::bitwise_not(t));
        }
        throw LispError(std::string(name) + ": unknown unary tensor op");
    } catch (const LispError&) {
        throw;
    } catch (const c10::Error& e) {
        throw LispError(std::string(name) + ": PyTorch error: " + e.what_without_backtrace());
    }
}

static Val tensor_binary_op_impl(TensorBinaryOp op, const Val& a, const Val& b, const char* name) {
    try {
        return make_tensor(eval_tensor_binary(op, a, b, name));
    } catch (const LispError&) {
        throw;
    } catch (const c10::Error& e) {
        throw LispError(std::string(name) + ": PyTorch error: " + e.what_without_backtrace());
    }
}

static Val tensor_reduce_op_impl(TensorBinaryOp op, const std::vector<Val>& args, const char* name) {
    try {
        Val acc = args[0];
        for (size_t i = 1; i < args.size(); ++i) {
            if (acc.is_tensor() || args[i].is_tensor()) {
                acc = make_tensor(eval_tensor_binary(op, acc, args[i], name));
            } else {
                acc = scalar_binary_step(op, acc, args[i], name);
            }
        }
        return acc;
    } catch (const LispError&) {
        throw;
    } catch (const c10::Error& e) {
        throw LispError(std::string(name) + ": PyTorch error: " + e.what_without_backtrace());
    }
}

static Val tensor_cmp_chain_impl(TensorBinaryOp op, const std::vector<Val>& args, const char* name) {
    try {
        bool has_tensor_res = false;
        bool scalar_all_true = true;
        torch::Tensor acc;
        for (size_t i = 0; i + 1 < args.size(); ++i) {
            if (args[i].is_tensor() || args[i + 1].is_tensor()) {
                torch::Tensor step = eval_tensor_binary(op, args[i], args[i + 1], name);
                if (!has_tensor_res) {
                    acc = std::move(step);
                    has_tensor_res = true;
                } else {
                    acc = torch::logical_and(acc, step);
                }
            } else {
                if (!scalar_cmp_step(op, args[i], args[i + 1], name)) {
                    scalar_all_true = false;
                }
            }
        }
        if (!has_tensor_res) return Val::make_bool(scalar_all_true);
        if (!scalar_all_true) return make_tensor(torch::zeros_like(acc));
        return make_tensor(std::move(acc));
    } catch (const LispError&) {
        throw;
    } catch (const c10::Error& e) {
        throw LispError(std::string(name) + ": PyTorch error: " + e.what_without_backtrace());
    }
}

static Val tensor_global_min_impl(const Val& a, const char* name) {
    try {
        return make_tensor(expect_tensor(name, a).min());
    } catch (const LispError&) {
        throw;
    } catch (const c10::Error& e) {
        throw LispError(std::string(name) + ": PyTorch error: " + e.what_without_backtrace());
    }
}

static Val tensor_global_max_impl(const Val& a, const char* name) {
    try {
        return make_tensor(expect_tensor(name, a).max());
    } catch (const LispError&) {
        throw;
    } catch (const c10::Error& e) {
        throw LispError(std::string(name) + ": PyTorch error: " + e.what_without_backtrace());
    }
}

// ---------------- Remote RPC & Trace Tensor Hooks ----------------

namespace {

enum RemoteDtypeCode : uint8_t {
    RDT_F32 = 0,
    RDT_F64 = 1,
    RDT_F16 = 2,
    RDT_BF16 = 3,
    RDT_I8  = 4,
    RDT_U8  = 5,
    RDT_I16 = 6,
    RDT_I32 = 7,
    RDT_I64 = 8,
    RDT_BOOL = 9,
    RDT_C64 = 10,
    RDT_C128 = 11,
};

uint8_t scalar_type_to_wire_code(torch::ScalarType st) {
    switch (st) {
        case torch::kFloat32: return RDT_F32;
        case torch::kFloat64: return RDT_F64;
        case torch::kFloat16: return RDT_F16;
        case torch::kBFloat16: return RDT_BF16;
        case torch::kInt8: return RDT_I8;
        case torch::kUInt8: return RDT_U8;
        case torch::kInt16: return RDT_I16;
        case torch::kInt32: return RDT_I32;
        case torch::kInt64: return RDT_I64;
        case torch::kBool: return RDT_BOOL;
        case torch::kComplexFloat: return RDT_C64;
        case torch::kComplexDouble: return RDT_C128;
        default:
            throw LispError("remote: unsupported tensor dtype for serialization");
    }
}

torch::ScalarType wire_code_to_scalar_type(uint8_t code) {
    switch (code) {
        case RDT_F32: return torch::kFloat32;
        case RDT_F64: return torch::kFloat64;
        case RDT_F16: return torch::kFloat16;
        case RDT_BF16: return torch::kBFloat16;
        case RDT_I8: return torch::kInt8;
        case RDT_U8: return torch::kUInt8;
        case RDT_I16: return torch::kInt16;
        case RDT_I32: return torch::kInt32;
        case RDT_I64: return torch::kInt64;
        case RDT_BOOL: return torch::kBool;
        case RDT_C64: return torch::kComplexFloat;
        case RDT_C128: return torch::kComplexDouble;
        default:
            throw LispError("remote: unknown tensor dtype code " + std::to_string(code));
    }
}

void remote_encode_tensor_impl(const Val& v, RemoteTensorWire& out) {
    torch::Tensor t = v.as_tensor()->tensor().detach().to(torch::kCPU).contiguous();
    out.dtype_code = scalar_type_to_wire_code(t.scalar_type());
    out.shape.resize(static_cast<size_t>(t.dim()));
    for (int64_t i = 0; i < t.dim(); ++i) {
        out.shape[static_cast<size_t>(i)] = t.size(i);
    }
    uint64_t nbytes = static_cast<uint64_t>(t.numel()) * static_cast<uint64_t>(t.element_size());
    out.bytes.resize(static_cast<size_t>(nbytes));
    if (nbytes > 0) {
        std::memcpy(out.bytes.data(), t.data_ptr(), static_cast<size_t>(nbytes));
    }
}

Val remote_decode_tensor_impl(uint8_t dtype_code, const std::vector<int64_t>& shape,
                              const void* data, size_t nbytes) {
    torch::ScalarType st = wire_code_to_scalar_type(dtype_code);
    torch::Tensor t = torch::empty(shape, torch::TensorOptions().dtype(st));
    uint64_t expected = static_cast<uint64_t>(t.numel()) * static_cast<uint64_t>(t.element_size());
    if (nbytes != expected) {
        throw LispError("remote: tensor byte size mismatch");
    }
    if (nbytes > 0 && data) {
        std::memcpy(t.data_ptr(), data, nbytes);
    }
    return make_tensor(std::move(t));
}

std::string trace_json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    for (unsigned char c : s) {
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
    out.push_back('"');
    return out;
}

std::string trace_json_double(double d) {
    if (std::isnan(d)) return "\"NaN\"";
    if (std::isinf(d)) return d > 0 ? "\"Inf\"" : "\"-Inf\"";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", d);
    return std::string(buf);
}

std::string trace_tensor_to_json_impl(const Val& v, const TraceConfig& cfg) {
    const torch::Tensor& t = v.as_tensor()->tensor();
    std::string out = "{\"_type\":\"Tensor\",\"shape\":[";
    for (int64_t i = 0; i < t.dim(); ++i) {
        if (i > 0) out.push_back(',');
        out += std::to_string(t.size(i));
    }
    out += "],\"dtype\":";
    out += trace_json_escape(std::string(c10::toString(t.scalar_type())));
    out += ",\"device\":";
    out += trace_json_escape(t.device().str());
    out += ",\"requires_grad\":";
    out += t.requires_grad() ? "true" : "false";
    out += ",\"has_grad\":";
    bool has_g = (t.is_leaf() || t.retains_grad()) && t.grad().defined();
    out += (has_g ? "true" : "false");

    if (cfg.tensor_mode == TraceTensorMode::Shape) {
        out.push_back('}');
        return out;
    }

    int64_t n = t.numel();
    if (n > 0) {
        torch::NoGradGuard ng;
        try {
            if (cfg.tensor_mode == TraceTensorMode::Values && static_cast<size_t>(n) <= cfg.tensor_max_elems) {
                auto flat = t.detach().to(torch::kCPU).contiguous().flatten();
                out += ",\"values\":[";
                for (int64_t i = 0; i < n; ++i) {
                    if (i > 0) out.push_back(',');
                    if (flat.scalar_type() == torch::kBool) {
                        out += flat[i].item<bool>() ? "true" : "false";
                    } else if (c10::isIntegralType(flat.scalar_type(), false)) {
                        out += std::to_string(flat[i].item<int64_t>());
                    } else {
                        out += trace_json_double(flat[i].item<double>());
                    }
                }
                out.push_back(']');
            } else if (!c10::isComplexType(t.scalar_type())) {
                auto tf = t.detach().to(torch::kFloat64);
                double mn = tf.min().item<double>();
                double mx = tf.max().item<double>();
                double mean = tf.mean().item<double>();
                out += ",\"min\":" + trace_json_double(mn);
                out += ",\"max\":" + trace_json_double(mx);
                out += ",\"mean\":" + trace_json_double(mean);
                if (n > 1) {
                    double sd = tf.std(false).item<double>();
                    out += ",\"std\":" + trace_json_double(sd);
                }
            }
        } catch (...) {
            // Keep basic shape/dtype metadata if stats fail on exotic dtypes
        }
    }
    out.push_back('}');
    return out;
}

#if defined(_WIN32)
// PyTorch's Windows wheels ship the CUDA backend as a separate torch_cuda.dll.
// MSVC may omit the otherwise-unreferenced import library from the final load
// order, so explicitly preload the backend from torch_cpu.dll's directory (as
// torch/__init__.py does for Python) before any CUDA API query.
static void preload_windows_cuda_backend() {
    static std::once_flag once;
    std::call_once(once, [] {
        HMODULE cpu = ::GetModuleHandleW(L"torch_cpu.dll");
        if (!cpu) return;
        wchar_t module_path[MAX_PATH];
        DWORD n = ::GetModuleFileNameW(cpu, module_path, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) return;
        std::wstring cuda_path(module_path, n);
        const size_t slash = cuda_path.find_last_of(L"\\/");
        if (slash == std::wstring::npos) return;
        cuda_path.resize(slash + 1);
        cuda_path += L"torch_cuda.dll";
        ::LoadLibraryExW(cuda_path.c_str(), nullptr,
                         LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    });
}
#endif

void install_hooks_once() {
#if defined(_WIN32)
    preload_windows_cuda_backend();
#endif
    TorchHooks hooks{};
    hooks.tensor_dispatch = &tensor_dispatch_impl;
    hooks.optimizer_dispatch = &optimizer_dispatch_impl;
    hooks.tensor_unary_op = &tensor_unary_op_impl;
    hooks.tensor_binary_op = &tensor_binary_op_impl;
    hooks.tensor_reduce_op = &tensor_reduce_op_impl;
    hooks.tensor_cmp_chain = &tensor_cmp_chain_impl;
    hooks.tensor_global_min = &tensor_global_min_impl;
    hooks.tensor_global_max = &tensor_global_max_impl;
    hooks.remote_encode_tensor = &remote_encode_tensor_impl;
    hooks.remote_decode_tensor = &remote_decode_tensor_impl;
    hooks.trace_tensor_to_json = &trace_tensor_to_json_impl;
    hooks.register_tensor = &register_tensor_impl;
    set_torch_hooks(hooks);
}

struct TorchHooksAutoInstaller {
    TorchHooksAutoInstaller() { install_hooks_once(); }
};
static TorchHooksAutoInstaller g_torch_hooks_auto_installer;

}  // namespace

}  // namespace litorch

extern "C" LITORCH_EXPORT const litorch::LitorchAbiInfo* litorch_abi_info() {
    static const litorch::LitorchAbiInfo kInfo =
        litorch::make_current_abi_info(litorch::kCurrentTorchBackend, litorch::kCurrentTorchPrefix);
    return &kInfo;
}

extern "C" LITORCH_EXPORT void litorch_torch_register_hooks() {
    litorch::install_hooks_once();
}

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    litorch::install_hooks_once();
    if (env && !env->torch_registered()) {
        litorch::get_torch_hooks().register_tensor(env);
        env->mark_torch_registered();
    }
}
