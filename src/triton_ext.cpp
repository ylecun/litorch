// src/triton_ext.cpp — Zero-Python Native GPU Launcher for AOT-Compiled Triton Kernels
//
// Loads and launches precompiled Triton binaries directly on PyTorch's active GPU stream:
//   - Intel Arc XPU (`LITORCH_WITH_XPU=1`): SPIR-V (.spv) via Level Zero + SYCL
//     on `c10::xpu::getCurrentXPUStream().queue()` (uses `libze_loader.so.1` via dlopen)
//   - NVIDIA CUDA (`LITORCH_WITH_CUDA=1`): CUBIN/PTX via CUDA Driver API (`libcuda.so.1`)
//     on `c10::cuda::getCurrentCUDAStream().stream()`
//
// Build: `make USE_XPU=1 triton` -> `build/liblitorch_triton.so`

#include "litorch_ffi.hpp"
#include <ATen/autocast_mode.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#if defined(LITORCH_WITH_XPU) && LITORCH_WITH_XPU
#include <c10/xpu/XPUFunctions.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <torch/xpu.h>
#define LITORCH_TRITON_HAS_XPU 1
#endif

#if defined(LITORCH_WITH_CUDA) && LITORCH_WITH_CUDA
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#define LITORCH_TRITON_HAS_CUDA 1
#endif

#if defined(LITORCH_WITH_MPS) && LITORCH_WITH_MPS
#define LITORCH_TRITON_HAS_MPS 1
namespace litorch_triton_mps {
struct MpsBufferArg {
    const void* mtl_buffer = nullptr;
    uint64_t byte_offset = 0;
};
bool is_available();
void synchronize();
void* compile_msl_pipeline(const std::string& msl_source, const std::string& kernel_name);
void destroy_msl_pipeline(void* p);
void launch_msl_pipeline(void* p,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint32_t threads_per_tg,
                         uint32_t shared_bytes,
                         const uint8_t* is_ptr_arg,
                         const MpsBufferArg* buf_args,
                         const void* const* scalar_ptrs,
                         const size_t* scalar_sizes,
                         size_t num_args);
}  // namespace litorch_triton_mps
#endif

namespace {

using namespace litorch;

enum class ArgKind : uint8_t {
    Ptr = 0,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
};

ArgKind parse_arg_kind(const std::string& s) {
    if (s == "ptr" || (!s.empty() && s[0] == '*')) return ArgKind::Ptr;
    if (s == "i8") return ArgKind::I8;
    if (s == "u8") return ArgKind::U8;
    if (s == "i16") return ArgKind::I16;
    if (s == "u16") return ArgKind::U16;
    if (s == "i32" || s == "i1" || s == "int32") return ArgKind::I32;
    if (s == "u32" || s == "u1" || s == "uint32") return ArgKind::U32;
    if (s == "i64" || s == "int64") return ArgKind::I64;
    if (s == "u64" || s == "uint64") return ArgKind::U64;
    if (s == "f32" || s == "fp32" || s == "float" || s == "float32" || s == "fp16" || s == "bf16") return ArgKind::F32;
    if (s == "f64" || s == "fp64" || s == "double" || s == "float64") return ArgKind::F64;
    throw LispError("triton: unsupported kernel argument kind: " + s);
}

std::vector<uint8_t> read_binary_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw LispError("triton: cannot open binary file: " + path);
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) throw LispError("triton: empty binary file: " + path);
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw LispError("triton: failed reading binary file: " + path);
    }
    return buf;
}

// ==================== Intel Arc XPU (Level Zero + SYCL) Backend ====================
#if defined(LITORCH_TRITON_HAS_XPU)

// Minimal official Level Zero 1.x C ABI definitions (zero external level-zero-dev header required).
// Verified against oneapi-src/level-zero v1.18.0 ze_api.h.
using ze_result_t = int32_t;
constexpr ze_result_t LT_ZE_RESULT_SUCCESS = 0;
constexpr uint32_t LT_ZE_STRUCTURE_TYPE_MODULE_DESC = 0x1bu;
constexpr uint32_t LT_ZE_STRUCTURE_TYPE_KERNEL_DESC = 0x1du;
constexpr uint32_t LT_ZE_MODULE_FORMAT_IL_SPIRV = 0u;
constexpr uint32_t LT_ZE_KERNEL_FLAG_FORCE_RESIDENCY = 1u;

struct lt_ze_module_build_log_handle_t_opaque;
using lt_ze_module_build_log_handle_t = lt_ze_module_build_log_handle_t_opaque*;

struct lt_ze_module_desc_t {
    uint32_t stype;
    const void* pNext;
    uint32_t format;
    size_t inputSize;
    const uint8_t* pInputModule;
    const char* pBuildFlags;
    const void* pConstants;
};

struct lt_ze_kernel_desc_t {
    uint32_t stype;
    const void* pNext;
    uint32_t flags;
    const char* pKernelName;
};

struct ZeApi {
    void* handle = nullptr;
    ze_result_t (*ModuleCreate)(ze_context_handle_t, ze_device_handle_t, const lt_ze_module_desc_t*,
                                ze_module_handle_t*, lt_ze_module_build_log_handle_t*) = nullptr;
    ze_result_t (*ModuleBuildLogGetString)(lt_ze_module_build_log_handle_t, size_t*, char*) = nullptr;
    ze_result_t (*ModuleBuildLogDestroy)(lt_ze_module_build_log_handle_t) = nullptr;
    ze_result_t (*KernelCreate)(ze_module_handle_t, const lt_ze_kernel_desc_t*, ze_kernel_handle_t*) = nullptr;

    void ensure_loaded() {
        if (handle) return;
        const char* cands[] = {"libze_loader.so.1", "libze_loader.so", "/usr/lib/x86_64-linux-gnu/libze_loader.so.1"};
        for (const char* p : cands) {
            handle = dlopen(p, RTLD_LAZY | RTLD_LOCAL);
            if (handle) break;
        }
        if (!handle) {
            throw LispError("triton(xpu): failed to dlopen libze_loader.so.1");
        }
        ModuleCreate = reinterpret_cast<decltype(ModuleCreate)>(dlsym(handle, "zeModuleCreate"));
        ModuleBuildLogGetString = reinterpret_cast<decltype(ModuleBuildLogGetString)>(dlsym(handle, "zeModuleBuildLogGetString"));
        ModuleBuildLogDestroy = reinterpret_cast<decltype(ModuleBuildLogDestroy)>(dlsym(handle, "zeModuleBuildLogDestroy"));
        KernelCreate = reinterpret_cast<decltype(KernelCreate)>(dlsym(handle, "zeKernelCreate"));
        if (!ModuleCreate || !KernelCreate) {
            throw LispError("triton(xpu): required Level Zero symbols missing in libze_loader.so.1");
        }
    }
};

static ZeApi g_ze;

#endif  // LITORCH_TRITON_HAS_XPU

// ==================== NVIDIA CUDA Driver API Backend ====================
#if defined(LITORCH_TRITON_HAS_CUDA)

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;

struct CuApi {
    void* handle = nullptr;
    CUresult (*CtxGetCurrent)(CUcontext*) = nullptr;
    CUresult (*CtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*DevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*ModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*ModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*FuncSetAttribute)(CUfunction, int, int) = nullptr;
    CUresult (*FuncGetParamInfo)(CUfunction, size_t, size_t*, size_t*) = nullptr;
    CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                             unsigned, CUstream, void**, void**) = nullptr;

    void ensure_loaded() {
        if (handle) return;
        const char* cands[] = {"libcuda.so.1", "libcuda.so"};
        for (const char* p : cands) {
            handle = dlopen(p, RTLD_LAZY | RTLD_LOCAL);
            if (handle) break;
        }
        if (!handle) throw LispError("triton(cuda): failed to dlopen libcuda.so.1");
        CtxGetCurrent = reinterpret_cast<decltype(CtxGetCurrent)>(dlsym(handle, "cuCtxGetCurrent"));
        CtxSetCurrent = reinterpret_cast<decltype(CtxSetCurrent)>(dlsym(handle, "cuCtxSetCurrent"));
        DevicePrimaryCtxRetain = reinterpret_cast<decltype(DevicePrimaryCtxRetain)>(dlsym(handle, "cuDevicePrimaryCtxRetain"));
        ModuleLoadData = reinterpret_cast<decltype(ModuleLoadData)>(dlsym(handle, "cuModuleLoadData"));
        ModuleGetFunction = reinterpret_cast<decltype(ModuleGetFunction)>(dlsym(handle, "cuModuleGetFunction"));
        FuncSetAttribute = reinterpret_cast<decltype(FuncSetAttribute)>(dlsym(handle, "cuFuncSetAttribute"));
        FuncGetParamInfo = reinterpret_cast<decltype(FuncGetParamInfo)>(dlsym(handle, "cuFuncGetParamInfo"));
        LaunchKernel = reinterpret_cast<decltype(LaunchKernel)>(dlsym(handle, "cuLaunchKernel"));
        if (!ModuleLoadData || !ModuleGetFunction || !LaunchKernel) {
            throw LispError("triton(cuda): required CUDA Driver API symbols missing");
        }
    }

    void ensure_thread_context(int dev_idx) {
        ensure_loaded();
        CUcontext ctx = nullptr;
        if (CtxGetCurrent && CtxGetCurrent(&ctx) == 0 && ctx == nullptr) {
            c10::cuda::set_device(static_cast<c10::DeviceIndex>(dev_idx));
            if (CtxGetCurrent(&ctx) == 0 && ctx == nullptr && DevicePrimaryCtxRetain && CtxSetCurrent) {
                CUcontext pctx = nullptr;
                if (DevicePrimaryCtxRetain(&pctx, dev_idx) == 0 && pctx) {
                    (void)CtxSetCurrent(pctx);
                }
            }
        }
    }
};

static CuApi g_cu;

#endif  // LITORCH_TRITON_HAS_CUDA

// ==================== Loaded Kernel Registry ====================

struct LoadedTritonKernel {
    std::string backend;
    std::string name;
    int num_warps = 4;
    int threads_per_warp = 32;
    int shared_bytes = 0;
    std::vector<ArgKind> arg_kinds;

#if defined(LITORCH_TRITON_HAS_XPU)
    std::unique_ptr<sycl::kernel_bundle<sycl::bundle_state::executable>> sycl_bundle;
    std::unique_ptr<sycl::kernel> sycl_kernel;
#endif
#if defined(LITORCH_TRITON_HAS_CUDA)
    CUmodule cu_mod = nullptr;
    CUfunction cu_fn = nullptr;
    size_t cu_total_params = 0;
#endif
#if defined(LITORCH_TRITON_HAS_MPS)
    void* mps_pso = nullptr;
    ~LoadedTritonKernel() {
        if (mps_pso) {
            litorch_triton_mps::destroy_msl_pipeline(mps_pso);
            mps_pso = nullptr;
        }
    }
#endif
};

static std::mutex g_reg_mutex;
static std::vector<std::unique_ptr<LoadedTritonKernel>> g_kernels;

int64_t load_triton_kernel(const std::string& backend,
                           const std::string& bin_path,
                           const std::string& kernel_name,
                           int num_warps,
                           int threads_per_warp,
                           int shared_bytes,
                           const std::string& build_flags,
                           const std::vector<ArgKind>& arg_kinds) {
    auto bytes = read_binary_file(bin_path);
    auto k = std::make_unique<LoadedTritonKernel>();
    k->backend = backend;
    k->name = kernel_name;
    k->num_warps = num_warps;
    k->threads_per_warp = threads_per_warp;
    k->shared_bytes = shared_bytes;
    k->arg_kinds = arg_kinds;

    if (backend == "xpu") {
#if defined(LITORCH_TRITON_HAS_XPU)
        if (!torch::xpu::is_available()) {
            throw LispError("triton-load-kernel!: XPU device is not available");
        }
        g_ze.ensure_loaded();
        // Ensure PyTorch XPU stream/context is initialized
        sycl::queue& q = c10::xpu::getCurrentXPUStream().queue();
        sycl::device sycl_dev = q.get_device();
        sycl::context sycl_ctx = q.get_context();
        ze_device_handle_t l0_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sycl_dev);
        ze_context_handle_t l0_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sycl_ctx);

        lt_ze_module_desc_t mdesc{};
        mdesc.stype = LT_ZE_STRUCTURE_TYPE_MODULE_DESC;
        mdesc.pNext = nullptr;
        mdesc.format = LT_ZE_MODULE_FORMAT_IL_SPIRV;
        mdesc.inputSize = bytes.size();
        mdesc.pInputModule = bytes.data();
        mdesc.pBuildFlags = build_flags.c_str();
        mdesc.pConstants = nullptr;

        ze_module_handle_t l0_mod = nullptr;
        lt_ze_module_build_log_handle_t buildlog = nullptr;
        ze_result_t rc = g_ze.ModuleCreate(l0_ctx, l0_dev, &mdesc, &l0_mod, &buildlog);
        std::string log_msg;
        if (rc != LT_ZE_RESULT_SUCCESS && buildlog && g_ze.ModuleBuildLogGetString) {
            size_t sz = 0;
            g_ze.ModuleBuildLogGetString(buildlog, &sz, nullptr);
            if (sz > 0) {
                log_msg.resize(sz);
                g_ze.ModuleBuildLogGetString(buildlog, &sz, log_msg.data());
            }
        }
        if (buildlog && g_ze.ModuleBuildLogDestroy) {
            g_ze.ModuleBuildLogDestroy(buildlog);
        }
        if (rc != LT_ZE_RESULT_SUCCESS) {
            std::ostringstream oss;
            oss << "triton(xpu): zeModuleCreate failed (0x" << std::hex << rc << ")";
            if (!log_msg.empty()) oss << ": " << log_msg;
            throw LispError(oss.str());
        }

        lt_ze_kernel_desc_t kdesc{};
        kdesc.stype = LT_ZE_STRUCTURE_TYPE_KERNEL_DESC;
        kdesc.pNext = nullptr;
        kdesc.flags = LT_ZE_KERNEL_FLAG_FORCE_RESIDENCY;
        kdesc.pKernelName = kernel_name.c_str();

        ze_kernel_handle_t l0_kern = nullptr;
        rc = g_ze.KernelCreate(l0_mod, &kdesc, &l0_kern);
        if (rc != LT_ZE_RESULT_SUCCESS) {
            std::ostringstream oss;
            oss << "triton(xpu): zeKernelCreate('" << kernel_name << "') failed (0x" << std::hex << rc << ")";
            throw LispError(oss.str());
        }

        k->sycl_bundle = std::make_unique<sycl::kernel_bundle<sycl::bundle_state::executable>>(
            sycl::make_kernel_bundle<sycl::backend::ext_oneapi_level_zero,
                                     sycl::bundle_state::executable>(
                {l0_mod, sycl::ext::oneapi::level_zero::ownership::transfer}, sycl_ctx));
        k->sycl_kernel = std::make_unique<sycl::kernel>(
            sycl::make_kernel<sycl::backend::ext_oneapi_level_zero>(
                {*k->sycl_bundle, l0_kern, sycl::ext::oneapi::level_zero::ownership::transfer}, sycl_ctx));
#else
        throw LispError("triton-load-kernel!: liblitorch_triton.so was built without XPU support (rebuild with USE_XPU=1)");
#endif
    } else if (backend == "cuda") {
#if defined(LITORCH_TRITON_HAS_CUDA)
        if (!torch::cuda::is_available()) {
            throw LispError("triton-load-kernel!: CUDA device is not available");
        }
        g_cu.ensure_loaded();
        // Ensure CUDA primary context is initialized via PyTorch stream
        (void)c10::cuda::getCurrentCUDAStream();
        // Null-terminate in case binary is PTX text
        bytes.push_back(0);
        CUresult rc = g_cu.ModuleLoadData(&k->cu_mod, bytes.data());
        if (rc != 0) throw LispError("triton(cuda): cuModuleLoadData failed (code " + std::to_string(rc) + ")");
        rc = g_cu.ModuleGetFunction(&k->cu_fn, k->cu_mod, kernel_name.c_str());
        if (rc != 0) {
            throw LispError("triton(cuda): cuModuleGetFunction('" + kernel_name + "') failed (code " + std::to_string(rc) + ")");
        }
        // Enable >48KB dynamic shared memory (e.g. Hopper H100/H200 up to 227KB) when needed:
        // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
        if (k->shared_bytes > 49152 && g_cu.FuncSetAttribute) {
            (void)g_cu.FuncSetAttribute(k->cu_fn, 8, k->shared_bytes);
        }
        // Triton 3.x appends trailing implicit pointers (`global_scratch`, `profile_scratch`)
        // to the CUBIN entry signature. Query exact parameter count via cuFuncGetParamInfo
        // (CUDA 12.4+), with safe fallback padding.
        k->cu_total_params = arg_kinds.size() + 8;
        if (g_cu.FuncGetParamInfo) {
            size_t cnt = 0, off = 0, sz = 0;
            while (cnt < arg_kinds.size() + 16 && g_cu.FuncGetParamInfo(k->cu_fn, cnt, &off, &sz) == 0) {
                ++cnt;
            }
            if (cnt >= arg_kinds.size()) k->cu_total_params = cnt;
        }
#else
        throw LispError("triton-load-kernel!: liblitorch_triton.so was built without CUDA support");
#endif
    } else if (backend == "mps") {
#if defined(LITORCH_TRITON_HAS_MPS)
        std::string msl_src(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        k->mps_pso = litorch_triton_mps::compile_msl_pipeline(msl_src, kernel_name);
#else
        throw LispError("triton-load-kernel!: liblitorch_triton.so was built without Apple MPS support");
#endif
    } else {
        throw LispError("triton-load-kernel!: unsupported backend '" + backend + "'");
    }

    std::lock_guard<std::mutex> lk(g_reg_mutex);
    g_kernels.push_back(std::move(k));
    return static_cast<int64_t>(g_kernels.size() - 1);
}

void* extract_tensor_gpu_ptr(const torch::Tensor& t, size_t arg_idx, const std::string& expected_backend) {
    if (expected_backend == "xpu" && !t.is_xpu()) {
        throw LispError("triton-launch!: argument " + std::to_string(arg_idx) +
                        " is a " + t.device().str() + " tensor, expected XPU tensor");
    }
    if (expected_backend == "cuda" && !t.is_cuda()) {
        throw LispError("triton-launch!: argument " + std::to_string(arg_idx) +
                        " is a " + t.device().str() + " tensor, expected CUDA tensor");
    }
    if (expected_backend == "mps") {
        if (!t.is_mps()) {
            throw LispError("triton-launch!: argument " + std::to_string(arg_idx) +
                            " is a " + t.device().str() + " tensor, expected MPS tensor");
        }
        if (!t.is_contiguous()) {
            throw LispError("triton-launch!: tensor argument " + std::to_string(arg_idx) +
                            " must be contiguous (call (t 'contiguous))");
        }
        return const_cast<void*>(t.storage().data());
    }
    if (!t.is_contiguous()) {
        throw LispError("triton-launch!: tensor argument " + std::to_string(arg_idx) +
                        " must be contiguous (call (t 'contiguous))");
    }
    return t.data_ptr();
}

void* extract_gpu_ptr(const Val& v, size_t arg_idx, const std::string& expected_backend) {
    if (v.is_nil() || (v.is_bool() && !v.as_bool())) return nullptr;
    if (v.is_int() && v.as_int() == 0) return nullptr;
    if (v.is_pointer()) return v.as_pointer()->ptr();
    if (v.is_tensor()) {
        return extract_tensor_gpu_ptr(v.as_tensor()->tensor(), arg_idx, expected_backend);
    }
    throw LispError("triton-launch!: argument " + std::to_string(arg_idx) +
                    " must be a GPU Tensor or Pointer, got " + v.type_name());
}

struct ArgSlot {
    union {
        void* ptr;
        int8_t i8;
        uint8_t u8;
        int16_t i16;
        uint16_t u16;
        int32_t i32;
        uint32_t u32;
        int64_t i64;
        uint64_t u64;
        float f32;
        double f64;
    };
};

struct RawTritonArg {
    const torch::Tensor* tensor = nullptr;
    int64_t i64 = 0;
    double f64 = 0.0;

    static RawTritonArg ptr(const torch::Tensor& t) {
        RawTritonArg a;
        a.tensor = &t;
        return a;
    }
    static RawTritonArg i(int64_t v) {
        RawTritonArg a;
        a.i64 = v;
        return a;
    }
    static RawTritonArg f(double v) {
        RawTritonArg a;
        a.f64 = v;
        return a;
    }
};

LoadedTritonKernel* get_loaded_kernel(int64_t handle, const char* ctx) {
    std::lock_guard<std::mutex> lk(g_reg_mutex);
    if (handle < 0 || static_cast<size_t>(handle) >= g_kernels.size() || !g_kernels[static_cast<size_t>(handle)]) {
        throw LispError(std::string(ctx) + ": invalid kernel handle");
    }
    return g_kernels[static_cast<size_t>(handle)].get();
}

void dispatch_loaded_kernel(LoadedTritonKernel* k,
                            uint32_t gx, uint32_t gy, uint32_t gz,
                            ArgSlot* slots,
                            const uint64_t* mps_byte_offsets,
                            size_t n) {
    if (k->backend == "xpu") {
#if defined(LITORCH_TRITON_HAS_XPU)
        sycl::queue& q = c10::xpu::getCurrentXPUStream().queue();
        size_t local_x = static_cast<size_t>(k->num_warps) * static_cast<size_t>(k->threads_per_warp);
        sycl::range<3> global_range(gz, gy, static_cast<size_t>(gx) * local_x);
        sycl::range<3> local_range(1, 1, local_x);
        sycl::nd_range<3> ndr(global_range, local_range);

        q.submit([&](sycl::handler& cgh) {
            for (size_t i = 0; i < n; ++i) {
                int idx = static_cast<int>(i);
                switch (k->arg_kinds[i]) {
                    case ArgKind::Ptr: cgh.set_arg(idx, slots[i].ptr); break;
                    case ArgKind::I8:  cgh.set_arg(idx, slots[i].i8);  break;
                    case ArgKind::U8:  cgh.set_arg(idx, slots[i].u8);  break;
                    case ArgKind::I16: cgh.set_arg(idx, slots[i].i16); break;
                    case ArgKind::U16: cgh.set_arg(idx, slots[i].u16); break;
                    case ArgKind::I32: cgh.set_arg(idx, slots[i].i32); break;
                    case ArgKind::U32: cgh.set_arg(idx, slots[i].u32); break;
                    case ArgKind::I64: cgh.set_arg(idx, slots[i].i64); break;
                    case ArgKind::U64: cgh.set_arg(idx, slots[i].u64); break;
                    case ArgKind::F32: cgh.set_arg(idx, slots[i].f32); break;
                    case ArgKind::F64: cgh.set_arg(idx, slots[i].f64); break;
                }
            }
            if (k->shared_bytes > 0) {
                sycl::local_accessor<int8_t, 1> smem(static_cast<size_t>(k->shared_bytes), cgh);
                cgh.set_arg(static_cast<int>(n), smem);
            }
            cgh.parallel_for(ndr, *k->sycl_kernel);
        });
#else
        (void)gx; (void)gy; (void)gz; (void)slots; (void)mps_byte_offsets; (void)n;
#endif
    } else if (k->backend == "cuda") {
#if defined(LITORCH_TRITON_HAS_CUDA)
        (void)mps_byte_offsets;
        int dev_idx = static_cast<int>(c10::cuda::current_device());
        g_cu.ensure_thread_context(dev_idx);
        uint64_t zero_scratch = 0;
        size_t n_params = std::max(n + 8, k->cu_total_params);
        void* stack_kparams[48];
        std::vector<void*> heap_kparams;
        void** kparams = stack_kparams;
        if (n_params > 48) {
            heap_kparams.assign(n_params, &zero_scratch);
            kparams = heap_kparams.data();
        } else {
            for (size_t i = 0; i < n_params; ++i) stack_kparams[i] = &zero_scratch;
        }
        for (size_t i = 0; i < n; ++i) kparams[i] = &slots[i];
        CUstream stream = reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream());
        unsigned block_x = static_cast<unsigned>(k->num_warps * k->threads_per_warp);
        CUresult rc = g_cu.LaunchKernel(k->cu_fn, gx, gy, gz, block_x, 1, 1,
                                        static_cast<unsigned>(k->shared_bytes),
                                        stream, kparams, nullptr);
        if (rc != 0) {
            throw LispError("triton(cuda): cuLaunchKernel failed (code " + std::to_string(rc) + ")");
        }
#endif
    } else if (k->backend == "mps") {
#if defined(LITORCH_TRITON_HAS_MPS)
        uint8_t stack_is_ptr[32];
        litorch_triton_mps::MpsBufferArg stack_bufs[32];
        const void* stack_sptrs[32];
        size_t stack_ssizes[32];
        std::vector<uint8_t> heap_is_ptr;
        std::vector<litorch_triton_mps::MpsBufferArg> heap_bufs;
        std::vector<const void*> heap_sptrs;
        std::vector<size_t> heap_ssizes;
        uint8_t* is_ptr = stack_is_ptr;
        litorch_triton_mps::MpsBufferArg* buf_args = stack_bufs;
        const void** scalar_ptrs = stack_sptrs;
        size_t* scalar_sizes = stack_ssizes;
        if (n > 32) {
            heap_is_ptr.assign(n, 0);
            heap_bufs.resize(n);
            heap_sptrs.assign(n, nullptr);
            heap_ssizes.assign(n, 0);
            is_ptr = heap_is_ptr.data();
            buf_args = heap_bufs.data();
            scalar_ptrs = heap_sptrs.data();
            scalar_sizes = heap_ssizes.data();
        }
        for (size_t i = 0; i < n; ++i) {
            is_ptr[i] = 0;
            scalar_ptrs[i] = nullptr;
            scalar_sizes[i] = 0;
            switch (k->arg_kinds[i]) {
                case ArgKind::Ptr:
                    is_ptr[i] = 1;
                    buf_args[i].mtl_buffer = slots[i].ptr;
                    buf_args[i].byte_offset = mps_byte_offsets ? mps_byte_offsets[i] : 0;
                    break;
                case ArgKind::I8:
                case ArgKind::U8:  scalar_ptrs[i] = &slots[i]; scalar_sizes[i] = 1; break;
                case ArgKind::I16:
                case ArgKind::U16: scalar_ptrs[i] = &slots[i]; scalar_sizes[i] = 2; break;
                case ArgKind::I32:
                case ArgKind::U32:
                case ArgKind::F32: scalar_ptrs[i] = &slots[i]; scalar_sizes[i] = 4; break;
                case ArgKind::I64:
                case ArgKind::U64:
                case ArgKind::F64: scalar_ptrs[i] = &slots[i]; scalar_sizes[i] = 8; break;
            }
        }
        uint32_t tg_threads = static_cast<uint32_t>(std::max(1, k->num_warps * k->threads_per_warp));
        litorch_triton_mps::launch_msl_pipeline(
            k->mps_pso, gx, gy, gz, tg_threads,
            static_cast<uint32_t>(std::max(0, k->shared_bytes)),
            is_ptr, buf_args, scalar_ptrs, scalar_sizes, n);
#endif
    }
}

void launch_triton_raw(int64_t handle,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       const RawTritonArg* rargs, size_t n) {
    LoadedTritonKernel* k = get_loaded_kernel(handle, "triton-exec");
    if (n != k->arg_kinds.size()) {
        throw LispError("triton-exec (" + k->name + "): expected " +
                        std::to_string(k->arg_kinds.size()) + " args, got " + std::to_string(n));
    }
    ArgSlot stack_slots[16];
    uint64_t stack_offs[16];
    for (size_t i = 0; i < n; ++i) {
        stack_offs[i] = 0;
        switch (k->arg_kinds[i]) {
            case ArgKind::Ptr: {
                const torch::Tensor& t = *rargs[i].tensor;
                stack_slots[i].ptr = extract_tensor_gpu_ptr(t, i, k->backend);
                stack_offs[i] = static_cast<uint64_t>(t.storage_offset()) * static_cast<uint64_t>(t.element_size());
                break;
            }
            case ArgKind::I8:  stack_slots[i].i8  = static_cast<int8_t>(rargs[i].i64); break;
            case ArgKind::U8:  stack_slots[i].u8  = static_cast<uint8_t>(rargs[i].i64); break;
            case ArgKind::I16: stack_slots[i].i16 = static_cast<int16_t>(rargs[i].i64); break;
            case ArgKind::U16: stack_slots[i].u16 = static_cast<uint16_t>(rargs[i].i64); break;
            case ArgKind::I32: stack_slots[i].i32 = static_cast<int32_t>(rargs[i].i64); break;
            case ArgKind::U32: stack_slots[i].u32 = static_cast<uint32_t>(rargs[i].i64); break;
            case ArgKind::I64: stack_slots[i].i64 = rargs[i].i64; break;
            case ArgKind::U64: stack_slots[i].u64 = static_cast<uint64_t>(rargs[i].i64); break;
            case ArgKind::F32: stack_slots[i].f32 = static_cast<float>(rargs[i].f64); break;
            case ArgKind::F64: stack_slots[i].f64 = rargs[i].f64; break;
        }
    }
    dispatch_loaded_kernel(k, gx, gy, gz, stack_slots, stack_offs, n);
}

void launch_triton_kernel(int64_t handle,
                          uint32_t gx, uint32_t gy, uint32_t gz,
                          const std::vector<Val>& call_args) {
    LoadedTritonKernel* k = get_loaded_kernel(handle, "triton-launch!");
    const size_t n = call_args.size();
    if (n != k->arg_kinds.size()) {
        throw LispError("triton-launch! (" + k->name + "): expected " +
                        std::to_string(k->arg_kinds.size()) + " runtime args, got " +
                        std::to_string(n));
    }
    ArgSlot stack_slots[32];
    uint64_t stack_offs[32];
    std::vector<ArgSlot> heap_slots;
    std::vector<uint64_t> heap_offs;
    ArgSlot* slots = stack_slots;
    uint64_t* offs = stack_offs;
    if (n > 32) {
        heap_slots.resize(n);
        heap_offs.assign(n, 0);
        slots = heap_slots.data();
        offs = heap_offs.data();
    }
    for (size_t i = 0; i < n; ++i) {
        offs[i] = 0;
        const Val& v = call_args[i];
        switch (k->arg_kinds[i]) {
            case ArgKind::Ptr:
                slots[i].ptr = extract_gpu_ptr(v, i, k->backend);
                if (v.is_tensor()) {
                    const torch::Tensor& t = v.as_tensor()->tensor();
                    offs[i] = static_cast<uint64_t>(t.storage_offset()) * static_cast<uint64_t>(t.element_size());
                }
                break;
            case ArgKind::I8:  slots[i].i8  = static_cast<int8_t>(v.as_int()); break;
            case ArgKind::U8:  slots[i].u8  = static_cast<uint8_t>(v.as_int()); break;
            case ArgKind::I16: slots[i].i16 = static_cast<int16_t>(v.as_int()); break;
            case ArgKind::U16: slots[i].u16 = static_cast<uint16_t>(v.as_int()); break;
            case ArgKind::I32: slots[i].i32 = static_cast<int32_t>(v.as_int()); break;
            case ArgKind::U32: slots[i].u32 = static_cast<uint32_t>(v.as_int()); break;
            case ArgKind::I64: slots[i].i64 = static_cast<int64_t>(v.as_int()); break;
            case ArgKind::U64: slots[i].u64 = static_cast<uint64_t>(v.as_int()); break;
            case ArgKind::F32: slots[i].f32 = static_cast<float>(v.as_number()); break;
            case ArgKind::F64: slots[i].f64 = static_cast<double>(v.as_number()); break;
        }
    }
    dispatch_loaded_kernel(k, gx, gy, gz, slots, offs, n);
}

// ==================== Pure-C++ Autograd Operators (Zero VM Crossings) ====================

struct TritonRMSNormCppOp : public torch::autograd::Function<TritonRMSNormCppOp> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                                 const torch::Tensor& x,
                                 const torch::Tensor& w,
                                 double eps,
                                 int64_t fwd_h,
                                 int64_t bwd_dx_h,
                                 int64_t bwd_dw_h) {
        torch::Tensor xc = x.contiguous();
        torch::Tensor wc = w.contiguous();
        auto orig_sizes = xc.sizes().vec();
        int64_t cols = orig_sizes.back();
        int64_t rows = xc.numel() / cols;
        at::ScalarType out_dt = at::autocast::is_autocast_enabled(xc.device().type())
                                    ? at::autocast::get_autocast_dtype(xc.device().type())
                                    : xc.scalar_type();
        torch::Tensor x2d = xc.view({rows, cols});
        torch::Tensor out2d = torch::empty({rows, cols}, xc.options().dtype(out_dt));
        torch::Tensor rstd = torch::empty({rows}, xc.options().dtype(torch::kFloat32));
        RawTritonArg args[6] = {
            RawTritonArg::ptr(x2d), RawTritonArg::ptr(wc), RawTritonArg::ptr(out2d),
            RawTritonArg::ptr(rstd), RawTritonArg::i(cols), RawTritonArg::f(eps)
        };
        launch_triton_raw(fwd_h, static_cast<uint32_t>(std::max<int64_t>(1, rows)), 1, 1, args, 6);
        ctx->save_for_backward({x2d, wc, rstd});
        ctx->saved_data["orig"] = orig_sizes;
        ctx->saved_data["rows"] = rows;
        ctx->saved_data["cols"] = cols;
        ctx->saved_data["bwd_dx_h"] = bwd_dx_h;
        ctx->saved_data["bwd_dw_h"] = bwd_dw_h;
        return out2d.view(orig_sizes);
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        const torch::Tensor& x2d = saved[0];
        const torch::Tensor& wc = saved[1];
        const torch::Tensor& rstd = saved[2];
        int64_t rows = ctx->saved_data["rows"].toInt();
        int64_t cols = ctx->saved_data["cols"].toInt();
        int64_t bwd_dx_h = ctx->saved_data["bwd_dx_h"].toInt();
        int64_t bwd_dw_h = ctx->saved_data["bwd_dw_h"].toInt();
        auto orig_sizes = ctx->saved_data["orig"].toIntVector();

        torch::Tensor dy2d = grad_outputs[0].contiguous().view({rows, cols});
        torch::Tensor dx2d = torch::empty({rows, cols}, x2d.options());
        torch::Tensor dw = torch::empty({cols}, wc.options());
        RawTritonArg dx_args[6] = {
            RawTritonArg::ptr(x2d), RawTritonArg::ptr(wc), RawTritonArg::ptr(dy2d),
            RawTritonArg::ptr(rstd), RawTritonArg::ptr(dx2d), RawTritonArg::i(cols)
        };
        launch_triton_raw(bwd_dx_h, static_cast<uint32_t>(std::max<int64_t>(1, rows)), 1, 1, dx_args, 6);

        RawTritonArg dw_args[6] = {
            RawTritonArg::ptr(x2d), RawTritonArg::ptr(dy2d), RawTritonArg::ptr(rstd),
            RawTritonArg::ptr(dw), RawTritonArg::i(rows), RawTritonArg::i(cols)
        };
        uint32_t dw_gx = static_cast<uint32_t>((cols + 63) / 64);
        launch_triton_raw(bwd_dw_h, std::max<uint32_t>(1, dw_gx), 1, 1, dw_args, 6);
        return {dx2d.view(orig_sizes), dw, torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

struct TritonAddRMSNormCppOp : public torch::autograd::Function<TritonAddRMSNormCppOp> {
    static torch::autograd::variable_list forward(torch::autograd::AutogradContext* ctx,
                                                  const torch::Tensor& x,
                                                  const torch::Tensor& res,
                                                  const torch::Tensor& w,
                                                  double eps,
                                                  int64_t fwd_h,
                                                  int64_t bwd_dx_h,
                                                  int64_t bwd_add_dx_h,
                                                  int64_t bwd_dw_h,
                                                  bool return_pair) {
        ctx->set_materialize_grads(false);
        torch::Tensor xc = x.contiguous();
        torch::Tensor rc = res.contiguous();
        torch::Tensor wc = w.contiguous();
        auto orig_sizes = xc.sizes().vec();
        int64_t cols = orig_sizes.back();
        int64_t rows = xc.numel() / cols;
        at::ScalarType h_dt = c10::promoteTypes(xc.scalar_type(), rc.scalar_type());
        at::ScalarType out_dt = at::autocast::is_autocast_enabled(xc.device().type())
                                    ? at::autocast::get_autocast_dtype(xc.device().type())
                                    : xc.scalar_type();

        torch::Tensor x2d = xc.view({rows, cols});
        torch::Tensor r2d = rc.view({rows, cols});
        torch::Tensor h2d = torch::empty({rows, cols}, xc.options().dtype(h_dt));
        torch::Tensor out2d = torch::empty({rows, cols}, xc.options().dtype(out_dt));
        torch::Tensor rstd = torch::empty({rows}, xc.options().dtype(torch::kFloat32));

        RawTritonArg args[8] = {
            RawTritonArg::ptr(x2d), RawTritonArg::ptr(r2d), RawTritonArg::ptr(wc),
            RawTritonArg::ptr(h2d), RawTritonArg::ptr(out2d), RawTritonArg::ptr(rstd),
            RawTritonArg::i(cols), RawTritonArg::f(eps)
        };
        launch_triton_raw(fwd_h, static_cast<uint32_t>(std::max<int64_t>(1, rows)), 1, 1, args, 8);

        ctx->save_for_backward({h2d, wc, rstd});
        ctx->saved_data["orig"] = orig_sizes;
        ctx->saved_data["rows"] = rows;
        ctx->saved_data["cols"] = cols;
        ctx->saved_data["x_dt"] = static_cast<int64_t>(xc.scalar_type());
        ctx->saved_data["r_dt"] = static_cast<int64_t>(rc.scalar_type());
        ctx->saved_data["out_dt"] = static_cast<int64_t>(out_dt);
        ctx->saved_data["bwd_dx_h"] = bwd_dx_h;
        ctx->saved_data["bwd_add_dx_h"] = bwd_add_dx_h;
        ctx->saved_data["bwd_dw_h"] = bwd_dw_h;
        ctx->saved_data["return_pair"] = return_pair;

        if (return_pair) {
            return {out2d.view(orig_sizes), h2d.view(orig_sizes)};
        }
        return {out2d.view(orig_sizes)};
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        const torch::Tensor& h2d = saved[0];
        const torch::Tensor& wc = saved[1];
        const torch::Tensor& rstd = saved[2];
        int64_t rows = ctx->saved_data["rows"].toInt();
        int64_t cols = ctx->saved_data["cols"].toInt();
        auto x_dt = static_cast<at::ScalarType>(ctx->saved_data["x_dt"].toInt());
        auto r_dt = static_cast<at::ScalarType>(ctx->saved_data["r_dt"].toInt());
        int64_t bwd_dx_h = ctx->saved_data["bwd_dx_h"].toInt();
        int64_t bwd_add_dx_h = ctx->saved_data["bwd_add_dx_h"].toInt();
        int64_t bwd_dw_h = ctx->saved_data["bwd_dw_h"].toInt();
        bool return_pair = ctx->saved_data["return_pair"].toBool();
        auto orig_sizes = ctx->saved_data["orig"].toIntVector();

        const torch::Tensor& d_out = grad_outputs[0];
        torch::Tensor d_h = (return_pair && grad_outputs.size() > 1) ? grad_outputs[1] : torch::Tensor();

        torch::Tensor dh2d;
        torch::Tensor dw;
        if (d_out.defined()) {
            torch::Tensor dy2d = d_out.contiguous().view({rows, cols});
            dh2d = torch::empty({rows, cols}, h2d.options());
            dw = torch::empty({cols}, wc.options());
            if (d_h.defined()) {
                torch::Tensor dhin2d = d_h.contiguous().view({rows, cols});
                RawTritonArg dx_args[7] = {
                    RawTritonArg::ptr(h2d), RawTritonArg::ptr(wc), RawTritonArg::ptr(dy2d),
                    RawTritonArg::ptr(dhin2d), RawTritonArg::ptr(rstd), RawTritonArg::ptr(dh2d),
                    RawTritonArg::i(cols)
                };
                launch_triton_raw(bwd_add_dx_h, static_cast<uint32_t>(std::max<int64_t>(1, rows)), 1, 1, dx_args, 7);
            } else {
                RawTritonArg dx_args[6] = {
                    RawTritonArg::ptr(h2d), RawTritonArg::ptr(wc), RawTritonArg::ptr(dy2d),
                    RawTritonArg::ptr(rstd), RawTritonArg::ptr(dh2d), RawTritonArg::i(cols)
                };
                launch_triton_raw(bwd_dx_h, static_cast<uint32_t>(std::max<int64_t>(1, rows)), 1, 1, dx_args, 6);
            }
            RawTritonArg dw_args[6] = {
                RawTritonArg::ptr(h2d), RawTritonArg::ptr(dy2d), RawTritonArg::ptr(rstd),
                RawTritonArg::ptr(dw), RawTritonArg::i(rows), RawTritonArg::i(cols)
            };
            uint32_t dw_gx = static_cast<uint32_t>((cols + 63) / 64);
            launch_triton_raw(bwd_dw_h, std::max<uint32_t>(1, dw_gx), 1, 1, dw_args, 6);
        } else if (d_h.defined()) {
            dh2d = d_h.contiguous().view({rows, cols});
            dw = torch::zeros({cols}, wc.options());
        } else {
            return {torch::Tensor(), torch::Tensor(), torch::Tensor(),
                    torch::Tensor(), torch::Tensor(), torch::Tensor(),
                    torch::Tensor(), torch::Tensor(), torch::Tensor()};
        }

        torch::Tensor dh = dh2d.view(orig_sizes);
        torch::Tensor dx = (dh.scalar_type() == x_dt) ? dh : dh.to(x_dt);
        torch::Tensor dres = (dh.scalar_type() == r_dt) ? dh : dh.to(r_dt);
        return {dx, dres, dw,
                torch::Tensor(), torch::Tensor(), torch::Tensor(),
                torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

struct TritonSwiGLUPackedCppOp : public torch::autograd::Function<TritonSwiGLUPackedCppOp> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                                 const torch::Tensor& gu,
                                 int64_t fwd_h,
                                 int64_t bwd_h,
                                 int64_t block) {
        torch::Tensor guc = gu.contiguous();
        auto orig_sizes = guc.sizes().vec();
        int64_t two_hid = orig_sizes.back();
        int64_t hid = two_hid / 2;
        int64_t rows = guc.numel() / two_hid;
        int64_t tiles = (hid + block - 1) / block;
        auto out_sizes = orig_sizes;
        out_sizes.back() = hid;

        torch::Tensor gu2d = guc.view({rows, two_hid});
        torch::Tensor out2d = torch::empty({rows, hid}, guc.options());
        RawTritonArg args[4] = {
            RawTritonArg::ptr(gu2d), RawTritonArg::ptr(out2d),
            RawTritonArg::i(hid), RawTritonArg::i(tiles)
        };
        uint32_t gx = static_cast<uint32_t>(std::max<int64_t>(1, rows * tiles));
        launch_triton_raw(fwd_h, gx, 1, 1, args, 4);

        ctx->save_for_backward({gu2d});
        ctx->saved_data["orig"] = orig_sizes;
        ctx->saved_data["rows"] = rows;
        ctx->saved_data["hid"] = hid;
        ctx->saved_data["tiles"] = tiles;
        ctx->saved_data["bwd_h"] = bwd_h;
        return out2d.view(out_sizes);
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        const torch::Tensor& gu2d = saved[0];
        int64_t rows = ctx->saved_data["rows"].toInt();
        int64_t hid = ctx->saved_data["hid"].toInt();
        int64_t tiles = ctx->saved_data["tiles"].toInt();
        int64_t bwd_h = ctx->saved_data["bwd_h"].toInt();
        auto orig_sizes = ctx->saved_data["orig"].toIntVector();

        torch::Tensor dout2d = grad_outputs[0].contiguous().view({rows, hid});
        torch::Tensor dgu2d = torch::empty({rows, 2 * hid}, gu2d.options());
        RawTritonArg args[5] = {
            RawTritonArg::ptr(gu2d), RawTritonArg::ptr(dout2d), RawTritonArg::ptr(dgu2d),
            RawTritonArg::i(hid), RawTritonArg::i(tiles)
        };
        uint32_t gx = static_cast<uint32_t>(std::max<int64_t>(1, rows * tiles));
        launch_triton_raw(bwd_h, gx, 1, 1, args, 5);
        return {dgu2d.view(orig_sizes), torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

struct TritonCrossEntropyCppOp : public torch::autograd::Function<TritonCrossEntropyCppOp> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                                 const torch::Tensor& logits,
                                 const torch::Tensor& targets,
                                 int64_t fwd_h,
                                 int64_t bwd_h) {
        torch::Tensor lc = logits.contiguous();
        torch::Tensor tc = (targets.scalar_type() == torch::kInt64 ? targets : targets.to(torch::kInt64)).contiguous();
        auto orig_sizes = lc.sizes().vec();
        int64_t cols = orig_sizes.back();
        int64_t rows = lc.numel() / cols;

        torch::Tensor l2d = lc.view({rows, cols});
        torch::Tensor t1d = tc.view({rows});
        torch::Tensor lse = torch::empty({rows}, lc.options().dtype(torch::kFloat32));
        torch::Tensor losses = torch::empty({rows}, lc.options().dtype(torch::kFloat32));
        RawTritonArg args[5] = {
            RawTritonArg::ptr(l2d), RawTritonArg::ptr(t1d), RawTritonArg::ptr(lse),
            RawTritonArg::ptr(losses), RawTritonArg::i(cols)
        };
        launch_triton_raw(fwd_h, static_cast<uint32_t>(std::max<int64_t>(1, rows)), 1, 1, args, 5);

        ctx->save_for_backward({l2d, t1d, lse});
        ctx->saved_data["orig"] = orig_sizes;
        ctx->saved_data["rows"] = rows;
        ctx->saved_data["cols"] = cols;
        ctx->saved_data["bwd_h"] = bwd_h;
        return losses.mean();
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        const torch::Tensor& l2d = saved[0];
        const torch::Tensor& t1d = saved[1];
        const torch::Tensor& lse = saved[2];
        int64_t rows = ctx->saved_data["rows"].toInt();
        int64_t cols = ctx->saved_data["cols"].toInt();
        int64_t bwd_h = ctx->saved_data["bwd_h"].toInt();
        auto orig_sizes = ctx->saved_data["orig"].toIntVector();

        torch::Tensor go = grad_outputs[0];
        if (go.scalar_type() != torch::kFloat32) go = go.to(torch::kFloat32);
        go = go.contiguous();
        torch::Tensor dl2d = torch::empty({rows, cols}, l2d.options());
        RawTritonArg args[7] = {
            RawTritonArg::ptr(l2d), RawTritonArg::ptr(t1d), RawTritonArg::ptr(lse),
            RawTritonArg::ptr(go), RawTritonArg::ptr(dl2d),
            RawTritonArg::i(rows), RawTritonArg::i(cols)
        };
        launch_triton_raw(bwd_h, static_cast<uint32_t>(std::max<int64_t>(1, rows)), 1, 1, args, 7);
        return {dl2d.view(orig_sizes), torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

}  // namespace

extern "C" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {
    auto def = [&](const char* name, litorch::BuiltinFn fn) {
        litorch::ffi::register_raw(env, name, std::move(fn));
    };

    def("triton-runtime-backend", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("triton-runtime-backend: expects 0 args");
#if defined(LITORCH_TRITON_HAS_XPU)
        if (torch::xpu::is_available()) return make_symbol("xpu");
#endif
#if defined(LITORCH_TRITON_HAS_CUDA)
        if (torch::cuda::is_available()) return make_symbol("cuda");
#endif
#if defined(LITORCH_TRITON_HAS_MPS)
        if (litorch_triton_mps::is_available()) return make_symbol("mps");
#endif
        return make_symbol("none");
    });

    def("triton-sync!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (!args.empty()) throw LispError("triton-sync!: expects 0 args");
#if defined(LITORCH_TRITON_HAS_XPU)
        if (torch::xpu::is_available()) torch::xpu::synchronize(c10::xpu::current_device());
#endif
#if defined(LITORCH_TRITON_HAS_CUDA)
        if (torch::cuda::is_available()) torch::cuda::synchronize();
#endif
#if defined(LITORCH_TRITON_HAS_MPS)
        if (litorch_triton_mps::is_available()) litorch_triton_mps::synchronize();
#endif
        return Val::make_void();
    });

    def("triton-load-kernel!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 8) {
            throw LispError("triton-load-kernel!: expects (backend binary-path kernel-name num-warps threads-per-warp shared-bytes build-flags arg-types)");
        }
        std::string backend = args[0].is_symbol() ? args[0].as_symbol()->name() : args[0].as_string()->value();
        std::string bin_path = args[1].as_string()->value();
        std::string kname = args[2].as_string()->value();
        int num_warps = static_cast<int>(args[3].as_int());
        int tpw = static_cast<int>(args[4].as_int());
        int shared = static_cast<int>(args[5].as_int());
        std::string flags = args[6].as_string()->value();
        auto kind_vals = list_to_vec(args[7], "triton-load-kernel! arg-types");
        std::vector<ArgKind> kinds;
        kinds.reserve(kind_vals.size());
        for (const auto& kv : kind_vals) {
            std::string ks = kv.is_symbol() ? kv.as_symbol()->name() : kv.as_string()->value();
            kinds.push_back(parse_arg_kind(ks));
        }
        return Val::make_int(load_triton_kernel(backend, bin_path, kname, num_warps, tpw, shared, flags, kinds));
    });

    def("triton-launch!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 5) {
            throw LispError("triton-launch!: expects (handle grid-x grid-y grid-z arg-list)");
        }
        int64_t handle = args[0].as_int();
        uint32_t gx = static_cast<uint32_t>(std::max<int64_t>(1, args[1].as_int()));
        uint32_t gy = static_cast<uint32_t>(std::max<int64_t>(1, args[2].as_int()));
        uint32_t gz = static_cast<uint32_t>(std::max<int64_t>(1, args[3].as_int()));
        auto kargs = list_to_vec(args[4], "triton-launch! arg-list");
        launch_triton_kernel(handle, gx, gy, gz, kargs);
        return Val::make_void();
    });

    def("triton-kernel-info", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 1) throw LispError("triton-kernel-info: expects (handle)");
        int64_t handle = args[0].as_int();
        std::lock_guard<std::mutex> lk(g_reg_mutex);
        if (handle < 0 || static_cast<size_t>(handle) >= g_kernels.size() || !g_kernels[static_cast<size_t>(handle)]) {
            throw LispError("triton-kernel-info: invalid handle");
        }
        const auto& k = *g_kernels[static_cast<size_t>(handle)];
        Val d = make_dict();
        auto& m = d.as_dict()->map();
        m[make_symbol("backend")] = make_symbol(k.backend);
        m[make_symbol("name")] = make_string(k.name);
        m[make_symbol("num-warps")] = Val::make_int(k.num_warps);
        m[make_symbol("threads-per-warp")] = Val::make_int(k.threads_per_warp);
        m[make_symbol("shared")] = Val::make_int(k.shared_bytes);
        m[make_symbol("num-args")] = Val::make_int(static_cast<int64_t>(k.arg_kinds.size()));
        return d;
    });

    // Zero-VM-crossing C++ autograd operators for hot Transformer Triton ops:
    def("triton-exec-rmsnorm!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 6) {
            throw LispError("triton-exec-rmsnorm!: expects (x w eps fwd-h bwd-dx-h bwd-dw-h)");
        }
        const torch::Tensor& x = args[0].as_tensor()->tensor();
        const torch::Tensor& w = args[1].as_tensor()->tensor();
        double eps = args[2].as_number();
        int64_t fwd_h = args[3].as_int();
        if (!torch::GradMode::is_enabled() || (!x.requires_grad() && !w.requires_grad())) {
            torch::Tensor xc = x.contiguous();
            torch::Tensor wc = w.contiguous();
            auto orig_sizes = xc.sizes().vec();
            int64_t cols = orig_sizes.back();
            int64_t rows = xc.numel() / cols;
            at::ScalarType out_dt = at::autocast::is_autocast_enabled(xc.device().type())
                                        ? at::autocast::get_autocast_dtype(xc.device().type())
                                        : xc.scalar_type();
            torch::Tensor x2d = xc.view({rows, cols});
            torch::Tensor out2d = torch::empty({rows, cols}, xc.options().dtype(out_dt));
            torch::Tensor rstd = torch::empty({rows}, xc.options().dtype(torch::kFloat32));
            RawTritonArg rargs[6] = {
                RawTritonArg::ptr(x2d), RawTritonArg::ptr(wc), RawTritonArg::ptr(out2d),
                RawTritonArg::ptr(rstd), RawTritonArg::i(cols), RawTritonArg::f(eps)
            };
            launch_triton_raw(fwd_h, static_cast<uint32_t>(std::max<int64_t>(1, rows)), 1, 1, rargs, 6);
            return make_tensor(out2d.view(orig_sizes));
        }
        return make_tensor(TritonRMSNormCppOp::apply(
            x, w, eps, fwd_h, args[4].as_int(), args[5].as_int()));
    });

    def("triton-exec-add-rmsnorm!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 9) {
            throw LispError("triton-exec-add-rmsnorm!: expects (x res w eps fwd-h bwd-dx-h bwd-add-dx-h bwd-dw-h return-pair?)");
        }
        const torch::Tensor& x = args[0].as_tensor()->tensor();
        const torch::Tensor& res = args[1].as_tensor()->tensor();
        const torch::Tensor& w = args[2].as_tensor()->tensor();
        double eps = args[3].as_number();
        int64_t fwd_h = args[4].as_int();
        bool ret_pair = args[8].is_truthy();
        if (!torch::GradMode::is_enabled() || (!x.requires_grad() && !res.requires_grad() && !w.requires_grad())) {
            torch::Tensor xc = x.contiguous();
            torch::Tensor rc = res.contiguous();
            torch::Tensor wc = w.contiguous();
            auto orig_sizes = xc.sizes().vec();
            int64_t cols = orig_sizes.back();
            int64_t rows = xc.numel() / cols;
            at::ScalarType h_dt = c10::promoteTypes(xc.scalar_type(), rc.scalar_type());
            at::ScalarType out_dt = at::autocast::is_autocast_enabled(xc.device().type())
                                        ? at::autocast::get_autocast_dtype(xc.device().type())
                                        : xc.scalar_type();
            torch::Tensor x2d = xc.view({rows, cols});
            torch::Tensor r2d = rc.view({rows, cols});
            torch::Tensor h2d = torch::empty({rows, cols}, xc.options().dtype(h_dt));
            torch::Tensor out2d = torch::empty({rows, cols}, xc.options().dtype(out_dt));
            torch::Tensor rstd = torch::empty({rows}, xc.options().dtype(torch::kFloat32));
            RawTritonArg rargs[8] = {
                RawTritonArg::ptr(x2d), RawTritonArg::ptr(r2d), RawTritonArg::ptr(wc),
                RawTritonArg::ptr(h2d), RawTritonArg::ptr(out2d), RawTritonArg::ptr(rstd),
                RawTritonArg::i(cols), RawTritonArg::f(eps)
            };
            launch_triton_raw(fwd_h, static_cast<uint32_t>(std::max<int64_t>(1, rows)), 1, 1, rargs, 8);
            if (ret_pair) {
                return vec_to_list({make_tensor(out2d.view(orig_sizes)), make_tensor(h2d.view(orig_sizes))});
            }
            return make_tensor(out2d.view(orig_sizes));
        }
        auto outs = TritonAddRMSNormCppOp::apply(
            x, res, w, eps, fwd_h, args[5].as_int(), args[6].as_int(), args[7].as_int(), ret_pair);
        if (ret_pair) {
            return vec_to_list({make_tensor(std::move(outs[0])), make_tensor(std::move(outs[1]))});
        }
        return make_tensor(std::move(outs[0]));
    });

    def("triton-exec-swiglu-packed!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 4) {
            throw LispError("triton-exec-swiglu-packed!: expects (gu fwd-h bwd-h block)");
        }
        const torch::Tensor& gu = args[0].as_tensor()->tensor();
        int64_t fwd_h = args[1].as_int();
        int64_t bwd_h = args[2].as_int();
        int64_t block = args[3].as_int();
        if (!torch::GradMode::is_enabled() || !gu.requires_grad()) {
            torch::Tensor guc = gu.contiguous();
            auto orig_sizes = guc.sizes().vec();
            int64_t two_hid = orig_sizes.back();
            int64_t hid = two_hid / 2;
            int64_t rows = guc.numel() / two_hid;
            int64_t tiles = (hid + block - 1) / block;
            auto out_sizes = orig_sizes;
            out_sizes.back() = hid;
            torch::Tensor gu2d = guc.view({rows, two_hid});
            torch::Tensor out2d = torch::empty({rows, hid}, guc.options());
            RawTritonArg rargs[4] = {
                RawTritonArg::ptr(gu2d), RawTritonArg::ptr(out2d),
                RawTritonArg::i(hid), RawTritonArg::i(tiles)
            };
            uint32_t gx = static_cast<uint32_t>(std::max<int64_t>(1, rows * tiles));
            launch_triton_raw(fwd_h, gx, 1, 1, rargs, 4);
            return make_tensor(out2d.view(out_sizes));
        }
        return make_tensor(TritonSwiGLUPackedCppOp::apply(gu, fwd_h, bwd_h, block));
    });

    def("triton-exec-ce!", [](const std::vector<Val>& args, EnvObj*) -> Val {
        if (args.size() != 4) {
            throw LispError("triton-exec-ce!: expects (logits targets fwd-h bwd-h)");
        }
        const torch::Tensor& logits = args[0].as_tensor()->tensor();
        const torch::Tensor& targets = args[1].as_tensor()->tensor();
        int64_t fwd_h = args[2].as_int();
        int64_t bwd_h = args[3].as_int();
        if (!torch::GradMode::is_enabled() || !logits.requires_grad()) {
            torch::Tensor lc = logits.contiguous();
            torch::Tensor tc = (targets.scalar_type() == torch::kInt64 ? targets : targets.to(torch::kInt64)).contiguous();
            int64_t cols = lc.size(-1);
            int64_t rows = lc.numel() / cols;
            torch::Tensor l2d = lc.view({rows, cols});
            torch::Tensor t1d = tc.view({rows});
            torch::Tensor lse = torch::empty({rows}, lc.options().dtype(torch::kFloat32));
            torch::Tensor losses = torch::empty({rows}, lc.options().dtype(torch::kFloat32));
            RawTritonArg rargs[5] = {
                RawTritonArg::ptr(l2d), RawTritonArg::ptr(t1d), RawTritonArg::ptr(lse),
                RawTritonArg::ptr(losses), RawTritonArg::i(cols)
            };
            launch_triton_raw(fwd_h, static_cast<uint32_t>(std::max<int64_t>(1, rows)), 1, 1, rargs, 5);
            return make_tensor(losses.mean());
        }
        return make_tensor(TritonCrossEntropyCppOp::apply(logits, targets, fwd_h, bwd_h));
    });
}
