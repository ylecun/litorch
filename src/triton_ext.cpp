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
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;

struct CuApi {
    void* handle = nullptr;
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
        ModuleLoadData = reinterpret_cast<decltype(ModuleLoadData)>(dlsym(handle, "cuModuleLoadData"));
        ModuleGetFunction = reinterpret_cast<decltype(ModuleGetFunction)>(dlsym(handle, "cuModuleGetFunction"));
        FuncSetAttribute = reinterpret_cast<decltype(FuncSetAttribute)>(dlsym(handle, "cuFuncSetAttribute"));
        FuncGetParamInfo = reinterpret_cast<decltype(FuncGetParamInfo)>(dlsym(handle, "cuFuncGetParamInfo"));
        LaunchKernel = reinterpret_cast<decltype(LaunchKernel)>(dlsym(handle, "cuLaunchKernel"));
        if (!ModuleLoadData || !ModuleGetFunction || !LaunchKernel) {
            throw LispError("triton(cuda): required CUDA Driver API symbols missing");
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

void* extract_gpu_ptr(const Val& v, size_t arg_idx, const std::string& expected_backend) {
    if (v.is_nil() || (v.is_bool() && !v.as_bool())) return nullptr;
    if (v.is_int() && v.as_int() == 0) return nullptr;
    if (v.is_pointer()) return v.as_pointer()->ptr();
    if (v.is_tensor()) {
        const torch::Tensor& t = v.as_tensor()->tensor();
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
    throw LispError("triton-launch!: argument " + std::to_string(arg_idx) +
                    " must be a GPU Tensor or Pointer, got " + v.type_name());
}

void launch_triton_kernel(int64_t handle,
                          uint32_t gx, uint32_t gy, uint32_t gz,
                          const std::vector<Val>& call_args) {
    LoadedTritonKernel* k = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_reg_mutex);
        if (handle < 0 || static_cast<size_t>(handle) >= g_kernels.size() || !g_kernels[static_cast<size_t>(handle)]) {
            throw LispError("triton-launch!: invalid kernel handle");
        }
        k = g_kernels[static_cast<size_t>(handle)].get();
    }
    if (call_args.size() != k->arg_kinds.size()) {
        throw LispError("triton-launch! (" + k->name + "): expected " +
                        std::to_string(k->arg_kinds.size()) + " runtime args, got " +
                        std::to_string(call_args.size()));
    }

    // Materialize typed argument storage (8 bytes per arg is sufficient for all scalar/ptr types)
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
    std::vector<ArgSlot> slots(call_args.size());
    for (size_t i = 0; i < call_args.size(); ++i) {
        const Val& v = call_args[i];
        switch (k->arg_kinds[i]) {
            case ArgKind::Ptr: slots[i].ptr = extract_gpu_ptr(v, i, k->backend); break;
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

    if (k->backend == "xpu") {
#if defined(LITORCH_TRITON_HAS_XPU)
        sycl::queue& q = c10::xpu::getCurrentXPUStream().queue();
        size_t local_x = static_cast<size_t>(k->num_warps) * static_cast<size_t>(k->threads_per_warp);
        sycl::range<3> global_range(gz, gy, static_cast<size_t>(gx) * local_x);
        sycl::range<3> local_range(1, 1, local_x);
        sycl::nd_range<3> ndr(global_range, local_range);

        q.submit([&](sycl::handler& cgh) {
            for (size_t i = 0; i < slots.size(); ++i) {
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
                cgh.set_arg(static_cast<int>(slots.size()), smem);
            }
            cgh.parallel_for(ndr, *k->sycl_kernel);
        });
#endif
    } else if (k->backend == "cuda") {
#if defined(LITORCH_TRITON_HAS_CUDA)
        // Pad trailing implicit Triton parameters (global_scratch, profile_scratch) with null/0
        uint64_t zero_scratch = 0;
        size_t n_params = std::max(slots.size() + 8, k->cu_total_params);
        std::vector<void*> kparams(n_params, &zero_scratch);
        for (size_t i = 0; i < slots.size(); ++i) kparams[i] = &slots[i];
        CUstream stream = reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream());
        unsigned block_x = static_cast<unsigned>(k->num_warps * k->threads_per_warp);
        CUresult rc = g_cu.LaunchKernel(k->cu_fn, gx, gy, gz, block_x, 1, 1,
                                        static_cast<unsigned>(k->shared_bytes),
                                        stream, kparams.data(), nullptr);
        if (rc != 0) {
            throw LispError("triton(cuda): cuLaunchKernel failed (code " + std::to_string(rc) + ")");
        }
#endif
    } else if (k->backend == "mps") {
#if defined(LITORCH_TRITON_HAS_MPS)
        const size_t n = slots.size();
        std::vector<uint8_t> is_ptr(n, 0);
        std::vector<litorch_triton_mps::MpsBufferArg> buf_args(n);
        std::vector<const void*> scalar_ptrs(n, nullptr);
        std::vector<size_t> scalar_sizes(n, 0);
        for (size_t i = 0; i < n; ++i) {
            switch (k->arg_kinds[i]) {
                case ArgKind::Ptr: {
                    is_ptr[i] = 1;
                    buf_args[i].mtl_buffer = slots[i].ptr;
                    if (call_args[i].is_tensor()) {
                        const torch::Tensor& t = call_args[i].as_tensor()->tensor();
                        buf_args[i].byte_offset = static_cast<uint64_t>(t.storage_offset()) *
                                                  static_cast<uint64_t>(t.element_size());
                    }
                    break;
                }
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
            is_ptr.data(), buf_args.data(), scalar_ptrs.data(), scalar_sizes.data(), n);
#endif
    }
}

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
}
