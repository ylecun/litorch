// src/triton_mps.mm — Native Apple Silicon Metal (MPS) Runtime for LiTorch Triton Kernels
//
// Compiles AOT-generated Metal Shading Language (.metal) kernels via Metal.framework
// (`MTLDevice newLibraryWithSource:options:error:`) and dispatches compute threadgroups
// directly onto PyTorch's active `at::mps::MPSStream` with zero Python at runtime.

#define LITORCH_SKIP_ABI_EXPORT 1
#include "litorch_ffi.hpp"

#include <ATen/mps/MPSStream.h>
#if __has_include(<torch/mps.h>)
#include <torch/mps.h>
#endif
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace litorch_triton_mps {

struct MpsBufferArg {
    const void* mtl_buffer = nullptr;
    uint64_t byte_offset = 0;
};

namespace {

struct MpsKernelPipeline {
    id<MTLComputePipelineState> pso = nil;
};

}  // namespace

bool is_available() {
#if __has_include(<torch/mps.h>)
    return torch::mps::is_available();
#else
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return dev != nil;
#endif
}

void synchronize() {
#if __has_include(<torch/mps.h>)
    if (torch::mps::is_available()) {
        torch::mps::synchronize();
    }
#endif
}

void* compile_msl_pipeline(const std::string& msl_source, const std::string& kernel_name) {
    if (!is_available()) {
        throw litorch::LispError("triton-load-kernel!: Apple MPS device is not available");
    }
    @autoreleasepool {
        at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
        id<MTLDevice> dev = stream->device();
        if (!dev) {
            throw litorch::LispError("triton(mps): failed to obtain active MTLDevice from MPSStream");
        }

        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];

        NSString* ns_src = [[NSString alloc] initWithBytes:msl_source.data()
                                                    length:msl_source.size()
                                                  encoding:NSUTF8StringEncoding];
        if (!ns_src) {
            throw litorch::LispError("triton(mps): invalid UTF-8 in Metal kernel source");
        }

        id<MTLLibrary> lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
        if (!lib) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown Metal compile error";
            throw litorch::LispError("triton(mps): Metal shader compilation failed for '" +
                                     kernel_name + "':\n" + msg);
        }

        NSString* ns_fn = [NSString stringWithUTF8String:kernel_name.c_str()];
        id<MTLFunction> fn = [lib newFunctionWithName:ns_fn];
        if (!fn) {
            throw litorch::LispError("triton(mps): kernel function '" + kernel_name + "' not found in Metal library");
        }

        err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown Metal PSO error";
            throw litorch::LispError("triton(mps): failed creating MTLComputePipelineState for '" +
                                     kernel_name + "': " + msg);
        }

        auto* holder = new MpsKernelPipeline();
        holder->pso = pso;
        return holder;
    }
}

void destroy_msl_pipeline(void* p) {
    delete static_cast<MpsKernelPipeline*>(p);
}

void launch_msl_pipeline(void* p,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint32_t threads_per_tg,
                         uint32_t shared_bytes,
                         const uint8_t* is_ptr_arg,
                         const MpsBufferArg* buf_args,
                         const void* const* scalar_ptrs,
                         const size_t* scalar_sizes,
                         size_t num_args) {
    auto* holder = static_cast<MpsKernelPipeline*>(p);
    if (!holder || !holder->pso) {
        throw litorch::LispError("triton(mps): null Metal pipeline state");
    }
    @autoreleasepool {
        at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();
        id<MTLComputePipelineState> pso = holder->pso;
        dispatch_sync(stream->queue(), ^() {
            id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
            [enc setComputePipelineState:pso];
            for (size_t i = 0; i < num_args; ++i) {
                NSUInteger idx = static_cast<NSUInteger>(i);
                if (is_ptr_arg[i]) {
                    if (buf_args[i].mtl_buffer) {
                        [enc setBuffer:(__bridge id<MTLBuffer>)buf_args[i].mtl_buffer
                                offset:static_cast<NSUInteger>(buf_args[i].byte_offset)
                               atIndex:idx];
                    } else {
                        uint64_t zero = 0;
                        [enc setBytes:&zero length:sizeof(zero) atIndex:idx];
                    }
                } else {
                    [enc setBytes:scalar_ptrs[i] length:scalar_sizes[i] atIndex:idx];
                }
            }
            if (shared_bytes > 0) {
                NSUInteger aligned = (static_cast<NSUInteger>(shared_bytes) + 15u) & ~15u;
                [enc setThreadgroupMemoryLength:aligned atIndex:0];
            }
            NSUInteger max_tg = pso.maxTotalThreadsPerThreadgroup;
            NSUInteger tg_x = std::min<NSUInteger>(std::max<NSUInteger>(1u, threads_per_tg), max_tg);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
        });
    }
}

}  // namespace litorch_triton_mps
