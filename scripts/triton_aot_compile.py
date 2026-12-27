#!/usr/bin/env python3
"""
Compile-time-only Triton AOT compiler for LiTorch (`packages/triton`).

Invoked ONLY on a cache miss to compile a `@triton.jit` kernel ahead-of-time into
a native GPU binary (`.spv` SPIR-V on Intel Arc XPU, `.cubin` on NVIDIA CUDA) plus
JSON launch metadata. At runtime, LiTorch loads the cached binary directly in C++
(`build/liblitorch_triton.so`) with ZERO Python overhead.
"""

import argparse
import json
import os
import sys
import types


def parse_kv_list(s):
    out = {}
    if not s:
        return out
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def parse_constexpr_val(v):
    if v in ("True", "true", "#t"):
        return True
    if v in ("False", "false", "#f"):
        return False
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def normalize_sig_type(t):
    t = t.strip()
    aliases = {
        "f32*": "*fp32", "float*": "*fp32", "float32*": "*fp32", "*f32": "*fp32",
        "f16*": "*fp16", "float16*": "*fp16", "*f16": "*fp16",
        "bf16*": "*bf16", "bfloat16*": "*bf16",
        "f64*": "*fp64", "double*": "*fp64", "float64*": "*fp64", "*f64": "*fp64",
        "i32*": "*i32", "int32*": "*i32",
        "i64*": "*i64", "int64*": "*i64",
        "i8*": "*i8", "u8*": "*u8", "bool*": "*i1",
        "f32": "fp32", "float": "fp32", "float32": "fp32",
        "f64": "fp64", "double": "fp64", "float64": "fp64",
        "int32": "i32", "int64": "i64", "uint32": "u32", "uint64": "u64",
    }
    return aliases.get(t, t)


def runtime_arg_kind(sig_ty):
    if sig_ty.startswith("*"):
        return "ptr"
    if sig_ty in ("i1", "i32"):
        return "i32"
    if sig_ty == "i64":
        return "i64"
    if sig_ty in ("u1", "u32"):
        return "u32"
    if sig_ty == "u64":
        return "u64"
    if sig_ty in ("fp32", "f32", "fp16", "bf16"):
        return "f32"
    if sig_ty == "fp64":
        return "f64"
    if sig_ty == "i8":
        return "i8"
    if sig_ty == "u8":
        return "u8"
    if sig_ty == "i16":
        return "i16"
    if sig_ty == "u16":
        return "u16"
    raise ValueError(f"Unsupported Triton runtime argument type: {sig_ty}")


def build_target(backend_req):
    import torch
    from triton.backends.compiler import GPUTarget

    if backend_req == "auto":
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            backend = "xpu"
        elif torch.cuda.is_available():
            backend = "cuda"
        else:
            raise RuntimeError("No XPU or CUDA GPU available for Triton AOT compilation")
    else:
        backend = backend_req

    if backend == "xpu":
        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            raise RuntimeError("Requested backend=xpu, but torch.xpu.is_available() is False")
        props = torch.xpu.get_device_properties(0)
        arch = {
            "name": props.name,
            "platform_name": props.platform_name,
            "gpu_eu_count": props.gpu_eu_count,
            "gpu_subslice_count": props.gpu_subslice_count,
            "max_work_group_size": props.max_work_group_size,
            "max_num_sub_groups": props.max_num_sub_groups,
            "sub_group_sizes": list(props.sub_group_sizes),
            "has_fp64": props.has_fp64,
            "has_bfloat16_conversions": True,
            "architecture": props.architecture,
        }
        return "xpu", GPUTarget("xpu", arch, 32)
    elif backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested backend=cuda, but torch.cuda.is_available() is False")
        try:
            import triton
            return "cuda", triton.runtime.driver.active.get_current_target()
        except Exception:
            maj, minor = torch.cuda.get_device_capability(0)
            return "cuda", GPUTarget("cuda", maj * 10 + minor, 32)
    else:
        raise ValueError(f"Unsupported Triton backend: {backend}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Path to Python file defining @triton.jit kernel")
    ap.add_argument("--kernel", required=True, help="Kernel function name")
    ap.add_argument("--sig", required=True, help="Comma-separated name:type pairs (e.g. x:*fp32,n:i32)")
    ap.add_argument("--constexprs", default="", help="Comma-separated name:val pairs (e.g. BLOCK:256)")
    ap.add_argument("--out-prefix", required=True, help="Output file prefix (writes .spv/.cubin and .json)")
    ap.add_argument("--backend", default="auto", choices=["auto", "xpu", "cuda"])
    ap.add_argument("--num-warps", type=int, default=4)
    ap.add_argument("--num-stages", type=int, default=2)
    args = ap.parse_args()

    import triton
    from triton.compiler import ASTSource

    # Load kernel source module
    src_code = open(args.src, "r", encoding="utf-8").read()
    mod = types.ModuleType("_litorch_triton_mod")
    mod.__file__ = os.path.abspath(args.src)
    exec(compile(src_code, mod.__file__, "exec"), mod.__dict__)

    if not hasattr(mod, args.kernel):
        raise RuntimeError(f"Kernel '{args.kernel}' not found in {args.src}")
    fn = getattr(mod, args.kernel)

    raw_sig = parse_kv_list(args.sig)
    raw_ce = parse_kv_list(args.constexprs)

    signature = {}
    runtime_arg_names = []
    runtime_arg_types = []
    for k, v in raw_sig.items():
        nv = normalize_sig_type(v)
        signature[k] = nv
        if nv != "constexpr":
            runtime_arg_names.append(k)
            runtime_arg_types.append(runtime_arg_kind(nv))

    constexprs = {}
    for k, v in raw_ce.items():
        constexprs[k] = parse_constexpr_val(v)
        signature[k] = "constexpr"

    backend, target = build_target(args.backend)
    ast_src = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    options = {"num_warps": args.num_warps, "num_stages": args.num_stages}
    compiled = triton.compile(ast_src, target=target, options=options)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)), exist_ok=True)
    if backend == "xpu":
        bin_ext = ".spv"
        bin_bytes = compiled.asm["spv"]
    else:
        bin_ext = ".cubin" if "cubin" in compiled.asm else ".ptx"
        bin_bytes = compiled.asm["cubin"] if "cubin" in compiled.asm else compiled.asm["ptx"].encode("utf-8")

    bin_path = args.out_prefix + bin_ext
    with open(bin_path, "wb") as f:
        f.write(bin_bytes)

    md = compiled.metadata
    meta = {
        "backend": backend,
        "binary_path": os.path.abspath(bin_path),
        "kernel_name": md.name,
        "num_warps": int(getattr(md, "num_warps", args.num_warps)),
        "threads_per_warp": int(getattr(md, "threads_per_warp", 32)),
        "shared": int(getattr(md, "shared", 0)),
        "build_flags": str(getattr(md, "build_flags", "")),
        "arg_names": runtime_arg_names,
        "arg_types": runtime_arg_types,
        "triton_version": str(getattr(md, "triton_version", triton.__version__)),
    }
    meta_path = args.out_prefix + ".json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps({"ok": True, "meta_path": meta_path, "binary_path": bin_path, "bytes": len(bin_bytes)}))


if __name__ == "__main__":
    main()
