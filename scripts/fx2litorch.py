#!/usr/bin/env python3
"""
fx2litorch.py — PyTorch `torch.fx` Graph + Weights -> LiTorch `Module` Exporter

Symbolically traces any `torch.fx`-traceable PyTorch `nn.Module` (regardless of
complex Python `__init__` logic) and emits:
  1. A clean, standalone LiTorch `(define-class <Name> (Module) ...)` file
  2. An optional `.safetensors` checkpoint containing all exact weights & buffers
     (written with pure Python stdlib — zero extra dependencies — and loaded
     natively by LiTorch's built-in C++17 `safetensors-load`!).

Usage (CLI):
  python3 scripts/fx2litorch.py module_file.py:build_model -o model.scm -w model.safetensors

Usage (Python API):
  from fx2litorch import export_fx_to_litorch, save_safetensors
  export_fx_to_litorch(model, out_scm="net.scm", out_safetensors="net.safetensors", class_name="MyNet")
"""

import argparse
import importlib.util
import json
import operator
import os
import struct
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F


# ==================== Zero-Dependency Safetensors Writer ====================

_ST_DTYPE = {
    torch.float32: "F32",
    torch.float64: "F64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}


def save_safetensors(tensors: Dict[str, torch.Tensor], path: str) -> None:
    """Write a dict of PyTorch tensors to `.safetensors` format using only Python stdlib."""
    header: Dict[str, Any] = {}
    blobs: List[bytes] = []
    offset = 0
    for name, t in tensors.items():
        tc = t.detach().to("cpu").contiguous()
        dtype_str = _ST_DTYPE.get(tc.dtype)
        if dtype_str is None:
            tc = tc.to(torch.float32)
            dtype_str = "F32"
        raw = tc.numpy().tobytes() if hasattr(tc, "numpy") and tc.dtype != torch.bfloat16 else bytes(
            tc.untyped_storage()
        )[: tc.numel() * tc.element_size()]
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_str,
            "shape": list(tc.shape),
            "data_offsets": [offset, end],
        }
        blobs.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


# ==================== FX Node -> LiTorch Codegen ====================


def _sanitize(name: str) -> str:
    return name.replace(".", "_").replace("-", "_")


def _fmt_val(v: Any, env: Dict[fx.Node, str]) -> str:
    if isinstance(v, fx.Node):
        return env[v]
    if isinstance(v, bool):
        return "#t" if v else "#f"
    if v is None:
        return "#f"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, (tuple, list)):
        if not v:
            return "'()"
        return "(list " + " ".join(_fmt_val(x, env) for x in v) + ")"
    if isinstance(v, slice):
        lo = _fmt_val(v.start, env)
        hi = _fmt_val(v.stop, env)
        st = _fmt_val(v.step, env)
        return f"(list 'slice {lo} {hi} {st})"
    return repr(v)


def _pair_or_int(val: Any) -> str:
    if isinstance(val, (tuple, list)):
        if len(val) == 2 and val[0] == val[1]:
            return str(val[0])
        return "(list " + " ".join(str(x) for x in val) + ")"
    return str(val)


def _emit_leaf_module_ctor(mod: nn.Module) -> str:
    if isinstance(mod, nn.Linear):
        bias = "#t" if mod.bias is not None else "#f"
        return f"(Linear {mod.in_features} {mod.out_features} 'bias {bias})"
    if isinstance(mod, nn.Conv1d):
        bias = "#t" if mod.bias is not None else "#f"
        return (
            f"(Conv1d {mod.in_channels} {mod.out_channels} {mod.kernel_size[0]} "
            f"{mod.stride[0]} {mod.padding[0]} 'dilation {mod.dilation[0]} 'groups {mod.groups} 'bias {bias})"
        )
    if isinstance(mod, nn.Conv2d):
        bias = "#t" if mod.bias is not None else "#f"
        return (
            f"(Conv2d {mod.in_channels} {mod.out_channels} {_pair_or_int(mod.kernel_size)} "
            f"{_pair_or_int(mod.stride)} {_pair_or_int(mod.padding)} "
            f"'dilation {_pair_or_int(mod.dilation)} 'groups {mod.groups} 'bias {bias})"
        )
    if isinstance(mod, nn.Conv3d):
        bias = "#t" if mod.bias is not None else "#f"
        return (
            f"(Conv3d {mod.in_channels} {mod.out_channels} {_pair_or_int(mod.kernel_size)} "
            f"{_pair_or_int(mod.stride)} {_pair_or_int(mod.padding)} "
            f"'dilation {_pair_or_int(mod.dilation)} 'groups {mod.groups} 'bias {bias})"
        )
    if isinstance(mod, nn.ConvTranspose2d):
        bias = "#t" if mod.bias is not None else "#f"
        return (
            f"(ConvTranspose2d {mod.in_channels} {mod.out_channels} {_pair_or_int(mod.kernel_size)} "
            f"{_pair_or_int(mod.stride)} {_pair_or_int(mod.padding)} {_pair_or_int(mod.output_padding)} 'bias {bias})"
        )
    if isinstance(mod, nn.Embedding):
        return f"(Embedding {mod.num_embeddings} {mod.embedding_dim})"
    if isinstance(mod, nn.Dropout):
        return f"(Dropout {mod.p})"
    if isinstance(mod, nn.ReLU):
        return "(ReLU)"
    if isinstance(mod, nn.LeakyReLU):
        return f"(LeakyReLU {mod.negative_slope})"
    if isinstance(mod, nn.GELU):
        return "(GELU)"
    if isinstance(mod, nn.SiLU):
        return "(SiLU)"
    if isinstance(mod, nn.ELU):
        return f"(ELU {mod.alpha})"
    if isinstance(mod, nn.Tanh):
        return "(Tanh)"
    if isinstance(mod, nn.Sigmoid):
        return "(Sigmoid)"
    if isinstance(mod, nn.Softmax):
        return f"(Softmax {mod.dim if mod.dim is not None else -1})"
    if isinstance(mod, nn.LogSoftmax):
        return f"(LogSoftmax {mod.dim if mod.dim is not None else -1})"
    if isinstance(mod, nn.Softplus):
        return "(Softplus)"
    if isinstance(mod, nn.Identity):
        return "(Identity)"
    if isinstance(mod, nn.Flatten):
        return f"(Flatten {mod.start_dim} {mod.end_dim})"
    if isinstance(mod, nn.MaxPool1d):
        return f"(MaxPool1d {mod.kernel_size} {mod.stride} {mod.padding})"
    if isinstance(mod, nn.AvgPool1d):
        return f"(AvgPool1d {mod.kernel_size} {mod.stride} {mod.padding})"
    if isinstance(mod, nn.MaxPool2d):
        return f"(MaxPool2d {_pair_or_int(mod.kernel_size)} {_pair_or_int(mod.stride)} {_pair_or_int(mod.padding)})"
    if isinstance(mod, nn.AvgPool2d):
        return f"(AvgPool2d {_pair_or_int(mod.kernel_size)} {_pair_or_int(mod.stride)} {_pair_or_int(mod.padding)})"
    if isinstance(mod, nn.AdaptiveAvgPool2d):
        return f"(AdaptiveAvgPool2d {_pair_or_int(mod.output_size)})"
    if isinstance(mod, nn.LayerNorm):
        sh = "(list " + " ".join(str(x) for x in mod.normalized_shape) + ")"
        return f"(LayerNorm {sh} 'eps {mod.eps})"
    if isinstance(mod, nn.BatchNorm1d):
        mom = mod.momentum if mod.momentum is not None else 0.1
        return f"(BatchNorm1d {mod.num_features} 'momentum {mom} 'eps {mod.eps})"
    if isinstance(mod, nn.BatchNorm2d):
        mom = mod.momentum if mod.momentum is not None else 0.1
        return f"(BatchNorm2d {mod.num_features} 'momentum {mom} 'eps {mod.eps})"
    if isinstance(mod, nn.GroupNorm):
        return f"(GroupNorm {mod.num_groups} {mod.num_channels} 'eps {mod.eps})"
    raise NotImplementedError(f"fx2litorch: unsupported leaf module type {type(mod).__name__}")


def _emit_fx_function(fn: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any], env: Dict[fx.Node, str]) -> str:
    fv = lambda x: _fmt_val(x, env)
    if fn in (operator.add, torch.add):
        return f"(+ {fv(args[0])} {fv(args[1])})"
    if fn in (operator.sub, torch.sub):
        return f"(- {fv(args[0])} {fv(args[1])})"
    if fn in (operator.mul, torch.mul):
        return f"(* {fv(args[0])} {fv(args[1])})"
    if fn in (operator.truediv, torch.div):
        return f"(/ {fv(args[0])} {fv(args[1])})"
    if fn in (operator.floordiv,):
        return f"(// {fv(args[0])} {fv(args[1])})"
    if fn in (operator.matmul, torch.matmul):
        return f"(@ {fv(args[0])} {fv(args[1])})"
    if fn in (operator.pow, torch.pow):
        return f"(** {fv(args[0])} {fv(args[1])})"
    if fn == operator.neg:
        return f"(- {fv(args[0])})"
    if fn == operator.getitem:
        obj, sl = args[0], args[1]
        items = list(sl) if isinstance(sl, tuple) else [sl]
        if any(isinstance(x, slice) for x in items) or len(items) > 1:
            spec = " ".join(fv(x) for x in items)
            return f"({fv(obj)} (list '%slice-spec {spec}))"
        return f"(py-ref {fv(obj)} {fv(sl)})"

    # torch.nn.functional ops
    if fn == F.relu:
        return f"(nn-relu {fv(args[0])})"
    if fn == F.gelu:
        return f"(nn-gelu {fv(args[0])})"
    if fn == F.silu:
        return f"(nn-silu {fv(args[0])})"
    if fn == F.sigmoid or fn == torch.sigmoid:
        return f"(nn-sigmoid {fv(args[0])})"
    if fn == F.tanh or fn == torch.tanh:
        return f"(nn-tanh {fv(args[0])})"
    if fn == F.leaky_relu:
        ns = kwargs.get("negative_slope", args[1] if len(args) > 1 else 0.01)
        return f"(nn-leaky-relu {fv(args[0])} {fv(ns)})"
    if fn == F.softmax or fn == torch.softmax:
        d = kwargs.get("dim", args[1] if len(args) > 1 else -1)
        return f"(nn-softmax {fv(args[0])} {fv(d)})"
    if fn == F.log_softmax:
        d = kwargs.get("dim", args[1] if len(args) > 1 else -1)
        return f"(nn-log-softmax {fv(args[0])} {fv(d)})"
    if fn == F.dropout:
        p = kwargs.get("p", args[1] if len(args) > 1 else 0.5)
        tr = kwargs.get("training", args[2] if len(args) > 2 else True)
        return f"(nn-dropout {fv(args[0])} {fv(p)} {fv(tr)})"
    if fn == F.max_pool2d:
        ks = kwargs.get("kernel_size", args[1])
        st = kwargs.get("stride", args[2] if len(args) > 2 else ks)
        pd = kwargs.get("padding", args[3] if len(args) > 3 else 0)
        return f"(nn-max-pool2d {fv(args[0])} {fv(ks)} {fv(st)} {fv(pd)})"
    if fn == F.avg_pool2d:
        ks = kwargs.get("kernel_size", args[1])
        st = kwargs.get("stride", args[2] if len(args) > 2 else ks)
        pd = kwargs.get("padding", args[3] if len(args) > 3 else 0)
        return f"(nn-avg-pool2d {fv(args[0])} {fv(ks)} {fv(st)} {fv(pd)})"
    if fn == F.adaptive_avg_pool2d:
        osz = kwargs.get("output_size", args[1])
        return f"(nn-adaptive-avg-pool2d {fv(args[0])} {fv(osz)})"
    if fn == F.scaled_dot_product_attention:
        mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
        causal = kwargs.get("is_causal", args[5] if len(args) > 5 else False)
        return f"(nn-scaled-dot-product-attention {fv(args[0])} {fv(args[1])} {fv(args[2])} {fv(mask)} {fv(causal)})"
    if fn == torch.flatten:
        sd = kwargs.get("start_dim", args[1] if len(args) > 1 else 0)
        ed = kwargs.get("end_dim", args[2] if len(args) > 2 else -1)
        return f"(tensor-flatten {fv(args[0])} {fv(sd)} {fv(ed)})"
    if fn == torch.cat:
        dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
        return f"(tensor-cat {fv(args[0])} {fv(dim)})"
    if fn == torch.stack:
        dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
        return f"(tensor-stack {fv(args[0])} {fv(dim)})"
    if fn in (torch.mean, torch.sum):
        lt = "tensor-mean" if fn == torch.mean else "tensor-sum"
        dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
        kd = kwargs.get("keepdim", args[2] if len(args) > 2 else False)
        if dim is not None:
            return f"({lt} {fv(args[0])} {fv(dim)} {fv(kd)})"
        return f"({lt} {fv(args[0])})"
    if fn == torch.clamp:
        lo = kwargs.get("min", args[1] if len(args) > 1 else None)
        hi = kwargs.get("max", args[2] if len(args) > 2 else None)
        return f"(tensor-clamp {fv(args[0])} {fv(lo)} {fv(hi)})"

    # Unary torch math
    for torch_fn, lt_name in [
        (torch.sin, "sin"), (torch.cos, "cos"), (torch.exp, "exp"),
        (torch.log, "log"), (torch.sqrt, "sqrt"), (torch.rsqrt, "rsqrt"),
        (torch.abs, "abs"),
    ]:
        if fn == torch_fn:
            return f"({lt_name} {fv(args[0])})"

    raise NotImplementedError(f"fx2litorch: unsupported call_function {fn}")


def _emit_fx_method(method: str, args: Tuple[Any, ...], kwargs: Dict[str, Any], env: Dict[fx.Node, str]) -> str:
    fv = lambda x: _fmt_val(x, env)
    obj = fv(args[0])
    rest = args[1:]
    if method in ("view", "reshape", "permute", "expand", "repeat"):
        if len(rest) == 1 and isinstance(rest[0], (tuple, list)):
            sh = fv(rest[0])
        else:
            sh = "(list " + " ".join(fv(x) for x in rest) + ")"
        return f"({obj} '{method} {sh})"
    if method == "transpose":
        return f"({obj} 'transpose {fv(rest[0])} {fv(rest[1])})"
    if method == "contiguous":
        return f"({obj} 'contiguous)"
    if method == "flatten":
        sd = kwargs.get("start_dim", rest[0] if len(rest) > 0 else 0)
        ed = kwargs.get("end_dim", rest[1] if len(rest) > 1 else -1)
        return f"({obj} 'flatten {fv(sd)} {fv(ed)})"
    if method == "squeeze":
        return f"({obj} 'squeeze {fv(rest[0])})" if rest else f"({obj} 'squeeze)"
    if method == "unsqueeze":
        return f"({obj} 'unsqueeze {fv(rest[0])})"
    if method == "size":
        return f"({obj} 'size {fv(rest[0])})" if rest else f"({obj} 'shape)"
    if method in ("mean", "sum"):
        dim = kwargs.get("dim", rest[0] if len(rest) > 0 else None)
        kd = kwargs.get("keepdim", rest[1] if len(rest) > 1 else False)
        if dim is not None:
            return f"({obj} '{method} {fv(dim)} {fv(kd)})"
        return f"({obj} '{method})"
    if method in ("chunk", "split"):
        dim = kwargs.get("dim", rest[1] if len(rest) > 1 else 0)
        return f"({obj} '{method} {fv(rest[0])} {fv(dim)})"
    if method == "softmax":
        dim = kwargs.get("dim", rest[0] if len(rest) > 0 else -1)
        return f"(nn-softmax {obj} {fv(dim)})"
    if method in ("relu", "gelu", "silu", "sigmoid", "tanh", "abs", "exp", "log", "sqrt", "rsqrt", "t", "clone", "detach"):
        return f"({obj} '{method})"
    raise NotImplementedError(f"fx2litorch: unsupported call_method '{method}'")


def export_fx_to_litorch(
    model: nn.Module,
    out_scm: Optional[str] = None,
    out_safetensors: Optional[str] = None,
    class_name: Optional[str] = None,
) -> str:
    """Symbolically trace `model` with `torch.fx` and emit LiTorch `Module` code (+ optional `.safetensors`)."""
    gm = fx.symbolic_trace(model)
    cls = class_name or model.__class__.__name__
    named_mods = dict(gm.named_modules())

    # Collect referenced leaf modules & get_attr tensors/params
    mod_fields: List[Tuple[str, str, nn.Module]] = []  # (field_sym, orig_target, mod_obj)
    seen_targets: Dict[str, str] = {}
    attr_fields: List[Tuple[str, str, torch.Tensor]] = []  # (field_sym, orig_target, tensor)
    seen_attrs: Dict[str, str] = {}

    for node in gm.graph.nodes:
        if node.op == "call_module":
            tgt = str(node.target)
            if tgt not in seen_targets:
                fsym = f"m_{_sanitize(tgt)}"
                seen_targets[tgt] = fsym
                mod_fields.append((fsym, tgt, named_mods[tgt]))
        elif node.op == "get_attr":
            tgt = str(node.target)
            if tgt not in seen_attrs:
                fsym = f"p_{_sanitize(tgt)}"
                seen_attrs[tgt] = fsym
                # Resolve attribute on gm
                cur: Any = gm
                for part in tgt.split("."):
                    cur = getattr(cur, part)
                attr_fields.append((fsym, tgt, cur))

    # Build forward pass `let*` bindings
    env: Dict[fx.Node, str] = {}
    inputs: List[str] = []
    bindings: List[str] = []
    ret_expr = "'()"

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            env[node] = _sanitize(node.name)
            inputs.append(env[node])
        elif node.op == "call_module":
            vname = _sanitize(node.name)
            env[node] = vname
            fsym = seen_targets[str(node.target)]
            call_args = " ".join(_fmt_val(a, env) for a in node.args)
            bindings.append(f"({vname} ({fsym} {call_args}))")
        elif node.op == "get_attr":
            vname = _sanitize(node.name)
            env[node] = vname
            bindings.append(f"({vname} {seen_attrs[str(node.target)]})")
        elif node.op == "call_function":
            vname = _sanitize(node.name)
            env[node] = vname
            expr = _emit_fx_function(node.target, node.args, node.kwargs, env)
            bindings.append(f"({vname} {expr})")
        elif node.op == "call_method":
            vname = _sanitize(node.name)
            env[node] = vname
            expr = _emit_fx_method(str(node.target), node.args, node.kwargs, env)
            bindings.append(f"({vname} {expr})")
        elif node.op == "output":
            ret_expr = _fmt_val(node.args[0], env)

    all_field_syms = [f for f, _, _ in mod_fields] + [f for f, _, _ in attr_fields]
    ctor_sets = [f"(setq {fsym} {_emit_leaf_module_ctor(m)})" for fsym, _, m in mod_fields]
    for fsym, _, ten in attr_fields:
        sh = "(list " + " ".join(str(s) for s in ten.shape) + ")"
        ctor_sets.append(f"(setq {fsym} (tensor-zeros {sh} 'requires-grad #t))")

    # Weight loader method matching PyTorch state_dict keys
    load_stmts = ["(let ((sd (safetensors-load path)))"]
    load_stmts.append("  (no-grad")
    for fsym, orig_tgt, _ in mod_fields:
        load_stmts.append(f'    (py-load-field-weights! {fsym} sd "{orig_tgt}")')
    for fsym, orig_tgt, _ in attr_fields:
        load_stmts.append(f'    (when (dict-has? sd "{orig_tgt}") ({fsym} \'copy! (dict-ref sd "{orig_tgt}")))')
    load_stmts.append("  ) self)")

    lines = [
        f";; Exported from PyTorch `torch.fx` ({model.__class__.__name__}) by fx2litorch.py",
        '(import "py_compat")',
        "",
        f"(define-class {cls} (Module)",
        f"  (fields {' '.join(all_field_syms)})",
        "  (constructor ()",
    ]
    for s in ctor_sets:
        lines.append(f"    {s}")
    lines[-1] += ")"

    if mod_fields:
        lines.append(f"  (method (submodules) (list {' '.join(f for f, _, _ in mod_fields)}))")
    if attr_fields:
        lines.append(f"  (method (own-parameters) (list {' '.join(f for f, _, _ in attr_fields)}))")
        lines.append("  (method (move-own-parameters! dev)")
        for f, _, _ in attr_fields:
            lines.append(f"    (setq {f} (%nn-leaf-tensor {f} dev))")
        lines.append("    self)")

    lines.append("  (method (load-safetensors! path)")
    for ls in load_stmts:
        lines.append(f"    {ls}")
    lines[-1] += ")"

    lines.append(f"  (method (forward {' '.join(inputs)})")
    if bindings:
        lines.append("    (let* (" + "\n           ".join(bindings) + ")")
        lines.append(f"      {ret_expr})))")
    else:
        lines.append(f"    {ret_expr}))")

    code = "\n".join(lines) + "\n"

    if out_scm:
        with open(out_scm, "w", encoding="utf-8") as f:
            f.write(code)
    if out_safetensors:
        sd = {k: v for k, v in gm.state_dict().items()}
        save_safetensors(sd, out_safetensors)

    return code


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a torch.fx-traceable PyTorch nn.Module + weights to LiTorch.")
    parser.add_argument("target", help="Python file and factory callable, e.g. my_model.py:build_model")
    parser.add_argument("-o", "--output", help="Output .scm file path (default: stdout)")
    parser.add_argument("-w", "--weights", help="Optional output .safetensors file path")
    parser.add_argument("--class-name", help="Override generated LiTorch class name")
    args = parser.parse_args()

    if ":" not in args.target:
        parser.error("target must be of the form path/to/file.py:factory_fn")
    fpath, fn_name = args.target.rsplit(":", 1)
    spec = importlib.util.spec_from_file_location("_fx_target", fpath)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    factory = getattr(mod, fn_name)
    model = factory() if callable(factory) else factory

    code = export_fx_to_litorch(
        model,
        out_scm=args.output,
        out_safetensors=args.weights,
        class_name=args.class_name,
    )
    if not args.output:
        sys.stdout.write(code)


if __name__ == "__main__":
    main()
