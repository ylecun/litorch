#!/usr/bin/env python3
"""
scripts/triton_py_to_sexpr.py — Stdlib-only @triton.jit Python -> LiTorch S-expr AST

Used on Apple Silicon Metal (MPS) ONLY on cold cache misses for raw `define-triton-py`
kernels (zero third-party Python packages required — uses only Python built-in `ast`).
`define-triton` and `define-triton-fused` compile directly in pure LiTorch Scheme
without invoking this script.
"""

import ast
import sys


DTYPE_MAP = {
    "float32": "tl-float32",
    "fp32": "tl-float32",
    "float16": "tl-float16",
    "fp16": "tl-float16",
    "bfloat16": "tl-bfloat16",
    "bf16": "tl-bfloat16",
    "float64": "tl-float64",
    "int64": "tl-int64",
    "int32": "tl-int32",
    "int16": "tl-int16",
    "int8": "tl-int8",
    "uint8": "tl-uint8",
    "int1": "tl-int1",
}


def emit_slice_dim(node):
    if isinstance(node, ast.Slice) and node.lower is None and node.upper is None:
        return "'all"
    if isinstance(node, ast.Constant) and node.value is None:
        return "'newaxis"
    return emit_expr(node)


def emit_expr(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return "#t" if node.value else "#f"
        if isinstance(node.value, (int, float)):
            return repr(node.value)
        if node.value is None:
            return "'newaxis"
        raise ValueError(f"Unsupported constant: {node.value!r}")

    if isinstance(node, ast.Name):
        return node.id

    if isinstance(node, (ast.List, ast.Tuple)):
        return "(tuple " + " ".join(emit_expr(e) for e in node.elts) + ")"

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            if (isinstance(node.operand, ast.Call)
                    and isinstance(node.operand.func, ast.Name)
                    and node.operand.func.id == "float"
                    and node.operand.args
                    and isinstance(node.operand.args[0], ast.Constant)
                    and str(node.operand.args[0].value).lower() == "inf"):
                return "-inf"
            return f"(- {emit_expr(node.operand)})"
        if isinstance(node.op, (ast.Not, ast.Invert)):
            return f"(not {emit_expr(node.operand)})"
        if isinstance(node.op, ast.UAdd):
            return emit_expr(node.operand)

    if isinstance(node, ast.BinOp):
        op_map = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.FloorDiv: "//",
            ast.Mod: "%",
            ast.Pow: "**",
            ast.BitAnd: "&",
            ast.BitOr: "|",
            ast.BitXor: "^",
            ast.LShift: "<<",
            ast.RShift: ">>",
        }
        for cls, sym in op_map.items():
            if isinstance(node.op, cls):
                return f"({sym} {emit_expr(node.left)} {emit_expr(node.right)})"

    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        cmp_map = {
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
            ast.Eq: "==",
            ast.NotEq: "!=",
        }
        for cls, sym in cmp_map.items():
            if isinstance(node.ops[0], cls):
                return f"({sym} {emit_expr(node.left)} {emit_expr(node.comparators[0])})"

    if isinstance(node, ast.IfExp):
        return f"(tl-where {emit_expr(node.test)} {emit_expr(node.body)} {emit_expr(node.orelse)})"

    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id == "tl":
            return DTYPE_MAP.get(node.attr, "tl-" + node.attr.replace("_", "-"))
        return f"(attr {emit_expr(node.value)} {node.attr})"

    if isinstance(node, ast.Subscript):
        sl = node.slice
        if isinstance(sl, ast.Tuple):
            dims = " ".join(emit_slice_dim(d) for d in sl.elts)
        else:
            dims = emit_slice_dim(sl)
        return f"(slice {emit_expr(node.value)} {dims})"

    if isinstance(node, ast.Call):
        # float('inf') / float('-inf') / float('nan')
        if isinstance(node.func, ast.Name) and node.func.id == "float" and len(node.args) == 1:
            if isinstance(node.args[0], ast.Constant):
                s = str(node.args[0].value).lower()
                if s in ("inf", "+inf"):
                    return "+inf"
                if s == "-inf":
                    return "-inf"
                if s == "nan":
                    return "nan"
        # expr.to(dtype)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "to" and len(node.args) == 1:
            return f"(tl-cast {emit_expr(node.func.value)} {emit_expr(node.args[0])})"
        # tl.<fn>(...)
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "tl":
            fn = "tl-" + node.func.attr.replace("_", "-")
            parts = [emit_expr(a) for a in node.args]
            for kw in node.keywords:
                parts.append(f"'{kw.arg}")
                parts.append(emit_expr(kw.value))
            return "(" + " ".join([fn] + parts) + ")"
        # Helper calls (_lt_tanh, _lt_gelu, _lt_softplus)
        if isinstance(node.func, ast.Name):
            parts = [emit_expr(a) for a in node.args]
            return "(" + " ".join([node.func.id] + parts) + ")"

    raise ValueError(f"Unsupported AST expression: {ast.dump(node)}")


def emit_stmt(stmt):
    if isinstance(stmt, ast.Pass):
        return None
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        return f"(define {stmt.targets[0].id} {emit_expr(stmt.value)})"
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
        op_s = emit_expr(ast.BinOp(left=ast.Name(id=stmt.target.id), op=stmt.op, right=stmt.value))
        return f"(set! {stmt.target.id} {op_s})"
    if isinstance(stmt, ast.Expr):
        return emit_expr(stmt.value)
    if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
        if isinstance(stmt.iter, ast.Call) and isinstance(stmt.iter.func, ast.Name) and stmt.iter.func.id == "range":
            rargs = " ".join(emit_expr(a) for a in stmt.iter.args)
            body = " ".join(x for x in (emit_stmt(s) for s in stmt.body) if x)
            return f"(for ({stmt.target.id} {rargs}) {body})"
    if isinstance(stmt, ast.If):
        t_body = "(begin " + " ".join(x for x in (emit_stmt(s) for s in stmt.body) if x) + ")"
        if stmt.orelse:
            f_body = "(begin " + " ".join(x for x in (emit_stmt(s) for s in stmt.orelse) if x) + ")"
            return f"(if {emit_expr(stmt.test)} {t_body} {f_body})"
        return f"(when {emit_expr(stmt.test)} {t_body})"
    raise ValueError(f"Unsupported AST statement: {ast.dump(stmt)}")


def main():
    if len(sys.argv) < 3:
        print("Usage: triton_py_to_sexpr.py <src.py> <kernel_name>", file=sys.stderr)
        sys.exit(2)
    src_path, kname = sys.argv[1], sys.argv[2]
    with open(src_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=src_path)
    target_fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == kname:
            target_fn = node
            break
    if target_fn is None:
        print(f"Kernel function '{kname}' not found in {src_path}", file=sys.stderr)
        sys.exit(1)
    stmts = [x for x in (emit_stmt(s) for s in target_fn.body) if x]
    print("(" + "\n ".join(stmts) + ")")


if __name__ == "__main__":
    main()
