#!/usr/bin/env python3
"""
torch2litorch.py — PyTorch (Python AST) -> LiTorch (Scheme) Translator

Translates idiomatic PyTorch Python code (models, nn.Module subclasses, tensor
math, functional ops, optimizers, training loops, with torch.no_grad(), loops,
comprehensions, slicing, f-strings, etc.) into clean, runnable LiTorch code.

Usage:
  python3 scripts/torch2litorch.py input.py                  # print to stdout
  python3 scripts/torch2litorch.py input.py -o output.scm    # write to file
  python3 scripts/torch2litorch.py -e "import torch; ..."    # inline snippet
"""

import argparse
import ast
import sys
from typing import Dict, List, Optional, Set, Tuple


# ==================== Mapping Tables ====================

DTYPE_MAP = {
    "float": "'float32",
    "float32": "'float32",
    "float64": "'float64",
    "double": "'float64",
    "float16": "'float16",
    "half": "'float16",
    "bfloat16": "'bfloat16",
    "int": "'int32",
    "int32": "'int32",
    "int64": "'int64",
    "long": "'int64",
    "int16": "'int16",
    "short": "'int16",
    "int8": "'int8",
    "uint8": "'uint8",
    "bool": "'bool",
    "complex64": "'complex64",
    "complex128": "'complex128",
}

# PyTorch nn.* class names -> LiTorch nnlib / py_compat class names
NN_MODULE_CLASSES = {
    "Linear", "Conv1d", "Conv2d", "Conv3d", "ConvTranspose2d",
    "Embedding", "Dropout",
    "ReLU", "LeakyReLU", "GELU", "SiLU", "ELU", "Tanh", "Sigmoid",
    "Softmax", "LogSoftmax", "Softplus",
    "MaxPool1d", "AvgPool1d", "MaxPool2d", "AvgPool2d",
    "AdaptiveAvgPool2d", "MaxPool3d", "AvgPool3d",
    "LayerNorm", "RMSNorm", "BatchNorm1d", "BatchNorm2d", "GroupNorm",
    "Sequential", "ModuleList", "Identity", "Flatten",
    "MultiheadAttention", "MultiHeadAttention",
    "MSELoss", "CrossEntropyLoss", "L1Loss", "SmoothL1Loss",
    "NLLLoss", "BCELoss", "BCEWithLogitsLoss", "KLDivLoss",
}

# torch.<fn>(x) unary math ops
TORCH_UNARY_OPS = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "exp": "exp",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "sqrt": "sqrt",
    "rsqrt": "rsqrt",
    "abs": "abs",
    "floor": "floor",
    "ceil": "ceil",
    "round": "round",
    "sigmoid": "nn-sigmoid",
    "relu": "nn-relu",
    "neg": "-",
}

# math.<fn> ops
MATH_OPS = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "atan2": "atan2",
    "exp": "exp",
    "log": "log",
    "sqrt": "sqrt",
    "floor": "floor",
    "ceil": "ceil",
    "fabs": "abs",
    "pow": "**",
}

# Tensor zero-arg methods in PyTorch -> LiTorch method symbols
TENSOR_ZERO_ARG_METHODS = {
    "item": "item",
    "tolist": "->list",
    "detach": "detach",
    "clone": "clone",
    "contiguous": "contiguous",
    "is_contiguous": "contiguous?",
    "t": "t",
    "numel": "numel",
    "backward": "backward!",
    "retain_grad": "retain-grad!",
    "zero_": "zero!",
    "abs": "abs",
    "exp": "exp",
    "log": "log",
    "sqrt": "sqrt",
    "rsqrt": "rsqrt",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "tanh": "tanh",
    "sigmoid": "sigmoid",
    "relu": "relu",
    "gelu": "gelu",
    "silu": "silu",
    "elu": "elu",
    "softplus": "softplus",
    "floor": "floor",
    "ceil": "ceil",
    "round": "round",
    "all": "all",
    "any": "any",
    "nonzero": "nonzero",
    "trace": "trace",
    "conj": "conj",
    "real": "real",
    "imag": "imag",
    "angle": "angle",
}

# Tensor dtype/device cast convenience methods
TENSOR_CAST_METHODS = {
    "float": "'float32",
    "double": "'float64",
    "half": "'float16",
    "bfloat16": "'bfloat16",
    "long": "'int64",
    "int": "'int32",
    "short": "'int16",
    "bool": "'bool",
    "cpu": "'cpu",
    "cuda": "'cuda",
    "xpu": "'xpu",
}

# Tensor property attributes -> LiTorch method calls
TENSOR_PROPS = {
    "shape": "shape",
    "ndim": "ndim",
    "dtype": "dtype",
    "device": "device",
    "grad": "grad",
    "T": "t",
    "requires_grad": "requires-grad?",
}


def scheme_str(s: str) -> str:
    escaped = (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
    )
    return f'"{escaped}"'


def indent_block(lines: List[str], spaces: int = 2) -> str:
    pad = " " * spaces
    out = []
    for line in lines:
        for sub in line.splitlines():
            out.append((pad + sub) if sub else "")
    return "\n".join(out)


def is_simple_slice_bound(node: Optional[ast.AST]) -> bool:
    if node is None:
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int)
    return False


def format_simple_slice_bound(node: Optional[ast.AST]) -> str:
    if node is None:
        return ""
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return f"-{node.operand.value}"
    raise ValueError("not simple")


class TorchToLiTorchTranslator:
    """AST-based PyTorch Python -> LiTorch Scheme translator."""

    def __init__(self) -> None:
        self.aliases: Dict[str, str] = {}
        self.from_imports: Dict[str, Tuple[str, str]] = {}
        self.user_module_classes: Set[str] = set()
        self.uses_nnlib: bool = False
        self.uses_py_compat: bool = False
        self.warnings: List[str] = []
        self._tmp_counter: int = 0
        # Current class/method context
        self._cur_class: Optional[str] = None
        self._cur_class_is_module: bool = False
        self._cur_class_fields: Set[str] = set()
        self._in_function: bool = False
        self._uses_early_return: bool = False

    def _fresh(self, prefix: str = "%t") -> str:
        self._tmp_counter += 1
        return f"{prefix}{self._tmp_counter}"

    def _warn(self, msg: str) -> None:
        self.warnings.append(msg)

    # ---- Top-level Entry ----

    def translate(self, source: str, include_header: bool = True) -> str:
        tree = ast.parse(source)

        # Pass 1: discover import aliases & user-defined nn.Module subclasses
        self._scan_module(tree)

        # Pre-declare module-scope variables first assigned inside top-level loops/if/with blocks
        direct_defs: Set[str] = set()
        nested_vars: List[str] = []
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
                direct_defs.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    self._collect_target_names(t, direct_defs.add)
            elif isinstance(stmt, ast.AnnAssign):
                self._collect_target_names(stmt.target, direct_defs.add)
            elif isinstance(stmt, (ast.For, ast.While, ast.If, ast.With, ast.Try)):
                for v in self._collect_local_vars([stmt]):
                    if v not in direct_defs and v not in nested_vars:
                        nested_vars.append(v)

        # Pass 2: emit top-level statements
        body_forms: List[str] = [f"(define {v} #f)" for v in nested_vars]
        for stmt in tree.body:
            emitted = self.emit_stmt(stmt, top_level=True)
            if emitted:
                body_forms.append(emitted)

        header: List[str] = []
        if include_header:
            header.append(";; Translated from PyTorch (Python) to LiTorch by torch2litorch.py")
            if self.uses_py_compat:
                header.append('(import "py_compat")')
            elif self.uses_nnlib:
                header.append('(import "nnlib")')
            if self.warnings:
                header.append(";; Translator notes:")
                for w in self.warnings:
                    header.append(f";;   - {w}")
            header.append("")

        return "\n".join(header) + "\n\n".join(body_forms) + "\n"

    def _scan_module(self, tree: ast.Module) -> None:
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    asname = alias.asname or alias.name.split(".")[0]
                    self.aliases[asname] = alias.name
                    if alias.name.startswith("torch"):
                        self.uses_nnlib = True
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith("torch"):
                    self.uses_nnlib = True
                for alias in node.names:
                    asname = alias.asname or alias.name
                    self.from_imports[asname] = (mod, alias.name)
                    if mod == "torch" and alias.name == "nn":
                        self.aliases[asname] = "torch.nn"
                    elif mod == "torch.nn" and alias.name == "functional":
                        self.aliases[asname] = "torch.nn.functional"
                    elif mod == "torch" and alias.name == "optim":
                        self.aliases[asname] = "torch.optim"

        # Identify Module subclasses (two passes to catch subclassing another user Module)
        for _ in range(2):
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    if self._is_module_subclass(node):
                        self.user_module_classes.add(node.name)
                        self.uses_nnlib = True

    def _resolve_dotted(self, node: ast.AST) -> Optional[str]:
        """Resolve an Attribute/Name chain to a canonical dotted path using import aliases."""
        parts: List[str] = []
        cur = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            root = cur.id
            if root in self.aliases:
                parts.append(self.aliases[root])
            elif root in self.from_imports:
                mod, name = self.from_imports[root]
                parts.append(f"{mod}.{name}" if mod else name)
            else:
                parts.append(root)
            parts.reverse()
            return ".".join(parts)
        return None

    def _is_module_subclass(self, cls: ast.ClassDef) -> bool:
        for base in cls.bases:
            path = self._resolve_dotted(base)
            if path in ("torch.nn.Module", "nn.Module", "Module") or (
                path in self.user_module_classes
            ):
                return True
        return False

    # ---- Statements ----

    def emit_stmt(self, stmt: ast.AST, top_level: bool = False) -> str:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            return ""
        if isinstance(stmt, ast.Pass):
            return "'()"
        if isinstance(stmt, ast.Expr):
            # Ignore standalone docstrings
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                return ""
            return self.emit_expr(stmt.value)
        if isinstance(stmt, ast.ClassDef):
            return self.emit_class(stmt)
        if isinstance(stmt, ast.FunctionDef):
            return self.emit_function(stmt, is_method=False)
        if isinstance(stmt, ast.Assign):
            return self.emit_assign(stmt, top_level=top_level)
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is None:
                return ""
            fake = ast.Assign(targets=[stmt.target], value=stmt.value)
            return self.emit_assign(fake, top_level=top_level)
        if isinstance(stmt, ast.AugAssign):
            return self.emit_aug_assign(stmt)
        if isinstance(stmt, ast.Return):
            val = self.emit_expr(stmt.value) if stmt.value is not None else "'()"
            if self._uses_early_return:
                self.uses_py_compat = True
                return f"(py-return {val})"
            return val
        if isinstance(stmt, ast.If):
            return self.emit_if(stmt, top_level=top_level)
        if isinstance(stmt, ast.For):
            return self.emit_for(stmt)
        if isinstance(stmt, ast.While):
            return self.emit_while(stmt)
        if isinstance(stmt, ast.With):
            return self.emit_with(stmt)
        if isinstance(stmt, ast.Assert):
            test = self.emit_expr(stmt.test)
            if stmt.msg is not None:
                return f"(assert {test} {self.emit_expr(stmt.msg)})"
            return f"(assert {test})"
        if isinstance(stmt, ast.Break):
            self.uses_py_compat = True
            return "(py-break)"
        if isinstance(stmt, ast.Raise):
            if stmt.exc is not None:
                return f"(error {self.emit_expr(stmt.exc)})"
            return '(error "Python raise")'
        if isinstance(stmt, ast.Try):
            return self.emit_try(stmt)
        self._warn(f"Unsupported statement: {type(stmt).__name__}")
        return f";; UNSUPPORTED: {ast.dump(stmt)}"

    def emit_block(self, stmts: List[ast.AST], top_level: bool = False) -> str:
        forms = [self.emit_stmt(s, top_level=top_level) for s in stmts]
        forms = [f for f in forms if f]
        if not forms:
            return "'()"
        if len(forms) == 1:
            return forms[0]
        return "(begin\n" + indent_block(forms, 2) + ")"

    # ---- Class & nn.Module Emission ----

    def emit_class(self, cls: ast.ClassDef) -> str:
        is_mod = self._is_module_subclass(cls)
        bases: List[str] = []
        for b in cls.bases:
            p = self._resolve_dotted(b)
            if p in ("torch.nn.Module", "nn.Module", "Module"):
                bases.append("Module")
            elif p == "object":
                continue
            else:
                bases.append(self.emit_expr(b))

        # Inspect __init__ to collect fields, submodules, own parameters, buffers
        init_fn: Optional[ast.FunctionDef] = None
        methods: List[ast.FunctionDef] = []
        for item in cls.body:
            if isinstance(item, ast.FunctionDef):
                if item.name == "__init__":
                    init_fn = item
                else:
                    methods.append(item)

        fields_order: List[str] = []
        submodules: List[str] = []
        own_params: List[str] = []
        buffers: List[str] = []

        if init_fn is not None:
            for node in ast.walk(init_fn):
                # self.attr = rhs
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if (
                            isinstance(tgt, ast.Attribute)
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == "self"
                        ):
                            fname = tgt.attr
                            if fname not in fields_order:
                                fields_order.append(fname)
                            kind = self._classify_field_rhs(node.value)
                            if kind == "submodule" and fname not in submodules:
                                submodules.append(fname)
                            elif kind == "param" and fname not in own_params:
                                own_params.append(fname)
                # self.register_buffer("name", tensor)
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "self"
                    and node.func.attr == "register_buffer"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    bname = node.args[0].value
                    if bname not in fields_order:
                        fields_order.append(bname)
                    if bname not in buffers:
                        buffers.append(bname)

        prev_cls = (self._cur_class, self._cur_class_is_module, self._cur_class_fields)
        self._cur_class = cls.name
        self._cur_class_is_module = is_mod
        self._cur_class_fields = set(fields_order)

        lines: List[str] = [f"(define-class {cls.name} ({' '.join(bases)})"]
        if fields_order:
            lines.append(f"  (fields {' '.join(fields_order)})")

        if init_fn is not None:
            lines.append(indent_block([self.emit_constructor(init_fn)], 2))

        if is_mod and submodules:
            # Filter out fields that might be #f at runtime (e.g. conditional downsample = None)
            sub_exprs = " ".join(submodules)
            lines.append(
                f"  (method (submodules)\n"
                f"    (filter (lambda (%m) (is-a? %m Module)) (list {sub_exprs})))"
            )
        if is_mod and own_params:
            lines.append(f"  (method (own-parameters)\n    (list {' '.join(own_params)}))")
            moves = [f"(setq {p} (%nn-leaf-tensor {p} dev))" for p in own_params]
            lines.append(
                "  (method (move-own-parameters! dev)\n"
                + indent_block(moves + ["self"], 4)
                + ")"
            )
        if is_mod and buffers:
            bmoves = [f"(when (tensor? {b}) (setq {b} ({b} 'to dev)))" for b in buffers]
            lines.append(
                "  (method (move-buffers! dev)\n"
                + indent_block(bmoves + ["self"], 4)
                + ")"
            )

        for m in methods:
            lines.append(indent_block([self.emit_function(m, is_method=True)], 2))

        lines[-1] = lines[-1] + ")"
        self._cur_class, self._cur_class_is_module, self._cur_class_fields = prev_cls
        return "\n".join(lines)

    def _classify_field_rhs(self, rhs: ast.AST) -> str:
        if isinstance(rhs, ast.Call):
            path = self._resolve_dotted(rhs.func) or ""
            short = path.split(".")[-1]
            if path in ("torch.nn.Parameter", "nn.Parameter", "Parameter"):
                return "param"
            if path.startswith("torch.nn.") or path.startswith("nn."):
                if short in NN_MODULE_CLASSES:
                    return "submodule"
            if short in NN_MODULE_CLASSES or short in self.user_module_classes:
                return "submodule"
        if isinstance(rhs, ast.IfExp):
            if self._classify_field_rhs(rhs.body) == "submodule" or self._classify_field_rhs(rhs.orelse) == "submodule":
                return "submodule"
        return "field"

    def _emit_arg_defaults(
        self, args_obj: ast.arguments, drop_self: bool = False
    ) -> Tuple[str, List[str]]:
        """Build LiTorch parameter list and default-value bindings for Python function/constructor."""
        pos = list(args_obj.args)
        if drop_self and pos and pos[0].arg == "self":
            pos = pos[1:]
        defaults = list(args_obj.defaults)
        n_req = len(pos) - len(defaults)
        req_names = [a.arg for a in pos[:n_req]]
        opt_pairs = list(zip([a.arg for a in pos[n_req:]], defaults))

        if not opt_pairs and args_obj.vararg is None:
            return f"({' '.join(req_names)})", []

        rest_sym = args_obj.vararg.arg if args_obj.vararg else "%opt"
        if req_names:
            param_spec = f"({' '.join(req_names)} . {rest_sym})"
        else:
            param_spec = rest_sym

        bindings: List[str] = []
        for idx, (name, def_ast) in enumerate(opt_pairs):
            def_s = self.emit_expr(def_ast)
            bindings.append(
                f"({name} (if (> (length {rest_sym}) {idx}) (list-ref {rest_sym} {idx}) {def_s}))"
            )
        return param_spec, bindings

    def emit_constructor(self, fn: ast.FunctionDef) -> str:
        param_spec, opt_binds = self._emit_arg_defaults(fn.args, drop_self=True)
        stmts = [s for s in fn.body if not self._is_super_module_init(s)]
        body_str = self._emit_fn_body(stmts, param_names={a.arg for a in fn.args.args}, opt_binds=opt_binds, is_method=True)
        return f"(constructor {param_spec}\n{indent_block([body_str], 2)})"

    def _is_super_module_init(self, stmt: ast.AST) -> bool:
        if not self._cur_class_is_module:
            return False
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            fn = stmt.value.func
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr == "__init__"
                and isinstance(fn.value, ast.Call)
                and isinstance(fn.value.func, ast.Name)
                and fn.value.func.id == "super"
                and not stmt.value.args
            ):
                return True
        return False

    def emit_function(self, fn: ast.FunctionDef, is_method: bool = False) -> str:
        name = fn.name
        if is_method and name == "__call__":
            name = "call"
        param_spec, opt_binds = self._emit_arg_defaults(fn.args, drop_self=is_method)
        param_names = {a.arg for a in fn.args.args}
        body_str = self._emit_fn_body(fn.body, param_names=param_names, opt_binds=opt_binds, is_method=is_method)
        if is_method:
            if param_spec.startswith("("):
                return f"(method ({name} {param_spec[1:]}\n{indent_block([body_str], 2)})"
            return f"(method ({name} . {param_spec})\n{indent_block([body_str], 2)})"
        if param_spec.startswith("("):
            return f"(define ({name} {param_spec[1:]}\n{indent_block([body_str], 2)})"
        return f"(define ({name} . {param_spec})\n{indent_block([body_str], 2)})"

    def _has_early_return(self, stmts: List[ast.AST]) -> bool:
        """Return True if any `return` appears other than as the final top-level statement."""
        for i, s in enumerate(stmts):
            is_last = i == len(stmts) - 1
            if isinstance(s, ast.Return):
                if not is_last:
                    return True
            else:
                if self._contains_return(s):
                    return True
        return False

    def _contains_return(self, node: ast.AST) -> bool:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Return):
                return True
            if self._contains_return(child):
                return True
        return False

    def _collect_local_vars(self, stmts: List[ast.AST]) -> List[str]:
        """Collect all local variable names assigned in stmts (excluding nested defs/classes)."""
        seen: List[str] = []

        def add(n: str) -> None:
            if n not in seen:
                seen.append(n)

        def walk(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Lambda)):
                return
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    self._collect_target_names(t, add)
            elif isinstance(node, ast.AnnAssign):
                self._collect_target_names(node.target, add)
            elif isinstance(node, ast.AugAssign):
                self._collect_target_names(node.target, add)
            for child in ast.iter_child_nodes(node):
                if not isinstance(child, (ast.FunctionDef, ast.ClassDef, ast.Lambda)):
                    walk(child)

        for s in stmts:
            walk(s)
        return seen

    def _collect_target_names(self, tgt: ast.AST, add) -> None:
        if isinstance(tgt, ast.Name):
            add(tgt.id)
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            for e in tgt.elts:
                self._collect_target_names(e, add)

    def _emit_fn_body(
        self,
        stmts: List[ast.AST],
        param_names: Set[str],
        opt_binds: List[str],
        is_method: bool,
    ) -> str:
        # Strip leading docstring
        if stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant) and isinstance(stmts[0].value.value, str):
            stmts = stmts[1:]

        prev_in_fn = self._in_function
        prev_early = self._uses_early_return
        self._in_function = True
        early = self._has_early_return(stmts)
        self._uses_early_return = early

        # Try clean `let*` emission when body is a linear sequence of `x = expr` + optional final return!
        if not early and self._is_linear_let_body(stmts, is_method):
            binds = list(opt_binds)
            for s in stmts[:-1]:
                assert isinstance(s, ast.Assign)
                t = s.targets[0]
                assert isinstance(t, ast.Name)
                binds.append(f"({t.id} {self.emit_expr(s.value)})")
            last = stmts[-1] if stmts else None
            if isinstance(last, ast.Return):
                tail = self.emit_expr(last.value) if last.value is not None else "'()"
            elif isinstance(last, ast.Assign) and isinstance(last.targets[0], ast.Name):
                binds.append(f"({last.targets[0].id} {self.emit_expr(last.value)})")
                tail = last.targets[0].id
            elif last is not None:
                tail = self.emit_stmt(last)
            else:
                tail = "'()"
            self._in_function = prev_in_fn
            self._uses_early_return = prev_early
            if not binds:
                return tail
            return "(let* (" + "\n       ".join(binds) + ")\n" + indent_block([tail], 2) + ")"

        # General imperative body with local variable bindings
        local_vars = [
            v
            for v in self._collect_local_vars(stmts)
            if v not in param_names and not (is_method and v in self._cur_class_fields)
        ]
        forms = [self.emit_stmt(s) for s in stmts]
        forms = [f for f in forms if f]
        if not forms:
            forms = ["'()"]

        self._in_function = prev_in_fn
        self._uses_early_return = prev_early

        inner = forms[0] if len(forms) == 1 else "\n".join(forms)
        if early:
            self.uses_py_compat = True
            inner = f"(py-with-return (lambda ()\n{indent_block(forms, 2)}))"

        all_binds = list(opt_binds) + [f"({v} #f)" for v in local_vars]
        if all_binds:
            return "(let* (" + "\n       ".join(all_binds) + ")\n" + indent_block([inner], 2) + ")"
        if len(forms) > 1 and not early:
            return "(begin\n" + indent_block(forms, 2) + ")"
        return inner

    def _is_linear_let_body(self, stmts: List[ast.AST], is_method: bool) -> bool:
        if not stmts:
            return True
        for s in stmts[:-1]:
            if not isinstance(s, ast.Assign) or len(s.targets) != 1:
                return False
            t = s.targets[0]
            if not isinstance(t, ast.Name):
                return False
            if is_method and t.id in self._cur_class_fields:
                return False
        last = stmts[-1]
        if isinstance(last, (ast.Return, ast.Expr)):
            return True
        if isinstance(last, ast.Assign) and len(last.targets) == 1 and isinstance(last.targets[0], ast.Name):
            if not (is_method and last.targets[0].id in self._cur_class_fields):
                return True
        return False

    # ---- Assignments & Control Flow ----

    def emit_assign(self, stmt: ast.Assign, top_level: bool = False) -> str:
        val_s = self.emit_expr(stmt.value)
        if len(stmt.targets) == 1:
            return self._emit_single_assign(stmt.targets[0], val_s, top_level)
        tmp = self._fresh("%val")
        assigns = [self._emit_single_assign(t, tmp, top_level) for t in stmt.targets]
        return f"(let (({tmp} {val_s}))\n{indent_block(assigns, 2)})"

    def _emit_single_assign(self, tgt: ast.AST, val_s: str, top_level: bool) -> str:
        if isinstance(tgt, ast.Name):
            if top_level and not self._in_function:
                return f"(define {tgt.id} {val_s})"
            return f"(setq {tgt.id} {val_s})"
        if isinstance(tgt, ast.Attribute):
            if isinstance(tgt.value, ast.Name) and tgt.value.id == "self" and self._cur_class:
                return f"(setq {tgt.attr} {val_s})"
            obj_s = self.emit_expr(tgt.value)
            return f"(set-field! {obj_s} '{tgt.attr} {val_s})"
        if isinstance(tgt, ast.Subscript):
            self.uses_py_compat = True
            return f"(py-set! {self.emit_expr(tgt.value)} {self.emit_expr(tgt.slice)} {val_s})"
        if isinstance(tgt, (ast.Tuple, ast.List)):
            self.uses_py_compat = True
            tmp = self._fresh("%tup")
            parts = []
            for i, elt in enumerate(tgt.elts):
                parts.append(self._emit_single_assign(elt, f"(py-ref {tmp} {i})", top_level))
            if top_level and not self._in_function:
                return f"(define {tmp} {val_s})\n" + "\n".join(parts)
            return f"(let (({tmp} {val_s}))\n{indent_block(parts, 2)})"
        self._warn(f"Unsupported assignment target: {type(tgt).__name__}")
        return f";; UNSUPPORTED assign target"

    def emit_aug_assign(self, stmt: ast.AugAssign) -> str:
        op = self._binop_str(stmt.op)
        rhs = self.emit_expr(stmt.value)
        lhs = self.emit_expr(stmt.target)
        return self._emit_single_assign(stmt.target, f"({op} {lhs} {rhs})", top_level=False)

    def emit_if(self, stmt: ast.If, top_level: bool = False) -> str:
        # Handle Python `if __name__ == "__main__":` cleanly
        if (
            top_level
            and isinstance(stmt.test, ast.Compare)
            and isinstance(stmt.test.left, ast.Name)
            and stmt.test.left.id == "__name__"
        ):
            return self.emit_block(stmt.body, top_level=True)

        # Flatten if/elif/else chains into (cond ...) when >= 2 branches
        branches: List[Tuple[Optional[ast.AST], List[ast.AST]]] = [(stmt.test, stmt.body)]
        cur_else = stmt.orelse
        while len(cur_else) == 1 and isinstance(cur_else[0], ast.If):
            nxt = cur_else[0]
            branches.append((nxt.test, nxt.body))
            cur_else = nxt.orelse
        if cur_else:
            branches.append((None, cur_else))

        if len(branches) == 1:
            test_s = self.emit_expr(branches[0][0])
            body_forms = [self.emit_stmt(s, top_level=top_level) for s in branches[0][1]]
            body_forms = [f for f in body_forms if f] or ["'()"]
            return f"(when {test_s}\n{indent_block(body_forms, 2)})"
        if len(branches) == 2 and branches[1][0] is None:
            test_s = self.emit_expr(branches[0][0])
            th = self.emit_block(branches[0][1], top_level=top_level)
            el = self.emit_block(branches[1][1], top_level=top_level)
            return f"(if {test_s}\n{indent_block([th, el], 4)})"

        cond_clauses = []
        for test_ast, body in branches:
            b_forms = [self.emit_stmt(s, top_level=top_level) for s in body]
            b_forms = [f for f in b_forms if f] or ["'()"]
            if test_ast is None:
                cond_clauses.append("(else\n" + indent_block(b_forms, 2) + ")")
            else:
                cond_clauses.append(f"({self.emit_expr(test_ast)}\n{indent_block(b_forms, 2)})")
        return "(cond\n" + indent_block(cond_clauses, 2) + ")"

    def _contains_break(self, stmts: List[ast.AST]) -> bool:
        def walk(node: ast.AST) -> bool:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.For, ast.While, ast.FunctionDef, ast.ClassDef)):
                    continue
                if isinstance(child, ast.Break):
                    return True
                if walk(child):
                    return True
            return False

        return any(isinstance(s, ast.Break) or walk(s) for s in stmts)

    def emit_for(self, stmt: ast.For) -> str:
        has_brk = self._contains_break(stmt.body)
        body_forms = [self.emit_stmt(s) for s in stmt.body]
        body_forms = [f for f in body_forms if f] or ["'()"]

        # Fast-path: `for i in range(...)` -> Lush/LiTorch `(for* (i start stop [step]) ...)`
        if (
            isinstance(stmt.target, ast.Name)
            and isinstance(stmt.iter, ast.Call)
            and isinstance(stmt.iter.func, ast.Name)
            and stmt.iter.func.id == "range"
            and 1 <= len(stmt.iter.args) <= 3
        ):
            rargs = [self.emit_expr(a) for a in stmt.iter.args]
            if len(rargs) == 1:
                spec = f"({stmt.target.id} 0 {rargs[0]})"
            elif len(rargs) == 2:
                spec = f"({stmt.target.id} {rargs[0]} {rargs[1]})"
            else:
                spec = f"({stmt.target.id} {rargs[0]} {rargs[1]} {rargs[2]})"
            loop_code = f"(for* {spec}\n{indent_block(body_forms, 2)})"
        else:
            self.uses_py_compat = True
            it_s = self.emit_expr(stmt.iter)
            if isinstance(stmt.target, ast.Name):
                lam = f"(lambda ({stmt.target.id})\n{indent_block(body_forms, 2)})"
            elif isinstance(stmt.target, (ast.Tuple, ast.List)):
                tmp = self._fresh("%it")
                unpacks = [
                    f"({elt.id} (py-ref {tmp} {i}))"
                    for i, elt in enumerate(stmt.target.elts)
                    if isinstance(elt, ast.Name)
                ]
                lam = (
                    f"(lambda ({tmp})\n"
                    f"  (let ({' '.join(unpacks)})\n"
                    f"{indent_block(body_forms, 4)}))"
                )
            else:
                lam = f"(lambda (%it)\n{indent_block(body_forms, 2)})"
            loop_code = f"(for-each\n{indent_block([lam, f'(py-iter {it_s})'], 2)})"

        if has_brk:
            self.uses_py_compat = True
            return f"(py-with-break (lambda ()\n{indent_block([loop_code], 2)}))"
        return loop_code

    def emit_while(self, stmt: ast.While) -> str:
        has_brk = self._contains_break(stmt.body)
        test_s = self.emit_expr(stmt.test)
        body_forms = [self.emit_stmt(s) for s in stmt.body]
        body_forms = [f for f in body_forms if f] or ["'()"]
        loop_code = f"(while {test_s}\n{indent_block(body_forms, 2)})"
        if has_brk:
            self.uses_py_compat = True
            return f"(py-with-break (lambda ()\n{indent_block([loop_code], 2)}))"
        return loop_code

    def emit_with(self, stmt: ast.With) -> str:
        # Handle `with torch.no_grad():` and `with torch.inference_mode():`
        for item in stmt.items:
            if isinstance(item.context_expr, ast.Call):
                path = self._resolve_dotted(item.context_expr.func) or ""
                if path in ("torch.no_grad", "torch.inference_mode"):
                    body_forms = [self.emit_stmt(s) for s in stmt.body]
                    body_forms = [f for f in body_forms if f] or ["'()"]
                    return f"(no-grad\n{indent_block(body_forms, 2)})"
        self._warn("Generic `with` context manager lowered to plain block")
        return self.emit_block(stmt.body)

    def emit_try(self, stmt: ast.Try) -> str:
        body_s = self.emit_block(stmt.body)
        if stmt.handlers:
            h = stmt.handlers[0]
            var = h.name or "%err"
            h_s = self.emit_block(h.body)
            return f"(try\n  {body_s}\n  (catch {var}\n{indent_block([h_s], 4)}))"
        return body_s

    # ---- Expressions ----

    def emit_expr(self, node: ast.AST) -> str:
        if isinstance(node, ast.Constant):
            v = node.value
            if v is True:
                return "#t"
            if v is False:
                return "#f"
            if v is None:
                return "#f"
            if isinstance(v, (int, float)):
                return repr(v)
            if isinstance(v, str):
                return scheme_str(v)
            return repr(v)

        if isinstance(node, ast.Name):
            if node.id == "None":
                return "#f"
            if node.id == "True":
                return "#t"
            if node.id == "False":
                return "#f"
            return node.id

        if isinstance(node, ast.UnaryOp):
            operand = self.emit_expr(node.operand)
            if isinstance(node.op, ast.USub):
                if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
                    return f"-{repr(node.operand.value)}"
                return f"(- {operand})"
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.Not):
                return f"(not {operand})"
            if isinstance(node.op, ast.Invert):
                return f"(bitwise-not {operand})"

        if isinstance(node, ast.BinOp):
            op = self._binop_str(node.op)
            return f"({op} {self.emit_expr(node.left)} {self.emit_expr(node.right)})"

        if isinstance(node, ast.BoolOp):
            op = "and" if isinstance(node.op, ast.And) else "or"
            vals = " ".join(self.emit_expr(v) for v in node.values)
            return f"({op} {vals})"

        if isinstance(node, ast.Compare):
            return self.emit_compare(node)

        if isinstance(node, ast.IfExp):
            return f"(if {self.emit_expr(node.test)} {self.emit_expr(node.body)} {self.emit_expr(node.orelse)})"

        if isinstance(node, (ast.List, ast.Tuple)):
            if not node.elts:
                return "'()"
            elts = " ".join(self.emit_expr(e) for e in node.elts)
            return f"(list {elts})"

        if isinstance(node, ast.Dict):
            if not node.keys:
                return "(make-dict)"
            self.uses_py_compat = True
            kvs = []
            for k, v in zip(node.keys, node.values):
                kvs.append(self.emit_expr(k))
                kvs.append(self.emit_expr(v))
            return f"(py-dict {' '.join(kvs)})"

        if isinstance(node, ast.Lambda):
            ps = " ".join(a.arg for a in node.args.args)
            return f"(lambda ({ps}) {self.emit_expr(node.body)})"

        if isinstance(node, ast.JoinedStr):
            return self.emit_fstring(node)

        if isinstance(node, ast.ListComp):
            return self.emit_listcomp(node)

        if isinstance(node, ast.Subscript):
            return self.emit_subscript(node)

        if isinstance(node, ast.Attribute):
            return self.emit_attribute(node)

        if isinstance(node, ast.Call):
            return self.emit_call(node)

        self._warn(f"Unsupported expression: {type(node).__name__}")
        return f"'{type(node).__name__}"

    def _binop_str(self, op: ast.operator) -> str:
        mapping = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.FloorDiv: "//",
            ast.Mod: "%",
            ast.Pow: "**",
            ast.MatMult: "@",
            ast.BitAnd: "bitwise-and",
            ast.BitOr: "bitwise-or",
            ast.BitXor: "bitwise-xor",
            ast.LShift: "bitwise-lshift",
            ast.RShift: "bitwise-rshift",
        }
        return mapping.get(type(op), "+")

    def emit_compare(self, node: ast.Compare) -> str:
        parts = []
        left = node.left
        def is_non_numeric_cmp(expr: ast.AST) -> bool:
            if isinstance(expr, (ast.List, ast.Tuple, ast.Dict)):
                return True
            if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, bool)):
                return True
            if isinstance(expr, ast.Attribute) and expr.attr == "shape":
                return True
            return False

        for op, comp in zip(node.ops, node.comparators):
            ls = self.emit_expr(left)
            rs = self.emit_expr(comp)
            if isinstance(op, ast.Eq):
                # Use `equal?` for strings/booleans/lists/shapes, `=` for numbers/tensors
                if is_non_numeric_cmp(left) or is_non_numeric_cmp(comp):
                    parts.append(f"(equal? {ls} {rs})")
                else:
                    parts.append(f"(= {ls} {rs})")
            elif isinstance(op, ast.NotEq):
                if is_non_numeric_cmp(left) or is_non_numeric_cmp(comp):
                    parts.append(f"(not (equal? {ls} {rs}))")
                else:
                    parts.append(f"(!= {ls} {rs})")
            elif isinstance(op, ast.Lt):
                parts.append(f"(< {ls} {rs})")
            elif isinstance(op, ast.LtE):
                parts.append(f"(<= {ls} {rs})")
            elif isinstance(op, ast.Gt):
                parts.append(f"(> {ls} {rs})")
            elif isinstance(op, ast.GtE):
                parts.append(f"(>= {ls} {rs})")
            elif isinstance(op, ast.Is):
                if isinstance(comp, ast.Constant) and comp.value is None:
                    parts.append(f"(not {ls})")
                else:
                    parts.append(f"(eq? {ls} {rs})")
            elif isinstance(op, ast.IsNot):
                if isinstance(comp, ast.Constant) and comp.value is None:
                    parts.append(f"(and {ls} #t)")
                else:
                    parts.append(f"(not (eq? {ls} {rs}))")
            elif isinstance(op, ast.In):
                self.uses_py_compat = True
                parts.append(f"(py-in? {ls} {rs})")
            elif isinstance(op, ast.NotIn):
                self.uses_py_compat = True
                parts.append(f"(not (py-in? {ls} {rs}))")
            left = comp
        if len(parts) == 1:
            return parts[0]
        return f"(and {' '.join(parts)})"

    def emit_fstring(self, node: ast.JoinedStr) -> str:
        fmt_parts: List[str] = []
        args: List[str] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                fmt_parts.append(v.value.replace("~", "~~"))
            elif isinstance(v, ast.FormattedValue):
                fmt_parts.append("~a")
                expr_s = self.emit_expr(v.value)
                # Handle `.4f` precision specs cleanly
                if (
                    isinstance(v.format_spec, ast.JoinedStr)
                    and len(v.format_spec.values) == 1
                    and isinstance(v.format_spec.values[0], ast.Constant)
                    and isinstance(v.format_spec.values[0].value, str)
                ):
                    spec = v.format_spec.values[0].value
                    if spec.startswith(".") and spec.endswith("f") and spec[1:-1].isdigit():
                        self.uses_py_compat = True
                        expr_s = f"(py-fmt-fixed {expr_s} {spec[1:-1]})"
                args.append(expr_s)
        fmt_s = scheme_str("".join(fmt_parts))
        if not args:
            return fmt_s
        return f"(format {fmt_s} {' '.join(args)})"

    def emit_listcomp(self, node: ast.ListComp) -> str:
        acc = self._fresh("%acc")
        inner = f"(setq {acc} (cons {self.emit_expr(node.elt)} {acc}))"
        for gen in reversed(node.generators):
            for cond in reversed(gen.ifs):
                inner = f"(when {self.emit_expr(cond)} {inner})"
            # Build loop
            if (
                isinstance(gen.target, ast.Name)
                and isinstance(gen.iter, ast.Call)
                and isinstance(gen.iter.func, ast.Name)
                and gen.iter.func.id == "range"
                and 1 <= len(gen.iter.args) <= 3
            ):
                rargs = [self.emit_expr(a) for a in gen.iter.args]
                spec = (
                    f"({gen.target.id} 0 {rargs[0]})"
                    if len(rargs) == 1
                    else f"({gen.target.id} {' '.join(rargs)})"
                )
                inner = f"(for* {spec} {inner})"
            else:
                self.uses_py_compat = True
                it_s = self.emit_expr(gen.iter)
                tname = gen.target.id if isinstance(gen.target, ast.Name) else "%x"
                inner = f"(for-each (lambda ({tname}) {inner}) (py-iter {it_s}))"
        return f"(let (({acc} '())) {inner} (reverse {acc}))"

    def emit_subscript(self, node: ast.Subscript) -> str:
        obj_s = self.emit_expr(node.value)
        sl = node.slice
        # Check if this is a PyTorch tensor slice (single ast.Slice or Tuple containing any ast.Slice)
        items = list(sl.elts) if isinstance(sl, ast.Tuple) else [sl]
        has_slice = any(isinstance(x, ast.Slice) for x in items)

        if has_slice or len(items) > 1:
            # Prefer clean native LiTorch bracket syntax `(t [2:6, :])` when all bounds are simple!
            all_simple = True
            bracket_parts: List[str] = []
            for x in items:
                if isinstance(x, ast.Slice):
                    if not (
                        is_simple_slice_bound(x.lower)
                        and is_simple_slice_bound(x.upper)
                        and is_simple_slice_bound(x.step)
                    ):
                        all_simple = False
                        break
                    lo = format_simple_slice_bound(x.lower)
                    hi = format_simple_slice_bound(x.upper)
                    if x.step is not None:
                        st = format_simple_slice_bound(x.step)
                        bracket_parts.append(f"{lo}:{hi}:{st}")
                    else:
                        bracket_parts.append(f"{lo}:{hi}")
                elif is_simple_slice_bound(x):
                    bracket_parts.append(format_simple_slice_bound(x))
                else:
                    all_simple = False
                    break
            if all_simple:
                return f"({obj_s} [{', '.join(bracket_parts)}])"

            # Dynamic slice expressions -> explicit `%slice-spec`
            spec_items = []
            for x in items:
                if isinstance(x, ast.Slice):
                    lo = self.emit_expr(x.lower) if x.lower is not None else "#f"
                    hi = self.emit_expr(x.upper) if x.upper is not None else "#f"
                    st = self.emit_expr(x.step) if x.step is not None else "#f"
                    spec_items.append(f"(list 'slice {lo} {hi} {st})")
                else:
                    spec_items.append(self.emit_expr(x))
            return f"({obj_s} (list '%slice-spec {' '.join(spec_items)}))"

        # Single non-slice index: polymorphic `py-ref`
        self.uses_py_compat = True
        return f"(py-ref {obj_s} {self.emit_expr(sl)})"

    def emit_attribute(self, node: ast.Attribute) -> str:
        path = self._resolve_dotted(node)
        if path:
            # torch.float32 etc.
            if path.startswith("torch.") and path[6:] in DTYPE_MAP:
                return DTYPE_MAP[path[6:]]
            if path == "math.pi":
                return "3.141592653589793"
            if path == "math.e":
                return "2.718281828459045"

        # self.field inside a class -> direct field reference
        if isinstance(node.value, ast.Name) and node.value.id == "self" and self._cur_class:
            if node.attr == "training" and self._cur_class_is_module:
                return "training?"
            return node.attr

        obj_s = self.emit_expr(node.value)
        if node.attr in TENSOR_PROPS:
            return f"({obj_s} '{TENSOR_PROPS[node.attr]})"
        return f"(field {obj_s} '{node.attr})"

    # ---- Call Dispatch ----

    def _kw_dict(self, call: ast.Call) -> Dict[str, ast.AST]:
        return {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}

    def _get_arg(
        self,
        call: ast.Call,
        pos_idx: int,
        kw_name: str,
        default: Optional[str] = None,
    ) -> Optional[str]:
        kws = self._kw_dict(call)
        if kw_name in kws:
            return self.emit_expr(kws[kw_name])
        if pos_idx < len(call.args):
            return self.emit_expr(call.args[pos_idx])
        return default

    def emit_call(self, call: ast.Call) -> str:
        path = self._resolve_dotted(call.func)

        # 1. PyTorch `torch.nn.*` module constructors
        if path and (path.startswith("torch.nn.") and not path.startswith("torch.nn.functional.")):
            cls_name = path.split(".")[-1]
            res = self._emit_nn_ctor(cls_name, call)
            if res is not None:
                return res

        # 2. PyTorch `torch.nn.functional.*`
        if path and path.startswith("torch.nn.functional."):
            fn_name = path.split(".")[-1]
            res = self._emit_functional_call(fn_name, call)
            if res is not None:
                return res

        # 3. PyTorch `torch.optim.*`
        if path and path.startswith("torch.optim."):
            opt_name = path.split(".")[-1]
            res = self._emit_optim_call(opt_name, call)
            if res is not None:
                return res

        # 4. PyTorch `torch.linalg.*` & `torch.fft.*`
        if path and path.startswith("torch.linalg."):
            fn = path.split(".")[-1].replace("_", "-")
            args_s = " ".join(self.emit_expr(a) for a in call.args)
            return f"(linalg-{fn} {args_s})" if args_s else f"(linalg-{fn})"
        if path and path.startswith("torch.fft."):
            fn = path.split(".")[-1]
            args_s = " ".join(self.emit_expr(a) for a in call.args)
            return f"(fft-{fn} {args_s})" if args_s else f"(fft-{fn})"

        # 5. PyTorch `torch.*` top-level functions
        if path and path.startswith("torch.") and path.count(".") == 1:
            fn_name = path.split(".")[1]
            res = self._emit_torch_call(fn_name, call)
            if res is not None:
                return res

        # 6. `math.*`
        if path and path.startswith("math."):
            mfn = path.split(".")[1]
            if mfn in MATH_OPS:
                args_s = " ".join(self.emit_expr(a) for a in call.args)
                return f"({MATH_OPS[mfn]} {args_s})"

        # 7. Python built-ins
        if isinstance(call.func, ast.Name):
            res = self._emit_builtin_call(call.func.id, call)
            if res is not None:
                return res

        # 8. Method calls: `obj.method(...)`
        if isinstance(call.func, ast.Attribute):
            res = self._emit_method_call(call.func.value, call.func.attr, call)
            if res is not None:
                return res

        # 9. Generic callable (user functions, module calls `net(x)`, class ctors)
        fn_s = self.emit_expr(call.func)
        args = [self.emit_expr(a) for a in call.args]
        for kw in call.keywords:
            if kw.arg is not None:
                args.append(f"'{kw.arg.replace('_', '-')}")
                args.append(self.emit_expr(kw.value))
        return f"({fn_s} {' '.join(args)})" if args else f"({fn_s})"

    def _emit_nn_ctor(self, cls: str, call: ast.Call) -> Optional[str]:
        self.uses_nnlib = True
        kws = self._kw_dict(call)

        if cls == "Parameter":
            self.uses_py_compat = True
            t = self.emit_expr(call.args[0])
            rg = self._get_arg(call, 1, "requires_grad")
            return f"(py-param {t} {rg})" if rg else f"(py-param {t})"

        if cls == "Linear":
            ic = self._get_arg(call, 0, "in_features")
            oc = self._get_arg(call, 1, "out_features")
            bias = self._get_arg(call, 2, "bias")
            extra = f" 'bias {bias}" if bias is not None else ""
            return f"(Linear {ic} {oc}{extra})"

        if cls in ("Conv1d", "Conv2d", "Conv3d"):
            ic = self._get_arg(call, 0, "in_channels")
            oc = self._get_arg(call, 1, "out_channels")
            ks = self._get_arg(call, 2, "kernel_size")
            st = self._get_arg(call, 3, "stride", "1")
            pd = self._get_arg(call, 4, "padding", "0")
            opts = []
            dl = self._get_arg(call, 5, "dilation")
            gr = self._get_arg(call, 6, "groups")
            bs = self._get_arg(call, 7, "bias")
            if dl is not None:
                opts.append(f"'dilation {dl}")
            if gr is not None:
                opts.append(f"'groups {gr}")
            if bs is not None:
                opts.append(f"'bias {bs}")
            tail = (" " + " ".join(opts)) if opts else ""
            return f"({cls} {ic} {oc} {ks} {st} {pd}{tail})"

        if cls == "ConvTranspose2d":
            ic = self._get_arg(call, 0, "in_channels")
            oc = self._get_arg(call, 1, "out_channels")
            ks = self._get_arg(call, 2, "kernel_size")
            st = self._get_arg(call, 3, "stride", "1")
            pd = self._get_arg(call, 4, "padding", "0")
            opd = self._get_arg(call, 5, "output_padding", "0")
            bs = self._get_arg(call, 6, "bias")
            tail = f" 'bias {bs}" if bs is not None else ""
            return f"(ConvTranspose2d {ic} {oc} {ks} {st} {pd} {opd}{tail})"

        if cls == "Embedding":
            ne = self._get_arg(call, 0, "num_embeddings")
            ed = self._get_arg(call, 1, "embedding_dim")
            return f"(Embedding {ne} {ed})"

        if cls == "Dropout":
            p = self._get_arg(call, 0, "p")
            return f"(Dropout {p})" if p is not None else "(Dropout)"

        if cls in ("ReLU", "GELU", "SiLU", "Tanh", "Sigmoid", "Softplus", "Identity"):
            return f"({cls})"

        if cls == "LeakyReLU":
            ns = self._get_arg(call, 0, "negative_slope")
            return f"(LeakyReLU {ns})" if ns is not None else "(LeakyReLU)"

        if cls == "ELU":
            al = self._get_arg(call, 0, "alpha")
            return f"(ELU {al})" if al is not None else "(ELU)"

        if cls in ("Softmax", "LogSoftmax"):
            d = self._get_arg(call, 0, "dim")
            return f"({cls} {d})" if d is not None else f"({cls})"

        if cls in ("MaxPool1d", "AvgPool1d", "MaxPool2d", "AvgPool2d", "MaxPool3d", "AvgPool3d"):
            ks = self._get_arg(call, 0, "kernel_size")
            st = self._get_arg(call, 1, "stride")
            pd = self._get_arg(call, 2, "padding")
            parts = [cls, ks]
            if st is not None:
                parts.append(st)
            elif pd is not None:
                parts.append(ks)
            if pd is not None:
                parts.append(pd)
            return f"({' '.join(parts)})"

        if cls == "AdaptiveAvgPool2d":
            osz = self._get_arg(call, 0, "output_size")
            return f"(AdaptiveAvgPool2d {osz})"

        if cls == "LayerNorm":
            sh = self._get_arg(call, 0, "normalized_shape")
            eps = self._get_arg(call, 1, "eps")
            return f"(LayerNorm {sh} 'eps {eps})" if eps is not None else f"(LayerNorm {sh})"

        if cls == "RMSNorm":
            sh = self._get_arg(call, 0, "normalized_shape")
            eps = self._get_arg(call, 1, "eps")
            return f"(RMSNorm {sh} 'eps {eps})" if eps is not None else f"(RMSNorm {sh})"

        if cls in ("BatchNorm1d", "BatchNorm2d"):
            nf = self._get_arg(call, 0, "num_features")
            opts = []
            if "momentum" in kws:
                opts.append(f"'momentum {self.emit_expr(kws['momentum'])}")
            if "eps" in kws:
                opts.append(f"'eps {self.emit_expr(kws['eps'])}")
            tail = (" " + " ".join(opts)) if opts else ""
            return f"({cls} {nf}{tail})"

        if cls == "GroupNorm":
            ng = self._get_arg(call, 0, "num_groups")
            nc = self._get_arg(call, 1, "num_channels")
            eps = self._get_arg(call, 2, "eps")
            return f"(GroupNorm {ng} {nc} 'eps {eps})" if eps is not None else f"(GroupNorm {ng} {nc})"

        if cls == "Flatten":
            sd = self._get_arg(call, 0, "start_dim")
            ed = self._get_arg(call, 1, "end_dim")
            parts = ["Flatten"]
            if sd is not None:
                parts.append(sd)
            if ed is not None:
                parts.append(ed)
            return f"({' '.join(parts)})"

        if cls == "Sequential":
            # Support Sequential(*layers) and Sequential(m1, m2, ...)
            if len(call.args) == 1 and isinstance(call.args[0], ast.Starred):
                return f"(Sequential {self.emit_expr(call.args[0].value)})"
            layers = [self.emit_expr(a) for a in call.args]
            return "(Sequential\n" + indent_block(layers, 2) + ")" if len(layers) > 2 else f"(Sequential {' '.join(layers)})"

        if cls == "ModuleList":
            if call.args:
                return f"(ModuleList {self.emit_expr(call.args[0])})"
            return "(ModuleList)"

        if cls == "MultiheadAttention":
            ed = self._get_arg(call, 0, "embed_dim")
            nh = self._get_arg(call, 1, "num_heads")
            opts = []
            dp = self._get_arg(call, 2, "dropout")
            bs = self._get_arg(call, 3, "bias")
            if dp is not None:
                opts.append(f"'dropout {dp}")
            if bs is not None:
                opts.append(f"'bias {bs}")
            tail = (" " + " ".join(opts)) if opts else ""
            return f"(MultiHeadAttention {ed} {nh}{tail})"

        if cls in ("MSELoss", "CrossEntropyLoss", "L1Loss", "SmoothL1Loss", "NLLLoss", "BCELoss", "BCEWithLogitsLoss", "KLDivLoss"):
            self.uses_py_compat = True
            return f"({cls})"

        return None

    def _emit_functional_call(self, fn: str, call: ast.Call) -> Optional[str]:
        self.uses_nnlib = True
        a = lambda i, k, d=None: self._get_arg(call, i, k, d)
        simple_1 = {
            "relu": "nn-relu",
            "gelu": "nn-gelu",
            "silu": "nn-silu",
            "sigmoid": "nn-sigmoid",
            "tanh": "nn-tanh",
            "softplus": "nn-softplus",
        }
        if fn in simple_1:
            return f"({simple_1[fn]} {a(0, 'input')})"
        if fn == "leaky_relu":
            s = a(1, "negative_slope")
            return f"(nn-leaky-relu {a(0, 'input')} {s})" if s else f"(nn-leaky-relu {a(0, 'input')})"
        if fn == "elu":
            al = a(1, "alpha")
            return f"(nn-elu {a(0, 'input')} {al})" if al else f"(nn-elu {a(0, 'input')})"
        if fn == "softmax":
            d = a(1, "dim", "-1")
            return f"(nn-softmax {a(0, 'input')} {d})"
        if fn == "log_softmax":
            d = a(1, "dim", "-1")
            return f"(nn-log-softmax {a(0, 'input')} {d})"
        if fn == "linear":
            b = a(2, "bias")
            return f"(nn-linear {a(0, 'input')} {a(1, 'weight')} {b})" if b else f"(nn-linear {a(0, 'input')} {a(1, 'weight')})"
        if fn in ("conv1d", "conv2d", "conv3d"):
            x, w = a(0, "input"), a(1, "weight")
            b = a(2, "bias", "#f")
            st = a(3, "stride", "1")
            pd = a(4, "padding", "0")
            dl = a(5, "dilation", "1")
            gr = a(6, "groups", "1")
            return f"(nn-{fn} {x} {w} {b} {st} {pd} {dl} {gr})"
        if fn in ("max_pool1d", "max_pool2d", "max_pool3d", "avg_pool1d", "avg_pool2d", "avg_pool3d"):
            lt = "nn-" + fn.replace("_", "-")
            x, ks = a(0, "input"), a(1, "kernel_size")
            st = a(2, "stride", ks)
            pd = a(3, "padding", "0")
            return f"({lt} {x} {ks} {st} {pd})"
        if fn == "adaptive_avg_pool2d":
            return f"(nn-adaptive-avg-pool2d {a(0, 'input')} {a(1, 'output_size')})"
        if fn == "layer_norm":
            x, sh = a(0, "input"), a(1, "normalized_shape")
            w, b, eps = a(2, "weight", "#f"), a(3, "bias", "#f"), a(4, "eps", "1e-5")
            return f"(nn-layer-norm {x} {sh} {w} {b} {eps})"
        if fn == "batch_norm":
            x, rm, rv = a(0, "input"), a(1, "running_mean"), a(2, "running_var")
            w, b = a(3, "weight", "#f"), a(4, "bias", "#f")
            tr, mom, eps = a(5, "training", "#f"), a(6, "momentum", "0.1"), a(7, "eps", "1e-5")
            return f"(nn-batch-norm {x} {rm} {rv} {w} {b} {tr} {mom} {eps})"
        if fn == "group_norm":
            x, ng = a(0, "input"), a(1, "num_groups")
            w, b, eps = a(2, "weight", "#f"), a(3, "bias", "#f"), a(4, "eps", "1e-5")
            return f"(nn-group-norm {x} {ng} {w} {b} {eps})"
        if fn == "dropout":
            x, p, tr = a(0, "input"), a(1, "p", "0.5"), a(2, "training", "#t")
            return f"(nn-dropout {x} {p} {tr})"
        if fn == "embedding":
            return f"(nn-embedding {a(0, 'input')} {a(1, 'weight')})"
        loss_map = {
            "mse_loss": "nn-mse-loss",
            "cross_entropy": "nn-cross-entropy",
            "l1_loss": "nn-l1-loss",
            "smooth_l1_loss": "nn-smooth-l1-loss",
            "nll_loss": "nn-nll-loss",
            "binary_cross_entropy": "nn-bce-loss",
            "binary_cross_entropy_with_logits": "nn-bce-with-logits-loss",
            "kl_div": "nn-kl-div-loss",
        }
        if fn in loss_map:
            return f"({loss_map[fn]} {a(0, 'input')} {a(1, 'target')})"
        if fn == "cosine_similarity":
            d = a(2, "dim", "1")
            return f"(nn-cosine-similarity {a(0, 'x1')} {a(1, 'x2')} {d})"
        if fn == "pad":
            x, pad = a(0, "input"), a(1, "pad")
            mode = a(2, "mode")
            val = a(3, "value")
            if mode and val:
                return f"(nn-pad {x} {pad} {mode} {val})"
            if val:
                return f"(nn-pad {x} {pad} {val})"
            return f"(nn-pad {x} {pad})"
        if fn == "interpolate":
            x, sz = a(0, "input"), a(1, "size")
            mode = a(3, "mode", "'bilinear")
            return f"(nn-interpolate {x} {sz} {mode})"
        if fn == "scaled_dot_product_attention":
            q, k, v = a(0, "query"), a(1, "key"), a(2, "value")
            mask = a(3, "attn_mask", "#f")
            causal = a(5, "is_causal", "#f")
            return f"(nn-scaled-dot-product-attention {q} {k} {v} {mask} {causal})"
        return None

    def _emit_optim_call(self, opt: str, call: ast.Call) -> Optional[str]:
        a = lambda i, k, d=None: self._get_arg(call, i, k, d)
        kws = self._kw_dict(call)
        if opt == "SGD":
            p = a(0, "params")
            lr = a(1, "lr", "0.01")
            mom = a(2, "momentum")
            wd = a(4, "weight_decay")
            if wd is not None:
                return f"(optim-sgd {p} {lr} {mom or '0.0'} {wd})"
            if mom is not None:
                return f"(optim-sgd {p} {lr} {mom})"
            return f"(optim-sgd {p} {lr})"
        if opt in ("Adam", "AdamW"):
            lt = "optim-adam" if opt == "Adam" else "optim-adamw"
            p = a(0, "params")
            lr = a(1, "lr", "0.001")
            b1, b2 = "0.9", "0.999"
            if "betas" in kws and isinstance(kws["betas"], (ast.Tuple, ast.List)) and len(kws["betas"].elts) == 2:
                b1 = self.emit_expr(kws["betas"].elts[0])
                b2 = self.emit_expr(kws["betas"].elts[1])
            eps = a(3, "eps")
            wd = a(4, "weight_decay")
            if wd is not None:
                return f"({lt} {p} {lr} {b1} {b2} {eps or '1e-8'} {wd})"
            if eps is not None:
                return f"({lt} {p} {lr} {b1} {b2} {eps})"
            if "betas" in kws:
                return f"({lt} {p} {lr} {b1} {b2})"
            return f"({lt} {p} {lr})"
        return None

    def _emit_tensor_options(self, call: ast.Call) -> str:
        kws = self._kw_dict(call)
        opts = []
        if "dtype" in kws:
            opts.append(f"'dtype {self.emit_expr(kws['dtype'])}")
        if "device" in kws:
            dev_ast = kws["device"]
            if isinstance(dev_ast, ast.Constant) and isinstance(dev_ast.value, str):
                opts.append(f"'device '{dev_ast.value}")
            else:
                opts.append(f"'device {self.emit_expr(dev_ast)}")
        if "requires_grad" in kws:
            opts.append(f"'requires-grad {self.emit_expr(kws['requires_grad'])}")
        return (" " + " ".join(opts)) if opts else ""

    def _emit_shape_arg(self, args: List[ast.AST]) -> str:
        if len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)):
            return self.emit_expr(args[0])
        if len(args) == 1 and not isinstance(args[0], ast.Constant):
            # Could be a single int var or a shape tuple var — if it's an int literal wrap in (list n)
            # For variables like `n`, check if it's likely an int dim
            return f"(list {self.emit_expr(args[0])})"
        elts = " ".join(self.emit_expr(a) for a in args)
        return f"(list {elts})"

    def _emit_torch_call(self, fn: str, call: ast.Call) -> Optional[str]:
        kws = self._kw_dict(call)
        opts = self._emit_tensor_options(call)

        if fn == "tensor":
            data = self.emit_expr(call.args[0])
            return f"(tensor {data}{opts})"

        if fn in ("zeros", "ones", "randn", "rand", "empty"):
            sh = self._emit_shape_arg(call.args)
            return f"(tensor-{fn} {sh}{opts})"

        if fn == "full":
            sh = self.emit_expr(call.args[0])
            fv = self.emit_expr(call.args[1])
            return f"(tensor-full {sh} {fv}{opts})"

        if fn in ("zeros_like", "ones_like", "randn_like", "rand_like"):
            return f"(tensor-{fn.replace('_', '-')} {self.emit_expr(call.args[0])}{opts})"

        if fn == "full_like":
            return f"(tensor-full-like {self.emit_expr(call.args[0])} {self.emit_expr(call.args[1])}{opts})"

        if fn == "arange":
            args = [self.emit_expr(x) for x in call.args]
            if len(args) == 1:
                return f"(tensor-arange 0 {args[0]} 1{opts})"
            if len(args) == 2:
                return f"(tensor-arange {args[0]} {args[1]} 1{opts})"
            return f"(tensor-arange {args[0]} {args[1]} {args[2]}{opts})"

        if fn in ("linspace", "logspace"):
            args = [self.emit_expr(x) for x in call.args]
            return f"(tensor-{fn} {' '.join(args)}{opts})"

        if fn == "eye":
            args = [self.emit_expr(x) for x in call.args]
            return f"(tensor-eye {' '.join(args)}{opts})"

        if fn == "randint":
            # torch.randint(low, high, size) or torch.randint(high, size)
            if len(call.args) == 2:
                return f"(tensor-randint 0 {self.emit_expr(call.args[0])} {self.emit_expr(call.args[1])}{opts})"
            return f"(tensor-randint {self.emit_expr(call.args[0])} {self.emit_expr(call.args[1])} {self.emit_expr(call.args[2])}{opts})"

        if fn == "randperm":
            return f"(tensor-randperm {self.emit_expr(call.args[0])}{opts})"

        if fn in ("cat", "stack"):
            ts = self.emit_expr(call.args[0])
            dim = self._get_arg(call, 1, "dim", "0")
            return f"(tensor-{fn} {ts} {dim})"

        if fn in ("matmul", "bmm", "mm", "mv", "dot", "outer", "kron", "maximum", "minimum", "atan2"):
            return f"(tensor-{fn} {self.emit_expr(call.args[0])} {self.emit_expr(call.args[1])})"

        if fn == "einsum":
            eq = self.emit_expr(call.args[0])
            rest = " ".join(self.emit_expr(a) for a in call.args[1:])
            return f"(tensor-einsum {eq} {rest})"

        if fn == "where":
            return f"(tensor-where {self.emit_expr(call.args[0])} {self.emit_expr(call.args[1])} {self.emit_expr(call.args[2])})"

        if fn == "clamp":
            x = self.emit_expr(call.args[0])
            lo = self._get_arg(call, 1, "min", "#f")
            hi = self._get_arg(call, 2, "max", "#f")
            return f"(tensor-clamp {x} {lo} {hi})"

        if fn == "manual_seed":
            return f"(torch-manual-seed! {self.emit_expr(call.args[0])})"

        if fn == "device":
            if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
                return f"'{call.args[0].value}"
            return f"(string->symbol {self.emit_expr(call.args[0])})"

        if fn in TORCH_UNARY_OPS:
            return f"({TORCH_UNARY_OPS[fn]} {self.emit_expr(call.args[0])})"

        if fn in ("sum", "mean", "prod", "std", "var", "argmax", "argmin", "max", "min"):
            x = self.emit_expr(call.args[0])
            dim = self._get_arg(call, 1, "dim")
            kd = self._get_arg(call, 2, "keepdim")
            if dim is not None and kd is not None:
                return f"(tensor-{fn} {x} {dim} {kd})"
            if dim is not None:
                return f"(tensor-{fn} {x} {dim})"
            return f"(tensor-{fn} {x})"

        if fn in ("cumsum", "cumprod"):
            x = self.emit_expr(call.args[0])
            dim = self._get_arg(call, 1, "dim", "0")
            return f"(tensor-{fn} {x} {dim})"

        if fn == "softmax":
            x = self.emit_expr(call.args[0])
            dim = self._get_arg(call, 1, "dim", "-1")
            return f"(nn-softmax {x} {dim})"

        if fn == "flatten":
            x = self.emit_expr(call.args[0])
            sd = self._get_arg(call, 1, "start_dim", "0")
            ed = self._get_arg(call, 2, "end_dim", "-1")
            return f"(tensor-flatten {x} {sd} {ed})"

        if fn == "allclose":
            return f"(tensor-allclose? {self.emit_expr(call.args[0])} {self.emit_expr(call.args[1])})"

        if fn == "save":
            return f"(tensor-save {self.emit_expr(call.args[0])} {self.emit_expr(call.args[1])})"

        if fn == "load":
            return f"(tensor-load {self.emit_expr(call.args[0])})"

        return None

    def _emit_builtin_call(self, name: str, call: ast.Call) -> Optional[str]:
        if name == "print":
            if not call.args:
                return '(println "")'
            args = " ".join(self.emit_expr(a) for a in call.args)
            return f"(println {args})"
        if name == "len":
            self.uses_py_compat = True
            return f"(py-len {self.emit_expr(call.args[0])})"
        if name == "range":
            self.uses_py_compat = True
            args = " ".join(self.emit_expr(a) for a in call.args)
            return f"(py-range {args})"
        if name == "enumerate":
            self.uses_py_compat = True
            args = " ".join(self.emit_expr(a) for a in call.args)
            return f"(py-enumerate {args})"
        if name == "zip":
            self.uses_py_compat = True
            args = " ".join(self.emit_expr(a) for a in call.args)
            return f"(py-zip {args})"
        if name == "sum":
            self.uses_py_compat = True
            args = " ".join(self.emit_expr(a) for a in call.args)
            return f"(py-sum {args})"
        if name == "abs":
            return f"(abs {self.emit_expr(call.args[0])})"
        if name in ("min", "max"):
            args = " ".join(self.emit_expr(a) for a in call.args)
            return f"({name} {args})"
        if name == "int":
            self.uses_py_compat = True
            return f"(py-int {self.emit_expr(call.args[0])})"
        if name == "float":
            self.uses_py_compat = True
            return f"(py-float {self.emit_expr(call.args[0])})"
        if name == "bool":
            self.uses_py_compat = True
            return f"(py-bool {self.emit_expr(call.args[0])})"
        if name == "str":
            self.uses_py_compat = True
            return f"(py-str {self.emit_expr(call.args[0])})"
        if name == "list":
            if not call.args:
                return "'()"
            self.uses_py_compat = True
            return f"(py-iter {self.emit_expr(call.args[0])})"
        if name == "dict":
            return "(make-dict)"
        if name == "isinstance":
            return f"(is-a? {self.emit_expr(call.args[0])} {self.emit_expr(call.args[1])})"
        return None

    def _emit_method_call(self, obj_ast: ast.AST, method: str, call: ast.Call) -> Optional[str]:
        # Handle `self.layer(x)` inside a class -> `(layer x)`
        if isinstance(obj_ast, ast.Name) and obj_ast.id == "self" and self._cur_class:
            if method == "register_buffer" and len(call.args) >= 2 and isinstance(call.args[0], ast.Constant):
                return f"(setq {call.args[0].value} {self.emit_expr(call.args[1])})"
            if method in self._cur_class_fields:
                args = " ".join(self.emit_expr(a) for a in call.args)
                return f"({method} {args})" if args else f"({method})"

        # Handle `self.layer1.sub(x)` etc. — check known tensor / module / optimizer methods
        obj_s = self.emit_expr(obj_ast)

        # Zero-arg tensor methods
        if method in TENSOR_ZERO_ARG_METHODS and not call.args and not call.keywords:
            return f"({obj_s} '{TENSOR_ZERO_ARG_METHODS[method]})"

        # Cast/device methods
        if method in TENSOR_CAST_METHODS and not call.args and not call.keywords:
            return f"({obj_s} 'to {TENSOR_CAST_METHODS[method]})"

        # Shape-taking methods: .view(a, b) or .view((a, b)), .reshape, .permute, .expand, .repeat
        if method in ("view", "reshape", "permute", "expand", "repeat"):
            sh = self._emit_shape_arg(call.args)
            return f"({obj_s} '{method} {sh})"

        if method == "transpose":
            return f"({obj_s} 'transpose {self.emit_expr(call.args[0])} {self.emit_expr(call.args[1])})"

        if method == "size":
            if call.args:
                return f"({obj_s} 'size {self.emit_expr(call.args[0])})"
            return f"({obj_s} 'shape)"

        if method == "squeeze":
            if call.args:
                return f"({obj_s} 'squeeze {self.emit_expr(call.args[0])})"
            return f"({obj_s} 'squeeze)"

        if method == "unsqueeze":
            return f"({obj_s} 'unsqueeze {self.emit_expr(call.args[0])})"

        if method == "flatten":
            sd = self._get_arg(call, 0, "start_dim", "0")
            ed = self._get_arg(call, 1, "end_dim", "-1")
            return f"({obj_s} 'flatten {sd} {ed})"

        if method in ("sum", "mean", "prod", "std", "var", "max", "min", "argmax", "argmin"):
            dim = self._get_arg(call, 0, "dim")
            kd = self._get_arg(call, 1, "keepdim")
            if dim is not None and kd is not None:
                return f"({obj_s} '{method} {dim} {kd})"
            if dim is not None:
                return f"({obj_s} '{method} {dim})"
            return f"({obj_s} '{method})"

        if method == "softmax":
            dim = self._get_arg(call, 0, "dim", "-1")
            return f"(nn-softmax {obj_s} {dim})"

        if method == "log_softmax":
            dim = self._get_arg(call, 0, "dim", "-1")
            return f"(nn-log-softmax {obj_s} {dim})"

        if method == "clamp":
            lo = self._get_arg(call, 0, "min", "#f")
            hi = self._get_arg(call, 1, "max", "#f")
            return f"({obj_s} 'clamp {lo} {hi})"

        if method == "pow":
            return f"({obj_s} 'pow {self.emit_expr(call.args[0])})"

        if method in ("chunk", "split"):
            a0 = self.emit_expr(call.args[0])
            dim = self._get_arg(call, 1, "dim", "0")
            return f"({obj_s} '{method} {a0} {dim})"

        if method == "masked_fill":
            return f"({obj_s} 'masked-fill {self.emit_expr(call.args[0])} {self.emit_expr(call.args[1])})"

        if method in ("select", "index_select", "gather"):
            lt = method.replace("_", "-")
            args = " ".join(self.emit_expr(a) for a in call.args)
            return f"({obj_s} '{lt} {args})"

        if method == "narrow":
            args = " ".join(self.emit_expr(a) for a in call.args)
            return f"({obj_s} 'narrow {args})"

        if method in ("tril", "triu"):
            diag = self._get_arg(call, 0, "diagonal")
            return f"({obj_s} '{method} {diag})" if diag else f"({obj_s} '{method})"

        if method in ("cumsum", "cumprod"):
            dim = self._get_arg(call, 0, "dim", "0")
            return f"({obj_s} '{method} {dim})"

        if method in ("add_", "sub_", "mul_", "div_", "fill_", "copy_"):
            lt = method[:-1] + "!"
            return f"({obj_s} '{lt} {self.emit_expr(call.args[0])})"

        if method == "requires_grad_":
            flag = self.emit_expr(call.args[0]) if call.args else "#t"
            return f"({obj_s} 'requires-grad! {flag})"

        # Module / Optimizer lifecycle methods
        if method == "parameters" and not call.args:
            return f"({obj_s} 'parameters)"
        if method == "train" and not call.args:
            return f"({obj_s} 'train!)"
        if method == "eval" and not call.args:
            return f"({obj_s} 'eval!)"
        if method == "zero_grad":
            self.uses_py_compat = True
            return f"(py-zero-grad! {obj_s})"
        if method == "step" and not call.args:
            self.uses_py_compat = True
            return f"(py-step! {obj_s})"
        if method == "to":
            self.uses_py_compat = True
            arg = call.args[0] if call.args else self._kw_dict(call).get("device") or self._kw_dict(call).get("dtype")
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                tgt = f"'{arg.value}"
            else:
                tgt = self.emit_expr(arg)
            return f"(py-to {obj_s} {tgt})"

        # List `.append(x)` -> `(setq xs (append xs (list x)))` (for ModuleList, `(ml 'append! x)`)
        if method == "append" and len(call.args) == 1:
            if isinstance(obj_ast, ast.Name):
                return f"(setq {obj_ast.id} (append {obj_ast.id} (list {self.emit_expr(call.args[0])})))"
            return f"({obj_s} 'append! {self.emit_expr(call.args[0])})"

        # Generic OOP method call: `(obj 'method arg1 ...)`
        args = " ".join(self.emit_expr(a) for a in call.args)
        return f"({obj_s} '{method} {args})" if args else f"({obj_s} '{method})"


def translate_pytorch_to_litorch(source: str, include_header: bool = True) -> str:
    return TorchToLiTorchTranslator().translate(source, include_header=include_header)


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate PyTorch (Python) code to LiTorch (Scheme).")
    parser.add_argument("input", nargs="?", help="Input Python file (or - for stdin)")
    parser.add_argument("-e", "--expr", help="Inline Python snippet to translate")
    parser.add_argument("-o", "--output", help="Output LiTorch .scm file (default: stdout)")
    parser.add_argument("--no-header", action="store_true", help="Omit import/comment header")
    args = parser.parse_args()

    if args.expr is not None:
        src = args.expr
    elif args.input is None or args.input == "-":
        src = sys.stdin.read()
    else:
        with open(args.input, "r", encoding="utf-8") as f:
            src = f.read()

    out = translate_pytorch_to_litorch(src, include_header=not args.no_header)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
