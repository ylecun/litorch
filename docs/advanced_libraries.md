# Symbolic Codegen & Z3 SMT (`packages/sym`, `packages/z3`)

This chapter documents the two bundled symbolic algebra and SMT verification packages in `packages/` (immediately importable via `(import "<name>")` and manageable via `./lipip`).

*(For standard library pattern matching, `PrefetchDataLoader`, AMP, OpenMP, and profiling in `lib/`, see [Pattern Matching & Deep Learning Systems](systems.md). For sibling-repo packages previously grouped here, see [`packages/prob`](https://github.com/ylecun/litorch-math/blob/main/packages/prob/README.md) in `litorch-math` (`./lipip install prob`) and [`packages/control`](https://github.com/ylecun/litorch-sim/blob/main/packages/control/README.md) in `litorch-sim` (`./lipip install control`).)*

---

## 1. Symbolic Algebra → Auto-Compiled C++17 Native & Autograd Kernels (`packages/sym`)

Because LiTorch code *is* Lisp AST data, `packages/sym` performs algebraic simplification, symbolic calculus (`sym-diff`, `sym-grad`, `sym-jacobian`, `sym-hessian`, `sym-taylor`, `sym->latex`), and JIT-compiles expressions directly into fused C++17 native & PyTorch autograd kernels:

```scheme
(import "sym")

(sym-diff '(exp (- (expt x 2))) 'x)             ; symbolic derivative
(sym-hessian '(+ (* 3 (expt x 2)) (* 2 x y)) '(x y))
(sym->latex '(/ x (+ y 1)))                     ; "\\frac{x}{(y + 1)}"

;; Compile symbolic expression -> fused OpenMP C++17 Tensor kernel
(sym->native-tensor 'fast-swish '(* x (sigmoid (* b x))) '(x b))

;; Symbolically derive analytical partial derivatives AND compile a fused C++17 PyTorch autograd kernel!
(sym->native-autograd 'fused-gelu-like '(* x (sigmoid (* 1.702 x))) '(x))
```

Test: `./litorch tests/test_sym.scm`

---

## 2. Microsoft Z3 SMT Solver Bridge (`packages/z3`)

Zero-compilation dynamic C FFI bridge (`ffi-open`) to Microsoft Z3 (`bash scripts/setup_z3.sh` installs `libz3.so` locally into `.opt/z3`):

```scheme
(import "z3")

;; Incremental SMT solving with Lisp S-expressions
(define s (Z3Solver))
(s.int 'x) (s.int 'y)
(s.assert! '(= (+ (* 2 x) y) 10))
(s.assert! '(and (> x 2) (> y 0)))
(s.check)  ; => 'sat
(s.model)  ; => #dict((x . 3) (y . 4))

;; Formal theorem proving (QED -> #t, or counterexample dict)
(z3-prove '(>= (+ (* x x) (* y y)) (* 2 x y)) '((x Real) (y Real)))  ; => #t
```

Test: `./litorch tests/test_z3.scm`

<!-- doc-nav -->
---

← Previous: [Homoiconic DL Compiler](dl_compiler.md) · [Documentation Index](README.md) · Next: [Execution Tracing for CWM](tracing.md) →
