# Symbolic Codegen, Control/MPC, PPL & Z3 SMT (`packages/sym`, `packages/control`, `packages/prob`, `packages/z3`)

This chapter documents four bundled scientific and neuro-symbolic packages in `packages/` (all immediately importable via `(import "<name>")` and manageable via `./lipip`).

*(For standard library pattern matching, `PrefetchDataLoader`, AMP, OpenMP, and profiling in `lib/`, see [Pattern Matching & Deep Learning Systems](systems.md).)*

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

## 2. Trajectory Optimization & Model Predictive Control (`packages/control`)

Four unified MPC / trajectory optimizers on PyTorch Tensors (compatible with differentiable physics, CTP-JEPA predictors, EBMs, and MuJoCo):

```scheme
(import "control")
```

- **`CEMPlanner`**: Vectorized Cross-Entropy Method with elite refitting and warm-start shifting.
- **`MPPIPlanner`**: Model Predictive Path Integral Control with temperature-weighted exponential importance weights.
- **`ShootingMPC`**: Differentiable Direct Shooting via PyTorch autograd (Adam BPTT).
- **`ILQRPlanner`**: Iterative LQR with central finite-difference Jacobians `(A_t, B_t)`, regularized Riccati backward pass, and backtracking line search.
- Built-in differentiable environments: `pendulum-step`, `point-mass-2d-step`.

Test: `./litorch tests/test_control.scm`

---

## 3. Differentiable Probabilistic Programming (`packages/prob`)

Pyro/Gen-inspired PPL powered by PyTorch autograd:

```scheme
(import "prob")
```

- **Distributions**: `Normal`, `HalfNormal`, `LogNormal`, `Laplace`, `Uniform`, `Exponential`, `Bernoulli`, `Categorical`, `MultivariateNormal`.
- **Primitives**: `(sample name dist)`, `(observe name dist val)`, `(factor name log-weight)` (connects EBM energies directly!), `(param name init)`, `(prob-trace thunk)`.
- **Inference**: `map-estimate`, `SVI` (reparameterized ELBO + Adam), `hmc-sample` (Hamiltonian Monte Carlo with leapfrog autograd + Metropolis-Hastings), and `importance-sample`.

Test: `./litorch tests/test_prob.scm`

---

## 4. Microsoft Z3 SMT Solver Bridge (`packages/z3`)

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

← Previous: [Homoiconic DL Compiler](dl_compiler.md) · [Documentation Index](README.md) · Next: [GOFAI Symbolic & Neuro-Symbolic](gofai.md) →
