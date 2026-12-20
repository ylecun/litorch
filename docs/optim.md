# Numerical Optimization Submodule (`packages/nummath/optim.scm`)

`packages/nummath/optim.scm` (part of [`packages/nummath`](nummath.md)) implements textbook numerical & scientific optimization algorithms (Nocedal & Wright, *Numerical Optimization*) built natively on LiTorch's PyTorch tensors and autograd.

It works seamlessly in **two modes**:
1. **High-level functional `(minimize f x0 ...)`** — automatically differentiates `f(x)` via PyTorch autograd (or accepts an optional analytical `'grad` function).
2. **Stateful `Optimizer` classes over `(model 'parameters)`** — train any `nnlib` `Module`, `EBM`, or arbitrary list of parameter tensors using `(opt 'step! closure)` or `(opt 'optimize! closure max-iter [tol])`.

```scheme
(import "nummath.optim")          ; load optimization submodule directly
;; or:
(import "nummath")                ; load full applied math + optimization suite
(import "nummath.optim" as 'opt)  ; namespaced import
```

---

## Algorithms Provided

| Category | Classes / Functions | Memory | Key Properties |
| :--- | :--- | :--- | :--- |
| **Conjugate Gradient (Nonlinear)** | `PolakRibiereCG` (`'cg-pr+` / `'cg-pr`), `FletcherReevesCG` (`'cg-fr`), `HestenesStiefelCG` (`'cg-hs`), `DaiYuanCG` (`'cg-dy`), `HagerZhangCG` (`'cg-hz`), `NonlinearCG` | $O(N)$ | Strong Wolfe line search (`c2=0.1`), automatic descent safeguard, periodic & optional Powell restarts |
| **Conjugate Gradient (Linear)** | `linear-cg` | $O(N)$ | Exact SPD solver $A x = b$ for dense matrix Tensor $A$ **or** matrix-free closure `(lambda (v) -> Av)` |
| **Quasi-Newton** | `BFGS` (`'bfgs`) | $O(N^2)$ | Full inverse-Hessian Sherman-Morrison-Woodbury update + Oren-Luenberger first-step scaling + Strong Wolfe (`c2=0.9`) |
| **Limited-Memory Quasi-Newton** | `LBFGS` (`'lbfgs`) | $O(m N)$ | Exact Two-Loop Recursion (Nocedal & Wright Alg. 7.4), scales to large neural `Module`s |
| **Hessian-Free Second-Order** | `NewtonCG` (`'newton-cg`) | $O(N)$ | Exact Pearlmutter Hessian-vector products via PyTorch double-backprop + Eisenstat-Walker CG + negative-curvature safeguard |
| **First-Order** | `GradientDescent` (`'gd`), `BarzilaiBorwein` (`'bb`) | $O(N)$ | Strong Wolfe / Armijo steepest descent (or Nesterov momentum) & alternating BB1/BB2 spectral gradient |
| **Derivative-Free** | `NelderMead` (`'nelder-mead`) | $O(N^2)$ | Simplex reflection/expansion/contraction/shrink for non-smooth or black-box functions |
| **Line Searches** | `line-search-strong-wolfe`, `line-search-armijo` | $O(N)$ | Bracket + safeguarded cubic Hermite zoom (Nocedal & Wright Algs. 3.5–3.6) and backtracking Armijo |

---

## Quick Examples

### 1. Functional `minimize` with Automatic Autograd
```scheme
(import "optim")

(define (rosenbrock x)
  (let* ((x0 (x 'select 0 0)) (x1 (x 'select 0 1))
         (t1 (x1 'sub (x0 'mul x0))) (t2 ((x0 'neg) 'add 1.0)))
    (((t1 'mul t1) 'mul 100.0) 'add (t2 'mul t2))))

(define x0 (tensor '(-1.2 1.0) 'dtype 'float64))

(minimize rosenbrock x0 'method 'lbfgs 'tol 1e-7)            ; L-BFGS (m=10)
(minimize rosenbrock x0 'method 'bfgs  'tol 1e-7)            ; Full BFGS
(minimize rosenbrock x0 'method 'polak-ribiere 'tol 1e-7)    ; Polak-Ribiere+ CG
(minimize rosenbrock x0 'method 'fletcher-reeves 'tol 1e-7)  ; Fletcher-Reeves CG
(minimize rosenbrock x0 'method 'hager-zhang 'tol 1e-7)      ; Hager-Zhang CG_DESCENT
(minimize rosenbrock x0 'method 'newton-cg 'tol 1e-7)        ; Hessian-Free Newton-CG
(minimize rosenbrock x0 'method 'nelder-mead 'tol 1e-7)      ; Derivative-free Simplex
```

### 2. Explicit Analytical Gradient (No Autograd)
```scheme
(define res
  (minimize (lambda (x) ((((x 'sub c) 'pow 2.0) 'sum) 'mul 0.5))
            x0
            'method 'cg-pr+
            'grad (lambda (x) (x 'sub c))
            'tol 1e-9))
```

### 3. Training a PyTorch `Module` with `LBFGS`, `BFGS`, or `PolakRibiereCG`
```scheme
(import "nnlib")
(import "optim")

(define net (Sequential (Linear 1 16) (Tanh) (Linear 16 16) (Tanh) (Linear 16 1)))
(define opt (LBFGS (net 'parameters) 'history-size 10 'line-search 'strong-wolfe))
;; Or: (PolakRibiereCG (net 'parameters))  /  (FletcherReevesCG (net 'parameters))  /  (BFGS (net 'parameters))

(define res (opt 'optimize! (lambda () (nn-mse-loss (net X) Y)) 50 1e-6))
(println "Final loss:" (dict-ref res 'fun) "iters:" (dict-ref res 'nit))
```

### 4. Matrix-Free Linear Conjugate Gradient ($A x = b$)
```scheme
(define sol (linear-cg A b 'tol 1e-10))                ; dense SPD Tensor A
(define sol2 (linear-cg (lambda (v) ...) b 'tol 1e-10)) ; matrix-free operator
```

---

## Demo & Tests
- Interactive trajectory visualizer: [`examples/applied-math/optim_gui_demo.scm`](../examples/applied-math/optim_gui_demo.scm)
- Terminal benchmark suite: [`examples/applied-math/optim_demo.scm`](../examples/applied-math/optim_demo.scm)
- Automated tests: [`tests/test_optim.scm`](../tests/test_optim.scm)

<!-- doc-nav -->
---

← Previous: [nnlib Deep Learning](nnlib.md) · [Documentation Index](README.md) · Next: [Hardware Acceleration & OpenVINO](accelerators.md) →
