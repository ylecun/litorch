# Symbolic Regression Suite (`packages/symreg`)

`packages/symreg` leverages LiTorch's **homoiconicity** (mathematical formulas *are* native Lisp S-expressions) combined with **native PyTorch Autograd** (`libtorch`) to discover closed-form analytical laws and governing dynamical systems directly from data tensors.

```scheme
(import "symreg" as 'sr)
```

Run the showcase discovery demo (with optional `packages/plot` visualization):
```bash
./litorch examples/applied-math/symreg_demo.scm
```

---

## Three Complementary Discovery Engines

| Engine | Entry Point | Best For |
| :--- | :--- | :--- |
| **1. Hybrid Evolutionary GP + PyTorch Autograd** (PySR-style) | `sr.symreg-evolve` / `(sr.SymbolicRegressor 'method 'gp)` | Arbitrary nested nonlinear compositions (e.g. `2.5*sin(1.7*x) / (1 + x^2)`) with continuous constant optimization via `optim-adam` & Pareto frontier selection |
| **2. SINDy Sparse Regression (STLSQ + Ridge)** | `sr.symreg-sindy` / `sr.sindy-discover-ode` | Instant millisecond-scale sparse polynomial/trig/custom-basis laws and **governing ODE systems** `dx/dt = f(x)` (e.g., Lotka-Volterra, Lorenz, harmonic oscillators) |
| **3. Differentiable Equation Learner (EQL)** | `sr.EQLRegressor` | End-to-end gradient-based neural-symbolic discovery (`id`, `sin`, `cos`, `sq`, `u*v`) with L1 sparsity regularization, weight pruning, polishing & symbolic extraction |
| **Unified Auto-Discovery** | `sr.symreg-auto` / `(sr.fit X y 'method 'auto)` | Runs SINDy first for instant exact recovery, and automatically merges Evolutionary GP + Autograd into one unified Pareto frontier when deeper compositions are needed |

---

## Quick Start

### 1. Discovering an Equation with `SymbolicRegressor`

```scheme
(import "symreg" as 'sr)

(define x (tensor-linspace -3.0 3.0 120))
(define y (+ (* 2.5 (sin x)) (* 0.5 x x) -1.0))

(define model (sr.SymbolicRegressor 'method 'auto 'var-names '(x) 'seed 42))
(model 'fit! x y)

(display (model 'report))       ; PySR-style Hall-of-Fame Pareto table
(model 'equation)               ; -> "2.5*sin(x) + 0.5*x^2 - 1"
(model 'to-latex)               ; -> "2.5 \cdot \sin\left(x\right) + 0.5 \cdot {x}^2 - 1"
(model 'to-pytorch)             ; -> "((2.5 * torch.sin(x)) + ...)"
(model 'diff 'x)                ; -> exact analytical derivative S-expression!
(define y-hat (model 'predict x))
```

### 2. Pure Evolutionary GP + PyTorch Autograd (`symreg-evolve`)

```scheme
(define res (sr.symreg-evolve X y
              'var-names '(m v)
              'unary-ops '(sq neg)
              'binary-ops '(+ - * /)
              'n-generations 35
              'pop-size 45
              'opt-steps 25
              'seed 7))
(display (sr.symreg-pareto-report (dict-ref res 'pareto-front)))
```

### 3. Discovering Governing ODE Systems (`sindy-discover-ode`)

Given time grid `t-grid` (`[N]`) and state trajectory `States` (`[N, D]`):

```scheme
(define ode (sr.sindy-discover-ode t-grid States
              'var-names '(x y z)
              'poly-degree 2
              'include-trig? #f))

(for-each (lambda (line) (display line) (newline))
          (dict-ref ode 'infix-equations))
;; dx/dt = 10*y - 10*x
;; dy/dt = 28*x - y - x*z
;; dz/dt = x*y - 2.6667*z
```

### 4. Differentiable Equation Learner (`EQLRegressor`)

```scheme
(define eql (sr.EQLRegressor))
(eql 'fit! X y 'var-names '(x0 x1) 'epochs 350 'lambda-l1 0.008 'seed 42)
(display (eql 'equation))
(display (eql 'to-latex))
```

---

## Symbolic AST Toolkit (`expr.scm`)

Because expressions are plain Scheme S-expressions (`'(+ (* 2.5 (sin x0)) (sq x1))`), you can manipulate them directly:

- `eval-expr` — vectorized, autograd-compatible PyTorch Tensor evaluator with safe protected math (`/`, `exp`, `log`, `sqrt`, `pow`, `inv`).
- `simplify-expr` — fixed-point algebraic simplifier (constant folding, identity/cancellation rules, associative constant merging).
- `snap-constants` — snaps near-zero and near-integer/half-integer floats cleanly.
- `diff-expr` — exact analytical symbolic differentiation `d(expr)/d(var)`.
- `optimize-constants` — optimizes all numeric leaves of any S-expression via PyTorch `optim-adam`.
- `expr-size`, `expr-depth`, `expr-vars`, `expr-subtrees`, `expr-replace-at`.
- `expr->infix`, `expr->latex`, `expr->pytorch`, `expr->fn`.
- `symreg-pareto-report`, `symreg-best` (PySR log-MSE drop score knee selector).

---

## Automated Tests

```bash
./litorch tests/test_symreg.scm
```
