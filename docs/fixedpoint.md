# Implicit Fixed-Point Dynamical Systems & Recurrent Backpropagation (`packages/fixedpoint`)

`packages/fixedpoint` implements **constant $O(1)$-memory implicit differentiation** for neural networks and dynamical systems defined by their **fixed points / equilibria** — unifying classical **Recurrent Backpropagation (RBP)** (Almeida 1987; Pineda 1987; LeCun 1988), modern **Deep Equilibrium Models** (Bai, Kolter & Koltun 2019; Winston & Kolter 2020), **Non-Conservative Attractor Networks**, and **Implicit Convex Optimization Layers** (Amos & Kolter 2017; Amos 2022).

Together with `lib/nnlib/ebm.scm` and `packages/diffusion`, it completes a three-way unification of implicit & dynamical neural models in LiTorch:

| Paradigm | Package / Base Class | Dynamics | What Is Supervised | Backward Memory |
| :--- | :--- | :--- | :--- | :--- |
| **Scalar EBM** | `lib/nnlib/ebm.scm` (`EBM`) | Conservative $-\nabla_z E_\theta(x, z)$ | Scalar energy $E_\theta(x, z)$ | Contrastive / DSM / Bilevel |
| **Diffusion / Flow** | `packages/diffusion` (`VectorFieldEBM`) | General vector field $v_\theta(x, t)$ | Entire vector field everywhere | $O(1)$ per time sample |
| **Fixed-Point Dynamics** | `packages/fixedpoint` (`FixedPointSystem`) | **Arbitrary non-conservative** $f_\theta(z, x)$ or $\dot{z} = F_\theta(z, x)$ | **Only the fixed points $z^*$** | **$O(1)$ (zero BPTT trajectory!)** |

Import the package with:

```scheme
(import "fixedpoint" as 'fp)
```

---

## Mathematical Principle (Almeida–Pineda–LeCun / IFT)

Consider any differentiable dynamical system $z_{k+1} = f_\theta(z_k, x)$ (or continuous-time $\dot{z} = F_\theta(z, x)$) that converges to a fixed point:

$$z^* = f_\theta(z^*, x) \qquad\text{(or } F_\theta(z^*, x) = 0\text{)}.$$

1. **Forward pass ($O(1)$ memory)**: Solve $z^* = f_\theta(z^*, x)$ inside `no-grad` using Picard, Anderson Acceleration, Broyden, or RK4/Heun ODE integration. **No intermediate trajectory states are stored.**
2. **Adjoint fixed-point equation (Almeida 1987; Pineda 1987; LeCun 1988 Lagrangian)**:
   Given any outer gradient $v = \frac{\partial \mathcal{L}}{\partial z^*}$, solve the linear adjoint system using **matrix-free VJPs** $u \mapsto J_f(z^*, x)^\top u$:
   $$(I - J_f^\top) \lambda^* = v \quad\Longleftrightarrow\quad \lambda^* = J_f^\top \lambda^* + v$$
   via classic **RBP / Neumann** (`'rbp`), **Anderson** (`'anderson`), **GMRES** (`'gmres`), **BiCGSTAB** (`'bicgstab`), exact dense solve (`'exact`), or fast approximations (`'jfb`, `'phantom`).
3. **Exact parameter & input gradients (1 single VJP at $z^*$)**:
   $$\frac{d\mathcal{L}}{d\theta} = \left(\frac{\partial f_\theta(z^*, x)}{\partial \theta}\right)^\top \lambda^*, \qquad \frac{d\mathcal{L}}{dx} = \left(\frac{\partial f_\theta(z^*, x)}{\partial x}\right)^\top \lambda^*.$$

Because `packages/fixedpoint` implements this via LiTorch's native PyTorch `autograd-function`, every `FixedPointSystem` drops directly into `(Sequential ...)` and works with standard `(loss 'backward!)` automatically!

---

## Class Hierarchy

```
Module (lib/nnlib)
 └── FixedPointSystem                 (discrete z_{k+1} = f_theta(z_k, x), O(1)-memory implicit diff)
      ├── ContinuousFixedPoint        (continuous dz/dt = F_theta(z, x), equilibrium F(z*, x) = 0)
      │    └── AlmeidaPinedaRNN       (Almeida 1987 / Pineda 1987 / LeCun 1988 RBP attractor RNN)
      ├── DEQLayer                    (Deep Equilibrium Model, Bai et al. 2019)
      ├── MonotoneDEQ                 (monDEQ, Winston & Kolter 2020 — provably unique global attractor)
      ├── AttractorMemory             (non-conservative pattern & manifold attractor network)
      ├── ImplicitOptLayer            (Amos OptNet — differentiable unconstrained/nonneg/box/simplex QP)
      └── EnergyFixedPoint            (bridge: any scalar EBM -> O(1)-memory bilevel argmin_z E(x, z))

Inferencer / EBMLoss bridges (lib/nnlib/ebm.scm):
 ├── FixedPointInfer (< Inferencer)   (solves fixed point via standard EBM Inferencer interface)
 └── AttractorLoss (< EBMLoss)        (adapts FixedPointSystem.attractor-loss for nnlib's Trainer)
```

---

## Package Layout

| File | Contents |
| :--- | :--- |
| `packages/fixedpoint/package.scm` | Package manifest (`name = "fixedpoint"`). |
| `packages/fixedpoint/solvers.scm` | Forward equilibrium solvers (`fp-solve-picard`, `fp-solve-anderson`, `fp-solve-broyden`, `fp-solve-ode`, `fp-solve`) and matrix-free adjoint linear solvers (`fp-adjoint-rbp`, `fp-adjoint-anderson`, `fp-adjoint-gmres`, `fp-adjoint-bicgstab`, `fp-adjoint-exact`, `fp-adjoint-jfb`, `fp-solve-adjoint`). |
| `packages/fixedpoint/core.scm` | Native `autograd-function` adjoint hook, functional `implicit-fixed-point`, `jacobian-frobenius-reg`, `spectral-radius-estimate`, `FixedPointSystem`, `ContinuousFixedPoint`, `FixedPointInfer`, `AttractorLoss`. |
| `packages/fixedpoint/models.scm` | `AlmeidaPinedaRNN`, `DEQLayer`, `MonotoneDEQ`, `AttractorMemory`, `ImplicitOptLayer`, `EnergyFixedPoint`. |
| `packages/fixedpoint/init.scm` | Entry point, re-exports `Module`/`EBM`/`Cost`/`Inferencer`/`EBMLoss` plus all public symbols. |

---

## Quick Start Examples

### 1. Classic Almeida–Pineda–LeCun Recurrent Backpropagation (Zero BPTT)

```scheme
(import "nnlib" as 'nn)
(import "fixedpoint" as 'fp)

;; Composes directly inside Sequential — (loss 'backward!) runs O(1)-memory RBP!
(define net
  (nn.Sequential
    (nn.Linear 2 8)
    (nn.Tanh)
    (fp.AlmeidaPinedaRNN 8 12 'out-dim 1 'act 'tanh
                         'fwd-solver 'anderson 'bwd-solver 'rbp 'tol 1e-5)))

(define opt (optim-adam (net 'parameters) 0.03))
(opt 'zero-grad!)
(define pred (net X))
(define loss (((pred 'sub Y) 'mul (pred 'sub Y)) 'mean))
(loss 'backward!)   ; Solves (I - J_f^T) lam = dL/dz* in O(1) memory — NO BPTT!
(opt 'step!)
```

### 2. Deep Equilibrium Model (`DEQLayer`) & Monotone DEQ (`MonotoneDEQ`)

```scheme
;; Standard DEQ with Jacobian Frobenius regularization (Bai et al. 2021)
(define deq (fp.DEQLayer 16 'in-dim 8 'hidden 32 'fwd-solver 'anderson 'bwd-solver 'gmres))
(define z*   (deq X))
(define jreg (deq 'jacobian-reg z* X 'n-proj 1))
(define rho  (deq 'spectral-radius z* X 'iters 15))

;; Monotone DEQ (Winston & Kolter 2020): W = (1 - m)I - A^T A + (B - B^T)
;; Guaranteed UNIQUE globally attracting fixed point even though W != W^T!
(define mdeq (fp.MonotoneDEQ 8 16 'm 0.25 'alpha 0.5))
(define z-eq (mdeq X))
```

### 3. Training Non-Conservative Attractors (`AttractorMemory` & `AttractorLoss`)

Place arbitrary stable fixed points in a general (non-gradient) dynamical system without defining an energy function or supervising a full vector field:

```scheme
(define mem   (fp.AttractorMemory 2 'hidden 64 'depth 2 'step-size 0.5 'bound 2.5))
(define aloss (fp.AttractorLoss mem 'noise-std 0.25 'fp-weight 2.0
                                    'basin-weight 0.3 'jac-weight 0.6))
(define patterns (tensor '((1.0 1.0) (-1.0 1.0) (-1.0 -1.0) (1.0 -1.0))))
(define opt (optim-adam (aloss 'parameters) 0.01))

;; Train fixed points + local contraction + O(1) implicit basin pull
(opt 'zero-grad!)
((aloss 'loss patterns) 'backward!)
(opt 'step!)

;; Recall corrupted patterns to their nearest learned attractor
(define recalled (mem 'recall noisy-inputs 'steps 80))
```

### 4. Differentiable Convex Optimization Layer (Brandon Amos — `ImplicitOptLayer`)

Differentiate through constrained QPs $\arg\min_{z \in \mathcal{C}} \frac{1}{2} z^\top Q z + q(x)^\top z$ for `'unconstrained`, `'nonneg`, `'box`, or `'simplex` ($\Delta^{d-1}$ via exact Euclidean simplex projection):

```scheme
(define qp (fp.ImplicitOptLayer 4 'in-dim 4 'constraint 'simplex 'eps 0.15 'tol 1e-6))
(define z* (qp x))           ; z* >= 0, sum(z*) = 1
(define loss (((z* 'sub target-probs) 'mul (z* 'sub target-probs)) 'mean))
(loss 'backward!)            ; Exact KKT gradients dL/dQ and dL/dx in O(1) memory!
```

### 5. Functional One-Liner & Bilevel EBM Bridge (`EnergyFixedPoint`)

```scheme
;; Differentiate through ANY arbitrary Scheme fixed-point closure in O(1) memory:
(define z* (fp.implicit-fixed-point
             (lambda (z) (tensor-tanh ((z 'matmul W) 'add x)))
             z0 'fwd-solver 'anderson 'bwd-solver 'gmres))

;; Differentiate through z*(x) = argmin_z E_theta(x, z) for ANY scalar EBM:
(define efp (fp.EnergyFixedPoint my-ebm 'state-dim 2 'step-size 0.2 'bwd-solver 'gmres))
(define z*  (efp x))
```

---

## Runnable Demos & Automated Tests

```bash
# Terminal showcase (exact RBP/Anderson/GMRES/BiCGSTAB vs BPTT, XOR, monDEQ, Attractors, OptNet, EBM bridge)
./litorch examples/deep-learning/fixedpoint_demo.scm

# Interactive Qt 6 Fixed-Point Attractor & Basins-of-Attraction Studio
# (click to place/remove attractors, pick adjoint solver, restart training & watch phase portrait evolve live!)
./litorch examples/deep-learning/fixedpoint_gui_demo.scm

# Automated 9-section test suite (including exact BPTT & KKT finite-difference gradient verification)
./litorch tests/test_fixedpoint.scm
```

---

← Previous: [Diffusion, Score-Based, Flow Matching, Consistency & DAE](diffusion.md) · [Documentation Index](README.md) · Next: [Native Hugging Face Open-Weights LLM Runtime](llm.md) →
