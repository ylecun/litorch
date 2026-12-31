# Diffusion, Score-Based, Flow Matching, Consistency & DAE Library (`packages/diffusion`)

`packages/diffusion` implements modern generative vector-field models directly on top of LiTorch's **Energy-Based Model (EBM)** hierarchy (`lib/nnlib/ebm.scm`).

Rather than treating scalar EBMs, Denoising Autoencoders (DAEs), Score-Based Diffusion (NCSN/DDPM/EDM), Flow Matching, and Consistency Models as unrelated libraries, `packages/diffusion` unifies them under a single mathematical abstraction:

- A **scalar EBM** (`EBM < Cost < Module`) learns an energy landscape $E_\theta(x) \in \mathbb{R}$ and obtains its dynamics vector field by differentiating the energy: $v_\theta(x) = -\nabla_x E_\theta(x)$.
- A **vector-field EBM** (`VectorFieldEBM < EBM`) learns the dynamics / negative-energy-gradient vector field $v_\theta(x, t)$ directly (a score $s_\theta(x, \sigma) \approx \nabla_x \log p_\sigma(x)$, a denoiser $D_\theta(x, \sigma)$, a noise/velocity predictor $\epsilon_\theta / v_\theta$, or a consistency map $f_\theta(x, \sigma)$), avoiding second-order autograd through $\nabla_x E$ during training while sharing the exact same inference, sampling, and loss interfaces.
- A **Denoising Autoencoder (`DenoisingAutoencoder`)** is the foundational single-scale special case: by Tweedie's formula (Vincent 2011; Alain & Bengio 2014), the denoising residual directly estimates the score field
  $$s_\theta(x, \sigma) = \frac{D_\theta(x, \sigma) - x}{\sigma^2} \approx -\nabla_x E_\sigma(x)$$
  and induces a natural manifold energy $E(x) = \frac{1}{2}\|D_\theta(x) - x\|^2$ that vanishes on the data manifold.

Import the package with:

```scheme
(import "diffusion" as 'diff)
```

---

## Class Hierarchy

```
Module (lib/nnlib)
 ├── Cost
 │    └── EBM                                  (scalar energy E(x) -> [B])
 │         └── VectorFieldEBM                  (direct vector-field EBM: vector-field, score, velocity, denoise, energy, loss, sample)
 │              ├── EnergyGradientEBM          (wraps ANY scalar EBM as conservative -grad_x E via autograd-grad)
 │              ├── DenoisingAutoencoder       (DAE special case: Tweedie score, manifold energy, walk-jump/Langevin)
 │              ├── ScoreModel                 (NCSN / SMLD: multi-scale geometric DSM + Annealed Langevin)
 │              ├── DDPM                       (discrete VP diffusion: eps/x0/v-pred, DDPM/DDIM, CFG)
 │              ├── EDMDiffusion               (Karras et al. 2022 preconditioning + 2nd-order Heun ODE/churn)
 │              ├── FlowMatching               (Rectified Flow, OT-CFM, Trig/VP, Euler/Midpoint/Heun/RK4, Reflow, log-prob)
 │              └── ConsistencyModel           (Song et al. 2023 exact boundary condition, CT + EMA, 1-step & multistep)
 ├── Inferencer
 │    ├── VectorFieldInfer                     (deterministic gradient flow dx = lr * v(x, t))
 │    ├── LangevinFieldInfer                   (single-scale Langevin & multi-scale Annealed Langevin MCMC)
 │    ├── FlowODEInfer                         (Euler, Midpoint, Heun, RK4 ODE integrator for Flow / PF-ODE)
 │    └── DDIMInfer                            (accelerated deterministic/stochastic DDIM sampler)
 ├── EBMLoss
 │    ├── DenoisingScoreMatchingLoss           (works on BOTH scalar EBMs via create-graph? #t AND VectorFieldEBMs)
 │    ├── SlicedScoreMatchingLoss              (Hyvarinen / Song Hutchinson-trace SSM on scalar EBMs or VectorFieldEBMs)
 │    └── VectorFieldLoss                      (adapts any VectorFieldEBM.loss for nnlib's Trainer)
 └── Backbones & Utilities
      ├── NoiseSchedule, EMAWeights
      ├── SinusoidalTimeEmbedding, TimeCondResBlock, TimeCondMLP
      └── TimeCondConvBlock, TimeCondUNet2d
```

Every `Inferencer` and `EBMLoss` in `packages/diffusion` transparently accepts **both** scalar `EBM` instances (wrapping them automatically in `EnergyGradientEBM`) and direct `VectorFieldEBM` subclasses.

---

## Package Layout

| File | Contents |
| :--- | :--- |
| `packages/diffusion/package.scm` | Package manifest (`name = "diffusion"`). |
| `packages/diffusion/schedules.scm` | Tensor broadcasting helpers, beta schedules (`linear`, `quadratic`, `sigmoid`, `cosine`), sigma schedules (`geometric`, `karras`), `NoiseSchedule`, and `EMAWeights`. |
| `packages/diffusion/arch.scm` | `SinusoidalTimeEmbedding`, `TimeCondResBlock`, `TimeCondMLP` (continuous/discrete CFG conditioning), `TimeCondConvBlock`, and compact 2D `TimeCondUNet2d`. |
| `packages/diffusion/core.scm` | `VectorFieldEBM`, `EnergyGradientEBM`, `VectorFieldInfer`, `LangevinFieldInfer`, `FlowODEInfer`, `DenoisingScoreMatchingLoss`, `SlicedScoreMatchingLoss`, `VectorFieldLoss`. |
| `packages/diffusion/models.scm` | `DenoisingAutoencoder`, `ScoreModel`, `DDPM`, `DDIMInfer`, `EDMDiffusion`, `FlowMatching`, `ConsistencyModel`. |
| `packages/diffusion/init.scm` | Module entry point, re-exports `EBM`/`Cost`/`Inferencer`/`EBMLoss`/`LangevinInfer`/`GDInfer` plus all public symbols. |

---

## Quick Start Examples

### 1. Scalar EBM ↔ Vector-Field Bridge (DSM, SSM & Langevin)

Train a standard scalar `MLPEBM` directly with Denoising Score Matching (`DenoisingScoreMatchingLoss`) or Sliced Score Matching (`SlicedScoreMatchingLoss`) using higher-order autograd, then sample using `LangevinFieldInfer`:

```scheme
(import "nnlib" as 'nn)
(import "diffusion" as 'diff)

;; Use smooth activations (SiLU/GELU) for higher-order autograd through -grad_x E
(define ebm (nn.MLPEBM (nn.Sequential (nn.Linear 2 48) (nn.SiLU)
                                      (nn.Linear 48 48) (nn.SiLU)
                                      (nn.Linear 48 1))))
(define dsm (diff.DenoisingScoreMatchingLoss ebm 'sigma 0.25))
(define opt (optim-adam (ebm 'parameters) 0.005))

;; Training step
(opt 'zero-grad!)
(define loss (dsm 'loss x-batch))
(loss 'backward!)
(opt 'step!)

;; Sample via Langevin dynamics on -grad_x E_theta(x)
(define sampler (diff.LangevinFieldInfer ebm 'steps 60 'step-size 0.03 'y-shape '(128 2)))
(define samples (sampler 'infer))
```

You can also wrap any scalar `EBM` explicitly with `(diff.EnergyGradientEBM ebm)` to expose `score`, `vector-field`, and `denoise` (via Tweedie's formula $x + \sigma^2 s(x)$).

### 2. Denoising Autoencoder (Special Case of Score-Based EBM)

```scheme
(define net (diff.TimeCondMLP 2 'hidden 64 'depth 2 'time-dim 32))
(define dae (diff.DenoisingAutoencoder net 'sigma 0.25 'residual? #t))
(define opt (optim-adam (dae 'parameters) 0.003))

;; Train with denoising MSE: E[ ||D(x + sigma*eps) - x||^2 ]
(opt 'zero-grad!)
((dae 'loss x-batch) 'backward!)
(opt 'step!)

;; Tweedie score, manifold energy 0.5 ||D(x) - x||^2, and Walk-Jump sampling
(define sc      (dae 'score x-query))
(define energy  (dae 'energy x-query))
(define samples (dae 'sample '(256 2) 'steps 50 'method 'walk-jump))
```

`sigma` can be a single float (classic fixed-scale DAE) or a `(sigma-min sigma-max)` pair for log-uniform multi-scale denoising. `sample` supports `'method 'walk-jump` (Langevin walk + final empirical-Bayes denoising jump), `'langevin`, and `'denoise` (iterated denoising).

### 3. ScoreModel (NCSN / SMLD + Annealed Langevin Dynamics)

```scheme
(define sm (diff.ScoreModel (diff.TimeCondMLP 2 'hidden 64 'depth 2)
                            'sigma-max 3.0 'sigma-min 0.02 'num-levels 10))
;; Multi-scale sigma^2-weighted DSM loss
(define loss (sm 'loss x-batch))
;; Annealed Langevin Dynamics across the geometric noise ladder
(define samples (sm 'sample '(128 2) 'steps-per-level 15 'step-size 2e-5))
```

### 4. DDPM & DDIM with Classifier-Free Guidance (CFG)

Supports `'cosine`, `'linear`, `'quadratic`, and `'sigmoid` schedules; `'eps`, `'x0`, and `'v` parameterizations; exact algebraic conversion between `eps`, `x0`, `v`, and `score`; ancestral DDPM and accelerated DDIM (`eta = 0` deterministic, `eta = 1` stochastic):

```scheme
(define net  (diff.TimeCondMLP 2 'hidden 64 'depth 2 'num-classes 2))
(define ddpm (diff.DDPM net 'num-steps 100 'schedule 'cosine
                            'pred-type 'v 'cond-drop-prob 0.15))

;; Conditional training (labels randomly dropped to null token K for CFG)
(define loss (ddpm 'loss x-batch class-ids))

;; Fast 15-step deterministic DDIM with CFG scale 2.0
(define c0 (tensor-zeros '(64) 'dtype 'int64))
(define samples (ddpm 'sample '(64 2) 'sampler 'ddim 'steps 15 'eta 0.0
                              'cond c0 'cfg-scale 2.0))

;; Or use DDIMInfer as a standalone EBM Inferencer
(define ddim (diff.DDIMInfer ddpm 'steps 15 'eta 0.0 'cfg-scale 2.0))
(define out  (ddim 'infer c0 'y-shape '(2)))
```

### 5. EDMDiffusion (Karras et al. 2022)

Implements exact EDM preconditioning ($c_\text{skip}, c_\text{out}, c_\text{in}, c_\text{noise}$), log-normal noise sampling, variance-balanced loss weighting, and the 2nd-order Heun ODE sampler with optional stochastic churn (`'s-churn > 0`):

```scheme
(define edm (diff.EDMDiffusion (diff.TimeCondMLP 2 'hidden 64 'depth 2)
                               'sigma-min 0.01 'sigma-max 5.0 'sigma-data 0.7))
(define loss    (edm 'loss x-batch))
(define samples (edm 'sample '(256 2) 'steps 18 's-churn 0.0))
```

### 6. Flow Matching (Rectified Flow, OT-CFM, Trigonometric Interpolants, Reflow & Exact Log-Prob)

```scheme
(define fm (diff.FlowMatching (diff.TimeCondMLP 2 'hidden 64 'depth 2)
                              'path 'ot-cfm 'sigma-min 0.001))

;; Train with minibatch Optimal Transport Conditional Flow Matching
(define loss (fm 'loss x-batch))

;; Sample via FlowODEInfer ('euler | 'midpoint | 'heun | 'rk4)
(define samples (fm 'sample '(256 2) 'steps 15 'solver 'heun))

;; 2-Rectified Flow (Reflow) straightening on coupled (z0, x1) pairs
(define pair (fm 'reflow-pairs '(128 2) 'steps 15 'solver 'heun))
(define reflow-loss (fm 'loss-paired (car pair) (cdr pair)))

;; Continuous log-likelihood via Instantaneous Change of Variables (t = 1 -> 0)
(define logp (fm 'log-prob x-query 'steps 16 'n-proj 4))
```

Supported `'path` options: `'linear` / `'rectified` (Rectified Flow), `'ot-cfm` (minibatch Sinkhorn/Hungarian OT coupling for straight paths), and `'trig` / `'cosine` / `'vp` (variance-preserving trigonometric interpolant $x_t = \cos(\frac{\pi}{2}t)x_0 + \sin(\frac{\pi}{2}t)x_1$).

### 7. Consistency Model (1-Step & Multistep Generation)

Enforces the exact boundary condition $f_\theta(x, \sigma_\min) = x$ and trains via Consistency Training with an EMA target network:

```scheme
(define cm  (diff.ConsistencyModel (diff.TimeCondMLP 2 'hidden 64 'depth 2)
                                   'sigma-min 0.002 'sigma-max 3.0
                                   'sigma-data 0.7 'num-scales 12 'ema-decay 0.96))
(define opt (optim-adam (cm 'parameters) 0.003))

;; Consistency Training step
(opt 'zero-grad!)
((cm 'loss x-batch) 'backward!)
(opt 'step!)
(cm 'update-target!)   ; update EMA target weights after each step

;; 1-step or multistep generation
(define s1 (cm 'sample '(256 2) 'steps 1))
(define s4 (cm 'sample '(256 2) 'steps 4))
```

### 8. 2D Image Generation with `TimeCondUNet2d` & `VectorFieldLoss`

`TimeCondUNet2d` handles `[B, C, H, W]` image tensors with sinusoidal time embeddings, GroupNorm + FiLM residual conv blocks, and optional class conditioning for CFG. Wrap any `VectorFieldEBM` with `VectorFieldLoss` to plug directly into `lib/nnlib`'s `Trainer`:

```scheme
(define unet (diff.TimeCondUNet2d 1 'base-ch 32 'time-dim 64 'num-classes 10))
(define fm2d (diff.FlowMatching unet 'path 'linear 'cond-drop-prob 0.1))
(define vfl  (diff.VectorFieldLoss fm2d))

;; Compatible with (optim-adam (vfl 'parameters) ...) or nnlib's Trainer
(define loss (vfl 'loss img-batch label-batch))
(define gen  (fm2d 'sample '(4 1 28 28) 'steps 20 'solver 'heun
                           'cond (tensor '(0 1 2 3) 'dtype 'int64) 'cfg-scale 2.0))
```

---

## API Reference

### Schedules & EMA (`schedules.scm`)

- `(linear-beta-schedule T ['beta-start 1e-4] ['beta-end 0.02])` -> 1D float32 `Tensor [T]`
- `(quadratic-beta-schedule T ['beta-start 1e-4] ['beta-end 0.02])` -> 1D float32 `Tensor [T]`
- `(sigmoid-beta-schedule T ['beta-start 1e-4] ['beta-end 0.02])` -> 1D float32 `Tensor [T]`
- `(cosine-beta-schedule T ['s 0.008] ['max-beta 0.999])` -> 1D float32 `Tensor [T]`
- `(geometric-sigma-schedule N ['sigma-max 10.0] ['sigma-min 0.01])` -> descending 1D `Tensor [N]`
- `(karras-sigma-schedule N ['sigma-min 0.002] ['sigma-max 80.0] ['rho 7.0] ['append-zero? #f])` -> descending 1D `Tensor`
- `(NoiseSchedule T ['kind 'cosine] ['beta-start 1e-4] ['beta-end 0.02] ['device 'cpu])` — Precomputes $\beta_t, \alpha_t, \bar{\alpha}_t, \sqrt{\bar{\alpha}_t}, \sqrt{1 - \bar{\alpha}_t}$, posterior variance, and exposes `q-sample`, `predict-x0-from-eps`, `predict-eps-from-x0`, `predict-x0-from-v`, `predict-eps-from-v`, `v-target`, `to!`.
- `(EMAWeights module ['decay 0.999] ['warmup-steps 0])` — Shadow parameter exponential moving average with `update!`, `apply-to!`, `restore!`, and `with-ema` (scoped evaluation under EMA weights).

### Architectures (`arch.scm`)

- `(SinusoidalTimeEmbedding dim ['max-period 10000.0] ['scale 1.0] ['device 'cpu])`
- `(TimeCondResBlock dim time-dim ['dropout 0.0] ['device 'cpu])` — Pre-LayerNorm + SiLU + FiLM `(1 + scale)*h + shift` residual block.
- `(TimeCondMLP in-dim ['out-dim in-dim] ['hidden 128] ['depth 3] ['time-dim 64] ['num-classes #f] ['cond-dim #f] ['time-scale 100.0] ['dropout 0.0] ['device 'cpu])` — Supports continuous scalar/vector `t`, discrete class labels (`num-classes`, with null CFG token at index `K`), or continuous conditioning vectors (`cond-dim`).
- `(TimeCondConvBlock in-ch out-ch time-dim ['groups 8] ['device 'cpu])`
- `(TimeCondUNet2d channels ['base-ch 32] ['time-dim 64] ['num-classes #f] ['time-scale 100.0] ['device 'cpu])` — 2-level residual UNet for `[B, C, H, W]` images.

### Core Bridge, Inferencers & Losses (`core.scm`)

- `VectorFieldEBM` (`< EBM`): Base class defining `vector-field`, `score`, `velocity`, `denoise`, `energy`, `loss`, `sample`, `null-cond-id`, `to!`.
- `(EnergyGradientEBM scalar-ebm ['time-dependent? #f])` (`< VectorFieldEBM`): Wraps any scalar `EBM` (`lib/nnlib/ebm.scm`) as a conservative vector-field EBM via `-grad_x E(x)` (`autograd-grad`).
- `(VectorFieldInfer [ebm] ['steps 30] ['step-size 0.05] ['grad-clip #f] ['y-shape #f] ['init-y #f] ['init-std 1.0] ['return-trajectory #f])`
- `(LangevinFieldInfer [ebm] ['steps 40] ['step-size 0.01] ['sigmas #f] ['steps-per-level 10] ['denoise-final? #t] ['grad-clip #f] ['cfg-scale 1.0] ...)`
- `(FlowODEInfer [ebm] ['steps 40] ['solver 'heun] ['t-start 0.0] ['t-end 1.0] ['cfg-scale 1.0] ...)`
- `(DenoisingScoreMatchingLoss ebm ['sigma 0.1] ['sigma-min #f] ['sigma-max #f] ['weight-by-sigma2? #t])`
- `(SlicedScoreMatchingLoss ebm ['n-proj 1] ['proj 'rademacher])`
- `(VectorFieldLoss vf-ebm)` — Adapts `(vf-ebm 'loss x [cond])` as an `EBMLoss` for `Trainer`.

### Model Families (`models.scm`)

- `(DenoisingAutoencoder backbone ['sigma 0.1] ['residual? #t] ['time-conditioned? #f] ['cond-drop-prob 0.0] ['device #f])`
- `(ScoreModel backbone ['sigma-max 5.0] ['sigma-min 0.02] ['num-levels 10] ['cond-drop-prob 0.0] ['device #f])`
- `(DDPM backbone ['num-steps 200] ['schedule 'cosine] ['pred-type 'eps] ['beta-start 1e-4] ['beta-end 0.02] ['clip-x0 #f] ['cond-drop-prob 0.0] ['device #f])`
- `(DDIMInfer [ddpm] ['steps 25] ['eta 0.0] ['cfg-scale 1.0] ['y-shape #f] ['return-trajectory #f])`
- `(EDMDiffusion backbone ['sigma-min 0.002] ['sigma-max 80.0] ['sigma-data 0.5] ['p-mean -1.2] ['p-std 1.2] ['rho 7.0] ['cond-drop-prob 0.0] ['device #f])`
- `(FlowMatching backbone ['path 'linear] ['sigma-min 1e-4] ['cond-drop-prob 0.0] ['device #f])`
- `(ConsistencyModel backbone ['sigma-min 0.002] ['sigma-max 5.0] ['sigma-data 0.5] ['rho 7.0] ['num-scales 18] ['ema-decay 0.99] ['cond-drop-prob 0.0] ['device #f])`

---

## Runnable Demos & Automated Tests

```bash
# Terminal showcase of all 6 paradigms (EBM, DAE, DDPM/DDIM+CFG, EDM, OT-CFM, Consistency)
./litorch examples/deep-learning/diffusion_demo.scm

# Interactive Qt 6 Drawing Pad, Live Training & Vector-Field Studio
# (draw custom 2D manifolds / spray samples, restart training & watch all 6 fields evolve live!)
# The default `--device auto` picks CUDA/XPU/MPS when available, otherwise CPU.
./litorch examples/deep-learning/diffusion_gui_demo.scm
./litorch examples/deep-learning/diffusion_gui_demo.scm --dataset moons
./litorch examples/deep-learning/diffusion_gui_demo.scm --no-autostart
./litorch examples/deep-learning/diffusion_gui_demo.scm --save diffusion_fields.png
./litorch examples/deep-learning/diffusion_gui_demo.scm --device cuda   # force an NVIDIA GPU
./litorch examples/deep-learning/diffusion_gui_demo.scm --device cpu    # force CPU

# Run the 9-section automated test suite
./litorch tests/test_diffusion.scm
```

---

← Previous: [JEPA, CTP-JEPA & Hierarchical JEPA](jepa.md) · [Documentation Index](README.md) · Next: [Implicit Fixed-Point Dynamics, RBP, DEQ & OptNet](fixedpoint.md) →
