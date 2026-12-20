# JEPA, XP-JEPA, CTP-JEPA & Hierarchical JEPA (`packages/jepa`)

LiTorch's **`packages/jepa`** implements a clean, conceptually minimal JEPA class hierarchy built on multi-modal 5D **`State`** objects, input-typed **`Cost`** and safety **`Constraints`** modules, and LiTorch's full **`EBM`** inference stack (L-BFGS, Polak–Ribière CG, Adam, GD, Langevin, CEM, Nevergrad, Discrete, and Augmented Lagrangian constrained optimization).

```
State  (user-defined modalities: 'video, 'audio, 'proprio, 'touch, ..., each [B, T, C, H, W], shared T & period)
Cost (< Module)          — scalar [B] output + (input-specs): continuous/discrete & grad?
Constraints (< Module)   — safety guardrails (Box, Norm, ForbiddenZone, Composite)
StateEncoder (< Module)  — temporal-stride, spatial-stride, min-window, max-window
StatePredictor (< Module)— min-context (b >= 1), max-context, strictly-causal?
StateDecoder (< Module)  — optional action decoder u* -> a*

EBM (< Cost)
└── JEPAbase             — inference-only JEPA (encoder, optional action-encoder, predictor into arbitrary space,
    │                      Cost, optional Constraints, optional action-decoder, auto/explicit action optimization)
    ├── RolloutJEPA      — multistep auto-regressive inference (cost & constraints over ENTIRE trajectory)
    │   └── CTPJEPA      — Causal Temporal Prediction training (1 encoder + strictly causal predictor,
    │                      exact diminishing-window multi-step rollouts, anti-collapse on encoder output)
    └── XPJEPA           — Cross-Prediction training (2 encoders x->s_x, y->s_y, optional action/mask encoder,
        │                  sample-contrastive OR info-max spatial losses + auxiliary regularizers)
        ├── SiameseJEPA  — shared architecture & weights (encoder-y == encoder)
        └── EMAJEPA      — self-distillation (DINO / I-JEPA / V-JEPA: EMA target encoder + stop-grad)

HierarchicalJEPA         — multi-timescale stack of CTPJEPA levels + StateTemporalPooler + coarse-to-fine planning
```

---

## 1. Multi-Modal `State` ([state.scm](../packages/jepa/state.scm))

Every modality field holds a canonical 5D tensor `[Batch, Sequence, Channels, Height, Width]` (2D/3D/4D tensors are automatically promoted). All modalities in a `State` share the same batch size `B`, sequence length `T`, and temporal sampling `period`.

```scheme
(import "jepa" as 'jepa)

(define x (jepa.State 'video   (tensor-randn '(4 10 3 32 32))
                      'proprio (tensor-randn '(4 10 8))
                      'touch   (tensor-randn '(4 10 4))
                      'period  0.05))

(x 'shape 'video)    ; => (4 10 3 32 32)
(x 'shape 'proprio)  ; => (4 10 8 1 1)
(x 'slice-time 2 6)  ; => new State across all modalities covering steps [2, 6)
```

---

## 2. `Cost`, `Constraints` & `EBM` Inferencers ([cost.scm](../lib/nnlib/cost.scm), [ebm.scm](../lib/nnlib/ebm.scm))

`Cost` and `Constraints` live centrally in **`lib/nnlib/cost.scm`** and are inherited directly by **`EBM`** (`EBM < Cost` — an EBM is a `Cost` with inference-by-search!):

- **`Cost` (`< Module`)**: Outputs a per-sample scalar tensor `[B]` on BOTH raw PyTorch `Tensor`s and multi-modal `State`s, and declares **`(cost 'input-specs)`** — for each input, whether it is `'continuous` or `'discrete`, and whether gradients are available (`'grad?`). `EBM` and `JEPAbase` inspect these specs to automatically pick an admissible inference procedure (`'auto` → `LBFGSInfer` when continuous+differentiable, `CEMInfer` when continuous+non-differentiable, `DiscreteInfer` when discrete).
  - Concrete costs: `MSECost`, `L1Cost`, `SmoothL1Cost`, `CosineCost`, `CrossEntropyCost`, `FunctionalCost`, `DiscreteCost`, `CompositeCost` (`SumCost`), with `'time-weights 'uniform | 'final | 'exp-weighted` ($2^t$ weighting from [arXiv:2611.35007](https://arxiv.org/html/2611.35007) App. C.3).
- **`Constraints` (`< Module`)**: Safety guardrails (`BoxConstraint`, `NormConstraint`, `ForbiddenZoneConstraint`, `FunctionalConstraint`, `CompositeConstraints`) enforced via **Augmented Lagrangian** optimization (`ConstrainedInfer`).
- **`EBM` (`< Cost`) & Inferencers** (`lib/nnlib/ebm.scm`): Built-in polymorphic `(ebm 'infer x... ['inferencer <Inferencer>])` accepting any bound or unbound `Inferencer` (`GDInfer`, `AdamInfer`, `LBFGSInfer`, `CGInfer`, `LangevinInfer`, `CEMInfer`, `NevergradInfer`, `DiscreteInfer`, `ConstrainedInfer`, or custom subclasses) with zero symbol-dispatch overhead.

---

## 3. Inference Hierarchy: `JEPAbase` & `RolloutJEPA` ([jepa_base.scm](../packages/jepa/jepa_base.scm))

- **`JEPAbase` (`< EBM`)**: Inference-only JEPA. Makes **no assumption** that predicted state `sp` lives in the same space as `s` or `x`. Tracks encoder/predictor temporal & spatial strides (`min-window`, `max-window`), supports optional `action-encoder` (`a -> u`) and `action-decoder` (`u* -> a*`), and optimizes `u*` via `(jepa 'infer x goal ['inferencer (LBFGSInfer 'steps 20)])`.
- **`RolloutJEPA` (`< JEPAbase`)**: Assumes predictor output lives in the same space as `s`, applies the predictor auto-regressively for `horizon` steps via `(rollout s-ctx horizon 'u u-seq)`, and evaluates **both `cost` and `constraints` across the entire predicted trajectory**:

```scheme
(define rjepa
  (jepa.RolloutJEPA encoder predictor (jepa.MSECost 'time-weights 'final)
    'constraints (jepa.CompositeConstraints
                   (jepa.ForbiddenZoneConstraint 'pos '(0.75 0.0) 0.45)
                   (jepa.BoxConstraint 'u -1.0 1.0 'target 'action))
    'inferencer  (jepa.AdamInfer 'steps 45 'lr 0.08)))

(define plan (rjepa 'infer x-start x-goal 6 'outer-steps 7))
```

---

## 4. Training Hierarchy: `XPJEPA` & `CTPJEPA`

### Cross-Prediction JEPA: `XPJEPA`, `SiameseJEPA`, `EMAJEPA` ([xp_jepa.scm](../packages/jepa/xp_jepa.scm))
- **`XPJEPA` (`< JEPAbase`)**: Two encoders (`encoder` for $x \to s_x$, `encoder-y` for $y \to s_y$), optional `action-encoder` for transformations/corruptions/masks $a \to u$, `predictor` $P(s_x, u) \to \hat{s}_y$, and `cost` prediction energy.
  - **Sample-contrastive losses**: `'infonce`, `'hinge` (`'margin`), `'contrastive`, `'log-loss`.
  - **Info-max losses**: `'svreg`, `'vicreg`, `'sigreg`, `'barlow`, `'direct`.
  - **Spatial handling** (`'spatial-mode`) for 5D `[B, T, C, H, W]` representations: `'pool`, `'flatten-tokens`, `'per-position`, `'flatten-features`.
  - **Auxiliary regularizers** (`'aux-regs`): `'straightening`, `'slowness`, `'l1-sparsity`, `'l2-norm`, `'uniformity`, or custom lambdas.
- **`SiameseJEPA` (`< XPJEPA`)**: Shared architecture & weights (`encoder-y == encoder`).
- **`EMAJEPA` (`< XPJEPA`)**: Self-distillation (DINO / I-JEPA / V-JEPA) with EMA target encoder (`update-target!`) and stop-gradient.

### Causal Temporal Prediction JEPA: `CTPJEPA` ([ctp_jepa.scm](../packages/jepa/ctp_jepa.scm))
- **`CTPJEPA` (`< RolloutJEPA`)**: Single encoder on sequence $x \to s$ (times $0 \dots T-1$), optional action encoder, and strictly causal GPT-style predictor (`min-context` $b \ge 1$).
- **Exact diminishing-window multi-step autoregressive rollouts**:
  - Iteration $k = 1$: runs predictor on $s[0 \dots T-1]$ → valid predictions for times $b \dots T$; prediction cost applied to overlap **$b \dots T-1$** (length $T - b$).
  - Iteration $k \ge 2$: prepends encoder warm-up items $s[k-1 \dots b+k-3]$ (length $b-1$) before $p^{(k-1)}[b+k-2 \dots T-1]$, runs predictor → prediction cost applied to overlap **$b+k-1 \dots T-1$** (length $T - b - k + 1$).
  - Continues up to `max-rollout-steps` or automatically stops at $K_{\max} = T - b$ (when overlap vanishes).
- **Anti-collapse & Sparsity on encoder output `s` (and optional latent `u`/`z`)**: `'svreg` (Eq. 1), `'slow-svreg` (Eq. 1+2 with `GatedResidualStatePredictor` Eq. 3, [arXiv:2611.35007](https://arxiv.org/html/2611.35007)), `'sparse-std` / `'sparse-l1` (L1 sparsity + per-component batch std hinge / squared-hinge $\max(0, \gamma - \sigma_j)$, [arXiv:2601.05230](https://arxiv.org/abs/2601.05230), also available as standalone `SparseStdRegularizer`, `sparse-std-loss`, `state-sparse-std-loss`, and via `'latent-regularizer` on latent variables/actions), `'vicreg`, `'sigreg`, `'barlow`, `'none`, with configurable `'stop-grad-target?` (`#f` or `#t`).

```scheme
;; Standalone or attached L1 + Std-Hinge Sparsity Regularizer (Garrido et al., arXiv:2601.05230)
(define sparse-reg
  (jepa.SparseStdRegularizer 'l1-weight 0.5 'std-weight 4.0 'gamma 1.0 'hinge 'squared-hinge))
(define reg-loss (sparse-reg z)) ;; works on raw Tensor [B, D] / [B, T, D] OR multi-modal 5D State

;; Or directly inside CTPJEPA (on state `s` and/or latent/action variable `u`):
(define ctp
  (jepa.CTPJEPA
    (jepa.MLPStateEncoder 12 8 'in-modality 'obs 'out-modality 's)
    (jepa.GatedResidualStatePredictor 8 'action-dim 4 'backbone 'transformer 'gate-init 0.1 'min-context 2)
    (jepa.StateMSECost 'time-weights 'exp-weighted)
    'action-encoder (jepa.MLPStateEncoder 2 4 'in-modality 'a 'out-modality 'u)
    'max-rollout-steps 3          ;; or 'max (= T - b)
    'regularizer 'sparse-std 'l1-weight 0.2 'std-weight 4.0 'gamma 1.0 'hinge 'squared-hinge
    'latent-regularizer sparse-reg 'latent-reg-weight 1.0
    'stop-grad-target? #f))
```

---

## 5. Ego/Exo Factorized Predictor (`EgoExoStatePredictor`, [ego_exo.scm](../packages/jepa/ego_exo.scm))

Implements Agent–Environment factorization for world models (cf. Goswami, Krishnamurthy, Rabbat, Khorrami & LeCun, *EgoExoWM*). The world state is partitioned into **agent (`'ego`)** and **environment (`'exo`)** components (either as separate `State` modalities via `'state-layout 'modalities` or sliced from a single `'s` tensor via `'state-layout 'split`), and dynamics are factorized into three pluggable modules:

1. **Ego Model** (`ego-model`, e.g. `AnalyticalEgoModel` or any `StatePredictor` / procedure): `(s_ego, u) -> s_ego_free` — predicts the next agent state in the absence of environment interaction (0 trainable parameters when analytical, enabling zero-shot test-time adaptation via `set-gain!` / `set-dt!`).
2. **Exo Model** (`exo-model`, e.g. `ExoStatePredictor` with `'identity`, `'gated-residual`, `'mlp`, `'transformer`, `'gru`, `'conv`): `(s_exo, [z]) -> s_exo_free` — predicts the next environment state in the absence of agent interaction, optionally conditioned on an exogenous latent variable `z`.
3. **Interaction Model** (`interaction-model`, e.g. `EgoExoInteractionModel` with `'arch 'mlp` or `'cross-attention`, optional `'relative-mode 'concat | 'concat-diff | 'relative`): `(s_ego_free, s_exo_free) -> (s_ego_next, s_exo_next)` — applies gated residual corrections to account for agent–environment interactions.

```scheme
(define pred
  (jepa.EgoExoStatePredictor 2 6 'action-dim 2 'latent-dim 2
    'ego-model   (jepa.AnalyticalEgoModel 2 'action-dim 2 'gain 0.25)
    'exo-model   (jepa.ExoStatePredictor 6 'latent-dim 2 'backbone 'gated-residual)
    'interaction-arch 'mlp 'interaction-hidden-dim 48))

;; Inspect free-space predictions and interaction deltas:
(define dec (pred 'predict-decomposed s u z)) ;; #dict('ego-free 'exo-free 'ego-delta 'exo-delta 'predicted)

;; Plug directly into CTPJEPA (training with optional exogenous latent z & reg-modalities) & RolloutJEPA:
(define wm (jepa.CTPJEPA enc pred (jepa.StateMSECost) 'max-rollout-steps 2 'regularizer 'slow-svreg 'reg-modalities '(exo)))
(wm 'train-step! opt x 'action u 'latent z)
```

---

## 6. Multi-Timescale `HierarchicalJEPA` & 4×4×4 Video H-JEPA ([hierarchy.scm](../packages/jepa/hierarchy.scm), [video_hjepa.scm](../packages/jepa/video_hjepa.scm))

- **`HierarchicalJEPA`**: Stacks $L \ge 2$ `CTPJEPA` levels with `StateTemporalPooler` (`'stride` / `'mean`) or built-in strided encoders, propagating `State` periods (`period * stride`), supporting both joint multi-level training (`train-step!`), **separate stage-by-stage training** (`stage-parameters`, `encode-up-to`, `encode-all-chunked`, `set-stage-rollout-steps!`, `train-stage-step!` with configurable `1..16` auto-regressive steps), and coarse-to-fine planning (`plan-hierarchical`).
- **4×4×4 Spatiotemporal Video Hierarchy (`video_hjepa.scm`)**:
  - `SpatioTemporal4x4x4Encoder` (`< StateEncoder`): 3-layer conv encoder (`8x8` stride `2x2` spatial -> `k=8` stride `4` strictly causal temporal -> `8x8` stride `2x2` spatial) with exact causal `encode-chunked` for constant-memory encoding of 32s+ (`512+` frame) `256x256 @ 16 Hz` clips.
  - `SpatioTemporalConvStatePredictor` (`< StatePredictor`): 3–6 layer strictly causal (2+1)D residual spatiotemporal conv predictor with LayerScale gating operating natively on `[B, T, C, H, W]` (`64x64`, `16x16`, `4x4`, `1x1`).
  - `build-video-hjepa-4x4x4`: One-call builder for the 4-stage `16 Hz 256x256 -> 4 Hz 64x64 -> 1 Hz 16x16 -> 1/4 Hz 4x4 -> 1/16 Hz 1x1` SVReg `CTPJEPA` hierarchy.

---

## Running Tests & Demos

```bash
# Comprehensive test suite (123 assertions covering the full class hierarchy, Ego/Exo, sparse-std & 4x4x4 video H-JEPA)
./litorch tests/test_jepa.scm

# CTP-JEPA oscillator + Slow-SVReg planning demo
./litorch examples/deep-learning/ctp_jepa_demo.scm

# Interactive 4-panel showcase (Circle SVReg, Arm+Object Slow-SVReg, Safe RolloutJEPA, H-JEPA)
./litorch examples/deep-learning/jepa_world_model_demo.scm

# Ego/Exo Factorized World Model training, held-out rollout, zero-shot ego shift & pushing benchmark
./litorch examples/deep-learning/ego_exo_world_model_demo.scm

# 4-stage 4x4x4 spatiotemporal Video Hierarchical JEPA (256x256 @ 16 Hz, 32s–64s clips, separate stage training)
./litorch examples/deep-learning/video_hjepa_4x4x4_demo.scm --smoke-test
```
