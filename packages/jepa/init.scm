;; ============================================================================
;; packages/jepa/init.scm — Principled JEPA, XP-JEPA, CTP-JEPA & H-JEPA Library
;; ============================================================================
;;
;; Clean, conceptually minimal class hierarchy:
;;
;;   1. `State` (`state.scm`):
;;        Multi-modal container with user-defined modality fields ('video, 'audio,
;;        'proprio, 'touch, 'text, 'action, ...), canonical 5D `[B, T, C, H, W]`
;;        layout, and shared sequence length `T` & sampling `period`.
;;
;;   2. `Cost` & `Constraints` (`cost.scm`):
;;        - `Cost` (< Module): scalar output + `(cost 'input-specs)` declaring for
;;          each input whether it is `'continuous` or `'discrete` and whether
;;          gradients are available (`'grad?`), informing inference automatically.
;;        - `Constraints` (< Module): safety guardrails (`BoxConstraint`,
;;          `NormConstraint`, `ForbiddenZoneConstraint`, `CompositeConstraints`)
;;          enforced via Augmented Lagrangian constrained optimization (`ConstrainedInfer`).
;;
;;   3. `StateEncoder`, `StatePredictor`, `StateDecoder` (`modules.scm`):
;;        Encoders expose `temporal-stride`, `spatial-stride`, `min-window`, `max-window`.
;;        Predictors expose `min-context` (b >= 1), `max-context`, `strictly-causal?`.
;;        Includes `GatedResidualStatePredictor` (Slow-SVReg, arXiv:2611.35007 Eq. 3),
;;        `CausalTransformerStatePredictor`, `CausalGRUStatePredictor`, `CausalConvStatePredictor`,
;;        `MLPStatePredictor`, `MLPStateEncoder`, `ConvStateEncoder`, `MultiModalStateEncoder`.
;;
;;   4. Inference Hierarchy (`jepa_base.scm`):
;;        - `JEPAbase` (< EBM): inference-only JEPA (encoder, optional action-encoder,
;;          predictor into arbitrary space, Cost, optional Constraints, optional
;;          action-decoder) with automatic or explicit optimization over action `u`
;;          (`LBFGSInfer`, `CGInfer`, `AdamInfer`, `GDInfer`, `CEMInfer`,
;;           `NevergradInfer`, `DiscreteInfer`, `ConstrainedInfer`).
;;        - `RolloutJEPA` (< JEPAbase): multistep auto-regressive rollout applying
;;          `cost` and `constraints` across the entire predicted state trajectory.
;;
;;   5. Training Hierarchy (`xp_jepa.scm`, `ctp_jepa.scm`, `spatial_losses.scm`, `hierarchy.scm`):
;;        - `XPJEPA` (< JEPAbase): 2-encoder cross-prediction JEPA with sample-contrastive
;;          ('infonce, 'hinge, 'contrastive, 'log-loss) AND info-max ('svreg, 'vicreg,
;;          'sigreg, 'barlow) losses, spatial handling ('pool, 'flatten-tokens,
;;          'per-position, 'flatten-features), and auxiliary regularizers ('straightening,
;;          'slowness, 'l1-sparsity, ...).
;;          - `SiameseJEPA` (< XPJEPA): shared architecture & weights.
;;          - `DistilJEPA` (< XPJEPA): self-distillation (DINO / I-JEPA / V-JEPA) with EMA target.
;;        - `CTPJEPA` (< RolloutJEPA): single encoder + strictly causal predictor with
;;          exact diminishing-window multi-step rollout training (times b..T-1, b+1..T-1, ...),
;;          anti-collapse on encoder output (SVReg, Slow-SVReg, VICReg, SIGReg, Barlow),
;;          and configurable `'stop-grad-target?`.
;;        - `HierarchicalJEPA`: multi-timescale stack of `CTPJEPA` levels + coarse-to-fine planning.
;;
;;   6. Content–Geometry & Collapse Diagnostics (`diagnostics.scm`):
;;        `ridge-probe-r2`, `roc-auc-score`, `distance-rank-correlation`, `knn-overlap`,
;;        `trajectory-jaggedness`, `participation-ratio`, `effective-rank`, `evaluate-world-model`.

(define __doc__ "Principled JEPA, XP-JEPA, CTP-JEPA & Hierarchical JEPA library for LiTorch: multi-modal 5D State, input-typed Cost & safety Constraints, EBM inference (L-BFGS/CG/Adam/GD/CEM/Nevergrad/Discrete/Augmented Lagrangian), JEPAbase & RolloutJEPA, XPJEPA/SiameseJEPA/DistilJEPA, diminishing-window CTPJEPA, SVReg/Slow-SVReg/VICReg/SIGReg/contrastive spatial losses (arXiv:2611.35007), HierarchicalJEPA, and Content-Geometry diagnostics.")

(import "nnlib")

;; Re-export unified `lib/nnlib` Cost, Constraints, EBM & Inferencer bindings into `jepa` module
;; without duplicating class instances via a second isolated module load.
(let ((mod (current-module)))
  (when mod
    (for-each
      (lambda (kv) (module-set! mod (car kv) (cdr kv)))
      (list
        (cons 'make-input-spec make-input-spec)
        (cons 'Cost Cost) (cons 'MSECost MSECost) (cons 'L1Cost L1Cost)
        (cons 'SmoothL1Cost SmoothL1Cost) (cons 'CosineCost CosineCost)
        (cons 'CrossEntropyCost CrossEntropyCost) (cons 'FunctionalCost FunctionalCost)
        (cons 'DiscreteCost DiscreteCost) (cons 'CompositeCost CompositeCost) (cons 'SumCost SumCost)
        (cons 'Constraints Constraints) (cons 'BoxConstraint BoxConstraint)
        (cons 'NormConstraint NormConstraint) (cons 'ForbiddenZoneConstraint ForbiddenZoneConstraint)
        (cons 'FunctionalConstraint FunctionalConstraint) (cons 'CompositeConstraints CompositeConstraints)
        (cons 'EBM EBM) (cons 'Inferencer Inferencer)
        (cons 'GDInfer GDInfer) (cons 'AdamInfer AdamInfer) (cons 'LBFGSInfer LBFGSInfer)
        (cons 'CGInfer CGInfer) (cons 'LangevinInfer LangevinInfer)
        (cons 'DiscreteInfer DiscreteInfer) (cons 'CEMInfer CEMInfer)
        (cons 'NevergradInfer NevergradInfer) (cons 'ConstrainedInfer ConstrainedInfer)))))

(load "state.scm")
(load "regularizers.scm")
(load "spatial_losses.scm")
(load "modules.scm")
(load "ego_exo.scm")
(load "jepa_base.scm")
(load "xp_jepa.scm")
(load "ctp_jepa.scm")
(load "hierarchy.scm")
(load "video_hjepa.scm")
(load "diagnostics.scm")

;; Convenience aliases for the unified `lib/nnlib/cost.scm` classes
(define StateMSECost        MSECost)
(define StateL1Cost         L1Cost)
(define StateSmoothL1Cost   SmoothL1Cost)
(define StateCosineCost     CosineCost)
(define StateFunctionalCost FunctionalCost)
(define StateDiscreteCost   DiscreteCost)

(export
  ;; Multi-modal State
  State make-state ensure-state state-from-flat state-cat-time
  ;; Cost & Safety Constraints (unified in lib/nnlib/cost.scm)
  make-input-spec Cost MSECost L1Cost SmoothL1Cost CosineCost CrossEntropyCost
  FunctionalCost DiscreteCost CompositeCost SumCost
  StateMSECost StateL1Cost StateSmoothL1Cost StateCosineCost
  StateFunctionalCost StateDiscreteCost
  Constraints BoxConstraint NormConstraint ForbiddenZoneConstraint
  FunctionalConstraint CompositeConstraints
  ;; State Encoders, Predictors & Decoders
  StateEncoder IdentityStateEncoder MLPStateEncoder ConvStateEncoder MultiModalStateEncoder
  StatePredictor MLPStatePredictor GatedResidualStatePredictor
  CausalTransformerStatePredictor CausalGRUStatePredictor CausalConvStatePredictor
  AnalyticalEgoModel ExoStatePredictor EgoExoInteractionModel EgoExoStatePredictor
  StateDecoder IdentityStateDecoder MLPStateDecoder
  ;; EBM Inferencers (re-exported from nnlib/ebm)
  Inferencer GDInfer AdamInfer LBFGSInfer CGInfer LangevinInfer
  DiscreteInfer CEMInfer NevergradInfer ConstrainedInfer
  ;; Core Inference & Training JEPA Hierarchy
  JEPAbase RolloutJEPA
  XPJEPA SiameseJEPA DistilJEPA
  CTPJEPA
  StateTemporalPooler HierarchicalJEPA
  SpatioTemporal4x4x4Encoder SpatioTemporalConvStatePredictor build-video-hjepa-4x4x4
  ;; Losses, Anti-Collapse Regularizers & EMA
  jepa-prediction-loss
  svreg-loss slowness-loss slow-svreg-loss slow-svreg-loss-dict
  sparse-std-loss sparse-std-loss-dict state-sparse-std-loss SparseStdRegularizer
  vicreg-variance-loss vicreg-covariance-loss vicreg-loss
  sigreg-loss barlow-twins-loss uniformity-loss straightening-loss
  compute-jepa-regularizer
  state-slowness-loss state-info-max-loss state-aux-regularizer
  xp-infonce-loss xp-contrastive-energy-loss
  ema-copy! ema-update! cosine-ema-momentum
  ;; Content-Geometry & Collapse Diagnostics
  ridge-probe-fit ridge-probe-predict ridge-probe-r2
  roc-auc-score linear-probe-auc
  spearman-correlation distance-rank-correlation knn-overlap
  trajectory-jaggedness covariance-eigenvalues participation-ratio
  effective-rank singular-value-spectrum
  collapse-diagnostics evaluate-world-model)
