;; ============================================================================
;; packages/diffusion/init.scm — Unified EBM-Based Diffusion, Flow Matching & DAE Package
;; ============================================================================
;;
;; Unifies scalar Energy-Based Models (`lib/nnlib/ebm.scm`) with direct vector-field
;; generative models:
;;
;;   EBM (< Cost < Module)
;;    └── VectorFieldEBM                 (learns gradient / dynamics vector field directly)
;;         ├── EnergyGradientEBM         (wraps any scalar EBM as conservative -grad_x E)
;;         ├── DenoisingAutoencoder      (DAE special case; Tweedie score & manifold energy)
;;         ├── ScoreModel                (NCSN / SMLD multi-scale DSM + Annealed Langevin)
;;         ├── DDPM                      (discrete VP diffusion: eps/x0/v-pred, DDPM/DDIM/CFG)
;;         ├── EDMDiffusion              (Karras et al. 2022 preconditioning + 2nd-order Heun)
;;         ├── FlowMatching              (Rectified Flow, OT-CFM, Trig/VP Interpolants, Reflow, log-prob)
;;         └── ConsistencyModel          (Song et al. 2023 1-step & multistep Consistency Training)
;;
;; Usage:
;;   (import "diffusion" as 'diff)

(define __doc__ "Unified EBM-based Diffusion, Score-Based, Flow Matching, Consistency & Denoising Autoencoder library for LiTorch.")

(import "nnlib")

;; Re-export key EBM/Inferencer/Loss base classes into the module namespace
(let ((mod (current-module)))
  (when mod
    (for-each
      (lambda (kv) (module-set! mod (car kv) (cdr kv)))
      (list
        (cons 'EBM EBM) (cons 'Cost Cost) (cons 'Inferencer Inferencer)
        (cons 'EBMLoss EBMLoss) (cons 'LangevinInfer LangevinInfer)
        (cons 'GDInfer GDInfer)))))

(load "schedules.scm")
(load "arch.scm")
(load "core.scm")
(load "models.scm")

(export
  ;; Re-exported EBM base classes
  EBM Cost Inferencer EBMLoss LangevinInfer GDInfer
  ;; Schedules & EMA
  linear-beta-schedule quadratic-beta-schedule sigmoid-beta-schedule cosine-beta-schedule
  geometric-sigma-schedule karras-sigma-schedule
  NoiseSchedule EMAWeights
  ;; Architectures
  SinusoidalTimeEmbedding TimeCondResBlock TimeCondMLP
  TimeCondConvBlock TimeCondUNet2d
  ;; Core EBM <-> VectorField Bridge & Inferencers
  VectorFieldEBM EnergyGradientEBM
  VectorFieldInfer LangevinFieldInfer FlowODEInfer DDIMInfer
  ;; Training Losses
  DenoisingScoreMatchingLoss SlicedScoreMatchingLoss VectorFieldLoss
  ;; Generative Model Families (< VectorFieldEBM < EBM)
  DenoisingAutoencoder ScoreModel DDPM EDMDiffusion FlowMatching ConsistencyModel)
