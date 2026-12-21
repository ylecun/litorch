;; examples/deep-learning/diffusion_demo.scm — Unified EBM, Diffusion, Flow Matching & Consistency Demo
;;
;; Showcases `packages/diffusion` built directly on top of LiTorch's EBM class hierarchy
;; (`VectorFieldEBM < EBM < Cost < Module`, `Inferencer`, `EBMLoss`):
;;
;;   1. Scalar `EBM` + `DenoisingScoreMatchingLoss` (conservative vector field `-grad_x E(x)`)
;;   2. `DenoisingAutoencoder` (DAE special case: Tweedie score & manifold energy `0.5 ||D(x)-x||^2`)
;;   3. `DDPM` / `DDIM` (cosine schedule, v-prediction, Classifier-Free Guidance on 2 modes)
;;   4. `EDMDiffusion` (Karras et al. 2022 preconditioning + 2nd-order Heun ODE)
;;   5. `FlowMatching` (OT-CFM straight paths + continuous `log-prob` via change of variables)
;;   6. `ConsistencyModel` (Consistency Training + 1-step & 4-step sampling)
;;
;; Usage:
;;   ./litorch examples/deep-learning/diffusion_demo.scm
;;   ./litorch examples/deep-learning/diffusion_demo.scm --steps 200

(import "nnlib" as 'nn)
(import "diffusion" as 'diff)

(define (%parse-steps args default-steps)
  (let loop ((xs args))
    (cond
      ((null? xs) default-steps)
      ((and (equal? (car xs) "--steps") (pair? (cdr xs)))
       (let ((v (string->number (cadr xs))))
         (if (and v (>= v 10)) (inexact->exact (round v)) default-steps)))
      (else (loop (cdr xs))))))

(define *steps* (%parse-steps *args* 160))
(torch-manual-seed! 42)

(define (fmt3 x) (/ (round (* x 1000.0)) 1000.0))

(define (repeat-fn n fn)
  (let loop ((i 0))
    (when (< i n) (fn i) (loop (+ i 1)))))

;; Synthetic 2D unit-circle dataset: x = (cos theta, sin theta)
(define (sample-circle n)
  (let* ((th ((tensor-rand (list n 1)) 'mul (* 2.0 3.141592653589793))))
    (tensor-cat (list (th 'cos) (th 'sin)) 1)))

(define (mean-radius-err pts)
  (no-grad
    (let* ((r (((pts 'mul pts) 'sum 1) 'sqrt)))
      ((((r 'sub 1.0) 'abs) 'mean) 'item))))

(define (mean-radius pts)
  (no-grad
    (((((pts 'mul pts) 'sum 1) 'sqrt) 'mean) 'item)))

;; Probe points on vs off the unit circle
(define *probe-on*  (tensor '((1.0 0.0) (0.0 1.0) (-1.0 0.0) (0.0 -1.0))))
(define *probe-off* (tensor '((0.0 0.0) (2.0 0.0) ( 0.0 2.0) (-2.0 0.0))))

(println "======================================================================")
(println "  LiTorch Diffusion, Flow Matching & EBM Unification Demo")
(println "  Training steps per model:" *steps*)
(println "======================================================================")

;; ----------------------------------------------------------------------------
;; 1. Scalar EBM trained with Denoising Score Matching (`EnergyGradientEBM`)
;; ----------------------------------------------------------------------------
(println "\n--- 1. Scalar EBM (MLPEBM) + DenoisingScoreMatchingLoss ---")
(let* ((ebm  (nn.MLPEBM (nn.Sequential (nn.Linear 2 48) (nn.SiLU)
                                       (nn.Linear 48 48) (nn.SiLU)
                                       (nn.Linear 48 1))))
       (dsm  (diff.DenoisingScoreMatchingLoss ebm 'sigma 0.25))
       (opt  (optim-adam (ebm 'parameters) 0.005)))
  (repeat-fn *steps* (lambda (i)
    (opt 'zero-grad!)
    (let ((l (dsm 'loss (sample-circle 128))))
      (l 'backward!)
      (opt 'step!))))
  (let* ((e-on  (((ebm 'energy *probe-on*)  'mean) 'item))
         (e-off (((ebm 'energy *probe-off*) 'mean) 'item))
         (inf   (diff.LangevinFieldInfer ebm 'steps 60 'step-size 0.03 'y-shape '(256 2)))
         (pts   (inf 'infer)))
    (println "  Energy: on-circle =" (fmt3 e-on) "  off-circle =" (fmt3 e-off))
    (println "  Langevin samples (n=256): mean |r| =" (fmt3 (mean-radius pts))
             "  mean |r - 1| =" (fmt3 (mean-radius-err pts)))))

;; ----------------------------------------------------------------------------
;; 2. Denoising Autoencoder (Special Case of Score-Based EBM)
;; ----------------------------------------------------------------------------
(println "\n--- 2. DenoisingAutoencoder (Tweedie Score & Manifold Energy) ---")
(let* ((net (diff.TimeCondMLP 2 'hidden 64 'depth 2 'time-dim 32))
       (dae (diff.DenoisingAutoencoder net 'sigma 0.25))
       (opt (optim-adam (dae 'parameters) 0.003)))
  (repeat-fn *steps* (lambda (i)
    (opt 'zero-grad!)
    (let ((l (dae 'loss (sample-circle 128))))
      (l 'backward!)
      (opt 'step!))))
  (let* ((e-on  (((dae 'energy *probe-on*)  'mean) 'item))
         (e-off (((dae 'energy *probe-off*) 'mean) 'item))
         (sc-in (((dae 'score (tensor '((2.0 0.0)))) 'select 0 0) '->list))
         (pts   (dae 'sample '(256 2) 'steps 50 'method 'walk-jump)))
    (println "  Manifold energy 0.5||D(x)-x||^2: on-circle =" (fmt3 e-on)
             "  off-circle =" (fmt3 e-off))
    (println "  Tweedie score at (2.0, 0.0):" (map fmt3 sc-in) " (points inward toward r=1)")
    (println "  Walk-jump samples (n=256): mean |r| =" (fmt3 (mean-radius pts))
             "  mean |r - 1| =" (fmt3 (mean-radius-err pts)))))

;; ----------------------------------------------------------------------------
;; 3. DDPM & DDIM (Cosine Schedule, v-prediction, Classifier-Free Guidance)
;; ----------------------------------------------------------------------------
(println "\n--- 3. DDPM / DDIM (Cosine, v-pred + CFG on 2-Class Mixture) ---")
(let* ((net  (diff.TimeCondMLP 2 'hidden 64 'depth 2 'time-dim 32 'num-classes 2))
       (ddpm (diff.DDPM net 'num-steps 60 'schedule 'cosine 'pred-type 'v 'cond-drop-prob 0.15))
       (opt  (optim-adam (ddpm 'parameters) 0.004)))
  (repeat-fn *steps* (lambda (i)
    (opt 'zero-grad!)
    ;; Class 0 centered at (-2, 0), Class 1 centered at (+2, 0)
    (let* ((half 64)
           (x0   (((tensor-randn (list half 2)) 'mul 0.25) 'add (tensor '(-2.0 0.0))))
           (x1   (((tensor-randn (list half 2)) 'mul 0.25) 'add (tensor '( 2.0 0.0))))
           (x    (tensor-cat (list x0 x1) 0))
           (c    (tensor-cat (list (tensor-zeros (list half) 'dtype 'int64)
                                   (tensor-ones  (list half) 'dtype 'int64)) 0))
           (l    (ddpm 'loss x c)))
      (l 'backward!)
      (opt 'step!))))
  (let* ((c0  (tensor-zeros '(128) 'dtype 'int64))
         (c1  (tensor-ones  '(128) 'dtype 'int64))
         (s0  (ddpm 'sample '(128 2) 'sampler 'ddim 'steps 15 'eta 0.0 'cond c0 'cfg-scale 2.0))
         (s1  (ddpm 'sample '(128 2) 'sampler 'ddim 'steps 15 'eta 0.0 'cond c1 'cfg-scale 2.0))
         (m0  (((s0 'select 1 0) 'mean) 'item))
         (m1  (((s1 'select 1 0) 'mean) 'item)))
    (println "  DDIM-15 (CFG=2.0): class-0 mean x =" (fmt3 m0) " (target -2.0)"
             "  class-1 mean x =" (fmt3 m1) " (target +2.0)")))

;; ----------------------------------------------------------------------------
;; 4. EDMDiffusion (Karras Preconditioning + 2nd-Order Heun ODE)
;; ----------------------------------------------------------------------------
(println "\n--- 4. EDMDiffusion (Karras Preconditioning + Heun ODE) ---")
(let* ((net (diff.TimeCondMLP 2 'hidden 64 'depth 2 'time-dim 32))
       (edm (diff.EDMDiffusion net 'sigma-min 0.01 'sigma-max 5.0 'sigma-data 0.7))
       (opt (optim-adam (edm 'parameters) 0.003)))
  (repeat-fn *steps* (lambda (i)
    (opt 'zero-grad!)
    (let ((l (edm 'loss (sample-circle 128))))
      (l 'backward!)
      (opt 'step!))))
  (let ((pts (edm 'sample '(256 2) 'steps 18)))
    (println "  EDM Heun-18 samples (n=256): mean |r| =" (fmt3 (mean-radius pts))
             "  mean |r - 1| =" (fmt3 (mean-radius-err pts)))))

;; ----------------------------------------------------------------------------
;; 5. FlowMatching (OT-CFM Straight Paths + Continuous Log-Prob)
;; ----------------------------------------------------------------------------
(println "\n--- 5. FlowMatching (OT-CFM + Heun ODE + Continuous Log-Prob) ---")
(let* ((net (diff.TimeCondMLP 2 'hidden 64 'depth 2 'time-dim 32))
       (fm  (diff.FlowMatching net 'path 'ot-cfm 'sigma-min 0.001))
       (opt (optim-adam (fm 'parameters) 0.004)))
  (repeat-fn *steps* (lambda (i)
    (opt 'zero-grad!)
    (let ((l (fm 'loss (sample-circle 128))))
      (l 'backward!)
      (opt 'step!))))
  (let* ((pts    (fm 'sample '(256 2) 'steps 15 'solver 'heun))
         (lp-on  (((fm 'log-prob *probe-on*  'steps 12 'n-proj 4) 'mean) 'item))
         (lp-off (((fm 'log-prob *probe-off* 'steps 12 'n-proj 4) 'mean) 'item)))
    (println "  OT-CFM Heun-15 samples (n=256): mean |r| =" (fmt3 (mean-radius pts))
             "  mean |r - 1| =" (fmt3 (mean-radius-err pts)))
    (println "  Continuous log p(x): on-circle =" (fmt3 lp-on) "  off-circle =" (fmt3 lp-off))))

;; ----------------------------------------------------------------------------
;; 6. ConsistencyModel (1-Step & 4-Step Generation)
;; ----------------------------------------------------------------------------
(println "\n--- 6. ConsistencyModel (1-Step & 4-Step Generation) ---")
(let* ((net (diff.TimeCondMLP 2 'hidden 64 'depth 2 'time-dim 32))
       (cm  (diff.ConsistencyModel net 'sigma-min 0.002 'sigma-max 3.0
                                       'sigma-data 0.7 'num-scales 12 'ema-decay 0.96))
       (opt (optim-adam (cm 'parameters) 0.003)))
  (repeat-fn *steps* (lambda (i)
    (opt 'zero-grad!)
    (let ((l (cm 'loss (sample-circle 128))))
      (l 'backward!)
      (opt 'step!)
      (cm 'update-target!))))
  (let ((s1 (cm 'sample '(256 2) 'steps 1))
        (s4 (cm 'sample '(256 2) 'steps 4)))
    (println "  1-step samples (n=256): mean |r| =" (fmt3 (mean-radius s1))
             "  mean |r - 1| =" (fmt3 (mean-radius-err s1)))
    (println "  4-step samples (n=256): mean |r| =" (fmt3 (mean-radius s4))
             "  mean |r - 1| =" (fmt3 (mean-radius-err s4)))))

(println "\n=== Diffusion & Flow Matching Demo Complete ===")
