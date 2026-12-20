;; examples/deep-learning/ctp_jepa_demo.scm — Causal Temporal JEPA (CTP-JEPA) World-Model Demo
;;
;; Demonstrates `packages/jepa` (`State`, `CTPJEPA`, `CausalTransformerStatePredictor`,
;; `GatedResidualStatePredictor`, SVReg / Slow-SVReg, and `RolloutJEPA.infer` planning):
;;   1. Self-supervised `CTPJEPA` on 2D harmonic oscillator trajectories
;;      (SVReg + diminishing-window rollouts + EBM energy anomaly scoring + linear probe R^2)
;;   2. Action-conditioned `CTPJEPA` world model (`GatedResidualStatePredictor` + Slow-SVReg)
;;      planning trajectories toward target goals via L-BFGS & CEM inference!
;;
;; Run:
;;   ./litorch examples/deep-learning/ctp_jepa_demo.scm

(import "jepa" as 'jepa)
(torch-manual-seed! 42)

(define (r3 x) (/ (round (* x 1000.0)) 1000.0))

(println "=====================================================================")
(println "  LiTorch Causal Temporal JEPA (CTP-JEPA) Demo (`packages/jepa`)")
(println "=====================================================================\n")

;; ---- 1. Self-Supervised CTP-JEPA on 2D Harmonic Oscillator Sequences ----
(println "[1/2] Training Causal Transformer CTP-JEPA (SVReg + 2-step rollout)...")

(define (make-oscillator-batch B T)
  (let* ((phases ((tensor-rand (list B 1)) 'mul 6.283185))
         (omegas (((tensor-rand (list B 1)) 'mul 0.35) 'add 0.25))
         (ts     ((tensor-arange 0 T 1) 'to 'float32))
         (ang    (phases 'add (omegas 'mul (ts 'unsqueeze 0))))
         (x      (ang 'cos))
         (y      (ang 'sin))
         (vx     ((ang 'sin) 'mul (omegas 'neg)))
         (vy     ((ang 'cos) 'mul omegas))
         (raw    (tensor-stack (list x y vx vy) 2)))
    (list (jepa.State 'obs raw 'period 0.1) raw)))

(let* ((enc  (jepa.MLPStateEncoder 4 16 'in-modality 'obs 'out-modality 's 'hidden-dim 32 'n-layers 2))
       (pred (jepa.CausalTransformerStatePredictor 16 'pred-dim 24 'n-layer 2 'n-head 4
                                                   'norm 'rmsnorm 'mlp 'swiglu 'residual? #t))
       (ctp  (jepa.CTPJEPA enc pred (jepa.StateMSECost)
                           'max-rollout-steps 2
                           'regularizer 'svreg 'reg-weight 3.0
                           'stop-grad-target? #f))
       (opt  (optim-adam (ctp 'parameters) 0.015)))
  (for* (step 0 60)
    (let* ((b  (make-oscillator-batch 16 12))
           (ld (ctp 'train-step! opt (car b) 'grad-clip 2.0)))
      (when (or (= step 0) (= step 29) (= step 59))
        (println (format "  step ~a: loss=~a (pred=~a, svreg=~a)"
                         (+ step 1)
                         (r3 ((dict-ref ld 'loss) 'item))
                         (r3 ((dict-ref ld 'pred-loss) 'item))
                         (r3 ((dict-ref ld 'svreg-loss) 'item)))))))
  (let* ((tr   (make-oscillator-batch 16 12))
         (te   (make-oscillator-batch 16 12))
         (bad  (jepa.State 'obs (tensor-randn '(16 12 4)) 'period 0.1))
         (z-tr (no-grad (ctp 'encode (car tr))))
         (z-te (no-grad (ctp 'encode (car te))))
         (r2   (jepa.ridge-probe-r2 z-tr (cadr tr) z-te (cadr te)))
         (e-ok (no-grad ((ctp 'sequence-energy (car te)) 'mean)))
         (e-no (no-grad ((ctp 'sequence-energy bad) 'mean)))
         (diag (jepa.collapse-diagnostics z-te)))
    (println (format "  Probe R^2=~a | PR=~a | E(real)=~a vs E(noise)=~a\n"
                     (r3 r2)
                     (r3 (dict-ref diag 'participation-ratio))
                     (r3 (e-ok 'item))
                     (r3 (e-no 'item))))))

;; ---- 2. Action-Conditioned Slow-SVReg World Model + L-BFGS & CEM Planning ----
(println "[2/2] Training Action-Conditioned Slow-SVReg CTP-JEPA + Planning...")

(define (make-pointmass-batch B T)
  (let* ((a  (((tensor-rand (list B T 2)) 'mul 2.0) 'sub 1.0))
         (x0 (tensor-randn (list B 1 2)))
         (dx ((a 'slice 1 0 (- T 1)) 'mul 0.25))
         (xs (tensor-cat (list x0 (x0 'add (tensor-cumsum dx 1))) 1)))
    (list (jepa.State 'pos xs 'period 0.1) (jepa.State 'u a 'period 0.1))))

(let* ((enc  (jepa.MLPStateEncoder 2 12 'in-modality 'pos 'out-modality 's 'hidden-dim 24 'n-layers 2))
       (pred (jepa.GatedResidualStatePredictor 12 'action-dim 2 'backbone 'mlp 'gate-init 0.1 'hidden-dim 24 'n-layers 2))
       (wm   (jepa.CTPJEPA enc pred (jepa.StateMSECost 'time-weights 'uniform)
                           'max-rollout-steps 2
                           'regularizer 'slow-svreg 'reg-weight 4.0 'slow-weight 'auto 'slow-dim 2
                           'stop-grad-target? #f))
       (opt  (optim-adam (wm 'parameters) 0.015)))
  (for* (step 0 80)
    (let ((b (make-pointmass-batch 24 8)))
      (wm 'train-step! opt (car b) 'action (cadr b) 'grad-clip 2.0)))
  (let* ((x0     (jepa.State 'pos (tensor '(((0.0 0.0))) 'dtype 'float32) 'period 0.1))
         (xg-obs (jepa.State 'pos (tensor '(((0.8 -0.6))) 'dtype 'float32) 'period 0.1))
         (g-lat  (no-grad (wm 'encode xg-obs)))
         ;; Use final-step cost for goal-reaching inference!
         (planner (jepa.RolloutJEPA enc pred (jepa.StateMSECost 'time-weights 'final)))
         (r-lbf   (planner 'infer x0 g-lat 4 'inferencer (jepa.LBFGSInfer 'steps 20) 'u-min -1.0 'u-max 1.0))
         (r-cem   (planner 'infer x0 g-lat 4 'inferencer (jepa.CEMInfer 'steps 8 'pop-size 64) 'u-min -1.0 'u-max 1.0))
         (p-lbf   ((((dict-ref r-lbf 'u) 'get 'u) 'reshape '(4 2)) 'sum 0))
         (p-cem   ((((dict-ref r-cem 'u) 'get 'u) 'reshape '(4 2)) 'sum 0))
         (g2      (tensor '(0.8 -0.6) 'dtype 'float32))
         (d-lbf   ((((((p-lbf 'mul 0.25) 'sub g2) 'pow 2) 'sum) 'sqrt) 'item))
         (d-cem   ((((((p-cem 'mul 0.25) 'sub g2) 'pow 2) 'sum) 'sqrt) 'item)))
    (println (format "  Goal (0.8, -0.6) from (0, 0) in H=4 steps (init dist=1.0): L-BFGS=~a | CEM=~a"
                     (r3 d-lbf) (r3 d-cem)))))

(println "\n=== ctp_jepa_demo.scm DONE ===")
