;; ============================================================================
;; examples/deep-learning/ego_exo_world_model_demo.scm
;; Ego/Exo Factorized World Model Training, Held-Out Testing & Planning Benchmark
;; ============================================================================
;;
;; Demonstrates LiTorch's Ego/Exo factorized JEPA world model (`EgoExoStatePredictor`,
;; cf. Goswami, Krishnamurthy, Rabbat, Khorrami & LeCun, EgoExoWM) with:
;;   - Component 1 (`AnalyticalEgoModel`): free-space agent prediction `(s_ego, u) -> s_ego_free`
;;   - Component 2 (`ExoStatePredictor`):  free-space environment prediction `(s_exo, [z]) -> s_exo_free`
;;   - Component 3 (`EgoExoInteractionModel`): interaction correction `(s_ego_free, s_exo_free) -> (s_ego, s_exo)`
;;
;; Benchmark & 4-Panel Scientific Figure:
;;   1. Held-Out Multi-Step Rollout MSE (H = 1..6): Monolithic CTP-JEPA vs. Ego/Exo (with & without latent z)
;;   2. Zero-Shot Test-Time Ego Gain Shift Sweep (gain 0.15 -> 0.55, trained only at 0.25):
;;      Monolithic degrades sharply while Ego/Exo adapts zero-shot via `(ego-model 'set-gain! g)`!
;;   3. Interaction Decomposition Profile (`predict-decomposed`): verifies interaction corrections
;;      activate cleanly inside contact radius (d < 0.55) and stay near zero in free space!
;;   4. Goal-Directed Object Pushing (`RolloutJEPA.infer` with partial `'exo` goal & exogenous drift `z`)
;;      + Latent-Space MultiModal Ego/Exo JEPA Content-Geometry diagnostics (`evaluate-world-model`)
;;
;; Usage:
;;   ./litorch examples/deep-learning/ego_exo_world_model_demo.scm              ; Interactive Qt 6 plots
;;   ./litorch examples/deep-learning/ego_exo_world_model_demo.scm --smoke-test ; Save /tmp/ego_exo_world_model_demo.png

(import "jepa" as 'jepa)
(import "plot" as 'plt)

(define *smoke-test?* (and (member "--smoke-test" *args*) #t))

(define (r3 x) (/ (round (* x 1000.0)) 1000.0))
(define (r4 x) (/ (round (* x 10000.0)) 10000.0))

(define (count-params mod)
  (let ((acc 0))
    (for-each (lambda (p) (set! acc (+ acc (p 'numel)))) (mod 'parameters))
    acc))

(println "================================================================================")
(println "  LiTorch Ego/Exo Factorized World Model — Training, Test & Adaptation Benchmark")
(println "================================================================================\n")

;; ==================== 0. 2D Agent-Object Contact Pushing + Exogenous Drift Environment ====================
(define *contact-radius* 0.55)
(define *drift-scale*    0.15)
(define *train-gain*     0.25)

(define (env-step p o u z gain)
  "One step of 2D agent (ego `p`) + movable object (exo `o`) physics with exogenous drift `z`
and elastic-like contact pushing when `||p_free - o_free|| < R_c`."
  (let* ((pf   (p 'add (u 'mul gain)))
         (of   (o 'add (z 'mul *drift-scale*)))
         (diff (of 'sub pf))
         (dist ((((diff 'mul diff) 'sum 1 #t) 'add 1e-8) 'sqrt))
         (ov   (nn-relu ((dist 'neg) 'add *contact-radius*)))
         (nrm  (diff 'div dist))
         (o1   (of 'add ((ov 'mul 0.85) 'mul nrm)))
         (p1   (pf 'sub ((ov 'mul 0.15) 'mul nrm))))
    (list p1 o1)))

(define (sample-episodes B T gain)
  "Generate `B` trajectories of length `T` mixing contact-seeking pushes & random exploration."
  (let* ((z-const (((tensor-rand (list B 1 2)) 'mul 2.0) 'sub 1.0))
         (z-all   (z-const 'expand (list B T 2)))
         (o0      ((tensor-randn (list B 2)) 'mul 0.5))
         (off     ((tensor-randn (list B 2)) 'mul 0.65))
         (p0      (o0 'add off))
         (half    (// B 2))
         (seek-m  (tensor-cat (list (tensor-ones (list half 1))
                                    (tensor-zeros (list (- B half) 1))) 0))
         (ps      (list p0))
         (os      (list o0))
         (us      '()))
    (let loop ((t 0) (cp p0) (co o0))
      (when (< t (- T 1))
        (let* ((dir  (co 'sub cp))
               (dn   ((((dir 'mul dir) 'sum 1 #t) 'add 1e-6) 'sqrt))
               (u-sk (((dir 'div dn) 'add ((tensor-randn (list B 2)) 'mul 0.35)) 'clamp -1.0 1.0))
               (u-rd (((tensor-rand (list B 2)) 'mul 2.0) 'sub 1.0))
               (ut   ((u-sk 'mul seek-m) 'add (u-rd 'mul ((seek-m 'neg) 'add 1.0))))
               (nxt  (env-step cp co ut (z-all 'select 1 t) gain)))
          (set! us (cons ut us))
          (set! ps (cons (car nxt) ps))
          (set! os (cons (cadr nxt) os))
          (loop (+ t 1) (car nxt) (cadr nxt)))))
    (let* ((u-last (((tensor-rand (list B 2)) 'mul 2.0) 'sub 1.0))
           (u-seq  (tensor-stack (reverse (cons u-last us)) 1))
           (p-seq  (tensor-stack (reverse ps) 1))
           (o-seq  (tensor-stack (reverse os) 1))
           ;; Monolithic joint views (`'s` = [ego, exo], `'u` = [u, z])
           (joint-s (tensor-cat (list p-seq o-seq) 2))
           (joint-u (tensor-cat (list u-seq z-all) 2)))
      (list (jepa.State 'ego p-seq 'exo o-seq 'period 0.1)
            (jepa.State 'u u-seq 'period 0.1)
            (jepa.State 'z z-all 'period 0.1)
            (jepa.State 's joint-s 'period 0.1)
            (jepa.State 'u joint-u 'period 0.1)))))

;; Fixed held-out test datasets (never seen during training)
(torch-manual-seed! 999)
(define *test-nominal* (sample-episodes 64 10 *train-gain*))
(define *gain-grid*    '(0.15 0.25 0.35 0.45 0.55))
(define *test-shifts*  (map (lambda (g) (cons g (sample-episodes 48 8 g))) *gain-grid*))

;; ==================== 1. Train Monolithic vs. Factorized Ego/Exo CTP-JEPA ====================
(println "[1/4] Training Monolithic CTP-JEPA vs. Factorized Ego/Exo CTP-JEPA (gain=0.25)...")
(torch-manual-seed! 42)

;; Baseline: Monolithic predictor (must learn agent kinematics + exo drift + contact jointly)
(define pred-mono
  (jepa.GatedResidualStatePredictor 4 'action-dim 4 'backbone 'mlp
                                    'hidden-dim 64 'n-layers 2 'gate-init 0.1
                                    'state-modality 's 'action-modality 'u))
(define wm-mono
  (jepa.CTPJEPA (jepa.IdentityStateEncoder) pred-mono (jepa.StateMSECost)
                'max-rollout-steps 2 'regularizer 'none))
(define opt-mono (optim-adam (wm-mono 'parameters) 0.015))

;; Factorized Ego/Exo Predictor:
;;   1. Ego model: Analytical kinematics (0 params)
;;   2. Exo model: Learned gated-residual predictor conditioned on exogenous latent z
;;   3. Interaction model: Translation-invariant contact correction on (s_ego_free, s_exo_free)
(define ego-model
  (jepa.AnalyticalEgoModel 2 'action-dim 2 'mode 'integrator 'gain *train-gain* 'dt 1.0))
(define exo-model
  (jepa.ExoStatePredictor 2 'latent-dim 2 'backbone 'gated-residual
                          'hidden-dim 24 'n-layers 1 'gate-init 0.1))
(define inter-model
  (jepa.EgoExoInteractionModel 2 2 'arch 'mlp 'relative-mode 'relative
                               'hidden-dim 48 'n-layers 2 'gate-init 0.1))
(define pred-ee
  (jepa.EgoExoStatePredictor 2 2 'action-dim 2 'latent-dim 2
    'ego-model ego-model 'exo-model exo-model 'interaction-model inter-model))
(define wm-ee
  (jepa.CTPJEPA (jepa.IdentityStateEncoder) pred-ee (jepa.StateMSECost)
                'max-rollout-steps 2 'regularizer 'none))
(define opt-ee (optim-adam (wm-ee 'parameters) 0.015))

(define pc-ee   (pred-ee 'param-counts))
(define pc-mono (count-params pred-mono))
(println (format "  Parameters: Monolithic=~a | Ego/Exo total=~a (ego=~a, exo=~a, interaction=~a)"
                 pc-mono (dict-ref pc-ee 'total)
                 (dict-ref pc-ee 'ego) (dict-ref pc-ee 'exo) (dict-ref pc-ee 'interaction)))

(define *train-steps* 180)
(for* (step 0 *train-steps*)
  (let* ((b   (sample-episodes 32 8 *train-gain*))
         (lm  (wm-mono 'train-step! opt-mono (list-ref b 3) 'action (list-ref b 4) 'grad-clip 2.0))
         (lee (wm-ee   'train-step! opt-ee   (list-ref b 0) 'action (list-ref b 1)
                                    'latent  (list-ref b 2) 'grad-clip 2.0)))
    (when (or (= step 0) (= step 89) (= step (- *train-steps* 1)))
      (println (format "  step ~a/~a: Monolithic loss=~a | Ego/Exo loss=~a"
                       (+ step 1) *train-steps*
                       (r4 ((dict-ref lm 'loss) 'item))
                       (r4 ((dict-ref lee 'loss) 'item)))))))

;; Evaluate held-out rollout MSE across horizons H = 1..6
(define (eval-mono-mse batch H)
  (no-grad
    (let* ((s-all (list-ref batch 3))
           (u-all (list-ref batch 4))
           (ctx   (s-all 'slice-time 0 1))
           (tgt   (s-all 'slice-time 1 (+ 1 H)))
           (pr    (wm-mono 'rollout ctx H 'u (u-all 'slice-time 0 H)))
           (err   (((pr 'get 's) 'sub (tgt 'get 's)) 'pow 2)))
      ((err 'mean) 'item))))

(define (eval-ee-mse batch H use-z?)
  (no-grad
    (let* ((s-all (list-ref batch 0))
           (u-all (list-ref batch 1))
           (z-all (list-ref batch 2))
           (ctx   (s-all 'slice-time 0 1))
           (tgt   (s-all 'slice-time 1 (+ 1 H)))
           (pr    (wm-ee 'rollout ctx H 'u (u-all 'slice-time 0 H)
                         'latent (if use-z? (z-all 'slice-time 0 H) #f)))
           (ee    (((pr 'get 'ego) 'sub (tgt 'get 'ego)) 'pow 2))
           (ex    (((pr 'get 'exo) 'sub (tgt 'get 'exo)) 'pow 2)))
      (* 0.5 (+ ((ee 'mean) 'item) ((ex 'mean) 'item))))))

(define *horizons*   '(1 2 3 4 5 6))
(define mse-mono-h   (map (lambda (h) (eval-mono-mse *test-nominal* h)) *horizons*))
(define mse-ee-z-h   (map (lambda (h) (eval-ee-mse   *test-nominal* h #t)) *horizons*))
(define mse-ee-noz-h (map (lambda (h) (eval-ee-mse   *test-nominal* h #f)) *horizons*))

(println (format "  Held-Out H=6 Test MSE: Monolithic=~a | Ego/Exo(with z)=~a | Ego/Exo(no z)=~a\n"
                 (r4 (list-ref mse-mono-h 5))
                 (r4 (list-ref mse-ee-z-h 5))
                 (r4 (list-ref mse-ee-noz-h 5))))

;; ==================== 2. Zero-Shot Test-Time Ego Gain Shift Sweep ====================
(println "[2/4] Zero-Shot Test-Time Ego Gain Shift Sweep (0.15 .. 0.55, no retraining)...")

(define shift-mono-mses '())
(define shift-ee-un-mses '())
(define shift-ee-ad-mses '())

(for-each
  (lambda (entry)
    (let* ((g     (car entry))
           (batch (cdr entry))
           (mm    (eval-mono-mse batch 4))
           (_1    (ego-model 'set-gain! *train-gain*))
           (eu    (eval-ee-mse batch 4 #t))
           (_2    (ego-model 'set-gain! g))
           (ea    (eval-ee-mse batch 4 #t)))
      (set! shift-mono-mses  (append shift-mono-mses  (list mm)))
      (set! shift-ee-un-mses (append shift-ee-un-mses (list eu)))
      (set! shift-ee-ad-mses (append shift-ee-ad-mses (list ea)))
      (println (format "  gain=~a: Monolithic=~a | Ego/Exo unadapted=~a | Ego/Exo zero-shot adapted=~a"
                       g (r4 mm) (r4 eu) (r4 ea)))))
  *test-shifts*)
(ego-model 'set-gain! *train-gain*)
(println "")

;; ==================== 3. Interaction Model Decomposition Profile ====================
(println "[3/4] Measuring Interaction Correction Profile vs. Agent-Object Distance...")

(define sep-dists '(0.15 0.25 0.35 0.45 0.55 0.65 0.80 1.00 1.25))
(define pred-exo-deltas '())
(define true-exo-deltas '())
(define pred-ego-deltas '())

(no-grad
  (for-each
    (lambda (d)
      ;; Choose free-space separation `d` directly by setting u=0, z=0, ego=(0,0), exo=(d,0)
      (let* ((s0   (jepa.State 'ego (tensor '(((0.0 0.0))) 'dtype 'float32)
                               'exo (tensor (list (list (list d 0.0))) 'dtype 'float32)))
             (u0   (jepa.State 'u   (tensor '(((0.0 0.0))) 'dtype 'float32)))
             (z0   (jepa.State 'z   (tensor '(((0.0 0.0))) 'dtype 'float32)))
             (dec  (pred-ee 'predict-decomposed s0 u0 z0))
             (dx-p (((((dict-ref dec 'exo-delta) 'pow 2) 'sum) 'sqrt) 'item))
             (de-p (((((dict-ref dec 'ego-delta) 'pow 2) 'sum) 'sqrt) 'item))
             (dx-t (* 0.85 (max 0.0 (- *contact-radius* d)))))
        (set! pred-exo-deltas (append pred-exo-deltas (list dx-p)))
        (set! true-exo-deltas (append true-exo-deltas (list dx-t)))
        (set! pred-ego-deltas (append pred-ego-deltas (list de-p)))))
    sep-dists))

(println (format "  Contact d=0.25: pred ||exo-delta||=~a (true=~a) | Free-space d=1.00: pred=~a (true=0.0)\n"
                 (r3 (list-ref pred-exo-deltas 1))
                 (r3 (list-ref true-exo-deltas 1))
                 (r3 (list-ref pred-exo-deltas 7))))

;; ==================== 4. Goal-Directed Pushing Planning + Latent MultiModal Diagnostics ====================
(println "[4/4] Planning Object Manipulation (`RolloutJEPA.infer`) + Latent Ego/Exo Evaluation...")

(define planner
  (jepa.RolloutJEPA (jepa.IdentityStateEncoder) pred-ee
                    (jepa.StateMSECost 'time-weights 'final)))

(define x0-plan (jepa.State 'ego (tensor '(((-0.42 -0.10))) 'dtype 'float32)
                            'exo (tensor '((( 0.0   0.0 ))) 'dtype 'float32)))
(define xg-plan (jepa.State 'exo (tensor '((( 0.72  0.35))) 'dtype 'float32)))
(define z-plan  (jepa.State 'z   ((tensor '(((0.0 0.20))) 'dtype 'float32) 'expand '(1 6 2))))

(define plan-res
  (planner 'infer x0-plan xg-plan 6
           'latent z-plan
           'inferencer (jepa.CEMInfer 'steps 14 'pop-size 96)
           'u-min -1.0 'u-max 1.0))

(define u-planned (((dict-ref plan-res 'u) 'get 'u) 'reshape '(6 2)))

;; Roll out planned actions in the TRUE simulator to verify physical success!
(define ego-tx '(-0.42))
(define ego-ty '(-0.10))
(define exo-tx '(0.0))
(define exo-ty '(0.0))

(let loop ((t 0)
           (cp (tensor '((-0.42 -0.10)) 'dtype 'float32))
           (co (tensor '(( 0.0   0.0 )) 'dtype 'float32)))
  (when (< t 6)
    (let* ((ut  ((u-planned 'select 0 t) 'unsqueeze 0))
           (zt  (tensor '((0.0 0.20)) 'dtype 'float32))
           (nxt (env-step cp co ut zt *train-gain*))
           (np  (car nxt))
           (no  (cadr nxt)))
      (set! ego-tx (append ego-tx (list (((np 'select 0 0) 'select 0 0) 'item))))
      (set! ego-ty (append ego-ty (list (((np 'select 0 0) 'select 0 1) 'item))))
      (set! exo-tx (append exo-tx (list (((no 'select 0 0) 'select 0 0) 'item))))
      (set! exo-ty (append exo-ty (list (((no 'select 0 0) 'select 0 1) 'item))))
      (loop (+ t 1) np no))))

(let* ((fx (list-ref exo-tx 6))
       (fy (list-ref exo-ty 6))
       (init-d (sqrt (+ (* 0.72 0.72) (* 0.35 0.35))))
       (fin-d  (sqrt (+ (* (- fx 0.72) (- fx 0.72)) (* (- fy 0.35) (- fy 0.35))))))
  (println (format "  CEM Push-to-Goal under exogenous drift z=(0, 0.20): dist ~a -> ~a (final obj=(~a, ~a), goal=(0.72, 0.35))"
                   (r3 init-d) (r3 fin-d) (r3 fx) (r3 fy))))

;; Also run Latent-Space MultiModal Ego/Exo JEPA + Content-Geometry evaluation report
(torch-manual-seed! 7)
(let* ((U-exo  (car (linalg-qr (tensor-randn '(10 2)))))
       (mk-obs (lambda (B T)
                 (let* ((b  (sample-episodes B T *train-gain*))
                        (st (car b))
                        (ps ((st 'get 'ego) 'reshape (list B T 2)))
                        (os ((st 'get 'exo) 'reshape (list B T 2)))
                        (oy ((os 'matmul (U-exo 'transpose 0 1))
                             'add ((tensor-randn (list B T 10)) 'mul 0.06))))
                   (list (jepa.State 'ego ps 'exo oy 'period 0.1)
                         os (cadr b) (caddr b)))))
       (enc-mm (jepa.MultiModalStateEncoder
                 (list (cons 'ego (jepa.IdentityStateEncoder 'in-modality 'ego 'out-modality 'ego))
                       (cons 'exo (jepa.MLPStateEncoder 10 6 'in-modality 'exo 'out-modality 'exo
                                                        'hidden-dim 32 'n-layers 2)))
                 'fuse? #f))
       (prd-mm (jepa.EgoExoStatePredictor 2 6 'action-dim 2 'latent-dim 2
                 'ego-backbone 'analytical 'ego-gain *train-gain*
                 'exo-backbone 'gated-residual 'exo-hidden-dim 24 'exo-n-layers 1
                 'interaction-hidden-dim 32 'interaction-n-layers 1))
       (wm-lat (jepa.CTPJEPA enc-mm prd-mm (jepa.StateMSECost)
                             'max-rollout-steps 2
                             'regularizer 'slow-svreg 'reg-weight 4.0 'slow-weight 'auto 'slow-dim 2
                             'reg-modalities '(exo)))
       (opt-l  (optim-adam (wm-lat 'parameters) 0.015)))
  (for* (st 0 100)
    (let ((b (mk-obs 24 8)))
      (wm-lat 'train-step! opt-l (car b) 'action (caddr b) 'latent (cadddr b) 'grad-clip 2.0)))
  (let* ((tr   (mk-obs 24 8))
         (te   (mk-obs 24 8))
         (z-tr (no-grad ((wm-lat 'encode (car tr)) 'get 'exo)))
         (z-te (no-grad ((wm-lat 'encode (car te)) 'get 'exo)))
         (rep  (jepa.evaluate-world-model z-tr (cadr tr) z-te (cadr te) 'max-samples 160)))
    (println (format "  Latent MultiModal Ego/Exo (10D noisy exo obs -> 6D Slow-SVReg): content-R2=~a | dist-rho=~a | kNN=~a | PR=~a | jag=~a\n"
                     (r3 (dict-ref rep 'content-r2))
                     (r3 (dict-ref rep 'dist-rho))
                     (r3 (dict-ref rep 'knn-overlap))
                     (r3 (dict-ref rep 'participation-ratio))
                     (r3 (dict-ref rep 'jaggedness))))))

;; ==================== 5. Render 2x2 Dark-Theme Scientific Figure ====================
(plt.use-style 'dark)
(define fa   (plt.subplots 2 2 'figsize '(13.6 9.0) 'dpi 100))
(define fig  (car fa))
(define axes (cadr fa))
(define r0   (car axes))
(define r1   (cadr axes))

;; Panel 1: Multi-Step Held-Out Rollout MSE (H = 1..6)
(let ((ax (list-ref r0 0))
      (hs (map exact->inexact *horizons*)))
  (ax 'plot hs mse-mono-h   'lw 2.4 'marker "s" 'color "#f77f00" 'label "Monolithic CTP-JEPA")
  (ax 'plot hs mse-ee-noz-h 'lw 2.0 'marker "^" 'color "#ef476f" 'label "Ego/Exo (no exo latent z)")
  (ax 'plot hs mse-ee-z-h   'lw 2.8 'marker "o" 'color "#06d6a0" 'label "Ego/Exo (with exo latent z)")
  (ax 'set-title! "1. Held-Out Multi-Step Rollout MSE (H = 1..6)")
  (ax 'set-xlabel! "Open-Loop Rollout Horizon H")
  (ax 'set-ylabel! "Mean Squared Error (lower is better)")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-left))

;; Panel 2: Zero-Shot Test-Time Ego Gain Shift Adaptation
(let ((ax (list-ref r0 1)))
  (ax 'plot *gain-grid* shift-mono-mses  'lw 2.4 'marker "s" 'color "#f77f00" 'label "Monolithic (no adaptation)")
  (ax 'plot *gain-grid* shift-ee-un-mses 'lw 2.0 'marker "^" 'color "#ef476f" 'label "Ego/Exo (unadapted ego gain)")
  (ax 'plot *gain-grid* shift-ee-ad-mses 'lw 2.8 'marker "o" 'color "#4cc9f0" 'label "Ego/Exo (zero-shot adapted ego)")
  (ax 'set-title! "2. Zero-Shot Test-Time Ego Gain Shift (trained at 0.25)")
  (ax 'set-xlabel! "Test-Time Agent Actuator Gain")
  (ax 'set-ylabel! "4-Step Rollout MSE")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-left))

;; Panel 3: Interaction Correction Magnitude vs Separation Distance
(let ((ax (list-ref r1 0)))
  (ax 'plot sep-dists true-exo-deltas 'lw 2.4 'color "#ffd166" 'label "True Contact Push ||delta_exo||")
  (ax 'plot sep-dists pred-exo-deltas 'lw 2.6 'marker "o" 'color "#06d6a0" 'label "Learned Interaction ||delta_exo||")
  (ax 'plot sep-dists pred-ego-deltas 'lw 2.0 'marker "s" 'color "#4cc9f0" 'label "Learned Recoil ||delta_ego||")
  (ax 'set-title! "3. Interaction Model Profile (contact radius R_c = 0.55)")
  (ax 'set-xlabel! "Free-Space Agent-Object Distance d")
  (ax 'set-ylabel! "Interaction Correction Norm")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-right))

;; Panel 4: Closed-Loop Goal-Directed Object Pushing Trajectory
(let ((ax (list-ref r1 1)))
  (ax 'plot ego-tx ego-ty 'lw 2.4 'marker "o" 'color "#4cc9f0" 'label "Agent (ego) trajectory")
  (ax 'plot exo-tx exo-ty 'lw 2.8 'marker "s" 'color "#06d6a0" 'label "Object (exo) trajectory")
  (ax 'scatter '(-0.42) '(-0.10) 's 70 'color "#4cc9f0" 'label "Agent start")
  (ax 'scatter '(0.0)   '(0.0)   's 70 'color "#f77f00" 'label "Object start")
  (ax 'scatter '(0.72)  '(0.35)  's 95 'color "#ffd166" 'label "Object goal (0.72, 0.35)")
  (ax 'set-title! "4. Goal-Directed Pushing (Ego/Exo + CEM + Drift z)")
  (ax 'set-xlabel! "Arena X")
  (ax 'set-ylabel! "Arena Y")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-left))

(fig 'suptitle! "LiTorch Ego/Exo Factorized World Model (`EgoExoStatePredictor`: Ego + Exo[z] + Interaction)")

(if *smoke-test?*
    (begin
      (fig 'savefig "/tmp/ego_exo_world_model_demo.png")
      (println "[ego_exo_world_model_demo] Saved /tmp/ego_exo_world_model_demo.png"))
    (fig 'show 'controls? #t 'block? #t))
