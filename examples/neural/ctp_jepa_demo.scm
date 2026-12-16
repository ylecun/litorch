;; examples/neural/ctp_jepa_demo.scm — Causal Temporal JEPA (CTP-JEPA) World-Model Demo
;;
;; Demonstrates the `lib/nnlib/jepa.scm` class hierarchy:
;;   1. Self-supervised CTP-JEPA (`MLPEncoder` + EMA target encoder + `CausalTransformerPredictor`
;;      with RMSNorm/SwiGLU + VICReg anti-collapse + multi-step auto-regressive rollout loss)
;;      trained on 2D harmonic oscillator trajectories, followed by a frozen linear probe
;;      and EBM anomaly/energy scoring.
;;   2. `ActionConditionedCTPJepa` world model (`MLPEncoder` + `CausalGRUPredictor`)
;;      trained on 2D controlled point-mass dynamics, followed by latent-space Gradient MPC
;;      (`plan`) and Cross-Entropy Method (`plan-cem`) goal reaching.
;;
;; Usage:
;;   ./litorch examples/neural/ctp_jepa_demo.scm

(load "lib/nnlib/nnlib.scm")

(define (fmt3 x) (/ (round (* x 1000.0)) 1000.0))

;; ==================== Part 1: Self-Supervised CTP-JEPA ====================

(println "=== Part 1: Self-Supervised CTP-JEPA (EMA + Causal Transformer + VICReg) ===")

(define (sample-oscillator-trajectories B T)
  (let* ((phases ((tensor-rand (list B 1)) 'mul 6.283185))
         (omegas (((tensor-rand (list B 1)) 'mul 0.30) 'add 0.20))
         (radii  (((tensor-rand (list B 1)) 'mul 0.60) 'add 0.70))
         (ts     ((tensor-arange 0 T 1) 'to 'float32))
         (ang    (phases 'add (omegas 'mul (ts 'unsqueeze 0))))
         (x      ((ang 'cos) 'mul radii))
         (y      ((ang 'sin) 'mul radii))
         (vx     (((ang 'sin) 'mul (omegas 'neg)) 'mul radii))
         (vy     (((ang 'cos) 'mul omegas) 'mul radii)))
    (tensor-stack (list x y vx vy) 2)))

(let* ((enc-on  (MLPEncoder 4 24 'hidden-dim 48 'n-layers 2 'norm #f))
       (enc-tgt (MLPEncoder 4 24 'hidden-dim 48 'n-layers 2 'norm #f))
       (pred    (CausalTransformerPredictor 24 'pred-dim 32 'n-layer 2 'n-head 4
                                            'norm 'rmsnorm 'mlp 'swiglu 'residual? #t))
       (jepa    (CTPJEPA enc-on pred
                         'target-encoder enc-tgt
                         'ema-momentum 0.96
                         'metric 'l2
                         'rollout-steps 3
                         'var-weight 1.0
                         'cov-weight 0.04))
       (opt     (optim-adam (jepa 'parameters) 0.012))
       (steps   60))
  (println (format "Trainable parameters: ~a (target EMA encoder frozen)" (jepa 'num-parameters)))
  (for* (step 0 steps)
    (let* ((x  (sample-oscillator-trajectories 24 14))
           (m  (cosine-ema-momentum step steps 0.94 0.995))
           (ld (jepa 'train-step! opt x 'grad-clip 2.0 'ema-momentum m)))
      (when (or (= step 0) (= (% (+ step 1) 15) 0))
        (println (format "  Step ~a/~a | total=~a | pred=~a | var=~a | cov=~a | ema=~a"
                         (+ step 1) steps
                         (fmt3 ((dict-ref ld 'loss) 'item))
                         (fmt3 ((dict-ref ld 'pred-loss) 'item))
                         (fmt3 ((dict-ref ld 'var-loss) 'item))
                         (fmt3 ((dict-ref ld 'cov-loss) 'item))
                         (fmt3 m))))))

  ;; Evaluate EBM sequence energy: physically valid trajectories vs random noise
  (let* ((x-val  (sample-oscillator-trajectories 32 14))
         (x-shuf (tensor-randn '(32 14 4)))
         (e-val  (no-grad ((jepa 'energy x-val) 'mean)))
         (e-shuf (no-grad ((jepa 'energy x-shuf) 'mean))))
    (println (format "  Sequence Energy: valid physics = ~a | corrupted noise = ~a"
                     (fmt3 (e-val 'item)) (fmt3 (e-shuf 'item)))))

  ;; Frozen Linear Probe: decode physical state (x, y, vx, vy) from frozen JEPA embeddings
  (let* ((probe (Linear 24 4))
         (popt  (optim-adam (probe 'parameters) 0.05)))
    (for* (k 0 60)
      (let* ((x   (sample-oscillator-trajectories 24 10))
             (emb (no-grad ((jepa 'encode x) 'detach)))
             (hat (probe emb))
             (mse (((hat 'sub x) 'pow 2) 'mean)))
        (optim-zero-grad! popt)
        (mse 'backward!)
        (optim-step! popt)))
    (let* ((x-te (sample-oscillator-trajectories 32 10))
           (hat  (no-grad (probe (jepa 'encode x-te))))
           (mse  ((((hat 'sub x-te) 'pow 2) 'mean) 'item))
           (var  ((((x-te 'sub (x-te 'mean)) 'pow 2) 'mean) 'item))
           (r2   (- 1.0 (/ mse var))))
      (println (format "  Frozen Linear Probe R^2 on state (x,y,vx,vy): ~a (MSE=~a)"
                       (fmt3 r2) (fmt3 mse))))))

;; ==================== Part 2: Action-Conditioned CTP-JEPA World Model & Planning ====================

(println "\n=== Part 2: Action-Conditioned CTP-JEPA World Model + Latent MPC Planning ===")

(define (sample-controlled-trajectories B T)
  ;; Controlled 2D point-mass: p_{t+1} = p_t + 0.25 * a_t
  (let* ((acts (((tensor-rand (list B T 2)) 'mul 2.0) 'sub 1.0))
         (p0   (tensor-randn (list B 1 2)))
         (dp   ((acts 'slice 1 0 (- T 1)) 'mul 0.25))
         (pos  (tensor-cat (list p0 (p0 'add (tensor-cumsum dp 1))) 1)))
    (list pos acts)))

(let* ((enc  (MLPEncoder 2 16 'hidden-dim 32 'n-layers 2 'norm #f))
       (pred (CausalGRUPredictor 16 'hidden-dim 32 'action-dim 2 'residual? #t))
       (wm   (ActionConditionedCTPJepa enc pred 2
                                       'target-encoder 'shared
                                       'var-weight 1.0 'cov-weight 0.04
                                       'rollout-steps 3))
       (opt  (optim-adam (wm 'parameters) 0.02)))
  (for* (step 0 80)
    (let* ((ba (sample-controlled-trajectories 32 10))
           (ld (wm 'train-step! opt (car ba) 'actions (cadr ba) 'grad-clip 2.0)))
      (when (or (= step 0) (= (+ step 1) 80))
        (println (format "  World-Model Step ~a/80 | loss=~a"
                         (+ step 1) (fmt3 ((dict-ref ld 'loss) 'item)))))))

  ;; Plan a 6-step action sequence in latent space from (-0.5, -0.3) -> (0.7, 0.5)
  (let* ((p-start (tensor '(-0.5 -0.3) 'dtype 'float32))
         (p-goal  (tensor '( 0.7  0.5) 'dtype 'float32))
         (x-ctx   ((p-start 'reshape '(1 1 2)) 'expand '(1 2 2)))
         (x-goal  (p-goal 'reshape '(1 2)))
         (gd-res  (wm 'plan x-ctx x-goal 6 'steps 50 'lr 0.25 'a-min -1.0 'a-max 1.0))
         (cem-res (wm 'plan-cem x-ctx x-goal 6 'n-samples 80 'n-elites 10 'iters 6))
         (p-gd    (p-start 'add ((((dict-ref gd-res 'actions) 'select 0 0) 'sum 0) 'mul 0.25)))
         (p-cem   (p-start 'add ((((dict-ref cem-res 'actions) 'select 0 0) 'sum 0) 'mul 0.25)))
         (d0      (((((p-start 'sub p-goal) 'pow 2) 'sum) 'sqrt) 'item))
         (d-gd    (((((p-gd    'sub p-goal) 'pow 2) 'sum) 'sqrt) 'item))
         (d-cem   (((((p-cem   'sub p-goal) 'pow 2) 'sum) 'sqrt) 'item)))
    (println (format "  Goal Navigation (-0.5,-0.3) -> (0.7,0.5):"))
    (println (format "    Initial distance : ~a" (fmt3 d0)))
    (println (format "    GD-MPC  distance : ~a  (reached ~a)" (fmt3 d-gd)  p-gd))
    (println (format "    CEM-MPC distance : ~a  (reached ~a)" (fmt3 d-cem) p-cem))))
