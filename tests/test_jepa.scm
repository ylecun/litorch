;; tests/test_jepa.scm — Causal Temporal JEPA (CTP-JEPA) Class Hierarchy Test Suite

(println "=== Running test_jepa.scm ===")

(load "lib/nnlib/nnlib.scm")

;; ==================== 1. Temporal Encoders (MLP, Conv2D, PatchViT) ====================

(let* ((mlp-enc (MLPEncoder 6 16 'hidden-dim 32 'n-layers 2))
       (x-seq   (tensor-randn '(4 10 6)))
       (x-one   (tensor-randn '(4 6))))
  (assert-equal (is-a? mlp-enc JEPAEncoder) #t "MLPEncoder is-a JEPAEncoder")
  (assert-equal (is-a? mlp-enc Module) #t "MLPEncoder is-a Module")
  (assert-equal ((mlp-enc x-seq) 'shape) '(4 10 16) "MLPEncoder temporal [B,T,6] -> [B,T,16]")
  (assert-equal ((mlp-enc x-one) 'shape) '(4 16)    "MLPEncoder single [B,6] -> [B,16]"))

(let* ((cnn-enc (Conv2DEncoder 3 24 'channels '(8 16)))
       (vid     (tensor-randn '(2 5 3 16 16)))
       (frm     (tensor-randn '(2 3 16 16))))
  (assert-equal ((cnn-enc vid) 'shape) '(2 5 24) "Conv2DEncoder video [B,T,3,16,16] -> [B,T,24]")
  (assert-equal ((cnn-enc frm) 'shape) '(2 24)   "Conv2DEncoder single frame -> [B,24]"))

(let* ((vit-enc (PatchViTEncoder 3 16 4 24 'n-layer 2 'n-head 4))
       (vid     (tensor-randn '(2 4 3 16 16))))
  (assert-equal ((vit-enc vid) 'shape) '(2 4 24) "PatchViTEncoder video [B,T,3,16,16] -> [B,T,24]"))

;; ==================== 2. Strict Causality & Rollout for All 3 Predictors ====================

(define (assert-strictly-causal! name pred)
  (pred 'eval!)
  (let* ((s1   (tensor-randn '(2 8 16)))
         (pert (tensor-cat (list (tensor-zeros '(2 5 16))
                                 (tensor-randn '(2 3 16))) 1))
         (s2   (s1 'add pert))
         (y1   (no-grad (pred s1)))
         (y2   (no-grad (pred s2)))
         (diff-past   ((((y1 'slice 1 0 5) 'sub (y2 'slice 1 0 5)) 'abs) 'max))
         (diff-future ((((y1 'slice 1 5 8) 'sub (y2 'slice 1 5 8)) 'abs) 'max)))
    (assert-equal (y1 'shape) '(2 8 16) (string-append name " preserves shape"))
    (assert-equal (< (diff-past 'item) 1e-5) #t (string-append name " is strictly causal (future cannot leak to past)"))
    (assert-equal (> (diff-future 'item) 1e-5) #t (string-append name " responds to current/past input"))
    ;; Auto-regressive open-loop rollout
    (let ((roll (no-grad (pred 'rollout (s1 'slice 1 0 4) 5))))
      (assert-equal (roll 'shape) '(2 5 16) (string-append name " rollout returns [B, horizon, D]")))))

(assert-strictly-causal! "CausalTransformerPredictor"
  (CausalTransformerPredictor 16 'pred-dim 24 'n-layer 2 'n-head 4 'norm 'rmsnorm 'mlp 'swiglu))
(assert-strictly-causal! "CausalGRUPredictor"
  (CausalGRUPredictor 16 'hidden-dim 24))
(assert-strictly-causal! "CausalConvPredictor"
  (CausalConvPredictor 16 'hidden-dim 24 'kernel-size 3 'dilations '(1 2)))

;; ==================== 3. Anti-Collapse Regularizers (VICReg & SIGReg) ====================

(let* ((collapsed (tensor-ones '(32 16)))
       (healthy   (tensor-randn '(64 16)))
       (vc (vicreg-variance-loss collapsed 1.0))
       (vh (vicreg-variance-loss healthy 1.0))
       (cc (vicreg-covariance-loss healthy))
       (sg (sigreg-loss healthy 12)))
  (assert-equal (> (vc 'item) 0.95) #t "VICReg variance loss strongly penalizes collapsed reps")
  (assert-equal (< (vh 'item) 0.35) #t "VICReg variance loss is low on unit-Gaussian reps")
  (assert-equal (>= (cc 'item) 0.0) #t "VICReg covariance loss non-negative")
  (assert-equal (>= (sg 'item) 0.0) #t "SIGReg loss non-negative"))

;; ==================== 4. CTP-JEPA EMA Training, Anti-Collapse & Energy Scoring ====================

(define (make-oscillator-batch B T)
  ;; Smooth 2D circular / damped-oscillator trajectories [B, T, 4]: (x, y, vx, vy)
  (let* ((phases ((tensor-rand (list B 1)) 'mul 6.283185))
         (omegas (((tensor-rand (list B 1)) 'mul 0.35) 'add 0.25))
         (ts     ((tensor-arange 0 T 1) 'to 'float32))
         (ang    (phases 'add (omegas 'mul (ts 'unsqueeze 0))))
         (x      (ang 'cos))
         (y      (ang 'sin))
         (vx     ((ang 'sin) 'mul (omegas 'neg)))
         (vy     ((ang 'cos) 'mul omegas)))
    (tensor-stack (list x y vx vy) 2)))

(let* ((enc-on  (MLPEncoder 4 16 'hidden-dim 32 'n-layers 2 'norm #f))
       (enc-tgt (MLPEncoder 4 16 'hidden-dim 32 'n-layers 2 'norm #f))
       (pred    (CausalTransformerPredictor 16 'pred-dim 24 'n-layer 2 'n-head 4 'residual? #t))
       (jepa    (CTPJEPA enc-on pred
                         'target-encoder enc-tgt
                         'ema-momentum 0.95
                         'metric 'l2
                         'rollout-steps 2
                         'var-weight 1.0
                         'cov-weight 0.04))
       (opt     (optim-adam (jepa 'parameters) 0.015))
       (loss0   0.0)
       (loss-end 0.0))
  (assert-equal (is-a? jepa EBM) #t "CTPJEPA is-a EBM")
  ;; EMA target encoder must NOT appear in trainable parameters
  (assert-equal (= (jepa 'num-parameters) (+ (enc-on 'num-parameters) (pred 'num-parameters))) #t
                "EMA target-encoder excluded from trainable parameters")

  (for* (step 0 35)
    (let* ((x  (make-oscillator-batch 16 12))
           (ld (jepa 'train-step! opt x 'grad-clip 2.0))
           (lv ((dict-ref ld 'loss) 'item)))
      (when (= step 0) (setq loss0 lv))
      (setq loss-end lv)))
  (println (format "  CTP-JEPA (EMA+VICReg+2-step AR): loss ~a -> ~a"
                   (/ (round (* loss0 1000.0)) 1000.0)
                   (/ (round (* loss-end 1000.0)) 1000.0)))
  (assert-equal (< loss-end (* 0.45 loss0)) #t "CTP-JEPA training loss dropped >55%")

  ;; Verify NO representation collapse AND lower EBM energy on real vs corrupted sequences
  (let* ((x-real (make-oscillator-batch 16 12))
         (x-bad  (tensor-randn '(16 12 4)))
         (emb    (no-grad (jepa 'encode x-real)))
         (ef     (emb 'reshape '(-1 16)))
         (mu     (ef 'mean 0 #t))
         (std    (((((ef 'sub mu) 'pow 2) 'mean 0) 'sqrt) 'mean))
         (e-real (no-grad ((jepa 'energy x-real) 'mean)))
         (e-bad  (no-grad ((jepa 'energy x-bad)  'mean))))
    (println (format "  Embedding mean-std=~a | E(real)=~a vs E(corrupted)=~a"
                     (/ (round (* (std 'item) 1000.0)) 1000.0)
                     (/ (round (* (e-real 'item) 1000.0)) 1000.0)
                     (/ (round (* (e-bad 'item) 1000.0)) 1000.0)))
    (assert-equal (> (std 'item) 0.5) #t "representations did not collapse")
    (assert-equal (< (e-real 'item) (e-bad 'item)) #t "CTP-JEPA assigns lower energy to real physics than noise")))

;; ==================== 5. ActionConditionedCTPJepa + Gradient MPC & CEM Planning ====================

(define (make-pointmass-batch B T)
  ;; Linear 2D dynamics: x_{t+1} = x_t + 0.25 * a_t
  (let* ((a  (((tensor-rand (list B T 2)) 'mul 2.0) 'sub 1.0))
         (x0 (tensor-randn (list B 1 2)))
         (dx ((a 'slice 1 0 (- T 1)) 'mul 0.25))
         (xs (tensor-cat (list x0 (x0 'add (tensor-cumsum dx 1))) 1)))
    (list xs a)))

(let* ((enc  (MLPEncoder 2 12 'hidden-dim 24 'n-layers 2 'norm #f))
       (pred (CausalGRUPredictor 12 'hidden-dim 24 'action-dim 2 'residual? #t))
       (wm   (ActionConditionedCTPJepa enc pred 2
                                       'target-encoder 'shared
                                       'var-weight 1.0 'cov-weight 0.04
                                       'rollout-steps 2))
       (opt  (optim-adam (wm 'parameters) 0.02)))
  (for* (step 0 45)
    (let* ((ba (make-pointmass-batch 24 8))
           (xs (car ba))
           (as (cadr ba)))
      (wm 'train-step! opt xs 'actions as 'grad-clip 2.0)))

  ;; Test planning from origin (0,0) toward goal (0.8, -0.6) in H=4 steps!
  (let* ((x-ctx  (tensor '(((0.0 0.0) (0.0 0.0))) 'dtype 'float32))
         (x-goal (tensor '((0.8 -0.6)) 'dtype 'float32))
         (res-gd  (wm 'plan x-ctx x-goal 4 'steps 35 'lr 0.25 'a-min -1.0 'a-max 1.0))
         (res-cem (wm 'plan-cem x-ctx x-goal 4 'n-samples 48 'n-elites 8 'iters 5))
         (a-gd    (dict-ref res-gd 'actions))
         (a-cem   (dict-ref res-cem 'actions))
         ;; Simulate planned actions in true environment: x_final = 0.25 * sum_t a_t
         (pos-gd  (((a-gd 'select 0 0) 'sum 0) 'mul 0.25))
         (pos-cem (((a-cem 'select 0 0) 'sum 0) 'mul 0.25))
         (goal-v  (tensor '(0.8 -0.6) 'dtype 'float32))
         (d-init  ((((goal-v 'pow 2) 'sum) 'sqrt) 'item))
         (d-gd    (((((pos-gd  'sub goal-v) 'pow 2) 'sum) 'sqrt) 'item))
         (d-cem   (((((pos-cem 'sub goal-v) 'pow 2) 'sum) 'sqrt) 'item)))
    (println (format "  ActionConditionedCTPJepa Planning: init dist=~a -> GD-MPC=~a | CEM=~a"
                     (/ (round (* d-init 1000.0)) 1000.0)
                     (/ (round (* d-gd 1000.0)) 1000.0)
                     (/ (round (* d-cem 1000.0)) 1000.0)))
    (assert-equal (< d-gd (* 0.5 d-init)) #t "Gradient MPC planner moves significantly toward goal")
    (assert-equal (< d-cem (* 0.5 d-init)) #t "CEM planner moves significantly toward goal")))

;; ==================== 6. LatentCTPJepa (Stochastic / Multimodal Futures) ====================

(let* ((enc  (MLPEncoder 4 12 'hidden-dim 24 'n-layers 2 'norm #f))
       (pred (CausalTransformerPredictor 12 'pred-dim 16 'n-layer 1 'n-head 2 'latent-dim 4))
       (lj   (LatentCTPJepa enc pred 4 'z-steps 8 'z-lr 0.2 'z-reg 0.01 'var-weight 0.5))
       (opt  (optim-adam (lj 'parameters) 0.01))
       (x    (make-oscillator-batch 8 8))
       (z0   (tensor-zeros '(8 8 4)))
       (e0   (no-grad ((lj 'energy x #f z0) 'mean)))
       (z*   (lj 'infer-latents x))
       (e*   (no-grad ((lj 'energy x #f z*) 'mean))))
  (assert-equal (z* 'shape) '(8 8 4) "LatentCTPJepa infers [B, T, Z] latents")
  (assert-equal (< (e* 'item) (e0 'item)) #t "inferred latents z* strictly lower sequence energy")
  (let ((ld (lj 'train-step! opt x)))
    (assert-equal (> ((dict-ref ld 'loss) 'item) 0.0) #t "LatentCTPJepa train-step! succeeds")))

;; ==================== 7. HierarchicalCTPJepa (Multi-Timescale H-JEPA) ====================

(let* ((enc0  (MLPEncoder 4 12 'hidden-dim 24 'n-layers 2 'norm #f))
       (pred0 (CausalTransformerPredictor 12 'pred-dim 16 'n-layer 1 'n-head 2))
       (lv0   (CTPJEPA enc0 pred0 'target-encoder 'shared 'var-weight 0.5 'cov-weight 0.04))
       (enc1  (MLPEncoder 12 16 'hidden-dim 24 'n-layers 2 'norm #f))
       (pred1 (CausalTransformerPredictor 16 'pred-dim 16 'n-layer 1 'n-head 2))
       (lv1   (CTPJEPA enc1 pred1 'target-encoder 'shared 'var-weight 0.5 'cov-weight 0.04))
       (hjepa (HierarchicalCTPJepa (list lv0 lv1) '(1 4)))
       (opt   (optim-adam (hjepa 'parameters) 0.01))
       (x     (make-oscillator-batch 8 16))
       (embs  (hjepa 'encode-all x)))
  (assert-equal ((car embs) 'shape)  '(8 16 12) "H-JEPA level 0 shape [B, 16, 12]")
  (assert-equal ((cadr embs) 'shape) '(8 4 16)  "H-JEPA level 1 shape [B, 4, 16] (stride 4)")
  (optim-zero-grad! opt)
  (let ((l (hjepa 'loss x)))
    (l 'backward!)
    (optim-step! opt)
    (hjepa 'update-target!))
  (let ((r1 (no-grad (hjepa 'rollout-level 1 x 3))))
    (assert-equal (r1 'shape) '(8 3 16) "H-JEPA level 1 rollout [B, 3, 16]")))

(println "=== test_jepa.scm PASSED ===")
