;; Automated test suite for modular `lib/nnlib/ebm.scm`:
;;   - Primitive Cost EBMs: MSECost, L1Cost, CosineCost, CrossEntropyCost, FunctionalEBM
;;   - Trainable/Composite EBMs: RegressorEBM, JointEmbeddingEBM, SiameseEBM, MLPEBM, BilinearEBM, SumEBM
;;   - Inference Containers: GDInfer, AdamInfer, LangevinInfer, DiscreteInfer, CEMInfer
;;   - Latent-Variable EBMs: MinEBM, FreeEnergyEBM (recursively nested inside outer Inferencers!)
;;   - Training Loss Modules: DirectEnergyLoss, PerceptronLoss, HingeLoss, LogLoss,
;;                            ContrastiveLoss, GibbsNLLLoss, ContrastiveDivergenceLoss

(import "nnlib")

(println "=== Running test_ebm.scm ===")

(define (approx= a b tol)
  (< (abs (- a b)) tol))

;; ==================== 1. Primitive & Composite Cost EBMs ====================

(let* ((a (tensor '((1.0 2.0) (3.0 4.0))))
       (b (tensor '((1.0 0.0) (0.0 4.0))))
       (mse (MSECost))
       (l1  (L1Cost))
       (cos (CosineCost))
       (ce  (CrossEntropyCost)))
  (assert (approx= (((mse a b) 'select 0 0) 'item) 2.0 1e-5) "MSECost half-sum row 0: 0.5*(0+4)=2")
  (assert (approx= (((mse a b) 'select 0 1) 'item) 4.5 1e-5) "MSECost half-sum row 1: 0.5*(9+0)=4.5")
  (assert (approx= (((l1  a b) 'select 0 0) 'item) 2.0 1e-5) "L1Cost sum row 0")
  (assert (approx= (((l1  a b) 'select 0 1) 'item) 3.0 1e-5) "L1Cost sum row 1")
  (assert (approx= (((cos a a) 'max) 'item) 0.0 1e-5) "CosineCost identical vectors == 0")
  (let* ((logits (tensor '((2.0 0.5 -1.0) (-1.0 3.0 0.0))))
         (tgt    (tensor '(0 1) 'dtype 'int64))
         (e-ce   (ce logits tgt)))
    (assert-equal (e-ce 'shape) '(2) "CrossEntropyCost per-sample shape [B]")
    (assert (approx= ((e-ce 'mean) 'item) ((nn-cross-entropy logits tgt) 'item) 1e-5)
            "CrossEntropyCost mean matches nn-cross-entropy")))

;; Trainable RegressorEBM, SiameseEBM, and weighted SumEBM
(let* ((reg (RegressorEBM (Linear 4 3) (MSECost)))
       (sia (SiameseEBM (Linear 4 8) (CosineCost)))
       (x   (tensor-randn '(5 4)))
       (y3  (tensor-randn '(5 3)))
       (e1  (reg x y3))
       (e2  (sia x x)))
  (assert-equal (e1 'shape) '(5) "RegressorEBM output [B]")
  (assert (< ((e2 'max) 'item) 1e-5) "SiameseEBM shared encoder gives ~0 energy for (x, x)")
  (let* ((reg-pen (FunctionalEBM (lambda (xx yy) (((yy 'mul yy) 'sum -1) 'mul 0.5))))
         (sum-ebm (SumEBM (list (list 1.0 reg) (list 0.25 reg-pen))))
         (es (sum-ebm x y3))
         (expected (e1 'add ((reg-pen x y3) 'mul 0.25))))
    (assert (< ((((es 'sub expected) 'abs) 'max) 'item) 1e-5) "SumEBM weighted composition")))

;; User-defined custom EBM subclass (minimal 5-line pattern!)
(define-class CustomRegressor (EBM)
  (fields net1 net2 (cost (MSECost)))
  (constructor (n1 n2) (setq net1 n1 net2 n2))
  (method (submodules) (list net1 net2 cost))
  (method (energy x y) (cost (net1 x) (net2 y))))

(let* ((cr (CustomRegressor (Linear 4 6) (Linear 3 6)))
       (e  (cr (tensor-randn '(3 4)) (tensor-randn '(3 3)))))
  (assert-equal (e 'shape) '(3) "Custom EBM subclass returns [B] energy")
  (assert (> (cr 'num-parameters) 0) "Custom EBM tracks submodule parameters"))

;; ==================== 2. GDInfer (Continuous, Constrained, Multi-Input, Unrolled) ====================

(define quad-ebm
  (FunctionalEBM (lambda (x y)
                   (let ((d (y 'sub ((x 'mul 2.0) 'add 1.0))))
                     (((d 'mul d) 'sum -1) 'mul 0.5)))))

(define quad-gd (GDInfer quad-ebm 'steps 80 'step-size 0.2 'y-shape '(2) 'tol 1e-6))

(let* ((x (tensor '((1.0 -2.0) (0.5 3.0))))
       (expected ((x 'mul 2.0) 'add 1.0))
       (info (quad-gd 'infer-info x 'return-trajectory #t))
       (y* (dict-ref info 'y))
       (e* (dict-ref info 'energy))
       (traj (dict-ref info 'trajectory)))
  (assert-equal (y* 'shape) '(2 2) "GDInfer output shape")
  (assert (< ((((y* 'sub expected) 'abs) 'max) 'item) 1e-4) "GDInfer converges to 2x + 1")
  (assert (< ((e* 'max) 'item) 1e-7) "GDInfer minimized energy ~0")
  (assert (> (length traj) 2) "GDInfer records trajectory")
  (assert (< ((list-ref traj (- (length traj) 1)) 'item) ((car traj) 'item)) "GDInfer energy decreases")
  ;; Callable shortcut + works inside (no-grad ...)
  (let ((y-ng (no-grad (quad-gd x))))
    (assert (< ((((y-ng 'sub expected) 'abs) 'max) 'item) 1e-4) "GDInfer callable works inside no-grad")))

;; Box constraints & momentum
(let* ((x (tensor '((5.0 -5.0))))
       (yc (quad-gd 'infer x 'y-min -1.0 'y-max 1.0 'momentum 0.5)))
  (assert (approx= (((yc 'select 0 0) 'select 0 0) 'item) 1.0 1e-4) "GDInfer y-max clamp")
  (assert (approx= (((yc 'select 0 0) 'select 0 1) 'item) -1.0 1e-4) "GDInfer y-min clamp"))

;; Multi-input E(x1, x2, y) and unconditional E(y)
(let* ((multi-gd (GDInfer (FunctionalEBM
                            (lambda (x1 x2 y)
                              (let ((d (y 'sub (x1 'add x2))))
                                (((d 'mul d) 'sum -1) 'mul 0.5))))
                          'steps 60 'step-size 0.25 'y-shape '(3)))
       (x1 (tensor '((1.0 2.0 3.0))))
       (x2 (tensor '((4.0 -1.0 0.5))))
       (y* (multi-gd 'infer-multi (list x1 x2))))
  (assert (< ((((y* 'sub (x1 'add x2)) 'abs) 'max) 'item) 1e-4) "GDInfer multi-input"))

(let* ((uncond-gd (GDInfer (FunctionalEBM
                             (lambda (y)
                               (let ((d (y 'sub (tensor '(3.0 -2.0)))))
                                 (((d 'mul d) 'sum -1) 'mul 0.5))))
                           'steps 60 'step-size 0.25 'y-shape '(2)))
       (y* (uncond-gd 'infer #f)))
  (assert (< ((((y* 'sub (tensor '(3.0 -2.0))) 'abs) 'max) 'item) 1e-4) "GDInfer unconditional E(y)"))

;; Differentiable unrolled inference (create-graph? #t)
(let* ((w (tensor-requires-grad! (tensor '(2.0 2.0)) #t))
       (diff-gd (GDInfer (FunctionalEBM
                           (lambda (x y)
                             (let ((d (y 'sub (x 'mul w))))
                               (((d 'mul d) 'sum -1) 'mul 0.5))))
                         'steps 15 'step-size 0.3))
       (x (tensor '((1.0 3.0))))
       (y* (diff-gd 'infer x 'y-init (tensor-zeros '(1 2)) 'create-graph? #t))
       (loss (nn-mse-loss y* (tensor '((4.0 12.0))))))
  (loss 'backward!)
  (assert (not (null? (w 'grad))) "GDInfer unrolled create-graph? propagates gradients")
  (assert (< (((w 'grad) 'select 0 0) 'item) 0.0) "unrolled gradient has correct sign"))

;; ==================== 3. AdamInfer, LangevinInfer & CEMInfer ====================

;; AdamInfer on ill-conditioned anisotropic quadratic
(let* ((stiff-ebm (FunctionalEBM
                    (lambda (x y)
                      (let* ((d (y 'sub x))
                             (s (tensor '((10.0 0.2)))))
                        (((d 'mul d) 'mul s) 'sum -1)))))
       (adam-inf (AdamInfer stiff-ebm 'steps 120 'lr 0.1 'y-shape '(2)))
       (x (tensor '((1.5 -2.0))))
       (y* (adam-inf x)))
  (assert (< ((((y* 'sub x) 'abs) 'max) 'item) 1e-2) "AdamInfer solves stiff anisotropic EBM"))

;; LangevinInfer (SGLD) samples near minimum
(torch-manual-seed! 12)
(let* ((sgld (LangevinInfer quad-ebm 'steps 40 'step-size 0.15 'noise-std 0.02 'y-shape '(2)))
       (x (tensor '((1.0 -1.0))))
       (y* (sgld x)))
  (assert (< ((((y* 'sub ((x 'mul 2.0) 'add 1.0)) 'abs) 'max) 'item) 0.25) "LangevinInfer stays near mode"))

;; CEMInfer (derivative-free) minimizes continuous EBM without gradients!
(torch-manual-seed! 19)
(let* ((cem (CEMInfer quad-ebm 'steps 14 'pop-size 96 'elite-frac 0.15 'init-std 2.5 'y-shape '(2)))
       (x (tensor '((1.0 -1.5) (0.5 1.0))))
       (expected ((x 'mul 2.0) 'add 1.0))
       (y* (cem x)))
  (assert (< ((((y* 'sub expected) 'abs) 'max) 'item) 0.15) "CEMInfer derivative-free minimization"))

;; ==================== 4. DiscreteInfer (Argmin, Gibbs Probs, Free Energy) ====================

(let* ((bebm  (BilinearEBM 4 3))
       (cands (tensor-eye 3))
       (disc  (DiscreteInfer bebm cands 'beta 2.0))
       (x     (tensor-randn '(5 4)))
       (es    (disc 'energies x))
       (info  (disc 'infer-info x))
       (probs (disc 'gibbs-probs x))
       (fe-0  (disc 'free-energy x))
       (fe-b  (disc 'free-energy x 2.0)))
  (assert-equal (es 'shape) '(5 3) "DiscreteInfer energies shape [B, K]")
  (assert-equal ((dict-ref info 'y) 'shape) '(5 3) "DiscreteInfer y* shape")
  (assert-equal ((dict-ref info 'index) 'shape) '(5) "DiscreteInfer index shape")
  (assert (< (((((probs 'sum -1) 'sub 1.0) 'abs) 'max) 'item) 1e-5) "gibbs-probs sum to 1")
  (assert (<= (((fe-b 'sub fe-0) 'max) 'item) 1e-5) "soft free energy <= hard min energy"))

;; ==================== 5. Composable Latent-Variable EBMs (MinEBM & FreeEnergyEBM) ====================

;; 5a. Discrete latent z in {-1, +1}: F(x, y) = min_z 0.5*||y - z*x||^2
(let* ((inner (FunctionalEBM (lambda (x y z)
                               (let ((d (y 'sub (x 'mul z))))
                                 (((d 'mul d) 'sum -1) 'mul 0.5)))))
       (z-cands (list (tensor '(-1.0)) (tensor '(1.0))))
       (min-ebm (MinEBM inner (DiscreteInfer inner z-cands)))
       (fe-ebm  (FreeEnergyEBM inner z-cands 'beta 2.0))
       (x (tensor '((2.0) (3.0))))
       (y (tensor '((-2.0) (3.0))))
       (z* (min-ebm 'infer-latent x y))
       (e-min (min-ebm x y))
       (e-fe  (fe-ebm x y)))
  (assert (< ((((z* 'sub (tensor '((-1.0) (1.0)))) 'abs) 'max) 'item) 1e-5)
          "MinEBM finds exact discrete latent branch z*")
  (assert (< ((e-min 'max) 'item) 1e-6) "MinEBM energy at true branch is 0")
  (assert (<= (((e-fe 'sub e-min) 'max) 'item) 1e-5) "FreeEnergyEBM <= MinEBM"))

;; 5b. Recursive composition: continuous MinEBM nested inside an outer GDInfer over y!
(let* ((inner (FunctionalEBM (lambda (x y z)
                               ;; Unique minimum at z = x, y = z + 1 = x + 1
                               (let ((d1 (z 'sub x))
                                     (d2 (y 'sub (z 'add 1.0))))
                                 ((((d1 'mul d1) 'add (d2 'mul d2)) 'sum -1) 'mul 0.5)))))
       (z-inf   (GDInfer inner 'steps 40 'step-size 0.3 'y-shape '(2)))
       (min-ebm (MinEBM inner z-inf))
       (y-inf   (GDInfer min-ebm 'steps 60 'step-size 0.25 'y-shape '(2)))
       (x       (tensor '((1.0 -2.0))))
       (y*      (y-inf x))
       (z*      (min-ebm 'infer-latent x y*)))
  (assert (< ((((y* 'sub (x 'add 1.0)) 'abs) 'max) 'item) 1e-2) "Nested GDInfer(MinEBM) recovers y* = x + 1")
  (assert (< ((((z* 'sub x) 'abs) 'max) 'item) 1e-2) "Nested MinEBM recovers z* = x"))

;; ==================== 6. Functional & Modular EBM Losses ====================

(let* ((ep (tensor '(0.5 1.0 0.2)))
       (en (tensor '(2.0 0.8 1.5))))
  (assert (approx= ((ebm-energy-loss ep) 'item) (/ 1.7 3.0) 1e-5) "ebm-energy-loss")
  (assert (approx= ((ebm-perceptron-loss ep en) 'item) (/ (- 1.7 4.3) 3.0) 1e-5) "ebm-perceptron-loss")
  (assert (approx= ((ebm-hinge-loss ep en 1.0) 'item) 0.4 1e-5) "ebm-hinge-loss")
  (assert (> ((ebm-log-loss ep en 1.0) 'item) 0.0) "ebm-log-loss")
  (assert (> ((ebm-contrastive-loss ep en 1.0) 'item) 0.0) "ebm-contrastive-loss")
  (assert (number? ((ebm-cd-loss ep en 0.01) 'item)) "ebm-cd-loss"))

;; Test modular loss wrappers with explicit negatives
(let* ((ebm (RegressorEBM (Linear 2 2) (MSECost)))
       (x   (tensor-randn '(4 2)))
       (yp  (tensor-randn '(4 2)))
       (yn  (tensor-randn '(4 2))))
  (assert (number? (((DirectEnergyLoss ebm) 'loss x yp) 'item)) "DirectEnergyLoss")
  (assert (number? (((PerceptronLoss ebm) 'loss x yp yn) 'item)) "PerceptronLoss")
  (assert (>= (((HingeLoss ebm 'margin 1.0) 'loss x yp yn) 'item) 0.0) "HingeLoss")
  (assert (> (((LogLoss ebm 'beta 1.0) 'loss x yp yn) 'item) 0.0) "LogLoss")
  (assert (>= (((ContrastiveLoss ebm 'margin 1.0) 'loss x yp yn) 'item) 0.0) "ContrastiveLoss"))

;; ==================== 7. End-to-End Training: JointEmbeddingEBM + DiscreteInfer + GibbsNLLLoss ====================

(torch-manual-seed! 42)
(let* ((n-per 40)
       (c0 (((tensor-randn (list n-per 2)) 'mul 0.25) 'add (tensor '(-2.0 -2.0))))
       (c1 (((tensor-randn (list n-per 2)) 'mul 0.25) 'add (tensor '( 2.0 -2.0))))
       (c2 (((tensor-randn (list n-per 2)) 'mul 0.25) 'add (tensor '( 0.0  2.0))))
       (X  (tensor-cat (list c0 c1 c2) 0))
       (Y  (tensor-cat (list (tensor-zeros (list n-per) 'dtype 'int64)
                             (tensor-ones  (list n-per) 'dtype 'int64)
                             (tensor-full  (list n-per) 2 'dtype 'int64))
                       0))
       (je-ebm (JointEmbeddingEBM (Sequential (Linear 2 16) (ReLU) (Linear 16 8))
                                  (Embedding 3 8)
                                  (MSECost)))
       (disc   (DiscreteInfer je-ebm '(0 1 2) 'beta 1.0))
       (nll    (GibbsNLLLoss disc))
       (tr     (Trainer nll
                 'loss-fn 'model-loss
                 'optimizer "Adam"
                 'lr 0.03
                 'device 'cpu
                 'log-every #f)))
  (assert (> (je-ebm 'num-parameters) 0) "JointEmbeddingEBM tracks submodule parameters")
  (tr 'fit! (DataLoader X Y 'batch-size 30 'shuffle #t) 25)
  (let* ((preds (disc 'infer X))
         (acc   (* 100.0 ((((preds 'eq Y) 'to 'float32) 'mean) 'item))))
    (assert (> acc 95.0) (format "JointEmbeddingEBM + GibbsNLLLoss accuracy (~a% > 95%)" acc))))

;; ==================== 8. End-to-End Training: MLPEBM + LangevinInfer + ContrastiveDivergenceLoss ====================

(torch-manual-seed! 7)
(let* ((theta   ((tensor-rand '(200 1)) 'mul (* 2.0 3.141592653589793)))
       (X       (theta 'cos))
       (Y       (theta 'sin))
       (cebm    (MLPEBM (Sequential (Linear 2 32) (SiLU) (Linear 32 32) (SiLU) (Linear 32 1))))
       (sampler (LangevinInfer cebm 'steps 20 'step-size 0.15 'noise-std 0.02 'y-min -2.5 'y-max 2.5))
       (solver  (GDInfer cebm 'steps 40 'step-size 0.1 'y-min -2.5 'y-max 2.5))
       (cd-loss (ContrastiveDivergenceLoss cebm sampler 'from-pos? #t 'init-noise 0.6 'reg 0.05))
       (tr      (Trainer cd-loss
                  'loss-fn 'model-loss
                  'optimizer "Adam"
                  'lr 0.01
                  'device 'cpu
                  'log-every #f)))
  (tr 'fit! (DataLoader X Y 'batch-size 50 'shuffle #t) 25)
  (no-grad
    (let* ((x-test (tensor '((0.0) (0.6) (-0.6) (0.0))))
           (y-on   (tensor '((1.0) (0.8) (-0.8) (-1.0))))
           (y-off  (tensor '((0.0) (0.0) ( 0.0) ( 2.0))))
           (e-on   (((cebm x-test y-on) 'mean) 'item))
           (e-off  (((cebm x-test y-off) 'mean) 'item)))
      (assert (< e-on e-off)
              (format "MLPEBM assigns lower energy on circle (~a) than off circle (~a)" e-on e-off))))
  (let* ((x0    (tensor '((0.0) (0.0))))
         (y0    (tensor '((0.4) (-0.4))))
         (y-inf (solver 'infer x0 'y-init y0)))
    (assert (> ((y-inf 'select 0 0) 'item) 0.5)  "GDInfer finds upper branch y ~ +1 from +0.4")
    (assert (< ((y-inf 'select 0 1) 'item) -0.5) "GDInfer finds lower branch y ~ -1 from -0.4")))

;; ==================== 9. Unified `Cost` -> `EBM` Built-In Inference-by-Search ====================

(let* ((mse (MSECost))
       (ce  (CrossEntropyCost))
       (reg (RegressorEBM (Linear 4 3) ce)))
  (assert (is-a? mse Cost)                        "MSECost is-a Cost")
  (assert (is-a? quad-ebm Cost)                   "EBM is-a Cost (EBM = Cost + inference-by-search)")
  (assert (mse 'differentiable? 0)                "MSECost declares differentiable continuous inputs")
  (assert (eq? (ce 'input-type 1) 'discrete)      "CrossEntropyCost declares discrete target input")
  (assert (not (ce 'differentiable? 1))           "CrossEntropyCost declares target grad?=#f")
  (assert (eq? (reg 'input-type 1) 'discrete)     "RegressorEBM propagates Cost input-specs"))

;; Direct built-in `(ebm 'infer ...)` with auto-selected L-BFGS, CEM, Discrete, and Constraints!
(let* ((x        (tensor '((1.0 -1.5)) 'dtype 'float32))
       (expected ((x 'mul 2.0) 'add 1.0))
       ;; 9a. Differentiable EBM -> auto-selects 'lbfgs
       (r-auto   (quad-ebm 'infer-info x 'y-shape '(2)))
       ;; 9b. Non-differentiable EBM -> auto-selects 'cem
       (nd-ebm   (FunctionalEBM
                   (lambda (xx yy) (quad-ebm xx yy))
                   'input-specs (list (make-input-spec 'x 'continuous #f)
                                      (make-input-spec 'y 'continuous #f))))
       (r-nodiff (nd-ebm 'infer-info x 'y-shape '(2) 'steps 12 'pop-size 80 'init-std 2.0))
       ;; 9c. Discrete EBM -> auto-selects 'discrete
       (disc-ebm (FunctionalEBM
                   (lambda (xx yy) (quad-ebm xx yy))
                   'input-specs (list (make-input-spec 'x 'continuous #t)
                                      (make-input-spec 'y 'discrete #f
                                                       'candidates (list (tensor '(0.0 0.0))
                                                                         (tensor '(3.0 -2.0))
                                                                         (tensor '(-1.0 1.0)))))))
       (r-disc   (disc-ebm 'infer-info x))
       ;; 9d. Constrained EBM -> automatically wraps inner Inferencer in `ConstrainedInfer` (ALM)!
       (con-ebm  (FunctionalEBM
                   (lambda (y) ((((y 'sub (tensor '((2.0 0.0)))) 'pow 2) 'sum -1) 'mul 0.5))
                   'constraints (NormConstraint 'y 1.0)))
       (r-con    (con-ebm 'infer-info #f 'y-shape '(2) 'outer-steps 7 'rho 2.0))
       ;; 9e. Passing an explicit unbound Inferencer object polymorphically into `ebm 'infer-info`!
       (r-cg     (quad-ebm 'infer-info x 'inferencer (CGInfer 'steps 25) 'y-shape '(2))))
  (assert (is-a? (dict-ref r-auto   'inferencer) LBFGSInfer)       "EBM.infer auto-picks LBFGSInfer for differentiable Cost")
  (assert (is-a? (dict-ref r-nodiff 'inferencer) CEMInfer)         "EBM.infer auto-picks CEMInfer for non-differentiable Cost")
  (assert (is-a? (dict-ref r-disc   'inferencer) DiscreteInfer)    "EBM.infer auto-picks DiscreteInfer for discrete Cost")
  (assert (is-a? (dict-ref r-con    'inferencer) ConstrainedInfer) "Constrained EBM wraps Inferencer in ConstrainedInfer")
  (assert (is-a? (dict-ref r-cg     'inferencer) CGInfer)          "EBM.infer uses caller-supplied CGInfer polymorphically")
  (assert (< (((((dict-ref r-auto   'y) 'sub expected) 'abs) 'max) 'item) 1e-3) "EBM.infer (LBFGSInfer) solves directly")
  (assert (< (((((dict-ref r-cg     'y) 'sub expected) 'abs) 'max) 'item) 1e-3) "EBM.infer (CGInfer) solves directly")
  (assert (< (((((dict-ref r-nodiff 'y) 'sub expected) 'abs) 'max) 'item) 0.25) "EBM.infer (CEMInfer) solves non-diff EBM")
  (assert (< (((((dict-ref r-disc   'y) 'sub expected) 'abs) 'max) 'item) 1e-5) "EBM.infer (DiscreteInfer) picks exact candidate")
  (assert (dict-ref r-con 'feasible?) "Constrained EBM.infer achieves feasibility via ALM")
  (assert (approx= (((((dict-ref r-con 'y) 'pow 2) 'sum) 'sqrt) 'item) 1.0 0.03)
          "Constrained EBM.infer projects optimum onto norm ball ||y|| <= 1"))

(println "PASS: test_ebm.scm")
