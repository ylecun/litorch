;; Automated test suite for `lib/nnlib/ebm.scm` (EBM, LatentEBM, JointEmbeddingEBM)

(import "nnlib")

(println "=== Running test_ebm.scm ===")

(define (approx= a b tol)
  (< (abs (- a b)) tol))

;; 1. Direct-wrapped EBM with continuous gradient-based inference: F(x, y) = 0.5 * ||y - (2x + 1)||^2
(define quad-ebm
  (EBM (lambda (x y)
         (let ((diff (y 'sub ((x 'mul 2.0) 'add 1.0))))
           (((diff 'mul diff) 'sum -1) 'mul 0.5)))
       'steps 80
       'step-size 0.2
       'y-shape '(2)
       'tol 1e-6))

(let* ((x (tensor '((1.0 -2.0) (0.5 3.0))))
       (expected ((x 'mul 2.0) 'add 1.0))
       (info (quad-ebm 'infer-info x 'return-trajectory #t))
       (y-star (dict-ref info 'y))
       (e-star (dict-ref info 'energy))
       (traj   (dict-ref info 'trajectory)))
  (assert-equal (y-star 'shape) '(2 2) "continuous GD inference output shape")
  (assert (< ((((y-star 'sub expected) 'abs) 'max) 'item) 1e-4)
          "GD inference converges to exact argmin y* = 2x + 1")
  (assert (< ((e-star 'max) 'item) 1e-7) "minimized energy is ~0")
  (assert (> (length traj) 2) "trajectory recorded")
  (assert (< ((list-ref traj (- (length traj) 1)) 'item) ((car traj) 'item))
          "energy strictly decreases along GD trajectory")
  ;; Also verify inference works seamlessly INSIDE a (no-grad ...) block!
  (let ((y-ng (no-grad (quad-ebm 'infer x))))
    (assert (< ((((y-ng 'sub expected) 'abs) 'max) 'item) 1e-4)
            "GD inference works inside (no-grad ...) via enable-grad")))

;; 2. Box-constrained / projected GD inference & momentum
(let* ((x (tensor '((5.0 -5.0))))
       (y-clamped (quad-ebm 'infer x 'y-min -1.0 'y-max 1.0 'momentum 0.5)))
  (assert (approx= (((y-clamped 'select 0 0) 'select 0 0) 'item) 1.0 1e-4) "y-max clamp enforced")
  (assert (approx= (((y-clamped 'select 0 0) 'select 0 1) 'item) -1.0 1e-4) "y-min clamp enforced"))

;; 3. Multi-input EBM F(x1, x2, y) = 0.5 * ||y - (x1 + x2)||^2 and unconditional EBM F(y)
(define multi-ebm
  (EBM (lambda (x1 x2 y)
         (let ((d (y 'sub (x1 'add x2))))
           (((d 'mul d) 'sum -1) 'mul 0.5)))
       'steps 60 'step-size 0.25 'y-shape '(3)))

(let* ((x1 (tensor '((1.0 2.0 3.0))))
       (x2 (tensor '((4.0 -1.0 0.5))))
       (y* (multi-ebm 'infer-multi (list x1 x2))))
  (assert (< ((((y* 'sub (x1 'add x2)) 'abs) 'max) 'item) 1e-4)
          "multi-input EBM infer-multi minimizes F(x1, x2, y)"))

(define uncond-ebm
  (EBM (lambda (y)
         (let ((d (y 'sub (tensor '(3.0 -2.0)))))
           (((d 'mul d) 'sum -1) 'mul 0.5)))
       'steps 60 'step-size 0.25 'y-shape '(2)))

(let ((y* (uncond-ebm 'infer #f)))
  (assert (< ((((y* 'sub (tensor '(3.0 -2.0))) 'abs) 'max) 'item) 1e-4)
          "unconditional EBM F(y) minimizes over y"))

;; 4. Differentiable unrolled inference (create-graph? #t)
(let* ((w (tensor-requires-grad! (tensor '(2.0 2.0)) #t))
       (diff-ebm (EBM (lambda (x y)
                        (let ((d (y 'sub (x 'mul w))))
                          (((d 'mul d) 'sum -1) 'mul 0.5)))
                      'steps 15 'step-size 0.3))
       (x (tensor '((1.0 3.0))))
       (y* (diff-ebm 'infer x 'y-init (tensor-zeros '(1 2)) 'create-graph? #t))
       (target (tensor '((4.0 12.0))))
       (loss (nn-mse-loss y* target)))
  (loss 'backward!)
  (assert (not (null? (w 'grad))) "unrolled inference propagates gradients to parameters")
  (assert (< (((w 'grad) 'select 0 0) 'item) 0.0) "gradient w.r.t. w has correct sign"))

;; 5. Discrete candidate-set inference, Gibbs probabilities, and free energy
(define-class BilinearEBM (EBM)
  (fields W)
  (constructor (in-dim out-dim)
    (super 'init 'infer-mode 'discrete)
    (setq W (Linear in-dim out-dim)))
  (method (submodules) (list W))
  (method (energy x y-onehot)
    ;; F(x, y) = - <W(x), y>
    ((((W x) 'mul y-onehot) 'sum -1) 'neg)))

(let* ((bebm (BilinearEBM 4 3))
       (cands (tensor-eye 3))
       (x (tensor-randn '(5 4)))
       (es (bebm 'energies-over-candidates x cands))
       (info (bebm 'infer-info x 'candidates cands))
       (probs (bebm 'gibbs-probs x cands 2.0))
       (fe-min (bebm 'free-energy x cands))
       (fe-soft (bebm 'free-energy x cands 2.0)))
  (assert-equal (es 'shape) '(5 3) "energies-over-candidates shape [B, K]")
  (assert-equal ((dict-ref info 'y) 'shape) '(5 3) "discrete inferred y* shape")
  (assert-equal ((dict-ref info 'index) 'shape) '(5) "discrete inferred index shape")
  (assert (< (((((probs 'sum -1) 'sub 1.0) 'abs) 'max) 'item) 1e-5) "gibbs-probs sum to 1")
  ;; Soft free energy F_beta(x) <= min_y F(x, y) always holds!
  (assert (<= (((fe-soft 'sub fe-min) 'max) 'item) 1e-5)
          "soft free energy <= zero-temperature min energy"))

;; 6. Canonical energy loss functionals
(let* ((ep (tensor '(0.5 1.0 0.2)))
       (en (tensor '(2.0 0.8 1.5)))
       (l-en   (ebm-energy-loss ep))
       (l-perc (ebm-perceptron-loss ep en))
       (l-hng  (ebm-hinge-loss ep en 1.0))
       (l-log  (ebm-log-loss ep en 1.0))
       (l-ctr  (ebm-contrastive-loss ep en 1.0))
       (l-cd   (ebm-cd-loss ep en 0.01)))
  (assert (approx= (l-en 'item) (/ 1.7 3.0) 1e-5) "ebm-energy-loss")
  (assert (approx= (l-perc 'item) (/ (- 1.7 4.3) 3.0) 1e-5) "ebm-perceptron-loss")
  ;; hinge with m=1: max(0, 1+0.5-2)=0, max(0, 1+1-0.8)=1.2, max(0, 1+0.2-1.5)=0 => 0.4
  (assert (approx= (l-hng 'item) 0.4 1e-5) "ebm-hinge-loss exact value")
  (assert (> (l-log 'item) 0.0) "ebm-log-loss positive")
  (assert (> (l-ctr 'item) 0.0) "ebm-contrastive-loss positive")
  (assert (number? (l-cd 'item)) "ebm-cd-loss returns scalar"))

;; 7. LatentEBM: F(x, y) = min_z 0.5 * ||y - z * x||^2 over discrete & continuous z
;; For x = 2.0, y = -2.0 with discrete z in {-1, +1}, optimal z* = -1 gives F(x, y) = 0!
(define disc-lebm
  (LatentEBM (lambda (x y z)
               (let ((d (y 'sub (x 'mul z))))
                 (((d 'mul d) 'sum -1) 'mul 0.5)))
             'z-candidates (list (tensor '(-1.0)) (tensor '(1.0)))))

(let* ((x (tensor '((2.0) (3.0))))
       (y (tensor '((-2.0) (3.0))))
       (z* (disc-lebm 'infer-latent x y))
       (fe (disc-lebm 'energy x y)))
  (assert (< ((((z* 'sub (tensor '((-1.0) (1.0)))) 'abs) 'max) 'item) 1e-5)
          "LatentEBM discrete infer-latent finds exact branch z*")
  (assert (< ((fe 'max) 'item) 1e-6) "LatentEBM free energy at true branch is 0"))

;; Continuous LatentEBM + joint inference over (y, z)
(define cont-lebm
  (LatentEBM (lambda (x y z)
               ;; Minimum at z = x and y = z + 1 = x + 1
               (let ((d1 (z 'sub x))
                     (d2 (y 'sub (z 'add 1.0))))
                 ((((d1 'mul d1) 'add (d2 'mul d2)) 'sum -1) 'mul 0.5)))
             'z-shape '(2) 'z-steps 40 'z-step-size 0.3
             'y-shape '(2) 'steps 50 'step-size 0.25))

(let* ((x (tensor '((1.0 -2.0))))
       (jres (cont-lebm 'infer-joint x 'steps 80 'step-size 0.25 'z-step-size 0.25))
       (y* (dict-ref jres 'y))
       (z* (dict-ref jres 'z)))
  (assert (< ((((z* 'sub x) 'abs) 'max) 'item) 1e-3) "LatentEBM infer-joint recovers z* = x")
  (assert (< ((((y* 'sub (x 'add 1.0)) 'abs) 'max) 'item) 1e-3) "LatentEBM infer-joint recovers y* = x + 1"))

;; 8. JointEmbeddingEBM + discrete NLL training with generic Trainer!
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
       (enc-x (Sequential (Linear 2 16) (ReLU) (Linear 16 8)))
       (enc-y (Embedding 3 8))
       (je-ebm (JointEmbeddingEBM enc-x enc-y
                 'distance 'l2
                 'candidates '(0 1 2)
                 'loss-type 'nll
                 'beta 1.0))
       (tr (Trainer je-ebm
             'loss-fn 'model-loss
             'optimizer "Adam"
             'lr 0.03
             'device 'cpu
             'log-every #f)))
  (assert (> (je-ebm 'num-parameters) 0) "JointEmbeddingEBM tracks submodule parameters")
  (tr 'fit! (DataLoader X Y 'batch-size 30 'shuffle #t) 25)
  (let* ((preds (je-ebm 'infer X))
         (acc   (* 100.0 ((((preds 'eq Y) 'to 'float32) 'mean) 'item))))
    (assert (> acc 95.0) (format "JointEmbeddingEBM NLL classification accuracy (~a% > 95%)" acc))))

;; 9. Subclassed continuous EBM trained with Contrastive Divergence (CD) + Trainer
(define-class CircleEBM (EBM)
  "Energy function F(x, y) learning the multi-modal circle x^2 + y^2 = 1."
  (fields net)
  (constructor ()
    (super 'init 'steps 20 'step-size 0.15 'y-shape '(1) 'init-std 1.0
           'y-min -2.5 'y-max 2.5
           'loss-type 'cd 'energy-reg 0.05
           'neg-from-pos? #t 'neg-noise-std 0.6)
    (setq net (Sequential (Linear 2 32) (SiLU) (Linear 32 32) (SiLU) (Linear 32 1))))
  (method (submodules) (list net))
  (method (energy x y)
    (net (tensor-cat (list x y) -1))))

(torch-manual-seed! 7)
(let* ((theta ((tensor-rand '(200 1)) 'mul (* 2.0 3.141592653589793)))
       (X     (theta 'cos))
       (Y     (theta 'sin))
       (cebm  (CircleEBM))
       (tr    (Trainer cebm
                'loss-fn 'model-loss
                'optimizer "Adam"
                'lr 0.01
                'device 'cpu
                'log-every #f)))
  (tr 'fit! (DataLoader X Y 'batch-size 50 'shuffle #t) 25)
  ;; Verify on-circle points have lower energy than off-circle points!
  (no-grad
    (let* ((x-test (tensor '((0.0) (0.6) (-0.6) (0.0))))
           (y-on   (tensor '((1.0) (0.8) (-0.8) (-1.0))))
           (y-off  (tensor '((0.0) (0.0) ( 0.0) ( 2.0))))
           (e-on   (((cebm 'energy x-test y-on) 'mean) 'item))
           (e-off  (((cebm 'energy x-test y-off) 'mean) 'item)))
      (assert (< e-on e-off)
              (format "CircleEBM assigns lower energy on circle (~a) than off circle (~a)" e-on e-off))))
  ;; Verify gradient-based inference from +0.3 and -0.3 at x=0 converges to BOTH branches (+1 and -1)!
  (let* ((x0    (tensor '((0.0) (0.0))))
         (y0    (tensor '((0.4) (-0.4))))
         (y-inf (cebm 'infer x0 'y-init y0 'steps 40 'step-size 0.1)))
    (assert (> ((y-inf 'select 0 0) 'item) 0.5)  "CircleEBM infers upper branch y ~ +1 from +0.4")
    (assert (< ((y-inf 'select 0 1) 'item) -0.5) "CircleEBM infers lower branch y ~ -1 from -0.4")))

(println "PASS: test_ebm.scm")
