;; ============================================================================
;; examples/deep-learning/ebm_continuous_tutorial.scm
;; Minimal, Didactic Continuous-Space EBM Tour (No GUI)
;; ============================================================================
;; Demonstrates three EBM architectures, five continuous inferencers, and both
;; contrastive and non-contrastive training losses on simple 2D continuous data:
;;
;;   Part 1 — Simple MLP EBM (`MLPEBM`) on a multi-modal circle x^2 + y^2 = 1
;;            Losses:      ContrastiveDivergenceLoss (contrastive, Langevin)
;;                         vs HingeLoss / LogLoss (margin contrastive)
;;            Inferencers: GDInfer, LBFGSInfer, AdamInfer, CEMInfer, LangevinInfer
;;
;;   Part 2 — Bottleneck Auto-Encoder EBM (`AutoEncoderEBM < EBM`)
;;            Loss:        DirectEnergyLoss (NON-contrastive — architectural bottleneck
;;                         prevents collapse with ZERO negative samples!)
;;            Inferencer:  LBFGSInfer projecting noisy points back onto the curve
;;
;;   Part 3 — Joint-Embedding / Siamese EBM (`SiameseEBM`) in continuous space
;;            Loss A:      ContrastiveLoss (contrastive Hadsell-Chopra-LeCun)
;;            Loss B:      DirectEnergyLoss (demonstrating collapse!)
;;            Loss C:      DirectEnergyLoss + variance regularizer (NON-contrastive
;;                         anti-collapse, no negative pairs needed!)
;;
;; Run:
;;   ./litorch examples/deep-learning/ebm_continuous_tutorial.scm

(import "nnlib")
(torch-manual-seed! 42)

(define (fmt3 x) (/ (round (* x 1000.0)) 1000.0))

;; ============================================================================
;; Part 1: Simple MLP EBM on the Unit Circle (x^2 + y^2 = 1)
;;         Contrastive losses + 5 continuous inferencers
;; ============================================================================
(println "=== Part 1: MLPEBM on Unit Circle (Contrastive Losses & Inferencers) ===")

;; Training data on x^2 + y^2 = 1 (for each x in (-1,1), BOTH +sqrt(1-x^2) and -sqrt(1-x^2) are valid!)
(define N 400)
(define theta ((tensor-rand (list N 1)) 'mul (* 2.0 3.141592653589793)))
(define X-circ (theta 'cos))
(define Y-circ (theta 'sin))
(define loader-circ (DataLoader X-circ Y-circ 'batch-size 64 'shuffle #t))

;; Probe points: on-circle vs off-circle
(define probe-x     (tensor '((0.0) (0.6) (-0.6) (0.8))))
(define probe-y-on  (tensor '((1.0) (0.8) (-0.8) (0.6))))
(define probe-y-off (tensor '((0.0) (0.0) ( 0.0) (1.6))))

;; Architecture 1: Direct neural compatibility E(x, y) = MLP(concat(x, y))
(define (make-mlp-ebm)
  (MLPEBM (Sequential (Linear 2 48) (SiLU) (Linear 48 48) (SiLU) (Linear 48 1))))

;; --- 1A. Contrastive Divergence with LangevinInfer negative mining ---
(define mlp-cd (make-mlp-ebm))
(define langevin
  (LangevinInfer mlp-cd 'steps 20 'step-size 0.15 'noise-std 0.02 'y-shape '(1) 'y-min -2.5 'y-max 2.5))
(define loss-cd
  (ContrastiveDivergenceLoss mlp-cd langevin 'from-pos? #t 'init-noise 0.6 'reg 0.05))

((Trainer loss-cd 'loss-fn 'model-loss 'optimizer "Adam" 'lr 0.008 'device 'cpu 'log-every #f)
 'fit! loader-circ 40)

(no-grad
  (println "  [CD + Langevin]  E(on-circle)=" (fmt3 (((mlp-cd 'energy probe-x probe-y-on) 'mean) 'item))
           "  E(off-circle)=" (fmt3 (((mlp-cd 'energy probe-x probe-y-off) 'mean) 'item))))

;; --- 1B. Margin contrastive losses (HingeLoss and smooth LogLoss) with perturbed negatives ---
(define (train-margin-ebm loss-ctor label)
  (let* ((ebm  (make-mlp-ebm))
         (loss (loss-ctor ebm))
         (opt  (optim-adam (ebm 'parameters) 0.008)))
    (for* (ep 0 40)
      (loader-circ 'for-each-batch
        (lambda (bx by)
          ;; Corrupt y with random off-manifold offsets to create contrastive negatives
          (let* ((noise ((tensor-randn (by 'shape)) 'mul 0.8))
                 (y-neg (by 'add noise))
                 (l     (loss bx by y-neg)))
            (optim-zero-grad! opt)
            (l 'backward!)
            (optim-step! opt)))))
    (no-grad
      (println (format "  [~a]  E(on-circle)=~a  E(off-circle)=~a"
                       label
                       (fmt3 (((ebm 'energy probe-x probe-y-on) 'mean) 'item))
                       (fmt3 (((ebm 'energy probe-x probe-y-off) 'mean) 'item)))))
    ebm))

(define mlp-hinge (train-margin-ebm (lambda (e) (HingeLoss e 'margin 1.0)) "HingeLoss     "))
(define mlp-log   (train-margin-ebm (lambda (e) (LogLoss   e 'beta   2.0)) "LogLoss       "))

;; --- 1C. Compare 4 continuous inferencers on the same trained MLPEBM (x = 0.6 => true modes +/-0.8) ---
(println "\n  Inference on mlp-cd at x = 0.6 (starting at y_init = +0.3 and -0.3; true modes +/-0.8):")
(define x-q    (tensor '((0.6) (0.6))))
(define y-init (tensor '((0.3) (-0.3))))

(for-each
  (lambda (pair)
    (let* ((name (car pair))
           (inf  (cadr pair))
           (y*   (mlp-cd 'infer x-q 'inferencer inf 'y-init y-init)))
      (println (format "    ~a => y* = (~a, ~a)"
                       name
                       (fmt3 ((y* 'select 0 0) 'item))
                       (fmt3 ((y* 'select 0 1) 'item))))))
  (list
    (list "GDInfer      (gradient descent)   " (GDInfer    'steps 50 'step-size 0.1 'y-min -2.0 'y-max 2.0))
    (list "AdamInfer    (adaptive gradient)  " (AdamInfer  'steps 50 'lr 0.08       'y-min -2.0 'y-max 2.0))
    (list "LBFGSInfer   (quasi-Newton)       " (LBFGSInfer 'steps 20                'y-min -2.0 'y-max 2.0))
    (list "CEMInfer     (derivative-free)    " (CEMInfer   'steps 12 'pop-size 64 'init-std 0.4 'y-min -2.0 'y-max 2.0))))

;; ============================================================================
;; Part 2: Bottleneck Auto-Encoder EBM (NON-Contrastive / Architectural!)
;; ============================================================================
(println "\n=== Part 2: Auto-Encoder EBM (Non-Contrastive DirectEnergyLoss) ===")

;; A 1D nonlinear curve in R^2: y = (t, sin(2*t)) for t in [-1.5, 1.5].
;; Because the latent z has dimension 1 (< 2), the autoencoder CANNOT represent
;; the identity on all of R^2 — low energy is architecturally restricted to a
;; 1D manifold, so DirectEnergyLoss needs ZERO negative samples!
(define-class AutoEncoderEBM (EBM)
  (fields encoder decoder (cost (MSECost)))
  (constructor (in-dim latent-dim)
    (setq encoder (Sequential (Linear in-dim 32) (SiLU) (Linear 32 latent-dim))
          decoder (Sequential (Linear latent-dim 32) (SiLU) (Linear 32 in-dim))))
  (method (submodules) (list encoder decoder cost))
  (method (energy y)
    (cost (decoder (encoder y)) y)))

(define ae-ebm (AutoEncoderEBM 2 1))

;; Sample 400 points on the 1D curve y = (t, sin(2*t))
(define t-vals  (((tensor-rand '(400 1)) 'mul 3.0) 'sub 1.5))
(define Y-curve (tensor-cat (list t-vals ((t-vals 'mul 2.0) 'sin)) 1))
(define opt-ae  (optim-adam (ae-ebm 'parameters) 0.01))

;; Pure non-contrastive training: minimize mean(E(y)) on observed points only!
(for* (step 0 350)
  (optim-zero-grad! opt-ae)
  (define l (ebm-energy-loss (ae-ebm 'energy Y-curve)))
  (l 'backward!)
  (optim-step! opt-ae))

;; Check energy on-curve vs off-curve (never shown as negatives!)
(define curve-on  (tensor '((0.0 0.0) (0.785 1.0) (-0.785 -1.0))))
(define curve-off (tensor '((0.0 1.2) (0.785 -0.8) (-0.785 0.9))))
(no-grad
  (println "  [DirectEnergyLoss, 0 negatives]  E(on-curve)="
           (fmt3 (((ae-ebm 'energy curve-on) 'mean) 'item))
           "  E(off-curve)="
           (fmt3 (((ae-ebm 'energy curve-off) 'mean) 'item))))

;; Continuous inference: project a noisy off-curve point y0=(0.785, 0.2) back onto the curve via LBFGSInfer!
(define y-noisy (tensor '((0.785 0.2))))
(define y-proj  (ae-ebm 'infer #f 'inferencer (LBFGSInfer 'steps 30) 'y-init y-noisy))
(no-grad
  (println "  LBFGSInfer projection of (0.785, 0.2) =>"
           (map fmt3 (car (tensor->list y-proj)))
           " | E:" (fmt3 ((ae-ebm 'energy y-noisy) 'item))
           "->"    (fmt3 ((ae-ebm 'energy y-proj) 'item))))

;; ============================================================================
;; Part 3: Joint-Embedding / Siamese EBM in Continuous Space
;;         ContrastiveLoss vs Collapse vs Non-Contrastive Variance Regularization
;; ============================================================================
(println "\n=== Part 3: Siamese / Joint-Embedding EBM (Contrastive vs Non-Contrastive) ===")

;; Continuous positive pairs: x in R^4 and noisy view y_pos = x + eps;
;; unrelated continuous pair: y_neg ~ N(0, I).
(define X-je     (tensor-randn '(256 4)))
(define Y-je-pos (X-je 'add ((tensor-randn '(256 4)) 'mul 0.15)))
(define Y-je-neg (tensor-randn '(256 4)))

(define (make-siamese)
  (SiameseEBM (Sequential (Linear 4 24) (SiLU) (Linear 24 4)) (MSECost)))

;; --- 3A. Contrastive training: Hadsell-Chopra-LeCun ContrastiveLoss ---
(define siam-c (make-siamese))
(define closs  (ContrastiveLoss siam-c 'margin 2.0 'squared? #t))
(define opt-c  (optim-adam (siam-c 'parameters) 0.015))
(for* (step 0 80)
  (optim-zero-grad! opt-c)
  (define l (closs X-je Y-je-pos Y-je-neg))
  (l 'backward!)
  (optim-step! opt-c))

;; --- 3B. Naive non-contrastive DirectEnergyLoss (NO regularizer => COLLAPSE!) ---
(define siam-bad (make-siamese))
(define dloss    (DirectEnergyLoss siam-bad))
(define opt-bad  (optim-adam (siam-bad 'parameters) 0.015))
(for* (step 0 80)
  (optim-zero-grad! opt-bad)
  (define l (dloss X-je Y-je-pos))
  (l 'backward!)
  (optim-step! opt-bad))

;; --- 3C. Regularized non-contrastive training (VICReg-style variance hinge, 0 negatives!) ---
(define siam-reg (make-siamese))
(define opt-reg  (optim-adam (siam-reg 'parameters) 0.015))
(define (var-hinge z target-std)
  ;; Encourage every embedding dimension to keep std >= target-std across the batch
  (let* ((mu   (z 'mean 0 #t))
         (diff (z 'sub mu))
         (std  ((((diff 'mul diff) 'mean 0) 'add 1e-4) 'sqrt)))
    ((nn-relu ((std 'neg) 'add target-std)) 'mean)))

(for* (step 0 80)
  (optim-zero-grad! opt-reg)
  (let* ((sx  (siam-reg 'encode X-je))
         (sy  (siam-reg 'encode Y-je-pos))
         (inv (ebm-energy-loss (siam-reg 'energy X-je Y-je-pos)))
         (reg ((var-hinge sx 1.0) 'add (var-hinge sy 1.0)))
         (l   (inv 'add (reg 'mul 2.0))))
    (l 'backward!)
    (optim-step! opt-reg)))

(no-grad
  (for-each
    (lambda (row)
      (let* ((name (car row))
             (m    (cadr row))
             (z    (m 'encode X-je))
             (mu   (z 'mean 0 #t))
             (d    (z 'sub mu))
             (std  ((((((d 'mul d) 'mean 0) 'add 1e-8) 'sqrt) 'mean) 'item))
             (ep   (((m 'energy X-je Y-je-pos) 'mean) 'item))
             (en   (((m 'energy X-je Y-je-neg) 'mean) 'item)))
        (println (format "  [~a]  E(pos)=~a  E(neg)=~a  enc_std=~a"
                         name (fmt3 ep) (fmt3 en) (fmt3 std)))))
    (list (list "ContrastiveLoss          " siam-c)
          (list "DirectEnergy (collapsed!)" siam-bad)
          (list "Non-contrastive + VarReg " siam-reg))))

;; Continuous inference through the learned Siamese EBM:
;; Given x, find y* = argmin_y E(x, y) via GDInfer (recovering a compatible input in x's orbit)
(define x-test  (tensor '((1.0 -0.5 0.5 -1.0))))
(define y-found (siam-reg 'infer x-test 'inferencer (GDInfer 'steps 60 'step-size 0.1) 'y-shape '(4)))
(no-grad
  (println "  GDInfer on non-contrastive SiameseEBM: E(x, 0)="
           (fmt3 ((siam-reg 'energy x-test (tensor-zeros '(1 4))) 'item))
           " -> E(x, y*)="
           (fmt3 ((siam-reg 'energy x-test y-found) 'item))))
