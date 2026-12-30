;; ============================================================================
;; packages/jepa/xp_jepa.scm — Cross-Prediction JEPA (`XPJEPA`, `SiameseJEPA`, `DistilJEPA`)
;; ============================================================================
;;
;; Training hierarchy for cross-prediction JEPAs (subclasses of `JEPAbase`):
;;   JEPAbase (< EBM)
;;   └── XPJEPA          — 2 encoders: `encoder` (x -> s_x) and `encoder-y` (y -> s_y),
;;                         optional `action-encoder` (transformation / corruption / mask a -> u),
;;                         `predictor` (s_x, u -> sp), `cost` (prediction error energy),
;;                         pluggable batch loss functional:
;;                           - Sample-contrastive : 'infonce | 'hinge | 'contrastive | 'log-loss
;;                           - Info-max           : 'svreg | 'vicreg | 'sigreg | 'barlow | 'direct
;;                         spatial handling ('pool | 'flatten-tokens | 'per-position | 'flatten-features)
;;                         and composable auxiliary regularizers ('straightening, 'l1-sparsity, ...).
;;       ├── SiameseJEPA — Shared architecture AND shared weights (`encoder-y == encoder`)
;;       └── DistilJEPA     — Self-distillation (DINO / I-JEPA / V-JEPA): same architecture,
;;                         `encoder-y` updated as EMA of `encoder` with stop-gradient!

(define-class XPJEPA (JEPAbase)
  "Cross-Prediction JEPA (XP-JEPA) for training with two encoders:
  - `encoder` (x -> s_x): encodes observation `x` (e.g. image, corrupted image, masked video)
  - `encoder-y` (y -> s_y): encodes target `y` (e.g. text description, clean image, unmasked video)
  - `action-encoder` (optional, a -> u): encodes transformation / corruption / mask specification `a`
  - `predictor`: predicts `sp = P(s_x, u)` in the representation space of `s_y`
  - `cost`: prediction energy `E(x, y, a) = cost(P(E_x(x), E_a(a)), E_y(y))`

Supports BOTH sample-contrastive loss functionals (`'infonce`, `'hinge`, `'contrastive`, `'log-loss`)
AND information-maximization regularizers (`'svreg`, `'vicreg`, `'sigreg`, `'barlow`, `'direct`),
configurable `'spatial-mode` (`'pool`, `'flatten-tokens`, `'per-position`, `'flatten-features`),
and composable `'aux-regs` (`'((0.05 . straightening) (0.01 . l1-sparsity))`).

Usage:
  (define xp
    (XPJEPA enc-x enc-y predictor (StateMSECost)
      'action-encoder mask-enc
      'loss-kind 'svreg 'reg-weight 5.0
      'spatial-mode 'flatten-tokens
      'stop-grad-y? #f))"
  (fields encoder-y
          (loss-kind 'svreg)
          (reg-weight 1.0)
          (reg-opts '())
          (spatial-mode 'flatten-tokens)
          (aux-regs '())
          (stop-grad-y? #f)
          (train-encoder-y? #t)
          (contrastive-margin 1.0)
          (contrastive-tau 0.1)
          (contrastive-beta 1.0))

  (constructor (enc-x enc-y pred cst . opts)
    (let* ((xp-keys '(loss-kind reg-weight reg-opts spatial-mode aux-regs
                      stop-grad-y? train-encoder-y? contrastive-margin
                      contrastive-tau contrastive-beta))
           (base-opts '())
           (xp-opts   '()))
      (let loop ((xs opts))
        (when (pair? xs)
          (let ((k (car xs)) (v (cadr xs)))
            (if (memq k xp-keys)
                (set! xp-opts   (append xp-opts   (list k v)))
                (set! base-opts (append base-opts (list k v)))))
          (loop (cddr xs))))
      (apply super 'init enc-x pred cst base-opts)
      (let ((cfg (%nn-parse-opts xp-opts '((loss-kind          . svreg)
                                           (reg-weight         . 1.0)
                                           (reg-opts           . ())
                                           (spatial-mode       . flatten-tokens)
                                           (aux-regs           . ())
                                           (stop-grad-y?       . #f)
                                           (train-encoder-y?   . #t)
                                           (contrastive-margin . 1.0)
                                           (contrastive-tau    . 0.1)
                                           (contrastive-beta   . 1.0)))))
        (setq encoder-y          enc-y
              loss-kind          (dict-ref cfg 'loss-kind 'svreg)
              reg-weight         (dict-ref cfg 'reg-weight 1.0)
              reg-opts           (dict-ref cfg 'reg-opts '())
              spatial-mode       (dict-ref cfg 'spatial-mode 'flatten-tokens)
              aux-regs           (dict-ref cfg 'aux-regs '())
              stop-grad-y?       (dict-ref cfg 'stop-grad-y? #f)
              train-encoder-y?   (dict-ref cfg 'train-encoder-y? #t)
              contrastive-margin (dict-ref cfg 'contrastive-margin 1.0)
              contrastive-tau    (dict-ref cfg 'contrastive-tau 0.1)
              contrastive-beta   (dict-ref cfg 'contrastive-beta 1.0)))))

  (method (submodules)
    (let ((ms (super 'submodules)))
      (if (and train-encoder-y?
               (is-a? encoder-y Module)
               (not (eq? encoder-y encoder)))
          (cons encoder-y ms)
          ms)))

  (method (move-buffers! dev)
    (when (and (not train-encoder-y?) (is-a? encoder-y Module) (not (eq? encoder-y encoder)))
      (encoder-y 'to! dev))
    self)

  (method (encode-x x)
    (encoder (ensure-state x)))

  (method (encode-y y)
    (if stop-grad-y?
        (no-grad ((encoder-y (ensure-state y)) 'detach))
        (encoder-y (ensure-state y))))

  (method (energy-pair x y . rest)
    "Prediction energy `E(x, y, [a]) = cost(P(E_x(x), E_a(a)), E_y(y))` `[B]`."
    (let* ((a  (if (and (pair? rest) (car rest)) (car rest) #f))
           (sx (self 'encode-x x))
           (sy (self 'encode-y y))
           (u  (self 'encode-action a))
           (sp (self 'predict sx u)))
      (cost sp sy)))

  (method (%make-shifted-negatives y-state)
    ;; Roll batch by 1 to form mismatched negative targets (x_i, y_{(i+1) mod B})
    (let ((B (field y-state 'batch-size)))
      (if (< B 2)
          (error "XPJEPA contrastive loss: need batch size >= 2 or explicit 'y-neg")
          (let ((idx (tensor (let lp ((i 0) (acc '()))
                               (if (>= i B) (reverse acc)
                                   (lp (+ i 1) (cons (modulo (+ i 1) B) acc))))
                             'dtype 'int64 'device (y-state 'device))))
            (y-state 'map-tensors (lambda (_ t) (tensor-index-select t 0 idx)))))))

  (method (loss-dict x y . opts)
    "Compute full XP-JEPA batch training loss `#dict` (`'loss`, `'pred-loss`, `'reg-loss`, `'aux-loss`).
Options: `'action #f` (transformation/corruption/mask `a`), `'y-neg #f` (explicit bad `y` for contrastive)."
    (let* ((cfg   (%nn-parse-opts opts '((action . #f) (y-neg . #f))))
           (a     (dict-ref cfg 'action #f))
           (y-neg (dict-ref cfg 'y-neg #f))
           (sx    (self 'encode-x x))
           (sy    (self 'encode-y y))
           (u     (self 'encode-action a))
           (sp    (self 'predict sx u))
           (e-pos (cost sp sy))
           (dev   (e-pos 'device))
           (z0    (tensor 0.0 'device dev))
           (ploss (e-pos 'mean))
           (rloss z0)
           (tot   z0))
      (cond
        ;; ---- A. Sample-Contrastive Loss Functionals ----
        ((eq? loss-kind 'infonce)
         (set! tot (xp-infonce-loss sp sy 'tau contrastive-tau)))
        ((or (eq? loss-kind 'hinge) (eq? loss-kind 'margin)
             (eq? loss-kind 'contrastive) (eq? loss-kind 'log-loss))
         (let* ((sy-n  (if y-neg (self 'encode-y y-neg) (self '%make-shifted-negatives sy)))
                (e-neg (cost sp sy-n)))
           (set! tot (xp-contrastive-energy-loss loss-kind e-pos e-neg
                       'margin contrastive-margin 'beta contrastive-beta))))
        ;; ---- B. Information-Maximization / Non-Contrastive Losses ----
        ((eq? loss-kind 'direct)
         (set! tot ploss))
        (else
         ;; SVReg / VICReg / SIGReg / Barlow applied to encoder states (with spatial-mode!)
         (let* ((rd-x (apply state-info-max-loss loss-kind sx
                             'weight reg-weight 'spatial-mode spatial-mode reg-opts))
                (rx   (dict-ref rd-x 'loss))
                (ry   (if (not stop-grad-y?)
                          (let ((rd-y (apply state-info-max-loss loss-kind sy
                                             'weight reg-weight 'spatial-mode spatial-mode reg-opts)))
                            (dict-ref rd-y 'loss))
                          z0))
                (r-all (if (not stop-grad-y?) ((rx 'add ry) 'mul 0.5) rx)))
           (set! rloss r-all)
           (set! tot (ploss 'add rloss)))))
      ;; ---- C. Optional Auxiliary Regularizers (Straightening, Sparsity, etc.) ----
      (let* ((aloss (if (pair? aux-regs) (state-aux-regularizer aux-regs sx) z0))
             (final (tot 'add aloss))
             (d     (make-dict)))
        (dict-set! d 'loss      final)
        (dict-set! d 'pred-loss ploss)
        (dict-set! d 'reg-loss  rloss)
        (dict-set! d 'aux-loss  aloss)
        (dict-set! d 'sx        sx)
        (dict-set! d 'sy        sy)
        (dict-set! d 'sp        sp)
        d)))

  (method (loss x y . opts)
    (dict-ref (apply send self 'loss-dict x y opts) 'loss))

  (method (update-target! . rest)
    "No-op in base `XPJEPA`; overridden by `DistilJEPA` to update target EMA weights."
    self)

  (method (train-step! opt x y . opts)
    (let* ((cfg  (%nn-parse-opts opts '((action . #f) (y-neg . #f) (grad-clip . 0.0) (ema-momentum . #f))))
           (clip (dict-ref cfg 'grad-clip 0.0))
           (em   (dict-ref cfg 'ema-momentum #f)))
      (optim-zero-grad! opt)
      (let* ((ld (self 'loss-dict x y 'action (dict-ref cfg 'action #f) 'y-neg (dict-ref cfg 'y-neg #f)))
             (l  (dict-ref ld 'loss)))
        (l 'backward!)
        (when (> clip 0.0) (clip-grad-norm! (self 'parameters) clip))
        (optim-step! opt)
        (if em (self 'update-target! em) (self 'update-target!))
        ld))))

;; ==================== Subclass 1: `SiameseJEPA` (Shared Architecture & Weights) ====================

(define-class SiameseJEPA (XPJEPA)
  "Siamese Cross-Prediction JEPA (subclass of `XPJEPA`):
`encoder-y` shares both the architecture AND weights of `encoder` (`x` and `y` pass through the same encoder!).
Usage:
  (define siam (SiameseJEPA shared-enc predictor (StateMSECost) 'loss-kind 'svreg 'reg-weight 5.0))"
  (constructor (shared-enc pred cst . opts)
    (apply super 'init shared-enc shared-enc pred cst
           (append opts (list 'train-encoder-y? #f)))))

;; ==================== Subclass 2: `DistilJEPA` (Self-Distillation: DINO / I-JEPA / V-JEPA) ====================

(define-class DistilJEPA (XPJEPA)
  "Self-Distillation Cross-Prediction JEPA (DINO / I-JEPA / V-JEPA style, subclass of `XPJEPA`):
`encoder-y` has the same architecture as `encoder`, is initialized by `ema-copy!`, is excluded
from trainable optimizer parameters, runs under stop-gradient, and is updated via EMA:
  theta_y <- m * theta_y + (1 - m) * theta_x
Usage:
  (define ijepa (DistilJEPA online-enc target-enc-clone predictor (StateMSECost)
                  'ema-momentum 0.996 'loss-kind 'direct))"
  (fields (ema-momentum 0.996))

  (constructor (online-enc target-enc pred cst . opts)
    (let* ((cfg (%nn-parse-opts opts '((ema-momentum . 0.996))))
           (em  (dict-ref cfg 'ema-momentum 0.996))
           ;; Strip 'ema-momentum before passing to XPJEPA
           (rest-opts
             (let lp ((xs opts) (acc '()))
               (cond ((null? xs) (reverse acc))
                     ((eq? (car xs) 'ema-momentum) (lp (cddr xs) acc))
                     (else (lp (cddr xs) (append (list (cadr xs) (car xs)) acc)))))))
      (apply super 'init online-enc target-enc pred cst
             (append (list 'stop-grad-y? #t 'train-encoder-y? #f 'loss-kind 'direct)
                     rest-opts))
      (setq ema-momentum em)
      (ema-copy! target-enc online-enc)))

  (method (update-target! . rest)
    (let ((m (if (null? rest) ema-momentum (car rest))))
      (ema-update! encoder-y encoder m))
    self))
