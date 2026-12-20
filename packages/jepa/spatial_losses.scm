;; ============================================================================
;; packages/jepa/spatial_losses.scm — Spatial Anti-Collapse, Contrastive & Aux Losses
;; ============================================================================
;;
;; Handles 5D `[B, T, C, H, W]` State representations cleanly across spatial dimensions:
;;   `'spatial-mode`:
;;     - `'pool`             : spatial average pool (H, W) -> [B*T, C]
;;     - `'flatten-tokens`   : treat every (b, t, h, w) token as a sample -> [B*T*H*W, C]
;;     - `'per-position`     : apply regularizer independently at each (h, w) over [B*T, C] and average!
;;     - `'flatten-features` : flatten (C, H, W) into a single feature vector -> [B*T, C*H*W]
;;
;; Provides:
;;   1. Spatial Information-Maximization Regularizers:
;;        `state-svreg-loss`, `state-slow-svreg-loss`, `state-vicreg-loss`,
;;        `state-sigreg-loss`, `state-barlow-loss`, `state-info-max-loss`
;;   2. Sample-Contrastive Batch Loss Functionals:
;;        `xp-infonce-loss`, `xp-hinge-loss`, `xp-contrastive-loss`, `xp-log-loss`
;;   3. Additional Auxiliary Regularizers (`state-aux-regularizer`):
;;        `'straightening`, `'slowness`, `'l1-sparsity`, `'l2-norm`, `'uniformity`, or custom lambda

(define (%svreg-per-position-5d t5 nslices gamma eps max-pos)
  "Vectorized per-position SVReg on `[B, T, C, H, W]`: computes batch+time std strictly along
`(B, T)` at each spatial location `(h, w)` (subsampling up to `max-pos` positions when `H*W > max-pos`),
preventing static spatial-border shortcut collapse in convolutional video JEPAs!"
  (let* ((B   (t5 'size 0)) (T (t5 'size 1)) (C (t5 'size 2))
         (H   (t5 'size 3)) (W (t5 'size 4))
         (HW  (* H W))
         (N   (* B T))
         (dev (t5 'device))
         (dt  (t5 'dtype))
         ;; [B, T, C, H, W] -> [H*W, B*T, C]
         (t-hw ((((t5 'reshape (list N C HW)) 'transpose 0 2) 'transpose 1 2) 'contiguous))
         (sub  (if (> HW max-pos)
                   (let ((idx (tensor-randint 0 HW (list max-pos) 'device dev)))
                     (tensor-index-select t-hw 0 idx))
                   t-hw)) ;; [M, N, C]
         (dirs-r ((tensor-randn (list C nslices) 'device dev) 'to dt))
         (norms  ((((dirs-r 'mul dirs-r) 'sum 0 #t) 'add 1e-8) 'sqrt))
         (dirs   (dirs-r 'div norms))           ;; [C, S]
         (proj   (sub 'matmul dirs))            ;; [M, N, S]
         (mu     (proj 'mean 1 #t))             ;; [M, 1, S]
         (pc     (proj 'sub mu))
         (var    (((pc 'mul pc) 'sum 1) 'div (exact->inexact (max 1 (- N 1))))) ;; [M, S]
         (std    ((var 'add eps) 'sqrt))
         (hinge  (nn-relu ((std 'neg) 'add gamma))))
    ((hinge 'mul hinge) 'mean)))

(define (%apply-spatial-reg reg-fn t5 spatial-mode)
  "Apply a `[N, D] -> scalar` regularizer `reg-fn` to a 5D tensor `[B, T, C, H, W]`
according to `spatial-mode` (`'pool`, `'flatten-tokens`, `'per-position`, `'flatten-features`)."
  (let ((B (t5 'size 0))
        (T (t5 'size 1))
        (C (t5 'size 2))
        (H (t5 'size 3))
        (W (t5 'size 4)))
    (cond
      ((and (= H 1) (= W 1))
       (reg-fn (t5 'reshape (list (* B T) C))))
      ((eq? spatial-mode 'pool)
       (let ((p ((t5 'mean 4) 'mean 3))) ;; [B, T, C]
         (reg-fn (p 'reshape (list (* B T) C)))))
      ((eq? spatial-mode 'flatten-features)
       (reg-fn (t5 'reshape (list (* B T) (* C H W)))))
      ((eq? spatial-mode 'per-position)
       ;; Evaluate regularizer independently at every spatial cell (h, w) and average!
       (let ((acc #f) (cnt 0))
         (for* (ih 0 H)
           (for* (iw 0 W)
             (let* ((cell (((t5 'select 3 ih) 'select 3 iw) 'reshape (list (* B T) C)))
                    (lv   (reg-fn cell)))
               (set! acc (if acc (acc 'add lv) lv))
               (set! cnt (+ cnt 1)))))
         (acc 'div (exact->inexact (max 1 cnt)))))
      (else ;; 'flatten-tokens: [B*T*H*W, C]
       (let ((perm (((t5 'transpose 2 3) 'transpose 3 4) 'contiguous)))
         (reg-fn (perm 'reshape (list (* B T H W) C))))))))

(define (state-slowness-loss state . opts)
  "Apply variance-normalized Slow Channels Regularizer (arXiv:2611.35007 Eq. 2) to a `State`
across its modalities (or optional `'modalities` subset, pooling spatial dims when H*W > 1)."
  (let* ((cfg  (%nn-parse-opts opts '((modalities . #f))))
         (st   (ensure-state state))
         (mods (or (dict-ref cfg 'modalities #f) (st 'modalities)))
         (acc  #f)
         (cnt  0))
    (for-each
      (lambda (m)
        (when (st 'has? m)
          (let* ((t5 (st 'get m))
                 (t3 ((t5 'mean 4) 'mean 3)) ;; [B, T, C]
                 (lv (apply slowness-loss t3 opts)))
            (set! acc (if acc (acc 'add lv) lv))
            (set! cnt (+ cnt 1)))))
      mods)
    (if acc (acc 'div (exact->inexact cnt)) (tensor 0.0 'device (st 'device)))))

(define (%apply-spatial-reg-dict reg-dict-fn t5 spatial-mode keys)
  "Apply a `[N, D] -> #dict` regularizer ONCE per spatial slice and average each key in `keys`."
  (let ((B (t5 'size 0)) (T (t5 'size 1)) (C (t5 'size 2)) (H (t5 'size 3)) (W (t5 'size 4)))
    (cond
      ((and (= H 1) (= W 1))
       (reg-dict-fn (t5 'reshape (list (* B T) C))))
      ((eq? spatial-mode 'pool)
       (reg-dict-fn (((t5 'mean 4) 'mean 3) 'reshape (list (* B T) C))))
      ((eq? spatial-mode 'flatten-features)
       (reg-dict-fn (t5 'reshape (list (* B T) (* C H W)))))
      ((eq? spatial-mode 'per-position)
       (let ((accs (make-dict)) (cnt 0))
         (for* (ih 0 H)
           (for* (iw 0 W)
             (let ((d (reg-dict-fn (((t5 'select 3 ih) 'select 3 iw) 'reshape (list (* B T) C)))))
               (for-each
                 (lambda (k)
                   (let ((v (dict-ref d k)))
                     (dict-set! accs k (if (dict-has? accs k) ((dict-ref accs k) 'add v) v))))
                 keys)
               (set! cnt (+ cnt 1)))))
         (let ((den (exact->inexact (max 1 cnt))) (out (make-dict)))
           (for-each (lambda (k) (dict-set! out k ((dict-ref accs k) 'div den))) keys)
           out)))
      (else ;; 'flatten-tokens
       (let ((perm (((t5 'transpose 2 3) 'transpose 3 4) 'contiguous)))
         (reg-dict-fn (perm 'reshape (list (* B T H W) C))))))))

(define (state-sparse-std-loss state . opts)
  "Apply the L1 Sparsity + Per-Component Std-Hinge Regularizer (arXiv:2601.05230) to a
multi-modal 5D `State` (or raw `Tensor`), respecting `'spatial-mode` (`'pool`, `'flatten-tokens`,
`'per-position`, `'flatten-features`) and optional `'modalities` subset.
Returns `#dict` with `'loss`, `'l1-loss`, `'std-loss`, `'mean-loss`, `'cov-loss`."
  (let* ((cfg (%nn-parse-opts opts '((l1-weight    . 1.0)
                                     (std-weight   . 1.0)
                                     (gamma        . 1.0)
                                     (hinge        . hinge)
                                     (l1-reduction . mean)
                                     (mean-weight  . 0.0)
                                     (cov-weight   . 0.0)
                                     (spatial-mode . flatten-tokens)
                                     (modalities   . #f)
                                     (eps          . 1e-4))))
         (st   (ensure-state state))
         (mods (or (dict-ref cfg 'modalities #f) (st 'modalities)))
         (sm   (dict-ref cfg 'spatial-mode 'flatten-tokens))
         (dev  (st 'device))
         (dt   (st 'dtype))
         (z0   (tensor 0.0 'device dev 'dtype dt))
         (keys '(loss l1-loss std-loss mean-loss cov-loss))
         (f-opts (list 'l1-weight    (dict-ref cfg 'l1-weight 1.0)
                       'std-weight   (dict-ref cfg 'std-weight 1.0)
                       'gamma        (dict-ref cfg 'gamma 1.0)
                       'hinge        (dict-ref cfg 'hinge 'hinge)
                       'l1-reduction (dict-ref cfg 'l1-reduction 'mean)
                       'mean-weight  (dict-ref cfg 'mean-weight 0.0)
                       'cov-weight   (dict-ref cfg 'cov-weight 0.0)
                       'eps          (dict-ref cfg 'eps 1e-4)))
         (accs (make-dict))
         (cnt  0))
    (for-each
      (lambda (m)
        (when (st 'has? m)
          (let ((dm (%apply-spatial-reg-dict
                      (lambda (z2) (apply sparse-std-loss-dict z2 f-opts))
                      (st 'get m) sm keys)))
            (for-each
              (lambda (k)
                (let ((v (dict-ref dm k)))
                  (dict-set! accs k (if (dict-has? accs k) ((dict-ref accs k) 'add v) v))))
              keys)
            (set! cnt (+ cnt 1)))))
      mods)
    (let ((den (exact->inexact (max 1 cnt)))
          (d   (make-dict)))
      (for-each
        (lambda (k)
          (dict-set! d k (if (dict-has? accs k) ((dict-ref accs k) 'div den) z0)))
        keys)
      d)))

(define-class SparseStdRegularizer (Module)
  "Reusable `Module` implementing the L1 Sparsity + Per-Component Std-Hinge Regularizer
(Garrido, Nagarajan, Terver, Ballas, LeCun & Rabbat, arXiv:2601.05230) for state or latent
variables (accepts either a multi-modal 5D `State` or a raw `Tensor`).

Minimizes `l1_weight * L_L1(z) + std_weight * L_std(z)` where `L_std(z)` enforces
per-component batch std >= `gamma` (default `1.0`) via `'hinge` or `'squared-hinge`.

Usage:
  (define reg (SparseStdRegularizer 'l1-weight 0.5 'std-weight 2.0 'gamma 1.0 'hinge 'squared-hinge))
  (define loss (reg z))             ; -> scalar Tensor (works on State or Tensor)
  (define info (reg 'loss-dict z))  ; -> #dict('loss 'l1-loss 'std-loss 'mean-loss 'cov-loss)"
  (fields (l1-weight 1.0)
          (std-weight 1.0)
          (gamma 1.0)
          (hinge 'hinge)
          (l1-reduction 'mean)
          (mean-weight 0.0)
          (cov-weight 0.0)
          (spatial-mode 'flatten-tokens)
          (modalities #f)
          (eps 1e-4))

  (constructor opts
    (let ((cfg (%nn-parse-opts opts '((l1-weight    . 1.0)
                                      (std-weight   . 1.0)
                                      (gamma        . 1.0)
                                      (hinge        . hinge)
                                      (l1-reduction . mean)
                                      (mean-weight  . 0.0)
                                      (cov-weight   . 0.0)
                                      (spatial-mode . flatten-tokens)
                                      (modalities   . #f)
                                      (eps          . 1e-4)))))
      (setq l1-weight    (exact->inexact (dict-ref cfg 'l1-weight 1.0))
            std-weight   (exact->inexact (dict-ref cfg 'std-weight 1.0))
            gamma        (exact->inexact (dict-ref cfg 'gamma 1.0))
            hinge        (dict-ref cfg 'hinge 'hinge)
            l1-reduction (dict-ref cfg 'l1-reduction 'mean)
            mean-weight  (exact->inexact (dict-ref cfg 'mean-weight 0.0))
            cov-weight   (exact->inexact (dict-ref cfg 'cov-weight 0.0))
            spatial-mode (dict-ref cfg 'spatial-mode 'flatten-tokens)
            modalities   (dict-ref cfg 'modalities #f)
            eps          (exact->inexact (dict-ref cfg 'eps 1e-4)))))

  (method (loss-dict z)
    (if (is-a? z State)
        (state-sparse-std-loss z
          'l1-weight l1-weight 'std-weight std-weight 'gamma gamma
          'hinge hinge 'l1-reduction l1-reduction
          'mean-weight mean-weight 'cov-weight cov-weight
          'spatial-mode spatial-mode 'modalities modalities 'eps eps)
        (sparse-std-loss-dict z
          'l1-weight l1-weight 'std-weight std-weight 'gamma gamma
          'hinge hinge 'l1-reduction l1-reduction
          'mean-weight mean-weight 'cov-weight cov-weight 'eps eps)))

  (method (forward z)
    (dict-ref (self 'loss-dict z) 'loss)))

(define (state-info-max-loss kind state . opts)
  "Apply an Information-Maximization / Sparsity anti-collapse regularizer (`'svreg`, `'slow-svreg`,
`'sparse-std` / `'sparse-l1`, `'vicreg`, `'sigreg`, `'barlow`, `'none`) to every modality of `state`
(`State` or `Tensor`), respecting `'spatial-mode` (`'pool`, `'flatten-tokens`, `'per-position`,
`'flatten-features`) and optional `'modalities` subset (default `#f` = all modalities).
Returns `#dict` with `'loss` and component scalars."
  (let* ((cfg (%nn-parse-opts opts '((weight        . 1.0)
                                     (svreg-weight  . #f)
                                     (slow-weight   . auto)
                                     (num-slices    . 256)
                                     (gamma         . 1.0)
                                     (slow-fraction . 0.125)
                                     (slow-dim      . #f)
                                     (var-weight    . 1.0)
                                     (cov-weight    . 0.04)
                                     (l1-weight     . 1.0)
                                     (std-weight    . 1.0)
                                     (hinge         . hinge)
                                     (l1-reduction  . mean)
                                     (mean-weight   . 0.0)
                                     (sparse-cov-weight . 0.0)
                                     (sigreg-slices . 16)
                                     (lambda-off    . 0.005)
                                     (spatial-mode  . flatten-tokens)
                                     (modalities    . #f)
                                     (eps           . 1e-4))))
         (st   (ensure-state state))
         (mods (or (dict-ref cfg 'modalities #f) (st 'modalities)))
         (dev  (st 'device))
         (dt   (st 'dtype))
         (z0   (tensor 0.0 'device dev 'dtype dt))
         (w    (dict-ref cfg 'weight 1.0))
         (sm   (dict-ref cfg 'spatial-mode 'flatten-tokens))
         (ns   (dict-ref cfg 'num-slices 256))
         (gm   (dict-ref cfg 'gamma 1.0))
         (eps  (dict-ref cfg 'eps 1e-4))
         (res  (make-dict)))
    (dict-set! res 'kind kind)
    (dict-set! res 'svreg-loss z0)
    (dict-set! res 'slow-loss  z0)
    (dict-set! res 'l1-loss    z0)
    (dict-set! res 'std-loss   z0)
    (cond
      ((or (not kind) (eq? kind 'none))
       (dict-set! res 'loss z0) res)
      ((or (eq? kind 'sparse-std) (eq? kind 'sparse-l1))
       (let* ((sd (state-sparse-std-loss st
                    'l1-weight    (dict-ref cfg 'l1-weight 1.0)
                    'std-weight   (dict-ref cfg 'std-weight 1.0)
                    'gamma        gm
                    'hinge        (dict-ref cfg 'hinge 'hinge)
                    'l1-reduction (dict-ref cfg 'l1-reduction 'mean)
                    'mean-weight  (dict-ref cfg 'mean-weight 0.0)
                    'cov-weight   (dict-ref cfg 'sparse-cov-weight 0.0)
                    'spatial-mode sm
                    'modalities   mods
                    'eps          eps)))
         (dict-set! res 'l1-loss  (dict-ref sd 'l1-loss))
         (dict-set! res 'std-loss (dict-ref sd 'std-loss))
         (dict-set! res 'loss     ((dict-ref sd 'loss) 'mul w))
         res))
      (else
       (let* ((reg-2d
                (cond
                  ((or (eq? kind 'svreg) (eq? kind 'slow-svreg))
                   (lambda (z2) (svreg-loss z2 'num-slices ns 'gamma gm 'eps eps)))
                  ((eq? kind 'vicreg)
                   (let ((vw (dict-ref cfg 'var-weight 1.0))
                         (cw (dict-ref cfg 'cov-weight 0.04)))
                     (lambda (z2) (vicreg-loss z2 'var-weight vw 'cov-weight cw 'gamma gm))))
                  ((eq? kind 'sigreg)
                   (let ((ss (dict-ref cfg 'sigreg-slices 16)))
                     (lambda (z2) (sigreg-loss z2 ss))))
                  ((eq? kind 'barlow)
                   (let ((lo (dict-ref cfg 'lambda-off 0.005)))
                     (lambda (z2) (barlow-twins-loss z2 z2 'lambda-off lo))))
                  (else (error "state-info-max-loss: unknown regularizer kind" kind))))
              (acc #f)
              (cnt 0))
         (for-each
           (lambda (m)
             (when (st 'has? m)
               (let* ((t5 (st 'get m))
                      (lv (if (and (eq? sm 'per-position)
                                   (or (eq? kind 'svreg) (eq? kind 'slow-svreg))
                                   (> (* (t5 'size 3) (t5 'size 4)) 1))
                              (%svreg-per-position-5d t5 ns gm eps 64)
                              (%apply-spatial-reg reg-2d t5 sm))))
                 (set! acc (if acc (acc 'add lv) lv))
                 (set! cnt (+ cnt 1)))))
           mods)
         (let ((base (if acc (acc 'div (exact->inexact cnt)) z0)))
           (cond
             ((eq? kind 'slow-svreg)
              (let* ((lam (or (dict-ref cfg 'svreg-weight #f) w))
                     (sw0 (dict-ref cfg 'slow-weight 'auto))
                     (bet (if (eq? sw0 'auto) (if (> lam 0.0) (/ 1.0 lam) 1.0) sw0))
                     (sl  (state-slowness-loss st
                            'modalities    mods
                            'slow-fraction (dict-ref cfg 'slow-fraction 0.125)
                            'slow-dim      (dict-ref cfg 'slow-dim #f)))
                     (tot ((base 'mul lam) 'add (sl 'mul bet))))
                (dict-set! res 'svreg-loss base)
                (dict-set! res 'slow-loss  sl)
                (dict-set! res 'loss       tot)
                res))
             ((eq? kind 'svreg)
              (let ((lam (or (dict-ref cfg 'svreg-weight #f) w)))
                (dict-set! res 'svreg-loss base)
                (dict-set! res 'loss       (base 'mul lam))
                res))
             (else
              (dict-set! res 'loss (base 'mul w))
              res))))))))

;; ==================== Auxiliary Regularizers (Straightening, Sparsity, etc.) ====================

(define (state-aux-regularizer aux-regs state)
  "Evaluate a list of auxiliary regularizers `((weight . kind-or-fn) ...)` on `state`.
Built-in kinds:
  - `'straightening` : temporal velocity curvature penalty `1 - cos(v_t, v_{t+1})`
  - `'slowness`      : variance-normalized slow channels penalty (Eq. 2)
  - `'l1-sparsity`   : L1 activation sparsity `mean(|s|)`
  - `'l2-norm`       : L2 energy/activation decay `mean(s^2)`
  - `'uniformity`    : hyperspherical uniformity loss
  - procedure        : `(fn state) -> scalar tensor`"
  (let* ((st  (ensure-state state))
         (dev (st 'device))
         (dt  (st 'dtype))
         (tot (tensor 0.0 'device dev 'dtype dt)))
    (for-each
      (lambda (entry)
        (let* ((w    (car entry))
               (spec (cdr entry))
               (val
                 (cond
                   ((procedure? spec) (spec st))
                   ((eq? spec 'straightening)
                    (let ((acc #f) (cnt 0))
                      (for-each
                        (lambda (m)
                          (let* ((t3 (((st 'get m) 'mean 4) 'mean 3))
                                 (lv (straightening-loss t3)))
                            (set! acc (if acc (acc 'add lv) lv))
                            (set! cnt (+ cnt 1))))
                        (st 'modalities))
                      (if acc (acc 'div (exact->inexact cnt)) tot)))
                   ((eq? spec 'slowness)
                    (state-slowness-loss st))
                   ((is-a? spec Module) (spec st))
                   ((or (eq? spec 'sparse-std) (eq? spec 'sparse-l1))
                    (dict-ref (state-sparse-std-loss st) 'loss))
                   ((eq? spec 'l1-sparsity)
                    (let ((acc #f) (cnt 0))
                      (for-each
                        (lambda (m)
                          (let ((lv (((st 'get m) 'abs) 'mean)))
                            (set! acc (if acc (acc 'add lv) lv))
                            (set! cnt (+ cnt 1))))
                        (st 'modalities))
                      (if acc (acc 'div (exact->inexact cnt)) tot)))
                   ((eq? spec 'l2-norm)
                    (let ((acc #f) (cnt 0))
                      (for-each
                        (lambda (m)
                          (let* ((t (st 'get m))
                                 (lv ((t 'mul t) 'mean)))
                            (set! acc (if acc (acc 'add lv) lv))
                            (set! cnt (+ cnt 1))))
                        (st 'modalities))
                      (if acc (acc 'div (exact->inexact cnt)) tot)))
                   ((eq? spec 'uniformity)
                    (let ((acc #f) (cnt 0))
                      (for-each
                        (lambda (m)
                          (let ((lv (%apply-spatial-reg uniformity-loss (st 'get m) 'pool)))
                            (set! acc (if acc (acc 'add lv) lv))
                            (set! cnt (+ cnt 1))))
                        (st 'modalities))
                      (if acc (acc 'div (exact->inexact cnt)) tot)))
                   (else (error "state-aux-regularizer: unknown spec" spec)))))
          (set! tot (tot 'add (val 'mul (exact->inexact w))))))
      aux-regs)
    tot))

;; ==================== Sample-Contrastive Loss Functionals ====================

(define (xp-infonce-loss sp sy . opts)
  "In-batch InfoNCE / NT-Xent sample-contrastive loss between predicted State `sp` and target State `sy`.
Pushes diagonal matched pairs `(i, i)` down and off-diagonal mismatched pairs `(i, j)` up:
  L = -mean_i log( exp(-E(sp_i, sy_i)/tau) / sum_j exp(-E(sp_i, sy_j)/tau) ).
Options: `'tau 0.1`, `'metric 'cosine | 'l2`."
  (let* ((cfg (%nn-parse-opts opts '((tau . 0.1) (metric . cosine))))
         (tau (dict-ref cfg 'tau 0.1))
         (met (dict-ref cfg 'metric 'cosine))
         (s1  (ensure-state sp))
         (s2  (ensure-state sy))
         (v1  (s1 'flatten-vector)) ;; [B, D]
         (v2  (s2 'flatten-vector))
         (B   (v1 'size 0))
         (dev (v1 'device))
         (logits
           (if (eq? met 'cosine)
               (let* ((n1 ((((v1 'mul v1) 'sum 1 #t) 'add 1e-8) 'sqrt))
                      (n2 ((((v2 'mul v2) 'sum 1 #t) 'add 1e-8) 'sqrt))
                      (u1 (v1 'div n1))
                      (u2 (v2 'div n2)))
                 ((u1 'matmul (u2 'transpose 0 1)) 'div tau))
               ;; Negative squared L2 distance matrix / tau
               (let* ((a2 ((v1 'mul v1) 'sum 1 #t))
                      (b2 (((v2 'mul v2) 'sum 1 #t) 'transpose 0 1))
                      (d2 ((a2 'add b2) 'sub ((v1 'matmul (v2 'transpose 0 1)) 'mul 2.0))))
                 ((d2 'neg) 'div tau))))
         (labels (tensor-arange B 'dtype 'int64 'device dev)))
    (nn-cross-entropy logits labels)))

(define (xp-contrastive-energy-loss kind e-pos e-neg . opts)
  "Sample-contrastive loss functional operating on positive-pair energies `e-pos` `[B]` and
negative-pair energies `e-neg` `[B]` (or `[B, K]`):
  - `'hinge` / `'margin` : `mean(max(0, margin + E_pos - E_neg))`
  - `'contrastive`       : `mean(E_pos + max(0, margin - E_neg)^2)`
  - `'log-loss`          : `mean((1/beta) * log(1 + exp(beta * (E_pos - E_neg))))`"
  (let* ((cfg    (%nn-parse-opts opts '((margin . 1.0) (beta . 1.0) (squared? . #t))))
         (margin (dict-ref cfg 'margin 1.0))
         (beta   (dict-ref cfg 'beta 1.0))
         (sq?    (dict-ref cfg 'squared? #t)))
    (cond
      ((or (eq? kind 'hinge) (eq? kind 'margin)) (ebm-hinge-loss e-pos e-neg margin))
      ((eq? kind 'contrastive)                   (ebm-contrastive-loss e-pos e-neg margin sq?))
      ((eq? kind 'log-loss)                      (ebm-log-loss e-pos e-neg beta))
      (else (error "xp-contrastive-energy-loss: unknown kind" kind)))))
