;; ============================================================================
;; packages/jepa/ctp_jepa.scm — Causal Temporal Prediction JEPA (`CTPJEPA` < `RolloutJEPA`)
;; ============================================================================
;;
;; Causal Temporal Prediction JEPA (`CTPJEPA`, subclass of `RolloutJEPA` < `JEPAbase` < `EBM`):
;;   - Single `encoder` producing latent sequence `s` of length `T` (times `0 .. T-1`)
;;   - Optional `action-encoder` producing action sequence `u` of length `T`
;;   - Strictly causal GPT-style `predictor` with minimum context window `b = (predictor 'min-context) >= 1`
;;
;; Exact Diminishing-Window Multi-Step Autoregressive Training Algorithm:
;;   Let `s` = E(x) cover times `0 .. T-1` (length T), and `b = min-context` (>= 1):
;;   - Iteration k = 1:
;;       Feed `s[0 .. T-1]` (and `u[0 .. T-1]`) into the causal predictor.
;;       Valid causal outputs starting at local index `b - 1` predict times `b .. T`.
;;       Prediction cost is applied to the overlap with encoder output `s`: times `b .. T-1` (length `T - b`).
;;   - Iteration k >= 2 (up to `K_max = T - b`, when overlap vanishes):
;;       Prepend encoder warm-up items `s[k-1 .. b+k-3]` (length `b - 1`; empty when `b = 1`)
;;       before the previous predicted sequence `p^{(k-1)}[b+k-2 .. T-1]`,
;;       forming a contiguous input covering times `(k-1) .. T-1` (length `T - k + 1`).
;;       Feed into the causal predictor (with `u[k-1 .. T-1]`).
;;       Valid causal outputs starting at local index `b - 1` predict times `b+k-1 .. T`.
;;       Prediction cost is applied to the overlap with encoder output `s`: times `b+k-1 .. T-1` (length `T - b - k + 1`).
;;   - Anti-collapse loss (`'svreg`, `'slow-svreg`, `'vicreg`, `'sigreg`, `'barlow`, `'none`)
;;     is applied directly to the encoder output `s` (respecting `'spatial-mode`)!
;;   - Stop-gradient on the encoder target branch is cleanly configurable via `'stop-grad-target?` (#f or #t)!

(define-class CTPJEPA (RolloutJEPA)
  "Causal Temporal Prediction JEPA (subclass of `RolloutJEPA` < `JEPAbase` < `EBM`).
Single encoder operating on a sequence `x`, optional action encoder, and strictly causal
predictor trained with exact diminishing-window multi-step autoregressive rollouts
plus anti-collapse regularization on the encoder output `s`.

Usage:
  (define ctp
    (CTPJEPA encoder causal-predictor (StateMSECost)
      'action-encoder act-enc
      'max-rollout-steps 3         ;; integer K >= 1 or `'max` (= T - b)
      'regularizer 'slow-svreg     ;; 'svreg | 'slow-svreg | 'vicreg | 'sigreg | 'barlow | 'none
      'reg-weight 10.0
      'slow-weight 'auto           ;; beta = 1 / lambda (arXiv:2611.35007 Table 6)
      'stop-grad-target? #f        ;; toggle stop-grad on target branch of prediction cost!
      'spatial-mode 'flatten-tokens
      'aux-regs '()))"
  (fields (max-rollout-steps 1)
          (step-weights 'uniform)      ;; 'uniform | list of weights | 'decay
          (regularizer 'slow-svreg)
          (reg-weight 10.0)
          (reg-opts '())
          (reg-modalities #f)          ;; #f = all modalities, or list e.g. '(exo)
          (latent-regularizer #f)      ;; optional regularizer on encoded action/latent `u` (e.g. 'sparse-std or Module)
          (latent-reg-weight 1.0)
          (latent-reg-opts '())
          (spatial-mode 'flatten-tokens)
          (aux-regs '())
          (stop-grad-target? #f))

  (constructor (enc pred cst . opts)
    (let* ((ctp-keys '(max-rollout-steps step-weights regularizer reg-weight reg-opts
                       reg-modalities latent-regularizer latent-reg-weight latent-reg-opts
                       spatial-mode aux-regs stop-grad-target?
                       svreg-weight slow-weight slow-fraction slow-dim num-slices gamma
                       var-weight cov-weight sigreg-slices
                       l1-weight std-weight hinge l1-reduction mean-weight sparse-cov-weight))
           (base-opts '())
           (ctp-opts  '())
           (extra-reg '()))
      (let loop ((xs opts))
        (when (pair? xs)
          (let ((k (car xs)) (v (cadr xs)))
            (cond
              ((memq k '(svreg-weight slow-weight slow-fraction slow-dim num-slices gamma
                         var-weight cov-weight sigreg-slices
                         l1-weight std-weight hinge l1-reduction mean-weight sparse-cov-weight))
               (set! extra-reg (append extra-reg (list k v))))
              ((memq k ctp-keys)
               (set! ctp-opts  (append ctp-opts  (list k v))))
              (else
               (set! base-opts (append base-opts (list k v))))))
          (loop (cddr xs))))
      (apply super 'init enc pred cst base-opts)
      (let ((cfg (%nn-parse-opts ctp-opts '((max-rollout-steps  . 1)
                                            (step-weights       . uniform)
                                            (regularizer        . slow-svreg)
                                            (reg-weight         . 10.0)
                                            (reg-opts           . ())
                                            (reg-modalities     . #f)
                                            (latent-regularizer . #f)
                                            (latent-reg-weight  . 1.0)
                                            (latent-reg-opts    . ())
                                            (spatial-mode       . flatten-tokens)
                                            (aux-regs           . ())
                                            (stop-grad-target?  . #f)))))
        (setq max-rollout-steps  (dict-ref cfg 'max-rollout-steps 1)
              step-weights       (dict-ref cfg 'step-weights 'uniform)
              regularizer        (dict-ref cfg 'regularizer 'slow-svreg)
              reg-weight         (dict-ref cfg 'reg-weight 10.0)
              reg-opts           (append (dict-ref cfg 'reg-opts '()) extra-reg)
              reg-modalities     (dict-ref cfg 'reg-modalities #f)
              latent-regularizer (dict-ref cfg 'latent-regularizer #f)
              latent-reg-weight  (dict-ref cfg 'latent-reg-weight 1.0)
              latent-reg-opts    (dict-ref cfg 'latent-reg-opts '())
              spatial-mode       (dict-ref cfg 'spatial-mode 'flatten-tokens)
              aux-regs           (dict-ref cfg 'aux-regs '())
              stop-grad-target?  (dict-ref cfg 'stop-grad-target? #f)))))

  (method (min-context)
    "Minimum context window `b >= 1` required by the causal predictor."
    (if (is-a? predictor StatePredictor) (field predictor 'min-context) 1))

  (method (%step-weight k K)
    (cond
      ((list? step-weights)
       (if (<= k (length step-weights)) (list-ref step-weights (- k 1)) 1.0))
      ((eq? step-weights 'decay)
       (expt 0.7 (- k 1)))
      (else 1.0)))

  (method (rollout-prediction-losses s u)
    "Execute exact diminishing-window multi-step autoregressive prediction on encoder output `s`
(length `T`, times `0..T-1`) with predictor `min-context = b >= 1`.
Returns `#dict` with:
  - `'pred-loss`    : weighted mean prediction divergence across iterations `k = 1..K`
  - `'step-losses`  : list of scalar losses for each iteration `k = 1..K`
  - `'overlap-lens` : list of overlap window lengths `(T-b, T-b-1, ..., T-b-K+1)`
  - `'num-iters`    : actual number of iterations `K <= T - b`"
    (let* ((T      (field s 'seq-len))
           (b      (self 'min-context))
           (k-max  (- T b))
           (K      (cond
                     ((<= k-max 0)
                      (error (format "CTPJEPA: encoded sequence length T=~a must exceed predictor min-context b=~a" T b)))
                     ((eq? max-rollout-steps 'max) k-max)
                     (else (min max-rollout-steps k-max))))
           (s-tgt-full (if stop-grad-target? (no-grad (s 'detach)) s))
           (step-ls '())
           (ov-lens '())
           (w-sum   0.0)
           (acc     #f))
      ;; Iteration loop k = 1 .. K:
      ;;   Invariant: `prev-pred` holds predictions from iteration (k-1) for times [b+k-2 .. T-1]
      (let loop ((k 1) (prev-pred #f))
        (when (<= k K)
          (let* ((in-start (- k 1))
                 ;; Build contiguous input covering times [in-start .. T-1] (length T - k + 1)
                 (s-in
                   (if (= k 1)
                       s ;; times [0 .. T-1]
                       (if (> b 1)
                           ;; Prepend encoder warm-up items [k-1 .. b+k-3] (length b-1) before prev-pred [b+k-2 .. T-1]
                           (let ((prefix (s 'slice-time in-start (+ in-start (- b 1)))))
                             (prefix 'cat-time prev-pred))
                           ;; When b = 1, no warm-up prefix is needed: prev-pred covers [k-1 .. T-1] directly!
                           prev-pred)))
                 (u-in  (if u (u 'slice-time in-start T) #f))
                 ;; Run strictly causal predictor on times [in-start .. T-1]
                 ;; Local position j predicts global time (in-start + j + 1).
                 ;; First valid output (requiring b context items) is local j = b - 1 -> global time (b + k - 1).
                 ;; Last overlapping output with encoder `s` (time T - 1) is local j = (T - in-start) - 2.
                 (p-raw   (self 'predict s-in u-in))
                 (p-len   (field p-raw 'seq-len))
                 (ov-len  (- (+ (- T b) 1) k)) ;; exact overlap length = T - b - k + 1 >= 1
                 ;; Slice predicted overlap: local indices [b - 1 .. b - 1 + ov-len)
                 (p-ov    (p-raw 'slice-time (- b 1) (+ (- b 1) ov-len)))
                 ;; Matching encoder target window: global times [b + k - 1 .. T)
                 (t-start (+ b (- k 1)))
                 (t-ov    (s-tgt-full 'slice-time t-start T))
                 (c-vec   (cost p-ov t-ov))
                 (c-k     (c-vec 'mean))
                 (wk      (self '%step-weight k K)))
            (set! step-ls (append step-ls (list c-k)))
            (set! ov-lens (append ov-lens (list ov-len)))
            (set! w-sum   (+ w-sum wk))
            (set! acc     (if acc (acc 'add (c-k 'mul wk)) (c-k 'mul wk)))
            (loop (+ k 1) p-ov))))
      (let ((d (make-dict)))
        (dict-set! d 'pred-loss    (acc 'div (exact->inexact w-sum)))
        (dict-set! d 'step-losses  step-ls)
        (dict-set! d 'overlap-lens ov-lens)
        (dict-set! d 'num-iters    K)
        d)))

  (method (%merge-action-latent a z)
    (let ((u (self 'encode-action a))
          (zs (if z (ensure-state z 'z) #f)))
      (cond
        ((and u zs)
         (let ((comb (u 'clone)))
           (comb 'set! 'z (zs 'get (if (zs 'has? 'z) 'z (car (zs 'modalities)))))
           comb))
        (u u)
        (zs zs)
        (else #f))))

  (method (sequence-energy x . rest)
    "Compute per-sequence 1-step prediction energy `[B]` (lower = more predictable trajectory)."
    (let* ((a  (if (and (pair? rest) (car rest)) (car rest) #f))
           (z  (if (and (>= (length rest) 2) (cadr rest)) (cadr rest) #f))
           (s  (self 'encode x))
           (u  (self '%merge-action-latent a z))
           (T  (field s 'seq-len))
           (b  (self 'min-context))
           (p  (self 'predict s u))
           (ov (- T b))
           (p-ov (p 'slice-time (- b 1) (+ (- b 1) ov)))
           (t-ov ((if stop-grad-target? (no-grad (s 'detach)) s) 'slice-time b T)))
      (cost p-ov t-ov)))

  (method (loss-dict x . opts)
    "Compute full CTP-JEPA training objective `#dict`:
  - `'loss`         : total loss = pred-loss + anti-collapse(s) + aux-regs(s)
  - `'pred-loss`    : multi-step diminishing-window prediction divergence
  - `'step-losses`  : list of per-iteration prediction losses for k = 1..K
  - `'overlap-lens` : list of overlap lengths (T-b, T-b-1, ...)
  - `'reg-loss`     : anti-collapse regularizer loss applied to encoder output `s`
  - `'svreg-loss`   : SVReg component
  - `'slow-loss`    : Slow Channels component
  - `'aux-loss`     : auxiliary regularizers (straightening, sparsity, etc.)
  - `'state`        : encoder output `State` `s`
Options:
  'action #f : raw action sequence `State` or `Tensor`
  'latent #f : optional exogenous latent sequence `State` or `Tensor` (for `EgoExoStatePredictor`)"
    (let* ((cfg   (%nn-parse-opts opts '((action . #f) (latent . #f))))
           (a     (dict-ref cfg 'action #f))
           (z     (dict-ref cfg 'latent #f))
           (s     (self 'encode x))
           (u     (self '%merge-action-latent a z))
           (pd    (self 'rollout-prediction-losses s u))
           (ploss (dict-ref pd 'pred-loss))
           ;; Anti-collapse / sparsity loss applied directly to encoder output `s` (or `reg-modalities`)!
           (rd    (if (is-a? regularizer Module)
                      (let ((d0 (try (regularizer 'loss-dict s)
                                     (catch _ (let ((dd (make-dict))) (dict-set! dd 'loss (regularizer s)) dd)))))
                        (dict-set! d0 'loss ((dict-ref d0 'loss) 'mul reg-weight))
                        d0)
                      (apply state-info-max-loss regularizer s
                             'weight reg-weight 'spatial-mode spatial-mode
                             'modalities reg-modalities reg-opts)))
           (rloss (dict-ref rd 'loss))
           (z0    (tensor 0.0 'device (ploss 'device)))
           ;; Optional regularizer on latent/action variables `u` (e.g. 'sparse-std or SparseStdRegularizer)
           (lrloss
             (cond
               ((or (not latent-regularizer) (not u)) z0)
               ((is-a? latent-regularizer Module)
                ((latent-regularizer u) 'mul latent-reg-weight))
               ((procedure? latent-regularizer)
                ((latent-regularizer u) 'mul latent-reg-weight))
               (else
                (dict-ref (apply state-info-max-loss latent-regularizer u
                                 'weight latent-reg-weight 'spatial-mode spatial-mode latent-reg-opts)
                          'loss))))
           (aloss (if (pair? aux-regs) (state-aux-regularizer aux-regs s) z0))
           (tot   (((ploss 'add rloss) 'add lrloss) 'add aloss))
           (d     (make-dict)))
      (dict-set! d 'loss            tot)
      (dict-set! d 'pred-loss       ploss)
      (dict-set! d 'step-losses     (dict-ref pd 'step-losses))
      (dict-set! d 'overlap-lens    (dict-ref pd 'overlap-lens))
      (dict-set! d 'num-iters       (dict-ref pd 'num-iters))
      (dict-set! d 'reg-loss        rloss)
      (dict-set! d 'latent-reg-loss lrloss)
      (dict-set! d 'svreg-loss      (dict-ref rd 'svreg-loss z0))
      (dict-set! d 'slow-loss       (dict-ref rd 'slow-loss  z0))
      (dict-set! d 'l1-loss         (dict-ref rd 'l1-loss    z0))
      (dict-set! d 'std-loss        (dict-ref rd 'std-loss   z0))
      (dict-set! d 'aux-loss        aloss)
      (dict-set! d 'state           s)
      d))

  (method (loss x . opts)
    (dict-ref (apply send self 'loss-dict x opts) 'loss))

  (method (train-step! opt x . opts)
    (let* ((cfg  (%nn-parse-opts opts '((action . #f) (latent . #f) (grad-clip . 0.0))))
           (a    (dict-ref cfg 'action #f))
           (z    (dict-ref cfg 'latent #f))
           (clip (dict-ref cfg 'grad-clip 0.0)))
      (optim-zero-grad! opt)
      (let* ((ld (self 'loss-dict x 'action a 'latent z))
             (l  (dict-ref ld 'loss)))
        (l 'backward!)
        (when (> clip 0.0) (clip-grad-norm! (self 'parameters) clip))
        (optim-step! opt)
        ld))))
