;; ============================================================================
;; packages/jepa/hierarchy.scm — Multi-Timescale Hierarchical JEPA (`HierarchicalJEPA`)
;; ============================================================================
;;
;; Composes L >= 2 `CTPJEPA` levels operating on `State` objects at progressively
;; coarser temporal periods (`period_l = period_0 * prod_{j<=l} stride_j`):
;;   - `StateTemporalPooler` : Downsamples a `State` along dim 1 (`'stride` or `'mean`)
;;                             and updates its `period` to `(* period stride)`!
;;   - `HierarchicalJEPA`    : Multi-timescale H-JEPA supporting:
;;                               - Bottom-up multi-timescale encoding `(encode-all x)`
;;                               - Multi-level training `(loss-dict x 'action a)` & `(train-step! opt x ...)`
;;                               - Macro-action pooling across stride windows
;;                               - Multi-timescale open-loop `(rollout-level idx x horizon ...)`
;;                               - Coarse-to-fine `(plan-hierarchical x-ctx x-goal macro-horizon ...)`
;;                                 using each level's `RolloutJEPA.infer` (with Cost & Constraints!)

(define-class StateTemporalPooler (Module)
  "Temporally downsamples every modality of a `State` `[B, T, C, H, W]` by integer `stride`,
automatically multiplying the output `State`'s sampling `period` by `stride`.
Modes: `'stride` (exact subsampling) | `'mean` (non-overlapping window average)."
  (fields stride mode)

  (constructor (st . opts)
    (let ((cfg (%nn-parse-opts opts '((mode . stride)))))
      (setq stride (max 1 st)
            mode   (dict-ref cfg 'mode 'stride))))

  (method (forward state)
    (let* ((st  (ensure-state state))
           (T   (field st 'seq-len))
           (per (* (field st 'period) stride)))
      (if (<= stride 1)
          st
          (let ((ns (State 'period per)))
            (for-each
              (lambda (m)
                (let* ((t5 (st 'get m))
                       (B  (t5 'size 0))
                       (C  (t5 'size 2))
                       (H  (t5 'size 3))
                       (W  (t5 'size 4))
                       (out
                         (if (eq? mode 'mean)
                             (let ((n (// T stride)))
                               (if (<= n 0)
                                   (t5 'slice 1 0 1)
                                   (((t5 'slice 1 0 (* n stride)) 'reshape (list B n stride C H W)) 'mean 2)))
                             (let ((idx (tensor-arange 0 T stride 'dtype 'int64 'device (t5 'device))))
                               (tensor-index-select t5 1 idx)))))
                  (ns 'set! m out)))
              (st 'modalities))
            ns)))))

(define-class HierarchicalJEPA (Module)
  "Multi-timescale Hierarchical JEPA (H-JEPA) stacking `L >= 2` `CTPJEPA` levels operating on `State`s.
Level 0 encodes raw observation `State` `x` at period `dt`;
Level l encodes temporally downsampled latent `State`s from Level l-1 at period `dt * prod(strides)`.

Usage:
  (define hjepa
    (HierarchicalJEPA (list ctp-fast ctp-slow) '(1 4)
      'pool-mode 'stride
      'level-weights '(1.0 1.0)
      'detach-between-levels? #t))"
  (fields levels strides poolers level-weights (pool-mode 'stride) (detach-between-levels? #t))

  (constructor (level-list stride-list . opts)
    (let* ((n     (length level-list))
           (def-w (let lp ((k 0) (acc '())) (if (>= k n) acc (lp (+ k 1) (cons 1.0 acc)))))
           (cfg   (%nn-parse-opts opts (list (cons 'level-weights def-w)
                                             '(pool-mode . stride)
                                             '(detach-between-levels? . #t))))
           (pm    (dict-ref cfg 'pool-mode 'stride))
           (pls   (map (lambda (st) (StateTemporalPooler st 'mode pm)) stride-list)))
      (setq levels                 (apply ModuleList level-list)
            strides                stride-list
            poolers                (apply ModuleList pls)
            level-weights          (dict-ref cfg 'level-weights def-w)
            pool-mode              pm
            detach-between-levels? (dict-ref cfg 'detach-between-levels? #t)
            device                 (field (car level-list) 'device))))

  (method (submodules) (list levels poolers))
  (method (num-levels) (length (levels 'submodules)))
  (method (level idx)  (list-ref (levels 'submodules) idx))

  (method (stage-parameters idx)
    "Return trainable parameter list for stage `idx` only (for stage-by-stage separate training)."
    ((self 'level idx) 'parameters))

  (method (set-stage-rollout-steps! idx k)
    "Set `max-rollout-steps` (`1..16` or `'max`) on stage `idx` (`CTPJEPA`)."
    (set-field! (self 'level idx) 'max-rollout-steps k)
    self)

  (method (%encode-stage-frozen lv cur chunk-frames)
    ;; Encode through a single frozen stage under `no-grad`, using `encode-chunked` when available!
    (no-grad
      (let ((enc (field lv 'encoder)))
        (if chunk-frames
            (try (enc 'encode-chunked cur 'chunk-frames chunk-frames)
                 (catch _ (lv 'encode cur)))
            (lv 'encode cur)))))

  (method (encode-up-to target-idx x . opts)
    "Encode raw input `State` `x` through frozen lower stages `0 .. target-idx - 1` under `no-grad`,
returning the exact input `State` ready for stage `target-idx` (including its pooler).
Options: `'chunk-frames #f` (e.g. `64` for O(1)-VRAM exact causal chunked encoding of 32s+ clips)."
    (let* ((cfg  (%nn-parse-opts opts '((chunk-frames . #f))))
           (cf   (dict-ref cfg 'chunk-frames #f))
           (lvs  (levels 'submodules))
           (pls  (poolers 'submodules))
           (cur  (ensure-state x)))
      (no-grad
        (for* (i 0 target-idx)
          (let* ((lv   (list-ref lvs i))
                 (pl   (list-ref pls i))
                 (in-i (pl cur))
                 ;; Scale chunk size down by encoder temporal stride at coarser stages
                 (cf-i (if cf (max 4 (// cf (expt 4 i))) #f)))
            (set! cur (self '%encode-stage-frozen lv in-i cf-i))))
        ((list-ref pls target-idx) cur))))

  (method (encode-all-chunked x . opts)
    "Bottom-up encode raw `State` `x` through all L stages under `no-grad` using exact causal
chunking (`'chunk-frames 64`) so 32s+ (512+ frame) 256x256 clips run in O(1) memory."
    (let* ((cfg (if (pair? opts) (%nn-parse-opts opts '((chunk-frames . 64))) (make-dict)))
           (cf  (dict-ref cfg 'chunk-frames 64))
           (lvs (levels 'submodules))
           (pls (poolers 'submodules))
           (n   (length lvs))
           (cur (ensure-state x))
           (outs '()))
      (no-grad
        (for* (i 0 n)
          (let* ((lv   (list-ref lvs i))
                 (pl   (list-ref pls i))
                 (in-i (pl cur))
                 (cf-i (if cf (max 4 (// cf (expt 4 i))) #f))
                 (s-i  (self '%encode-stage-frozen lv in-i cf-i)))
            (set! outs (append outs (list s-i)))
            (set! cur s-i))))
      outs))

  (method (train-stage-step! stage-idx opt x . opts)
    "Train ONLY stage `stage-idx` (`0 .. L-1`) separately for one optimizer step!
Frozen lower stages `0 .. stage-idx - 1` run under `no-grad` (optionally with exact causal
`'chunk-frames`), OR pass `'pre-encoded? #t` when `x` is already the cached stage input `State`.

Options:
  'action        : optional raw action sequence `State` (auto-pooled to stage timescale)
  'rollout-steps : optional override for auto-regressive rollout steps `K` (e.g. `1..16` or `'max`)
  'grad-clip     : gradient norm clipping threshold (default 0.0)
  'chunk-frames  : causal chunk length for frozen lower stages (default #f)
  'pre-encoded?  : `#t` if `x` is already the output of stage `stage-idx - 1` (default #f)"
    (let* ((cfg   (%nn-parse-opts opts '((action        . #f)
                                         (rollout-steps . #f)
                                         (grad-clip     . 0.0)
                                         (chunk-frames  . #f)
                                         (pre-encoded?  . #f))))
           (lv    (self 'level stage-idx))
           (a-raw (dict-ref cfg 'action #f))
           (rs    (dict-ref cfg 'rollout-steps #f))
           (clip  (dict-ref cfg 'grad-clip 0.0))
           (cf    (dict-ref cfg 'chunk-frames #f))
           (pre?  (dict-ref cfg 'pre-encoded? #f))
           (s-in  (if pre?
                      (ensure-state x)
                      (self 'encode-up-to stage-idx x 'chunk-frames cf)))
           (a-use (if a-raw
                      (let* ((a-list (self '%pool-actions a-raw))
                             (al     (list-ref a-list stage-idx))
                             (p-ad   (if (has-field? (field lv 'predictor) 'action-dim)
                                         (field (field lv 'predictor) 'action-dim)
                                         0)))
                        (if (and al (> p-ad 0)) al #f))
                      #f))
           (prev-k (field lv 'max-rollout-steps)))
      (when rs (set-field! lv 'max-rollout-steps rs))
      (let ((ld (lv 'train-step! opt s-in 'action a-use 'grad-clip clip)))
        (when rs (set-field! lv 'max-rollout-steps prev-k))
        ld)))

  (method (%pool-actions a-state)
    (if (not a-state)
        (map (lambda (_) #f) strides)
        (let loop ((sts strides) (cur (ensure-state a-state 'u)) (acc '()))
          (if (null? sts)
              (reverse acc)
              (let ((al ((StateTemporalPooler (car sts) 'mode 'mean) cur)))
                (loop (cdr sts) al (cons al acc)))))))

  (method (encode-all x)
    "Bottom-up encode raw `State` `x` through all L hierarchical timescales.
Returns list of L `State` objects with progressively coarser sampling periods."
    (let loop ((lvs (levels 'submodules)) (pls (poolers 'submodules)) (cur (ensure-state x)) (outs '()))
      (if (null? lvs)
          (reverse outs)
          (let* ((lv-in ((car pls) cur))
                 (s-l   ((car lvs) 'encode lv-in))
                 (next  (if detach-between-levels? (s-l 'detach) s-l)))
            (loop (cdr lvs) (cdr pls) next (cons s-l outs))))))

  (method (loss-dict x . opts)
    "Compute multi-timescale H-JEPA loss `#dict` with `'loss` and `'level-losses`."
    (let* ((cfg    (%nn-parse-opts opts '((action . #f))))
           (a-list (self '%pool-actions (dict-ref cfg 'action #f)))
           (lvs    (levels 'submodules))
           (pls    (poolers 'submodules))
           (n      (length lvs))
           (cur    (ensure-state x))
           (dicts  '())
           (tot    #f))
      (for* (i 0 n)
        (let* ((lv    (list-ref lvs i))
               (pl    (list-ref pls i))
               (w     (list-ref level-weights i))
               (lv-in (pl cur))
               (al    (list-ref a-list i))
               (p-ad  (if (has-field? (field lv 'predictor) 'action-dim)
                          (field (field lv 'predictor) 'action-dim)
                          0))
               (a-use (if (and al (> p-ad 0)) al #f))
               (ld    (lv 'loss-dict lv-in 'action a-use))
               (s-out (dict-ref ld 'state))
               (wl    ((dict-ref ld 'loss) 'mul w)))
          (set! dicts (append dicts (list ld)))
          (set! tot   (if tot (tot 'add wl) wl))
          (set! cur   (if detach-between-levels? (s-out 'detach) s-out))))
      (let ((d (make-dict)))
        (dict-set! d 'loss         tot)
        (dict-set! d 'level-losses dicts)
        d)))

  (method (loss x . opts)
    (dict-ref (apply send self 'loss-dict x opts) 'loss))

  (method (train-step! opt x . opts)
    (let* ((cfg  (%nn-parse-opts opts '((action . #f) (grad-clip . 0.0))))
           (clip (dict-ref cfg 'grad-clip 0.0)))
      (optim-zero-grad! opt)
      (let* ((ld (self 'loss-dict x 'action (dict-ref cfg 'action #f)))
             (l  (dict-ref ld 'loss)))
        (l 'backward!)
        (when (> clip 0.0) (clip-grad-norm! (self 'parameters) clip))
        (optim-step! opt)
        ld)))

  (method (rollout-level idx x-context horizon . opts)
    "Encode `x-context` up to level `idx` and auto-regressively roll out `horizon` abstract steps."
    (let* ((embs (self 'encode-all x-context))
           (s-l  (list-ref embs idx))
           (lv   (self 'level idx)))
      (apply send lv 'rollout s-l horizon opts)))

  (method (plan-hierarchical x-ctx x-goal macro-horizon . opts)
    "Coarse-to-fine Hierarchical Planning using each level's `RolloutJEPA.infer`:
  1. Encodes `x-ctx` and `x-goal` across all levels.
  2. Plans a macro-level trajectory at the top level (`L-1`, stride `S`) over `macro-horizon` abstract steps.
  3. Plans fine-grained Level-0 actions over `fine-horizon` steps (initialized from the first planned macro-action),
     respecting any `Constraints` attached to Level 0!
Returns `#dict` with `'macro` and `'fine` inference result dicts, plus `'fine-actions` & `'macro-actions`."
    (let* ((n       (self 'num-levels))
           (top-i   (- n 1))
           (lv0     (self 'level 0))
           (lv-top  (self 'level top-i))
           (s1      (if (> n 1) (list-ref strides 1) 1))
           (tot-st  (apply * strides))
           (cfg     (%nn-parse-opts opts (list (cons 'fine-horizon s1)
                                               '(inferencer . #f)
                                               '(u-min . -1.0)
                                               '(u-max . 1.0))))
           (fh      (dict-ref cfg 'fine-horizon s1))
           (inf     (dict-ref cfg 'inferencer #f))
           (umin    (dict-ref cfg 'u-min -1.0))
           (umax    (dict-ref cfg 'u-max 1.0))
           (xc-st   (ensure-state x-ctx))
           (xg0     (ensure-state x-goal))
           ;; Ensure x-goal has at least `tot-st` steps so upper poolers produce >= 1 goal step
           (xg-st   (if (< (field xg0 'seq-len) tot-st)
                        (let ((last (xg0 'last-step)))
                          (let lp ((k (field xg0 'seq-len)) (acc xg0))
                            (if (>= k tot-st) acc (lp (+ k 1) (acc 'cat-time last)))))
                        xg0))
           (g-embs  (no-grad (self 'encode-all xg-st)))
           (g-top   ((list-ref g-embs top-i) 'last-step))
           (g-0     ((list-ref g-embs 0) 'last-step))
           ;; Stage 1: Macro-level planning at top level (operating directly on Level top-i input state)
           (c-embs  (no-grad (self 'encode-all xc-st)))
           (top-in  (if (= top-i 0)
                        xc-st
                        ((list-ref (poolers 'submodules) top-i) (list-ref c-embs (- top-i 1)))))
           (inf-opt (if inf (list 'inferencer inf) '()))
           (m-res   (apply send lv-top 'infer top-in g-top macro-horizon 'u-min umin 'u-max umax inf-opt))
           ;; Stage 2: Fine-grained planning at Level 0 (warm-started from first macro action if compatible)
           (m-u     (dict-ref m-res 'u #f))
           (u0-init (if (and m-u (= (field m-u 'batch-size) (field xc-st 'batch-size)))
                        (let* ((first-m (m-u 'step-at 0)))
                          (let lp ((k 1) (acc first-m))
                            (if (>= k fh) acc (lp (+ k 1) (acc 'cat-time first-m)))))
                        #f))
           (f-res   (apply send lv0 'infer xc-st g-0 fh 'u-min umin 'u-max umax 'u-init u0-init inf-opt))
           (out     (make-dict)))
      (dict-set! out 'macro         m-res)
      (dict-set! out 'fine          f-res)
      (dict-set! out 'macro-actions (dict-ref m-res 'action))
      (dict-set! out 'fine-actions  (dict-ref f-res 'action))
      out)))
