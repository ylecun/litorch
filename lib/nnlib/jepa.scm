;; lib/nnlib/jepa.scm — Causal Temporal JEPA (CTP-JEPA) Class Hierarchy
;;
;; Implements Causal Temporal Joint-Embedding Predictive Architectures (CTP-JEPA):
;; an auto-regressive causal predictor operating in the latent representation space
;; of an encoder, trained with non-contrastive JEPA prediction energy + collapse
;; prevention (EMA target encoder, VICReg variance/covariance, and SIGReg).
;;
;; Class Hierarchy:
;;   Module
;;   ├── JEPAEncoder                   — Base temporal encoder: [B, T, ...] -> [B, T, D]
;;   │   ├── MLPEncoder                — Vector-sequence MLP encoder ([B, T, in] -> [B, T, D])
;;   │   ├── Conv2DEncoder             — Frame-sequence 2D CNN encoder ([B, T, C, H, W] -> [B, T, D])
;;   │   └── PatchViTEncoder           — Frame-sequence Patch-ViT encoder ([B, T, C, H, W] -> [B, T, D])
;;   │
;;   ├── CausalPredictor               — Base auto-regressive causal predictor + latent rollout
;;   │   ├── CausalTransformerPredictor — Pre-LN Causal Transformer (GPT-2 / SwiGLU / RMSNorm)
;;   │   ├── CausalGRUPredictor         — Recurrent GRU causal predictor (O(1) hidden-state step)
;;   │   └── CausalConvPredictor        — Dilated causal 1D ConvNet (WaveNet-style) predictor
;;   │
;;   ├── EBM
;;   │   └── CTPJEPA                   — Causal Temporal JEPA (EMA / shared / custom target,
;;   │       │                           1-step & multi-step auto-regressive rollout loss,
;;   │       │                           VICReg/SIGReg anti-collapse, EBM sequence energy)
;;   │       ├── ActionConditionedCTPJepa — World model P(s_{<=t}, a_{<=t}) + gradient MPC & CEM planning
;;   │       └── LatentCTPJepa            — Stochastic / multimodal JEPA with latent z* inference
;;   │
;;   └── HierarchicalCTPJepa           — Multi-timescale H-JEPA stacking strided CTP-JEPA levels
;;
;; Losses & Utilities:
;;   jepa-prediction-loss, vicreg-variance-loss, vicreg-covariance-loss,
;;   vicreg-loss, sigreg-loss, ema-copy!, ema-update!, cosine-ema-momentum

;; ============================================================================
;; 1. JEPA Prediction Losses, Anti-Collapse Regularizers & EMA Helpers
;; ============================================================================

(define (jepa-prediction-loss s-pred s-target . opts)
  "Compute embedding-space prediction energy between `s-pred` and `s-target` (shape [B, T, D] or [B, D]).
Options:
  'metric    : 'l2 (default, MSE per dim), 'l1, 'smooth-l1, 'cosine (1 - cos sim)
  'reduction : 'mean (default), 'sum, 'per-sample ([B]), or 'none ([B, T] or [B])."
  (let* ((cfg    (%nn-parse-opts opts '((metric . l2) (reduction . mean))))
         (metric (dict-ref cfg 'metric 'l2))
         (red    (dict-ref cfg 'reduction 'mean))
         (nd     (s-pred 'ndim))
         (ldim   (- nd 1))
         (per-tok
           (cond
             ((eq? metric 'l1)
              (((s-pred 'sub s-target) 'abs) 'mean ldim))
             ((eq? metric 'smooth-l1)
              (let* ((d   ((s-pred 'sub s-target) 'abs))
                     (sq  ((d 'mul d) 'mul 0.5))
                     (lin (d 'sub 0.5))
                     (m   ((< d 1.0) 'to (s-pred 'dtype))))
                ((+ (* m sq) (* (- 1.0 m) lin)) 'mean ldim)))
             ((eq? metric 'cosine)
              (let* ((un (((s-pred 'mul s-pred) 'sum ldim #t) 'add 1e-8))
                     (vn (((s-target 'mul s-target) 'sum ldim #t) 'add 1e-8))
                     (u  (s-pred 'div (un 'sqrt)))
                     (v  (s-target 'div (vn 'sqrt)))
                     (cs ((u 'mul v) 'sum ldim)))
                ((cs 'neg) 'add 1.0)))
             (else ;; 'l2: mean squared error across embedding dim D
              (let ((d (s-pred 'sub s-target)))
                ((d 'mul d) 'mean ldim))))))
    (cond
      ((eq? red 'none) per-tok)
      ((eq? red 'per-sample)
       (if (>= (per-tok 'ndim) 2) (per-tok 'mean 1) per-tok))
      ((eq? red 'sum)  (per-tok 'sum))
      (else            (per-tok 'mean)))))

(define (%jepa-flatten-tokens z)
  ;; Flatten [B, T, D] (or [B, D]) -> [N, D] for batch-level covariance/variance stats
  (let ((nd (z 'ndim)))
    (if (= nd 2)
        z
        (z 'reshape (list -1 (z 'size (- nd 1)))))))

(define (vicreg-variance-loss z . rest)
  "VICReg variance hinge regularizer preventing dimensional collapse:
  mean_j max(0, gamma - sqrt(Var(z_{:,j}) + eps)).
Optional args: `[gamma=1.0] [eps=1e-4]`."
  (let* ((gamma (if (>= (length rest) 1) (car rest) 1.0))
         (eps   (if (>= (length rest) 2) (cadr rest) 1e-4))
         (zf    (%jepa-flatten-tokens z))
         (n     (zf 'size 0))
         (mu    (zf 'mean 0 #t))
         (zc    (zf 'sub mu))
         (var   (((zc 'mul zc) 'sum 0) 'div (exact->inexact (max 1 (- n 1)))))
         (std   ((var 'add eps) 'sqrt)))
    ((nn-relu ((std 'neg) 'add gamma)) 'mean)))

(define (vicreg-covariance-loss z)
  "VICReg off-diagonal covariance regularizer encouraging decorrelated embedding features:
  (1/D) * sum_{i != j} C_{ij}^2."
  (let* ((zf   (%jepa-flatten-tokens z))
         (n    (zf 'size 0))
         (d    (zf 'size 1))
         (mu   (zf 'mean 0 #t))
         (zc   (zf 'sub mu))
         (cov  (((zc 'transpose 0 1) 'matmul zc) 'div (exact->inexact (max 1 (- n 1)))))
         (eye  ((tensor-eye d 'device (z 'device)) 'to (z 'dtype)))
         (off  (cov 'mul ((eye 'neg) 'add 1.0))))
    (((off 'mul off) 'sum) 'div (exact->inexact d))))

(define (vicreg-loss z . opts)
  "Combined VICReg anti-collapse regularizer (variance + covariance).
Options: `'var-weight 1.0`, `'cov-weight 0.04`, `'gamma 1.0`."
  (let* ((cfg (if (and (pair? opts) (not (symbol? (car opts))))
                  ;; Positional fallback: (vicreg-loss z vw cw [gamma])
                  (let ((d (make-dict)))
                    (dict-set! d 'var-weight (car opts))
                    (dict-set! d 'cov-weight (if (>= (length opts) 2) (cadr opts) 0.04))
                    (dict-set! d 'gamma      (if (>= (length opts) 3) (caddr opts) 1.0))
                    d)
                  (%nn-parse-opts opts '((var-weight . 1.0) (cov-weight . 0.04) (gamma . 1.0)))))
         (vw  (dict-ref cfg 'var-weight 1.0))
         (cw  (dict-ref cfg 'cov-weight 0.04))
         (gm  (dict-ref cfg 'gamma 1.0))
         (vl  (if (> vw 0.0) ((vicreg-variance-loss z gm) 'mul vw) (tensor 0.0 'device (z 'device))))
         (cl  (if (> cw 0.0) ((vicreg-covariance-loss z) 'mul cw)  (tensor 0.0 'device (z 'device)))))
    (vl 'add cl)))

(define (sigreg-loss z . rest)
  "Sketched Isotropic Gaussian Regularizer (SIGReg / LeJEPA-style):
Projects embeddings onto `num-slices` (default 16) random unit directions and penalizes
empirical characteristic function deviation from N(0, 1) across frequencies t."
  (let* ((nslices (if (null? rest) 16 (car rest)))
         (zf      (%jepa-flatten-tokens z))
         (d       (zf 'size 1))
         (dev     (z 'device))
         (dt      (z 'dtype))
         (dirs-r  ((tensor-randn (list d nslices) 'device dev) 'to dt))
         (norms   ((((dirs-r 'mul dirs-r) 'sum 0 #t) 'add 1e-8) 'sqrt))
         (dirs    (dirs-r 'div norms))
         ;; Projected 1D samples: [N, S]
         (proj    (zf 'matmul dirs))
         ;; Evaluate empirical CF E[cos(t*u)] + i E[sin(t*u)] vs exp(-t^2/2)
         (ts      '(0.5 1.0 1.5 2.0 3.0))
         (acc     (tensor 0.0 'device dev 'dtype dt)))
    (for-each
      (lambda (tval)
        (let* ((arg   (proj 'mul tval))
               (ecos  ((arg 'cos) 'mean 0))
               (esin  ((arg 'sin) 'mean 0))
               (tgt   (exp (* -0.5 tval tval)))
               (dc    (ecos 'sub tgt))
               (err   (((dc 'mul dc) 'add (esin 'mul esin)) 'mean)))
          (set! acc (acc 'add err))))
      ts)
    (acc 'div (exact->inexact (length ts)))))

(define (ema-copy! target-mod online-mod)
  "Copy all parameter tensors from `online-mod` into `target-mod` (no-grad) and disable grad on target."
  (no-grad
    (let loop ((tp (target-mod 'parameters))
               (op (online-mod 'parameters)))
      (when (and (not (null? tp)) (not (null? op)))
        ((car tp) 'copy! ((car op) 'detach))
        (tensor-requires-grad! (car tp) #f)
        (loop (cdr tp) (cdr op)))))
  target-mod)

(define (ema-update! target-mod online-mod momentum)
  "Exponential moving average update: target <- momentum * target + (1 - momentum) * online."
  (no-grad
    (let ((one-m (- 1.0 momentum)))
      (let loop ((tp (target-mod 'parameters))
                 (op (online-mod 'parameters)))
        (when (and (not (null? tp)) (not (null? op)))
          (let ((t (car tp)) (o ((car op) 'detach)))
            (t 'copy! ((t 'mul momentum) 'add (o 'mul one-m))))
          (loop (cdr tp) (cdr op))))))
  target-mod)

(define (cosine-ema-momentum step total-steps . rest)
  "Cosine schedule ramping EMA momentum from `m-start` (default 0.99) to `m-end` (default 0.9995)."
  (let* ((m0  (if (>= (length rest) 1) (car rest) 0.99))
         (m1  (if (>= (length rest) 2) (cadr rest) 0.9995))
         (frac (min 1.0 (max 0.0 (/ (exact->inexact step) (max 1.0 (exact->inexact total-steps)))))))
    (- m1 (* 0.5 (- m1 m0) (+ 1.0 (cos (* 3.141592653589793 frac)))))))

;; ============================================================================
;; 2. Temporal Encoder Hierarchy (`JEPAEncoder` & Concrete Subclasses)
;; ============================================================================

(define-class JEPAEncoder (Module)
  "Abstract base class for temporal JEPA encoders mapping [B, T, ...] -> [B, T, D]
(and single-frame [B, ...] -> [B, D]).
Subclasses override `(encode-frame x-flat)` on flattened frames [N, ...] -> [N, D]
and declare `frame-ndim` (number of per-frame trailing dims: 1 for vectors, 3 for C,H,W images)."
  (fields (embed-dim 64)
          (frame-ndim 1))

  (method (embed-size) "Return output embedding dimensionality D." embed-dim)

  (method (encode-frame x-flat)
    "Encode a batch of single frames [N, ...] -> [N, D]; override in subclasses."
    x-flat)

  (method (forward x)
    "Encode temporal sequence [B, T, ...] -> [B, T, D], or single-step [B, ...] -> [B, D]."
    (let ((nd (x 'ndim)))
      (cond
        ((= nd (+ frame-ndim 2))
         ;; Temporal sequence: [B, T, frame-shape...] -> flatten B*T -> encode-frame -> [B, T, D]
         (let* ((B   (x 'size 0))
                (T   (x 'size 1))
                (shp (cddr (x 'shape)))
                (xf  (x 'reshape (cons (* B T) shp)))
                (ef  (self 'encode-frame xf)))
           (ef 'reshape (list B T embed-dim))))
        ((= nd (+ frame-ndim 1))
         ;; Single step: [B, frame-shape...] -> [B, D]
         (self 'encode-frame x))
        (else
         (error (format "JEPAEncoder: expected ndim ~a (single) or ~a (temporal), got shape ~a"
                        (+ frame-ndim 1) (+ frame-ndim 2) (x 'shape))))))))

(define-class MLPEncoder (JEPAEncoder)
  "Per-timestep MLP temporal encoder: [B, T, in-dim] -> [B, T, embed-dim].
Usage: (MLPEncoder in-dim embed-dim ['hidden-dim (* 2 embed-dim)] ['n-layers 2] ['norm #t] ['dropout 0.0] ['device 'cpu])"
  (fields net out-norm)

  (constructor (in-dim embd . opts)
    (let* ((cfg  (%nn-parse-opts opts (list (cons 'hidden-dim (* 2 embd))
                                            '(n-layers . 2)
                                            '(norm     . #t)
                                            '(dropout  . 0.0)
                                            '(device   . cpu))))
           (hdim (dict-ref cfg 'hidden-dim (* 2 embd)))
           (nl   (max 1 (dict-ref cfg 'n-layers 2)))
           (nrm? (dict-ref cfg 'norm #t))
           (dp   (dict-ref cfg 'dropout 0.0))
           (dev  (dict-ref cfg 'device 'cpu))
           (layers '()))
      (setq embed-dim embd frame-ndim 1 device dev)
      (if (= nl 1)
          (set! layers (list (Linear in-dim embd 'device dev)))
          (begin
            (set! layers (list (Linear in-dim hdim 'device dev) (GELU)))
            (when (> dp 0.0) (set! layers (append layers (list (Dropout dp)))))
            (let loop ((k 1))
              (when (< k (- nl 1))
                (set! layers (append layers (list (Linear hdim hdim 'device dev) (GELU))))
                (when (> dp 0.0) (set! layers (append layers (list (Dropout dp)))))
                (loop (+ k 1))))
            (set! layers (append layers (list (Linear hdim embd 'device dev))))))
      (setq net (apply Sequential layers)
            out-norm (if nrm? (LayerNorm embd 'device dev) (Identity)))))

  (method (submodules) (list net out-norm))
  (method (encode-frame x-flat) (out-norm (net x-flat))))

(define-class Conv2DEncoder (JEPAEncoder)
  "Per-frame 2D CNN temporal encoder for video / grid observations: [B, T, C, H, W] -> [B, T, embed-dim].
Usage: (Conv2DEncoder in-channels embed-dim ['channels '(32 64 128)] ['norm #t] ['device 'cpu])"
  (fields conv-net pool proj out-norm)

  (constructor (in-ch embd . opts)
    (let* ((cfg  (%nn-parse-opts opts '((channels . (32 64 128))
                                        (norm     . #t)
                                        (device   . cpu))))
           (chs  (dict-ref cfg 'channels '(32 64 128)))
           (nrm? (dict-ref cfg 'norm #t))
           (dev  (dict-ref cfg 'device 'cpu))
           (layers '())
           (prev in-ch))
      (setq embed-dim embd frame-ndim 3 device dev)
      (for-each
        (lambda (c)
          (set! layers (append layers
                               (list (Conv2d prev c 3 2 1 'device dev)
                                     (BatchNorm2d c 'device dev)
                                     (GELU))))
          (set! prev c))
        chs)
      (setq conv-net (apply Sequential layers)
            pool     (AdaptiveAvgPool2d 1)
            proj     (Linear prev embd 'device dev)
            out-norm (if nrm? (LayerNorm embd 'device dev) (Identity)))))

  (method (submodules) (list conv-net pool proj out-norm))
  (method (encode-frame x-flat)
    (let* ((h (pool (conv-net x-flat)))
           (f (h 'flatten 1)))
      (out-norm (proj f)))))

(define-class PatchViTEncoder (JEPAEncoder)
  "Per-frame Vision Transformer temporal encoder: [B, T, C, H, W] -> [B, T, embed-dim].
Patchifies each frame with a strided Conv2d, applies TransformerEncoderBlocks, and mean-pools.
Usage: (PatchViTEncoder in-ch img-size patch-size embed-dim ['n-layer 2] ['n-head 4] ['dropout 0.0] ['device 'cpu])"
  (fields patch-embed pos-emb blocks ln-f num-patches)

  (constructor (in-ch img-size patch-size embd . opts)
    (let* ((cfg    (%nn-parse-opts opts '((n-layer . 2) (n-head . 4) (dropout . 0.0) (device . cpu))))
           (nl     (dict-ref cfg 'n-layer 2))
           (nh     (dict-ref cfg 'n-head 4))
           (dp     (dict-ref cfg 'dropout 0.0))
           (dev    (dict-ref cfg 'device 'cpu))
           (grid   (// img-size patch-size))
           (np     (* grid grid)))
      (setq embed-dim embd frame-ndim 3 device dev num-patches np
            patch-embed (Conv2d in-ch embd patch-size patch-size 0 'device dev)
            pos-emb     (%nn-leaf-tensor ((tensor-randn (list 1 np embd)) 'mul 0.02) dev)
            blocks      (apply ModuleList
                               (let loop ((i 0) (acc '()))
                                 (if (>= i nl) (reverse acc)
                                     (loop (+ i 1)
                                           (cons (TransformerEncoderBlock embd nh 'n-layer nl 'dropout dp 'device dev)
                                                 acc)))))
            ln-f        (LayerNorm embd 'device dev))))

  (method (own-parameters) (list pos-emb))
  (method (move-own-parameters! dev) (setq pos-emb (%nn-leaf-tensor pos-emb dev)) self)
  (method (submodules) (list patch-embed blocks ln-f))

  (method (encode-frame x-flat)
    (let* ((p  (patch-embed x-flat))          ;; [N, D, g, g]
           (pf ((p 'flatten 2) 'transpose 1 2)) ;; [N, np, D]
           (h  (pf 'add pos-emb)))
      (let loop ((bs (blocks 'submodules)) (cur h))
        (if (null? bs)
            ((ln-f cur) 'mean 1)              ;; mean-pool patches -> [N, D]
            (loop (cdr bs) ((car bs) cur)))))))

;; ============================================================================
;; 3. Auto-Regressive Causal Predictor Hierarchy (`CausalPredictor` & Subclasses)
;; ============================================================================

(define-class CausalPredictor (Module)
  "Abstract base class for causal auto-regressive predictors in latent space.
Given context embeddings `s-seq` [B, T, D] (and optional `actions` [B, T, A] and/or
`latents` [B, T, Z]), predicts next-step embeddings `s_hat` [B, T, D] causally
(position t depends ONLY on steps <= t, predicting s_{t+1}).
Provides generic auto-regressive open-loop `(rollout s-context horizon ...)`."
  (fields (embed-dim 64)
          (action-dim 0)
          (latent-dim 0)
          (max-len 256)
          (residual? #t))

  (method (forward s-seq . rest)
    "Causal forward prediction: `(pred s-seq [actions=#f] [latents=#f]) -> [B, T, D]`."
    s-seq)

  (method (rollout s-context horizon . opts)
    "Auto-regressively roll out `horizon` future latent embeddings from `s-context` [B, T_ctx, D].
Options:
  'actions : [B, T_ctx + horizon - 1, A] or [B, horizon, A] action sequence
  'latents : [B, T_ctx + horizon - 1, Z] or [B, horizon, Z] latent sequence
  'max-ctx : maximum sliding context window (default `max-len`)
Returns [B, horizon, D] tensor of predicted future embeddings."
    (let* ((cfg     (%nn-parse-opts opts (list '(actions . #f) '(latents . #f) (cons 'max-ctx max-len))))
           (acts    (dict-ref cfg 'actions #f))
           (lats    (dict-ref cfg 'latents #f))
           (mctx    (dict-ref cfg 'max-ctx max-len))
           (t-ctx   (s-context 'size 1))
           ;; Pad context actions/latents with zeros if caller passed only future [B, horizon, ...]
           (full-a  (if (and acts (= (acts 'size 1) horizon) (> t-ctx 1))
                        (tensor-cat (list (tensor-zeros (list (acts 'size 0) (- t-ctx 1) (acts 'size 2))
                                                        'device (acts 'device) 'dtype (acts 'dtype))
                                          acts) 1)
                        acts))
           (full-z  (if (and lats (= (lats 'size 1) horizon) (> t-ctx 1))
                        (tensor-cat (list (tensor-zeros (list (lats 'size 0) (- t-ctx 1) (lats 'size 2))
                                                        'device (lats 'device) 'dtype (lats 'dtype))
                                          lats) 1)
                        lats)))
      (let loop ((h 0) (seq s-context) (preds '()))
        (if (>= h horizon)
            (tensor-cat (reverse preds) 1)
            (let* ((cur-len (seq 'size 1))
                   (start   (max 0 (- cur-len mctx)))
                   (s-win   (if (> start 0) (seq 'slice 1 start cur-len) seq))
                   (w-len   (s-win 'size 1))
                   (a-win   (if full-a
                                (let ((a-end (min (full-a 'size 1) cur-len)))
                                  (full-a 'slice 1 (max 0 (- a-end w-len)) a-end))
                                #f))
                   (z-win   (if full-z
                                (let ((z-end (min (full-z 'size 1) cur-len)))
                                  (full-z 'slice 1 (max 0 (- z-end w-len)) z-end))
                                #f))
                   (p-all   (self 'forward s-win a-win z-win))
                   (next-s  (p-all 'slice 1 (- w-len 1) w-len))) ;; [B, 1, D]
              (loop (+ h 1)
                    (tensor-cat (list seq next-s) 1)
                    (cons next-s preds))))))))

(define-class CausalTransformerPredictor (CausalPredictor)
  "Pre-LN Causal Transformer auto-regressive predictor operating on embedding sequences.
Supports optional action conditioning (`'action-dim`), latent variable conditioning (`'latent-dim`),
bottleneck `pred-dim`, residual delta prediction (`'residual? #t`), RMSNorm/LayerNorm, and SwiGLU/GELU.
Usage:
  (CausalTransformerPredictor embed-dim
    ['pred-dim embed-dim] ['n-layer 4] ['n-head 4] ['max-len 256]
    ['action-dim 0] ['latent-dim 0] ['residual? #t]
    ['norm 'layernorm] ['mlp 'gelu] ['dropout 0.0] ['device 'cpu])"
  (fields pred-dim in-proj act-proj lat-proj wpe drop blocks ln-f out-proj pos-ids)

  (constructor (embd . opts)
    (let* ((cfg (%nn-parse-opts opts (list (cons 'pred-dim embd)
                                           '(n-layer    . 4)
                                           '(n-head     . 4)
                                           '(max-len    . 256)
                                           '(action-dim . 0)
                                           '(latent-dim . 0)
                                           '(residual?  . #t)
                                           '(norm       . layernorm)
                                           '(mlp        . gelu)
                                           '(dropout    . 0.0)
                                           '(device     . cpu))))
           (pd  (dict-ref cfg 'pred-dim embd))
           (nl  (dict-ref cfg 'n-layer 4))
           (nh  (dict-ref cfg 'n-head 4))
           (ml  (dict-ref cfg 'max-len 256))
           (ad  (dict-ref cfg 'action-dim 0))
           (ld  (dict-ref cfg 'latent-dim 0))
           (rs  (dict-ref cfg 'residual? #t))
           (nk  (dict-ref cfg 'norm 'layernorm))
           (mk  (dict-ref cfg 'mlp 'gelu))
           (dp  (dict-ref cfg 'dropout 0.0))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq embed-dim embd pred-dim pd action-dim ad latent-dim ld
            max-len ml residual? rs device dev
            in-proj  (if (= embd pd) (Identity) (Linear embd pd 'device dev))
            act-proj (if (> ad 0) (Linear ad pd 'device dev) #f)
            lat-proj (if (> ld 0) (Linear ld pd 'device dev) #f)
            wpe      (Embedding ml pd 'device dev)
            drop     (Dropout dp)
            blocks   (apply ModuleList
                            (let loop ((i 0) (acc '()))
                              (if (>= i nl) (reverse acc)
                                  (loop (+ i 1)
                                        (cons (TransformerBlock pd nh 'n-layer nl 'dropout dp
                                                                'norm nk 'mlp mk 'device dev)
                                              acc)))))
            ln-f     (if (eq? nk 'rmsnorm) (RMSNorm pd 'device dev) (LayerNorm pd 'device dev))
            out-proj (Linear pd embd 'device dev)
            pos-ids  (tensor-arange ml 'dtype 'int64 'device dev))))

  (method (move-buffers! dev)
    (setq pos-ids (pos-ids 'to dev))
    self)

  (method (submodules)
    (let ((ms (list in-proj wpe drop blocks ln-f out-proj)))
      (when act-proj (set! ms (cons act-proj ms)))
      (when lat-proj (set! ms (cons lat-proj ms)))
      ms))

  (method (forward s-seq . rest)
    (let* ((acts (if (>= (length rest) 1) (car rest) #f))
           (lats (if (>= (length rest) 2) (cadr rest) #f))
           (T    (s-seq 'size 1))
           (pids (pos-ids 'slice 0 0 T))
           (h0   ((in-proj s-seq) 'add ((wpe pids) 'unsqueeze 0)))
           (h1   (if (and act-proj acts) (h0 'add (act-proj acts)) h0))
           (h2   (if (and lat-proj lats) (h1 'add (lat-proj lats)) h1))
           (h    (drop h2)))
      (let loop ((bs (blocks 'submodules)) (cur h))
        (if (null? bs)
            (let ((out (out-proj (ln-f cur))))
              (if residual? (s-seq 'add out) out))
            (loop (cdr bs) ((car bs) cur)))))))

(define-class CausalGRUPredictor (CausalPredictor)
  "Recurrent GRU auto-regressive causal predictor in embedding space.
Strictly causal O(T) recurrence with O(1) hidden-state step `(step-state s-t h-prev [a-t] [z-t])`.
Usage:
  (CausalGRUPredictor embed-dim ['hidden-dim embed-dim] ['action-dim 0] ['latent-dim 0]
                      ['residual? #t] ['device 'cpu])"
  (fields hidden-dim w-iz w-hz w-ir w-hr w-in w-hn out-proj)

  (constructor (embd . opts)
    (let* ((cfg (%nn-parse-opts opts (list (cons 'hidden-dim embd)
                                           '(action-dim . 0)
                                           '(latent-dim . 0)
                                           '(residual?  . #t)
                                           '(device     . cpu))))
           (hd  (dict-ref cfg 'hidden-dim embd))
           (ad  (dict-ref cfg 'action-dim 0))
           (ld  (dict-ref cfg 'latent-dim 0))
           (rs  (dict-ref cfg 'residual? #t))
           (dev (dict-ref cfg 'device 'cpu))
           (in-d (+ embd ad ld)))
      (setq embed-dim embd hidden-dim hd action-dim ad latent-dim ld
            residual? rs device dev
            w-iz (Linear in-d hd 'device dev)
            w-hz (Linear hd   hd 'device dev)
            w-ir (Linear in-d hd 'device dev)
            w-hr (Linear hd   hd 'device dev)
            w-in (Linear in-d hd 'device dev)
            w-hn (Linear hd   hd 'device dev)
            out-proj (Linear hd embd 'device dev))))

  (method (submodules) (list w-iz w-hz w-ir w-hr w-in w-hn out-proj))

  (method (step-state s-t h-prev . rest)
    "Advance GRU predictor by one timestep: returns `(list s-next-pred h-next)`."
    (let* ((a-t (if (>= (length rest) 1) (car rest) #f))
           (z-t (if (>= (length rest) 2) (cadr rest) #f))
           (parts (list s-t))
           (_     (begin
                    (when (and (> action-dim 0) a-t) (set! parts (append parts (list a-t))))
                    (when (and (> latent-dim 0) z-t) (set! parts (append parts (list z-t))))))
           (xt    (if (= (length parts) 1) s-t (tensor-cat parts (- (s-t 'ndim) 1))))
           (zg    (nn-sigmoid ((w-iz xt) 'add (w-hz h-prev))))
           (rg    (nn-sigmoid ((w-ir xt) 'add (w-hr h-prev))))
           (ng    (nn-tanh    ((w-in xt) 'add (w-hn (rg 'mul h-prev)))))
           (h-new ((((zg 'neg) 'add 1.0) 'mul ng) 'add (zg 'mul h-prev)))
           (delta (out-proj h-new))
           (s-out (if residual? (s-t 'add delta) delta)))
      (list s-out h-new)))

  (method (forward s-seq . rest)
    (let* ((acts (if (>= (length rest) 1) (car rest) #f))
           (lats (if (>= (length rest) 2) (cadr rest) #f))
           (B    (s-seq 'size 0))
           (T    (s-seq 'size 1))
           (h0   (tensor-zeros (list B hidden-dim) 'device (s-seq 'device) 'dtype (s-seq 'dtype))))
      (let loop ((t 0) (h h0) (outs '()))
        (if (>= t T)
            (tensor-stack (reverse outs) 1)
            (let* ((st  (s-seq 'select 1 t))
                   (at  (if acts (acts 'select 1 t) #f))
                   (zt  (if lats (lats 'select 1 t) #f))
                   (res (self 'step-state st h at zt)))
              (loop (+ t 1) (cadr res) (cons (car res) outs))))))))

(define-class CausalConvPredictor (CausalPredictor)
  "Dilated causal 1D ConvNet (WaveNet-style) auto-regressive predictor.
Strictly causal via left-only zero padding `(k - 1) * dilation`.
Usage:
  (CausalConvPredictor embed-dim ['hidden-dim embed-dim] ['kernel-size 3] ['dilations '(1 2 4)]
                       ['action-dim 0] ['latent-dim 0] ['residual? #t] ['device 'cpu])"
  (fields hidden-dim kernel-size dilations in-proj convs norms out-proj)

  (constructor (embd . opts)
    (let* ((cfg (%nn-parse-opts opts (list (cons 'hidden-dim embd)
                                           '(kernel-size . 3)
                                           '(dilations   . (1 2 4))
                                           '(action-dim  . 0)
                                           '(latent-dim  . 0)
                                           '(residual?   . #t)
                                           '(device      . cpu))))
           (hd  (dict-ref cfg 'hidden-dim embd))
           (ks  (dict-ref cfg 'kernel-size 3))
           (dls (dict-ref cfg 'dilations '(1 2 4)))
           (ad  (dict-ref cfg 'action-dim 0))
           (ld  (dict-ref cfg 'latent-dim 0))
           (rs  (dict-ref cfg 'residual? #t))
           (dev (dict-ref cfg 'device 'cpu))
           (in-d (+ embd ad ld)))
      (setq embed-dim embd hidden-dim hd kernel-size ks dilations dls
            action-dim ad latent-dim ld residual? rs device dev
            in-proj  (Linear in-d hd 'device dev)
            convs    (apply ModuleList
                            (map (lambda (_)
                                   (Conv1d hd hd ks 1 0 'device dev))
                                 dls))
            norms    (apply ModuleList
                            (map (lambda (_) (LayerNorm hd 'device dev)) dls))
            out-proj (Linear hd embd 'device dev))))

  (method (submodules) (list in-proj convs norms out-proj))

  (method (forward s-seq . rest)
    (let* ((acts  (if (>= (length rest) 1) (car rest) #f))
           (lats  (if (>= (length rest) 2) (cadr rest) #f))
           (parts (list s-seq))
           (_     (begin
                    (when (and (> action-dim 0) acts) (set! parts (append parts (list acts))))
                    (when (and (> latent-dim 0) lats) (set! parts (append parts (list lats))))))
           (x-in  (if (= (length parts) 1) s-seq (tensor-cat parts 2)))
           (h0    (in-proj x-in))) ;; [B, T, hd]
      (let loop ((cs (convs 'submodules)) (ns (norms 'submodules)) (ds dilations) (h h0))
        (if (null? cs)
            (let ((out (out-proj h)))
              (if residual? (s-seq 'add out) out))
            (let* ((dl    (car ds))
                   (pad-l (* (- kernel-size 1) dl))
                   (hn    ((car ns) h))
                   (ht    (hn 'transpose 1 2))           ;; [B, hd, T]
                   (hp    (nn-pad ht (list pad-l 0)))    ;; strictly causal left-only pad
                   (conv  (car cs))
                   (y-c   (nn-conv1d hp (field conv 'weight) (field conv 'bias) 1 0 dl 1))
                   (hc    ((nn-gelu y-c) 'transpose 1 2)))
              (loop (cdr cs) (cdr ns) (cdr ds) (h 'add hc))))))))

;; ============================================================================
;; 4. CTP-JEPA Base Class & Specialized Subclasses (inherits from `EBM`)
;; ============================================================================

(define-class CTPJEPA (EBM)
  "Causal Temporal Joint-Embedding Predictive Architecture (CTP-JEPA).
Combines a temporal `encoder` (plus an EMA, shared, or custom `target-encoder`)
with an auto-regressive causal `predictor` operating in representation space:

  s_t     = E_theta(x_t)                     (online context representations)
  s_bar_t = E_bar(x_t)   [stop-gradient]     (target representations)
  s_hat_{t+1} = P_phi(s_{<=t}, [a_{<=t}], [z_{<=t}])

Inherits from `EBM`: `(jepa 'energy x)` returns the sequence prediction energy [B]
(lower = more predictable / physically consistent trajectory).

Usage:
  (define jepa
    (CTPJEPA encoder predictor
      'target-encoder 'ema     ;; 'ema (default, requires target-encoder clone) | 'shared | <Module>
      'ema-momentum   0.99
      'metric         'l2      ;; 'l2 | 'l1 | 'smooth-l1 | 'cosine
      'rollout-steps  1        ;; 1 = parallel teacher-forced; >1 = multi-step AR rollout loss!
      'var-weight     0.0      ;; VICReg variance hinge anti-collapse weight
      'cov-weight     0.0      ;; VICReg covariance decorrelation weight
      'sigreg-weight  0.0      ;; SIGReg isotropic Gaussian regularizer weight
      'stop-grad-target? #t))

Note: When using `'target-encoder <target-enc-module>`, `target-encoder` is automatically
initialized with `ema-copy!` from `encoder` and excluded from `(parameters)` so the
optimizer trains only `encoder` + `predictor`, while `(jepa 'update-target!)` syncs EMA."
  (fields encoder
          target-encoder
          predictor
          (target-mode 'shared)     ;; 'ema | 'shared | 'frozen
          (ema-momentum 0.99)
          (metric 'l2)
          (rollout-steps 1)
          (var-weight 0.0)
          (cov-weight 0.0)
          (sigreg-weight 0.0)
          (vicreg-gamma 1.0)
          (stop-grad-target? #t))

  (constructor (enc pred . opts)
    (let* ((cfg (%nn-parse-opts opts '((target-encoder    . shared)
                                       (ema-momentum      . 0.99)
                                       (metric            . l2)
                                       (rollout-steps     . 1)
                                       (var-weight        . 0.0)
                                       (cov-weight        . 0.0)
                                       (sigreg-weight     . 0.0)
                                       (vicreg-gamma      . 1.0)
                                       (stop-grad-target? . #t))))
           (te  (dict-ref cfg 'target-encoder 'shared)))
      (setq encoder           enc
            predictor         pred
            ema-momentum      (dict-ref cfg 'ema-momentum 0.99)
            metric            (dict-ref cfg 'metric 'l2)
            rollout-steps     (max 1 (dict-ref cfg 'rollout-steps 1))
            var-weight        (dict-ref cfg 'var-weight 0.0)
            cov-weight        (dict-ref cfg 'cov-weight 0.0)
            sigreg-weight     (dict-ref cfg 'sigreg-weight 0.0)
            vicreg-gamma      (dict-ref cfg 'vicreg-gamma 1.0)
            stop-grad-target? (dict-ref cfg 'stop-grad-target? #t)
            device            (field enc 'device))
      (cond
        ((is-a? te Module)
         ;; Separate EMA target encoder: copy online weights & freeze grad
         (setq target-encoder te target-mode 'ema)
         (ema-copy! target-encoder encoder))
        ((eq? te 'shared)
         (setq target-encoder enc target-mode 'shared))
        ((eq? te 'frozen)
         (setq target-encoder enc target-mode 'frozen))
        (else
         (error "CTPJEPA: 'target-encoder must be 'shared or a Module instance (for EMA), got" te)))))

  (method (submodules)
    ;; Exclude EMA target-encoder from trainable parameters!
    (list encoder predictor))

  (method (move-buffers! dev)
    (when (and target-encoder (not (eq? target-encoder encoder)))
      (target-encoder 'to! dev))
    self)

  (method (update-target! . rest)
    "Update EMA target encoder weights: target <- m * target + (1 - m) * encoder.
Optional `[momentum=ema-momentum]`. No-op when `target-mode` is 'shared."
    (when (and (eq? target-mode 'ema) target-encoder (not (eq? target-encoder encoder)))
      (let ((m (if (null? rest) ema-momentum (car rest))))
        (ema-update! target-encoder encoder m)))
    self)

  (method (encode x)
    "Encode observation sequence `x` [B, T, ...] -> [B, T, D] with online encoder."
    (encoder x))

  (method (encode-target x)
    "Encode observation sequence `x` [B, T, ...] -> [B, T, D] with target encoder (stop-grad if enabled)."
    (if stop-grad-target?
        (no-grad ((target-encoder x) 'detach))
        (target-encoder x)))

  (method (predict s-seq . rest)
    "Run causal auto-regressive predictor on embeddings `s-seq` [B, T, D] with optional `[actions] [latents]`."
    (apply predictor s-seq rest))

  (method (rollout x-context horizon . opts)
    "Encode `x-context` [B, T_ctx, ...] and roll out `horizon` future embeddings [B, horizon, D] auto-regressively."
    (let ((s-ctx (self 'encode x-context)))
      (apply send predictor 'rollout s-ctx horizon opts)))

  (method (%compute-pred-energy s-online s-target acts lats reduction)
    ;; Compute 1-step or k-step auto-regressive causal prediction loss over [B, T, D]
    (let* ((T (s-online 'size 1))
           (K (min rollout-steps (max 1 (- T 1)))))
      (if (= K 1)
          ;; Fast parallel causal 1-step teacher-forced prediction: s_{0:T-1} -> s_{1:T}
          (let* ((s-in  (s-online 'slice 1 0 (- T 1)))
                 (s-tgt (s-target 'slice 1 1 T))
                 (a-in  (if acts (acts 'slice 1 0 (- T 1)) #f))
                 (z-in  (if lats (lats 'slice 1 0 (- T 1)) #f))
                 (s-hat (predictor s-in a-in z-in)))
            (jepa-prediction-loss s-hat s-tgt 'metric metric 'reduction reduction))
          ;; Multi-step auto-regressive rollout loss across steps k = 1..K:
          ;; Step 1: P(s_{0:T-1}) -> s_hat^{(1)}_{1:T}
          ;; Step k: feed predicted s_hat^{(k-1)} auto-regressively to predict t+k!
          (let* ((s-in0  (s-online 'slice 1 0 (- T 1)))
                 (a-in0  (if acts (acts 'slice 1 0 (- T 1)) #f))
                 (z-in0  (if lats (lats 'slice 1 0 (- T 1)) #f))
                 (p1     (predictor s-in0 a-in0 z-in0))
                 (e1     (jepa-prediction-loss p1 (s-target 'slice 1 1 T) 'metric metric 'reduction reduction)))
            (let loop ((k 2) (prev-pred p1) (acc e1))
              (if (> k K)
                  (acc 'div (exact->inexact K))
                  (let* ((len-k (- T k))
                         (s-k   (prev-pred 'slice 1 0 len-k))
                         (a-k   (if acts (acts 'slice 1 (- k 1) (+ (- k 1) len-k)) #f))
                         (z-k   (if lats (lats 'slice 1 (- k 1) (+ (- k 1) len-k)) #f))
                         (pk    (predictor s-k a-k z-k))
                         (tk    (s-target 'slice 1 k T))
                         (ek    (jepa-prediction-loss pk tk 'metric metric 'reduction reduction)))
                    (loop (+ k 1) pk (acc 'add ek)))))))))

  (method (energy x . rest)
    "Compute per-sequence JEPA energy F(x) [B] (lower = more predictable temporal sequence).
Optional args: `[actions=#f] [latents=#f]`."
    (let* ((acts  (if (>= (length rest) 1) (car rest) #f))
           (lats  (if (>= (length rest) 2) (cadr rest) #f))
           (s-on  (self 'encode x))
           (s-tgt (self 'encode-target x)))
      (self '%compute-pred-energy s-on s-tgt acts lats 'per-sample)))

  (method (loss-dict x . opts)
    "Compute full CTP-JEPA training objective and return a `#dict` with keys:
`loss`, `pred-loss`, `var-loss`, `cov-loss`, `sigreg-loss`.
Options: `'actions #f`, `'latents #f`."
    (let* ((cfg   (%nn-parse-opts opts '((actions . #f) (latents . #f))))
           (acts  (dict-ref cfg 'actions #f))
           (lats  (dict-ref cfg 'latents #f))
           (s-on  (self 'encode x))
           (s-tgt (self 'encode-target x))
           (ploss (self '%compute-pred-energy s-on s-tgt acts lats 'mean))
           (dev   (s-on 'device))
           (vloss (if (> var-weight 0.0) (vicreg-variance-loss s-on vicreg-gamma) (tensor 0.0 'device dev)))
           (closs (if (> cov-weight 0.0) (vicreg-covariance-loss s-on)            (tensor 0.0 'device dev)))
           (sloss (if (> sigreg-weight 0.0) (sigreg-loss s-on)                    (tensor 0.0 'device dev)))
           (tot   ploss)
           (d     (make-dict)))
      (when (> var-weight 0.0)    (set! tot (tot 'add (vloss 'mul var-weight))))
      (when (> cov-weight 0.0)    (set! tot (tot 'add (closs 'mul cov-weight))))
      (when (> sigreg-weight 0.0) (set! tot (tot 'add (sloss 'mul sigreg-weight))))
      (dict-set! d 'loss        tot)
      (dict-set! d 'pred-loss   ploss)
      (dict-set! d 'var-loss    vloss)
      (dict-set! d 'cov-loss    closs)
      (dict-set! d 'sigreg-loss sloss)
      d))

  (method (loss x . opts)
    "Compute scalar CTP-JEPA training loss (compatible with `Trainer` and `optim-adam`)."
    (dict-ref (apply send self 'loss-dict x opts) 'loss))

  (method (train-step! opt x . opts)
    "Perform one complete CTP-JEPA optimization step: zero-grad, forward loss, backward,
optional `'grad-clip`, optimizer step, and EMA target encoder update.
Returns the loss `#dict`."
    (let* ((cfg  (%nn-parse-opts opts '((actions . #f) (latents . #f) (grad-clip . 0.0) (ema-momentum . #f))))
           (acts (dict-ref cfg 'actions #f))
           (lats (dict-ref cfg 'latents #f))
           (clip (dict-ref cfg 'grad-clip 0.0))
           (em   (dict-ref cfg 'ema-momentum #f)))
      (optim-zero-grad! opt)
      (let* ((ld (self 'loss-dict x 'actions acts 'latents lats))
             (l  (dict-ref ld 'loss)))
        (l 'backward!)
        (when (> clip 0.0) (clip-grad-norm! (self 'parameters) clip))
        (optim-step! opt)
        (if em (self 'update-target! em) (self 'update-target!))
        ld))))

;; ============================================================================
;; 5. Action-Conditioned CTP-JEPA World Model (with MPC & CEM Planning)
;; ============================================================================

(define-class ActionConditionedCTPJepa (CTPJEPA)
  "Action-Conditioned Causal Temporal JEPA World Model:
  s_hat_{t+1} = P(s_{<=t}, a_{<=t})

Adds latent-space Model Predictive Control (MPC) planners:
  - `(wm 'plan x-ctx x-goal horizon ['steps 40] ['lr 0.1] ['a-min -1] ['a-max 1] ['action-reg 0.01])`
    Optimizes action sequence a_{0:H-1}* via gradient descent through the world model!
  - `(wm 'plan-cem x-ctx x-goal horizon ['n-samples 64] ['n-elites 8] ['iters 6] ...)`
    Derivative-free Cross-Entropy Method (CEM) sampling planner in latent space!"
  (fields action-dim)

  (constructor (enc pred act-dim . opts)
    (apply super 'init enc pred opts)
    (setq action-dim act-dim))

  (method (plan x-ctx x-goal horizon . opts)
    "Gradient-based latent MPC planning: find action sequence `a*` [B, horizon, action-dim]
minimizing D(rollout(E(x_ctx), a*)_H, E_target(x_goal)) + action-reg * ||a||^2.
Returns `#dict` with `'actions`, `'energy`, and `'traj`."
    (let* ((cfg    (%nn-parse-opts opts '((steps . 40) (lr . 0.1) (a-min . -1.0) (a-max . 1.0)
                                          (action-reg . 0.005) (init-std . 0.1))))
           (nsteps (dict-ref cfg 'steps 40))
           (lr     (dict-ref cfg 'lr 0.1))
           (amin   (dict-ref cfg 'a-min -1.0))
           (amax   (dict-ref cfg 'a-max 1.0))
           (areg   (dict-ref cfg 'action-reg 0.005))
           (istd   (dict-ref cfg 'init-std 0.1))
           (B      (x-ctx 'size 0))
           (dev    (x-ctx 'device))
           (s-ctx  (no-grad ((self 'encode x-ctx) 'detach)))
           (s-goal (no-grad (let ((sg (self 'encode-target x-goal)))
                              ;; Accept [B, D] or [B, 1, D] or [B, T, D] (takes last step)
                              (if (= (sg 'ndim) 3)
                                  ((sg 'select 1 (- (sg 'size 1) 1)) 'detach)
                                  (sg 'detach)))))
           (a0     ((tensor-randn (list B horizon action-dim) 'device dev) 'mul istd))
           (a-opt  (tensor-requires-grad! ((a0 'clamp amin amax) 'detach) #t)))
      (enable-grad
        (let loop ((it 0) (a a-opt))
          (if (>= it nsteps)
              (let* ((af   (a 'detach))
                     (traj (no-grad (predictor 'rollout s-ctx horizon 'actions af)))
                     (end  (traj 'select 1 (- horizon 1)))
                     (en   (no-grad (jepa-prediction-loss end s-goal 'metric metric 'reduction 'per-sample)))
                     (d    (make-dict)))
                (dict-set! d 'actions af)
                (dict-set! d 'energy  en)
                (dict-set! d 'traj    traj)
                d)
              (let* ((traj (predictor 'rollout s-ctx horizon 'actions a))
                     (end  (traj 'select 1 (- horizon 1)))
                     (cost (jepa-prediction-loss end s-goal 'metric metric 'reduction 'sum))
                     (reg  (if (> areg 0.0) (((a 'mul a) 'sum) 'mul areg) (tensor 0.0 'device dev)))
                     (tot  (cost 'add reg))
                     (ga   (car (autograd-grad tot (list a))))
                     (an   (((a 'sub (ga 'mul lr)) 'clamp amin amax) 'detach)))
                (loop (+ it 1) (tensor-requires-grad! an #t))))))))

  (method (plan-cem x-ctx x-goal horizon . opts)
    "Cross-Entropy Method (CEM) derivative-free MPC planner in JEPA latent space.
Currently operates on a single environment state `x-ctx` [1, T_ctx, ...] and `x-goal` [1, ...].
Returns `#dict` with `'actions` [1, horizon, action-dim] and `'energy`."
    (let* ((cfg    (%nn-parse-opts opts '((n-samples . 64) (n-elites . 8) (iters . 6)
                                          (a-min . -1.0) (a-max . 1.0) (init-std . 0.6))))
           (nsamp  (dict-ref cfg 'n-samples 64))
           (nelite (min nsamp (max 1 (dict-ref cfg 'n-elites 8))))
           (iters  (dict-ref cfg 'iters 6))
           (amin   (dict-ref cfg 'a-min -1.0))
           (amax   (dict-ref cfg 'a-max 1.0))
           (istd   (dict-ref cfg 'init-std 0.6))
           (dev    (x-ctx 'device))
           (s-ctx  (no-grad ((self 'encode x-ctx) 'detach)))
           (s-exp  (s-ctx 'expand (list nsamp (s-ctx 'size 1) (s-ctx 'size 2))))
           (s-goal (no-grad (let ((sg (self 'encode-target x-goal)))
                              (let ((g1 (if (= (sg 'ndim) 3) (sg 'select 1 (- (sg 'size 1) 1)) sg)))
                                ((g1 'expand (list nsamp (g1 'size 1))) 'detach))))))
      (no-grad
        (let loop ((it 0)
                   (mu  (tensor-zeros (list horizon action-dim) 'device dev))
                   (std (tensor-full  (list horizon action-dim) istd 'device dev)))
          (let* ((eps   (tensor-randn (list nsamp horizon action-dim) 'device dev))
                 (acts  (((eps 'mul (std 'unsqueeze 0)) 'add (mu 'unsqueeze 0)) 'clamp amin amax))
                 (traj  (predictor 'rollout s-exp horizon 'actions acts))
                 (end   (traj 'select 1 (- horizon 1)))
                 (costs (jepa-prediction-loss end s-goal 'metric metric 'reduction 'per-sample))
                 ;; Pick lowest-cost `nelite` action sequences via native PyTorch topk
                 (tk     (tensor-topk costs nelite 0 #f))
                 (best-v (car tk))
                 (best-i (cadr tk))
                 (elites (tensor-stack
                           (let lp ((k 0) (acc '()))
                             (if (>= k nelite) (reverse acc)
                                 (lp (+ k 1) (cons (acts 'select 0 ((best-i 'select 0 k) 'item)) acc))))
                           0))
                 (new-mu (elites 'mean 0))
                 (diff   (elites 'sub (new-mu 'unsqueeze 0)))
                 (new-sd ((((diff 'mul diff) 'mean 0) 'add 1e-4) 'sqrt)))
            (if (>= (+ it 1) iters)
                (let ((d (make-dict)))
                  (dict-set! d 'actions (new-mu 'unsqueeze 0))
                  (dict-set! d 'energy  ((best-v 'select 0 0) 'item))
                  d)
                (loop (+ it 1) new-mu new-sd))))))))

;; ============================================================================
;; 6. Latent-Variable CTP-JEPA (Stochastic / Multimodal Futures)
;; ============================================================================

(define-class LatentCTPJepa (CTPJEPA)
  "Latent-Variable Causal Temporal JEPA:
  F(x) = min_{z} [ sum_t D(P(s_{<=t}, z_{<=t}), s_bar_{t+1}) + z-reg * ||z||^2 ]

Handles stochastic / multimodal futures by inferring a per-step latent variable
z_t in R^{latent-dim} that minimizes prediction energy before updating model weights."
  (fields latent-dim
          (z-steps 12)
          (z-lr 0.15)
          (z-reg 0.01)
          (z-init-std 0.05))

  (constructor (enc pred lat-dim . opts)
    (let* ((z-keys '(z-steps z-lr z-reg z-init-std))
           (jepa-opts '())
           (z-opts '()))
      (let loop ((xs opts))
        (when (not (null? xs))
          (let ((k (car xs)) (v (cadr xs)))
            (if (memq k z-keys)
                (set! z-opts (append z-opts (list k v)))
                (set! jepa-opts (append jepa-opts (list k v)))))
          (loop (cddr xs))))
      (apply super 'init enc pred jepa-opts)
      (let ((zcfg (%nn-parse-opts z-opts '((z-steps . 12) (z-lr . 0.15) (z-reg . 0.01) (z-init-std . 0.05)))))
        (setq latent-dim lat-dim
              z-steps    (dict-ref zcfg 'z-steps 12)
              z-lr       (dict-ref zcfg 'z-lr 0.15)
              z-reg      (dict-ref zcfg 'z-reg 0.01)
              z-init-std (dict-ref zcfg 'z-init-std 0.05)))))

  (method (infer-latents x . opts)
    "Infer optimal latent sequence `z*` [B, T, latent-dim] minimizing sequence prediction energy."
    (let* ((cfg    (%nn-parse-opts opts (list '(actions . #f) (cons 'steps z-steps) (cons 'lr z-lr))))
           (acts   (dict-ref cfg 'actions #f))
           (nsteps (dict-ref cfg 'steps z-steps))
           (lr     (dict-ref cfg 'lr z-lr))
           (B      (x 'size 0))
           (T      (x 'size 1))
           (dev    (x 'device))
           (s-on   (no-grad ((self 'encode x) 'detach)))
           (s-tgt  (no-grad ((self 'encode-target x) 'detach)))
           (z0     ((tensor-randn (list B T latent-dim) 'device dev) 'mul z-init-std)))
      (enable-grad
        (let loop ((it 0) (z (tensor-requires-grad! (z0 'detach) #t)))
          (if (>= it nsteps)
              (z 'detach)
              (let* ((pe   (self '%compute-pred-energy s-on s-tgt acts z 'sum))
                     (reg  (if (> z-reg 0.0) (((z 'mul z) 'sum) 'mul z-reg) (tensor 0.0 'device dev)))
                     (tot  (pe 'add reg))
                     (gz   (car (autograd-grad tot (list z))))
                     (zn   ((z 'sub (gz 'mul lr)) 'detach)))
                (loop (+ it 1) (tensor-requires-grad! zn #t))))))))

  (method (loss-dict x . opts)
    "Infer `z*` via inner-loop energy minimization, then evaluate outer-loop CTP-JEPA loss at `z*`."
    (let* ((cfg  (%nn-parse-opts opts '((actions . #f) (latents . #f))))
           (acts (dict-ref cfg 'actions #f))
           (lats (or (dict-ref cfg 'latents #f) (self 'infer-latents x 'actions acts)))
           (ld   (super 'loss-dict x 'actions acts 'latents lats)))
      (dict-set! ld 'latents lats)
      ld)))

;; ============================================================================
;; 7. Hierarchical CTP-JEPA (Multi-Timescale H-JEPA)
;; ============================================================================

(define-class HierarchicalCTPJepa (Module)
  "Multi-timescale Hierarchical CTP-JEPA (H-JEPA) stacking `L` CTP-JEPA levels with temporal striding.
Level 0 encodes raw observations x_{0:T} at stride 1;
Level l encodes temporally strided embeddings from Level l-1 (every `stride_l` steps),
enabling fast fine-grained dynamics at low levels and long-horizon abstract dynamics at high levels!

Usage:
  (define hjepa (HierarchicalCTPJepa (list jepa-fast jepa-slow) '(1 4)
                                     'level-weights '(1.0 1.0)
                                     'detach-between-levels? #t))"
  (fields levels strides level-weights (detach-between-levels? #t))

  (constructor (level-list stride-list . opts)
    (let* ((n   (length level-list))
           (def-w (let lp ((k 0) (acc '())) (if (>= k n) acc (lp (+ k 1) (cons 1.0 acc)))))
           (cfg (%nn-parse-opts opts (list (cons 'level-weights def-w)
                                           '(detach-between-levels? . #t)))))
      (setq levels                (apply ModuleList level-list)
            strides               stride-list
            level-weights         (dict-ref cfg 'level-weights def-w)
            detach-between-levels? (dict-ref cfg 'detach-between-levels? #t)
            device                (field (car level-list) 'device))))

  (method (submodules) (list levels))
  (method (num-levels) (length (levels 'submodules)))
  (method (level idx)  (list-ref (levels 'submodules) idx))

  (method (update-target! . rest)
    "Update EMA target encoders across all levels in the hierarchy."
    (for-each (lambda (lv) (apply send lv 'update-target! rest)) (levels 'submodules))
    self)

  (method (%subsample-time seq stride)
    (if (<= stride 1)
        seq
        (let* ((T   (seq 'size 1))
               (idx (tensor-arange 0 T stride 'dtype 'int64 'device (seq 'device))))
          (tensor-stack
            (let lp ((k 0) (acc '()))
              (if (>= k (idx 'size 0)) (reverse acc)
                  (lp (+ k 1) (cons (seq 'select 1 ((idx 'select 0 k) 'item)) acc))))
            1))))

  (method (encode-all x)
    "Encode raw sequence `x` through all hierarchical levels; returns list of `[B, T_l, D_l]` tensors."
    (let loop ((lvs (levels 'submodules)) (sts strides) (cur x) (outs '()))
      (if (null? lvs)
          (reverse outs)
          (let* ((lv-in (self '%subsample-time cur (car sts)))
                 (s-l   ((car lvs) 'encode lv-in))
                 (next  (if detach-between-levels? (s-l 'detach) s-l)))
            (loop (cdr lvs) (cdr sts) next (cons s-l outs))))))

  (method (loss x)
    "Compute weighted sum of CTP-JEPA losses across all hierarchical timescales."
    (let loop ((lvs (levels 'submodules)) (sts strides) (ws level-weights) (cur x) (tot #f))
      (if (null? lvs)
          tot
          (let* ((lv-in (self '%subsample-time cur (car sts)))
                 (lv-l  (((car lvs) 'loss lv-in) 'mul (car ws)))
                 (s-out ((car lvs) 'encode lv-in))
                 (next  (if detach-between-levels? (s-out 'detach) s-out)))
            (loop (cdr lvs) (cdr sts) (cdr ws) next
                  (if tot (tot 'add lv-l) lv-l))))))

  (method (rollout-level idx x-context horizon . opts)
    "Encode `x-context` up to level `idx` and auto-regressively roll out `horizon` abstract steps at that timescale."
    (let* ((embs (self 'encode-all x-context))
           (s-l  (list-ref embs idx))
           (lv   (self 'level idx)))
      (apply send (field lv 'predictor) 'rollout s-l horizon opts))))
