;; ============================================================================
;; packages/jepa/modules.scm — State-Aware Encoders, Predictors & Decoders
;; ============================================================================
;;
;; Encoders and predictors consume and produce multi-modal `State` objects
;; (`[B, T, C, H, W]` per modality) and expose their spatiotemporal geometry:
;;
;;   StateEncoder (< Module):
;;     Fields: `temporal-stride`, `spatial-stride`, `min-window`, `max-window`
;;     - `IdentityStateEncoder`    : Pass-through / empty encoder
;;     - `MLPStateEncoder`         : Per-timestep (or per-spatial-token) MLP encoder on a modality
;;     - `ConvStateEncoder`        : Spatiotemporal strided Conv2d/Conv1d encoder on `[B, T, C, H, W]`
;;     - `MultiModalStateEncoder`  : Per-modality encoder map + optional fusion into joint latent State
;;
;;   StatePredictor (< Module):
;;     Fields: `min-context` (b >= 1), `max-context`, `strictly-causal?`
;;     - `MLPStatePredictor`               : General cross-space or same-space 1-step predictor (s, u) -> sp
;;     - `GatedResidualStatePredictor`     : Slow-SVReg LayerScale gated residual predictor (arXiv:2611.35007 Eq. 3)
;;     - `CausalTransformerStatePredictor` : Strictly causal GPT-style Transformer on State sequences
;;     - `CausalGRUStatePredictor`         : Strictly causal recurrent GRU predictor on State sequences
;;     - `CausalConvStatePredictor`        : Strictly causal dilated 1D ConvNet predictor on State sequences
;;
;;   StateDecoder (< Module):
;;     - `IdentityStateDecoder`, `MLPStateDecoder` (optional action decoder `u* -> a*`)

;; ==================== 0. Low-Level Causal Sequence Predictor Backbones ====================

(define-class %CausalBackbone (Module)
  (fields (embed-dim 64) (action-dim 0) (latent-dim 0) (max-len 256) (residual? #t))
  (method (forward s-seq . rest) s-seq))

(define-class %CausalTransformerCore (%CausalBackbone)
  (fields pred-dim in-proj act-proj lat-proj wpe drop blocks ln-f out-proj pos-ids)
  (constructor (embd . opts)
    (let* ((cfg (%nn-parse-opts opts (list (cons 'pred-dim embd)
                                           '(n-layer . 4) '(n-head . 4) '(max-len . 256)
                                           '(action-dim . 0) '(latent-dim . 0) '(residual? . #t)
                                           '(norm . layernorm) '(mlp . gelu) '(dropout . 0.0)
                                           '(device . cpu))))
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
  (method (move-buffers! dev) (setq pos-ids (pos-ids 'to dev)) self)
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

(define-class %CausalGRUCore (%CausalBackbone)
  (fields hidden-dim w-iz w-hz w-ir w-hr w-in w-hn out-proj)
  (constructor (embd . opts)
    (let* ((cfg (%nn-parse-opts opts (list (cons 'hidden-dim embd)
                                           '(action-dim . 0) '(latent-dim . 0)
                                           '(residual? . #t) '(device . cpu))))
           (hd  (dict-ref cfg 'hidden-dim embd))
           (ad  (dict-ref cfg 'action-dim 0))
           (ld  (dict-ref cfg 'latent-dim 0))
           (rs  (dict-ref cfg 'residual? #t))
           (dev (dict-ref cfg 'device 'cpu))
           (in-d (+ embd ad ld)))
      (setq embed-dim embd hidden-dim hd action-dim ad latent-dim ld residual? rs device dev
            w-iz (Linear in-d hd 'device dev) w-hz (Linear hd hd 'device dev)
            w-ir (Linear in-d hd 'device dev) w-hr (Linear hd hd 'device dev)
            w-in (Linear in-d hd 'device dev) w-hn (Linear hd hd 'device dev)
            out-proj (Linear hd embd 'device dev))))
  (method (submodules) (list w-iz w-hz w-ir w-hr w-in w-hn out-proj))
  (method (step-state s-t h-prev . rest)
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

(define-class %CausalConvCore (%CausalBackbone)
  (fields hidden-dim kernel-size dilations in-proj convs norms out-proj)
  (constructor (embd . opts)
    (let* ((cfg (%nn-parse-opts opts (list (cons 'hidden-dim embd)
                                           '(kernel-size . 3) '(dilations . (1 2 4))
                                           '(action-dim . 0) '(latent-dim . 0)
                                           '(residual? . #t) '(device . cpu))))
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
            convs    (apply ModuleList (map (lambda (_) (Conv1d hd hd ks 1 0 'device dev)) dls))
            norms    (apply ModuleList (map (lambda (_) (LayerNorm hd 'device dev)) dls))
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
           (h0    (in-proj x-in)))
      (let loop ((cs (convs 'submodules)) (ns (norms 'submodules)) (ds dilations) (h h0))
        (if (null? cs)
            (let ((out (out-proj h)))
              (if residual? (s-seq 'add out) out))
            (let* ((dl    (car ds))
                   (pad-l (* (- kernel-size 1) dl))
                   (hn    ((car ns) h))
                   (ht    (hn 'transpose 1 2))
                   (hp    (nn-pad ht (list pad-l 0)))
                   (conv  (car cs))
                   (y-c   (nn-conv1d hp (field conv 'weight) (field conv 'bias) 1 0 dl 1))
                   (hc    ((nn-gelu y-c) 'transpose 1 2)))
              (loop (cdr cs) (cdr ns) (cdr ds) (h 'add hc))))))))

(define-class %GatedResidualCore (%CausalBackbone)
  (fields backbone gate gate-init)
  (constructor (embd . opts)
    (let* ((cfg (%nn-parse-opts opts '((backbone . mlp) (gate-init . 0.1) (hidden-dim . 128)
                                       (n-layers . 2) (n-layer . 2) (n-head . 4)
                                       (action-dim . 0) (latent-dim . 0) (max-len . 256)
                                       (device . cpu))))
           (bk  (dict-ref cfg 'backbone 'mlp))
           (gi  (dict-ref cfg 'gate-init 0.1))
           (hd  (dict-ref cfg 'hidden-dim 128))
           (nls (dict-ref cfg 'n-layers 2))
           (nl  (dict-ref cfg 'n-layer 2))
           (nh  (dict-ref cfg 'n-head 4))
           (ad  (dict-ref cfg 'action-dim 0))
           (ld  (dict-ref cfg 'latent-dim 0))
           (ml  (dict-ref cfg 'max-len 256))
           (dev (dict-ref cfg 'device 'cpu))
           (in-d (+ embd ad ld))
           (net (cond
                  ((is-a? bk Module) bk)
                  ((eq? bk 'transformer)
                   (%CausalTransformerCore embd 'pred-dim hd 'n-layer nl 'n-head nh
                                           'max-len ml 'action-dim ad 'latent-dim ld
                                           'residual? #f 'device dev))
                  ((eq? bk 'gru)
                   (%CausalGRUCore embd 'hidden-dim hd 'action-dim ad 'latent-dim ld
                                   'residual? #f 'device dev))
                  ((eq? bk 'conv)
                   (%CausalConvCore embd 'hidden-dim hd 'action-dim ad 'latent-dim ld
                                    'residual? #f 'device dev))
                  (else
                   (let ((layers '()) (prev in-d))
                     (for* (i 0 nls)
                       (set! layers (append layers (list (Linear prev hd 'device dev) (GELU))))
                       (set! prev hd))
                     (set! layers (append layers (list (Linear prev embd 'device dev))))
                     (apply Sequential layers))))))
      (setq embed-dim embd action-dim ad latent-dim ld max-len ml residual? #t device dev
            backbone net gate-init gi
            gate (%nn-leaf-tensor (tensor-full (list embd) gi) dev))))
  (method (own-parameters) (list gate))
  (method (move-own-parameters! dev) (setq gate (%nn-leaf-tensor gate dev)) self)
  (method (submodules) (list backbone))
  (method (forward s-seq . rest)
    (let* ((acts  (if (>= (length rest) 1) (car rest) #f))
           (lats  (if (>= (length rest) 2) (cadr rest) #f))
           (delta (if (is-a? backbone %CausalBackbone)
                      (backbone s-seq acts lats)
                      (let ((parts (list s-seq)))
                        (when (and (> action-dim 0) acts) (set! parts (append parts (list acts))))
                        (when (and (> latent-dim 0) lats) (set! parts (append parts (list lats))))
                        (let ((x-in (if (= (length parts) 1)
                                        s-seq
                                        (tensor-cat parts (- (s-seq 'ndim) 1)))))
                          (backbone x-in))))))
      (s-seq 'add (delta 'mul gate)))))

;; ==================== 1. StateEncoder Base & Subclasses ====================

(define-class StateEncoder (Module)
  "Abstract base class for multi-modal JEPA encoders consuming a `State` and producing a `State`.
Explicitly exposes temporal/spatial strides and minimum/maximum temporal input window sizes so
`JEPAbase` and `CTPJEPA` know exact sequence window requirements."
  (fields (temporal-stride 1)
          (spatial-stride  1)
          (min-window      1)
          (max-window      #f))  ;; #f = unbounded sequence length

  (method (output-period in-period)
    (* in-period temporal-stride))

  (method (validate-window x-state)
    (let ((T (field x-state 'seq-len)))
      (when (< T min-window)
        (error (format "StateEncoder: input sequence length ~a < min-window ~a" T min-window)))
      (when (and max-window (> T max-window))
        (error (format "StateEncoder: input sequence length ~a > max-window ~a" T max-window)))))

  (method (forward x-state)
    (error "StateEncoder.forward: subclass must implement")))

(define-class IdentityStateEncoder (StateEncoder)
  "Empty / pass-through `StateEncoder` (returns input `State` unchanged, optionally renaming modality)."
  (fields (in-modality #f) (out-modality #f))
  (constructor opts
    (let ((cfg (%nn-parse-opts opts '((in-modality . #f) (out-modality . #f)))))
      (setq in-modality  (dict-ref cfg 'in-modality #f)
            out-modality (dict-ref cfg 'out-modality #f))))
  (method (forward x)
    (let ((s (ensure-state x)))
      (if (and in-modality out-modality)
          (State out-modality (s 'get in-modality) 'period (field s 'period))
          s))))

(define-class MLPStateEncoder (StateEncoder)
  "MLP `StateEncoder` mapping `[B, T, C_in, H, W]` -> `[B, T', C_out, H', W']`.
When `'preserve-spatial? #t`, applies the MLP channel-wise at every `(h, w)` position
(preserving `[H, W]`); otherwise flattens `(C_in, H, W)` -> `[B, T', C_out, 1, 1]`.
Supports optional temporal subsampling (`'temporal-stride`).
Usage:
  (MLPStateEncoder in-dim out-dim ['in-modality 'x] ['out-modality 's]
                   ['hidden-dim 64] ['n-layers 2] ['norm? #f]
                   ['preserve-spatial? #f] ['temporal-stride 1] ['device 'cpu])"
  (fields in-modality out-modality in-dim out-dim preserve-spatial? net out-norm)

  (constructor (idim odim . opts)
    (let* ((cfg (%nn-parse-opts opts '((in-modality       . x)
                                       (out-modality      . s)
                                       (hidden-dim        . 64)
                                       (n-layers          . 2)
                                       (norm?             . #f)
                                       (preserve-spatial? . #f)
                                       (temporal-stride   . 1)
                                       (min-window        . 1)
                                       (max-window        . #f)
                                       (device            . cpu))))
           (hd  (dict-ref cfg 'hidden-dim 64))
           (nl  (dict-ref cfg 'n-layers 2))
           (nm  (dict-ref cfg 'norm? #f))
           (dev (dict-ref cfg 'device 'cpu))
           (ts  (max 1 (dict-ref cfg 'temporal-stride 1)))
           (layers '())
           (prev idim))
      (for* (i 0 nl)
        (set! layers (append layers (list (Linear prev hd 'device dev) (GELU))))
        (set! prev hd))
      (set! layers (append layers (list (Linear prev odim 'device dev))))
      (setq in-modality       (dict-ref cfg 'in-modality 'x)
            out-modality      (dict-ref cfg 'out-modality 's)
            in-dim            idim
            out-dim           odim
            preserve-spatial? (dict-ref cfg 'preserve-spatial? #f)
            temporal-stride   ts
            spatial-stride    1
            min-window        (max ts (dict-ref cfg 'min-window 1))
            max-window        (dict-ref cfg 'max-window #f)
            device            dev
            net               (apply Sequential layers)
            out-norm          (if nm (LayerNorm odim 'device dev) (Identity)))))

  (method (submodules) (list net out-norm))

  (method (forward x)
    (let* ((st  (ensure-state x in-modality))
           (_   (self 'validate-window st))
           (t0  (st 'get in-modality))       ;; [B, T, C, H, W]
           (B   (t0 'size 0))
           (T0  (t0 'size 1))
           (t1  (if (> temporal-stride 1)
                    (let ((idx (tensor-arange 0 T0 temporal-stride 'dtype 'int64 'device (t0 'device))))
                      (tensor-index-select t0 1 idx))
                    t0))
           (T   (t1 'size 1))
           (C   (t1 'size 2))
           (H   (t1 'size 3))
           (W   (t1 'size 4))
           (out5
             (if preserve-spatial?
                 ;; Apply MLP at each spatial location (h, w): [B, T, H, W, C] -> [B, T, C_out, H, W]
                 (let* ((perm (((t1 'transpose 2 3) 'transpose 3 4) 'contiguous)) ;; [B, T, H, W, C]
                        (flat (perm 'reshape (list (* B T H W) C)))
                        (h    (out-norm (net flat)))
                        (res  (h 'reshape (list B T H W out-dim))))
                   (((res 'transpose 3 4) 'transpose 2 3) 'contiguous))
                 ;; Flatten spatial dims per timestep: [B*T, C*H*W] -> [B, T, C_out, 1, 1]
                 (let* ((flat (t1 'reshape (list (* B T) (* C H W))))
                        (h    (out-norm (net flat))))
                   (h 'reshape (list B T out-dim 1 1))))))
      (State out-modality out5 'period (self 'output-period (field st 'period))))))

(define-class ConvStateEncoder (StateEncoder)
  "Spatiotemporal 2D-CNN `StateEncoder` consuming `[B, T, C_in, H, W]` -> `[B, T', C_out, H', W']`.
Supports configurable `'spatial-stride` (via strided Conv2d blocks) and `'temporal-stride`
(optional temporal Conv1d downsampling), optionally preserving a spatial feature map (`'pool? #f`)
so spatial anti-collapse regularizers can operate on `[B, T', C_out, H', W']`!
Usage:
  (ConvStateEncoder in-ch out-ch ['in-modality 'video] ['out-modality 's]
                    ['channels '(16 32)] ['temporal-stride 1] ['pool? #f] ['device 'cpu])"
  (fields in-modality out-modality out-dim pool? conv-net proj)

  (constructor (in-ch out-ch . opts)
    (let* ((cfg  (%nn-parse-opts opts '((in-modality     . video)
                                        (out-modality    . s)
                                        (channels        . (16 32))
                                        (temporal-stride . 1)
                                        (pool?           . #f)
                                        (min-window      . 1)
                                        (max-window      . #f)
                                        (device          . cpu))))
           (chs  (dict-ref cfg 'channels '(16 32)))
           (ts   (max 1 (dict-ref cfg 'temporal-stride 1)))
           (pl?  (dict-ref cfg 'pool? #f))
           (dev  (dict-ref cfg 'device 'cpu))
           (layers '())
           (prev in-ch)
           (s-st 1))
      (for-each
        (lambda (c)
          (set! layers (append layers (list (Conv2d prev c 3 2 1 'device dev) (GELU))))
          (set! prev c)
          (set! s-st (* s-st 2)))
        chs)
      (setq in-modality     (dict-ref cfg 'in-modality 'video)
            out-modality    (dict-ref cfg 'out-modality 's)
            out-dim         out-ch
            pool?           pl?
            temporal-stride ts
            spatial-stride  s-st
            min-window      (max ts (dict-ref cfg 'min-window 1))
            max-window      (dict-ref cfg 'max-window #f)
            device          dev
            conv-net        (apply Sequential layers)
            proj            (Conv2d prev out-ch 1 1 0 'device dev))))

  (method (submodules) (list conv-net proj))

  (method (forward x)
    (let* ((st (ensure-state x in-modality))
           (_  (self 'validate-window st))
           (t0 (st 'get in-modality))
           (B  (t0 'size 0))
           (T0 (t0 'size 1))
           (t1 (if (> temporal-stride 1)
                   (let ((idx (tensor-arange 0 T0 temporal-stride 'dtype 'int64 'device (t0 'device))))
                     (tensor-index-select t0 1 idx))
                   t0))
           (T  (t1 'size 1))
           (C  (t1 'size 2))
           (H  (t1 'size 3))
           (W  (t1 'size 4))
           (xf (t1 'reshape (list (* B T) C H W)))
           (cf (proj (conv-net xf))) ;; [B*T, out-dim, H', W']
           (out5
             (if pool?
                 (let ((pm ((cf 'mean 3) 'mean 2))) ;; [B*T, out-dim]
                   (pm 'reshape (list B T out-dim 1 1)))
                 (cf 'reshape (list B T out-dim (cf 'size 2) (cf 'size 3))))))
      (State out-modality out5 'period (self 'output-period (field st 'period))))))

(define-class MultiModalStateEncoder (StateEncoder)
  "Composes per-modality `StateEncoder`s into a single multi-modal `StateEncoder`.
Mode 1 (`'fuse? #f`, default): preserves each encoded modality as a named field in the output `State`.
Mode 2 (`'fuse? #t` with `'fusion-dim D` and `'out-modality 's`): pools spatial dims of each
modality, concatenates along channels, and fuses via a linear+GELU projection into `[B, T', D, 1, 1]`!
Usage:
  (MultiModalStateEncoder (list (cons 'video enc-vid) (cons 'proprio enc-prop))
                          ['fuse? #t] ['fusion-dim 32] ['out-modality 's])"
  (fields enc-pairs fuse? out-modality fusion-proj)

  (constructor (mod-enc-pairs . opts)
    (let* ((cfg (%nn-parse-opts opts '((fuse? . #f) (fusion-dim . #f) (out-modality . s) (device . cpu))))
           (f?  (dict-ref cfg 'fuse? #f))
           (fd  (dict-ref cfg 'fusion-dim #f))
           (om  (dict-ref cfg 'out-modality 's))
           (dev (dict-ref cfg 'device 'cpu))
           (ts  (field (cdar mod-enc-pairs) 'temporal-stride))
           (mw  (apply max (map (lambda (p) (field (cdr p) 'min-window)) mod-enc-pairs)))
           (mxw (let lp ((ps mod-enc-pairs) (m #f))
                  (if (null? ps) m
                      (let ((w (field (cdar ps) 'max-window)))
                        (lp (cdr ps) (cond ((not w) m) ((not m) w) (else (min m w))))))))
           (tot-c (if f?
                      (apply + (map (lambda (p) (field (cdr p) 'out-dim)) mod-enc-pairs))
                      0)))
      (setq enc-pairs       mod-enc-pairs
            fuse?           f?
            out-modality    om
            temporal-stride ts
            spatial-stride  1
            min-window      mw
            max-window      mxw
            device          dev
            fusion-proj     (if (and f? fd)
                                (Sequential (Linear tot-c fd 'device dev) (GELU)
                                            (Linear fd fd 'device dev))
                                #f))))

  (method (submodules)
    (let ((es (map cdr enc-pairs)))
      (if fusion-proj (cons fusion-proj es) es)))

  (method (forward x)
    (let* ((st (ensure-state x))
           (_  (self 'validate-window st))
           (per (self 'output-period (field st 'period))))
      (if (not fuse?)
          (let ((out (State 'period per)))
            (for-each
              (lambda (p)
                (let* ((m   (car p))
                       (enc (cdr p))
                       (sub (enc st)))
                  (for-each (lambda (om) (out 'set! om (sub 'get om))) (sub 'modalities))))
              enc-pairs)
            out)
          ;; Fuse all encoded modalities along channels into `out-modality`
          (let ((feats '())
                (B 0) (T 0))
            (for-each
              (lambda (p)
                (let* ((enc (cdr p))
                       (sub (enc st))
                       (om  (car (sub 'modalities)))
                       (t5  (sub 'get om)) ;; [B, T', C, H, W]
                       (tm  ((t5 'mean 4) 'mean 3))) ;; [B, T', C]
                  (set! B (tm 'size 0))
                  (set! T (tm 'size 1))
                  (set! feats (append feats (list tm)))))
              enc-pairs)
            (let* ((cat  (tensor-cat feats 2)) ;; [B, T', sum-C]
                   (out3 (if fusion-proj (fusion-proj cat) cat))
                   (D    (out3 'size 2)))
              (State out-modality (out3 'reshape (list B T D 1 1)) 'period per)))))))

;; ==================== 2. StatePredictor Base & Concrete Subclasses ====================

(define-class StatePredictor (Module)
  "Abstract base class for JEPA predictors consuming `(s, [u])` (`State`s) and producing predicted `State` `sp`.
Exposes:
  - `min-context` (`b >= 1`): minimum temporal window needed before emitting valid predictions
  - `max-context`: optional maximum context length (`#f` = unbounded)
  - `strictly-causal?`: `#t` if output at time t depends strictly on inputs `<= t`"
  (fields (min-context 1)
          (max-context #f)
          (strictly-causal? #t)
          (state-modality 's)
          (action-modality 'u)
          (out-modality 's))

  (method (forward s . rest)
    (error "StatePredictor.forward: subclass must implement")))

(define (%state-extract-seq st mod-name)
  ;; Extract [B, T, C*H*W] and original (C H W) from State modality
  (let* ((t5 (st 'get mod-name))
         (B  (t5 'size 0))
         (T  (t5 'size 1))
         (C  (t5 'size 2))
         (H  (t5 'size 3))
         (W  (t5 'size 4)))
    (list (t5 'reshape (list B T (* C H W))) (list C H W))))

(define-class MLPStatePredictor (StatePredictor)
  "General MLP `StatePredictor` mapping `(s, [u]) -> sp` across arbitrary input/output spaces
(makes NO assumption that `sp` has the same dimension or modality as `s`!).
Usage:
  (MLPStatePredictor in-dim out-dim ['action-dim 0] ['hidden-dim 64] ['n-layers 2]
                     ['residual? #f] ['state-modality 's] ['action-modality 'u]
                     ['out-modality 's] ['device 'cpu])"
  (fields in-dim out-dim action-dim residual? net)

  (constructor (idim odim . opts)
    (let* ((cfg (%nn-parse-opts opts '((action-dim      . 0)
                                       (hidden-dim      . 64)
                                       (n-layers        . 2)
                                       (residual?       . #f)
                                       (state-modality  . s)
                                       (action-modality . u)
                                       (out-modality    . s)
                                       (device          . cpu))))
           (ad  (dict-ref cfg 'action-dim 0))
           (hd  (dict-ref cfg 'hidden-dim 64))
           (nl  (dict-ref cfg 'n-layers 2))
           (rs  (dict-ref cfg 'residual? #f))
           (dev (dict-ref cfg 'device 'cpu))
           (layers '())
           (prev (+ idim ad)))
      (for* (i 0 nl)
        (set! layers (append layers (list (Linear prev hd 'device dev) (GELU))))
        (set! prev hd))
      (set! layers (append layers (list (Linear prev odim 'device dev))))
      (setq in-dim           idim
            out-dim          odim
            action-dim       ad
            residual?        (and rs (= idim odim))
            min-context      1
            max-context      #f
            strictly-causal? #t
            state-modality   (dict-ref cfg 'state-modality 's)
            action-modality  (dict-ref cfg 'action-modality 'u)
            out-modality     (dict-ref cfg 'out-modality 's)
            device           dev
            net              (apply Sequential layers))))

  (method (submodules) (list net))

  (method (forward s . rest)
    (let* ((u    (if (and (pair? rest) (car rest)) (ensure-state (car rest) action-modality) #f))
           (s-st (ensure-state s state-modality))
           (info (%state-extract-seq s-st state-modality))
           (s3   (car info))
           (chw  (cadr info))
           (B    (s3 'size 0))
           (T    (s3 'size 1))
           (x-in (if (and (> action-dim 0) u)
                     (let* ((u-t (u 'get action-modality))
                            (u3  (u-t 'reshape (list B (u-t 'size 1) -1)))
                            ;; Align action sequence length to s if u has T=1 or matching T
                            (u3a (cond ((= (u3 'size 1) T) u3)
                                       ((= (u3 'size 1) 1) (u3 'expand (list B T (u3 'size 2))))
                                       (else (u3 'slice 1 0 T)))))
                       (tensor-cat (list s3 u3a) 2))
                     s3))
           (raw  (net x-in))
           (y3   (if residual? (s3 'add raw) raw))
           (y5   (if (and (= out-dim (* (car chw) (cadr chw) (caddr chw)))
                          (eq? out-modality state-modality))
                     (y3 'reshape (list B T (car chw) (cadr chw) (caddr chw)))
                     (y3 'reshape (list B T out-dim 1 1)))))
      (State out-modality y5 'period (field s-st 'period)))))

(define-class GatedResidualStatePredictor (StatePredictor)
  "Slow-SVReg Gated Residual `StatePredictor` (arXiv:2611.35007 Eq. 3):
  sp_{t+1} = s_t + c * f(s_{<=t}, u_t)
where `c` is a learned per-dimension LayerScale gate initialized at `c_0 = 0.1`.
Wraps `GatedResidualPredictor` (`'mlp | 'transformer | 'gru | 'conv`) on multi-modal `State` objects!
Usage:
  (GatedResidualStatePredictor state-dim ['action-dim 0] ['backbone 'mlp] ['gate-init 0.1]
                               ['hidden-dim 64] ['n-layers 2] ['n-layer 2] ['n-head 4]
                               ['min-context 1] ['state-modality 's] ['action-modality 'u])"
  (fields core action-dim)

  (constructor (sdim . opts)
    (let* ((cfg (%nn-parse-opts opts '((action-dim      . 0)
                                       (backbone        . mlp)
                                       (gate-init       . 0.1)
                                       (hidden-dim      . 64)
                                       (n-layers        . 2)
                                       (n-layer         . 2)
                                       (n-head          . 4)
                                       (min-context     . 1)
                                       (max-len         . 256)
                                       (state-modality  . s)
                                       (action-modality . u)
                                       (device          . cpu))))
           (ad  (dict-ref cfg 'action-dim 0))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq action-dim       ad
            min-context      (max 1 (dict-ref cfg 'min-context 1))
            max-context      (dict-ref cfg 'max-len 256)
            strictly-causal? #t
            state-modality   (dict-ref cfg 'state-modality 's)
            action-modality  (dict-ref cfg 'action-modality 'u)
            out-modality     (dict-ref cfg 'state-modality 's)
            device           dev
            core (%GatedResidualCore sdim
                   'backbone   (dict-ref cfg 'backbone 'mlp)
                   'gate-init  (dict-ref cfg 'gate-init 0.1)
                   'hidden-dim (dict-ref cfg 'hidden-dim 64)
                   'n-layers   (dict-ref cfg 'n-layers 2)
                   'n-layer    (dict-ref cfg 'n-layer 2)
                   'n-head     (dict-ref cfg 'n-head 4)
                   'action-dim ad
                   'max-len    (dict-ref cfg 'max-len 256)
                   'device     dev))))

  (method (submodules) (list core))

  (method (forward s . rest)
    (let* ((u    (if (and (pair? rest) (car rest)) (ensure-state (car rest) action-modality) #f))
           (s-st (ensure-state s state-modality))
           (info (%state-extract-seq s-st state-modality))
           (s3   (car info))
           (chw  (cadr info))
           (B    (s3 'size 0))
           (T    (s3 'size 1))
           (u3   (if (and (> action-dim 0) u)
                     (let ((ut (u 'get action-modality)))
                       (ut 'reshape (list B (ut 'size 1) -1)))
                     #f))
           (y3   (core s3 u3))
           (y5   (y3 'reshape (list B T (car chw) (cadr chw) (caddr chw)))))
      (State out-modality y5 'period (field s-st 'period)))))

(define-class CausalTransformerStatePredictor (StatePredictor)
  "Strictly causal GPT-style Transformer `StatePredictor` operating on `State` sequences.
Supports arbitrary `min-context` (`b >= 1`), optional action conditioning, and optional LayerScale gate!
Usage:
  (CausalTransformerStatePredictor state-dim ['pred-dim 64] ['n-layer 2] ['n-head 4]
                                   ['action-dim 0] ['min-context 1] ['max-len 256]
                                   ['residual? #t] ['gate-init #f] ['device 'cpu])"
  (fields core gate action-dim)

  (constructor (sdim . opts)
    (let* ((cfg (%nn-parse-opts opts (list (cons 'pred-dim sdim)
                                           '(n-layer         . 2)
                                           '(n-head          . 4)
                                           '(action-dim      . 0)
                                           '(min-context     . 1)
                                           '(max-len         . 256)
                                           '(residual?       . #t)
                                           '(gate-init       . #f)
                                           '(norm            . layernorm)
                                           '(mlp             . gelu)
                                           '(state-modality  . s)
                                           '(action-modality . u)
                                           '(device          . cpu))))
           (ad  (dict-ref cfg 'action-dim 0))
           (gi  (dict-ref cfg 'gate-init #f))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq action-dim       ad
            min-context      (max 1 (dict-ref cfg 'min-context 1))
            max-context      (dict-ref cfg 'max-len 256)
            strictly-causal? #t
            state-modality   (dict-ref cfg 'state-modality 's)
            action-modality  (dict-ref cfg 'action-modality 'u)
            out-modality     (dict-ref cfg 'state-modality 's)
            device           dev
            gate             (if gi (%nn-leaf-tensor (tensor-full (list sdim) gi) dev) #f)
            core (%CausalTransformerCore sdim
                   'pred-dim   (dict-ref cfg 'pred-dim sdim)
                   'n-layer    (dict-ref cfg 'n-layer 2)
                   'n-head     (dict-ref cfg 'n-head 4)
                   'max-len    (dict-ref cfg 'max-len 256)
                   'action-dim ad
                   'residual?  (if gi #f (dict-ref cfg 'residual? #t))
                   'norm       (dict-ref cfg 'norm 'layernorm)
                   'mlp        (dict-ref cfg 'mlp 'gelu)
                   'device     dev))))

  (method (own-parameters) (if gate (list gate) '()))
  (method (move-own-parameters! dev) (when gate (setq gate (%nn-leaf-tensor gate dev))) self)
  (method (submodules) (list core))

  (method (forward s . rest)
    (let* ((u    (if (and (pair? rest) (car rest)) (ensure-state (car rest) action-modality) #f))
           (s-st (ensure-state s state-modality))
           (info (%state-extract-seq s-st state-modality))
           (s3   (car info))
           (chw  (cadr info))
           (B    (s3 'size 0))
           (T    (s3 'size 1))
           (u3   (if (and (> action-dim 0) u)
                     (let ((ut (u 'get action-modality)))
                       (ut 'reshape (list B (ut 'size 1) -1)))
                     #f))
           (raw  (core s3 u3))
           (y3   (if gate (s3 'add (raw 'mul gate)) raw))
           (y5   (y3 'reshape (list B T (car chw) (cadr chw) (caddr chw)))))
      (State out-modality y5 'period (field s-st 'period)))))

(define-class CausalGRUStatePredictor (StatePredictor)
  "Strictly causal GRU `StatePredictor` operating on `State` sequences."
  (fields core action-dim)
  (constructor (sdim . opts)
    (let* ((cfg (%nn-parse-opts opts (list (cons 'hidden-dim sdim)
                                           '(action-dim . 0) '(min-context . 1)
                                           '(residual? . #t) '(state-modality . s)
                                           '(action-modality . u) '(device . cpu))))
           (ad  (dict-ref cfg 'action-dim 0))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq action-dim ad min-context (max 1 (dict-ref cfg 'min-context 1))
            max-context #f strictly-causal? #t
            state-modality  (dict-ref cfg 'state-modality 's)
            action-modality (dict-ref cfg 'action-modality 'u)
            out-modality    (dict-ref cfg 'state-modality 's)
            device dev
            core (%CausalGRUCore sdim 'hidden-dim (dict-ref cfg 'hidden-dim sdim)
                                     'action-dim ad 'residual? (dict-ref cfg 'residual? #t)
                                     'device dev))))
  (method (submodules) (list core))
  (method (forward s . rest)
    (let* ((u    (if (and (pair? rest) (car rest)) (ensure-state (car rest) action-modality) #f))
           (s-st (ensure-state s state-modality))
           (info (%state-extract-seq s-st state-modality))
           (s3   (car info)) (chw (cadr info))
           (B    (s3 'size 0)) (T (s3 'size 1))
           (u3   (if (and (> action-dim 0) u)
                     ((u 'get action-modality) 'reshape (list B T -1))
                     #f))
           (y3   (core s3 u3)))
      (State out-modality (y3 'reshape (list B T (car chw) (cadr chw) (caddr chw)))
             'period (field s-st 'period)))))

(define-class CausalConvStatePredictor (StatePredictor)
  "Strictly causal dilated 1D ConvNet `StatePredictor` operating on `State` sequences."
  (fields core action-dim)
  (constructor (sdim . opts)
    (let* ((cfg (%nn-parse-opts opts (list (cons 'hidden-dim sdim)
                                           '(kernel-size . 3) '(dilations . (1 2))
                                           '(action-dim . 0) '(min-context . 1)
                                           '(residual? . #t) '(state-modality . s)
                                           '(action-modality . u) '(device . cpu))))
           (ad  (dict-ref cfg 'action-dim 0))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq action-dim ad min-context (max 1 (dict-ref cfg 'min-context 1))
            max-context #f strictly-causal? #t
            state-modality  (dict-ref cfg 'state-modality 's)
            action-modality (dict-ref cfg 'action-modality 'u)
            out-modality    (dict-ref cfg 'state-modality 's)
            device dev
            core (%CausalConvCore sdim 'hidden-dim (dict-ref cfg 'hidden-dim sdim)
                                      'kernel-size (dict-ref cfg 'kernel-size 3)
                                      'dilations   (dict-ref cfg 'dilations '(1 2))
                                      'action-dim ad 'residual? (dict-ref cfg 'residual? #t)
                                      'device dev))))
  (method (submodules) (list core))
  (method (forward s . rest)
    (let* ((u    (if (and (pair? rest) (car rest)) (ensure-state (car rest) action-modality) #f))
           (s-st (ensure-state s state-modality))
           (info (%state-extract-seq s-st state-modality))
           (s3   (car info)) (chw (cadr info))
           (B    (s3 'size 0)) (T (s3 'size 1))
           (u3   (if (and (> action-dim 0) u)
                     ((u 'get action-modality) 'reshape (list B T -1))
                     #f))
           (y3   (core s3 u3)))
      (State out-modality (y3 'reshape (list B T (car chw) (cadr chw) (caddr chw)))
             'period (field s-st 'period)))))

;; ==================== 3. Optional Action Decoders (`u* -> a*`) ====================

(define-class StateDecoder (Module)
  "Base class for optional action decoders decoding optimal latent action `u*` -> raw action `a*`."
  (method (forward u-state) u-state))

(define-class IdentityStateDecoder (StateDecoder)
  "Identity action decoder: returns `u*` unchanged (optionally renaming modality to `'a`)."
  (fields (in-modality 'u) (out-modality 'a))
  (constructor opts
    (let ((cfg (%nn-parse-opts opts '((in-modality . u) (out-modality . a)))))
      (setq in-modality (dict-ref cfg 'in-modality 'u)
            out-modality (dict-ref cfg 'out-modality 'a))))
  (method (forward u)
    (let ((st (ensure-state u in-modality)))
      (State out-modality (st 'get in-modality) 'period (field st 'period)))))

(define-class MLPStateDecoder (StateDecoder)
  "Trainable MLP action decoder mapping latent action `u*` `[B, T, D_u, 1, 1]` -> raw action `a*` `[B, T, D_a, 1, 1]`."
  (fields in-modality out-modality out-dim net)
  (constructor (u-dim a-dim . opts)
    (let* ((cfg (%nn-parse-opts opts '((hidden-dim . 64) (n-layers . 1)
                                       (in-modality . u) (out-modality . a)
                                       (tanh-out? . #f) (device . cpu))))
           (hd  (dict-ref cfg 'hidden-dim 64))
           (nl  (dict-ref cfg 'n-layers 1))
           (dev (dict-ref cfg 'device 'cpu))
           (layers '()) (prev u-dim))
      (for* (i 0 nl)
        (set! layers (append layers (list (Linear prev hd 'device dev) (GELU))))
        (set! prev hd))
      (set! layers (append layers (list (Linear prev a-dim 'device dev))))
      (when (dict-ref cfg 'tanh-out? #f)
        (set! layers (append layers (list (Tanh)))))
      (setq in-modality (dict-ref cfg 'in-modality 'u)
            out-modality (dict-ref cfg 'out-modality 'a)
            out-dim a-dim device dev
            net (apply Sequential layers))))
  (method (submodules) (list net))
  (method (forward u)
    (let* ((st (ensure-state u in-modality))
           (t5 (st 'get in-modality))
           (B  (t5 'size 0)) (T (t5 'size 1))
           (u3 (t5 'reshape (list B T -1)))
           (a3 (net u3)))
      (State out-modality (a3 'reshape (list B T out-dim 1 1)) 'period (field st 'period)))))
