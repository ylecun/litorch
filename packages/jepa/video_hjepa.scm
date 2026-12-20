;; ============================================================================
;; packages/jepa/video_hjepa.scm — 4x4x4 Spatiotemporal Video Hierarchical JEPA
;; ============================================================================
;;
;; Implements spatiotemporal convolutional encoders & causal predictors for
;; multi-scale hierarchical video world models (e.g., 256x256 @ 16 Hz ->
;; 64x64 @ 4 Hz -> 16x16 @ 1 Hz -> 4x4 @ 1/4 Hz -> 1x1 @ 1/16 Hz):
;;
;;   1. `SpatioTemporal4x4x4Encoder` (< `StateEncoder`):
;;        3 convolutional layers with non-linearities in between:
;;          - Spatial Conv2d  8x8, stride 2x2 (pad 3)  + GroupNorm + GELU  (H,W -> H/2,W/2)
;;          - Causal  Conv1d  k=8, stride 4   (lpad 4) + GroupNorm + GELU  (T   -> T/4)
;;          - Spatial Conv2d  8x8, stride 2x2 (pad 3)                      (H/2,W/2 -> H/4,W/4)
;;        Exposes `temporal-stride = 4`, `spatial-stride = 4`, `min-window = 4`,
;;        and exact causal `(encode-chunked x 'chunk-frames 64)` for O(1)-VRAM
;;        encoding of 32s+ (512+ frame) clips under `no-grad`!
;;
;;   2. `SpatioTemporalConvStatePredictor` (< `StatePredictor`):
;;        Multi-layer (3 to 6 layers, configurable) strictly causal (2+1)D
;;        spatiotemporal convolutional predictor operating directly on 5D
;;        `[B, T, C, H, W]` `State` feature maps (works seamlessly at 64x64,
;;        16x16, 4x4, and 1x1!), with LayerScale residual gating and optional
;;        action conditioning.
;;
;;   3. `build-video-hjepa-4x4x4`:
;;        One-call builder creating a 4-stage `HierarchicalJEPA` where every
;;        stage is a `CTPJEPA` with `SpatioTemporal4x4x4Encoder`,
;;        `SpatioTemporalConvStatePredictor` (3..6 layers), `SVReg`, and
;;        per-stage autoregressive rollout horizons (1 to 16 steps).

;; ==================== 0. Internal Helpers ====================

(define (%st-pick-groups nc)
  "Pick the largest GroupNorm group count <= 8 dividing `nc` with at least 2 channels/group."
  (let loop ((g (min 8 (max 1 (// nc 2)))))
    (cond
      ((<= g 1) 1)
      ((= (modulo nc g) 0) g)
      (else (loop (- g 1))))))

(define (%st-5d->time-last t5)
  ;; [B, T, C, H, W] -> [B*H*W, C, T]
  (let* ((B (t5 'size 0)) (T (t5 'size 1)) (C (t5 'size 2))
         (H (t5 'size 3)) (W (t5 'size 4))
         (p ((((t5 'transpose 1 3) 'transpose 2 4) 'transpose 3 4) 'contiguous)))
    (p 'reshape (list (* B H W) C T))))

(define (%st-time-last->5d t3 B H W)
  ;; [B*H*W, C, T] -> [B, T, C, H, W]
  (let* ((C  (t3 'size 1))
         (T  (t3 'size 2))
         (r5 (t3 'reshape (list B H W C T))))
    ((((r5 'transpose 3 4) 'transpose 2 4) 'transpose 1 3) 'contiguous)))

;; ==================== 1. 3-Layer 4x4x4 Spatiotemporal Encoder ====================

(define-class SpatioTemporal4x4x4Encoder (StateEncoder)
  "3-layer spatiotemporal convolutional `StateEncoder` with exact 4x4x4 downsampling:
  1. Spatial Conv2d  8x8, stride 2x2 (pad 3)  + GroupNorm + GELU  (H, W -> H/2, W/2)
  2. Causal  Conv1d  k=8, stride 4   (lpad 4) + GroupNorm + GELU  (T    -> T/4)
  3. Spatial Conv2d  8x8, stride 2x2 (pad 3)                      (H/2, W/2 -> H/4, W/4)

Automatically multiplies `State` `period` by 4 (e.g., 16 Hz -> 4 Hz -> 1 Hz -> 1/4 Hz -> 1/16 Hz).
Provides exact causal `(encode-chunked x ['chunk-frames 64])` for constant-memory encoding of
long 32s+ (512+ frame) video clips under `no-grad`!

Usage:
  (SpatioTemporal4x4x4Encoder in-ch out-ch ['mid-channels #f]
                              ['in-modality 'video] ['out-modality 's]
                              ['norm? #t] ['device 'cpu])"
  (fields in-modality out-modality in-dim mid-dim out-dim norm?
          conv-s1 norm-s1 conv-t norm-t conv-s2)

  (constructor (ich och . opts)
    (let* ((cfg (%nn-parse-opts opts '((mid-channels . #f)
                                       (in-modality  . video)
                                       (out-modality . s)
                                       (norm?        . #t)
                                       (device       . cpu))))
           (mid (or (dict-ref cfg 'mid-channels #f) (max och 16)))
           (nm? (dict-ref cfg 'norm? #t))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq in-modality     (dict-ref cfg 'in-modality 'video)
            out-modality    (dict-ref cfg 'out-modality 's)
            in-dim          ich
            mid-dim         mid
            out-dim         och
            norm?           nm?
            temporal-stride 4
            spatial-stride  4
            min-window      4
            max-window      #f
            device          dev
            conv-s1         (Conv2d ich mid 8 2 3 'device dev)
            norm-s1         (if nm? (GroupNorm (%st-pick-groups mid) mid 'device dev) (Identity))
            conv-t          (Conv1d mid mid 8 4 0 'device dev)
            norm-t          (if nm? (GroupNorm (%st-pick-groups mid) mid 'device dev) (Identity))
            conv-s2         (Conv2d mid och 8 2 3 'device dev))))

  (method (submodules) (list conv-s1 norm-s1 conv-t norm-t conv-s2))

  (method (%spatial1 t5)
    ;; [B, T, C_in, H, W] -> [B, T, C_mid, H/2, W/2]
    (let* ((B (t5 'size 0)) (T (t5 'size 1))
           (C (t5 'size 2)) (H (t5 'size 3)) (W (t5 'size 4))
           (h (nn-gelu (norm-s1 (conv-s1 (t5 'reshape (list (* B T) C H W)))))))
      (h 'reshape (list B T mid-dim (h 'size 2) (h 'size 3)))))

  (method (%temporal-and-spatial2 h1-5d left-pad-or-tail)
    ;; h1-5d: [B, T, C_mid, H2, W2]
    ;; left-pad-or-tail: #f (zero left-pad 4) OR [B, 4, C_mid, H2, W2] causal overlap from previous chunk!
    (let* ((B   (h1-5d 'size 0))
           (H2  (h1-5d 'size 3))
           (W2  (h1-5d 'size 4))
           (h-t (if left-pad-or-tail
                    (%st-5d->time-last (tensor-cat (list left-pad-or-tail h1-5d) 1))
                    (nn-pad (%st-5d->time-last h1-5d) '(4 0))))
           ;; Causal Conv1d(k=8, stride=4, pad=0) -> [B*H2*W2, C_mid, T/4]
           ;; Apply norm-t per-timestep on [B*T2, C_mid, H2, W2] (100% causal & chunk-invariant!)
           (ht  (conv-t h-t))
           (h2  (%st-time-last->5d ht B H2 W2)) ;; [B, T/4, C_mid, H2, W2]
           (T2  (h2 'size 1))
           (h2n (nn-gelu (norm-t (h2 'reshape (list (* B T2) mid-dim H2 W2)))))
           (s2  (conv-s2 h2n)))
      (s2 'reshape (list B T2 out-dim (s2 'size 2) (s2 'size 3)))))

  (method (forward x)
    (let* ((st (ensure-state x in-modality))
           (_  (self 'validate-window st))
           (t5 (st 'get in-modality))
           (T  (t5 'size 1)))
      (unless (= (modulo T 4) 0)
        (error (format "SpatioTemporal4x4x4Encoder: sequence length T=~a must be a multiple of 4" T)))
      (let* ((h1   (self '%spatial1 t5))
             (out5 (self '%temporal-and-spatial2 h1 #f)))
        (State out-modality out5 'period (self 'output-period (field st 'period))))))

  (method (encode-chunked x . opts)
    "Exact causal chunked encoding under `no-grad` (bit-for-bit identical to `(self x)`,
with O(1) peak memory independent of clip length `T`!).
Options: `'chunk-frames 64` (must be a multiple of 4)."
    (let* ((cfg    (%nn-parse-opts opts '((chunk-frames . 64))))
           (c-len0 (max 4 (dict-ref cfg 'chunk-frames 64)))
           (c-len  (* 4 (max 1 (// c-len0 4))))
           (st     (ensure-state x in-modality))
           (_      (self 'validate-window st))
           (t5     (st 'get in-modality))
           (T      (t5 'size 1))
           (per    (self 'output-period (field st 'period))))
      (unless (= (modulo T 4) 0)
        (error (format "SpatioTemporal4x4x4Encoder.encode-chunked: T=~a must be a multiple of 4" T)))
      (if (<= T c-len)
          (no-grad (self st))
          (no-grad
            (let loop ((pos 0) (tail #f) (chunks '()))
              (if (>= pos T)
                  (State out-modality (tensor-cat (reverse chunks) 1) 'period per)
                  (let* ((end   (min T (+ pos c-len)))
                         (sub   (t5 'slice 1 pos end))
                         (h1    (self '%spatial1 sub))
                         (h1-T  (h1 'size 1))
                         (out-c (self '%temporal-and-spatial2 h1 tail))
                         (ntail (h1 'slice 1 (- h1-T 4) h1-T)))
                    (loop end ntail (cons out-c chunks))))))))))

;; ==================== 2. Multi-Layer Causal Spatiotemporal Conv Predictor ====================

(define-class %CausalSTConvBlock (Module)
  "Single strictly causal (2+1)D spatiotemporal residual conv block with LayerScale gate:
  h -> GroupNorm -> Spatial Conv2d(3x3, pad 1) -> GELU -> Causal Temporal Conv1d(k_t, dilation) -> GELU -> * gate + h"
  (fields channels hidden-channels kernel-t dilation norm s-conv t-conv gate)

  (constructor (ch hid kt dil gi dev)
    (setq channels        ch
          hidden-channels hid
          kernel-t        kt
          dilation        dil
          device          dev
          norm            (GroupNorm (%st-pick-groups ch) ch 'device dev)
          s-conv          (Conv2d ch hid 3 1 1 'device dev)
          t-conv          (Conv1d hid ch kt 1 0 'device dev)
          gate            (%nn-leaf-tensor (tensor-full (list 1 1 ch 1 1) gi) dev)))

  (method (own-parameters) (list gate))
  (method (move-own-parameters! dev) (setq gate (%nn-leaf-tensor gate dev)) self)
  (method (submodules) (list norm s-conv t-conv))

  (method (forward x5)
    ;; x5: [B, T, C, H, W]
    (let* ((B   (x5 'size 0)) (T (x5 'size 1))
           (C   (x5 'size 2)) (H (x5 'size 3)) (W (x5 'size 4))
           (x4  (x5 'reshape (list (* B T) C H W)))
           (hs  (nn-gelu (s-conv (norm x4)))) ;; [B*T, hid, H, W]
           (hs5 (hs 'reshape (list B T hidden-channels H W)))
           (ht0 (%st-5d->time-last hs5))      ;; [B*H*W, hid, T]
           (lp  (* (- kernel-t 1) dilation))
           (hp  (if (> lp 0) (nn-pad ht0 (list lp 0)) ht0))
           (ht1 (nn-gelu (nn-conv1d hp (field t-conv 'weight) (field t-conv 'bias) 1 0 dilation 1)))
           (d5  (%st-time-last->5d ht1 B H W)))
      (x5 'add (d5 'mul gate)))))

(define-class SpatioTemporalConvStatePredictor (StatePredictor)
  "Multi-layer (3 to 6 layers) strictly causal spatiotemporal convolutional `StatePredictor`
operating natively on 5D `[B, T, C, H, W]` `State` feature maps (e.g., 64x64, 16x16, 4x4, 1x1).
Stacks `n-layers` factorized (2+1)D causal spatiotemporal residual conv blocks with
cycling temporal dilations, LayerScale gating, and optional action conditioning!

Usage:
  (SpatioTemporalConvStatePredictor channels ['n-layers 4] ['hidden-channels #f]
                                    ['kernel-t 3] ['dilations #f] ['gate-init 0.1]
                                    ['action-dim 0] ['min-context 1]
                                    ['state-modality 's] ['action-modality 'u] ['device 'cpu])"
  (fields channels hidden-channels n-layers action-dim act-proj blocks out-norm out-proj out-gate)

  (constructor (ch . opts)
    (let* ((cfg (%nn-parse-opts opts '((n-layers        . 4)
                                       (hidden-channels . #f)
                                       (kernel-t        . 3)
                                       (dilations       . #f)
                                       (gate-init       . 0.1)
                                       (action-dim      . 0)
                                       (min-context     . 1)
                                       (state-modality  . s)
                                       (action-modality . u)
                                       (device          . cpu))))
           (nl  (max 1 (dict-ref cfg 'n-layers 4)))
           (hid (or (dict-ref cfg 'hidden-channels #f) ch))
           (kt  (max 1 (dict-ref cfg 'kernel-t 3)))
           (gi  (exact->inexact (dict-ref cfg 'gate-init 0.1)))
           (ad  (dict-ref cfg 'action-dim 0))
           (dev (dict-ref cfg 'device 'cpu))
           (dls (or (dict-ref cfg 'dilations #f)
                    (let lp ((i 0) (acc '()))
                      (if (>= i nl) (reverse acc)
                          (lp (+ i 1) (cons (if (= (modulo i 2) 0) 1 2) acc))))))
           (bks (let lp ((i 0) (acc '()))
                  (if (>= i nl)
                      (reverse acc)
                      (let ((dl (list-ref dls (modulo i (length dls)))))
                        (lp (+ i 1) (cons (%CausalSTConvBlock ch hid kt dl gi dev) acc)))))))
      (setq channels         ch
            hidden-channels  hid
            n-layers         nl
            action-dim       ad
            min-context      (max 1 (dict-ref cfg 'min-context 1))
            max-context      #f
            strictly-causal? #t
            state-modality   (dict-ref cfg 'state-modality 's)
            action-modality  (dict-ref cfg 'action-modality 'u)
            out-modality     (dict-ref cfg 'state-modality 's)
            device           dev
            act-proj         (if (> ad 0) (Linear ad ch 'device dev) #f)
            blocks           (apply ModuleList bks)
            out-norm         (GroupNorm (%st-pick-groups ch) ch 'device dev)
            out-proj         (Conv2d ch ch 1 1 0 'device dev)
            out-gate         (%nn-leaf-tensor (tensor-full (list 1 1 ch 1 1) gi) dev))))

  (method (own-parameters) (list out-gate))
  (method (move-own-parameters! dev) (setq out-gate (%nn-leaf-tensor out-gate dev)) self)
  (method (submodules)
    (let ((ms (list blocks out-norm out-proj)))
      (if act-proj (cons act-proj ms) ms)))

  (method (forward s . rest)
    (let* ((u    (if (and (pair? rest) (car rest)) (ensure-state (car rest) action-modality) #f))
           (s-st (ensure-state s state-modality))
           (x5   (s-st 'get state-modality)) ;; [B, T, C, H, W]
           (B    (x5 'size 0)) (T (x5 'size 1))
           (C    (x5 'size 2)) (H (x5 'size 3)) (W (x5 'size 4))
           (h0   (if (and act-proj u (u 'has? action-modality))
                     (let* ((ut  (u 'get action-modality))
                            (u3  (ut 'reshape (list B (ut 'size 1) -1)))
                            (u3a (cond ((= (u3 'size 1) T) u3)
                                       ((= (u3 'size 1) 1) (u3 'expand (list B T (u3 'size 2))))
                                       (else (u3 'slice 1 0 T))))
                            (ua  (((act-proj u3a) 'unsqueeze 3) 'unsqueeze 4)))
                       (x5 'add ua))
                     x5)))
      (let loop ((bs (blocks 'submodules)) (h h0))
        (if (null? bs)
            (let* ((h4  (out-proj (out-norm (h 'reshape (list (* B T) C H W)))))
                   (d5  (h4 'reshape (list B T C H W)))
                   (y5  (x5 'add (d5 'mul out-gate))))
              (State out-modality y5 'period (field s-st 'period)))
            (loop (cdr bs) ((car bs) h)))))))

;; ==================== 3. 4-Stage 4x4x4 Spatiotemporal Video H-JEPA Builder ====================

(define (build-video-hjepa-4x4x4 . opts)
  "Build a 4-stage spatiotemporal `HierarchicalJEPA` with exact 4x4x4 stride at every stage
(256x256 @ 16 Hz -> 64x64 @ 4 Hz -> 16x16 @ 1 Hz -> 4x4 @ 1/4 Hz -> 1x1 @ 1/16 Hz).
Every stage is a `CTPJEPA` regularized with `SVReg`, using a 3-layer `SpatioTemporal4x4x4Encoder`
and a multi-layer (3 to 6) `SpatioTemporalConvStatePredictor`, ready for stage-by-stage training
with 1 to 16 auto-regressive rollout steps!

Options:
  'in-channels       : input video channels (default 3)
  'channels          : list of 4 stage output channels (default '(16 32 48 64))
  'pred-layers       : int (3..6) or list of 4 ints for predictor depth per stage (default '(3 4 4 4))
  'rollout-steps     : int (1..16) or list of 4 ints for max-rollout-steps per stage (default '(4 4 4 2))
  'reg-weight        : SVReg weight lambda (default 4.0)
  'num-slices        : SVReg random slices (default 64)
  'spatial-mode      : SVReg spatial mode (default 'flatten-tokens)
  'stop-grad-target? : toggle stop-grad on CTP-JEPA targets (default #f)
  'in-modality       : input video modality symbol (default 'video)
  'device            : 'cpu | 'xpu | 'cuda (default 'cpu)"
  (let* ((cfg (%nn-parse-opts opts '((in-channels       . 3)
                                     (channels          . (16 32 48 64))
                                     (pred-layers       . (3 4 4 4))
                                     (rollout-steps     . (4 4 4 2))
                                     (reg-weight        . 4.0)
                                     (num-slices        . 64)
                                     (spatial-mode      . per-position)
                                     (stop-grad-target? . #f)
                                     (in-modality       . video)
                                     (device            . cpu))))
         (ich  (dict-ref cfg 'in-channels 3))
         (chs  (dict-ref cfg 'channels '(16 32 48 64)))
         (pl0  (dict-ref cfg 'pred-layers '(3 4 4 4)))
         (rs0  (dict-ref cfg 'rollout-steps '(4 4 4 2)))
         (n    (length chs))
         (pls  (if (list? pl0) pl0 (map (lambda (_) pl0) chs)))
         (rss  (if (list? rs0) rs0 (map (lambda (_) rs0) chs)))
         (rw   (dict-ref cfg 'reg-weight 4.0))
         (ns   (dict-ref cfg 'num-slices 64))
         (sm   (dict-ref cfg 'spatial-mode 'flatten-tokens))
         (sg?  (dict-ref cfg 'stop-grad-target? #f))
         (imod (dict-ref cfg 'in-modality 'video))
         (dev  (dict-ref cfg 'device 'cpu))
         (stages '()))
    (for* (i 0 n)
      (let* ((c-in  (if (= i 0) ich (list-ref chs (- i 1))))
             (c-out (list-ref chs i))
             (m-in  (if (= i 0) imod 's))
             (nl    (list-ref pls i))
             (ks    (list-ref rss i))
             (enc   (SpatioTemporal4x4x4Encoder c-in c-out
                      'mid-channels c-out
                      'in-modality m-in 'out-modality 's
                      'device dev))
             (pred  (SpatioTemporalConvStatePredictor c-out
                      'n-layers nl 'hidden-channels c-out
                      'kernel-t 3 'gate-init 0.1
                      'state-modality 's 'device dev))
             (ctp   (CTPJEPA enc pred (StateMSECost)
                      'max-rollout-steps ks
                      'regularizer 'svreg 'reg-weight rw 'num-slices ns
                      'spatial-mode sm 'stop-grad-target? sg?)))
        (set! stages (append stages (list ctp)))))
    ;; Each stage's SpatioTemporal4x4x4Encoder already performs exact 4x4x4 downsampling,
    ;; so external StateTemporalPooler strides are all 1!
    (HierarchicalJEPA stages (map (lambda (_) 1) chs)
                      'pool-mode 'stride
                      'detach-between-levels? #t)))
