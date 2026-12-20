;; ============================================================================
;; examples/deep-learning/video_hjepa_4x4x4_demo.scm
;; 4-Stage 4x4x4 Spatiotemporal Video Hierarchical JEPA (256x256 @ 16 Hz, 32s+ Clips)
;; ============================================================================
;;
;; Trains and evaluates a 4-stage spatiotemporal `HierarchicalJEPA` where every
;; stage is a `CTPJEPA` regularized with `SVReg` and uses exact 4x4x4 strides:
;;
;;   Input  : 256x256 RGB @ 16 Hz     (dt = 0.0625 s; clips >= 32 s = 512 frames)
;;   Stage 1:  64x64      @  4 Hz     (dt = 0.25 s)   — 3-layer 4x4x4 Conv Enc + Causal Conv Pred
;;   Stage 2:  16x16      @  1 Hz     (dt = 1.0 s)    — 3-layer 4x4x4 Conv Enc + Causal Conv Pred
;;   Stage 3:   4x4       @  1/4 Hz   (dt = 4.0 s)    — 3-layer 4x4x4 Conv Enc + Causal Conv Pred
;;   Stage 4:   1x1       @  1/16 Hz  (dt = 16.0 s)   — 3-layer 4x4x4 Conv Enc + Causal Conv Pred
;;
;; Every stage encoder has 3 convolutional layers with non-linearities in between:
;;   1. Spatial Conv2d  8x8, stride 2x2 (pad 3) + GroupNorm + GELU
;;   2. Causal  Conv1d  k=8, stride 4   (lpad 4) + GroupNorm + GELU
;;   3. Spatial Conv2d  8x8, stride 2x2 (pad 3)
;; Every stage predictor is a multi-layer (3 to 6) strictly causal (2+1)D conv net.
;;
;; Each stage is trained SEPARATELY (`train-stage-step!`) with auto-regressive
;; multi-step prediction (1 to 16 steps, configurable per stage via `--s1-k`..`--s4-k`
;; or `--rollout-steps`), using exact causal chunked encoding through frozen lower
;; stages so 32s–64s (512–1024 frame) 256x256 clips run cleanly in bounded memory!
;;
;; Interesting Multi-Timescale Visual Scenario (256x256 @ 16 Hz):
;;   - Fast  (4 Hz,  64x64): Rapidly orbiting bright cyan satellite (~1.0 Hz)
;;   - Med   (1 Hz,  16x16): Bouncing orange arena disc with wall collisions (~0.2 Hz)
;;   - Slow  (1/4 Hz,  4x4): Patrolling soft emerald luminous beacon (~0.05 Hz)
;;   - Macro (1/16 Hz, 1x1): Global ambient day/night color-temperature cycle (~1/64 Hz)
;;
;; Usage:
;;   ./litorch examples/deep-learning/video_hjepa_4x4x4_demo.scm --smoke-test
;;   ./litorch examples/deep-learning/video_hjepa_4x4x4_demo.scm --clip-seconds 64 --s1-k 8 --s2-k 8 --s3-k 4 --s4-k 3
;;   ./litorch examples/deep-learning/video_hjepa_4x4x4_demo.scm --pred-layers 5 --steps 60
;;   ./litorch examples/deep-learning/video_hjepa_4x4x4_demo.scm --cpu

(import "jepa" as 'jepa)
(import "plot" as 'plt)

;; ==================== CLI Options ====================

(define (cli-flag? flag) (and (member flag *args*) #t))
(define (cli-opt flag default)
  (let ((hit (member flag *args*)))
    (if (and hit (pair? (cdr hit))) (cadr hit) default)))
(define (cli-num flag default)
  (let ((v (cli-opt flag #f)))
    (if v (string->number v) default)))

(define *smoke?*       (cli-flag? "--smoke-test"))
(define *force-cpu?*   (cli-flag? "--cpu"))
(define *clip-sec*     (max 32 (inexact->exact (cli-num "--clip-seconds" 64)))) ;; >= 32s required for Stage 4!
(define *fps*          16)
(define *clip-frames*  (* *clip-sec* *fps*)) ;; 32s -> 512 frames; 64s -> 1024 frames
(define *chunk-frames* 64)                   ;; exact causal chunk size (multiple of 4)
(define *pred-layers*  (max 3 (min 6 (inexact->exact (cli-num "--pred-layers" 4)))))
(define *s1-k*         (max 1 (min 16 (inexact->exact (cli-num "--s1-k" (if *smoke?* 4 8))))))
(define *s2-k*         (max 1 (min 16 (inexact->exact (cli-num "--s2-k" (if *smoke?* 4 8))))))
(define *s3-k*         (max 1 (min 16 (inexact->exact (cli-num "--s3-k" (if *smoke?* 4 6))))))
(define *s4-k*         (max 1 (min 16 (inexact->exact (cli-num "--s4-k" (min 3 (- (// *clip-frames* 256) 1)))))))
(define *n-train*      (inexact->exact (cli-num "--n-train" (if *smoke?* 8 16))))
(define *n-test*       (inexact->exact (cli-num "--n-test"  (if *smoke?* 4 8))))
(define *steps*        (inexact->exact (cli-num "--steps"   (if *smoke?* 28 50))))
(define *lr*           (cli-num "--lr" 0.004))
(define *reg-weight*   (cli-num "--reg-weight" 4.0))
(define *seed*         (inexact->exact (cli-num "--seed" 42)))

(torch-manual-seed! *seed*)

(define *device*
  (cond
    (*force-cpu?* 'cpu)
    ((torch-cuda-available?) 'cuda)
    ((torch-xpu-available?) 'xpu)
    (else 'cpu)))

(define (fmt x digits)
  (let* ((s  (expt 10.0 digits))
         (v  (inexact->exact (round (* (abs x) s))))
         (ip (quotient v (inexact->exact s)))
         (fp (remainder v (inexact->exact s)))
         (fs (let loop ((str (number->string fp)))
               (if (< (string-length str) digits)
                   (loop (string-append "0" str))
                   str))))
    (string-append (if (< x 0.0) "-" "") (number->string ip) "." fs)))

(define (count-params mod)
  (let ((acc 0))
    (for-each (lambda (p) (set! acc (+ acc (p 'numel)))) (mod 'parameters))
    acc))

;; ==================== Multi-Timescale 256x256 @ 16 Hz Video Generator ====================
;; Precomputed [-1, 1] x [-1, 1] spatial coordinate grids on target device for fast rendering!

(define *H* 256)
(define *W* 256)
(define *lin*  ((tensor-linspace -1.0 1.0 *H* 'device *device*) 'to 'float32))
(define *gx*   ((*lin* 'reshape (list 1 1 *W*)) 'expand (list 1 *H* *W*))) ;; [1, H, W]
(define *gy*   ((*lin* 'reshape (list 1 *H* 1)) 'expand (list 1 *H* *W*))) ;; [1, H, W]
(define *pi2*  6.283185307179586)

(define (sample-clip-params n-clips)
  "Sample initial conditions for `n-clips` independent multi-timescale visual episodes."
  (let lp ((i 0) (acc '()))
    (if (>= i n-clips)
        (reverse acc)
        (let* ((r (lambda (lo hi) (+ lo (* (- hi lo) ((tensor-rand '(1)) 'item)))))
               (d (make-dict)))
          ;; Fast scale (4 Hz): orbiting bright cyan satellite
          (dict-set! d 'fast-ph (r 0.0 *pi2*))
          (dict-set! d 'fast-w  (r 4.5 7.5))      ;; ~0.7-1.2 Hz angular freq
          (dict-set! d 'fast-cx (r -0.35 0.35))
          (dict-set! d 'fast-cy (r -0.35 0.35))
          ;; Medium scale (1 Hz): bouncing orange disc (triangle-wave elastic reflection in [-0.75, 0.75])
          (dict-set! d 'med-px  (r 0.0 3.0))
          (dict-set! d 'med-py  (r 0.0 3.0))
          (dict-set! d 'med-vx  (r 0.25 0.45))    ;; crosses arena every ~3.5-6s
          (dict-set! d 'med-vy  (r 0.22 0.42))
          ;; Slow mesoscale (1/4 Hz): patrolling emerald luminous beacon (~20s period)
          (dict-set! d 'slow-ph (r 0.0 *pi2*))
          (dict-set! d 'slow-w  (r 0.24 0.38))
          ;; Global macro scale (1/16 Hz): slow ambient day/night cycle (~55-75s period)
          (dict-set! d 'mac-ph  (r 0.0 *pi2*))
          (dict-set! d 'mac-w   (r 0.085 0.115))
          (lp (+ i 1) (cons d acc))))))

(define (triangle-bounce u lo hi)
  ;; Vectorized elastic bounce of phase tensor `u` in [lo, hi]
  (let* ((span (- hi lo))
         (p2   (* 2.0 span))
         (m    (u 'sub (((u 'div p2) 'floor) 'mul p2))) ;; u mod (2*span) in [0, 2*span)
         (ref  ((m 'sub span) 'abs)))
    ((ref 'neg) 'add hi)))

(define (clip-factors-at-times p ts-sec)
  "Compute exact ground-truth multi-scale state factors `[T, 8]` at timestamps `ts-sec` (`[T]` float32):
  cols 0..1: fast orbiter (x, y)
  cols 2..3: medium bouncer (x, y)
  cols 4..5: slow beacon (x, y)
  cols 6..7: global macro ambient phase (cos, sin)"
  (let* ((fa  ((ts-sec 'mul (dict-ref p 'fast-w)) 'add (dict-ref p 'fast-ph)))
         (fx  (((fa 'cos) 'mul 0.26) 'add (dict-ref p 'fast-cx)))
         (fy  (((fa 'sin) 'mul 0.26) 'add (dict-ref p 'fast-cy)))
         (mx  (triangle-bounce ((ts-sec 'mul (dict-ref p 'med-vx)) 'add (dict-ref p 'med-px)) -0.72 0.72))
         (my  (triangle-bounce ((ts-sec 'mul (dict-ref p 'med-vy)) 'add (dict-ref p 'med-py)) -0.72 0.72))
         (sa  ((ts-sec 'mul (dict-ref p 'slow-w)) 'add (dict-ref p 'slow-ph)))
         (sx  ((sa 'cos) 'mul 0.58))
         (sy  ((sa 'sin) 'mul 0.58))
         (ma  ((ts-sec 'mul (dict-ref p 'mac-w)) 'add (dict-ref p 'mac-ph)))
         (mc  (ma 'cos))
         (ms  (ma 'sin)))
    (tensor-stack (list fx fy mx my sx sy mc ms) 1)))

(define (render-video-slice p t-start t-end)
  "Vectorized renderer for frames `[t-start, t-end)` at 16 Hz -> `[1, T, 3, 256, 256]` on `*device*`."
  (no-grad
    (let* ((T   (- t-end t-start))
           (ts  (((tensor-arange t-start t-end 1 'device *device*) 'to 'float32) 'div (exact->inexact *fps*)))
           (fac (clip-factors-at-times p ts)) ;; [T, 8]
           (fx  ((fac 'select 1 0) 'reshape (list T 1 1)))
           (fy  ((fac 'select 1 1) 'reshape (list T 1 1)))
           (mx  ((fac 'select 1 2) 'reshape (list T 1 1)))
           (my  ((fac 'select 1 3) 'reshape (list T 1 1)))
           (sx  ((fac 'select 1 4) 'reshape (list T 1 1)))
           (sy  ((fac 'select 1 5) 'reshape (list T 1 1)))
           (mc  ((fac 'select 1 6) 'reshape (list T 1 1)))
           (ms  ((fac 'select 1 7) 'reshape (list T 1 1)))
           ;; 1. Global macro day/night color-temperature background (1/16 Hz)
           (bg-r (((mc 'mul 0.22) 'add 0.28) 'expand (list T *H* *W*)))
           (bg-g (((ms 'mul 0.16) 'add 0.24) 'expand (list T *H* *W*)))
           (bg-b ((((mc 'neg) 'mul 0.22) 'add 0.34) 'expand (list T *H* *W*)))
           ;; 2. Slow mesoscale emerald luminous beacon (1/4 Hz, sigma ~ 0.24)
           (sd2  ((((*gx* 'sub sx) 'pow 2) 'add ((*gy* 'sub sy) 'pow 2)) 'mul -8.5))
           (sb   (sd2 'exp))
           ;; 3. Medium-scale bouncing orange disc (1 Hz, sharp disc)
           (md2  ((((*gx* 'sub mx) 'pow 2) 'add ((*gy* 'sub my) 'pow 2)) 'mul -42.0))
           (mb   (md2 'exp))
           ;; 4. Fast orbiting bright cyan/white satellite (4 Hz, compact sharp disc)
           (fd2  ((((*gx* 'sub fx) 'pow 2) 'add ((*gy* 'sub fy) 'pow 2)) 'mul -140.0))
           (fb   (fd2 'exp))
           ;; Compose RGB in [0, 1]
           (r    ((((bg-r 'add (sb 'mul 0.18)) 'add (mb 'mul 0.92)) 'add (fb 'mul 0.35)) 'clamp 0.0 1.0))
           (g    ((((bg-g 'add (sb 'mul 0.68)) 'add (mb 'mul 0.42)) 'add (fb 'mul 0.95)) 'clamp 0.0 1.0))
           (b    ((((bg-b 'add (sb 'mul 0.32)) 'add (mb 'mul 0.10)) 'add (fb 'mul 1.00)) 'clamp 0.0 1.0))
           (rgb  (tensor-stack (list r g b) 1))) ;; [T, 3, H, W]
      (jepa.State 'video (rgb 'unsqueeze 0) 'period (/ 1.0 *fps*)))))

;; ==================== Exact Causal Streaming Encoder Across Arbitrary Clip Lengths ====================
;; Streams 64-frame (4s) chunks of rendered 256x256 video directly through frozen Stage 0..target-1
;; without ever holding a full 512–1024 frame 256x256 RGB tensor in RAM/VRAM!

(define (stream-encode-clip-up-to hjepa target-stage p total-frames)
  "Stream-render a `total-frames`-long 256x256@16Hz clip in exact causal 64-frame chunks through
frozen Stage 0 (`SpatioTemporal4x4x4Encoder`), then encode frozen stages `1 .. target-stage - 1`,
returning the exact `State` input for `target-stage` with O(1) memory!"
  (no-grad
    (let* ((lv0  (hjepa 'level 0))
           (enc0 (field lv0 'encoder))
           (per0 (enc0 'output-period (/ 1.0 *fps*)))
           (s0-chunks '()))
      ;; Exact causal streaming through Stage 0 encoder (carrying 4-frame post-Spatial1 tail!)
      (let loop ((pos 0) (tail #f))
        (when (< pos total-frames)
          (let* ((end   (min total-frames (+ pos *chunk-frames*)))
                 (v-st  (render-video-slice p pos end))
                 (h1    (enc0 '%spatial1 (v-st 'get 'video)))
                 (h1-T  (h1 'size 1))
                 (out-c (enc0 '%temporal-and-spatial2 h1 tail))
                 (ntail (h1 'slice 1 (- h1-T 4) h1-T)))
            (set! s0-chunks (cons out-c s0-chunks))
            (loop end ntail))))
      (let ((cur (jepa.State 's (tensor-cat (reverse s0-chunks) 1) 'period per0)))
        ;; Pass through frozen stages 1 .. target-stage - 1
        (for* (i 1 target-stage)
          (let ((lv-i (hjepa 'level i)))
            (set! cur (lv-i 'encode cur))))
        cur))))

;; ==================== Build 4-Stage 4x4x4 Spatiotemporal Video H-JEPA ====================

(define *stage-chs*   '(16 20 24 24))
(define *stage-ks*    (list *s1-k* *s2-k* *s3-k* *s4-k*))
(define *stage-names* '("Stage 1 (4 Hz, 64x64)"
                        "Stage 2 (1 Hz, 16x16)"
                        "Stage 3 (1/4 Hz, 4x4)"
                        "Stage 4 (1/16 Hz, 1x1)"))

(define hjepa
  (jepa.build-video-hjepa-4x4x4
    'in-channels   3
    'channels      *stage-chs*
    'pred-layers   *pred-layers*
    'rollout-steps *stage-ks*
    'reg-weight    *reg-weight*
    'num-slices    64
    'spatial-mode  'per-position
    'stop-grad-target? #f
    'device        *device*))

(println "=========================================================================================")
(println "  4-Stage 4x4x4 Spatiotemporal Video Hierarchical JEPA (256x256 @ 16 Hz)")
(println (format "  device=~a | clip=~as (~a frames) | channels=~a | pred-layers=~a | AR-K=~a"
                 *device* *clip-sec* *clip-frames* *stage-chs* *pred-layers* *stage-ks*))
(println (format "  SVReg lambda=~a | train-clips=~a | test-clips=~a | steps/stage=~a"
                 *reg-weight* *n-train* *n-test* *steps*))
(println "=========================================================================================")
(for* (i 0 4)
  (let ((lv (hjepa 'level i)))
    (println (format "  ~a: params=~a | enc-stride=4x4x4 | pred-layers=~a | AR-steps=~a"
                     (list-ref *stage-names* i)
                     (count-params lv)
                     *pred-layers*
                     (list-ref *stage-ks* i)))))
(println "")

(define *train-params* (sample-clip-params *n-train*))
(define *test-params*  (sample-clip-params *n-test*))

;; ==================== Separate Stage-by-Stage Training (Stages 1 -> 2 -> 3 -> 4) ====================
;; Each stage trains separately with its own optimizer while lower stages are frozen!
;;   - Stage 0 (4 Hz, 64x64)   : trained on 4s–6s (64-frame -> T1=16) clips directly from 256x256 RGB
;;   - Stage 1 (1 Hz, 16x16)   : trained on 16s (256-frame -> T2=16) pre-encoded frozen Stage 0 states
;;   - Stage 2 (1/4 Hz, 4x4)   : trained on 32s–64s (512–1024-frame -> T3=8..16) frozen Stage 1 states
;;   - Stage 3 (1/16 Hz, 1x1)  : trained on 32s–64s (512–1024-frame -> T4=2..4) frozen Stage 2 states

(define *stage-pred-curves* '())
(define *t-all0* (time-ms))

;; Helper to build batched pre-encoded dataset for stage `si >= 1`
(define (build-stage-cache si params-list n-frames)
  (let ((sts (map (lambda (p) (stream-encode-clip-up-to hjepa si p n-frames)) params-list)))
    (let lp ((xs (cdr sts)) (acc (car sts)))
      (if (null? xs) acc (lp (cdr xs) (acc 'cat-batch (car xs)))))))

;; ---- Train Stage 0 (4 Hz, 64x64) separately on 64-frame (4s -> T1=16) 256x256 slices ----
(println (format "[Stage 1/4] Training ~a separately (AR K=~a, SVReg)..."
                 (list-ref *stage-names* 0) *s1-k*))
(let* ((opt0    (optim-adamw (hjepa 'stage-parameters 0) *lr* 0.9 0.999 1e-8 1e-4))
       (t0      (time-ms))
       (s0-win  (max 32 (* 4 (+ *s1-k* 4)))) ;; enough frames for K rollout steps (e.g. K=4 -> 32 frames, K=8 -> 48 frames)
       (curve   '())
       (l-first 0.0) (l-last 0.0))
  ((hjepa 'level 0) 'train!)
  (for* (st 0 *steps*)
    (let* ((p0    (list-ref *train-params* (modulo (* st 2) *n-train*)))
           (p1    (list-ref *train-params* (modulo (+ (* st 2) 1) *n-train*)))
           (off0  (* 4 (modulo (* st 11) (max 1 (// (- *clip-frames* s0-win) 4)))))
           (off1  (* 4 (modulo (+ (* st 17) 7) (max 1 (// (- *clip-frames* s0-win) 4)))))
           (clip  ((render-video-slice p0 off0 (+ off0 s0-win))
                   'cat-batch
                   (render-video-slice p1 off1 (+ off1 s0-win))))
           (ld    (hjepa 'train-stage-step! 0 opt0 clip 'rollout-steps *s1-k* 'grad-clip 2.0))
           (pl    ((dict-ref ld 'pred-loss) 'item))
           (sv    ((dict-ref ld 'svreg-loss) 'item)))
      (set! curve (append curve (list pl)))
      (when (= st 0) (set! l-first pl))
      (set! l-last pl)
      (when (or (= st 0) (= st (- *steps* 1)))
        (println (format "  step ~a/~a: pred=~a | svreg=~a | iters=~a | ~as"
                         (+ st 1) *steps* (fmt pl 4) (fmt sv 4)
                         (dict-ref ld 'num-iters) (fmt (/ (- (time-ms) t0) 1000.0) 1))))))
  ((hjepa 'level 0) 'eval!)
  (set! *stage-pred-curves* (append *stage-pred-curves* (list curve))))

;; ---- Train Stages 1, 2, 3 separately on frozen lower-stage streaming features ----
(define *stage-clip-lens*
  (list *clip-frames*
        (min *clip-frames* (max 256 (* 16 (+ *s2-k* 4)))) ;; Stage 2 (1 Hz): e.g. 16s = 256 frames
        *clip-frames*                                     ;; Stage 3 (1/4 Hz): full 32s–64s clip
        *clip-frames*))                                   ;; Stage 4 (1/16 Hz): full 32s–64s clip (>=32s!)

(for* (si 1 4)
  (let* ((sname  (list-ref *stage-names* si))
         (k-ar   (list-ref *stage-ks* si))
         (n-fr   (list-ref *stage-clip-lens* si))
         (t0     (time-ms)))
    (println (format "\n[Stage ~a/4] Pre-encoding ~a clips (~as = ~a frames) & training ~a (AR K=~a)..."
                     (+ si 1) *n-train* (// n-fr *fps*) n-fr sname k-ar))
    (let* ((cache  (build-stage-cache si *train-params* n-fr))
           (B-all  (field cache 'batch-size))
           (opt-i  (optim-adamw (hjepa 'stage-parameters si) *lr* 0.9 0.999 1e-8 1e-4))
           (mb     (cond ((= si 1) (min 4 B-all))
                         ((= si 2) (min 4 B-all))
                         (else B-all))) ;; Stage 4 uses full batch so B*T_4 >= 32 > C_4 for full-rank SVReg!
           (curve  '()))
      ((hjepa 'level si) 'train!)
      (for* (st 0 *steps*)
        (let* ((b0   (modulo (* st mb) B-all))
               (b1   (min B-all (+ b0 mb)))
               (sub  (cache 'map-tensors (lambda (_ t) (t 'slice 0 b0 b1))))
               (ld   (hjepa 'train-stage-step! si opt-i sub
                            'pre-encoded? #t 'rollout-steps k-ar 'grad-clip 2.0))
               (pl   ((dict-ref ld 'pred-loss) 'item))
               (sv   ((dict-ref ld 'svreg-loss) 'item)))
          (set! curve (append curve (list pl)))
          (when (or (= st 0) (= st (- *steps* 1)))
            (println (format "  step ~a/~a: pred=~a | svreg=~a | iters=~a | in=~a | ~as"
                             (+ st 1) *steps* (fmt pl 4) (fmt sv 4)
                             (dict-ref ld 'num-iters) (sub 'shape 's)
                             (fmt (/ (- (time-ms) t0) 1000.0) 1))))))
      ((hjepa 'level si) 'eval!)
      (set! *stage-pred-curves* (append *stage-pred-curves* (list curve))))))

;; ==================== Held-Out Multi-Scale Evaluation on Full 32s–64s Clips ====================
(println (format "\n[Eval] Encoding ~a train & ~a held-out test clips (~as = ~a frames @ 16 Hz) across all 4 stages..."
                 *n-train* *n-test* *clip-sec* *clip-frames*))

(define (encode-dataset-all-stages params-list)
  ;; Returns list of 4 batched `State`s `(S0 S1 S2 S3)` for all clips in `params-list`
  (no-grad
    (let* ((s0-list (map (lambda (p) (stream-encode-clip-up-to hjepa 1 p *clip-frames*)) params-list))
           (cat-b   (lambda (lst)
                      (let lp ((xs (cdr lst)) (acc (car lst)))
                        (if (null? xs) acc (lp (cdr xs) (acc 'cat-batch (car xs)))))))
           (S0      (cat-b s0-list))
           (S1      ((hjepa 'level 1) 'encode S0))
           (S2      ((hjepa 'level 2) 'encode S1))
           (S3      ((hjepa 'level 3) 'encode S2)))
      (list S0 S1 S2 S3))))

(define *tr-embs* (encode-dataset-all-stages *train-params*))
(define *te-embs* (encode-dataset-all-stages *test-params*))

;; Ground-truth factor tensors aligned to each stage's causal block end times
(define (dataset-factors-for-stage params-list stage-idx)
  (no-grad
    (let* ((stride-f (expt 4 (+ stage-idx 1))) ;; 4, 16, 64, 256 frames per stage step
           (T-st     (// *clip-frames* stride-f))
           ;; Center timestamp of each causal stride block
           (ts       (((((tensor-arange 0 T-st 1) 'to 'float32) 'mul (exact->inexact stride-f))
                       'add (* 0.5 stride-f))
                      'div (exact->inexact *fps*))))
      (tensor-stack (map (lambda (p) (clip-factors-at-times p ts)) params-list) 0)))) ;; [B, T_st, 8]

;; Evaluate rollout MSE vs. persistence, SVReg collapse health, real-vs-shuffled energy,
;; and 4x4 Cross-Scale Linear Probe R^2!
(define *rollout-mses*     '())
(define *persist-mses*     '())
(define *cross-scale-r2*   '()) ;; 4 rows (stages) x 4 cols (fast, med, slow, macro)

(println "Stage                 | Shape            | Hz     | Rollout MSE (vs Pers) | E(real/shuf) | PR   | Fast/Med/Slow/Macro R^2")
(println "----------------------+------------------+--------+-----------------------+--------------+------+------------------------")

(for* (si 0 4)
  (no-grad
    (let* ((lv     (hjepa 'level si))
           (s-tr   (list-ref *tr-embs* si))
           (s-te   (list-ref *te-embs* si))
           (sh     (s-te 'shape 's))
           (T-st   (field s-te 'seq-len))
           (hz     (/ 1.0 (field s-te 'period)))
           (H-eval (min (list-ref *stage-ks* si) (- T-st 1)))
           (ctx-l  (min 2 (- T-st H-eval)))
           (s-ctx  (s-te 'slice-time 0 ctx-l))
           (s-tgt  (s-te 'slice-time ctx-l (+ ctx-l H-eval)))
           (s-pred (lv 'rollout s-ctx H-eval))
           (d-prd  (((s-pred 'get 's) 'sub (s-tgt 'get 's)) 'pow 2))
           (r-mse  ((d-prd 'mean) 'item))
           (last-c ((s-ctx 'last-step) 'get 's))
           (d-per  (((last-c 'expand ((s-tgt 'get 's) 'shape)) 'sub (s-tgt 'get 's)) 'pow 2))
           (p-mse  ((d-per 'mean) 'item))
           ;; Real vs. time-reversed/shuffled prediction energy
           (s-in   (if (= si 0) #f (list-ref *te-embs* (- si 1))))
           (e-real (let* ((p1 (lv 'predict s-te))
                          (ov (- T-st 1)))
                     ((( (p1 'slice-time 0 ov) 'sub (s-te 'slice-time 1 T-st) ) 'get 's) 'pow 2)))
           (er-val ((e-real 'mean) 'item))
           (rev-ix (tensor-arange (- T-st 1) -1 -1 'dtype 'int64 'device *device*))
           (s-rev  (s-te 'map-tensors (lambda (_ t) (tensor-index-select t 1 rev-ix))))
           (e-shuf (let* ((p2 (lv 'predict s-rev))
                          (ov (- T-st 1)))
                     ((((p2 'slice-time 0 ov) 'sub (s-rev 'slice-time 1 T-st)) 'get 's) 'pow 2)))
           (es-val ((e-shuf 'mean) 'item))
           ;; Collapse diagnostics (spatially pooled for compact PR)
           (t-tr   (((s-tr 'get 's) 'mean 4) 'mean 3)) ;; [B, T, C]
           (t-te   (((s-te 'get 's) 'mean 4) 'mean 3)) ;; [B, T, C]
           (diag   (jepa.collapse-diagnostics (t-te 'to 'cpu)))
           (pr     (dict-ref diag 'participation-ratio))
           ;; Cross-scale Ridge Probe R^2 across all 4 physical factors (fast, med, slow, macro)
           ;; Concatenate spatial mean & 2x2/quadrant features when H >= 4 for spatial localization!
           (feat-fn (lambda (st5)
                      (let* ((t  ((st5 'get 's) 'to 'cpu))
                             (B  (t 'size 0)) (T (t 'size 1)) (C (t 'size 2))
                             (H  (t 'size 3)) (W (t 'size 4))
                             (gm ((t 'mean 4) 'mean 3))) ;; [B, T, C]
                        (if (>= H 4)
                            (let* ((h2 (// H 2)) (w2 (// W 2))
                                   (q00 ((((t 'slice 3 0 h2) 'slice 4 0 w2) 'mean 4) 'mean 3))
                                   (q01 ((((t 'slice 3 0 h2) 'slice 4 w2 W) 'mean 4) 'mean 3))
                                   (q10 ((((t 'slice 3 h2 H) 'slice 4 0 w2) 'mean 4) 'mean 3))
                                   (q11 ((((t 'slice 3 h2 H) 'slice 4 w2 W) 'mean 4) 'mean 3)))
                              (tensor-cat (list gm q00 q01 q10 q11) 2))
                            gm))))
           (f-tr   (feat-fn s-tr))
           (f-te   (feat-fn s-te))
           (y-tr   (dataset-factors-for-stage *train-params* si))
           (y-te   (dataset-factors-for-stage *test-params*  si))
           (r2-row (map (lambda (c0)
                          (max 0.0 (jepa.ridge-probe-r2 f-tr (y-tr 'slice 2 c0 (+ c0 2))
                                                        f-te (y-te 'slice 2 c0 (+ c0 2))
                                                        'alpha 10.0)))
                        '(0 2 4 6))))
      (set! *rollout-mses*   (append *rollout-mses*   (list r-mse)))
      (set! *persist-mses*   (append *persist-mses*   (list p-mse)))
      (set! *cross-scale-r2* (append *cross-scale-r2* (list r2-row)))
      (println (format "~a | ~a | ~a | ~a (vs ~a) | ~a / ~a | ~a | ~a / ~a / ~a / ~a"
                       (list-ref *stage-names* si) sh (fmt hz 4)
                       (fmt r-mse 3) (fmt p-mse 3)
                       (fmt er-val 3) (fmt es-val 3)
                       (fmt pr 1)
                       (fmt (list-ref r2-row 0) 2) (fmt (list-ref r2-row 1) 2)
                       (fmt (list-ref r2-row 2) 2) (fmt (list-ref r2-row 3) 2))))))

(println (format "\nTotal elapsed: ~as" (fmt (/ (- (time-ms) *t-all0*) 1000.0) 1)))

;; ==================== Build 4-Panel Dark-Theme Scientific Figure ====================

;; Panel 1: 6 RGB frames from a held-out 64s test clip across timescales
(define strip-rgb
  (no-grad
    (let* ((p0   (car *test-params*))
           (idxs (list 0 4 32 128 320 (min (- *clip-frames* 1) 768)))
           (ims  (map (lambda (ti)
                        (let* ((v  (((render-video-slice p0 ti (+ ti 1)) 'get 'video) 'to 'cpu))
                               (im ((v 'select 0 0) 'select 0 0))) ;; [3, 256, 256]
                          (nn-pad im '(4 4 4 4) 'constant 0.08)))
                      idxs))
           (row0 (tensor-cat (list (list-ref ims 0) (list-ref ims 1) (list-ref ims 2)) 2))
           (row1 (tensor-cat (list (list-ref ims 3) (list-ref ims 4) (list-ref ims 5)) 2))
           (grid (tensor-cat (list row0 row1) 1))) ;; [3, H, W]
      (((grid 'transpose 0 1) 'transpose 1 2) 'contiguous))))

(plt.use-style 'dark)
(define fa   (plt.subplots 2 2 'figsize '(14.2 9.4) 'dpi 100))
(define fig  (car fa))
(define axes (cadr fa))
(define r0   (car axes))
(define r1   (cadr axes))

;; Panel 1: Multi-Timescale 256x256 @ 16 Hz Video Frames
(let ((ax (list-ref r0 0)))
  (ax 'imshow strip-rgb)
  (ax 'set-title! "1. Multi-Timescale 256x256 @ 16 Hz Scenario (t = 0s, 0.25s, 2s / 8s, 20s, 48s)")
  (ax 'set-xlabel! "Fast cyan orbiter (4Hz) + Med orange bouncer (1Hz) + Slow green beacon (1/4Hz) + Macro sky (1/16Hz)")
  (ax 'set-ylabel! "RGB frames"))

;; Panel 2: Stage-by-Stage Separate Training Curves
(let* ((ax     (list-ref r0 1))
       (xs     (let lp ((i 1) (acc '()))
                 (if (> i *steps*) (reverse acc) (lp (+ i 1) (cons (* 1.0 i) acc)))))
       (colors '("#4cc9f0" "#06d6a0" "#ffd166" "#f77f00")))
  (for* (si 0 4)
    (ax 'plot xs (list-ref *stage-pred-curves* si)
              'lw 2.2 'color (list-ref colors si)
              'label (format "~a (K=~a)" (list-ref *stage-names* si) (list-ref *stage-ks* si))))
  (ax 'set-title! "2. Stage-by-Stage CTP-JEPA Prediction Loss (SVReg, Trained Separately)")
  (ax 'set-xlabel! "Stage training step")
  (ax 'set-ylabel! "Multi-step autoregressive MSE")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-right))

;; Panel 3: Held-Out Open-Loop Rollout MSE vs. Persistence Baseline
(let* ((ax  (list-ref r1 0))
       (x1  '(0.82 1.82 2.82 3.82))
       (x2  '(1.18 2.18 3.18 4.18)))
  (ax 'bar x1 *persist-mses* 'width 0.34 'color "#ef476f" 'alpha 0.85 'label "Persistence baseline")
  (ax 'bar x2 *rollout-mses* 'width 0.34 'color "#06d6a0" 'alpha 0.90 'label "Learned Causal Conv Predictor")
  (ax 'set-title! "3. Held-Out Multi-Step Open-Loop Rollout MSE by Stage")
  (ax 'set-xlabel! "Stage (1: 4Hz 64x64, 2: 1Hz 16x16, 3: 1/4Hz 4x4, 4: 1/16Hz 1x1)")
  (ax 'set-ylabel! "Rollout MSE (lower is better)")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-right))

;; Panel 4: Cross-Scale Linear Probe R^2 Heatmap (4 Stages x 4 Timescale Factors)
(let* ((ax  (list-ref r1 1))
       (mat (tensor *cross-scale-r2* 'dtype 'float32)))
  (ax 'heatmap mat 'cmap 'viridis 'vmin 0.0 'vmax 1.0 'annot? #t
               'xticklabels '("Fast (4Hz)" "Med (1Hz)" "Slow (1/4Hz)" "Macro (1/16Hz)")
               'yticklabels '("S1: 4Hz 64x64" "S2: 1Hz 16x16" "S3: 1/4Hz 4x4" "S4: 1/16Hz 1x1"))
  (ax 'set-title! "4. Cross-Scale Representation Readout R^2 (4 Stages x 4 Timescales)")
  (ax 'set-xlabel! "Ground-truth physical factor")
  (ax 'set-ylabel! "Hierarchy stage"))

(fig 'suptitle! (format "4-Stage 4x4x4 Spatiotemporal Video H-JEPA (256x256@16Hz, ~as clips, SVReg, ~a-layer Conv Pred)"
                        *clip-sec* *pred-layers*))

(if *smoke?*
    (begin
      (fig 'savefig "/tmp/video_hjepa_4x4x4_demo.png")
      (println "[video_hjepa_4x4x4_demo] Saved /tmp/video_hjepa_4x4x4_demo.png"))
    (fig 'show 'controls? #t 'block? #t))
