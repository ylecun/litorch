;; ============================================================================
;; examples/deep-learning/diffusion_gui_demo.scm
;; Interactive Drawing Pad, Live Training, Recording & Vector-Field Studio
;; for Diffusion, Flow Matching, Consistency, DAE & Scalar EBMs
;; ============================================================================
;;
;; Interactive Qt 6 laboratory combining:
;;   LEFT PANEL — Interactive 2D Data Manifold Drawing Pad & Controls:
;;     - Left-click / drag to sketch arbitrary 2D curves or spray training samples
;;     - Right-click / drag (or Eraser tool) to erase points
;;     - One-click presets: Unit Circle, Two Moons, Spiral, Figure-8, 4 Clusters
;;     - Network architecture selector: Depth (1..4 layers), Width (16..128), Activation (SiLU/Tanh/GELU/ReLU/ELU)
;;     - Live "Train / Pause" and "Restart Training" buttons + progress & per-model losses
;;     - Recording / Export: filename prefix + PNG Snapshots per tick, GIF Animation, or native MP4 Video
;;     - Live Time / Noise slider `t` to scrub time-varying vector fields mid-training
;;
;;   RIGHT PANEL — Live 2x3 Square-Aspect Energy Landscape & Vector-Field Dashboard:
;;     (0,0) Scalar EBM (MLPEBM + DSM)    : Energy E(x) contours + conservative -grad_x E quiver + Langevin
;;     (0,1) DenoisingAutoencoder (DAE)   : Manifold energy 0.5||D(x)-x||^2 + Tweedie score quiver + Walk-Jump
;;     (0,2) DDPM / DDIM (Cosine, v-pred) : Score magnitude + learned score s(x, t) quiver + DDIM-12 paths
;;     (1,0) EDMDiffusion (Karras Heun)   : Score magnitude + EDM score s(x, sigma(t)) quiver + Heun-14 paths
;;     (1,1) FlowMatching (OT-CFM)        : ||v(x,t)|| or exact log p(x) + velocity v(x,t) quiver + ODE paths
;;     (1,2) ConsistencyModel (1-Step)    : Jump energy 0.5||f(x,sigma)-x||^2 + 1-step jump quiver + samples
;;
;; Usage:
;;   ./litorch examples/deep-learning/diffusion_gui_demo.scm                   ; Interactive Studio (live training)
;;   ./litorch examples/deep-learning/diffusion_gui_demo.scm --dataset moons   ; Start with Two Moons preset
;;   ./litorch examples/deep-learning/diffusion_gui_demo.scm --no-autostart    ; Open paused so you can draw first
;;   ./litorch examples/deep-learning/diffusion_gui_demo.scm --steps 240       ; Target training steps
;;   ./litorch examples/deep-learning/diffusion_gui_demo.scm --save out.png    ; Headless train & save PNG
;;   ./litorch examples/deep-learning/diffusion_gui_demo.scm --smoke-test      ; Headless GUI + recording test
;;   ./litorch examples/deep-learning/diffusion_gui_demo.scm --device cuda     ; Use an NVIDIA GPU (auto picks the best backend)

(import "nnlib" as 'nn)
(import "diffusion" as 'diff)
(import "plot" as 'plt)
(import "gui" as 'gui)

(define *ffmpeg-bin*
  (if (regular-file? ".opt/ffmpeg/bin/ffmpeg") ".opt/ffmpeg/bin/ffmpeg" "ffmpeg"))
(define *python-bin*
  (if (eq? (os-platform) 'windows) "python" "python3"))
(define *smoke-dir*
  (string-append (system-temp-dir) "/litorch_diffusion_smoke"))

;; ==================== CLI Arguments ====================

(define (%arg-val args flag default-val)
  (let loop ((xs args))
    (cond
      ((null? xs) default-val)
      ((and (equal? (car xs) flag) (pair? (cdr xs))) (cadr xs))
      (else (loop (cdr xs))))))

(define *smoke-test?*   (and (member "--smoke-test" *args*) #t))
(define *no-autostart?* (and (member "--no-autostart" *args*) #t))
(define *save-path*     (%arg-val *args* "--save" #f))
(define *init-preset*   (%arg-val *args* "--dataset" "circle"))
(define *target-steps*  (let ((s (string->number (%arg-val *args* "--steps" "200"))))
                          (if (and s (>= s 10)) (inexact->exact (round s)) 200)))
(define *device-name*   (%arg-val *args* "--device" "auto"))
(define *device*
  (if (equal? *device-name* "auto")
      (torch-default-device)
      (string->symbol *device-name*)))
(unless (memq *device* (torch-devices))
  (error (format "Unsupported device '~a'. Available: ~a" *device-name* (torch-devices))))

(torch-manual-seed! 42)

(define *pi* 3.141592653589793)
(define (fmt2 x) (/ (round (* x 100.0)) 100.0))
(define (fmt3 x) (/ (round (* x 1000.0)) 1000.0))
(define (clamp-val v lo hi) (max lo (min hi v)))

(define (%demo-dirname path)
  (let loop ((i (- (string-length path) 1)))
    (cond ((< i 0) "")
          ((or (eq? (string-ref path i) #\/) (eq? (string-ref path i) #\\))
           (substring path 0 i))
          (else (loop (- i 1))))))

(define (%demo-slash-path s)
  (let loop ((i 0) (chars '()))
    (if (>= i (string-length s))
        (string-join (reverse chars) "")
        (let ((c (string-ref s i)))
          (loop (+ i 1)
                (cons (if (eq? c #\\) "/" (substring s i (+ i 1))) chars))))))

(define (pad4 n)
  (let ((s (number->string (inexact->exact (round n)))))
    (cond ((< (string-length s) 2) (string-append "000" s))
          ((< (string-length s) 3) (string-append "00" s))
          ((< (string-length s) 4) (string-append "0" s))
          (else s))))

(define (repeat-fn n fn)
  (let loop ((i 0))
    (when (< i n) (fn i) (loop (+ i 1)))))

;; ==================== Drawing Pad & Dataset State ====================

(define *lim*           2.0)
(define *pad-size*      288)
(define *data-pts*      '())       ; list of `(x . y)` in [-lim, lim]^2
(define *data-tensor*   #f)        ; cached `[N, 2]` float32 tensor
(define *data-dirty?*   #t)
(define *max-pts*       2400)
(define *jitter*        0.03)
(define *draw-tool*     'curve)    ; 'curve | 'spray | 'erase
(define *preset-name*   "Unit Circle")

(define (px->wx px) (- (* (/ (* 1.0 px) *pad-size*) (* 2.0 *lim*)) *lim*))
(define (py->wy py) (- *lim* (* (/ (* 1.0 py) *pad-size*) (* 2.0 *lim*))))
(define (wx->px wx) (* (/ (+ wx *lim*) (* 2.0 *lim*)) *pad-size*))
(define (wy->py wy) (* (/ (- *lim* wy) (* 2.0 *lim*)) *pad-size*))

(define (rebuild-data-tensor!)
  (when *data-dirty?*
    (let ((n (length *data-pts*)))
      (if (> n 0)
          (setq *data-tensor*
                (tensor (map (lambda (p) (list (* 1.0 (car p)) (* 1.0 (cdr p)))) *data-pts*)
                        'dtype 'float32 'device *device*))
          (setq *data-tensor* #f)))
    (setq *data-dirty?* #f)))

(define (add-point! wx wy)
  (when (and (>= wx (- *lim*)) (<= wx *lim*) (>= wy (- *lim*)) (<= wy *lim*))
    (setq *data-pts* (cons (cons wx wy) *data-pts*)
          *data-dirty?* #t)
    (when (> (length *data-pts*) *max-pts*)
      (let loop ((xs *data-pts*) (k 0) (acc '()))
        (if (or (null? xs) (>= k *max-pts*))
            (setq *data-pts* (reverse acc))
            (loop (cdr xs) (+ k 1) (cons (car xs) acc)))))))

(define (add-stroke-segment! x0 y0 x1 y1)
  (let* ((dx (- x1 x0))
         (dy (- y1 y0))
         (d  (sqrt (+ (* dx dx) (* dy dy))))
         (n  (max 1 (inexact->exact (ceiling (/ d 0.045))))))
    (repeat-fn (+ n 1) (lambda (k)
      (let ((u (/ (* 1.0 k) n)))
        (add-point! (+ x0 (* u dx)) (+ y0 (* u dy))))))))

(define (spray-points! wx wy)
  (let ((spread (max 0.08 (* 2.5 *jitter*))))
    (repeat-fn 8 (lambda (_)
      (let ((ox (* spread ((tensor-randn '(1)) 'item)))
            (oy (* spread ((tensor-randn '(1)) 'item))))
        (add-point! (clamp-val (+ wx ox) (- *lim*) *lim*)
                    (clamp-val (+ wy oy) (- *lim*) *lim*)))))))

(define (erase-near! wx wy radius)
  (let ((r2 (* radius radius)))
    (setq *data-pts*
          (filter (lambda (p)
                    (let ((dx (- (car p) wx)) (dy (- (cdr p) wy)))
                      (> (+ (* dx dx) (* dy dy)) r2)))
                  *data-pts*)
          *data-dirty?* #t)))

(define (load-preset! name)
  (setq *data-pts* '() *data-dirty?* #t)
  (cond
    ((or (equal? name "moons") (equal? name "Two Moons"))
     (setq *preset-name* "Two Moons")
     (let ((n 160))
       (repeat-fn n (lambda (i)
         (let* ((t (* *pi* (/ (* 1.0 i) (- n 1))))
                (x1 (* 0.85 (- (cos t) 0.5)))
                (y1 (* 0.85 (- (sin t) 0.15)))
                (x2 (* 0.85 (- 0.5 (cos t))))
                (y2 (* 0.85 (- 0.15 (sin t)))))
           (add-point! x1 y1)
           (add-point! x2 y2))))))
    ((or (equal? name "spiral") (equal? name "Spiral"))
     (setq *preset-name* "Spiral")
     (let ((n 320))
       (repeat-fn n (lambda (i)
         (let* ((u (/ (* 1.0 i) (- n 1)))
                (t (* 3.2 *pi* u))
                (r (+ 0.18 (* 1.38 u))))
           (add-point! (* r (cos t)) (* r (sin t))))))))
    ((or (equal? name "figure8") (equal? name "Figure-8"))
     (setq *preset-name* "Figure-8")
     (let ((n 320))
       (repeat-fn n (lambda (i)
         (let* ((t (* 2.0 *pi* (/ (* 1.0 i) n)))
                (x (* 1.45 (sin t)))
                (y (* 1.35 (sin t) (cos t))))
           (add-point! x y))))))
    ((or (equal? name "clusters") (equal? name "4 Clusters"))
     (setq *preset-name* "4 Clusters")
     (for-each
       (lambda (c)
         (repeat-fn 75 (lambda (_)
           (let ((ox (* 0.16 ((tensor-randn '(1)) 'item)))
                 (oy (* 0.16 ((tensor-randn '(1)) 'item))))
             (add-point! (+ (car c) ox) (+ (cdr c) oy))))))
       '((-1.05 . -1.05) (1.05 . -1.05) (-1.05 . 1.05) (1.05 . 1.05))))
    (else
     (setq *preset-name* "Unit Circle")
     (let ((n 300))
       (repeat-fn n (lambda (i)
         (let ((t (* 2.0 *pi* (/ (* 1.0 i) n))))
           (add-point! (cos t) (sin t))))))))
  (rebuild-data-tensor!))

(define (sample-training-batch b)
  (rebuild-data-tensor!)
  (if (not *data-tensor*)
      #f
      (let* ((n   (*data-tensor* 'size 0))
             (idx ((tensor-randint 0 n (list b) 'device *device*) 'to 'int64))
             (pts (*data-tensor* 'index-select 0 idx)))
        (if (> *jitter* 0.0)
            (pts 'add ((tensor-randn (list b 2) 'device *device*) 'mul *jitter*))
            pts))))

(load-preset! *init-preset*)

;; ==================== Configurable Network Architecture ====================

(define *arch-depth* 2)       ; 1..4 hidden layers / residual blocks
(define *arch-width* 64)      ; 16..128 hidden units
(define *arch-act*   'silu)   ; 'silu | 'tanh | 'gelu | 'relu | 'elu

(define (make-nn-act act-sym)
  (cond ((eq? act-sym 'tanh) (nn.Tanh))
        ((eq? act-sym 'gelu) (nn.GELU))
        ((eq? act-sym 'relu) (nn.ReLU))
        ((eq? act-sym 'elu)  (nn.ELU))
        (else                (nn.SiLU))))

(define (build-scalar-ebm depth width act-sym)
  (let ((layers (let loop ((k 0) (in-d 2) (acc '()))
                  (if (>= k depth)
                      (reverse (cons (nn.Linear in-d 1) acc))
                      (loop (+ k 1) width
                            (cons (make-nn-act act-sym) (cons (nn.Linear in-d width) acc)))))))
    (nn.MLPEBM (apply nn.Sequential layers))))

(define (build-time-mlp depth width act-sym)
  (diff.TimeCondMLP 2 'hidden width 'depth depth 'time-dim (max 16 (min 64 width)) 'act act-sym))

;; ==================== All 6 Generative Models & Optimizers ====================

(define *scalar-ebm* #f) (define *ebm-vf* #f) (define *dsm-loss* #f) (define *opt-ebm* #f)
(define *dae*        #f) (define *opt-dae* #f)
(define *ddpm*       #f) (define *opt-ddpm* #f)
(define *edm*        #f) (define *opt-edm* #f)
(define *fm*         #f) (define *opt-fm* #f)
(define *cm*         #f) (define *opt-cm* #f)

(define *step-count*     0)
(define *training?*      #f)
(define *last-losses*    (make-dict))
(define *fm-logp-Z*      #f)
(define *fm-logp-step*   -1)

(define (init-all-models!)
  (let ((dp *arch-depth*)
        (wd *arch-width*)
        (ac *arch-act*))
    (setq *scalar-ebm* (build-scalar-ebm dp wd ac)
          *ebm-vf*     (diff.EnergyGradientEBM *scalar-ebm*)
          *dsm-loss*   (diff.DenoisingScoreMatchingLoss *scalar-ebm* 'sigma 0.25)
          *dae*        (diff.DenoisingAutoencoder (build-time-mlp dp wd ac) 'sigma 0.25))
    (setq *ddpm*     (diff.DDPM (build-time-mlp dp wd ac)
                                'num-steps 60 'schedule 'cosine 'pred-type 'v))
    (setq *edm*     (diff.EDMDiffusion (build-time-mlp dp wd ac)
                                       'sigma-min 0.01 'sigma-max 4.0 'sigma-data 0.7))
    (setq *fm*     (diff.FlowMatching (build-time-mlp dp wd ac)
                                      'path 'ot-cfm 'sigma-min 0.001))
    (setq *cm*     (diff.ConsistencyModel (build-time-mlp dp wd ac)
                                          'sigma-min 0.002 'sigma-max 2.2 'sigma-data 0.7
                                          'num-scales 10 'ema-decay 0.94))
    ;; Move every network and its buffers before constructing optimizers so
    ;; each optimizer owns references to the device-resident parameters.
    (for-each (lambda (m) (m 'to! *device*))
              (list *ebm-vf* *dae* *ddpm* *edm* *fm* *cm*))
    (setq *opt-ebm*  (optim-adam (*scalar-ebm* 'parameters) 0.005)
          *opt-dae*  (optim-adam (*dae* 'parameters) 0.003)
          *opt-ddpm* (optim-adam (*ddpm* 'parameters) 0.004)
          *opt-edm*  (optim-adam (*edm* 'parameters) 0.003)
          *opt-fm*   (optim-adam (*fm* 'parameters) 0.004)
          *opt-cm*   (optim-adam (*cm* 'parameters) 0.004))
    (setq *step-count*   0
          *fm-logp-Z*    #f
          *fm-logp-step* -1)
    (for-each (lambda (k) (dict-set! *last-losses* k 0.0)) '(ebm dae ddpm edm fm cm))))

(define (train-n-steps! n)
  (let ((ok? #t))
    (repeat-fn n (lambda (_)
      (let ((batch (sample-training-batch 128)))
        (if (not batch)
            (setq ok? #f)
            (begin
              (*opt-ebm* 'zero-grad!)
              (let ((l (*dsm-loss* 'loss batch)))
                (l 'backward!) (*opt-ebm* 'step!)
                (dict-set! *last-losses* 'ebm (l 'item)))
              (*opt-dae* 'zero-grad!)
              (let ((l (*dae* 'loss batch)))
                (l 'backward!) (*opt-dae* 'step!)
                (dict-set! *last-losses* 'dae (l 'item)))
              (*opt-ddpm* 'zero-grad!)
              (let ((l (*ddpm* 'loss batch)))
                (l 'backward!) (*opt-ddpm* 'step!)
                (dict-set! *last-losses* 'ddpm (l 'item)))
              (*opt-edm* 'zero-grad!)
              (let ((l (*edm* 'loss batch)))
                (l 'backward!) (*opt-edm* 'step!)
                (dict-set! *last-losses* 'edm (l 'item)))
              (*opt-fm* 'zero-grad!)
              (let ((l (*fm* 'loss batch)))
                (l 'backward!) (*opt-fm* 'step!)
                (dict-set! *last-losses* 'fm (l 'item)))
              (*opt-cm* 'zero-grad!)
              (let ((l (*cm* 'loss batch)))
                (l 'backward!) (*opt-cm* 'step!)
                (*cm* 'update-target!)
                (dict-set! *last-losses* 'cm (l 'item)))
              (setq *step-count* (+ *step-count* 1)))))))
    ok?))

(init-all-models!)

;; ==================== Evaluation Grids & Sampling ====================

(define *ng* 24)
(define *nq* 11)

(define *g1d* (tensor-linspace (- *lim*) *lim* *ng* 'device *device*))
(define *Xg*  ((*g1d* 'view (list 1 *ng*)) 'expand (list *ng* *ng*)))
(define *Yg*  ((*g1d* 'view (list *ng* 1)) 'expand (list *ng* *ng*)))
(define *grid-pts*
  (tensor-cat (list (*Xg* 'reshape (list (* *ng* *ng*) 1))
                    (*Yg* 'reshape (list (* *ng* *ng*) 1))) 1))

(define *q1d* (tensor-linspace (- (* 0.92 *lim*)) (* 0.92 *lim*) *nq* 'device *device*))
(define *Xq*  ((*q1d* 'view (list 1 *nq*)) 'expand (list *nq* *nq*)))
(define *Yq*  ((*q1d* 'view (list *nq* 1)) 'expand (list *nq* *nq*)))
(define *qx*  (*Xq* 'reshape (list (* *nq* *nq*))))
(define *qy*  (*Yq* 'reshape (list (* *nq* *nq*))))
(define *q-pts*
  (tensor-cat (list (*qx* 'unsqueeze 1) (*qy* 'unsqueeze 1)) 1))

(define (compress-quiver uv)
  (let* ((u   (uv 'select 1 0))
         (v   (uv 'select 1 1))
         (mag ((((u 'mul u) 'add (v 'mul v)) 'add 1e-10) 'sqrt))
         (ref (max 1e-4 ((mag 'mean) 'item)))
         (sc  ((tensor-tanh (mag 'div ref)) 'div mag)))
    (cons (u 'mul sc) (v 'mul sc))))

(define (vec-log-mag uv)
  (let* ((u   (uv 'select 1 0))
         (v   (uv 'select 1 1))
         (mag ((((u 'mul u) 'add (v 'mul v)) 'add 1e-10) 'sqrt)))
    (tensor-log (mag 'add 1.0))))

(define (slider-t->sigma t-val smin smax)
  (* smin (exp (* t-val (log (/ smax smin))))))

(define (get-fm-logp-Z!)
  (when (or (not *fm-logp-Z*) (not (= *fm-logp-step* *step-count*)))
    (let ((lp (*fm* 'log-prob *grid-pts* 'steps 8 'n-proj 2)))
      (setq *fm-logp-Z*    (((lp 'detach) 'clamp -16.0 4.0) 'reshape (list *ng* *ng*))
            *fm-logp-step* *step-count*)))
  *fm-logp-Z*)

(define *n-samples* 120)
(define *n-traj*    6)

(define *ebm-res*  #f)
(define *dae-res*  #f)
(define *ddpm-res* #f)
(define *edm-res*  #f)
(define *fm-res*   #f)
(define *cm-res*   #f)

(define (resample-all!)
  (let ((ebm-inf (diff.LangevinFieldInfer *scalar-ebm* 'steps 40 'step-size 0.03
                                          'y-shape (list *n-samples* 2)
                                          'return-trajectory #t)))
    (setq *ebm-res* (ebm-inf 'infer-multi-info '())))
  (setq *dae-res*  (*dae*  'sample (list *n-samples* 2) 'steps 35 'method 'walk-jump 'return-trajectory #t))
  (setq *ddpm-res* (*ddpm* 'sample (list *n-samples* 2) 'sampler 'ddim 'steps 12 'eta 0.0 'return-trajectory #t))
  (setq *edm-res*  (*edm*  'sample (list *n-samples* 2) 'steps 14 'return-trajectory #t))
  (setq *fm-res*   (*fm*   'sample (list *n-samples* 2) 'steps 12 'solver 'heun 'return-trajectory #t))
  (setq *cm-res*   (*cm*   'sample (list *n-samples* 2) 'steps 1 'return-trajectory #t)))

;; ==================== Square-Aspect 2x3 Plot Figure ====================
;; Sized so each 2x3 cell (`430 x 378`) has an exact `310 x 310` 1:1 square plot box!

(define *t-slider*       0.35)
(define *show-samples?*  #t)
(define *show-trajs?*    #t)
(define *show-data?*     #t)
(define *show-fm-logp?*  #f)

(define *plot-w* 1306)
(define *plot-h* 800)

(plt.use-style 'dark)
(define *fa*   (plt.subplots 2 3 'figsize (list (/ *plot-w* 100.0) (/ *plot-h* 100.0)) 'dpi 100))
(define *fig*  (car *fa*))
(define *axes* (cadr *fa*))
(define *r0*   (car *axes*))
(define *r1*   (cadr *axes*))
(define *ax00* (list-ref *r0* 0))
(define *ax01* (list-ref *r0* 1))
(define *ax02* (list-ref *r0* 2))
(define *ax10* (list-ref *r1* 0))
(define *ax11* (list-ref *r1* 1))
(define *ax12* (list-ref *r1* 2))

(define (draw-overlays! ax res sample-color traj-color)
  (when *show-data?*
    (rebuild-data-tensor!)
    (when *data-tensor*
      (let* ((n   (*data-tensor* 'size 0))
             (vis (if (> n 300)
                      (let* ((step (max 1 (quotient n 300)))
                             (idx  ((tensor-arange 0 n step) 'to 'int64)))
                        (*data-tensor* 'index-select 0 idx))
                      *data-tensor*)))
        (ax 'scatter (vis 'select 1 0) (vis 'select 1 1)
                     'color "#f8fafc" 's 8.0 'alpha 0.72))))
  (when (and *show-trajs?* res (dict-ref res 'trajectory #f))
    (let* ((traj  (dict-ref res 'trajectory))
           (nt    (length traj))
           (stack (tensor-stack traj 0)))
      (when (> nt 1)
        (repeat-fn (min *n-traj* (stack 'size 1)) (lambda (p)
          (let* ((px ((stack 'select 1 p) 'select 1 0))
                 (py ((stack 'select 1 p) 'select 1 1)))
            (ax 'plot px py 'color traj-color 'lw 1.0 'alpha 0.55)))))))
  (when (and *show-samples?* res)
    (let* ((y  (dict-ref res 'y))
           (sx (y 'select 1 0))
           (sy (y 'select 1 1)))
      (ax 'scatter sx sy 'color sample-color 's 18.0 'alpha 0.85 'edgecolor "#0f172a")))
  (ax 'set-xlim! (- *lim*) *lim*)
  (ax 'set-ylim! (- *lim*) *lim*)
  (ax 'set-aspect! 'equal))

(define (update-figure-axes!)
  (*fig* 'suptitle!
    (format "Diffusion, Flow Matching & EBM Studio — Step ~a/~a (~a pts, ~ax~a ~a, ~a)"
            *step-count* *target-steps* (length *data-pts*) *arch-depth* *arch-width* *arch-act* *device*))

  (let ((Z  (no-grad ((*scalar-ebm* 'energy *grid-pts*) 'reshape (list *ng* *ng*))))
        (uv (compress-quiver ((*ebm-vf* 'score *q-pts*) 'detach))))
    (*ax00* 'clear!)
    (*ax00* 'contourf *g1d* *g1d* Z 'levels 11 'cmap 'viridis)
    (*ax00* 'quiver *qx* *qy* (car uv) (cdr uv) 'color "#e2e8f0" 'scale 0.85 'lw 1.2)
    (draw-overlays! *ax00* *ebm-res* "#38bdf8" "#93c5fd")
    (*ax00* 'colorbar 'label "E(x)")
    (*ax00* 'set-title! "1. Scalar EBM (DSM): E(x) & -grad E"))

  (let ((Z  (no-grad ((*dae* 'energy *grid-pts*) 'reshape (list *ng* *ng*))))
        (uv (no-grad (compress-quiver (*dae* 'score *q-pts*)))))
    (*ax01* 'clear!)
    (*ax01* 'contourf *g1d* *g1d* Z 'levels 11 'cmap 'viridis)
    (*ax01* 'quiver *qx* *qy* (car uv) (cdr uv) 'color "#e2e8f0" 'scale 0.85 'lw 1.2)
    (draw-overlays! *ax01* *dae-res* "#34d399" "#6ee7b7")
    (*ax01* 'colorbar 'label "E_dae")
    (*ax01* 'set-title! "2. DAE: Energy & Tweedie"))

  (let* ((n-dd  (field *ddpm* 'num-steps))
         (t-idx (max 1 (min (- n-dd 1) (inexact->exact (round (* *t-slider* (- n-dd 1)))))))
         (sc-g  (no-grad (*ddpm* 'score *grid-pts* t-idx)))
         (Z     ((vec-log-mag sc-g) 'reshape (list *ng* *ng*)))
         (uv    (no-grad (compress-quiver (*ddpm* 'score *q-pts* t-idx)))))
    (*ax02* 'clear!)
    (*ax02* 'contourf *g1d* *g1d* Z 'levels 11 'cmap 'inferno)
    (*ax02* 'quiver *qx* *qy* (car uv) (cdr uv) 'color "#38bdf8" 'scale 0.85 'lw 1.3)
    (draw-overlays! *ax02* *ddpm-res* "#fb923c" "#fdba74")
    (*ax02* 'colorbar 'label "log||s||")
    (*ax02* 'set-title! (format "3. DDPM Score (t=~a/~a)" t-idx n-dd)))

  (let* ((sig  (slider-t->sigma *t-slider* 0.08 2.0))
         (sc-g (no-grad (*edm* 'score *grid-pts* sig)))
         (Z    ((vec-log-mag sc-g) 'reshape (list *ng* *ng*)))
         (uv   (no-grad (compress-quiver (*edm* 'score *q-pts* sig)))))
    (*ax10* 'clear!)
    (*ax10* 'contourf *g1d* *g1d* Z 'levels 11 'cmap 'inferno)
    (*ax10* 'quiver *qx* *qy* (car uv) (cdr uv) 'color "#38bdf8" 'scale 0.85 'lw 1.3)
    (draw-overlays! *ax10* *edm-res* "#f472b6" "#f9a8d4")
    (*ax10* 'colorbar 'label "log||s||")
    (*ax10* 'set-title! (format "4. EDM Score (sigma=~a)" (fmt2 sig))))

  (let* ((t-fm (max 0.02 (min 0.98 *t-slider*)))
         (uv   (no-grad (compress-quiver (*fm* 'velocity *q-pts* t-fm))))
         (Z    (if *show-fm-logp?*
                   (get-fm-logp-Z!)
                   (no-grad ((vec-log-mag (*fm* 'velocity *grid-pts* t-fm)) 'reshape (list *ng* *ng*))))))
    (*ax11* 'clear!)
    (*ax11* 'contourf *g1d* *g1d* Z 'levels 11 'cmap (if *show-fm-logp?* 'magma 'plasma))
    (*ax11* 'quiver *qx* *qy* (car uv) (cdr uv) 'color "#e0f2fe" 'scale 0.85 'lw 1.2)
    (draw-overlays! *ax11* *fm-res* "#22d3ee" "#67e8f9")
    (*ax11* 'colorbar 'label (if *show-fm-logp?* "log p(x)" "log||v||"))
    (*ax11* 'set-title! (if *show-fm-logp?*
                            (format "5. Flow log p(x) (t=~a)" (fmt2 t-fm))
                            (format "5. Flow Velocity (t=~a)" (fmt2 t-fm)))))

  (let* ((sig (slider-t->sigma *t-slider* 0.10 2.0))
         (dg  (no-grad ((*cm* 'denoise *grid-pts* sig) 'sub *grid-pts*)))
         (Z   ((((dg 'mul dg) 'sum 1) 'mul 0.5) 'reshape (list *ng* *ng*)))
         (dq  (no-grad ((*cm* 'denoise *q-pts* sig) 'sub *q-pts*)))
         (uv  (compress-quiver dq)))
    (*ax12* 'clear!)
    (*ax12* 'contourf *g1d* *g1d* Z 'levels 11 'cmap 'viridis)
    (*ax12* 'quiver *qx* *qy* (car uv) (cdr uv) 'color "#fde68a" 'scale 0.85 'lw 1.2)
    (draw-overlays! *ax12* *cm-res* "#a78bfa" "#c4b5fd")
    (*ax12* 'colorbar 'label "E_cm")
    (*ax12* 'set-title! (format "6. Consistency (sigma=~a)" (fmt2 sig)))))

;; ==================== Headless Save-Only vs Interactive Qt 6 Studio ====================

(println (format "[diffusion_gui_demo] Device: ~a (available: ~a)" *device* (torch-devices)))

(if *save-path*
    (begin
      (println (format "Headless training (~a, ~a steps) -> ~a ..." *preset-name* *target-steps* *save-path*))
      (train-n-steps! *target-steps*)
      (resample-all!)
      (update-figure-axes!)
      (*fig* 'savefig *save-path*)
      (println "[diffusion_gui_demo] Saved" *save-path*))
    (begin

;; ==================== Recording / Snapshot / Animation Helpers ====================

(define *recording?*    #f)
(define *rec-mode*      'png)   ; 'png | 'gif | 'mp4
(define *rec-prefix*    "diffusion_run")
(define *rec-frames*    '())    ; list of saved PNG frame paths (for GIF/PNG)
(define *rec-writer*    #f)     ; native `vid.VideoWriter` (for MP4)
(define *rec-count*     0)
(define *rec-msg*       "")

(define (ensure-parent-dir! path)
  (let ((dir (%demo-dirname path)))
    (when (and (string? dir) (> (string-length dir) 0) (not (string=? dir ".")))
      (try (mkdir-p dir) (catch _ #f)))))

(define (strip-ext s)
  (let ((n (string-length s)))
    (cond
      ((and (> n 4) (or (string=? (substring s (- n 4) n) ".png")
                        (string=? (substring s (- n 4) n) ".gif")
                        (string=? (substring s (- n 4) n) ".mp4")))
       (substring s 0 (- n 4)))
      (else s))))

(define (assemble-gif! out-gif frame-paths)
  (let ((res (exec-argv
               (append
                 (list *python-bin* "-c"
                       "import sys; from PIL import Image; imgs=[Image.open(p) for p in sys.argv[2:]]; imgs[0].save(sys.argv[1], save_all=True, append_images=imgs[1:], duration=140, loop=0)"
                       out-gif)
                 frame-paths))))
    (= (car res) 0)))

(define (to-abs-path p)
  (%demo-slash-path (canonical-path p)))

(define (assemble-mp4! out-mp4 frame-paths)
  (let* ((list-file (string-append out-mp4 ".frames.txt"))
         (lines     (map (lambda (p) (format "file '~a'\nduration 0.14\n" (to-abs-path p)))
                         frame-paths)))
    (write-file list-file (apply string-append lines))
    (let ((res (exec-argv (list *ffmpeg-bin* "-y" "-f" "concat" "-safe" "0" "-i" list-file
                             "-vf" "pad=ceil(iw/2)*2:ceil(ih/2)*2"
                             "-c:v" "libx264" "-pix_fmt" "yuv420p" "-r" "8" out-mp4))))
      (try (remove-path! list-file) (catch _ #f))
      (= (car res) 0))))

;; ==================== Interactive Qt 6 Studio Window ====================

(define *win* (gui.Window "LiTorch Interactive Diffusion, Flow Matching & EBM Studio" 1660 850))
(*win* 'set-style!
  "QWidget { background-color: #0f172a; color: #e2e8f0; font-family: sans-serif; font-size: 11.5px; }
   QPushButton { background-color: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 5px; padding: 5px 8px; font-weight: bold; }
   QPushButton:hover { background-color: #334155; border-color: #38bdf8; }
   QComboBox, QLineEdit { background-color: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 4px; padding: 3px 6px; }
   QCheckBox { spacing: 5px; color: #cbd5e1; }
   QProgressBar { background-color: #1e293b; border: 1px solid #334155; border-radius: 4px; text-align: center; color: #f8fafc; height: 15px; }
   QProgressBar::chunk { background-color: #0284c7; border-radius: 3px; }
   QLabel { color: #cbd5e1; }")

;; ---- Left Panel: Square Drawing Pad ----
(define *pad-canvas* (gui.Canvas *pad-size* *pad-size*))
(*pad-canvas* 'set-fixed-size! *pad-size* *pad-size*)

(define (render-pad!)
  (*pad-canvas* 'clear "#0b1120")
  (for-each
    (lambda (v)
      (let ((p (wx->px v)) (q (wy->py v))
            (col (if (= v 0.0) "#334155" "#1e293b")))
        (*pad-canvas* 'draw-line p 0 p *pad-size* col 1.0)
        (*pad-canvas* 'draw-line 0 q *pad-size* q col 1.0)))
    '(-1.5 -1.0 -0.5 0.0 0.5 1.0 1.5))
  (*pad-canvas* 'draw-rect 0 0 (- *pad-size* 1) (- *pad-size* 1) #f "#38bdf8" 1.5)
  (*pad-canvas* 'draw-text 6 13 "[-2, 2]^2  L-drag: draw | R-drag: erase" "#64748b" 8.5)
  (*pad-canvas* 'draw-text 6 (- *pad-size* 7)
                (format "Samples: ~a   Tool: ~a" (length *data-pts*) *draw-tool*)
                "#38bdf8" 8.5)
  (for-each
    (lambda (p)
      (*pad-canvas* 'draw-circle (wx->px (car p)) (wy->py (cdr p)) 2.4 "#38bdf8" "#e0f2fe" 0.6))
    *data-pts*)
  (*pad-canvas* 'update!))

(define *pad-down?*     #f)
(define *pad-erasing?*  #f)
(define *pad-last-wx*   #f)
(define *pad-last-wy*   #f)

(define (pad-apply-at! px py is-drag?)
  (let ((wx (clamp-val (px->wx px) (- *lim*) *lim*))
        (wy (clamp-val (py->wy py) (- *lim*) *lim*)))
    (cond
      ((or *pad-erasing?* (eq? *draw-tool* 'erase)) (erase-near! wx wy 0.24))
      ((eq? *draw-tool* 'spray)                     (spray-points! wx wy))
      (else (if (and is-drag? *pad-last-wx* *pad-last-wy*)
                (add-stroke-segment! *pad-last-wx* *pad-last-wy* wx wy)
                (add-point! wx wy))))
    (setq *pad-last-wx* wx *pad-last-wy* wy)
    (render-pad!)))

(*pad-canvas* 'on-mouse-press
  (lambda (x y btn)
    (setq *pad-down?* #t *pad-erasing?* (= btn 2) *pad-last-wx* #f *pad-last-wy* #f)
    (pad-apply-at! x y #f)))

(*pad-canvas* 'on-mouse-move
  (lambda (x y buttons)
    (when (and *pad-down?* (> buttons 0)) (pad-apply-at! x y #t))))

(*pad-canvas* 'on-mouse-release
  (lambda (_ _ _)
    (setq *pad-down?* #f *pad-erasing?* #f *pad-last-wx* #f *pad-last-wy* #f)
    (rebuild-data-tensor!)
    (when (not *training?*) (render-plot-canvas!))))

;; ---- Right Panel: Embedded 2x3 Square-Aspect Plot Canvas ----
(define *plot-canvas*  (gui.Canvas *plot-w* *plot-h*))
(*plot-canvas* 'set-keep-aspect! #t)
(*plot-canvas* 'set-min-size! 780 480)
(define *plot-backend* (plt.QtPlotBackend *plot-w* *plot-h* *plot-canvas*))

(define (render-plot-canvas!)
  (update-figure-axes!)
  (*fig* 'render-to! *plot-backend*)
  (*plot-canvas* 'update!))

;; ---- Recording Capture & Finalize ----
(define (rec-capture-frame!)
  (when *recording?*
    (let* ((base  (strip-ext (let ((s (*file-edit* 'text)))
                               (if (> (string-length s) 0) s *rec-prefix*))))
           (fpath (format "~a_step_~a.png" base (pad4 *step-count*))))
      (ensure-parent-dir! fpath)
      (*plot-canvas* 'save! fpath)
      (setq *rec-frames* (append *rec-frames* (list fpath))
            *rec-count*  (+ *rec-count* 1)))))

(define (rec-start!)
  (let ((base (strip-ext (let ((s (*file-edit* 'text)))
                           (if (> (string-length s) 0) s "diffusion_run")))))
    (setq *rec-prefix*  base
          *rec-frames*  '()
          *rec-count*   0
          *rec-msg*     ""
          *recording?*  #t)
    (rec-capture-frame!)))

(define (rec-stop!)
  (when *recording?*
    (setq *recording?* #f)
    (cond
      ((and (eq? *rec-mode* 'mp4) (pair? *rec-frames*))
       (let* ((mp4-path (string-append *rec-prefix* ".mp4"))
              (ok?      (assemble-mp4! mp4-path *rec-frames*)))
         (setq *rec-msg*
               (if ok?
                   (format "Saved ~a (~a frames)" mp4-path *rec-count*)
                   (format "MP4 failed; kept ~a PNGs" *rec-count*)))))
      ((and (eq? *rec-mode* 'gif) (pair? *rec-frames*))
       (let* ((gif-path (string-append *rec-prefix* ".gif"))
              (ok?      (assemble-gif! gif-path *rec-frames*)))
         (setq *rec-msg*
               (if ok?
                   (format "Saved ~a (~a frames)" gif-path *rec-count*)
                   (format "GIF failed; kept ~a PNGs" *rec-count*)))))
      (else
       (setq *rec-msg* (format "Saved ~a PNGs (~a_step_*.png)" *rec-count* *rec-prefix*))))))

;; ---- Sidebar Widgets ----
(define *hdr-lbl* (gui.Label "DATA MANIFOLD DRAWING PAD"))
(*hdr-lbl* 'set-style! "color: #38bdf8; font-weight: bold; font-size: 12.5px;")

(define *tool-combo* (gui.ComboBox "Draw Curve" "Spray Points" "Eraser"))
(define *clear-btn*  (gui.Button "Clear"))

(define *preset-combo* (gui.ComboBox "Unit Circle" "Two Moons" "Spiral" "Figure-8" "4 Clusters"))
(cond
  ((equal? *preset-name* "Two Moons")  (*preset-combo* 'set-current-index! 1))
  ((equal? *preset-name* "Spiral")     (*preset-combo* 'set-current-index! 2))
  ((equal? *preset-name* "Figure-8")   (*preset-combo* 'set-current-index! 3))
  ((equal? *preset-name* "4 Clusters") (*preset-combo* 'set-current-index! 4)))
(define *load-btn* (gui.Button "Load"))

;; Architecture selector row
(define *arch-hdr*     (gui.Label "NETWORK ARCHITECTURE (apply via Restart)"))
(*arch-hdr* 'set-style! "color: #94a3b8; font-weight: bold; font-size: 10.5px;")
(define *depth-combo*  (gui.ComboBox "1L" "2L" "3L" "4L"))
(*depth-combo* 'set-current-index! 1)
(define *width-combo*  (gui.ComboBox "16" "32" "48" "64" "96" "128"))
(*width-combo* 'set-current-index! 3)
(define *act-combo*    (gui.ComboBox "SiLU" "Tanh" "GELU" "ReLU" "ELU"))

;; Training buttons & progress
(define *train-btn*   (gui.Button "Pause"))
(define *restart-btn* (gui.Button "Restart Training"))
(*restart-btn* 'set-style! "background-color: #0284c7; border-color: #38bdf8; color: #ffffff;")

(define *prog-bar*   (gui.ProgressBar 0 *target-steps*))
(define *status-lbl* (gui.Label "Ready"))
(*status-lbl* 'set-style! "color: #94a3b8; font-size: 10.5px;")
(define *loss-lbl*   (gui.Label "EBM:-- DAE:-- DDPM:-- FM:-- CM:--"))
(*loss-lbl* 'set-style! "color: #cbd5e1; font-family: monospace; font-size: 10px;")

;; Sliders & checkboxes
(define *jitter-lbl*    (gui.Label (format "Data Jitter: ~a" (fmt2 *jitter*))))
(define *jitter-slider* (gui.Slider 0 15 (inexact->exact (round (* *jitter* 100)))))

(define *t-lbl*      (gui.Label (format "Time / Noise t: ~a" (fmt2 *t-slider*))))
(define *t-slider-w* (gui.Slider 5 95 (inexact->exact (round (* *t-slider* 100)))))

(define *cb-samples* (gui.CheckBox "Samples"))  (*cb-samples* 'set-checked! *show-samples?*)
(define *cb-trajs*   (gui.CheckBox "Trajs"))    (*cb-trajs* 'set-checked! *show-trajs?*)
(define *cb-data*    (gui.CheckBox "Data"))     (*cb-data* 'set-checked! *show-data?*)
(define *cb-logp*    (gui.CheckBox "Flow log p")) (*cb-logp* 'set-checked! *show-fm-logp?*)

;; Recording / Snapshot controls
(define *rec-hdr*    (gui.Label "SNAPSHOTS & ANIMATION RECORDING"))
(*rec-hdr* 'set-style! "color: #94a3b8; font-weight: bold; font-size: 10.5px;")
(define *file-edit*  (gui.LineEdit "diffusion_run"))
(*file-edit* 'set-placeholder! "output prefix / filename")
(define *rec-combo*  (gui.ComboBox "PNG Snapshots" "GIF Animation" "MP4 Video"))
(define *rec-btn*    (gui.Button "Record Run"))
(define *snap-btn*   (gui.Button "Snapshot"))
(define *resample-btn* (gui.Button "Resample"))

(define (update-status-labels!)
  (*prog-bar* 'set-value! (min *step-count* *target-steps*))
  (*status-lbl* 'set-text!
    (cond
      ((< (length *data-pts*) 4) "Draw >= 4 points on the pad to train!")
      (*recording?* (format "REC (~a, ~a fr) | Step ~a/~a" *rec-mode* *rec-count* *step-count* *target-steps*))
      ((> (string-length *rec-msg*) 0) *rec-msg*)
      (*training?* (format "Training ~ax~a ~a... Step ~a/~a" *arch-depth* *arch-width* *arch-act* *step-count* *target-steps*))
      ((>= *step-count* *target-steps*) (format "Converged (~a steps) — draw or Restart!" *step-count*))
      (else (format "Paused at step ~a/~a (~ax~a ~a)" *step-count* *target-steps* *arch-depth* *arch-width* *arch-act*))))
  (*loss-lbl* 'set-text!
    (format "EBM:~a DAE:~a DDPM:~a FM:~a CM:~a"
            (fmt2 (dict-ref *last-losses* 'ebm 0.0))
            (fmt2 (dict-ref *last-losses* 'dae 0.0))
            (fmt2 (dict-ref *last-losses* 'ddpm 0.0))
            (fmt2 (dict-ref *last-losses* 'fm 0.0))
            (fmt2 (dict-ref *last-losses* 'cm 0.0))))
  (*train-btn* 'set-text! (if *training?* "Pause" "Continue"))
  (*train-btn* 'set-style!
    (if *training?*
        "background-color: #d97706; border-color: #f59e0b; color: #ffffff;"
        "background-color: #059669; border-color: #10b981; color: #ffffff;"))
  (*rec-btn* 'set-text! (if *recording?* "Stop & Save" "Record Run"))
  (*rec-btn* 'set-style!
    (if *recording?*
        "background-color: #dc2626; border-color: #f87171; color: #ffffff;"
        "background-color: #1e293b; border-color: #334155; color: #f8fafc;")))

;; ---- Live Training Timer ----
(define *steps-per-tick* 6)
(define *timer*          (gui.Timer))

(define (set-training! active?)
  (if (and active? (< (length *data-pts*) 4))
      (begin (setq *training?* #f) (*timer* 'stop!) (update-status-labels!))
      (begin
        (setq *training?* active?)
        (if active? (*timer* 'start! 40) (*timer* 'stop!))
        (update-status-labels!))))

(define (training-tick!)
  (when *training?*
    (if (< (length *data-pts*) 4)
        (set-training! #f)
        (let ((todo (min *steps-per-tick* (max 1 (- *target-steps* *step-count*)))))
          (train-n-steps! todo)
          (resample-all!)
          (render-plot-canvas!)
          (rec-capture-frame!)
          (when (>= *step-count* *target-steps*)
            (setq *training?* #f)
            (*timer* 'stop!)
            (when *recording?* (rec-stop!)))
          (update-status-labels!)))))

(*timer* 'on-timeout training-tick!)

;; ---- Wire Widget Callbacks ----
(*tool-combo* 'on-change
  (lambda (idx _)
    (setq *draw-tool* (cond ((= idx 1) 'spray) ((= idx 2) 'erase) (else 'curve)))
    (render-pad!)))

(*clear-btn* 'on-click
  (lambda ()
    (when *recording?* (rec-stop!))
    (set-training! #f)
    (setq *data-pts* '() *data-dirty?* #t *data-tensor* #f *rec-msg* "")
    (render-pad!) (render-plot-canvas!) (update-status-labels!)))

(*load-btn* 'on-click
  (lambda ()
    (load-preset! (*preset-combo* 'current-text))
    (setq *rec-msg* "")
    (render-pad!) (render-plot-canvas!) (update-status-labels!)))

(*depth-combo* 'on-change
  (lambda (idx _)
    (setq *arch-depth* (+ idx 1)
          *rec-msg* (format "Arch -> ~ax~a ~a (click Restart Training)" *arch-depth* *arch-width* *arch-act*))
    (update-status-labels!)))

(*width-combo* 'on-change
  (lambda (_ txt)
    (setq *arch-width* (inexact->exact (string->number txt))
          *rec-msg* (format "Arch -> ~ax~a ~a (click Restart Training)" *arch-depth* *arch-width* *arch-act*))
    (update-status-labels!)))

(*act-combo* 'on-change
  (lambda (idx _)
    (setq *arch-act* (list-ref '(silu tanh gelu relu elu) idx)
          *rec-msg* (format "Arch -> ~ax~a ~a (click Restart Training)" *arch-depth* *arch-width* *arch-act*))
    (update-status-labels!)))

(*train-btn* 'on-click
  (lambda ()
    (setq *rec-msg* "")
    (if *training?*
        (set-training! #f)
        (begin
          (when (>= *step-count* *target-steps*)
            (setq *target-steps* (+ *target-steps* 100))
            (*prog-bar* 'set-range! 0 *target-steps*))
          (set-training! #t)))))

(*restart-btn* 'on-click
  (lambda ()
    (when (>= (length *data-pts*) 4)
      (setq *rec-msg* "")
      (init-all-models!)
      (resample-all!)
      (render-plot-canvas!)
      (when *recording?* (rec-capture-frame!))
      (set-training! #t))))

(*jitter-slider* 'on-change
  (lambda (v)
    (setq *jitter* (/ (* 1.0 v) 100.0))
    (*jitter-lbl* 'set-text! (format "Data Jitter: ~a" (fmt2 *jitter*)))))

(*t-slider-w* 'on-change
  (lambda (v)
    (setq *t-slider* (/ (* 1.0 v) 100.0))
    (*t-lbl* 'set-text! (format "Time / Noise t: ~a" (fmt2 *t-slider*)))
    (render-plot-canvas!)))

(*cb-samples* 'on-toggle (lambda (b) (setq *show-samples?* b) (render-plot-canvas!)))
(*cb-trajs*   'on-toggle (lambda (b) (setq *show-trajs?*   b) (render-plot-canvas!)))
(*cb-data*    'on-toggle (lambda (b) (setq *show-data?*    b) (render-plot-canvas!)))
(*cb-logp*    'on-toggle (lambda (b) (setq *show-fm-logp?* b) (render-plot-canvas!)))

(*rec-combo* 'on-change
  (lambda (idx _)
    (setq *rec-mode* (cond ((= idx 1) 'gif) ((= idx 2) 'mp4) (else 'png)))))

(*rec-btn* 'on-click
  (lambda ()
    (if *recording?*
        (begin (rec-stop!) (update-status-labels!))
        (when (>= (length *data-pts*) 4)
          (when (>= *step-count* *target-steps*)
            (init-all-models!)
            (resample-all!)
            (render-plot-canvas!))
          (rec-start!)
          (set-training! #t)))))

(*snap-btn* 'on-click
  (lambda ()
    (let* ((base  (strip-ext (let ((s (*file-edit* 'text)))
                               (if (> (string-length s) 0) s "diffusion_run"))))
           (fpath (format "~a_step_~a.png" base (pad4 *step-count*))))
      (ensure-parent-dir! fpath)
      (*plot-canvas* 'save! fpath)
      (setq *rec-msg* (format "Saved ~a" fpath))
      (update-status-labels!))))

(*resample-btn* 'on-click (lambda () (resample-all!) (render-plot-canvas!)))

;; ---- Assemble Layout ----
(define *left-col* (gui.VBox))
(*left-col* 'set-spacing! 5)
(*left-col* 'set-margins! 6)
(*left-col* 'add *hdr-lbl*)
(*left-col* 'add *pad-canvas*)
(*left-col* 'add (gui.HBox *tool-combo* *clear-btn*))
(*left-col* 'add (gui.HBox *preset-combo* *load-btn*))
(*left-col* 'add *arch-hdr*)
(*left-col* 'add (gui.HBox *depth-combo* *width-combo* *act-combo*))
(*left-col* 'add (gui.HBox *train-btn* *restart-btn*))
(*left-col* 'add *prog-bar*)
(*left-col* 'add *status-lbl*)
(*left-col* 'add *loss-lbl*)
(*left-col* 'add *jitter-lbl*)
(*left-col* 'add *jitter-slider*)
(*left-col* 'add *t-lbl*)
(*left-col* 'add *t-slider-w*)
(*left-col* 'add (gui.HBox *cb-samples* *cb-trajs* *cb-data* *cb-logp*))
(*left-col* 'add *rec-hdr*)
(*left-col* 'add (gui.HBox *file-edit* *rec-combo*))
(*left-col* 'add (gui.HBox *rec-btn* *snap-btn* *resample-btn*))
(*left-col* 'add-stretch 1)

(define *left-panel* (gui.Widget))
(*left-panel* 'set-layout! *left-col*)
(*left-panel* 'set-fixed-size! 312 830)

(define *root-layout* (gui.HBox))
(*root-layout* 'set-spacing! 8)
(*root-layout* 'set-margins! 8)
(*root-layout* 'add *left-panel* 0)
(*root-layout* 'add *plot-canvas* 1)
(*win* 'set-layout! *root-layout*)

(render-pad!)
(resample-all!)
(render-plot-canvas!)
(update-status-labels!)

(if *smoke-test?*
    (begin
      ;; Test custom drawing, architecture change (3x48 Tanh), GIF recording & square-aspect screenshot!
      (*win* 'show)
      ((gui.Application) 'process-events)
      (setq *arch-depth* 3 *arch-width* 48 *arch-act* 'tanh)
      (*depth-combo* 'set-current-index! 2)
      (*width-combo* 'set-current-index! 2)
      (*act-combo*   'set-current-index! 1)
      (mkdir-p *smoke-dir*)
      (*file-edit*   'set-text! (string-append *smoke-dir* "/diff_smoke_run"))
      (setq *rec-mode* 'gif)
      (init-all-models!)
      (resample-all!)
      (render-plot-canvas!)
      (rec-start!)
      (repeat-fn 4 (lambda (_)
        (train-n-steps! 20)
        (resample-all!)
        (render-plot-canvas!)
        (rec-capture-frame!)))
      (rec-stop!)
      (update-status-labels!)
      ((gui.Application) 'process-events)
      (*win* 'save-screenshot! (string-append *smoke-dir* "/diffusion_studio_window.png"))
      (*win* 'close)
      (println "[diffusion_gui_demo] Smoke test passed!" *rec-msg*))
    (begin
      (*win* 'show)
      (unless *no-autostart?* (set-training! #t))
      (println "[diffusion_gui_demo] Interactive Drawing Pad & Live Vector-Field Studio open!")
      ((gui.Application) 'run)))))
