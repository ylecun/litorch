;; ============================================================================
;; examples/deep-learning/fixedpoint_gui_demo.scm
;; Interactive Fixed-Point Attractor, Recording & Implicit Dynamics Studio (Qt 6)
;; ============================================================================
;;
;; Interactive companion to `fixedpoint_demo.scm`:
;; Place arbitrary 2D target fixed points (attractors) on the left pad — or pick a
;; preset (4 Corners, Pentagon, Ring of 6, Triangle + Center) — choose the network
;; architecture (layers, hidden width, activation) and O(1)-memory adjoint solver,
;; then click "Restart Training" to watch a **non-conservative `AttractorMemory`**
;; learn those exact fixed points LIVE!
;;
;; Includes:
;;   - True 1:1 square aspect ratio on both the drawing pad and both 2D phase-portrait plots
;;   - Network architecture controls: Depth (1..4 layers), Width (16..128), Activation (SiLU/Tanh/GELU/ReLU/ELU)
;;   - Snapshot & Animation recorder: filename prefix + PNG Snapshots per tick, GIF Animation, or MP4 Video
;;
;; Usage:
;;   ./litorch examples/deep-learning/fixedpoint_gui_demo.scm                  ; Interactive Studio
;;   ./litorch examples/deep-learning/fixedpoint_gui_demo.scm --preset pentagon
;;   ./litorch examples/deep-learning/fixedpoint_gui_demo.scm --no-autostart
;;   ./litorch examples/deep-learning/fixedpoint_gui_demo.scm --smoke-test     ; Headless GUI + recording test

(import "fixedpoint" as 'fp)
(import "plot" as 'plt)
(import "gui" as 'gui)
(import "os" as 'os)

(define *ffmpeg-bin*
  (if (regular-file? ".opt/ffmpeg/bin/ffmpeg") ".opt/ffmpeg/bin/ffmpeg" "ffmpeg"))

;; ==================== CLI Args ====================

(define (%arg-val args flag default-val)
  (let loop ((xs args))
    (cond
      ((null? xs) default-val)
      ((and (equal? (car xs) flag) (pair? (cdr xs))) (cadr xs))
      (else (loop (cdr xs))))))

(define *smoke-test?*   (and (member "--smoke-test" *args*) #t))
(define *no-autostart?* (and (member "--no-autostart" *args*) #t))
(define *init-preset*   (%arg-val *args* "--preset" "corners"))
(define *target-steps*  (let ((s (string->number (%arg-val *args* "--steps" "160"))))
                          (if (and s (>= s 10)) (inexact->exact (round s)) 160)))

(torch-manual-seed! 42)
(define *pi* 3.141592653589793)
(define (fmt3 x) (/ (round (* x 1000.0)) 1000.0))
(define (clamp-val v lo hi) (max lo (min hi v)))
(define (repeat-fn n fn) (let loop ((i 0)) (when (< i n) (fn i) (loop (+ i 1)))))

(define (pad4 n)
  (let ((s (number->string (inexact->exact (round n)))))
    (cond ((< (string-length s) 2) (string-append "000" s))
          ((< (string-length s) 3) (string-append "00" s))
          ((< (string-length s) 4) (string-append "0" s))
          (else s))))

(define *palette*
  '("#38bdf8" "#f472b6" "#34d399" "#fbbf24" "#a78bfa"
    "#fb7185" "#22d3ee" "#a3e635" "#f97316" "#e879f9"))

(define (attr-color i) (list-ref *palette* (modulo i (length *palette*))))

;; ==================== Target Attractors & Pad Coordinates ====================

(define *lim*        2.0)
(define *pad-size*   288)
(define *attractors* '())
(define *preset-lbl* "4 Corners")

(define (px->wx px) (- (* (/ (* 1.0 px) *pad-size*) (* 2.0 *lim*)) *lim*))
(define (py->wy py) (- *lim* (* (/ (* 1.0 py) *pad-size*) (* 2.0 *lim*))))
(define (wx->px wx) (* (/ (+ wx *lim*) (* 2.0 *lim*)) *pad-size*))
(define (wy->py wy) (* (/ (- *lim* wy) (* 2.0 *lim*)) *pad-size*))

(define (load-preset! name)
  (cond
    ((or (equal? name "pentagon") (equal? name "Pentagon (5)"))
     (setq *preset-lbl* "Pentagon (5)"
           *attractors*
           (let loop ((k 0) (acc '()))
             (if (>= k 5) (reverse acc)
                 (let ((th (+ (* 0.5 *pi*) (* (/ (* 2.0 *pi*) 5.0) k))))
                   (loop (+ k 1) (cons (cons (* 1.15 (cos th)) (* 1.15 (sin th))) acc)))))))
    ((or (equal? name "ring6") (equal? name "Ring of 6"))
     (setq *preset-lbl* "Ring of 6"
           *attractors*
           (let loop ((k 0) (acc '()))
             (if (>= k 6) (reverse acc)
                 (let ((th (* (/ (* 2.0 *pi*) 6.0) k)))
                   (loop (+ k 1) (cons (cons (* 1.2 (cos th)) (* 1.2 (sin th))) acc)))))))
    ((or (equal? name "triangle") (equal? name "Triangle + Center"))
     (setq *preset-lbl* "Triangle + Center"
           *attractors* '((0.0 . 1.2) (-1.1 . -0.75) (1.1 . -0.75) (0.0 . 0.0))))
    (else
     (setq *preset-lbl* "4 Corners"
           *attractors* '((1.0 . 1.0) (-1.0 . 1.0) (-1.0 . -1.0) (1.0 . -1.0))))))

(load-preset! *init-preset*)

(define (attractors->tensor)
  (if (null? *attractors*)
      #f
      (tensor (map (lambda (p) (list (* 1.0 (car p)) (* 1.0 (cdr p)))) *attractors*)
              'dtype 'float32)))

;; ==================== Model, Architecture & Training State ====================

(define *arch-depth* 2)       ; 1..4 hidden layers
(define *arch-width* 64)      ; 16..128 hidden units
(define *arch-act*   'silu)   ; 'silu | 'tanh | 'gelu | 'relu | 'elu
(define *bwd-solver* 'rbp)

(define *mem*        #f)
(define *aloss*      #f)
(define *opt*        #f)
(define *step-count* 0)
(define *training?*  #f)
(define *last-loss*  0.0)
(define *last-res*   0.0)
(define *last-rho*   0.0)

(define (init-model!)
  (setq *mem*        (fp.AttractorMemory 2 'hidden *arch-width* 'depth *arch-depth*
                                          'act *arch-act* 'step-size 0.5 'bound 2.5
                                          'fwd-solver 'picard 'bwd-solver *bwd-solver* 'tol 1e-5)
        *aloss*      (fp.AttractorLoss *mem* 'noise-std 0.25 'fp-weight 2.0 'basin-weight 0.35
                                             'jac-weight 0.65 'contraction-target 0.25)
        *opt*        (optim-adam (*aloss* 'parameters) 0.008)
        *step-count* 0
        *last-loss*  0.0
        *last-res*   0.0
        *last-rho*   0.0))

(init-model!)

(define (train-n-steps! n)
  (let ((pts (attractors->tensor)))
    (when pts
      (repeat-fn n (lambda (_)
        (*opt* 'zero-grad!)
        (let ((l (*aloss* 'loss pts)))
          (set! *last-loss* (l 'item))
          (l 'backward!)
          (*opt* 'step!)
          (set! *step-count* (+ *step-count* 1)))))
      (set! *last-res* (no-grad ((((*mem* 'residual pts) 'abs) 'max) 'item)))
      (set! *last-rho* (*mem* 'spectral-radius pts 'iters 10)))))

;; ==================== Grids & Square-Aspect Phase Portraits ====================

(define *ng* 28)
(define *nq* 13)
(define *g1d* (tensor-linspace (- *lim*) *lim* *ng*))
(define *Xg*  ((*g1d* 'view (list 1 *ng*)) 'expand (list *ng* *ng*)))
(define *Yg*  ((*g1d* 'view (list *ng* 1)) 'expand (list *ng* *ng*)))
(define *grid-pts*
  (tensor-cat (list (*Xg* 'reshape (list (* *ng* *ng*) 1))
                    (*Yg* 'reshape (list (* *ng* *ng*) 1))) 1))

(define *q1d* (tensor-linspace (- (* 0.92 *lim*)) (* 0.92 *lim*) *nq*))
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

(define *probe-z0*
  (let* ((gx (tensor-linspace -1.65 1.65 5))
         (gy (tensor-linspace -1.65 1.65 5))
         (X  ((gx 'view '(1 5)) 'expand '(5 5)))
         (Y  ((gy 'view '(5 1)) 'expand '(5 5))))
    (tensor-cat (list (X 'reshape '(25 1)) (Y 'reshape '(25 1))) 1)))

;; Sized so each 1x2 panel (`580 x 528`) renders an exact `460 x 460` 1:1 square plot!
(define *plot-w* 1176)
(define *plot-h* 570)
(plt.use-style 'dark)
(define *fa*  (plt.subplots 1 2 'figsize (list (/ *plot-w* 100.0) (/ *plot-h* 100.0)) 'dpi 100))
(define *fig* (car *fa*))
(define *ax0* (car (cadr *fa*)))
(define *ax1* (cadr (cadr *fa*)))

(define (update-figure!)
  (*fig* 'suptitle!
    (format "Fixed-Point Attractors (~ax~a ~a, ~a) — Step ~a/~a"
            *arch-depth* *arch-width* *arch-act* *bwd-solver* *step-count* *target-steps*))
  ;; Panel 1: Emergent Non-Conservative Phase Portrait
  (let* ((dr-g  (no-grad (*mem* 'drift *grid-pts*)))
         (spd   ((((dr-g 'mul dr-g) 'sum 1) 'add 1e-10) 'sqrt))
         (Z     ((tensor-log (spd 'add 1.0)) 'reshape (list *ng* *ng*)))
         (uv    (no-grad (compress-quiver (*mem* 'drift *q-pts*))))
         (trajd (*mem* 'recall *probe-z0* 'steps 40 'return-trajectory #t))
         (stack (tensor-stack (dict-ref trajd 'trajectory) 0)))
    (*ax0* 'clear!)
    (*ax0* 'contourf *g1d* *g1d* Z 'levels 12 'cmap 'viridis)
    (*ax0* 'quiver *qx* *qy* (car uv) (cdr uv) 'color "#e2e8f0" 'scale 0.85 'lw 1.2)
    (repeat-fn 25 (lambda (p)
      (let ((px ((stack 'select 1 p) 'select 1 0))
            (py ((stack 'select 1 p) 'select 1 1)))
        (*ax0* 'plot px py 'color "#93c5fd" 'lw 1.0 'alpha 0.65))))
    (let loop ((xs *attractors*) (i 0))
      (when (pair? xs)
        (*ax0* 'scatter (tensor (list (caar xs))) (tensor (list (cdar xs)))
                        'color (attr-color i) 's 95.0 'edgecolor "#ffffff")
        (loop (cdr xs) (+ i 1))))
    (*ax0* 'colorbar 'label "log||f-z||")
    (*ax0* 'set-xlim! (- *lim*) *lim*)
    (*ax0* 'set-ylim! (- *lim*) *lim*)
    (*ax0* 'set-aspect! 'equal)
    (*ax0* 'set-title! (format "1. Phase Portrait (rho=~a, res=~a)"
                               (fmt3 *last-rho*) (fmt3 *last-res*))))

  ;; Panel 2: Color-Coded Basins of Attraction
  (*ax1* 'clear!)
  (let ((pts (attractors->tensor)))
    (when pts
      (let* ((z-end (no-grad (*mem* 'recall *grid-pts* 'steps 45)))
             (k     (pts 'size 0))
             (diff  ((z-end 'unsqueeze 1) 'sub (pts 'unsqueeze 0)))
             (d2    ((diff 'mul diff) 'sum 2))
             (basin ((d2 'argmin 1) 'to 'float32))
             (Bmat  (basin 'reshape (list *ng* *ng*))))
        (*ax1* 'imshow Bmat 'cmap 'plasma 'vmin 0.0 'vmax (max 1.0 (- (* 1.0 k) 1.0))
                       'extent (list (- *lim*) *lim* (- *lim*) *lim*) 'origin 'lower 'smooth? #f)))
    (let ((z-pr (no-grad (*mem* 'recall *probe-z0* 'steps 45))))
      (*ax1* 'scatter (z-pr 'select 1 0) (z-pr 'select 1 1)
                      'color "#ffffff" 's 24.0 'alpha 0.85 'edgecolor "#0f172a"))
    (let loop ((xs *attractors*) (i 0))
      (when (pair? xs)
        (*ax1* 'scatter (tensor (list (caar xs))) (tensor (list (cdar xs)))
                        'color (attr-color i) 's 100.0 'edgecolor "#ffffff")
        (loop (cdr xs) (+ i 1))))
    (*ax1* 'set-xlim! (- *lim*) *lim*)
    (*ax1* 'set-ylim! (- *lim*) *lim*)
    (*ax1* 'set-aspect! 'equal)
    (*ax1* 'set-title! (format "2. Basins of Attraction (~a attractors)" (length *attractors*)))))

;; ==================== Recording Helpers ====================

(define *recording?* #f)
(define *rec-mode*   'png)   ; 'png | 'gif | 'mp4
(define *rec-prefix* "fixedpoint_run")
(define *rec-frames* '())
(define *rec-writer* #f)
(define *rec-count*  0)
(define *rec-msg*    "")

(define (ensure-parent-dir! path)
  (let ((dir (os.path-dirname path)))
    (when (and (string? dir) (> (string-length dir) 0) (not (string=? dir ".")))
      (try (os.mkdir-p dir) (catch _ #f)))))

(define (strip-ext s)
  (let ((n (string-length s)))
    (if (and (> n 4) (or (string=? (substring s (- n 4) n) ".png")
                         (string=? (substring s (- n 4) n) ".gif")
                         (string=? (substring s (- n 4) n) ".mp4")))
        (substring s 0 (- n 4))
        s)))

(define (assemble-gif! out-gif frame-paths)
  (let ((res (os.run
               (append
                 (list "python3" "-c"
                       "import sys; from PIL import Image; imgs=[Image.open(p) for p in sys.argv[2:]]; imgs[0].save(sys.argv[1], save_all=True, append_images=imgs[1:], duration=140, loop=0)"
                       out-gif)
                 frame-paths))))
    (= (field res 'status) 0)))

(define (to-abs-path p)
  (if (and (> (string-length p) 0) (eq? (string-ref p 0) #\/))
      p
      (string-append (os.pwd) "/" p)))

(define (assemble-mp4! out-mp4 frame-paths)
  (let* ((list-file (string-append out-mp4 ".frames.txt"))
         (lines     (map (lambda (p) (format "file '~a'\nduration 0.14\n" (to-abs-path p)))
                         frame-paths)))
    (write-file list-file (apply string-append lines))
    (let ((res (os.run (list *ffmpeg-bin* "-y" "-f" "concat" "-safe" "0" "-i" list-file
                             "-vf" "pad=ceil(iw/2)*2:ceil(ih/2)*2"
                             "-c:v" "libx264" "-pix_fmt" "yuv420p" "-r" "8" out-mp4))))
      (try (os.rm list-file) (catch _ #f))
      (= (field res 'status) 0))))

;; ==================== Interactive Qt 6 Studio Window ====================

(define *win* (gui.Window "LiTorch Interactive Fixed-Point Attractor Studio" 1520 660))
(*win* 'set-style!
  "QWidget { background-color: #0f172a; color: #e2e8f0; font-family: sans-serif; font-size: 11.5px; }
   QPushButton { background-color: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 5px; padding: 5px 8px; font-weight: bold; }
   QPushButton:hover { background-color: #334155; border-color: #38bdf8; }
   QComboBox, QLineEdit { background-color: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 4px; padding: 3px 6px; }
   QProgressBar { background-color: #1e293b; border: 1px solid #334155; border-radius: 4px; text-align: center; color: #f8fafc; height: 15px; }
   QProgressBar::chunk { background-color: #0284c7; border-radius: 3px; }
   QLabel { color: #cbd5e1; }")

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
  (*pad-canvas* 'draw-text 6 13 "Left-click: add attractor | Right-click: remove" "#64748b" 8.5)
  (*pad-canvas* 'draw-text 6 (- *pad-size* 7)
                (format "Target fixed points: ~a" (length *attractors*)) "#38bdf8" 8.5)
  (let loop ((xs *attractors*) (i 0))
    (when (pair? xs)
      (*pad-canvas* 'draw-circle (wx->px (caar xs)) (wy->py (cdar xs)) 6.5 (attr-color i) "#ffffff" 1.5)
      (loop (cdr xs) (+ i 1))))
  (*pad-canvas* 'update!))

(define *plot-canvas*  (gui.Canvas *plot-w* *plot-h*))
(*plot-canvas* 'set-keep-aspect! #t)
(*plot-canvas* 'set-min-size! 740 360)
(define *plot-backend* (plt.QtPlotBackend *plot-w* *plot-h* *plot-canvas*))

(define (render-plot!)
  (update-figure!)
  (*fig* 'render-to! *plot-backend*)
  (*plot-canvas* 'update!))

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
                           (if (> (string-length s) 0) s "fixedpoint_run")))))
    (setq *rec-prefix* base *rec-frames* '() *rec-count* 0 *rec-msg* "" *recording?* #t)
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

(*pad-canvas* 'on-mouse-press
  (lambda (x y btn)
    (let ((wx (clamp-val (px->wx x) -1.75 1.75))
          (wy (clamp-val (py->wy y) -1.75 1.75)))
      (if (= btn 2)
          (setq *attractors*
                (filter (lambda (p)
                          (let ((dx (- (car p) wx)) (dy (- (cdr p) wy)))
                            (> (+ (* dx dx) (* dy dy)) (* 0.35 0.35))))
                        *attractors*))
          (setq *attractors* (append *attractors* (list (cons wx wy)))))
      (render-pad!)
      (when (not *training?*) (render-plot!)))))

;; Sidebar controls
(define *hdr-lbl* (gui.Label "FIXED-POINT ATTRACTOR PAD"))
(*hdr-lbl* 'set-style! "color: #38bdf8; font-weight: bold; font-size: 12.5px;")

(define *preset-combo* (gui.ComboBox "4 Corners" "Pentagon (5)" "Ring of 6" "Triangle + Center"))
(define *load-btn*     (gui.Button "Load"))
(define *clear-btn*    (gui.Button "Clear"))

(define *arch-hdr*     (gui.Label "NETWORK ARCHITECTURE & ADJOINT SOLVER"))
(*arch-hdr* 'set-style! "color: #94a3b8; font-weight: bold; font-size: 10.5px;")
(define *depth-combo*  (gui.ComboBox "1L" "2L" "3L" "4L"))
(*depth-combo* 'set-current-index! 1)
(define *width-combo*  (gui.ComboBox "16" "32" "48" "64" "96" "128"))
(*width-combo* 'set-current-index! 3)
(define *act-combo*    (gui.ComboBox "SiLU" "Tanh" "GELU" "ReLU" "ELU"))
(define *solver-lbl*   (gui.Label "Adjoint:"))
(define *solver-combo* (gui.ComboBox "rbp" "anderson" "gmres" "bicgstab" "exact" "jfb"))

(define *train-btn*   (gui.Button "Pause"))
(define *restart-btn* (gui.Button "Restart Training"))
(*restart-btn* 'set-style! "background-color: #0284c7; border-color: #38bdf8; color: #ffffff;")

(define *prog-bar*   (gui.ProgressBar 0 *target-steps*))
(define *status-lbl* (gui.Label "Ready"))
(*status-lbl* 'set-style! "color: #94a3b8; font-size: 10.5px;")

;; Recording controls
(define *rec-hdr*    (gui.Label "SNAPSHOTS & ANIMATION RECORDING"))
(*rec-hdr* 'set-style! "color: #94a3b8; font-weight: bold; font-size: 10.5px;")
(define *file-edit*  (gui.LineEdit "fixedpoint_run"))
(*file-edit* 'set-placeholder! "output prefix / filename")
(define *rec-combo*  (gui.ComboBox "PNG Snapshots" "GIF Animation" "MP4 Video"))
(define *rec-btn*    (gui.Button "Record Run"))
(define *snap-btn*   (gui.Button "Snapshot"))

(define (update-status!)
  (*prog-bar* 'set-value! (min *step-count* *target-steps*))
  (*status-lbl* 'set-text!
    (cond
      ((null? *attractors*) "Click on the pad to place target fixed points!")
      (*recording?* (format "REC (~a, ~a fr) | Step ~a/~a | res=~a" *rec-mode* *rec-count* *step-count* *target-steps* (fmt3 *last-res*)))
      ((> (string-length *rec-msg*) 0) *rec-msg*)
      (else (format "Step ~a/~a | loss=~a | res=~a | rho=~a"
                    *step-count* *target-steps* (fmt3 *last-loss*) (fmt3 *last-res*) (fmt3 *last-rho*)))))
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

(define *timer* (gui.Timer))

(define (set-training! active?)
  (if (and active? (null? *attractors*))
      (begin (setq *training?* #f) (*timer* 'stop!) (update-status!))
      (begin
        (setq *training?* active?)
        (if active? (*timer* 'start! 35) (*timer* 'stop!))
        (update-status!))))

(*timer* 'on-timeout
  (lambda ()
    (when *training?*
      (if (null? *attractors*)
          (set-training! #f)
          (let ((todo (min 8 (max 1 (- *target-steps* *step-count*)))))
            (train-n-steps! todo)
            (render-plot!)
            (rec-capture-frame!)
            (when (>= *step-count* *target-steps*)
              (setq *training?* #f) (*timer* 'stop!)
              (when *recording?* (rec-stop!)))
            (update-status!))))))

(*load-btn* 'on-click
  (lambda ()
    (load-preset! (*preset-combo* 'current-text))
    (setq *rec-msg* "")
    (render-pad!) (render-plot!) (update-status!)))

(*clear-btn* 'on-click
  (lambda ()
    (when *recording?* (rec-stop!))
    (set-training! #f)
    (setq *attractors* '() *rec-msg* "")
    (render-pad!) (render-plot!) (update-status!)))

(*depth-combo* 'on-change
  (lambda (idx _)
    (setq *arch-depth* (+ idx 1)
          *rec-msg* (format "Arch -> ~ax~a ~a (click Restart Training)" *arch-depth* *arch-width* *arch-act*))
    (update-status!)))

(*width-combo* 'on-change
  (lambda (_ txt)
    (setq *arch-width* (inexact->exact (string->number txt))
          *rec-msg* (format "Arch -> ~ax~a ~a (click Restart Training)" *arch-depth* *arch-width* *arch-act*))
    (update-status!)))

(*act-combo* 'on-change
  (lambda (idx _)
    (setq *arch-act* (list-ref '(silu tanh gelu relu elu) idx)
          *rec-msg* (format "Arch -> ~ax~a ~a (click Restart Training)" *arch-depth* *arch-width* *arch-act*))
    (update-status!)))

(*solver-combo* 'on-change
  (lambda (_ txt)
    (setq *bwd-solver* (string->symbol txt))
    (set-field! *mem* 'bwd-solver *bwd-solver*)))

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
    (when (pair? *attractors*)
      (setq *rec-msg* "")
      (init-model!)
      (render-plot!)
      (when *recording?* (rec-capture-frame!))
      (set-training! #t))))

(*rec-combo* 'on-change
  (lambda (idx _)
    (setq *rec-mode* (cond ((= idx 1) 'gif) ((= idx 2) 'mp4) (else 'png)))))

(*rec-btn* 'on-click
  (lambda ()
    (if *recording?*
        (begin (rec-stop!) (update-status!))
        (when (pair? *attractors*)
          (when (>= *step-count* *target-steps*)
            (init-model!)
            (render-plot!))
          (rec-start!)
          (set-training! #t)))))

(*snap-btn* 'on-click
  (lambda ()
    (let* ((base  (strip-ext (let ((s (*file-edit* 'text)))
                               (if (> (string-length s) 0) s "fixedpoint_run"))))
           (fpath (format "~a_step_~a.png" base (pad4 *step-count*))))
      (ensure-parent-dir! fpath)
      (*plot-canvas* 'save! fpath)
      (setq *rec-msg* (format "Saved ~a" fpath))
      (update-status!))))

(define *left-col* (gui.VBox))
(*left-col* 'set-spacing! 5)
(*left-col* 'set-margins! 6)
(*left-col* 'add *hdr-lbl*)
(*left-col* 'add *pad-canvas*)
(*left-col* 'add (gui.HBox *preset-combo* *load-btn* *clear-btn*))
(*left-col* 'add *arch-hdr*)
(*left-col* 'add (gui.HBox *depth-combo* *width-combo* *act-combo*))
(*left-col* 'add (gui.HBox *solver-lbl* *solver-combo*))
(*left-col* 'add (gui.HBox *train-btn* *restart-btn*))
(*left-col* 'add *prog-bar*)
(*left-col* 'add *status-lbl*)
(*left-col* 'add *rec-hdr*)
(*left-col* 'add (gui.HBox *file-edit* *rec-combo*))
(*left-col* 'add (gui.HBox *rec-btn* *snap-btn*))
(*left-col* 'add-stretch 1)

(define *left-panel* (gui.Widget))
(*left-panel* 'set-layout! *left-col*)
(*left-panel* 'set-fixed-size! 312 640)

(define *root* (gui.HBox))
(*root* 'set-spacing! 8)
(*root* 'set-margins! 8)
(*root* 'add *left-panel* 0)
(*root* 'add *plot-canvas* 1)
(*win* 'set-layout! *root*)

(render-pad!)
(render-plot!)
(update-status!)

(if *smoke-test?*
    (begin
      ;; Test architecture change (3x48 Tanh), MP4 video recording & square-aspect screenshot!
      (*win* 'show)
      ((gui.Application) 'process-events)
      (setq *arch-depth* 3 *arch-width* 48 *arch-act* 'tanh)
      (*depth-combo* 'set-current-index! 2)
      (*width-combo* 'set-current-index! 2)
      (*act-combo*   'set-current-index! 1)
      (*file-edit*   'set-text! "/tmp/fp_smoke_run")
      (setq *rec-mode* 'mp4)
      (init-model!)
      (render-plot!)
      (rec-start!)
      (repeat-fn 5 (lambda (_)
        (train-n-steps! 28)
        (render-plot!)
        (rec-capture-frame!)))
      (rec-stop!)
      (update-status!)
      ((gui.Application) 'process-events)
      (*win* 'save-screenshot! "/tmp/fixedpoint_gui_window.png")
      (*win* 'close)
      (println "[fixedpoint_gui_demo] Smoke test passed!" *rec-msg*))
    (begin
      (*win* 'show)
      (unless *no-autostart?* (set-training! #t))
      (println "[fixedpoint_gui_demo] Interactive Fixed-Point Attractor Studio open!")
      ((gui.Application) 'run)))
