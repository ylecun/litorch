;; examples/applied-math/optim_gui_demo.scm — Interactive Optimization Trajectory Studio (`packages/nummath/optim.scm` + Qt 6)
;;
;; Visualizes and compares numerical optimization trajectories live on classic 2D
;; landscapes using `lib/optim.scm` and `lib/gui.scm`:
;;   - Optimizers: L-BFGS, BFGS, Newton-CG (Pearlmutter HVP), CG Polak-Ribiere+,
;;                 CG Fletcher-Reeves, CG Hager-Zhang, Barzilai-Borwein,
;;                 Gradient Descent (Strong Wolfe), and Nelder-Mead Simplex
;;   - Landscapes: Rosenbrock Banana Valley, Himmelblau (4 minima), Beale's Canyon,
;;                 Ill-Conditioned Quadratic (kappa=40), and Styblinski-Tang
;;   - Interactive: Click anywhere on the 2D contour heatmap to set a new starting
;;                  point x0 and watch all enabled optimizers race step-by-step!
;;   - Multi-series log10(f(x) - f*) convergence plot & live iteration/eval leaderboard.
;;
;; Usage:
;;   ./litorch examples/applied-math/optim_gui_demo.scm                ; interactive Qt 6 studio
;;   ./litorch examples/applied-math/optim_gui_demo.scm --smoke-test   ; headless verification + PNG captures

(import "nummath.optim")
(import "gui")

(define *smoke?* (and (member "--smoke-test" *args*) #t))
(define *repl?*  (and (member "--repl" *args*) #t))

(define (fmt3 x) (/ (round (* x 1000.0)) 1000.0))
(define (fmt-loss x)
  (cond ((<= x 1e-13) "0")
        ((< x 1e-4)   (format "~ae~a" (fmt3 (/ x (expt 10.0 (floor (/ (log x) (log 10.0))))))
                              (inexact->exact (floor (/ (log x) (log 10.0))))))
        (else         (format "~a" (fmt3 x)))))

;; ==================== 2D Benchmark Objective Landscapes ====================
;; Each benchmark supports BOTH:
;;   - single 1D point Tensor `[2]` (float64) for `minimize`
;;   - batched `[N, 2]` grid Tensor (float32) for fast vectorized contour rendering!

(define (fn-rosenbrock xy)
  (let* ((x  (xy 'select -1 0))
         (y  (xy 'select -1 1))
         (t1 (y 'sub (x 'mul x)))
         (t2 ((x 'neg) 'add 1.0)))
    (((t1 'mul t1) 'mul 100.0) 'add (t2 'mul t2))))

(define (fn-himmelblau xy)
  (let* ((x  (xy 'select -1 0))
         (y  (xy 'select -1 1))
         (t1 (((x 'mul x) 'add y) 'sub 11.0))
         (t2 (((y 'mul y) 'add x) 'sub 7.0)))
    ((t1 'mul t1) 'add (t2 'mul t2))))

(define (fn-beale xy)
  (let* ((x  (xy 'select -1 0))
         (y  (xy 'select -1 1))
         (y2 (y 'mul y))
         (y3 (y2 'mul y))
         (t1 (((x 'mul ((y 'neg) 'add 1.0)) 'neg) 'add 1.5))
         (t2 (((x 'mul ((y2 'neg) 'add 1.0)) 'neg) 'add 2.25))
         (t3 (((x 'mul ((y3 'neg) 'add 1.0)) 'neg) 'add 2.625)))
    (((t1 'mul t1) 'add (t2 'mul t2)) 'add (t3 'mul t3))))

(define (fn-quadratic xy)
  ;; Ill-conditioned quadratic bowl: 0.5 * (x^2 + 40 * y^2), kappa = 40
  (let* ((x (xy 'select -1 0))
         (y (xy 'select -1 1)))
    ((((x 'mul x) 'add ((y 'mul y) 'mul 40.0))) 'mul 0.5)))

(define (fn-styblinski xy)
  ;; Styblinski-Tang: 0.5 * sum(z^4 - 16*z^2 + 5*z), global min at (-2.903534, -2.903534), f* = -78.33233
  (let* ((x  (xy 'select -1 0))
         (y  (xy 'select -1 1))
         (x2 (x 'mul x))
         (y2 (y 'mul y))
         (px (((x2 'mul x2) 'sub (x2 'mul 16.0)) 'add (x 'mul 5.0)))
         (py (((y2 'mul y2) 'sub (y2 'mul 16.0)) 'add (y 'mul 5.0))))
    ((px 'add py) 'mul 0.5)))

;; Benchmark metadata table:
;; (name fn (xmin xmax ymin ymax) default-x0 f-star minima-list)
(define *benchmarks*
  (list
    (list "Rosenbrock Banana Valley"
          fn-rosenbrock '(-2.0 2.0 -1.0 3.0) '(-1.2 1.0) 0.0
          '((1.0 1.0)))
    (list "Himmelblau (4 Global Minima)"
          fn-himmelblau '(-4.8 4.8 -4.8 4.8) '(-0.3 -0.2) 0.0
          '((3.0 2.0) (-2.8051 3.1313) (-3.7793 -3.2832) (3.5844 -1.8481)))
    (list "Beale's Curved Canyon"
          fn-beale '(-1.0 4.5 -1.5 2.5) '(0.8 -0.8) 0.0
          '((3.0 0.5)))
    (list "Ill-Conditioned Quadratic (kappa=40)"
          fn-quadratic '(-3.5 3.5 -2.2 2.2) '(-2.8 1.4) 0.0
          '((0.0 0.0)))
    (list "Styblinski-Tang (4 Local Wells)"
          fn-styblinski '(-4.5 4.5 -4.5 4.5) '(0.4 0.3) -78.3323314
          '((-2.9035 -2.9035)))))

;; Optimizer registry: (key label color default-on? max-iter)
(define *opt-specs*
  (list
    (list 'lbfgs            "L-BFGS (m=10)"     "#38bdf8" #t 140)
    (list 'bfgs             "BFGS"              "#4ade80" #t 140)
    (list 'newton-cg        "Newton-CG (HVP)"   "#f8fafc" #t 100)
    (list 'polak-ribiere    "CG Polak-Ribiere+" "#facc15" #t 220)
    (list 'fletcher-reeves  "CG Fletcher-Reeves" "#fb923c" #t 260)
    (list 'hager-zhang      "CG Hager-Zhang"    "#e879f9" #f 220)
    (list 'barzilai-borwein "Barzilai-Borwein"  "#fb7185" #f 260)
    (list 'gd               "Steepest Descent"  "#a78bfa" #f 260)
    (list 'nelder-mead      "Nelder-Mead"       "#2dd4bf" #f 260)))

;; ==================== Trajectory Recording Runner ====================

(define (run-optimizer-trace fn x0-pair method max-it)
  "Run optimizer `method` step-by-step from `x0-pair`, recording exact `(x y)` path & loss history."
  (let* ((x   (tensor-requires-grad! (tensor x0-pair 'dtype 'float64) #t))
         (clos (lambda () (fn x)))
         (opt (cond
                ((eq? method 'lbfgs)            (LBFGS x 'history-size 10))
                ((eq? method 'bfgs)             (BFGS x))
                ((eq? method 'newton-cg)        (NewtonCG x))
                ((eq? method 'polak-ribiere)    (PolakRibiereCG x))
                ((eq? method 'fletcher-reeves)  (FletcherReevesCG x))
                ((eq? method 'hager-zhang)      (HagerZhangCG x))
                ((eq? method 'barzilai-borwein) (BarzilaiBorwein x))
                ((eq? method 'gd)               (GradientDescent x))
                ((eq? method 'nelder-mead)      (NelderMead x 'init-step 0.2))
                (else (error "Unknown method" method))))
         (f0  ((no-grad (fn x)) 'item)))
    (let loop ((k 0) (pts (list x0-pair)) (fs (list f0)))
      (if (>= k max-it)
          (let ((d (make-dict)))
            (dict-set! d 'method method)
            (dict-set! d 'points (reverse pts))
            (dict-set! d 'losses (reverse fs))
            (dict-set! d 'nit k)
            (dict-set! d 'nfev (field opt 'nfev))
            (dict-set! d 'fun (car fs))
            (dict-set! d 'converged? #f)
            d)
          (let* ((fv (opt 'step! clos))
                 (gn (or (field opt 'last-grad-norm) 0.0))
                 (pt (list ((x 'select 0 0) 'item) ((x 'select 0 1) 'item)))
                 (pts2 (cons pt pts))
                 (fs2  (cons fv fs)))
            (if (<= gn 1e-6)
                (let ((d (make-dict)))
                  (dict-set! d 'method method)
                  (dict-set! d 'points (reverse pts2))
                  (dict-set! d 'losses (reverse fs2))
                  (dict-set! d 'nit (+ k 1))
                  (dict-set! d 'nfev (field opt 'nfev))
                  (dict-set! d 'fun fv)
                  (dict-set! d 'converged? #t)
                  d)
                (loop (+ k 1) pts2 fs2)))))))

;; ==================== Vectorized Contour Heatmap Colormap ====================

(define (make-landscape-image fn bounds f-star grid-n)
  "Compute a crisp log-scaled heatmap with embedded iso-contour lines as a [grid-n, grid-n, 3] float tensor."
  (no-grad
    (let* ((xmin (list-ref bounds 0)) (xmax (list-ref bounds 1))
           (ymin (list-ref bounds 2)) (ymax (list-ref bounds 3))
           (xs   (tensor-linspace xmin xmax grid-n))
           (ys   (tensor-linspace ymax ymin grid-n)) ; top row = ymax
           (gx   (((xs 'unsqueeze 0) 'expand (list grid-n grid-n)) 'reshape (list (* grid-n grid-n))))
           (gy   (((ys 'unsqueeze 1) 'expand (list grid-n grid-n)) 'reshape (list (* grid-n grid-n))))
           (grid (tensor-stack (list gx gy) 1))
           (vals ((fn grid) 'reshape (list grid-n grid-n)))
           ;; Log-compress dynamic range: log(1 + max(0, f - f*))
           (rel  (nn-relu (vals 'sub f-star)))
           (lv   ((rel 'add 1.0) 'log))
           (mx   (max 1e-4 ((lv 'max) 'item)))
           (t    ((lv 'div mx) 'clamp 0.0 1.0))
           ;; Subtle bright iso-contour bands every 1/16 of normalized log-height
           (phase ((t 'mul (* 16.0 6.283185)) 'cos))
           (band  (((phase 'sub 0.94) 'clamp 0.0 1.0) 'mul 2.8))
           ;; Deep midnight-indigo -> ocean-blue -> teal -> amber-copper palette
           (t2 (* t t))
           (r  (+ (* 0.85 t2) (* 0.08 t) 0.04 (* 0.25 band)))
           (g  (+ (* 0.42 (tensor-sin (* t 3.14159))) (* 0.14 t2) (* 0.26 band) 0.06))
           (b  (+ (tensor-clamp (+ 0.48 (* -0.45 t)) 0.08 1.0) (* 0.05 t2) (* 0.30 band))))
      (tensor-stack (list (r 'clamp 0.0 1.0)
                          (g 'clamp 0.0 1.0)
                          (b 'clamp 0.0 1.0))
                    2))))

;; ==================== Main Qt 6 Studio Window ====================

(define-class OptimStudio (Window)
  (fields (map-w 580) (map-h 540) (conv-w 380) (conv-h 215)
          map-canvas conv-canvas timer
          (bench-idx 0)
          (x0 '(-1.2 1.0))
          (bg-img #f)
          (enabled (make-dict))
          (traces '())        ; list of (spec . trace-dict)
          (anim-step 0)
          (max-step 0)
          (animating? #t)
          lbl-x0 lbl-table btn-play)

  (constructor ()
    (super 'init "LiTorch Optimization Trajectory Studio — CG / BFGS / L-BFGS / Newton-CG" 1010 640)
    (self 'set-style! "QWidget { background: #070b16; color: #e2e8f0; font-family: sans-serif; font-size: 12px; }
                       QPushButton { background: #1e293b; border: 1px solid #334155; border-radius: 5px; padding: 5px 10px; color: #f8fafc; }
                       QPushButton:hover { background: #334155; }
                       QComboBox { background: #1e293b; border: 1px solid #334155; border-radius: 5px; padding: 4px 8px; }")

    (for-each (lambda (sp) (dict-set! enabled (car sp) (list-ref sp 3))) *opt-specs*)

    (setq map-canvas  (Canvas map-w map-h)
          conv-canvas (Canvas conv-w conv-h))
    (map-canvas  'set-min-size! map-w map-h)
    (map-canvas  'set-keep-aspect! #t)
    (conv-canvas 'set-min-size! conv-w conv-h)
    (conv-canvas 'set-keep-aspect! #t)

    (let* ((lbl-title (Label "Optimization Trajectory Studio"))
           (lbl-hint  (Label "Click anywhere on the contour map to set x0 and race optimizers!"))
           (cb-bench  (ComboBox))
           (btn-full  (Button "Show Full"))
           (btn-step  (Button "Step +1"))
           (btn-reset (Button "Reset x0"))
           (chk-grid  (Grid))
           (btn-row   (HBox))
           (side      (VBox))
           (root      (HBox)))

      (setq lbl-x0    (Label "Start x0 = (-1.2, 1.0)")
            lbl-table (Label "")
            btn-play  (Button "Pause"))

      (lbl-title 'set-style! "font-size: 16px; font-weight: bold; color: #38bdf8;")
      (lbl-hint  'set-style! "font-size: 11px; color: #94a3b8;")
      (lbl-x0    'set-style! "font-family: monospace; font-size: 11px; color: #facc15;")
      (lbl-table 'set-style! "font-family: monospace; font-size: 10px; color: #cbd5e1;")

      (for-each (lambda (b) (cb-bench 'add-item! (car b))) *benchmarks*)
      (cb-bench 'on-change
        (lambda (idx txt)
          (setq bench-idx idx
                x0 (list-ref (list-ref *benchmarks* idx) 3))
          (self 'rebuild-landscape!)
          (self 'recompute-traces! #t)))

      ;; Color-coded optimizer checkboxes in a compact 2-column grid
      (let loop ((i 0) (sps *opt-specs*))
        (when (pair? sps)
          (let* ((sp  (car sps))
                 (key (car sp))
                 (lbl (cadr sp))
                 (col (caddr sp))
                 (on? (list-ref sp 3))
                 (chk (CheckBox lbl)))
            (chk 'set-checked! on?)
            (chk 'set-style! (string-append "color: " col "; font-weight: bold; font-size: 11px;"))
            (chk 'on-toggle
              (lambda (checked?)
                (dict-set! enabled key checked?)
                (self 'recompute-traces! #f)))
            (chk-grid 'add-at chk (quotient i 2) (% i 2))
            (loop (+ i 1) (cdr sps)))))

      (btn-play 'on-click
        (lambda ()
          (if (>= anim-step max-step)
              (setq anim-step 0 animating? #t)
              (setq animating? (not animating?)))
          (btn-play 'set-text! (if animating? "Pause" "Animate"))))

      (btn-step 'on-click
        (lambda ()
          (setq animating? #f
                anim-step (min max-step (+ anim-step 1)))
          (btn-play 'set-text! "Animate")
          (self 'render!)))

      (btn-full 'on-click
        (lambda ()
          (setq animating? #f anim-step max-step)
          (btn-play 'set-text! "Replay")
          (self 'render!)))

      (btn-reset 'on-click
        (lambda ()
          (setq x0 (list-ref (list-ref *benchmarks* bench-idx) 3))
          (self 'recompute-traces! #t)))

      ;; Click anywhere on the 2D landscape to pick a new starting point x0!
      (map-canvas 'on-mouse-press
        (lambda (px py btn)
          (let ((wpt (self 'px->world px py)))
            (setq x0 wpt)
            (self 'recompute-traces! #t))))

      (btn-row 'set-spacing! 6)
      (btn-row 'add btn-play) (btn-row 'add btn-step)
      (btn-row 'add btn-full) (btn-row 'add btn-reset)

      (side 'set-spacing! 7)
      (side 'set-margins! 6 6 6 6)
      (side 'add lbl-title)
      (side 'add lbl-hint)
      (side 'add (Label "Benchmark Landscape:"))
      (side 'add cb-bench)
      (side 'add lbl-x0)
      (side 'add btn-row)
      (side 'add (Label "Active Optimizers:"))
      (side 'add chk-grid)
      (side 'add (Label "Convergence: log10(f(x_k) - f*)"))
      (side 'add conv-canvas)
      (side 'add lbl-table)
      (side 'add-stretch 1)

      (root 'set-margins! 10 10 10 10)
      (root 'set-spacing! 10)
      (root 'add map-canvas 1)
      (root 'add side 0)
      (self 'set-layout! root))

    (setq timer (Timer))
    (timer 'on-timeout (lambda () (self 'tick!)))
    (self 'rebuild-landscape!)
    (self 'recompute-traces! #t))

  (method (cur-bench) (list-ref *benchmarks* bench-idx))

  (method (world->px wx wy)
    (let* ((b    (list-ref (self 'cur-bench) 2))
           (xmin (list-ref b 0)) (xmax (list-ref b 1))
           (ymin (list-ref b 2)) (ymax (list-ref b 3)))
      (list (* (/ (- wx xmin) (- xmax xmin)) map-w)
            (* (/ (- ymax wy) (- ymax ymin)) map-h))))

  (method (px->world px py)
    (let* ((b    (list-ref (self 'cur-bench) 2))
           (xmin (list-ref b 0)) (xmax (list-ref b 1))
           (ymin (list-ref b 2)) (ymax (list-ref b 3)))
      (list (+ xmin (* (/ px map-w) (- xmax xmin)))
            (- ymax (* (/ py map-h) (- ymax ymin))))))

  (method (rebuild-landscape!)
    (let* ((b      (self 'cur-bench))
           (fn     (list-ref b 1))
           (bounds (list-ref b 2))
           (fstar  (list-ref b 4))
           (rgb    (make-landscape-image fn bounds fstar 180)))
      (setq bg-img ((Image rgb #f) 'scale map-w map-h #t))))

  (method (recompute-traces! restart-anim?)
    (let* ((b  (self 'cur-bench))
           (fn (list-ref b 1))
           (acc '())
           (ms  1))
      (for-each
        (lambda (sp)
          (when (dict-ref enabled (car sp) #f)
            (let ((tr (run-optimizer-trace fn x0 (car sp) (list-ref sp 4))))
              (set! acc (cons (cons sp tr) acc))
              (set! ms  (max ms (dict-ref tr 'nit))))))
        *opt-specs*)
      (setq traces (reverse acc)
            max-step ms)
      (if restart-anim?
          (begin (setq anim-step 1 animating? #t) (btn-play 'set-text! "Pause"))
          (setq anim-step (min anim-step max-step)))
      (lbl-x0 'set-text! (format "Start x0 = (~a, ~a)  [click map to move]"
                                 (fmt3 (car x0)) (fmt3 (cadr x0))))
      (self 'update-leaderboard!)
      (self 'render!)))

  (method (update-leaderboard!)
    (let* ((lines
             (map (lambda (pair)
                    (let* ((sp  (car pair))
                           (tr  (cdr pair))
                           (lbl (cadr sp))
                           (nit (dict-ref tr 'nit))
                           (nev (dict-ref tr 'nfev))
                           (fv  (dict-ref tr 'fun))
                           (ok? (if (dict-ref tr 'converged?) "OK" "--")))
                      (format "~a | it=~a ev=~a f=~a [~a]"
                              (let loop ((s lbl)) (if (>= (string-length s) 18) s (loop (string-append s " "))))
                              nit nev (fmt-loss (abs (- fv (list-ref (self 'cur-bench) 4)))) ok?)))
                  traces))
           (txt (if (null? lines)
                    "Enable at least one optimizer above."
                    (let loop ((xs lines) (acc ""))
                      (if (null? xs) acc
                          (loop (cdr xs) (if (= (string-length acc) 0)
                                             (car xs)
                                             (string-append acc "\n" (car xs)))))))))
      (lbl-table 'set-text! txt)))

  (method (tick!)
    (when animating?
      (if (< anim-step max-step)
          (begin
            (setq anim-step (+ anim-step 1))
            (self 'render!))
          (begin
            (setq animating? #f)
            (btn-play 'set-text! "Replay")
            (self 'render!)))))

  (method (take-up-to lst k)
    (let loop ((xs lst) (i 0) (acc '()))
      (if (or (null? xs) (> i k))
          (reverse acc)
          (loop (cdr xs) (+ i 1) (cons (car xs) acc)))))

  (method (render-map!)
    (map-canvas 'clear "#070b16")
    (when bg-img (map-canvas 'draw-image bg-img 0 0 map-w map-h 0.0 1.0 #t))

    ;; Coordinate axes & tick labels
    (let* ((b    (self 'cur-bench))
           (bnds (list-ref b 2))
           (mins (list-ref b 5))
           (orig (self 'world->px 0.0 0.0)))
      (when (and (>= (car orig) 0) (<= (car orig) map-w))
        (map-canvas 'draw-line (car orig) 0 (car orig) map-h "#38ffffff" 1.0))
      (when (and (>= (cadr orig) 0) (<= (cadr orig) map-h))
        (map-canvas 'draw-line 0 (cadr orig) map-w (cadr orig) "#38ffffff" 1.0))

      ;; Mark global minima with bright emerald/gold crosshairs
      (for-each
        (lambda (m)
          (let ((mp (self 'world->px (car m) (cadr m))))
            (map-canvas 'draw-circle (car mp) (cadr mp) 9.0 #f "#4ade80" 2.0)
            (map-canvas 'draw-line (- (car mp) 12) (cadr mp) (+ (car mp) 12) (cadr mp) "#4ade80" 1.5)
            (map-canvas 'draw-line (car mp) (- (cadr mp) 12) (car mp) (+ (cadr mp) 12) "#4ade80" 1.5)
            (map-canvas 'draw-circle (car mp) (cadr mp) 3.0 "#ffffff" #f)))
        mins)

      ;; Draw each active optimizer's trajectory up to `anim-step`
      (for-each
        (lambda (pair)
          (let* ((sp   (car pair))
                 (col  (caddr sp))
                 (tr   (cdr pair))
                 (pts  (self 'take-up-to (dict-ref tr 'points) anim-step))
                 (spts (map (lambda (p) (self 'world->px (car p) (cadr p))) pts)))
            (when (>= (length spts) 2)
              (map-canvas 'draw-polyline spts col 2.3))
            ;; Subtle step dots along path
            (for-each (lambda (p) (map-canvas 'draw-circle (car p) (cadr p) 2.2 col #f)) spts)
            ;; Active head beacon
            (when (pair? spts)
              (let ((head (list-ref spts (- (length spts) 1))))
                (map-canvas 'draw-circle (car head) (cadr head) 5.5 col "#070b16" 1.5)))))
        traces)

      ;; Starting point x0 marker
      (let ((p0 (self 'world->px (car x0) (cadr x0))))
        (map-canvas 'draw-circle (car p0) (cadr p0) 7.0 "#ef4444" "#ffffff" 2.0)
        (map-canvas 'draw-text (+ (car p0) 10) (- (cadr p0) 6) "x0" "#ffffff" 10))

      ;; Top title bar + step counter + color legend
      (map-canvas 'draw-rect 10 10 310 34 "#cc070b16" "#334155" 1.0)
      (map-canvas 'draw-text 20 31 (format "~a  (step ~a/~a)" (car b) anim-step max-step) "#f8fafc" 11)

      ;; Compact legend box in bottom-left
      (when (pair? traces)
        (let* ((lh (+ 14 (* (length traces) 16))))
          (map-canvas 'draw-rect 10 (- map-h lh 10) 168 lh "#cc070b16" "#334155" 1.0)
          (let loop ((i 0) (ts traces))
            (when (pair? ts)
              (let* ((sp  (caar ts))
                     (lbl (cadr sp))
                     (col (caddr sp))
                     (yy  (+ (- map-h lh 2) (* i 16))))
                (map-canvas 'draw-line 18 yy 36 yy col 3.0)
                (map-canvas 'draw-text 44 (+ yy 4) lbl "#e2e8f0" 9)
                (loop (+ i 1) (cdr ts)))))))

      ;; Domain corner labels
      (map-canvas 'draw-text (- map-w 72) (- map-h 10)
                  (format "[~a, ~a]" (list-ref bnds 1) (list-ref bnds 2)) "#94a3b8" 8)
      (map-canvas 'draw-text (- map-w 72) 18
                  (format "[~a, ~a]" (list-ref bnds 1) (list-ref bnds 3)) "#94a3b8" 8))
    (map-canvas 'update!))

  (method (render-conv!)
    (conv-canvas 'clear "#0b1120")
    (let* ((pad-l 42) (pad-r 14) (pad-t 24) (pad-b 24)
           (pw (- conv-w pad-l pad-r))
           (ph (- conv-h pad-t pad-b))
           (fstar (list-ref (self 'cur-bench) 4))
           (log-min -12.0)
           (log-max 3.0)
           (max-x (max 10 max-step)))
      ;; Compute dynamic log-max from initial loss
      (when (pair? traces)
        (let* ((f0 (car (dict-ref (cdar traces) 'losses)))
               (l0 (/ (log (max 1e-12 (abs (- f0 fstar)))) (log 10.0))))
          (set! log-max (max 1.0 (+ (ceiling l0) 0.5)))))
      ;; Plot frame & horizontal decade gridlines
      (conv-canvas 'draw-rect pad-l pad-t pw ph "#0f172a" "#334155" 1.0)
      (conv-canvas 'draw-text pad-l 16 "log10(f(x_k) - f*) vs Iteration" "#e2e8f0" 10)
      (for-each
        (lambda (dec)
          (when (and (>= dec log-min) (<= dec log-max))
            (let ((py (+ pad-t (* (/ (- log-max dec) (- log-max log-min)) ph))))
              (conv-canvas 'draw-line pad-l py (+ pad-l pw) py "#1e293b" 1.0)
              (conv-canvas 'draw-text 4 (+ py 4) (format "1e~a" dec) "#94a3b8" 8))))
        '(-12 -9 -6 -3 0 2 4))

      ;; Plot each optimizer's convergence curve
      (for-each
        (lambda (pair)
          (let* ((sp   (car pair))
                 (col  (caddr sp))
                 (tr   (cdr pair))
                 (ls   (self 'take-up-to (dict-ref tr 'losses) anim-step))
                 (pts  (let loop ((i 0) (xs ls) (acc '()))
                         (if (null? xs)
                             (reverse acc)
                             (let* ((gap (max 1e-12 (abs (- (car xs) fstar))))
                                    (lg  (max log-min (min log-max (/ (log gap) (log 10.0)))))
                                    (px  (+ pad-l (* (/ i max-x) pw)))
                                    (py  (+ pad-t (* (/ (- log-max lg) (- log-max log-min)) ph))))
                               (loop (+ i 1) (cdr xs) (cons (list px py) acc)))))))
            (when (>= (length pts) 2)
              (conv-canvas 'draw-polyline pts col 2.0))
            (when (pair? pts)
              (let ((last (list-ref pts (- (length pts) 1))))
                (conv-canvas 'draw-circle (car last) (cadr last) 3.5 col "#0b1120" 1.0)))))
        traces)
      (conv-canvas 'draw-text (+ pad-l (* 0.42 pw)) (- conv-h 6)
                   (format "iter (0..~a)" max-x) "#94a3b8" 9))
    (conv-canvas 'update!))

  (method (render!)
    (self 'render-map!)
    (self 'render-conv!)))

;; ==================== Entrypoint ====================

(define app (Application))
(define studio (OptimStudio))
(studio 'show)

(cond
  (*smoke?*
   ;; Render full converged trajectories on Rosenbrock and capture both canvases!
   (set-field! studio 'animating? #f)
   (set-field! studio 'anim-step (field studio 'max-step))
   (studio 'render!)
   (app 'process-events)
   ((field studio 'map-canvas)  'save! "/tmp/optim_gui_map.png")
   ((field studio 'conv-canvas) 'save! "/tmp/optim_gui_conv.png")
   (println (format "PASS: optim_gui_demo smoke-test | methods=~a | max-step=~a"
                    (length (field studio 'traces)) (field studio 'max-step)))
   (studio 'close)
   (app 'process-events))
  ((not *repl?*)
   ((field studio 'timer) 'start! 45)
   (app 'run))
  (else
   ((field studio 'timer) 'start! 45)))
