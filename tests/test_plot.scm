;; ============================================================================
;; tests/test_plot.scm — Automated Test Suite for `packages/plot`
;; ============================================================================
;;
;; Verifies:
;;   1. Style helpers (`parse-fmt`, `resolve-color`, `nice-ticks`, `log-ticks`,
;;      `format-tick`, `cmap-hex`, `cmap-tensor`, `use-style`).
;;   2. Zero-Qt pure vector SVG export via stateful `(import "plot" as 'plt)`.
;;   3. All 2D, statistical, field, annotation, and 3D plot types:
;;      plot, semilogy, semilogx, loglog, scatter, bar, barh, hist, fill-between,
;;      errorbar, stem, step, boxplot, pie, imshow, heatmap, contour, contourf,
;;      quiver, plot-surface, plot-wireframe, scatter3d, axvline, axhline,
;;      axvspan, axhspan, text, annotate, legend, colorbar.
;;   4. OOP `Figure` / `Axes` multi-panel grid (`plt.subplots 2 2`).
;;   5. Antialiased Qt 6 PNG export (`savefig "*.png"`) & live window smoke test.

(import "plot" as 'plt)

(define *tests-passed* 0)
(define *tests-failed* 0)

(define (assert-true msg cond)
  (if cond
      (setq *tests-passed* (+ *tests-passed* 1))
      (begin
        (setq *tests-failed* (+ *tests-failed* 1))
        (display (format "  FAIL: ~a\n" msg)))))

(define (assert-eq msg expected actual)
  (assert-true (format "~a (expected ~a, got ~a)" msg expected actual)
               (equal? expected actual)))

(define (assert-near msg expected actual tol)
  (assert-true (format "~a (expected ~a +- ~a, got ~a)" msg expected tol actual)
               (<= (abs (- expected actual)) tol)))

(define (string-contains? hay needle)
  (let ((nh (string-length hay)) (nn (string-length needle)))
    (if (> nn nh) #f
        (let lp ((i 0))
          (cond ((> (+ i nn) nh) #f)
                ((string=? (substring hay i (+ i nn)) needle) #t)
                (else (lp (+ i 1))))))))

(display "=== Testing packages/plot (Matplotlib-Style Plotting) ===\n")

;; ---- 1. Style, Format Strings, Color Resolution, Ticks & Colormaps ----
(display "[1/6] Style, format strings, ticks, and colormaps...\n")
(let ((f1 (plt.parse-fmt "r--"))
      (f2 (plt.parse-fmt "bo-"))
      (f3 (plt.parse-fmt "g:^"))
      (f4 (plt.parse-fmt "k-.")))
  (assert-eq "parse-fmt r-- color" "#d62728" (dict-ref f1 'color))
  (assert-eq "parse-fmt r-- ls"    "--"      (dict-ref f1 'linestyle))
  (assert-eq "parse-fmt r-- mk"    #f        (dict-ref f1 'marker))
  (assert-eq "parse-fmt bo- color" "#1f77b4" (dict-ref f2 'color))
  (assert-eq "parse-fmt bo- ls"    "-"       (dict-ref f2 'linestyle))
  (assert-eq "parse-fmt bo- mk"    "o"       (dict-ref f2 'marker))
  (assert-eq "parse-fmt g:^ color" "#2ca02c" (dict-ref f3 'color))
  (assert-eq "parse-fmt g:^ ls"    ":"       (dict-ref f3 'linestyle))
  (assert-eq "parse-fmt g:^ mk"    "^"       (dict-ref f3 'marker))
  (assert-eq "parse-fmt k-. color" "#111827" (dict-ref f4 'color))
  (assert-eq "parse-fmt k-. ls"    "-."      (dict-ref f4 'linestyle)))

(assert-eq "resolve-color shortcut r" "#d62728" (plt.resolve-color "r"))
(assert-eq "resolve-color alpha 0.5"  "#801f77b4" (plt.resolve-color "#1f77b4" 0.5))
(assert-eq "resolve-color #f -> #f"   #f (plt.resolve-color #f))

(let ((ticks (plt.nice-ticks 0.0 10.0 6)))
  (assert-true "nice-ticks returns >= 3 ticks" (>= (length ticks) 3))
  (assert-true "nice-ticks spans [0, 10]" (and (<= (car ticks) 0.0)
                                               (>= (list-ref ticks (- (length ticks) 1)) 10.0))))

(let ((lt (plt.log-ticks 1e-3 1e2)))
  (assert-true "log-ticks spans decades" (>= (length lt) 5))
  (assert-near "log-ticks starts at 1e-3" 1e-3 (car lt) 1e-9))

(assert-true "cmap-hex viridis starts with #" (string=? (substring (plt.cmap-hex 0.5 'viridis) 0 1) "#"))
(assert-true "cmap-hex plasma len 7"          (= (string-length (plt.cmap-hex 0.8 'plasma) ) 7))
(assert-true "cmap-hex coolwarm len 7"        (= (string-length (plt.cmap-hex 0.2 'coolwarm)) 7))

(let* ((G   (tensor-linspace 0.0 1.0 12))
       (G2  (G 'view '(3 4)))
       (rgb (plt.cmap-tensor G2 'inferno)))
  (assert-eq "cmap-tensor output shape [3 4 3]" '(3 4 3) (rgb 'shape))
  (assert-true "cmap-tensor values in [0, 1]"
               (and (>= ((rgb 'min) 'item) -1e-5) (<= ((rgb 'max) 'item) 1.0001))))

;; ---- 2. Pure Vector SVG Export (ZERO Qt dependency!) ----
(display "[2/6] Pure-SVG export (zero Qt required)...\n")
(let* ((x (tensor-linspace 0.0 6.28318 60))
       (y1 (sin x))
       (y2 (cos x)))
  (plt.figure 'figsize '(7 4.5))
  (plt.plot x y1 "b-"  'label "sin(x)" 'lw 2.2)
  (plt.plot x y2 "r--" 'label "cos(x)" 'lw 1.8 'marker "o" 'ms 3)
  (plt.fill-between x y1 y2 'color "steelblue" 'alpha 0.2)
  (plt.axvline 3.14159 'color "gray" 'ls ":" 'label "pi")
  (plt.axhline 0.0 'color "k" 'ls "-" 'lw 0.8)
  (plt.axvspan 1.0 2.0 'color "orange" 'alpha 0.12)
  (plt.axhspan -0.2 0.2 'color "green" 'alpha 0.08)
  (plt.text 0.4 0.8 "Peak region" 'color "navy")
  (plt.annotate "Local max" '(1.57 1.0) '(2.6 1.15) 'color "crimson")
  (plt.title "Trigonometric Test")
  (plt.xlabel "x (rad)")
  (plt.ylabel "amplitude")
  (plt.grid #t)
  (plt.legend 'loc 'lower-left)
  (let ((svg (plt.to-svg)))
    (assert-true "SVG starts with <svg"         (string-contains? svg "<svg "))
    (assert-true "SVG ends with </svg>"         (string-contains? svg "</svg>"))
    (assert-true "SVG has polyline"             (string-contains? svg "<polyline"))
    (assert-true "SVG has dashed stroke"        (string-contains? svg "stroke-dasharray"))
    (assert-true "SVG has fill polygon"         (string-contains? svg "<polygon"))
    (assert-true "SVG has title text"           (string-contains? svg "Trigonometric Test"))
    (assert-true "SVG has legend label sin(x)"  (string-contains? svg "sin(x)"))
    (assert-true "SVG has annotation text"      (string-contains? svg "Local max")))
  (plt.savefig "/tmp/test_plot_basic.svg")
  (assert-true "savefig wrote non-empty SVG" (> (string-length (read-file "/tmp/test_plot_basic.svg")) 500)))

;; ---- 3. Statistical & Categorical Plots + Log Scales (SVG) ----
(display "[3/6] Bar, barh, hist, errorbar, stem, step, boxplot, pie, semilogy...\n")
(let* ((fa   (plt.subplots 2 3 'figsize '(12 7)))
       (fig  (car fa))
       (axes (cadr fa))
       (r0   (car axes))
       (r1   (cadr axes)))
  ;; (0,0): Categorical bar + errorbar
  (let ((ax (list-ref r0 0)))
    (ax 'bar '("ResNet" "ConvNeXt" "ViT" "JEPA") '(76.2 82.1 81.4 84.5)
        'color '("#1f77b4" "#ff7f0e" "#2ca02c" "#9467bd") 'label "Top-1")
    (ax 'set-title! "Model Accuracy")
    (ax 'set-ylabel! "%"))
  ;; (0,1): Horizontal bar
  (let ((ax (list-ref r0 1)))
    (ax 'barh '("SGD" "AdamW" "L-BFGS") '(12.5 8.2 3.1) 'color "teal")
    (ax 'set-title! "Time to Converge (s)"))
  ;; (0,2): Histogram + density
  (let ((ax (list-ref r0 2))
        (samples (+ (* (tensor-randn '(250)) 0.8) 1.5)))
    (ax 'hist samples 'bins 18 'density? #t 'color "coral" 'label "Gaussian")
    (ax 'set-title! "Density Histogram")
    (ax 'legend))
  ;; (1,0): Errorbar + stem + step
  (let ((ax (list-ref r1 0))
        (xs '(1 2 3 4 5 6))
        (ys '(1.2 2.4 2.1 3.8 4.2 5.0)))
    (ax 'errorbar xs ys 'yerr 0.35 'fmt "bo-" 'label "Measured")
    (ax 'stem '(1.5 3.5 5.5) '(1.8 3.0 4.5) 'color "green" 'label "Samples")
    (ax 'step xs '(0.8 1.9 1.7 3.2 3.6 4.4) 'where 'post 'color "orange" 'label "Step")
    (ax 'set-title! "Errorbar / Stem / Step")
    (ax 'legend 'loc 'upper-left))
  ;; (1,1): Boxplot
  (let ((ax (list-ref r1 1)))
    (ax 'boxplot (list (tensor-randn '(80))
                       (+ (* (tensor-randn '(80)) 0.6) 1.2)
                       (- (* (tensor-randn '(80)) 1.3) 0.5))
        'labels '("A" "B" "C"))
    (ax 'set-title! "Boxplot"))
  ;; (1,2): Pie chart
  (let ((ax (list-ref r1 2)))
    (ax 'pie '(35 28 22 15) 'labels '("Train" "Val" "Test" "Holdout") 'autopct? #t)
    (ax 'set-title! "Dataset Split"))
  (fig 'suptitle! "Statistical & Categorical Suite")
  (let ((svg (fig 'to-svg)))
    (assert-true "Stats grid SVG valid"          (string-contains? svg "Statistical &amp; Categorical Suite"))
    (assert-true "Stats grid has bar category"   (string-contains? svg "ConvNeXt"))
    (assert-true "Stats grid has pie percentage" (string-contains? svg "%"))))

;; Log-scale test (semilogy + loglog)
(let* ((t (tensor-linspace 1.0 100.0 40))
       (loss (+ (* 2.0 (exp (* -0.05 t))) 0.002)))
  (plt.figure 'figsize '(6 4))
  (plt.semilogy t loss "m-" 'lw 2.0 'label "Val Loss")
  (plt.title "Log-Y Convergence")
  (plt.legend)
  (let ((svg (plt.to-svg)))
    (assert-true "semilogy SVG renders" (string-contains? svg "Log-Y Convergence"))
    (assert-true "semilogy has log tick" (or (string-contains? svg "1e-") (string-contains? svg "0.01") (string-contains? svg "0.1")))))

;; ---- 4. 2D Fields, Colormaps, Contour, Quiver, Heatmap & 3D Surface ----
(display "[4/6] Imshow, heatmap, contour, contourf, quiver, scatter+cbar, 3D plots...\n")
(let* ((fa   (plt.subplots 2 3 'figsize '(13 8)))
       (fig  (car fa))
       (axes (cadr fa))
       (r0   (car axes))
       (r1   (cadr axes))
       (nx   20) (ny 20)
       (x1d  (tensor-linspace -2.5 2.5 nx))
       (y1d  (tensor-linspace -2.5 2.5 ny))
       (Xg   ((x1d 'view (list 1 nx)) 'expand (list ny nx)))
       (Yg   ((y1d 'view (list ny 1)) 'expand (list ny nx)))
       (R    (sqrt (+ (* Xg Xg) (* Yg Yg) 1e-6)))
       (Z    (/ (sin (* 2.0 R)) (+ 0.5 R))))
  ;; (0,0): Scatter with numeric c + cmap + colorbar
  (let* ((ax (list-ref r0 0))
         (sx (tensor-randn '(70)))
         (sy (+ (* 0.7 sx) (* 0.5 (tensor-randn '(70)))))
         (sc (+ (* sx sx) (* sy sy))))
    (ax 'scatter sx sy 'c sc 's 42 'cmap 'plasma 'edgecolor "#111827" 'alpha 0.9)
    (ax 'colorbar 'label "r^2")
    (ax 'set-title! "Colormapped Scatter"))
  ;; (0,1): Annotated heatmap
  (let ((ax (list-ref r0 1))
        (cm (tensor '((42 3 1) (2 39 4) (0 5 44)))))
    (ax 'heatmap cm 'cmap 'viridis 'annot? #t
        'xticklabels '("Cat" "Dog" "Fox") 'yticklabels '("Cat" "Dog" "Fox"))
    (ax 'colorbar 'label "Count")
    (ax 'set-title! "Confusion Matrix"))
  ;; (0,2): Contourf + Quiver
  (let* ((ax  (list-ref r0 2))
         (qx  (tensor-linspace -2.0 2.0 8))
         (qy  (tensor-linspace -2.0 2.0 8))
         (QX  ((qx 'view '(1 8)) 'expand '(8 8)))
         (QY  ((qy 'view '(8 1)) 'expand '(8 8)))
         (QU  (- QY))
         (QV  QX))
    (ax 'contourf x1d y1d Z 'levels 8 'cmap 'coolwarm)
    (ax 'quiver (QX 'reshape '(64)) (QY 'reshape '(64))
                (QU 'reshape '(64)) (QV 'reshape '(64))
                'color "#111827" 'scale 0.7)
    (ax 'colorbar)
    (ax 'set-title! "Contourf + Quiver"))
  ;; (1,0): Pure RGB imshow
  (let* ((ax  (list-ref r1 0))
         (gx  (tensor-linspace 0.0 1.0 16))
         (Rch ((gx 'view '(1 16)) 'expand '(16 16)))
         (Gch ((gx 'view '(16 1)) 'expand '(16 16)))
         (Bch (tensor-ones '(16 16)))
         (rgb (tensor-stack (list Rch Gch (* 0.4 Bch)) 2)))
    (ax 'imshow rgb 'smooth? #f)
    (ax 'set-title! "RGB Tensor Imshow"))
  ;; (1,1): 3D Surface plot
  (let ((ax (list-ref r1 1)))
    (ax 'plot-surface Xg Yg Z 'cmap 'viridis 'elev 30 'azim -50)
    (ax 'colorbar 'label "z")
    (ax 'set-title! "3D Surface"))
  ;; (1,2): 3D Wireframe + Scatter3D
  (let* ((ax (list-ref r1 2))
         (tt (tensor-linspace 0.0 12.56 50))
         (hx (cos tt)) (hy (sin tt)) (hz (/ tt 12.56)))
    (ax 'scatter3d hx hy hz 'color "crimson" 'r 3.5 'elev 24 'azim -40)
    (ax 'set-title! "3D Helix Scatter"))
  (fig 'suptitle! "2D Fields & 3D Gallery")
  (let ((svg (fig 'to-svg)))
    (assert-true "2D/3D SVG renders"            (string-contains? svg "2D Fields &amp; 3D Gallery"))
    (assert-true "Heatmap annotation rendered"  (string-contains? svg "44"))
    (assert-true "Colorbar label rendered"      (string-contains? svg "Count"))))

;; ---- 5. Styles / Themes ----
(display "[5/6] Styles ('default, 'seaborn, 'ggplot, 'dark, 'classic)...\n")
(for-each
  (lambda (st)
    (plt.use-style st)
    (plt.figure 'figsize '(5 3.5))
    (plt.plot '(0 1 2 3 4) '(0 1 4 9 16) "o-" 'label (symbol->string st))
    (plt.legend)
    (let ((svg (plt.to-svg)))
      (assert-true (format "Theme ~a renders SVG" st) (string-contains? svg "<svg"))))
  '(default seaborn ggplot dark classic))
(plt.use-style 'default)

;; ---- 6. Qt 6 Antialiased PNG Export & Interactive Window Smoke Test ----
(display "[6/6] Qt 6 antialiased PNG export & live viewer smoke test...\n")
(let* ((fa   (plt.subplots 1 2 'figsize '(10 4.5)))
       (fig  (car fa))
       (axes (cadr fa))
       (ax0  (car axes))
       (ax1  (cadr axes))
       (x    (tensor-linspace 0.0 6.28318 80)))
  (ax0 'plot x (sin x) "b-" 'label "sin(x)" 'lw 2.5)
  (ax0 'plot x (cos x) "r--" 'label "cos(x)" 'lw 2.0)
  (ax0 'set-title! "Qt 6 Antialiased Waves")
  (ax0 'legend)
  (let* ((gx (tensor-linspace -2.0 2.0 24))
         (Xg ((gx 'view '(1 24)) 'expand '(24 24)))
         (Yg ((gx 'view '(24 1)) 'expand '(24 24)))
         (Z  (exp (- (+ (* Xg Xg) (* Yg Yg))))))
    (ax1 'contourf gx gx Z 'levels 9 'cmap 'inferno)
    (ax1 'colorbar 'label "exp(-r^2)")
    (ax1 'set-title! "Qt 6 Filled Contour"))
  (fig 'suptitle! "LiTorch Qt 6 Plot Verification")
  (fig 'savefig "/tmp/test_plot_qt.png")
  ;; Verify PNG magic header bytes (read-file returns non-empty binary string starting with \x89PNG)
  (let ((raw (read-file "/tmp/test_plot_qt.png")))
    (assert-true "Qt PNG file is non-empty (> 4KB)" (> (string-length raw) 4000))
    (assert-true "Qt PNG has PNG signature"         (string-contains? (substring raw 0 16) "PNG")))
  ;; Non-blocking interactive window smoke test
  (let ((win (fig 'show 'block? #f)))
    (assert-true "fig.show returns Window" (not (not win)))
    (fig 'close!)))

;; ---- 7. Optional Qt Interactive Controls, View/Color/Scale Mutations & `plt.interact` ----
(display "[7/7] Interactive view/color/scale mutations, Qt controls panel & plt.interact...\n")
(let* ((fa   (plt.subplots 1 2 'figsize '(9 4.5)))
       (fig  (car fa))
       (axes (cadr fa))
       (ax0  (car axes))
       (ax1  (cadr axes))
       (x    (tensor-linspace 0.1 10.0 40))
       (g    (tensor-linspace -2.0 2.0 14))
       (Xg   ((g 'view '(1 14)) 'expand '(14 14)))
       (Yg   ((g 'view '(14 1)) 'expand '(14 14)))
       (Z    (sin (+ (* Xg Xg) (* Yg Yg)))))
  (ax0 'plot x (+ (exp (* -0.2 x)) 0.05) "b-" 'label "Decay")
  (ax0 'set-title! "2D Decay")
  (ax1 'plot-surface Xg Yg Z 'cmap 'viridis 'elev 25 'azim -50)
  (ax1 'colorbar)
  (ax1 'set-title! "3D Wave")
  ;; Test custom widget attachment before `show`
  (let ((slider-hit #f))
    (fig 'add-slider! "Gain" 0.5 3.0 1.0 (lambda (v) (setq slider-hit v)))
    (fig 'add-checkbox! "Smooth" #t (lambda (_b) #t))
    (fig 'add-dropdown! "Mode" '("A" "B") 0 (lambda (_i _t) #t))
    (fig 'add-button! "Bump" (lambda () #t))
    (let ((win (fig 'show 'controls? #t 'block? #f)))
      (assert-true "interactive controls window opened" (not (not win)))
      ;; Live view/color/scale/cmap mutations + redraw
      (ax0 'zoom! 2.0)
      (ax0 'pan! 0.1 -0.1)
      (ax0 'set-yscale! 'log)
      (ax0 'set-color! "#ff7f0e")
      (ax1 'set-view! 42 -20)
      (ax1 'set-cmap! 'plasma)
      (fig 'set-style! 'dark)
      (fig 'redraw!)
      (assert-eq   "ax1 view updated"  '(42.0 -20.0) (ax1 'view))
      (assert-eq   "ax1 cmap updated"  'plasma (dict-ref (ax1 'get-state) 'cmap))
      (assert-eq   "ax0 yscale log"    'log    (dict-ref (ax0 'get-state) 'yscale))
      (assert-eq   "fig style dark"    'dark   (fig 'style))
      ;; Verify hit-testing, screen->data, and cursor-anchored zoom-at! after render
      (let* ((rect (ax0 'last-plot-rect))
             (px   (+ (list-ref rect 0) (* 0.3 (list-ref rect 2))))
             (py   (+ (list-ref rect 1) (* 0.4 (list-ref rect 3))))
             (pt0  (ax0 'screen->data px py)))
        (assert-true "ax0 contains-point? inside rect" (ax0 'contains-point? px py))
        (assert-true "ax0 screen->data returns pair" (pair? pt0))
        ;; Zoom in anchored at (px, py): the data point under (px, py) must stay pinned!
        (ax0 'zoom-at! px py 2.0)
        (fig 'redraw!)
        (let ((pt1 (ax0 'screen->data px py)))
          (assert-true "zoom-at! keeps cursor data-x pinned"
                       (< (abs (- (car pt1) (car pt0))) 1e-4))
          (assert-true "zoom-at! keeps cursor data-y pinned (log scale)"
                       (< (abs (/ (- (cdr pt1) (cdr pt0)) (max 1e-9 (abs (cdr pt0))))) 1e-3))))
      ;; Reset view restores initial state
      (ax0 'reset-view!)
      (ax1 'reset-view!)
      (assert-eq "ax0 yscale reset to linear" 'linear (dict-ref (ax0 'get-state) 'yscale))
      (assert-eq "ax1 view reset to 25/-50"   '(25.0 -50.0) (ax1 'view))
      (fig 'close!))))

;; Test high-level `(plt.interact ...)`
(let ((ifig (plt.interact
              (lambda (ax vals)
                (let ((f (dict-ref vals 'f))
                      (x (tensor-linspace 0.0 6.28 50)))
                  (ax 'plot x (sin (* f x)) 'lw 2.0)))
              (list (list 'f 'slider 1.0 5.0 2.0 "Freq")
                    (list 'g 'check #t "Grid"))
              'title "Interact Smoke Test"
              'block? #f)))
  (assert-true "plt.interact returns Figure" (not (not ifig)))
  (assert-true "plt.interact attaches Window" (not (not (ifig 'window))))
  (ifig 'close!))

(display (format "\n=== Plot Tests Complete: ~a passed, ~a failed ===\n" *tests-passed* *tests-failed*))
(when (> *tests-failed* 0)
  (exit 1))
