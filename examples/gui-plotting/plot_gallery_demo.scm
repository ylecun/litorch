;; ============================================================================
;; examples/gui-plotting/plot_gallery_demo.scm — Matplotlib-Style Plotting Gallery
;; ============================================================================
;;
;; Showcases `packages/plot` (`(import "plot" as 'plt)`) with a 2x3 multi-panel
;; scientific gallery + a dark-theme deep learning training curve figure!
;;
;; Usage:
;;   ./litorch examples/gui-plotting/plot_gallery_demo.scm              ; Interactive Qt 6 window
;;   ./litorch examples/gui-plotting/plot_gallery_demo.scm --smoke-test ; Headless PNG + SVG export

(import "plot" as 'plt)

(define *smoke-test?* (and (member "--smoke-test" *args*) #t))

;; ==================== Figure 1: 2x3 Scientific Plot Gallery ====================
(plt.use-style 'seaborn)
(define fa   (plt.subplots 2 3 'figsize '(14.4 8.8) 'dpi 100))
(define fig1 (car fa))
(define axes (cadr fa))
(define r0   (car axes))
(define r1   (cadr axes))

;; Panel (0, 0): Damped oscillation + confidence band + annotation + legend
(let* ((ax  (list-ref r0 0))
       (x   (tensor-linspace 0.0 10.0 160))
       (env (exp (* -0.22 x)))
       (y   (* env (sin (* 2.2 x))))
       (yhi (+ y (* 0.25 env)))
       (ylo (- y (* 0.25 env))))
  (ax 'fill-between x ylo yhi 'color "#1f77b4" 'alpha 0.22 'label "+/- 1 sigma")
  (ax 'plot x y   "b-"  'lw 2.4 'label "Damped sin")
  (ax 'plot x env "r--" 'lw 1.6 'label "Envelope")
  (ax 'axhline 0.0 'color "#6b7280" 'ls ":" 'lw 1.0)
  (ax 'annotate "1st Peak" '(0.68 0.86) '(2.6 0.98) 'color "#d62728")
  (ax 'set-title! "1. Line + Fill + Annotate")
  (ax 'set-xlabel! "Time (s)")
  (ax 'set-ylabel! "Amplitude")
  (ax 'legend 'loc 'upper-right))

;; Panel (0, 1): Colormapped scatter plot + colorbar
(let* ((ax (list-ref r0 1))
       (t  (tensor-linspace 0.0 12.56 140))
       (r  (+ 0.3 (* 0.22 t)))
       (nx (* 0.14 (tensor-randn '(140))))
       (ny (* 0.14 (tensor-randn '(140))))
       (sx (+ (* r (cos t)) nx))
       (sy (+ (* r (sin t)) ny))
       (sz (+ 25.0 (* 4.5 t))))
  (ax 'scatter sx sy 'c t 's sz 'cmap 'plasma 'edgecolor "#111827" 'alpha 0.88)
  (ax 'colorbar 'label "Phase theta")
  (ax 'set-title! "2. Colormapped Spiral Scatter")
  (ax 'set-xlabel! "x")
  (ax 'set-ylabel! "y"))

;; Panel (0, 2): Filled contour (`contourf`) + Quiver vector field
(let* ((ax  (list-ref r0 2))
       (g   (tensor-linspace -2.5 2.5 32))
       (Xg  ((g 'view '(1 32)) 'expand '(32 32)))
       (Yg  ((g 'view '(32 1)) 'expand '(32 32)))
       (Z   (- (exp (- (+ (* (- Xg 0.8) (- Xg 0.8)) (* (- Yg 0.6) (- Yg 0.6)))))
               (* 0.85 (exp (- (+ (* (+ Xg 0.9) (+ Xg 0.9)) (* (+ Yg 0.7) (+ Yg 0.7))))))))
       ;; Gradient arrows on coarse 9x9 grid
       (qg  (tensor-linspace -2.1 2.1 9))
       (QX  ((qg 'view '(1 9)) 'expand '(9 9)))
       (QY  ((qg 'view '(9 1)) 'expand '(9 9)))
       (e1  (exp (- (+ (* (- QX 0.8) (- QX 0.8)) (* (- QY 0.6) (- QY 0.6))))))
       (e2  (exp (- (+ (* (+ QX 0.9) (+ QX 0.9)) (* (+ QY 0.7) (+ QY 0.7))))))
       (QU  (+ (* -2.0 (- QX 0.8) e1) (* 1.7 (+ QX 0.9) e2)))
       (QV  (+ (* -2.0 (- QY 0.6) e1) (* 1.7 (+ QY 0.7) e2))))
  (ax 'contourf g g Z 'levels 10 'cmap 'coolwarm)
  (ax 'quiver (QX 'reshape '(81)) (QY 'reshape '(81))
              (QU 'reshape '(81)) (QV 'reshape '(81))
              'color "#111827" 'scale 0.85 'lw 1.2)
  (ax 'colorbar 'label "Potential")
  (ax 'set-title! "3. Contourf + Gradient Quiver")
  (ax 'set-xlabel! "x")
  (ax 'set-ylabel! "y"))

;; Panel (1, 0): Overlapping density histograms + vertical mean markers
(let* ((ax (list-ref r1 0))
       (d1 (+ (* 0.75 (tensor-randn '(400))) -1.0))
       (d2 (+ (* 1.05 (tensor-randn '(400)))  1.4)))
  (ax 'hist d1 'bins 22 'density? #t 'color "#1f77b4" 'alpha 0.62 'label "Class A")
  (ax 'hist d2 'bins 22 'density? #t 'color "#ff7f0e" 'alpha 0.58 'label "Class B")
  (ax 'axvline -1.0 'color "#1f77b4" 'ls "--" 'lw 1.6)
  (ax 'axvline  1.4 'color "#d95f02" 'ls "--" 'lw 1.6)
  (ax 'set-title! "4. Overlapping Density Histograms")
  (ax 'set-xlabel! "Feature Value")
  (ax 'set-ylabel! "Density")
  (ax 'legend 'loc 'upper-right))

;; Panel (1, 1): Annotated Confusion Matrix Heatmap
(let ((ax (list-ref r1 1))
      (cm (tensor '((92  4  2  2)
                    ( 3 88  6  3)
                    ( 1  5 90  4)
                    ( 2  2  3 93)))))
  (ax 'heatmap cm 'cmap 'viridis 'annot? #t
      'xticklabels '("Plane" "Car" "Bird" "Ship")
      'yticklabels '("Plane" "Car" "Bird" "Ship"))
  (ax 'colorbar 'label "Samples")
  (ax 'set-title! "5. Annotated Heatmap")
  (ax 'set-xlabel! "Predicted")
  (ax 'set-ylabel! "Actual"))

;; Panel (1, 2): 3D Shaded Surface (Mexican Hat sinc(r))
(let* ((ax (list-ref r1 2))
       (g  (tensor-linspace -4.2 4.2 26))
       (Xg ((g 'view '(1 26)) 'expand '(26 26)))
       (Yg ((g 'view '(26 1)) 'expand '(26 26)))
       (R  (sqrt (+ (* Xg Xg) (* Yg Yg) 1e-6)))
       (Z  (/ (sin (* 1.6 R)) (+ 0.45 (* 0.8 R)))))
  (ax 'plot-surface Xg Yg Z 'cmap 'inferno 'elev 30 'azim -48)
  (ax 'colorbar 'label "z")
  (ax 'set-title! "6. 3D Shaded Surface"))

(fig1 'suptitle! "LiTorch Plotting Gallery (`packages/plot` — Matplotlib-Style API)")

;; ==================== Figure 2: Dark Theme Semilogy Training Curves ====================
(plt.use-style 'dark)
(define fig2 (plt.figure 'figsize '(8.5 4.8) 'dpi 100))
(let* ((ep    (tensor-linspace 1.0 60.0 60))
       (tr    (+ (* 1.8 (exp (* -0.09 ep))) (* 0.015 (abs (sin ep))) 0.008))
       (va    (+ (* 2.0 (exp (* -0.075 ep))) (* 0.025 (abs (cos (* 0.8 ep)))) 0.024))
       (va-lo (* 0.85 va))
       (va-hi (* 1.18 va)))
  (plt.fill-between ep va-lo va-hi 'color "#ff7f0e" 'alpha 0.22 'label "Val +/- std")
  (plt.semilogy ep tr "c-"  'lw 2.4 'label "Train Loss")
  (plt.semilogy ep va "o-"  'color "#ff7f0e" 'lw 2.0 'ms 3.2 'label "Val Loss")
  (plt.axvline 42.0 'color "#22c55e" 'ls "--" 'lw 1.5 'label "Best Checkpoint")
  (plt.title "Deep Learning Training Curves (Dark Theme, Log-Y)")
  (plt.xlabel "Epoch")
  (plt.ylabel "Cross-Entropy Loss (log scale)")
  (plt.grid #t)
  (plt.legend 'loc 'upper-right))

(if *smoke-test?*
    (begin
      (fig1 'savefig "/tmp/plot_gallery.png")
      (fig1 'savefig "/tmp/plot_gallery.svg")
      (fig2 'savefig "/tmp/plot_dark.png")
      (display "[plot_gallery_demo] Saved /tmp/plot_gallery.png, /tmp/plot_gallery.svg, /tmp/plot_dark.png\n"))
    (begin
      (display "[plot_gallery_demo] Displaying interactive Qt 6 gallery window...\n")
      (fig1 'show 'block? #t)))
