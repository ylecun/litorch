;; ============================================================================
;; packages/plot/init.scm — Matplotlib-Style Plotting Package (`packages/plot`)
;; ============================================================================
;;
;; Designed for instant familiarity for Python / Matplotlib users!
;;
;; Quick start (stateful `pyplot` style — just like `import matplotlib.pyplot as plt`):
;;   (import "plot" as 'plt)
;;   (define x (tensor-linspace 0 6.28 100))
;;   (plt.figure 'figsize '(8 5))
;;   (plt.plot x (sin x) "b-"  'label "sin(x)" 'lw 2.5)
;;   (plt.plot x (cos x) "r--" 'label "cos(x)" 'lw 2.0)
;;   (plt.title "Trigonometric Waves")
;;   (plt.xlabel "x (radians)")
;;   (plt.ylabel "amplitude")
;;   (plt.legend)
;;   (plt.savefig "waves.png")      ; or "waves.svg" (pure vector SVG!)
;;   (plt.show)
;;
;; Object-oriented `subplots` style (just like `fig, axes = plt.subplots(2, 2)`):
;;   (define fa (plt.subplots 2 2 'figsize '(10 7)))
;;   (define fig (car fa))
;;   (define axes (cadr fa))
;;   ((caar axes) 'plot x (sin x) 'label "sin")
;;   (fig 'savefig "grid.png")

(define __doc__ "Matplotlib-style 2D/3D plotting package for LiTorch (`Figure`, `Axes`, and stateful `pyplot` API with Qt 6 viewer + PNG/SVG export).")

(load "style.scm")
(load "backend.scm")
(load "axes.scm")
(load "figure.scm")
(load "interactive.scm")

;; ==================== Stateful `pyplot` State & API ====================

(define *plt-current-fig* #f)

(define (gcf)
  "Return the current active `Figure` (creating one if none exists)."
  (unless *plt-current-fig*
    (setq *plt-current-fig* (Figure)))
  *plt-current-fig*)

(define (gca)
  "Return the current active `Axes` on the current `Figure`."
  ((gcf) 'gca))

(define (figure . opts)
  "Create and activate a new `Figure`: `(plt.figure ['figsize '(8 5)] ['dpi 100] ['style 'default|'dark|'seaborn|'ggplot])`."
  (let ((f (apply Figure opts)))
    (setq *plt-current-fig* f)
    f))

(define (subplots . args)
  "Create a `Figure` with an `nrows x ncols` grid of `Axes` (default 1x1).
Returns `(list fig axes)` (just like Python `fig, axes = plt.subplots(nrows, ncols, figsize=(w, h))`)!"
  (let* ((r (if (and (pair? args) (number? (car args))) (car args) 1))
         (rest1 (if (and (pair? args) (number? (car args))) (cdr args) args))
         (c (if (and (pair? rest1) (number? (car rest1))) (car rest1) 1))
         (opts (if (and (pair? rest1) (number? (car rest1))) (cdr rest1) rest1))
         (f (apply Figure opts))
         (ax (f 'subplots r c)))
    (setq *plt-current-fig* f)
    (list f ax)))

(define (subplot nrows ncols index)
  "Select or create 1-based subplot `index` in an `nrows x ncols` grid on the current figure."
  ((gcf) 'add-subplot nrows ncols index))

(define (clf) "Clear the current `Figure`." ((gcf) 'clear!))
(define (cla) "Clear the current `Axes`."   ((gca) 'clear!))
(define (close . rest)
  "Close the current `Figure` (or specified `fig`)."
  (let ((f (if (pair? rest) (car rest) *plt-current-fig*)))
    (when f (f 'close!))
    (when (eq? f *plt-current-fig*) (setq *plt-current-fig* #f))
    #t))

;; ---- Plotting wrappers forwarding to `(gca)` ----
(define (plot . args)         (apply (gca) 'plot args))
(define (scatter . args)      (apply (gca) 'scatter args))
(define (bar . args)          (apply (gca) 'bar args))
(define (barh . args)         (apply (gca) 'barh args))
(define (hist . args)         (apply (gca) 'hist args))
(define (fill-between . args) (apply (gca) 'fill-between args))
(define (errorbar . args)     (apply (gca) 'errorbar args))
(define (stem . args)         (apply (gca) 'stem args))
(define (step . args)         (apply (gca) 'step args))
(define (boxplot . args)      (apply (gca) 'boxplot args))
(define (pie . args)          (apply (gca) 'pie args))
(define (imshow . args)       (apply (gca) 'imshow args))
(define (heatmap . args)      (apply (gca) 'heatmap args))
(define (contour . args)      (apply (gca) 'contour args))
(define (contourf . args)     (apply (gca) 'contourf args))
(define (quiver . args)       (apply (gca) 'quiver args))
(define (plot-surface . args)   (apply (gca) 'plot-surface args))
(define (plot-wireframe . args) (apply (gca) 'plot-wireframe args))
(define (scatter3d . args)      (apply (gca) 'scatter3d args))

;; Log-scale shorthand helpers (just like Matplotlib!)
(define (semilogy . args) (let ((ax (apply plot args))) (ax 'set-yscale! 'log) ax))
(define (semilogx . args) (let ((ax (apply plot args))) (ax 'set-xscale! 'log) ax))
(define (loglog . args)   (let ((ax (apply plot args))) (ax 'set-xscale! 'log) (ax 'set-yscale! 'log) ax))

;; ---- Annotations, reference lines, labels, ticks, legends, colorbars ----
(define (axvline . args)   (apply (gca) 'axvline args))
(define (axhline . args)   (apply (gca) 'axhline args))
(define (axvspan . args)   (apply (gca) 'axvspan args))
(define (axhspan . args)   (apply (gca) 'axhspan args))
(define (text . args)      (apply (gca) 'text args))
(define (annotate . args)  (apply (gca) 'annotate args))

(define (title s)          ((gca) 'set-title! s))
(define (suptitle s)       ((gcf) 'suptitle! s))
(define (xlabel s)         ((gca) 'set-xlabel! s))
(define (ylabel s)         ((gca) 'set-ylabel! s))
(define (xlim lo hi)       ((gca) 'set-xlim! lo hi))
(define (ylim lo hi)       ((gca) 'set-ylim! lo hi))
(define (xscale sc)        ((gca) 'set-xscale! sc))
(define (yscale sc)        ((gca) 'set-yscale! sc))
(define (aspect m)         ((gca) 'set-aspect! m))
(define (xticks . args)    (apply (gca) 'set-xticks! args))
(define (yticks . args)    (apply (gca) 'set-yticks! args))
(define (grid . args)      (apply (gca) 'grid! args))
(define (legend . args)    (apply (gca) 'legend args))
(define (colorbar . args)  (apply (gca) 'colorbar args))
(define (tight-layout)     (gcf))

;; ---- Export, Display & Optional Qt Interactivity ----
(define (savefig path . args) (apply (gcf) 'savefig path args))
(define (to-svg)              ((gcf) 'to-svg))
(define (show . args)         (apply (gcf) 'show args))
(define (redraw!)             ((gcf) 'redraw!))

;; Live view / style / color helpers (auto-redraw if viewer window is open!)
(define (set-view! elev azim) ((gca) 'set-view! elev azim) ((gcf) 'redraw!))
(define (set-cmap! cmap)      ((gca) 'set-cmap! cmap)      ((gcf) 'redraw!))
(define (set-color! col)      ((gca) 'set-color! col)      ((gcf) 'redraw!))
(define (zoom! . args)        (apply (gca) 'zoom! args)    ((gcf) 'redraw!))
(define (pan! dx dy)          ((gca) 'pan! dx dy)          ((gcf) 'redraw!))
(define (reset-view!)         ((gca) 'reset-view!)         ((gcf) 'redraw!))

;; Custom interactive Qt widgets on current Figure
(define (add-slider! . args)   (apply (gcf) 'add-slider! args))
(define (add-button! . args)   (apply (gcf) 'add-button! args))
(define (add-checkbox! . args) (apply (gcf) 'add-checkbox! args))
(define (add-dropdown! . args) (apply (gcf) 'add-dropdown! args))
