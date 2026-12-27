;; ============================================================================
;; packages/plot/figure.scm — Matplotlib-Style `Figure` Class & Qt 6 Viewer
;; ============================================================================

(define *plt-qt-app* #f)

(define (%plt-ensure-qt!)
  "Lazily import `gui` and ensure a Qt 6 `Application` exists (only called for PNG/JPG export or `show`)."
  (unless (try (class? Application) (catch _ #f))
    (import "gui"))
  (unless *plt-qt-app*
    (setq *plt-qt-app* (Application)))
  *plt-qt-app*)

(define (%plt-ends-with? s suf)
  (let ((ns (string-length s)) (nf (string-length suf)))
    (and (>= ns nf) (string=? (substring s (- ns nf) ns) suf))))

(define-class Figure ()
  "Matplotlib-style Figure container holding a grid of `Axes` subplots, suptitle, style, and export/display!
Usage:
  (Figure ['figsize '(8 5)] ['dpi 100] ['style #f])
  (define ax (fig.add-subplot 2 2 1))
  (fig.suptitle! \"My Results\")
  (fig.savefig \"out.png\")    ; or \"out.svg\" (pure vector SVG!)
  (fig.show)"
  (fields
    (width 800)
    (height 520)
    (dpi 100)
    (style-name #f)
    (suptitle-str "")
    (nrows 1)
    (ncols 1)
    (axes-grid '())     ; list of `(row col rowspan colspan ax)`
    (current-ax #f)
    (qt-win #f)
    (qt-canvas #f)
    (qt-backend #f)
    (qt-panel #f)
    (qt-custom-lay #f)
    (custom-widget-specs '()))

  (constructor opts
    (let* ((cfg  (%plt-parse-kw opts))
           (d    (* 1.0 (dict-ref cfg 'dpi 100)))
           (fs   (dict-ref cfg 'figsize '(8.0 5.2)))
           (st   (dict-ref cfg 'style #f)))
      (setq dpi d
            width  (inexact->exact (round (* (* 1.0 (car fs)) d)))
            height (inexact->exact (round (* (* 1.0 (cadr fs)) d)))
            style-name (or st *current-plot-style*))))

  (method (set-style! name) (setq style-name (if (string? name) (string->symbol name) name)) self)
  (method (style) style-name)
  (method (suptitle! s) (setq suptitle-str s) self)
  (method (suptitle) suptitle-str)
  (method (fig-width) width)
  (method (fig-height) height)
  (method (window) qt-win)
  (method (all-axes) (map (lambda (e) (list-ref e 4)) axes-grid))
  (method (custom-widgets) custom-widget-specs)

  (method (%attach-qt! win cv b panel custom-lay)
    (setq qt-win win qt-canvas cv qt-backend b qt-panel panel qt-custom-lay custom-lay)
    self)

  (method (redraw!)
    "Re-render this Figure into its active Qt 6 viewer window (no-op if not currently shown)."
    (when qt-backend
      (self 'render-to! qt-backend)
      (when qt-canvas (qt-canvas 'update!)))
    self)

  (method (%register-widget! spec)
    (let ((had-any? (pair? custom-widget-specs)))
      (setq custom-widget-specs (append custom-widget-specs (list spec)))
      (when qt-custom-lay
        (unless had-any?
          (qt-custom-lay 'add (%plt-make-section-label "PARAMETERS")))
        (%plt-append-custom-widget! self qt-custom-lay spec)
        (when qt-panel (qt-panel 'show))))
    spec)

  (method (add-slider! label lo hi init callback . opts)
    "Attach a live floating-point Qt slider to this Figure's Controls panel.
Moving the slider calls `(callback value)` and automatically redraws the figure!"
    (let* ((cfg (if (pair? opts) (%plt-parse-kw opts) (make-dict)))
           (d   (make-dict)))
      (dict-set! d 'kind 'slider) (dict-set! d 'label label)
      (dict-set! d 'lo lo) (dict-set! d 'hi hi) (dict-set! d 'init init)
      (dict-set! d 'steps (dict-ref cfg 'steps 200))
      (dict-set! d 'callback callback)
      (self '%register-widget! d)
      self))

  (method (add-button! label callback)
    "Attach a live Qt push button to this Figure's Controls panel. Clicking calls `(callback)` and redraws."
    (let ((d (make-dict)))
      (dict-set! d 'kind 'button) (dict-set! d 'label label) (dict-set! d 'callback callback)
      (self '%register-widget! d)
      self))

  (method (add-checkbox! label init callback)
    "Attach a live Qt checkbox to this Figure's Controls panel. Toggling calls `(callback checked?)` and redraws."
    (let ((d (make-dict)))
      (dict-set! d 'kind 'checkbox) (dict-set! d 'label label)
      (dict-set! d 'init init) (dict-set! d 'callback callback)
      (self '%register-widget! d)
      self))

  (method (add-dropdown! label items init-idx callback)
    "Attach a live Qt dropdown selector to this Figure's Controls panel. Changing calls `(callback idx text)` and redraws."
    (let ((d (make-dict)))
      (dict-set! d 'kind 'dropdown) (dict-set! d 'label label)
      (dict-set! d 'items items) (dict-set! d 'init-idx init-idx) (dict-set! d 'callback callback)
      (self '%register-widget! d)
      self))

  (method (clear!)
    (setq axes-grid '() current-ax #f suptitle-str "" nrows 1 ncols 1)
    self)

  (method (add-subplot r c idx)
    "Add or select subplot at 1-based index `idx` in an `r x c` grid (just like `fig.add_subplot(r, c, idx)`!)."
    (setq nrows (max nrows r) ncols (max ncols c))
    (let* ((row (quotient (- idx 1) c))
           (col (modulo (- idx 1) c))
           (hit (let lp ((xs axes-grid))
                  (cond ((null? xs) #f)
                        ((and (= (caar xs) row) (= (cadar xs) col)) (list-ref (car xs) 4))
                        (else (lp (cdr xs)))))))
      (if hit
          (begin (setq current-ax hit) hit)
          (let ((ax (Axes)))
            (setq axes-grid (append axes-grid (list (list row col 1 1 ax)))
                  current-ax ax)
            ax))))

  (method (subplots r c)
    "Populate an `r x c` grid of `Axes` and return a single `Axes` (if 1x1), 1D list (if 1xC or Rx1), or 2D list of lists!"
    (setq nrows r ncols c axes-grid '())
    (let ((rows '()))
      (for* (i 0 r)
        (let ((row '()))
          (for* (j 0 c)
            (let ((ax (Axes)))
              (setq axes-grid (append axes-grid (list (list i j 1 1 ax)))
                    row (cons ax row))))
          (setq rows (cons (reverse row) rows))))
      (let ((mat (reverse rows)))
        (setq current-ax (caar mat))
        (cond
          ((and (= r 1) (= c 1)) (caar mat))
          ((= r 1) (car mat))
          ((= c 1) (map car mat))
          (else mat)))))

  (method (gca)
    "Return current `Axes` (creating a default 1x1 `Axes` if empty)."
    (if current-ax current-ax (self 'add-subplot 1 1 1)))

  (method (render-to! backend)
    "Render the entire Figure and all its `Axes` subplots onto `backend` (`QtPlotBackend` or `SvgPlotBackend`)."
    (let* ((style   (%plt-get-style style-name))
           (top-pad (if (> (string-length suptitle-str) 0) 34.0 8.0))
           (pad     8.0))
      (backend 'clear! (dict-ref style 'fig-bg))
      (when (> (string-length suptitle-str) 0)
        (backend 'text! (* 0.5 width) 24.0 suptitle-str (dict-ref style 'fg) 14.0 'center))
      (when (null? axes-grid) (self 'add-subplot 1 1 1))
      (let* ((cell-w (/ (- (* 1.0 width)  (* 2.0 pad)) (max 1 ncols)))
             (cell-h (/ (- (* 1.0 height) top-pad pad) (max 1 nrows))))
        (for-each
          (lambda (entry)
            (let* ((r  (list-ref entry 0))
                   (c  (list-ref entry 1))
                   (rs (list-ref entry 2))
                   (cs (list-ref entry 3))
                   (ax (list-ref entry 4))
                   (bx (+ pad (* c cell-w)))
                   (by (+ top-pad (* r cell-h)))
                   (bw (* cs cell-w))
                   (bh (* rs cell-h)))
              (ax 'render! backend bx by bw bh style)))
          axes-grid))
      backend))

  (method (savefig path . rest)
    "Save Figure to `path` (`.svg` -> pure vector SVG with zero Qt dependency; `.png`/`.jpg`/`.bmp` -> antialiased Qt 6 render!)."
    (if (%plt-ends-with? path ".svg")
        (let ((b (SvgPlotBackend width height)))
          (self 'render-to! b)
          (b 'save! path))
        (begin
          (%plt-ensure-qt!)
          (let ((b (QtPlotBackend width height)))
            (self 'render-to! b)
            (b 'save! path))))
    path)

  (method (to-svg)
    "Render Figure directly to a standalone SVG XML string."
    (let ((b (SvgPlotBackend width height)))
      (self 'render-to! b)
      (b 'to-svg-string)))

  (method (show . opts)
    "Display Figure interactively in a Qt 6 viewer window with optional interactive Controls panel!
Options:
  - `'controls? #f`         — open with the View/Scale/Color/3D Controls side panel expanded (default `#t` if custom widgets were added, else toggleable via toolbar 'Controls' button!)
  - `'interactive? #t`      — enable direct canvas mouse drag (pan 2D, rotate 3D) and live coordinate hover readout
  - `'builtin-controls? #t` — include built-in Theme/Colormap/Color/Scale/Zoom/3D controls in the side panel
  - `'block? 'auto`         — enters Qt event loop automatically in standalone CLI scripts (`(not *interactive*)`), while staying non-blocking in the live REPL / IDE!"
    (%plt-build-interactive-window! self opts))

  (method (close!)
    (when qt-win
      (qt-win 'close)
      (setq qt-win #f qt-canvas #f qt-backend #f qt-panel #f qt-custom-lay #f))
    #t))
