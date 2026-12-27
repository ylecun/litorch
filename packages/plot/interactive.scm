;; ============================================================================
;; packages/plot/interactive.scm — Optional Qt 6 Interactive Controls & Widgets
;; ============================================================================
;;
;; Provides two layers of optional Qt 6 interactivity (never loaded unless
;; `show` or `interact` is called — zero impact on headless/pure-SVG usage!):
;;
;;   1. Built-in Interactive Viewer Panel (`(plt.show 'controls? #t)` or click
;;      the "Controls" button in any `(plt.show)` toolbar):
;;        - Live Theme switcher (`default`, `seaborn`, `ggplot`, `dark`, `classic`)
;;        - Live Colormap switcher (`viridis`, `plasma`, `inferno`, `magma`,
;;          `coolwarm`, `rdbu`, `hot`, `gray`, `jet`)
;;        - Live Primary Color swatches + Qt native color picker dialog
;;        - Live Log X / Log Y scale toggles, Grid & Legend toggles
;;        - Live 2D Zoom slider & Zoom/Pan/Reset navigation buttons
;;        - Live 3D Elevation & Azimuth camera sliders
;;        - Direct Canvas Mouse Controls: scroll mouse wheel to zoom around the
;;          cursor, drag 2D plots to pan, drag 3D plots to rotate smoothly, and
;;          hover for live `(x, y)` coordinate readout!
;;
;;   2. Composable User Widgets (Matplotlib `widgets` / `ipywidgets.interact`):
;;        - `(fig 'add-slider! label lo hi init cb ['step ...])`
;;        - `(fig 'add-button! label cb)`
;;        - `(fig 'add-checkbox! label init cb)`
;;        - `(fig 'add-dropdown! label items init-idx cb)`
;;        - `(plt.interact draw-fn specs ['title ...] ['figsize ...] ['controls? #t])`

(define %plt-style-names '("default" "seaborn" "ggplot" "dark" "classic"))
(define %plt-cmap-names  '("viridis" "plasma" "inferno" "magma" "coolwarm" "rdbu" "hot" "gray" "jet"))
(define %plt-quick-colors
  '(("Blue"   . "#1f77b4")
    ("Orange" . "#ff7f0e")
    ("Green"  . "#2ca02c")
    ("Red"    . "#d62728")
    ("Purple" . "#9467bd")
    ("Cyan"   . "#06b6d4")))

(define (%plt-list-index item lst)
  (let lp ((xs lst) (i 0))
    (cond ((null? xs) 0)
          ((equal? (car xs) item) i)
          (else (lp (cdr xs) (+ i 1))))))

(define (%plt-fmt-coord v)
  (if (< (abs v) 1e-12) "0"
      (let ((r (/ (round (* v 1000.0)) 1000.0)))
        (format "~a" r))))

(define (%plt-make-section-label txt)
  (let ((lbl (Label txt)))
    (lbl 'set-style! "font-weight: bold; font-size: 11px; color: #94a3b8; margin-top: 6px; margin-bottom: 2px;")
    lbl))

(define (%plt-append-custom-widget! fig layout spec)
  "Instantiate one user-defined widget spec (`'slider`, `'button`, `'checkbox`, `'dropdown`) into Qt `layout`."
  (let ((kind (dict-ref spec 'kind)))
    (cond
      ((eq? kind 'slider)
       (let* ((lbl-s (dict-ref spec 'label "Value"))
              (lo    (* 1.0 (dict-ref spec 'lo 0.0)))
              (hi    (* 1.0 (dict-ref spec 'hi 1.0)))
              (init  (* 1.0 (dict-ref spec 'init (* 0.5 (+ lo hi)))))
              (steps (dict-ref spec 'steps 200))
              (cb    (dict-ref spec 'callback))
              (span  (max 1e-12 (- hi lo)))
              (i0    (max 0 (min steps (inexact->exact (round (* steps (/ (- init lo) span)))))))
              (hdr   (Label (format "~a: ~a" lbl-s (%plt-fmt-coord init))))
              (sld   (Slider 0 steps i0)))
         (hdr 'set-style! "font-size: 11px; color: #e2e8f0;")
         (sld 'on-change
           (lambda (iv)
             (let ((v (+ lo (* (/ (* 1.0 iv) steps) span))))
               (hdr 'set-text! (format "~a: ~a" lbl-s (%plt-fmt-coord v)))
               (when cb (cb v))
               (fig 'redraw!))))
         (layout 'add hdr)
         (layout 'add sld)
         (dict-set! spec 'widget sld)
         (dict-set! spec 'label-widget hdr)
         sld))

      ((eq? kind 'button)
       (let* ((lbl-s (dict-ref spec 'label "Action"))
              (cb    (dict-ref spec 'callback))
              (btn   (Button lbl-s)))
         (btn 'on-click
           (lambda ()
             (when cb (cb))
             (fig 'redraw!)))
         (layout 'add btn)
         (dict-set! spec 'widget btn)
         btn))

      ((eq? kind 'checkbox)
       (let* ((lbl-s (dict-ref spec 'label "Toggle"))
              (init  (not (not (dict-ref spec 'init #f))))
              (cb    (dict-ref spec 'callback))
              (chk   (CheckBox lbl-s)))
         (chk 'set-checked! init)
         (chk 'on-toggle
           (lambda (b)
             (when cb (cb b))
             (fig 'redraw!)))
         (layout 'add chk)
         (dict-set! spec 'widget chk)
         chk))

      ((eq? kind 'dropdown)
       (let* ((lbl-s (dict-ref spec 'label "Select"))
              (items (dict-ref spec 'items '()))
              (i0    (dict-ref spec 'init-idx 0))
              (cb    (dict-ref spec 'callback))
              (row   (HBox))
              (lbl   (Label lbl-s))
              (cmb   (apply ComboBox items)))
         (lbl 'set-style! "font-size: 11px; color: #e2e8f0;")
         (when (and (>= i0 0) (< i0 (length items)))
           (cmb 'set-current-index! i0))
         (cmb 'on-change
           (lambda (idx txt)
             (when cb (cb idx txt))
             (fig 'redraw!)))
         (row 'add lbl)
         (row 'add cmb 1)
         (layout 'add row)
         (dict-set! spec 'widget cmb)
         cmb)))))

(define (%plt-ui-font-family)
  (let ((plat (try (os-platform) (catch _ 'linux))))
    (cond ((eq? plat 'macos)   "'.AppleSystemUIFont', 'Helvetica Neue', sans-serif")
          ((eq? plat 'windows) "'Segoe UI', Arial, sans-serif")
          (else                "'DejaVu Sans', sans-serif"))))

(define (%plt-build-interactive-window! fig opts)
  "Construct the interactive Qt 6 viewer Window for `fig` with optional Controls side panel,
canvas mouse pan/3D-rotate, and any attached custom user widgets."
  (%plt-ensure-qt!)
  (let* ((cfg          (%plt-parse-kw opts))
         (default-blk  (and (not *interactive*)
                            (not (try (qt-running?) (catch _ #f)))
                            (not (equal? (or (getenv "QT_QPA_PLATFORM") "") "offscreen"))))
         (block?       (dict-ref cfg 'block? default-blk))
         (interactive? (dict-ref cfg 'interactive? #t))
         (builtin?     (dict-ref cfg 'builtin-controls? #t))
         (custom-specs (fig 'custom-widgets))
         (show-panel?  (dict-ref cfg 'controls? (pair? custom-specs)))
         (w            (fig 'fig-width))
         (h            (fig 'fig-height))
         (title-s      (let ((st (fig 'suptitle)))
                         (if (> (string-length st) 0) st "LiTorch Figure")))
         (panel-w      276)
         (win-w        (+ w (if show-panel? (+ panel-w 28) 24)))
         (win-h        (+ h 86))
         (win          (Window title-s win-w win-h))
         (cv           (Canvas w h))
         (backend      (QtPlotBackend w h cv))
         (axes-list    (fig 'all-axes))
         (n-axes       (length axes-list))
         ;; Internal mutable UI state
         (syncing?     #f)
         (selected-idx 0)      ; 0..n-axes-1, or n-axes = "All Subplots"
         (prev-zoom    100)
         (drag-ax      #f)
         (drag-x0      0.0)
         (drag-y0      0.0)
         (drag-elev0   28.0)
         (drag-azim0   -55.0)
         ;; Toolbar & status widgets
         (btn-ctrl     (Button (if show-panel? "Hide Controls" "Controls")))
         (btn-reset    (Button "Reset View"))
         (btn-png      (Button "Save PNG..."))
         (btn-svg      (Button "Save SVG..."))
         (btn-cls      (Button "Close"))
         (status-lbl   (Label (if interactive?
                                  "Scroll to zoom | Drag 2D to pan | Drag 3D to rotate | Click Controls to style"
                                  "Ready")))
         ;; Collapsible right-hand inspector panel
         (panel        (Widget))
         (panel-lay    (VBox))
         (custom-lay   (VBox))
         ;; Built-in control handles (captured for syncing when switching subplots)
         (cmb-ax       #f)
         (cmb-style    #f)
         (cmb-cmap     #f)
         (chk-logx     #f)
         (chk-logy     #f)
         (chk-grid     #f)
         (chk-legend   #f)
         (sld-zoom     #f)
         (lbl-zoom     #f)
         (sld-elev     #f)
         (lbl-elev     #f)
         (sld-azim     #f)
         (lbl-azim     #f))

    ;; Helper: return list of currently targeted Axes objects
    (define (target-axes)
      (let ((all (fig 'all-axes)))
        (cond ((null? all) '())
              ((>= selected-idx (length all)) all)
              (else (list (list-ref all selected-idx))))))

    (define (primary-ax)
      (let ((ts (target-axes)))
        (if (pair? ts) (car ts) (fig 'gca))))

    ;; Sync built-in panel widgets to match currently selected subplot state
    (define (sync-controls!)
      (when builtin?
        (setq syncing? #t)
        (let* ((ax (primary-ax))
               (st (ax 'get-state)))
          (when cmb-style
            (let ((sn (symbol->string (fig 'style))))
              (cmb-style 'set-current-index! (%plt-list-index sn %plt-style-names))))
          (when cmb-cmap
            (let ((cn (symbol->string (dict-ref st 'cmap 'viridis))))
              (cmb-cmap 'set-current-index! (%plt-list-index cn %plt-cmap-names))))
          (when chk-logx   (chk-logx   'set-checked! (eq? (dict-ref st 'xscale) 'log)))
          (when chk-logy   (chk-logy   'set-checked! (eq? (dict-ref st 'yscale) 'log)))
          (when chk-grid   (chk-grid   'set-checked! (dict-ref st 'grid? #t)))
          (when chk-legend (chk-legend 'set-checked! (dict-ref st 'legend? #f)))
          (when sld-elev
            (let ((ev (inexact->exact (round (dict-ref st 'elev 28.0)))))
              (sld-elev 'set-value! ev)
              (lbl-elev 'set-text! (format "3D Elev: ~a deg" ev))))
          (when sld-azim
            (let ((av (inexact->exact (round (dict-ref st 'azim -55.0)))))
              (sld-azim 'set-value! (max -180 (min 180 av)))
              (lbl-azim 'set-text! (format "3D Azim: ~a deg" av))))
          (when sld-zoom
            (setq prev-zoom 100)
            (sld-zoom 'set-value! 100)
            (lbl-zoom 'set-text! "Zoom: 1.00x")))
        (setq syncing? #f)))

    ;; Style window & controls cleanly
    (win 'set-style!
      (format
        "QWidget { background: #111827; color: #f1f5f9; font-family: ~a; font-size: 11px; }
       QPushButton { background: #1f2937; color: #f1f5f9; border: 1px solid #374151; border-radius: 4px; padding: 4px 8px; }
       QPushButton:hover { background: #374151; border-color: #60a5fa; }
       QPushButton:pressed { background: #2563eb; }
       QComboBox { background: #1f2937; color: #f1f5f9; border: 1px solid #374151; border-radius: 4px; padding: 3px 6px; }
       QCheckBox { spacing: 6px; color: #e2e8f0; }
       QCheckBox::indicator { width: 13px; height: 13px; border: 1px solid #64748b; border-radius: 3px; background: #1e293b; }
       QCheckBox::indicator:checked { background: #38bdf8; border-color: #38bdf8; }
       QSlider::groove:horizontal { height: 5px; background: #334155; border-radius: 2px; }
       QSlider::handle:horizontal { width: 13px; margin: -4px 0; background: #38bdf8; border-radius: 6px; }"
        (%plt-ui-font-family)))

    (cv 'set-min-size! (min w 560) (min h 360))
    (cv 'set-keep-aspect! #t)
    (status-lbl 'set-style! "color: #94a3b8; font-size: 11px; padding: 2px 4px;")

    ;; ---- Build Right-Hand Inspector Panel ----
    (panel 'set-min-size! panel-w 300)
    (panel 'set-style! "QWidget { background: #0f172a; border-left: 1px solid #1e293b; }")
    (panel-lay 'set-spacing! 5)
    (panel-lay 'set-margins! 10 8 10 8)

    (when builtin?
      (panel-lay 'add (%plt-make-section-label "VIEW & STYLE CONTROLS"))

      ;; Subplot selector (shown when multiple subplots exist)
      (when (> n-axes 1)
        (let* ((items (let lp ((xs axes-list) (i 1) (acc '()))
                        (if (null? xs)
                            (append (reverse acc) (list "All Subplots"))
                            (let ((t ((car xs) 'title)))
                              (lp (cdr xs) (+ i 1)
                                  (cons (if (> (string-length t) 0)
                                            (format "#~a: ~a" i t)
                                            (format "Subplot #~a" i))
                                        acc))))))
               (row   (HBox))
               (lbl   (Label "Axes:")))
          (setq cmb-ax (apply ComboBox items))
          (cmb-ax 'on-change
            (lambda (idx _txt)
              (unless syncing?
                (setq selected-idx idx)
                (sync-controls!))))
          (row 'add lbl)
          (row 'add cmb-ax 1)
          (panel-lay 'add row)))

      ;; Theme selector
      (let ((row (HBox)) (lbl (Label "Theme:")))
        (setq cmb-style (apply ComboBox %plt-style-names))
        (cmb-style 'on-change
          (lambda (_idx txt)
            (unless syncing?
              (fig 'set-style! (string->symbol txt))
              (fig 'redraw!))))
        (row 'add lbl)
        (row 'add cmb-style 1)
        (panel-lay 'add row))

      ;; Colormap selector
      (let ((row (HBox)) (lbl (Label "Colormap:")))
        (setq cmb-cmap (apply ComboBox %plt-cmap-names))
        (cmb-cmap 'on-change
          (lambda (_idx txt)
            (unless syncing?
              (for-each (lambda (ax) (ax 'set-cmap! (string->symbol txt))) (target-axes))
              (fig 'redraw!))))
        (row 'add lbl)
        (row 'add cmb-cmap 1)
        (panel-lay 'add row))

      ;; Quick primary color swatches + Qt color picker dialog
      (panel-lay 'add (%plt-make-section-label "PRIMARY COLOR"))
      (let ((sw-row (HBox)))
        (sw-row 'set-spacing! 4)
        (for-each
          (lambda (pair)
            (let ((b (Button "")))
              (b 'set-fixed-size! 24 22)
              (b 'set-tooltip! (car pair))
              (b 'set-style! (format "QPushButton { background: ~a; border: 1px solid #64748b; border-radius: 4px; }" (cdr pair)))
              (b 'on-click
                (lambda ()
                  (for-each (lambda (ax) (ax 'set-color! (cdr pair))) (target-axes))
                  (fig 'redraw!)))
              (sw-row 'add b)))
          %plt-quick-colors)
        (let ((btn-pick (Button "Pick...")))
          (btn-pick 'on-click
            (lambda ()
              (let ((c (win 'color-dialog "#1f77b4" "Choose Series Color")))
                (when (and (string? c) (> (string-length c) 0))
                  (for-each (lambda (ax) (ax 'set-color! c)) (target-axes))
                  (fig 'redraw!)))))
          (sw-row 'add btn-pick 1))
        (panel-lay 'add sw-row))

      ;; Scale & Display checkboxes
      (panel-lay 'add (%plt-make-section-label "SCALES & OVERLAYS"))
      (let ((sc-row (HBox)) (ov-row (HBox)))
        (setq chk-logx   (CheckBox "Log X")
              chk-logy   (CheckBox "Log Y")
              chk-grid   (CheckBox "Grid")
              chk-legend (CheckBox "Legend"))
        (chk-logx 'on-toggle
          (lambda (b)
            (unless syncing?
              (for-each (lambda (ax) (ax 'set-xscale! (if b 'log 'linear))) (target-axes))
              (fig 'redraw!))))
        (chk-logy 'on-toggle
          (lambda (b)
            (unless syncing?
              (for-each (lambda (ax) (ax 'set-yscale! (if b 'log 'linear))) (target-axes))
              (fig 'redraw!))))
        (chk-grid 'on-toggle
          (lambda (b)
            (unless syncing?
              (for-each (lambda (ax) (ax 'grid! b)) (target-axes))
              (fig 'redraw!))))
        (chk-legend 'on-toggle
          (lambda (b)
            (unless syncing?
              (for-each (lambda (ax) (ax 'set-legend! b)) (target-axes))
              (fig 'redraw!))))
        (sc-row 'add chk-logx) (sc-row 'add chk-logy)
        (ov-row 'add chk-grid) (ov-row 'add chk-legend)
        (panel-lay 'add sc-row)
        (panel-lay 'add ov-row))

      ;; 2D Zoom & Pan controls
      (panel-lay 'add (%plt-make-section-label "2D ZOOM & PAN"))
      (setq lbl-zoom (Label "Zoom: 1.00x")
            sld-zoom (Slider 25 400 100))
      (sld-zoom 'on-change
        (lambda (v)
          (unless syncing?
            (let ((ratio (/ (* 1.0 v) (max 1.0 (* 1.0 prev-zoom)))))
              (setq prev-zoom v)
              (lbl-zoom 'set-text! (format "Zoom: ~ax" (/ (round (* 1.0 v)) 100.0)))
              (for-each (lambda (ax) (ax 'zoom! ratio)) (target-axes))
              (fig 'redraw!)))))
      (panel-lay 'add lbl-zoom)
      (panel-lay 'add sld-zoom)
      (let ((nav-row (HBox))
            (b-zin  (Button "+"))
            (b-zout (Button "-"))
            (b-l    (Button "<-"))
            (b-r    (Button "->"))
            (b-u    (Button "^"))
            (b-d    (Button "v")))
        (nav-row 'set-spacing! 3)
        (b-zin  'on-click (lambda () (for-each (lambda (ax) (ax 'zoom! 1.35)) (target-axes)) (fig 'redraw!)))
        (b-zout 'on-click (lambda () (for-each (lambda (ax) (ax 'zoom! 0.74)) (target-axes)) (fig 'redraw!)))
        (b-l    'on-click (lambda () (for-each (lambda (ax) (ax 'pan! -0.15  0.0)) (target-axes)) (fig 'redraw!)))
        (b-r    'on-click (lambda () (for-each (lambda (ax) (ax 'pan!  0.15  0.0)) (target-axes)) (fig 'redraw!)))
        (b-u    'on-click (lambda () (for-each (lambda (ax) (ax 'pan!  0.0  0.15)) (target-axes)) (fig 'redraw!)))
        (b-d    'on-click (lambda () (for-each (lambda (ax) (ax 'pan!  0.0 -0.15)) (target-axes)) (fig 'redraw!)))
        (for-each (lambda (b) (nav-row 'add b)) (list b-zin b-zout b-l b-r b-u b-d))
        (panel-lay 'add nav-row))

      ;; 3D Camera sliders
      (panel-lay 'add (%plt-make-section-label "3D CAMERA VIEW"))
      (setq lbl-elev (Label "3D Elev: 28 deg")
            sld-elev (Slider -85 85 28)
            lbl-azim (Label "3D Azim: -55 deg")
            sld-azim (Slider -180 180 -55))
      (sld-elev 'on-change
        (lambda (ev)
          (unless syncing?
            (lbl-elev 'set-text! (format "3D Elev: ~a deg" ev))
            (for-each (lambda (ax) (ax 'set-view! ev (cadr (ax 'view)))) (target-axes))
            (fig 'redraw!))))
      (sld-azim 'on-change
        (lambda (av)
          (unless syncing?
            (lbl-azim 'set-text! (format "3D Azim: ~a deg" av))
            (for-each (lambda (ax) (ax 'set-view! (car (ax 'view)) av)) (target-axes))
            (fig 'redraw!))))
      (panel-lay 'add lbl-elev)
      (panel-lay 'add sld-elev)
      (panel-lay 'add lbl-azim)
      (panel-lay 'add sld-azim))

    ;; ---- Custom User Widgets Section ----
    (custom-lay 'set-spacing! 5)
    (custom-lay 'set-margins! 0)
    (when (pair? custom-specs)
      (custom-lay 'add (%plt-make-section-label "PARAMETERS"))
      (for-each (lambda (sp) (%plt-append-custom-widget! fig custom-lay sp)) custom-specs))
    (panel-lay 'add custom-lay)
    (panel-lay 'add-stretch 1)
    (panel 'set-layout! panel-lay)
    (unless show-panel? (panel 'hide))

    ;; ---- Direct Canvas Mouse Interactivity (Pan 2D / Rotate 3D / Live Coords) ----
    (when interactive?
      (cv 'on-mouse-press
        (lambda (mx my btn)
          (when (= btn 1)
            (let lp ((xs (fig 'all-axes)) (idx 0))
              (when (pair? xs)
                (let ((ax (car xs)))
                  (if (ax 'contains-point? mx my)
                      (begin
                        (setq drag-ax ax drag-x0 mx drag-y0 my)
                        (when (ax 'is-3d?)
                          (let ((vw (ax 'view)))
                            (setq drag-elev0 (car vw) drag-azim0 (cadr vw))))
                        (when (and cmb-ax (not (= selected-idx idx)))
                          (setq syncing? #t selected-idx idx)
                          (cmb-ax 'set-current-index! idx)
                          (setq syncing? #f)
                          (sync-controls!)))
                      (lp (cdr xs) (+ idx 1)))))))))

      (cv 'on-mouse-move
        (lambda (mx my buttons)
          (cond
            ((and drag-ax (> buttons 0))
             (if (drag-ax 'is-3d?)
                 (let* ((dx (- mx drag-x0))
                        (dy (- my drag-y0))
                        (new-az (+ drag-azim0 (* dx 0.6)))
                        (new-el (max -85.0 (min 85.0 (+ drag-elev0 (* dy 0.45))))))
                   (drag-ax 'set-view! new-el new-az)
                   (status-lbl 'set-text!
                     (format "3D View: elev = ~a deg, azim = ~a deg"
                             (inexact->exact (round new-el)) (inexact->exact (round new-az))))
                   (fig 'redraw!)
                   (sync-controls!))
                 (let ((rect (drag-ax 'last-plot-rect)))
                   (when rect
                     (let* ((rw (max 1.0 (list-ref rect 2)))
                            (rh (max 1.0 (list-ref rect 3)))
                            (dx-f (/ (- drag-x0 mx) rw))
                            (dy-f (/ (- my drag-y0) rh)))
                       (setq drag-x0 mx drag-y0 my)
                       (drag-ax 'pan! dx-f dy-f)
                       (fig 'redraw!))))))
            (else
             ;; Hover readout
             (let lp ((xs (fig 'all-axes)))
               (if (null? xs)
                   #f
                   (let* ((ax (car xs))
                          (pt (ax 'screen->data mx my)))
                     (if pt
                         (status-lbl 'set-text!
                           (format "x = ~a,  y = ~a" (%plt-fmt-coord (car pt)) (%plt-fmt-coord (cdr pt))))
                         (lp (cdr xs))))))))))

      (cv 'on-mouse-release
        (lambda (_mx _my _btn)
          (setq drag-ax #f)))

      (cv 'on-wheel
        (lambda (mx my dy _dx)
          (when (not (= dy 0.0))
            (let* ((all (fig 'all-axes))
                   (hit (let lp ((xs all) (idx 0))
                          (cond ((null? xs) #f)
                                (((car xs) 'contains-point? mx my) (cons (car xs) idx))
                                (else (lp (cdr xs) (+ idx 1))))))
                   (target (cond (hit hit)
                                 ((= (length all) 1) (cons (car all) 0))
                                 (else #f))))
              (when target
                (let* ((ax     (car target))
                       (idx    (cdr target))
                       (factor (max 0.25 (min 4.0 (exp (* (/ dy 120.0) (log 1.18)))))))
                  (unless (or (ax 'is-3d?) (ax 'is-pie?))
                    (when (and cmb-ax (not (= selected-idx idx)))
                      (setq syncing? #t selected-idx idx)
                      (cmb-ax 'set-current-index! idx)
                      (setq syncing? #f)
                      (sync-controls!))
                    (ax 'zoom-at! mx my factor)
                    (fig 'redraw!)
                    (let ((pt (ax 'screen->data mx my)))
                      (if pt
                          (status-lbl 'set-text!
                            (format "Zoom ~a | x = ~a,  y = ~a"
                                    (if (> dy 0.0) "in" "out")
                                    (%plt-fmt-coord (car pt)) (%plt-fmt-coord (cdr pt))))
                          (status-lbl 'set-text!
                            (if (> dy 0.0) "Zoomed in" "Zoomed out"))))))))))))

    ;; ---- Toolbar Actions ----
    (btn-ctrl 'on-click
      (lambda ()
        (if (panel 'visible?)
            (begin (panel 'hide) (btn-ctrl 'set-text! "Controls"))
            (begin (panel 'show) (btn-ctrl 'set-text! "Hide Controls")))))

    (btn-reset 'on-click
      (lambda ()
        (for-each (lambda (ax) (ax 'reset-view!)) (target-axes))
        (fig 'redraw!)
        (sync-controls!)
        (status-lbl 'set-text! "View reset")))

    (btn-png 'on-click
      (lambda ()
        (let ((p (win 'save-file-dialog "Save Figure as PNG" "figure.png" "PNG Images (*.png)")))
          (when (and (string? p) (> (string-length p) 0))
            (fig 'savefig p)
            (status-lbl 'set-text! (format "Saved ~a" p))))))

    (btn-svg 'on-click
      (lambda ()
        (let ((p (win 'save-file-dialog "Save Figure as SVG" "figure.svg" "SVG Vector (*.svg)")))
          (when (and (string? p) (> (string-length p) 0))
            (fig 'savefig p)
            (status-lbl 'set-text! (format "Saved ~a" p))))))

    (btn-cls 'on-click (lambda () (win 'close)))

    ;; ---- Assemble Main Layout ----
    (let* ((tbar (HBox btn-ctrl btn-reset btn-png btn-svg btn-cls))
           (left (VBox cv status-lbl tbar))
           (body (HBox left panel)))
      (tbar 'add-stretch 1)
      (tbar 'set-spacing! 6)
      (left 'set-spacing! 4)
      (left 'set-margins! 6)
      (body 'set-spacing! 0)
      (body 'set-margins! 0)
      (win 'set-layout! body))

    ;; Register live handles on Figure so `(fig 'redraw!)` and live widget additions work seamlessly!
    (fig '%attach-qt! win cv backend panel custom-lay)
    (fig 'redraw!)
    (sync-controls!)
    (win 'show)
    (when block? (*plt-qt-app* 'run))
    win))

;; ==================== High-Level `interact` Helper ====================

(define (interact draw-fn specs . opts)
  "Create an interactive Matplotlib/Jupyter-style Qt 6 explorer figure!
`draw-fn` is `(lambda (ax vals) ...)` (called whenever any parameter changes; `ax` is cleared automatically).
`specs` is a list of widget specifications:
  - `(list 'key 'slider lo hi init [label])`
  - `(list 'key 'check  init [label])`
  - `(list 'key 'choice '(\"opt1\" \"opt2\" ...) [label])`
  - `(list 'key 'button label on-click-fn)`
Options: `'figsize '(8.5 5.4)`, `'title \"...\"`, `'style #f`, `'controls? #t`, `'builtin-controls? #t`, `'block? #f`."
  (let* ((cfg    (%plt-parse-kw opts))
         (fs     (dict-ref cfg 'figsize '(8.5 5.4)))
         (st     (dict-ref cfg 'style #f))
         (ttl    (dict-ref cfg 'title "LiTorch Interactive Plot"))
         (fig    (if st (Figure 'figsize fs 'style st) (Figure 'figsize fs)))
         (ax     (fig 'add-subplot 1 1 1))
         (vals   (make-dict)))
    (setq *plt-current-fig* fig)
    (fig 'suptitle! ttl)
    ;; Initialize parameter values dict
    (for-each
      (lambda (sp)
        (let ((key  (list-ref sp 0))
              (kind (list-ref sp 1)))
          (cond
            ((eq? kind 'slider) (dict-set! vals key (* 1.0 (list-ref sp 4))))
            ((eq? kind 'check)  (dict-set! vals key (not (not (list-ref sp 2)))))
            ((eq? kind 'choice) (dict-set! vals key (car (list-ref sp 2)))))))
      specs)
    (define (rebuild!)
      (ax 'clear!)
      (draw-fn ax vals))
    ;; Attach user widgets to figure
    (for-each
      (lambda (sp)
        (let ((key  (list-ref sp 0))
              (kind (list-ref sp 1)))
          (cond
            ((eq? kind 'slider)
             (let ((lo   (list-ref sp 2))
                   (hi   (list-ref sp 3))
                   (init (list-ref sp 4))
                   (lbl  (if (>= (length sp) 6) (list-ref sp 5) (symbol->string key))))
               (fig 'add-slider! lbl lo hi init
                 (lambda (v) (dict-set! vals key v) (rebuild!)))))
            ((eq? kind 'check)
             (let ((init (list-ref sp 2))
                   (lbl  (if (>= (length sp) 4) (list-ref sp 3) (symbol->string key))))
               (fig 'add-checkbox! lbl init
                 (lambda (b) (dict-set! vals key b) (rebuild!)))))
            ((eq? kind 'choice)
             (let ((items (list-ref sp 2))
                   (lbl   (if (>= (length sp) 4) (list-ref sp 3) (symbol->string key))))
               (fig 'add-dropdown! lbl items 0
                 (lambda (_i txt) (dict-set! vals key txt) (rebuild!)))))
            ((eq? kind 'button)
             (let ((lbl (list-ref sp 2))
                   (fn  (list-ref sp 3)))
               (fig 'add-button! lbl (lambda () (fn vals) (rebuild!))))))))
      specs)
    ;; Initial draw + open interactive Qt window
    (rebuild!)
    (apply fig 'show 'controls? (dict-ref cfg 'controls? #t) opts)
    fig))
