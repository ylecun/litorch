;; examples/gui-plotting/qt_widgets_demo.scm — Comprehensive Qt 6 Widget & Timed Drawing Showcase
;;
;; Demonstrates the full LiTorch Qt 6 OOP GUI library (`lib/gui.scm`):
;;   - Layouts:     VBox, HBox, Grid (with spacing, margins, and stretch)
;;   - Drawing:     Canvas (timed 30 FPS vector animation + mouse/key callbacks), PlotCanvas
;;   - Controls:    Label, Button, LineEdit, TextEdit, CheckBox, Slider, SpinBox,
;;                  ProgressBar, ComboBox, Timer, and modal message-box dialog
;;   - Callbacks:   on-click, on-change, on-return, on-toggle, on-timeout,
;;                  on-mouse-press, on-mouse-move, on-key-press
;;
;; Usage:
;;   ./litorch examples/gui-plotting/qt_widgets_demo.scm         ; standalone interactive window
;;   ./litorch                                      ; then: (load "examples/gui-plotting/qt_widgets_demo.scm")
;;                                                  ; REPL stays live: try (win 'log! "Hi from REPL!")

(import "gui")

(define (fmt2 x)
  (/ (round (* x 100.0)) 100.0))

(define-class QtShowcaseWindow (Window)
  "Interactive Qt 6 widget and timed-drawing showcase window."
  (fields
    ;; Animation & interaction state
    (cw 460) (ch 340)
    (frame 0)
    (phase 0.0)
    (mode-idx 0)              ; 0 = Harmonic Orbit, 1 = Lissajous Curve, 2 = Bouncing Particles
    (speed 40)                ; 0..100
    (freq 3)                  ; 1..12
    (amp 1.0)                 ; 0.20..2.00
    (animating? #t)
    (show-grid? #t)
    (banner "LiTorch Qt 6 Studio")
    (trail '())               ; list of '(x y) points
    (pins '())                ; user-clicked '(x y) markers
    (particles '())           ; list of '(x y vx vy color)
    (plot-hist '())           ; recent scalar values for PlotCanvas
    (dragging? #f)
    ;; Widget handles
    canvas plot-canvas
    mode-combo title-edit
    speed-lbl speed-slider
    freq-lbl freq-slider
    amp-spin
    anim-cb grid-cb
    progress-bar progress-lbl
    pause-btn step-btn reset-btn about-btn
    log-edit
    timer)

  (constructor ()
    (super 'init "LiTorch — Qt 6 Widgets & Timed Drawing Showcase" 860 560)

    ;; Seed initial bouncing particles: (x y vx vy color)
    (setq particles
          (list (list 120.0 100.0  3.4  2.5 "#66e0ff")
                (list 280.0 180.0 -2.8  3.1 "#ff77aa")
                (list 340.0  90.0 -3.2 -2.4 "#77ff99")
                (list 180.0 240.0  2.6 -3.5 "#ffd166")))

    ;; ---- 1. Create Widgets ----
    (setq canvas       (Canvas cw ch)
          plot-canvas  (PlotCanvas cw 150)
          mode-combo   (ComboBox "Harmonic Orbit" "Lissajous Curve" "Bouncing Particles")
          title-edit   (LineEdit banner)
          speed-lbl    (Label "Speed: 40")
          speed-slider (Slider 0 100 speed)
          freq-lbl     (Label "Freq / Harmonics: 3")
          freq-slider  (Slider 1 12 freq)
          amp-spin     (SpinBox 0.2 2.0 amp)
          anim-cb      (CheckBox "Animate (30 FPS Timer)")
          grid-cb      (CheckBox "Show Grid & Trails")
          progress-bar (ProgressBar 0 100)
          progress-lbl (Label "Cycle: 0%")
          pause-btn    (Button "Pause")
          step-btn     (Button "Step +1")
          reset-btn    (Button "Reset")
          about-btn    (Button "About")
          log-edit     (TextEdit)
          timer        (Timer))

    ;; Configure widget properties & tooltips
    (canvas      'set-min-size! cw ch)
    (canvas      'set-tooltip! "Click/drag to drop pins (or spawn particles). Keys: Space=pause, R=reset, C=clear pins.")
    (plot-canvas 'set-min-size! cw 150)
    (title-edit  'set-placeholder! "Type a banner caption for the canvas...")
    (amp-spin    'set-decimals! 2)
    (amp-spin    'set-step! 0.1)
    (anim-cb     'set-checked! #t)
    (grid-cb     'set-checked! #t)
    (log-edit    'set-readonly! #t)
    (log-edit    'set-min-size! 320 150)
    (pause-btn   'set-tooltip! "Toggle the 30 FPS Qt animation timer")
    (step-btn    'set-tooltip! "Advance the animation by a single frame")
    (reset-btn   'set-tooltip! "Reset phase, trails, pins, and controls")

    ;; ---- 2. Wire Scheme Closure Callbacks ----
    (mode-combo 'on-change
      (lambda (idx txt)
        (setq mode-idx idx trail '())
        (self 'log! (format "Mode -> ~a (#~a)" txt idx))
        (self 'render!)))

    (title-edit 'on-change
      (lambda (txt)
        (setq banner txt)
        (self 'render!)))

    (title-edit 'on-return
      (lambda ()
        (self 'log! (format "Banner committed: \"~a\"" (title-edit 'text)))))

    (speed-slider 'on-change
      (lambda (v)
        (setq speed v)
        (speed-lbl 'set-text! (format "Speed: ~a" v))))

    (freq-slider 'on-change
      (lambda (v)
        (setq freq v trail '())
        (freq-lbl 'set-text! (format "Freq / Harmonics: ~a" v))
        (self 'render!)))

    (amp-spin 'on-change
      (lambda (v)
        (setq amp v)
        (self 'log! (format "Amplitude -> ~a" (fmt2 v)))
        (self 'render!)))

    (anim-cb 'on-toggle
      (lambda (checked)
        (setq animating? checked)
        (pause-btn 'set-text! (if checked "Pause" "Resume"))
        (if checked (timer 'start! 33) (timer 'stop!))
        (self 'log! (if checked "Timer started" "Timer paused"))))

    (grid-cb 'on-toggle
      (lambda (checked)
        (setq show-grid? checked)
        (self 'render!)))

    (pause-btn 'on-click
      (lambda ()
        (anim-cb 'set-checked! (not animating?))))

    (step-btn 'on-click
      (lambda ()
        (self 'tick!)
        (self 'log! (format "Manual step -> frame ~a" frame))))

    (reset-btn 'on-click
      (lambda ()
        (self 'reset-state!)
        (self 'log! "State reset")))

    (about-btn 'on-click
      (lambda ()
        (self 'message-box "LiTorch Qt 6 Showcase"
              (format "LiTorch OOP Qt 6 GUI Demo\nFrame: ~a | Mode: ~a\n\nTip: Try loading this file from the REPL and calling:\n  (win 'log! \"Hello from REPL!\")"
                      frame (mode-combo 'current-text)))))

    ;; Canvas mouse & keyboard callbacks
    (canvas 'on-mouse-press
      (lambda (x y btn)
        (setq dragging? #t)
        (if (= mode-idx 2)
            (begin
              (let ((vx (* (- (remainder (inexact->exact (round x)) 7) 3) 1.3))
                    (vy (* (- (remainder (inexact->exact (round y)) 7) 3) 1.3)))
                (setq particles (cons (list x y (if (= vx 0.0) 2.5 vx) (if (= vy 0.0) -2.5 vy) "#aaff66")
                                      particles)))
              (self 'log! (format "Spawned particle at (~a, ~a)" (fmt2 x) (fmt2 y))))
            (begin
              (setq pins (cons (list x y) pins))
              (self 'log! (format "Pin dropped at (~a, ~a)" (fmt2 x) (fmt2 y)))))
        (self 'render!)))

    (canvas 'on-mouse-move
      (lambda (x y buttons)
        (when (and dragging? (not (= mode-idx 2)))
          (setq pins (cons (list x y) (if (> (length pins) 60) (cdr pins) pins)))
          (self 'render!))))

    (canvas 'on-mouse-release
      (lambda (x y btn)
        (setq dragging? #f)))

    (canvas 'on-key-press
      (lambda (k)
        (cond ((eq? k 'space) (anim-cb 'set-checked! (not animating?)))
              ((or (eq? k 'r) (eq? k 'R)) (self 'reset-state!))
              ((or (eq? k 'c) (eq? k 'C))
               (setq pins '())
               (self 'log! "Pins cleared")
               (self 'render!)))))

    ;; ---- 3. Build Nested Layouts (VBox + HBox + Grid) ----
    (let* ((left-col  (VBox canvas plot-canvas))
           (grid      (Grid))
           (btn-row   (HBox pause-btn step-btn reset-btn about-btn))
           (prog-row  (HBox progress-lbl progress-bar))
           (log-lbl   (Label "Callback Event Log:"))
           (right-col (VBox (Label "Controls & Callbacks")
                            grid
                            anim-cb
                            grid-cb
                            prog-row
                            btn-row
                            log-lbl
                            log-edit))
           (root      (HBox left-col right-col)))
      ;; Grid rows: (label, control)
      (grid 'add-at (Label "Mode:")       0 0)
      (grid 'add-at mode-combo            0 1)
      (grid 'add-at (Label "Caption:")    1 0)
      (grid 'add-at title-edit            1 1)
      (grid 'add-at speed-lbl             2 0)
      (grid 'add-at speed-slider          2 1)
      (grid 'add-at freq-lbl              3 0)
      (grid 'add-at freq-slider           3 1)
      (grid 'add-at (Label "Amplitude:")  4 0)
      (grid 'add-at amp-spin              4 1)

      (grid      'set-spacing! 6)
      (btn-row   'set-spacing! 6)
      (prog-row  'set-spacing! 6)
      (left-col  'set-spacing! 8)
      (right-col 'set-spacing! 8)
      (root      'set-spacing! 12)
      (root      'set-margins! 10)
      (self 'set-layout! root))

    ;; ---- 4. Timed Animation Callback (30 FPS) ----
    (timer 'on-timeout
      (lambda ()
        (when animating?
          (self 'tick!))))

    (self 'log! "Showcase ready! Click canvas, drag sliders, or switch modes.")
    (self 'render!))

  ;; ---- Methods ----

  (method (log! msg)
    "Append a frame-stamped entry to the event log TextEdit."
    (log-edit 'append! (format "[f=~a] ~a" frame msg))
    self)

  (method (start!)
    (setq animating? #t)
    (anim-cb 'set-checked! #t)
    (timer 'start! 33)
    self)

  (method (reset-state!)
    (setq frame 0
          phase 0.0
          speed 40
          freq 3
          amp 1.0
          trail '()
          pins '()
          plot-hist '())
    (speed-slider 'set-value! 40)
    (freq-slider  'set-value! 3)
    (amp-spin     'set-value! 1.0)
    (progress-bar 'set-value! 0)
    (progress-lbl 'set-text! "Cycle: 0%")
    (self 'render!)
    self)

  (method (step-particles! dt-scale)
    (let ((rad 8.0)
          (top-y 28.0))
      (setq particles
            (map (lambda (p)
                   (let* ((x   (list-ref p 0))
                          (y   (list-ref p 1))
                          (vx  (list-ref p 2))
                          (vy  (list-ref p 3))
                          (col (list-ref p 4))
                          (nx  (+ x (* vx dt-scale)))
                          (ny  (+ y (* vy dt-scale)))
                          (nvx (if (or (< nx rad) (> nx (- cw rad))) (- vx) vx))
                          (nvy (if (or (< ny (+ top-y rad)) (> ny (- ch rad))) (- vy) vy))
                          (cx  (max rad (min (- cw rad) nx)))
                          (cy  (max (+ top-y rad) (min (- ch rad) ny))))
                     (list cx cy nvx nvy col)))
                 particles))))

  (method (tick!)
    "Advance simulation by 1 frame and redraw Canvas, PlotCanvas, and ProgressBar."
    (let* ((dt (* (/ speed 40.0) 0.06))
           (two-pi (* 2.0 3.141592653589793)))
      (setq frame (+ frame 1)
            phase (+ phase dt))
      ;; Update cycle progress bar (0..100%)
      (let* ((frac (- (/ phase two-pi) (floor (/ phase two-pi))))
             (pct  (inexact->exact (round (* frac 100.0)))))
        (progress-bar 'set-value! pct)
        (progress-lbl 'set-text! (format "Cycle: ~a%" pct)))

      ;; Update mode-specific state & scalar signal for PlotCanvas
      (let ((sig
             (cond
               ((= mode-idx 0)
                ;; Harmonic orbit point
                (let* ((cx (/ cw 2.0))
                       (cy (/ ch 2.0))
                       (r1 (* 85.0 amp))
                       (r2 (* 35.0 amp))
                       (px (+ cx (* r1 (cos phase)) (* r2 (cos (* freq phase)))))
                       (py (+ cy (* r1 (sin phase)) (* r2 (sin (* freq phase))))))
                  (setq trail (cons (list px py)
                                    (if (> (length trail) 120) (reverse (cdr (reverse trail))) trail)))
                  (/ (- px cx) 120.0)))
               ((= mode-idx 1)
                ;; Lissajous point
                (let* ((cx (/ cw 2.0))
                       (cy (/ ch 2.0))
                       (rx (* 140.0 amp))
                       (ry (* 110.0 amp))
                       (px (+ cx (* rx (sin (* freq phase)))))
                       (py (+ cy (* ry (sin (* (+ freq 1) phase))))))
                  (setq trail (cons (list px py)
                                    (if (> (length trail) 160) (reverse (cdr (reverse trail))) trail)))
                  (sin (* freq phase))))
               (else
                ;; Bouncing particles
                (self 'step-particles! (/ speed 40.0))
                (if (null? particles)
                    0.0
                    (/ (list-ref (car particles) 1) ch))))))
        (setq plot-hist
              (append (if (>= (length plot-hist) 100) (cdr plot-hist) plot-hist)
                      (list sig))))
      (self 'render!)))

  (method (render!)
    "Redraw the 2D Canvas and scrolling PlotCanvas."
    (canvas 'clear "#141824")

    ;; Optional background grid
    (when show-grid?
      (for (x 40 (- cw 40) 40)
        (canvas 'draw-line x 0 x ch "#22293d" 1.0))
      (for (y 40 (- ch 40) 40)
        (canvas 'draw-line 0 y cw y "#22293d" 1.0))
      (canvas 'draw-line 0 (/ ch 2.0) cw (/ ch 2.0) "#334060" 1.2)
      (canvas 'draw-line (/ cw 2.0) 0 (/ cw 2.0) ch "#334060" 1.2))

    ;; Mode-specific vector drawing
    (cond
      ((= mode-idx 0)
       (let* ((cx (/ cw 2.0))
              (cy (/ ch 2.0))
              (r1 (* 85.0 amp))
              (r2 (* 35.0 amp))
              (ax (+ cx (* r1 (cos phase))))
              (ay (+ cy (* r1 (sin phase))))
              (bx (+ ax (* r2 (cos (* freq phase)))))
              (by (+ ay (* r2 (sin (* freq phase))))))
         (when (and show-grid? (>= (length trail) 2))
           (canvas 'draw-polyline trail "#44d8ff" 2.0))
         (canvas 'draw-circle cx cy r1 #f "#3a4b70" 1.2)
         (canvas 'draw-line cx cy ax ay "#88aacc" 1.8)
         (canvas 'draw-line ax ay bx by "#ffd166" 2.0)
         (canvas 'draw-circle cx cy 6.0 "#ffd166" "#ffffff" 1.2)
         (canvas 'draw-circle ax ay 5.5 "#66e0ff" "#ffffff" 1.0)
         (canvas 'draw-circle bx by 7.5 "#ff6b9d" "#ffffff" 1.5)))

      ((= mode-idx 1)
       (let ((cx (/ cw 2.0))
             (cy (/ ch 2.0))
             (rx (* 140.0 amp))
             (ry (* 110.0 amp)))
         (when (>= (length trail) 2)
           (canvas 'draw-polyline trail "#77ff99" 2.2))
         (let ((px (+ cx (* rx (sin (* freq phase)))))
               (py (+ cy (* ry (sin (* (+ freq 1) phase))))))
           (canvas 'draw-circle px py 7.0 "#ffd166" "#ffffff" 1.5))))

      (else
       (for-each
         (lambda (p)
           (let ((x   (list-ref p 0))
                 (y   (list-ref p 1))
                 (vx  (list-ref p 2))
                 (vy  (list-ref p 3))
                 (col (list-ref p 4)))
             (when show-grid?
               (canvas 'draw-line x y (+ x (* vx 8.0)) (+ y (* vy 8.0)) '(255 255 255 120) 1.5))
             (canvas 'draw-circle x y 8.0 col "#ffffff" 1.2)))
         particles)))

    ;; User-dropped pin markers
    (for-each
      (lambda (pt)
        (canvas 'draw-circle (car pt) (cadr pt) 4.0 "#ff55ee" "#ffffff" 1.0))
      pins)

    ;; Top HUD bar with live LineEdit banner text
    (canvas 'draw-rect 0 0 cw 26 '(8 12 20 190) #f 0.0)
    (canvas 'draw-text 10 18
            (format "~a   |   frame ~a   |   mode: ~a" banner frame (mode-combo 'current-text))
            "#e8f0ff" 10)

    ;; Update live scrolling PlotCanvas
    (plot-canvas 'plot! plot-hist "#66e0ff"
                 (format "Live Signal (~a, freq=~a, amp=~a)"
                         (mode-combo 'current-text) freq (fmt2 amp)))))

;; ---- Launch Application ----
(define app (Application))
(define win (QtShowcaseWindow))
(win 'show)

(cond
  ((member "--smoke-test" *args*)
   ;; Exercise all widgets & callbacks programmatically in offscreen mode
   (for (i 1 25)
     (win 'tick!)
     (app 'process-events))
   ((field win 'mode-combo) 'set-current-index! 1)
   ((field win 'speed-slider) 'set-value! 70)
   ((field win 'freq-slider) 'set-value! 5)
   ((field win 'amp-spin) 'set-value! 1.3)
   ((field win 'title-edit) 'set-text! "Smoke Test OK")
   ((field win 'grid-cb) 'set-checked! #f)
   ((field win 'grid-cb) 'set-checked! #t)
   ((field win 'step-btn) 'click!)
   (for (i 1 15)
     (win 'tick!)
     (app 'process-events))
   ((field win 'mode-combo) 'set-current-index! 2)
   (for (i 1 15)
     (win 'tick!)
     (app 'process-events))
   (assert (>= (field win 'frame) 55) "timed animation frames advanced")
   (win 'close)
   (println "PASS: qt_widgets_demo.scm smoke test"))

  (*interactive*
   ;; Loaded inside interactive REPL: animate live without blocking the prompt!
   (win 'start!))

  (else
   ;; Standalone execution: animate live until window is closed
   (win 'start!)
   (app 'run)))
