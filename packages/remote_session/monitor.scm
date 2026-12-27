;; ============================================================================
;; packages/remote_session/monitor.scm — Local Qt 6 Interactive Cluster Monitor
;; ============================================================================
;;
;; Provides a real-time local Qt 6 dashboard attached to any `RemoteSession`
;; (running over SSH, Slurm, TCP, or local subprocess):
;;   - Top telemetry header (host, remote GPU/CPU device, step, steps/s, RTT, state)
;;   - Live multi-metric plot viewer (`packages/plot`, linear/log-Y, metric selector)
;;   - Live 2D PyTorch tensor / simulation frame viewer (scalar colormaps + RGB)
;;   - Interactive execution controls (Start/Pause, Step +1/+10, Reset, Stop, Steps/Tick)
;;   - Custom live remote parameter sliders, checkboxes, and action buttons
;;   - Streaming remote console log + quick `Remote eval>` REPL bar
;;
;; Runs 100% non-blocking alongside the local LiTorch REPL!

(define *%rs-monitor-app* #f)

(define (%rs-ensure-ui!)
  (unless (try (class? Application) (catch _ #f))
    (import "gui"))
  (unless (try (class? Figure) (catch _ #f))
    (import "plot"))
  (unless *%rs-monitor-app*
    (setq *%rs-monitor-app* (Application)))
  *%rs-monitor-app*)

(define (%rs-mon-section txt)
  (let ((l (Label txt)))
    (l 'set-style! "font-weight: bold; font-size: 11px; color: #94a3b8; margin-top: 6px; margin-bottom: 2px;")
    l))

(define (%rs-mon-fmt v)
  (let ((x (* 1.0 v)))
    (if (< (abs x) 1e-12) "0"
        (format "~a" (/ (round (* x 10000.0)) 10000.0)))))

(define-class RemoteMonitor ()
  "Local Qt 6 Interactive Remote Session Monitor & Control Dashboard.
Usage:
  (define mon (session 'monitor ['title \"Remote GPU Training\"] ['cmap 'inferno] ['log-y? #f]))
  (mon 'add-param-slider! 'lr \"Learning Rate\" 0.0005 0.05 0.01)
  (mon 'add-param-checkbox! 'freeze \"Freeze Layers\" #f)
  (mon 'add-remote-button! \"Halve LR\" '(session-set-param! 'lr (* 0.5 (session-param 'lr 0.01))))
  (mon 'refresh!)
  (mon 'save-screenshot! \"/tmp/monitor.png\")"
  (fields
    (sess #f)
    (win #f)
    (plot-cv #f)
    (frame-cv #f)
    (plot-backend #f)
    (plot-w 680)
    (plot-h 290)
    (frame-w 680)
    (frame-h 290)
    (hdr-lbl #f)
    (state-lbl #f)
    (btn-run #f)
    (cmb-metric #f)
    (cmb-frame #f)
    (cmb-cmap #f)
    (chk-logy #f)
    (log-box #f)
    (eval-input #f)
    (param-lay #f)
    (has-params? #f)
    (selected-metric "All Metrics")
    (selected-frame "")
    (known-metrics '())
    (known-frames '())
    (cmap-name 'inferno)
    (log-y? #f)
    (syncing? #f)
    (last-draw-ms 0.0)
    (is-open? #f))

  (constructor (session . opts)
    (%rs-ensure-ui!)
    (let* ((cfg    (%rs-parse-kw opts))
           (ttl    (dict-ref cfg 'title (format "LiTorch Remote Session — ~a" (session 'label))))
           (cm0    (dict-ref cfg 'cmap 'inferno))
           (ly0    (dict-ref cfg 'log-y? #f))
           (block? (dict-ref cfg 'block? #f))
           (pw     (dict-ref cfg 'plot-width 680))
           (ph     (dict-ref cfg 'plot-height 290))
           (fh     (dict-ref cfg 'frame-height 290))
           (panel-w 304))
      (setq sess session
            plot-w pw plot-h ph frame-w pw frame-h fh
            cmap-name (if (string? cm0) (string->symbol cm0) cm0)
            log-y? (not (not ly0))
            win (Window ttl (+ pw panel-w 28) (+ ph fh 92))
            plot-cv (Canvas pw ph)
            frame-cv (Canvas pw fh)
            plot-backend (QtPlotBackend pw ph plot-cv)
            is-open? #t)

      (win 'set-style!
        (format
          "QWidget { background: #0b1120; color: #f1f5f9; font-family: ~a; font-size: 11px; }
         QPushButton { background: #1e293b; color: #f1f5f9; border: 1px solid #334155; border-radius: 4px; padding: 4px 8px; }
         QPushButton:hover { background: #334155; border-color: #38bdf8; }
         QPushButton:pressed { background: #0284c7; }
         QComboBox, QLineEdit, QTextEdit { background: #111827; color: #f1f5f9; border: 1px solid #334155; border-radius: 4px; padding: 3px 6px; }
         QCheckBox { spacing: 6px; color: #e2e8f0; }
         QCheckBox::indicator { width: 13px; height: 13px; border: 1px solid #64748b; border-radius: 3px; background: #1e293b; }
         QCheckBox::indicator:checked { background: #38bdf8; border-color: #38bdf8; }
         QSlider::groove:horizontal { height: 5px; background: #334155; border-radius: 2px; }
         QSlider::handle:horizontal { width: 13px; margin: -4px 0; background: #38bdf8; border-radius: 6px; }"
          (let ((plat (try (os-platform) (catch _ 'linux))))
            (cond ((eq? plat 'macos)   "'.AppleSystemUIFont', 'Helvetica Neue', sans-serif")
                  ((eq? plat 'windows) "'Segoe UI', Arial, sans-serif")
                  (else                "'DejaVu Sans', sans-serif")))))

      (plot-cv 'set-min-size! (min pw 520) (min ph 220))
      (plot-cv 'set-keep-aspect! #t)
      (frame-cv 'set-min-size! (min pw 520) (min fh 220))
      (frame-cv 'set-keep-aspect! #t)

      ;; ---- Top Telemetry Header ----
      (setq hdr-lbl   (Label "")
            state-lbl (Label "IDLE"))
      (hdr-lbl 'set-style! "font-weight: bold; font-size: 12px; color: #e2e8f0; padding: 4px 8px;")
      (state-lbl 'set-style! "font-weight: bold; font-size: 11px; color: #0f172a; background: #94a3b8; border-radius: 4px; padding: 3px 8px;")

      ;; ---- Right-Hand Control Panel ----
      (let* ((panel    (Widget))
             (play     (VBox))
             (exec-r1  (HBox))
             (exec-r2  (HBox))
             (b-s1     (Button "Step +1"))
             (b-s10    (Button "Step +10"))
             (b-rst    (Button "Reset"))
             (b-stp    (Button "Stop"))
             (b-ping   (Button "Ping"))
             (lbl-spt  (Label (format "Steps / Tick: ~a" (sess 'steps-per-tick))))
             (sld-spt  (Slider 1 40 (min 40 (max 1 (sess 'steps-per-tick)))))
             (cmaps    '("inferno" "viridis" "plasma" "magma" "coolwarm" "rdbu" "hot" "gray"))
             (row-m    (HBox))
             (row-f    (HBox))
             (row-c    (HBox))
             (row-save (HBox))
             (b-spng   (Button "Save Plot..."))
             (b-fpng   (Button "Save Frame..."))
             (row-ev   (HBox))
             (b-ev     (Button "Eval")))

        (setq btn-run    (Button "Start")
              cmb-metric (ComboBox "All Metrics")
              cmb-frame  (ComboBox "(none)")
              cmb-cmap   (apply ComboBox cmaps)
              chk-logy   (CheckBox "Log-Y Scale")
              param-lay  (VBox)
              log-box    (TextEdit)
              eval-input (LineEdit))

        (panel 'set-min-size! panel-w 500)
        (panel 'set-style! "QWidget { background: #0f172a; border-left: 1px solid #1e293b; }")
        (play 'set-spacing! 5)
        (play 'set-margins! 10 8 10 8)
        (param-lay 'set-spacing! 4)
        (param-lay 'set-margins! 0)

        (chk-logy 'set-checked! log-y?)
        (let lp ((xs cmaps) (i 0))
          (when (pair? xs)
            (if (string=? (car xs) (symbol->string cmap-name))
                (cmb-cmap 'set-current-index! i)
                (lp (cdr xs) (+ i 1)))))

        (log-box 'set-readonly! #t)
        (log-box 'set-min-size! (- panel-w 24) 110)
        (log-box 'set-style!
          (format "QTextEdit { background: #020617; color: #cbd5e1; font-family: ~a; font-size: 10px; }"
                  (let ((plat (try (os-platform) (catch _ 'linux))))
                    (cond ((eq? plat 'macos)   "'Menlo', monospace")
                          ((eq? plat 'windows) "'Consolas', monospace")
                          (else                "'DejaVu Sans Mono', monospace")))))
        (eval-input 'set-placeholder! "Remote eval (e.g. (+ 1 2) or (session-param 'lr))")

        ;; Execution callbacks
        (btn-run 'on-click
          (lambda ()
            (if (eq? (sess 'state) 'running)
                (sess 'pause!)
                (sess 'start!))
            (self 'refresh! #t)))
        (b-s1  'on-click (lambda () (sess 'step! 1)  (self 'refresh! #t)))
        (b-s10 'on-click (lambda () (sess 'step! 10) (self 'refresh! #t)))
        (b-rst 'on-click (lambda () (sess 'reset!)   (self 'refresh! #t)))
        (b-stp 'on-click (lambda () (sess 'stop!)    (self 'refresh! #t)))
        (b-ping 'on-click
          (lambda ()
            (let ((ms (sess 'ping)))
              (sess '%append-log! (format "Ping RTT: ~a ms" (/ (round (* ms 100.0)) 100.0)))
              (self 'refresh! #t))))

        (sld-spt 'on-change
          (lambda (v)
            (sess 'set-steps-per-tick! v)
            (lbl-spt 'set-text! (format "Steps / Tick: ~a" v))))

        ;; Display callbacks
        (cmb-metric 'on-change
          (lambda (_i txt)
            (unless syncing?
              (setq selected-metric txt)
              (self 'refresh! #t))))
        (cmb-frame 'on-change
          (lambda (_i txt)
            (unless syncing?
              (setq selected-frame txt)
              (self 'refresh! #t))))
        (cmb-cmap 'on-change
          (lambda (_i txt)
            (unless syncing?
              (setq cmap-name (string->symbol txt))
              (self 'refresh! #t))))
        (chk-logy 'on-toggle
          (lambda (b)
            (unless syncing?
              (setq log-y? (not (not b)))
              (self 'refresh! #t))))

        (b-spng 'on-click
          (lambda ()
            (let ((p (win 'save-file-dialog "Save Live Metrics Plot" "remote_metrics.png" "PNG Images (*.png)")))
              (when (and (string? p) (> (string-length p) 0))
                (plot-cv 'save! p)))))
        (b-fpng 'on-click
          (lambda ()
            (let ((p (win 'save-file-dialog "Save Live Tensor Frame" "remote_frame.png" "PNG Images (*.png)")))
              (when (and (string? p) (> (string-length p) 0))
                (frame-cv 'save! p)))))

        ;; Quick remote eval bar
        (define (run-remote-eval!)
          (let ((code (eval-input 'text)))
            (when (> (string-length code) 0)
              (eval-input 'set-text! "")
              (sess '%append-log! (format "remote> ~a" code))
              (try
                (let ((res (sess 'eval code)))
                  (sess '%append-log! (format "=> ~a" res)))
                (catch e
                  (sess '%append-log! (format "ERROR: ~a" e))))
              (self 'refresh! #t))))
        (b-ev 'on-click run-remote-eval!)
        (eval-input 'on-return run-remote-eval!)

        ;; Assemble panel layout
        (play 'add (%rs-mon-section "REMOTE EXECUTION"))
        (exec-r1 'set-spacing! 4)
        (exec-r1 'add btn-run 1) (exec-r1 'add b-s1) (exec-r1 'add b-s10)
        (exec-r2 'set-spacing! 4)
        (exec-r2 'add b-rst 1) (exec-r2 'add b-stp 1) (exec-r2 'add b-ping)
        (play 'add exec-r1)
        (play 'add exec-r2)
        (play 'add lbl-spt)
        (play 'add sld-spt)

        (play 'add (%rs-mon-section "LIVE GRAPHICS"))
        (row-m 'add (Label "Metric:")) (row-m 'add cmb-metric 1)
        (row-f 'add (Label "Frame:"))  (row-f 'add cmb-frame 1)
        (row-c 'add (Label "Cmap:"))   (row-c 'add cmb-cmap 1)
        (row-save 'set-spacing! 4)
        (row-save 'add b-spng 1) (row-save 'add b-fpng 1)
        (play 'add row-m)
        (play 'add chk-logy)
        (play 'add row-f)
        (play 'add row-c)
        (play 'add row-save)

        ;; Dynamic user parameter controls slot
        (play 'add param-lay)

        ;; Remote Console & Eval bar
        (play 'add (%rs-mon-section "REMOTE CONSOLE & REPL"))
        (play 'add log-box 1)
        (row-ev 'set-spacing! 4)
        (row-ev 'add eval-input 1) (row-ev 'add b-ev)
        (play 'add row-ev)
        (panel 'set-layout! play)

        ;; Assemble Main Window Layout
        (let* ((top-bar (HBox hdr-lbl))
               (left    (VBox top-bar plot-cv frame-cv))
               (root    (HBox left panel)))
          (top-bar 'add-stretch 1)
          (top-bar 'add state-lbl)
          (top-bar 'set-margins! 4 2 6 2)
          (left 'set-spacing! 6)
          (left 'set-margins! 6)
          (root 'set-spacing! 0)
          (root 'set-margins! 0)
          (win 'set-layout! root))))

    ;; Subscribe to remote session updates (throttled to <= 20 FPS during continuous streaming)
    (sess 'on-update
      (lambda (kind _payload)
        (when is-open?
          (let ((now (time-ms)))
            (when (or (not (eq? kind 'update)) (>= (- now last-draw-ms) 50.0))
              (self 'refresh! #f))))))

    (self 'refresh! #t)
    (win 'show)
    (when (dict-ref (%rs-parse-kw opts) 'block? #f)
      (*%rs-monitor-app* 'run))
    self)

  ;; ---- Custom Interactive Remote Controls ----

  (method (%ensure-param-header!)
    (unless has-params?
      (setq has-params? #t)
      (param-lay 'add (%rs-mon-section "REMOTE PARAMETERS"))))

  (method (add-param-slider! key label lo hi init . opts)
    "Add a local Qt slider that live-updates parameter `key` on the remote machine!
Options: `'steps 200`, `'log? #f` (logarithmic slider for learning rates!)."
    (self '%ensure-param-header!)
    (let* ((cfg   (if (pair? opts) (%rs-parse-kw opts) (make-dict)))
           (steps (dict-ref cfg 'steps 200))
           (lg?   (dict-ref cfg 'log? #f))
           (lo1   (* 1.0 lo)) (hi1 (* 1.0 hi)) (v0 (* 1.0 init))
           (to-i  (lambda (v)
                    (let ((f (if lg?
                                 (/ (- (log (max 1e-12 v)) (log (max 1e-12 lo1)))
                                    (max 1e-12 (- (log (max 1e-12 hi1)) (log (max 1e-12 lo1)))))
                                 (/ (- v lo1) (max 1e-12 (- hi1 lo1))))))
                      (max 0 (min steps (inexact->exact (round (* steps f))))))))
           (from-i (lambda (i)
                     (let ((f (/ (* 1.0 i) (max 1 steps))))
                       (if lg?
                           (exp (+ (log (max 1e-12 lo1)) (* f (- (log (max 1e-12 hi1)) (log (max 1e-12 lo1))))))
                           (+ lo1 (* f (- hi1 lo1)))))))
           (hdr   (Label (format "~a: ~a" label (%rs-mon-fmt v0))))
           (sld   (Slider 0 steps (to-i v0))))
      (hdr 'set-style! "font-size: 11px; color: #e2e8f0;")
      (sess 'set-param! key v0)
      (sld 'on-change
        (lambda (iv)
          (let ((v (from-i iv)))
            (hdr 'set-text! (format "~a: ~a" label (%rs-mon-fmt v)))
            (sess 'set-param! key v))))
      (param-lay 'add hdr)
      (param-lay 'add sld)
      self))

  (method (add-param-checkbox! key label init)
    "Add a local Qt checkbox that live-toggles boolean parameter `key` on the remote machine!"
    (self '%ensure-param-header!)
    (let ((chk (CheckBox label))
          (b0  (not (not init))))
      (chk 'set-checked! b0)
      (sess 'set-param! key b0)
      (chk 'on-toggle (lambda (b) (sess 'set-param! key (not (not b)))))
      (param-lay 'add chk)
      self))

  (method (add-remote-button! label expr-or-fn)
    "Add a local Qt button that evaluates `expr-or-fn` on the remote machine (or calls a local 1-arg `(lambda (sess) ...)`)."
    (self '%ensure-param-header!)
    (let ((btn (Button label)))
      (btn 'on-click
        (lambda ()
          (if (procedure? expr-or-fn)
              (expr-or-fn sess)
              (sess 'eval expr-or-fn))
          (self 'refresh! #t)))
      (param-lay 'add btn)
      self))

  ;; ---- Live Rendering ----

  (method (%sync-dropdowns!)
    (setq syncing? #t)
    (let ((mnames (map symbol->string (sess 'metric-names))))
      (for-each
        (lambda (nm)
          (unless (member nm known-metrics)
            (setq known-metrics (append known-metrics (list nm)))
            (cmb-metric 'add-item! nm)))
        mnames))
    (let ((fnames (map symbol->string (sess 'frame-names))))
      (for-each
        (lambda (nm)
          (unless (member nm known-frames)
            (let ((first? (null? known-frames)))
              (setq known-frames (append known-frames (list nm)))
              (cmb-frame 'add-item! nm)
              (when first?
                (setq selected-frame nm)
                (cmb-frame 'set-current-index! 1)))))
        fnames))
    (setq syncing? #f))

  (method (%render-metrics!)
    (let* ((fig (Figure 'figsize (list (/ (* 1.0 plot-w) 100.0) (/ (* 1.0 plot-h) 100.0))
                        'dpi 100 'style 'dark))
           (ax  (fig 'add-subplot 1 1 1))
           (all-m (sess 'metric-names))
           (show-m (if (string=? selected-metric "All Metrics")
                       all-m
                       (let ((s (string->symbol selected-metric)))
                         (if (memq s all-m) (list s) all-m)))))
      (if (null? show-m)
          (begin
            (ax 'set-title! "Live Remote Metrics (waiting for session-log! ...)")
            (ax 'set-xlabel! "Step")
            (ax 'set-ylabel! "Value"))
          (begin
            (for-each
              (lambda (m)
                (let ((hist (sess 'metric-history m)))
                  (when (pair? hist)
                    (let ((xs (map car hist))
                          (ys (map cdr hist)))
                      (ax 'plot xs ys 'lw 2.1 'label (symbol->string m))))))
              show-m)
            (when log-y? (ax 'set-yscale! 'log))
            (ax 'set-title! (if (string=? selected-metric "All Metrics")
                                "Live Remote Metrics"
                                (format "Live Remote Metric: ~a" selected-metric)))
            (ax 'set-xlabel! "Step")
            (ax 'set-ylabel! (if log-y? "Value (log)" "Value"))
            (ax 'grid! #t)
            (ax 'legend 'loc 'upper-right)))
      (fig 'render-to! plot-backend)
      (plot-cv 'update!)))

  (method (%render-frame!)
    (frame-cv 'clear "#0f172a")
    (let* ((fkey (if (> (string-length selected-frame) 0) (string->symbol selected-frame) #f))
           (ft   (if fkey (sess 'latest-frame fkey) (sess 'latest-frame))))
      (if (not (tensor? ft))
          (frame-cv 'draw-text 20 (* 0.5 frame-h)
                    "Live Remote Tensor / Simulation Frame (call `session-frame!` on remote to stream)"
                    "#64748b" 11)
          (let* ((sh   (ft 'shape))
                 (nd   (ft 'ndim))
                 ;; Support [H, W], [H, W, 3], or [3, H, W]
                 (rgb? (or (and (= nd 3) (= (caddr sh) 3))
                           (and (= nd 3) (= (car sh) 3))))
                 (vmin (if rgb? 0.0 ((ft 'min) 'item)))
                 (vmax (if rgb? 1.0 ((ft 'max) 'item)))
                 (rgb  (cond
                         ((and (= nd 3) (= (caddr sh) 3))
                          (tensor-clamp (tensor-to ft 'float32) 0.0 1.0))
                         ((and (= nd 3) (= (car sh) 3))
                          (tensor-clamp (tensor-to (ft 'permute '(1 2 0)) 'float32) 0.0 1.0))
                         (else
                          (let ((norm (/ (- (tensor-to ft 'float32) vmin) (max 1e-8 (- vmax vmin)))))
                            (cmap-tensor norm cmap-name)))))
                 (rsh  (rgb 'shape))
                 (H    (car rsh)) (W (cadr rsh))
                 (pad-t 26.0) (pad-b 14.0) (pad-l 16.0) (pad-r (if rgb? 16.0 74.0))
                 (av-w (- frame-w pad-l pad-r))
                 (av-h (- frame-h pad-t pad-b))
                 (sc   (min (/ av-w (max 1.0 (* 1.0 W))) (/ av-h (max 1.0 (* 1.0 H)))))
                 (dw   (* W sc)) (dh (* H sc))
                 (dx   (+ pad-l (* 0.5 (- av-w dw))))
                 (dy   (+ pad-t (* 0.5 (- av-h dh)))))
            (frame-cv 'draw-text 16 18
                      (format "Remote Frame: ~a  ~a  [min=~a, max=~a]"
                              (or fkey 'frame) sh (%rs-mon-fmt vmin) (%rs-mon-fmt vmax))
                      "#e2e8f0" 10)
            (frame-cv 'draw-tensor rgb dx dy dw dh #f 0.0 1.0 #t)
            (frame-cv 'draw-rect dx dy dw dh #f "#475569" 1.0)
            ;; Draw crisp vertical colorbar for scalar fields
            (unless rgb?
              (let* ((cb-x (+ dx dw 14.0))
                     (cb-w 14.0)
                     (nbar 48)
                     (ch   (/ dh (* 1.0 nbar))))
                (for* (k 0 nbar)
                  (let ((u (/ (* 1.0 k) (- nbar 1.0)))
                        (y (- (+ dy dh) (* (+ k 1.0) ch))))
                    (frame-cv 'draw-rect cb-x y cb-w (+ ch 0.7) (cmap-hex u cmap-name) #f 0.0)))
                (frame-cv 'draw-rect cb-x dy cb-w dh #f "#64748b" 1.0)
                (frame-cv 'draw-text (+ cb-x cb-w 5.0) (+ dy 9.0)     (%rs-mon-fmt vmax) "#cbd5e1" 8)
                (frame-cv 'draw-text (+ cb-x cb-w 5.0) (+ dy (* 0.5 dh) 3.0) (%rs-mon-fmt (* 0.5 (+ vmin vmax))) "#cbd5e1" 8)
                (frame-cv 'draw-text (+ cb-x cb-w 5.0) (+ dy dh)      (%rs-mon-fmt vmin) "#cbd5e1" 8))))))
    (frame-cv 'update!))

  (method (refresh! . rest)
    "Redraw telemetry header, live metric plot, tensor frame viewer, and console log."
    (when is-open?
      (setq last-draw-ms (time-ms))
      (self '%sync-dropdowns!)
      (let* ((st (sess 'state))
             (st-str (cond ((eq? st 'running) "RUNNING")
                           ((eq? st 'paused)  "PAUSED")
                           ((eq? st 'done)    "DONE")
                           (else              "IDLE")))
             (st-bg  (cond ((eq? st 'running) "#22c55e")
                           ((eq? st 'paused)  "#f59e0b")
                           ((eq? st 'done)    "#38bdf8")
                           (else              "#94a3b8"))))
        (hdr-lbl 'set-text!
          (format "~a  |  Device: ~a  |  Step: ~a  |  ~a steps/s  |  RTT: ~a ms"
                  (sess 'label) (sess 'device) (sess 'step)
                  (/ (round (* (sess 'steps-per-sec) 10.0)) 10.0)
                  (/ (round (* (sess 'rtt-ms) 10.0)) 10.0)))
        (state-lbl 'set-text! st-str)
        (state-lbl 'set-style!
          (format "font-weight: bold; font-size: 11px; color: #0f172a; background: ~a; border-radius: 4px; padding: 3px 8px;" st-bg))
        (btn-run 'set-text! (if (eq? st 'running) "Pause" "Start")))
      (self '%render-metrics!)
      (self '%render-frame!)
      (let ((ls (sess 'logs)))
        (when (pair? ls)
          (log-box 'set-text! (string-join ls "\n")))))
    self)

  (method (open?) is-open?)
  (method (window) win)
  (method (save-screenshot! path)
    (when win (win 'save-screenshot! path))
    path)
  (method (close!)
    (when (and is-open? win)
      (setq is-open? #f)
      (win 'close))
    #t))
