;; Interactive Qt 6 + PyTorch Tensor Visualizer in LiTorch
;;
;; Try it LIVE in the REPL (window stays reactive while you keep typing!):
;;   ./litorch
;;   litorch> (load "examples/gui-plotting/gui_tensor_demo.scm")
;;   litorch> (win 'set-freq! 12)     ; live-update from the REPL!
;;
;; Or run standalone:
;;   ./litorch examples/gui-plotting/gui_tensor_demo.scm

(import "gui")

(define-class TensorWaveWindow (Window)
  (fields (freq 6.0) (phase 0.0) (animating #t)
          canvas plot-canvas freq-label freq-slider anim-cb timer
          xx yy)
  (constructor ()
    (super 'init "LiTorch — Live PyTorch Tensor Visualizer" 520 620)

    ;; Precompute 2D coordinate grid using PyTorch tensors
    (let* ((lin (tensor-linspace -1.0 1.0 160))
           (row (tensor-unsqueeze lin 0))
           (col (tensor-unsqueeze lin 1)))
      (setq xx (tensor-expand row '(160 160))
            yy (tensor-expand col '(160 160))))

    ;; Widgets
    (setq canvas      (Canvas 320 320)
          plot-canvas (PlotCanvas 480 150)
          freq-label  (Label "Frequency: 6.0")
          freq-slider (Slider 1 25 6)
          anim-cb     (CheckBox "Animate phase")
          timer       (Timer))

    (canvas 'set-min-size! 320 320)
    (plot-canvas 'set-min-size! 480 150)
    (anim-cb 'set-checked! #t)

    ;; Wire Scheme lexical closures to Qt 6 signals
    (freq-slider 'on-change
      (lambda (v)
        (self 'set-freq! v)))

    (anim-cb 'on-toggle
      (lambda (checked)
        (setq animating checked)
        (if checked (timer 'start! 33) (timer 'stop!))))

    (let ((reset-btn (Button "Reset")))
      (reset-btn 'on-click
        (lambda ()
          (setq phase 0.0)
          (freq-slider 'set-value! 6)
          (self 'render!)))

      ;; Layout tree
      (let* ((controls (HBox freq-label freq-slider anim-cb reset-btn))
             (root     (VBox canvas plot-canvas controls)))
        (root 'set-spacing! 8)
        (root 'set-margins! 10)
        (self 'set-layout! root)))

    ;; Animation timer (~30 FPS)
    (timer 'on-timeout
      (lambda ()
        (when (and animating (self 'visible?))
          (setq phase (+ phase 0.12))
          (self 'render!))))

    (self 'render!)
    (timer 'start! 33))

  (method (set-freq! f)
    (setq freq (exact->inexact f))
    (freq-label 'set-text! (format "Frequency: ~a" freq))
    (self 'render!))

  (method (render!)
    (no-grad
      ;; Compute 2D interference wave field on PyTorch backend
      (let* ((r   (tensor-sqrt (tensor-add (tensor-pow xx 2.0) (tensor-pow yy 2.0))))
             (w1  (tensor-sin (tensor-sub (tensor-mul r (* freq 3.14159)) phase)))
             (w2  (tensor-cos (tensor-add (tensor-mul xx (* freq 2.5)) (* phase 0.7))))
             (val (tensor-mul (tensor-add w1 w2) 0.25))
             ;; Build RGB tensor [H, W, 3]
             (ch-r (tensor-add (tensor-mul val 0.9) 0.5))
             (ch-g (tensor-add (tensor-mul (tensor-sin (tensor-mul val 3.0)) 0.4) 0.5))
             (ch-b (tensor-add (tensor-mul val -0.8) 0.65))
             (rgb  (tensor-stack (list ch-r ch-g ch-b) 2)))
        (canvas 'set-tensor! rgb #f)
        ;; Plot center horizontal 1D slice on PlotCanvas
        (let ((slice-ys ((val 'select 0 80) '->list)))
          (plot-canvas 'plot! slice-ys "#66e0ff"
                       (format "Center Slice (freq=~a, phase=~a)" freq (/ (round (* phase 100)) 100.0))))))))

(define app (Application))
(define win (TensorWaveWindow))
(win 'show)

;; When launched standalone (./litorch examples/gui-plotting/gui_tensor_demo.scm),
;; enter Qt's event loop so the window stays open until closed.
;; When loaded in the interactive REPL (*interactive* is #t), return immediately
;; while the window stays live via the non-blocking REPL event hook!
(unless *interactive*
  (app 'run))
