;; Qt 6 OOP GUI Toolkit Test Suite (runs headlessly with QT_QPA_PLATFORM=offscreen)

(println "=== Running test_gui.scm ===")

(load "lib/gui.scm")

(define app (Application))

;; 1. Subclassing Window with fields, super, setq, layouts, and widget callbacks
(define-class TestPanel (Window)
  (fields (clicks 0) (last-slider 0) (last-text "") (toggled #f) (last-combo "")
          lbl btn slider edit chk combo spin prog canvas plot)
  (constructor ()
    (super 'init "LiTorch GUI Test" 400 300)
    (setq lbl    (Label "Init")
          btn    (Button "Push")
          slider (Slider 0 100 25)
          edit   (LineEdit "hello")
          chk    (CheckBox "Enable")
          combo  (ComboBox "Alpha" "Beta" "Gamma")
          spin   (SpinBox 0.0 10.0 1.5)
          prog   (ProgressBar 0 100)
          canvas (Canvas 64 64)
          plot   (PlotCanvas 160 80))

    (btn 'on-click (lambda ()
                     (setq clicks (+ clicks 1))
                     (lbl 'set-text! (format "Clicks: ~a" clicks))))
    (slider 'on-change (lambda (v)
                         (setq last-slider v)
                         (prog 'set-value! v)))
    (edit 'on-change (lambda (s) (setq last-text s)))
    (chk 'on-toggle (lambda (b) (setq toggled b)))
    (combo 'on-change (lambda (idx txt) (setq last-combo txt)))

    (let ((grid (Grid)))
      (grid 'add-at lbl 0 0)
      (grid 'add-at btn 0 1)
      (grid 'add-at slider 1 0 1 2)
      (let ((root (VBox grid (HBox edit chk combo spin prog) canvas plot)))
        (self 'set-layout! root)))))

(define panel (TestPanel))
(assert-equal (is-a? panel Window) #t "TestPanel is-a Window")
(assert-equal (is-a? panel Widget) #t "TestPanel is-a Widget")
(assert-equal (panel 'title) "LiTorch GUI Test" "Window title")

;; 2. Verify programmatic events invoke Scheme lexical closures
((panel 'btn) 'click!)
((panel 'btn) 'click!)
(app 'process-events)
(assert-equal (panel 'clicks) 2 "Button on-click closure fired twice")
(assert-equal ((panel 'lbl) 'text) "Clicks: 2" "Label updated by button closure")

((panel 'slider) 'set-value! 77)
(assert-equal (panel 'last-slider) 77 "Slider on-change closure")
(assert-equal ((panel 'prog) 'value) 77 "ProgressBar updated from slider")

((panel 'edit) 'set-text! "litorch-qt")
(assert-equal ((panel 'edit) 'text) "litorch-qt" "LineEdit set-text!")
(assert-equal (panel 'last-text) "litorch-qt" "LineEdit on-change closure")

((panel 'chk) 'set-checked! #t)
(assert-equal ((panel 'chk) 'checked?) #t "CheckBox checked?")
(assert-equal (panel 'toggled) #t "CheckBox on-toggle closure")

((panel 'combo) 'set-current-index! 2)
(assert-equal ((panel 'combo) 'current-text) "Gamma" "ComboBox current-text")
(assert-equal (panel 'last-combo) "Gamma" "ComboBox on-change closure")

((panel 'spin) 'set-value! 4.25)
(assert-near ((panel 'spin) 'value) 4.25 1e-6 "SpinBox value")

;; 3. Canvas 2D vector drawing & PyTorch Tensor image display (2D, HWC, CHW)
(define c (panel 'canvas))
(c 'clear "#101020")
(c 'draw-line 0 0 63 63 "#ff0000" 2.0)
(c 'draw-rect 10 10 20 20 "#00ff00" "#ffffff" 1.0)
(c 'draw-circle 32 32 12 "#0088ff" "#ffffff" 1.5)
(c 'draw-text 4 60 "OK" "#ffffff" 10)
(assert-equal (c 'save! "/tmp/litorch_test_canvas.png") #t "Canvas save PNG")

;; 2D grayscale tensor with auto-scale
(c 'set-tensor! (tensor-randn '(32 32)) #t)
;; 3D RGB HWC tensor
(c 'set-tensor! (tensor-rand '(32 32 3)) #f)
;; 3D RGB CHW tensor (PyTorch convention!)
(c 'set-tensor! (tensor-rand '(3 32 32)) #f)
(assert-equal (c 'save! "/tmp/litorch_test_tensor_canvas.png") #t "Tensor canvas save PNG")

;; PlotCanvas 2D curve plotting
((panel 'plot) 'plot! '(1.0 0.5 0.25 0.12 0.06 0.03) "#66e0ff" "Loss")
(assert-equal ((panel 'plot) 'save! "/tmp/litorch_test_plot.png") #t "PlotCanvas save PNG")

;; 4. Timer firing via non-blocking process-events
(define timer-ticks 0)
(define t (Timer))
(t 'on-timeout (lambda () (setq timer-ticks (+ timer-ticks 1))))
(t 'start! 5)
(define t0 (time-ms))
(let loop ()
  (when (and (< timer-ticks 2) (< (- (time-ms) t0) 1000))
    (app 'process-events)
    (loop)))
(t 'stop!)
(assert (>= timer-ticks 2) "Qt Timer fired Scheme callbacks via process-events")
(assert-equal (t 'active?) #f "Timer stopped")

;; 5. Offscreen Image / Sprite creation, file I/O, transforms, and Canvas sprite blitting
(let ((ship (Sprite 48 48)))
  ;; Draw procedural spacecraft sprite onto transparent offscreen buffer
  (ship 'draw-polygon '((24 4) (42 40) (24 32) (6 40)) "#44ddff" "#ffffff" 2.0)
  (ship 'draw-circle 24 22 6 "#ffd166" "#ffffff" 1.2)
  (assert-equal (ship 'size) '(48 48) "Sprite size")
  (assert-equal (ship 'save! "/tmp/litorch_test_sprite.png") #t "Sprite save PNG")

  ;; Reload from PNG and verify round-trip to PyTorch RGBA tensor
  (let* ((loaded (Image "/tmp/litorch_test_sprite.png"))
         (t-rgba (loaded '->tensor)))
    (assert-equal (loaded 'size) '(48 48) "Reloaded PNG size")
    (assert-equal (t-rgba 'shape) '(48 48 4) "Image ->tensor shape")
    (assert-equal (t-rgba 'dtype) 'uint8 "Image ->tensor dtype")
    ;; Corner (0,0) should remain transparent (alpha = 0), center (24,22) opaque (alpha = 255)
    (assert-equal ((t-rgba [0, 0, 3]) 'item) 0 "Transparent corner alpha=0")
    (assert-equal ((t-rgba [22, 24, 3]) 'item) 255 "Opaque cockpit alpha=255")

    ;; Image transforms: crop, scale, flip, rotate
    (assert-equal ((loaded 'crop 8 8 20 16) 'size) '(20 16) "Image crop")
    (assert-equal ((loaded 'scale 96 96 #f) 'size) '(96 96) "Image nearest-neighbor scale")
    (assert-equal ((loaded 'flip #t #f) 'size) '(48 48) "Image horizontal flip")
    (assert (> ((loaded 'rotate 45.0) 'width) 48) "Image rotate expands bounding box")

    ;; Build a 2-tile sprite sheet (96x48) and composite onto a Canvas
    (let ((sheet (Image 96 48))
          (scene (Canvas 280 160)))
      (sheet 'draw-image loaded 0 0)
      (sheet 'draw-image (loaded 'flip #f #t) 48 0)
      (scene 'clear "#141824")
      ;; Blit whole sprite with scaling, rotation, and opacity
      (scene 'draw-image loaded 16 20)
      (scene 'draw-image loaded 80 20 64 64 30.0 0.85)
      ;; Blit tile #2 from sprite sheet via draw-sprite
      (scene 'draw-sprite sheet 48 0 48 48 164 24 48 48 -20.0 1.0)
      ;; Blit an RGBA PyTorch tensor directly onto a canvas region
      (let ((patch (Image t-rgba)))
        (assert-equal (patch 'size) '(48 48) "Image from RGBA tensor")
        (scene 'draw-tensor t-rgba 220 90 48 48 #f 0.0 0.7))
      (assert-equal ((scene '->image) 'size) '(280 160) "Canvas ->image snapshot")
      (assert-equal (scene 'save! "/tmp/litorch_test_sprites_scene.png") #t "Sprite scene save PNG"))))

(println "PASS: test_gui.scm")
