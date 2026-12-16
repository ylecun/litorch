;; LiTorch Interactive 3D Studio Demo (`examples/graphics/gl3d_demo.scm`)
;;
;; Showcases `lib/gl3d.scm` (Qt 6 QOpenGLWidget + OpenGL 3.3 Core) embedded
;; inside a full Qt 6 GUI layout with real-time PyTorch tensor animation:
;;   - Live 2D PyTorch wave-interference heightfield (`mesh-surface` + `update-vertices!`)
;;   - Rotating procedural-textured cube (`mesh-cube`), smooth torus (`mesh-torus`),
;;     orbiting specular sphere (`mesh-sphere`), and 3D point-cloud halo (`add-points!`)
;;   - Interactive mouse Orbit (left-drag), Pan (right-drag / Shift+drag), Zoom (wheel)
;;   - Live Qt 6 sliders/checkboxes/combobox for frequency, amplitude, orbit, colormap, wireframe
;;
;; Run:
;;   ./litorch examples/graphics/gl3d_demo.scm                ;; interactive Qt 6 OpenGL window
;;   ./litorch examples/graphics/gl3d_demo.scm --smoke-test   ;; headless verification + PNG capture

(import "gl3d")

(define (gl3d-has-arg? flag)
  (let loop ((xs *args*))
    (cond ((null? xs) #f)
          ((string=? (car xs) flag) #t)
          (else (loop (cdr xs))))))

(define *smoke-test* (gl3d-has-arg? "--smoke-test"))
(define app (Application))

;; Precompute XZ coordinate grids once in PyTorch for smooth 30 FPS surface animation
(define *grid-n* 44)
(define *xs* (tensor-linspace -3.6 3.6 *grid-n*))
(define *zs* (tensor-linspace -3.6 3.6 *grid-n*))
(define *xx* ((*xs* 'unsqueeze 0) 'expand (list *grid-n* *grid-n*)))
(define *zz* ((*zs* 'unsqueeze 1) 'expand (list *grid-n* *grid-n*)))
(define *r1* (sqrt (+ (* (- *xx* 1.2) (- *xx* 1.2)) (* (- *zz* 0.8) (- *zz* 0.8)) 0.08)))
(define *r2* (sqrt (+ (* (+ *xx* 1.2) (+ *xx* 1.2)) (* (+ *zz* 0.8) (+ *zz* 0.8)) 0.08)))

(define (compute-wave-height phase freq amp)
  (let ((w1 (/ (sin (- (* *r1* freq) phase)) (+ 1.0 (* 0.25 *r1*))))
        (w2 (/ (sin (- (* *r2* freq) (* 1.15 phase))) (+ 1.0 (* 0.25 *r2*)))))
    (- (* amp 0.5 (+ w1 w2)) 0.55)))

;; Procedural checkerboard RGB tensor texture [64, 64, 3]
(define (make-checker-texture)
  (let* ((u (tensor-arange 0 64 1))
         (uu ((u 'unsqueeze 0) 'expand '(64 64)))
         (vv ((u 'unsqueeze 1) 'expand '(64 64)))
         (bx (floor (/ uu 8.0)))
         (by (floor (/ vv 8.0)))
         (even (tensor-clamp (sin (* (+ bx by) 1.5707963)) 0.0 1.0))
         (mask (* even even))
         (r (+ 0.14 (* 0.78 mask)))
         (g (+ 0.24 (* 0.62 (- 1.0 mask))))
         (b (+ 0.55 (* 0.40 mask))))
    ((tensor-stack (list r g b) 2) 'to 'float32)))

;; ==================== Studio Window Class ====================

(define-class Studio3D (Window)
  (fields scene timer
          (phase 0.0)
          (freq 2.6)
          (amp 0.55)
          (orbit-speed 0.6)
          (orbit-yaw 38.0)
          (paused #f)
          (cmap 'viridis)
          surf-id cube-id torus-id sphere-id halo-id
          lbl-status lbl-freq lbl-amp lbl-orbit)

  (constructor ()
    (super 'init "LiTorch 3D Studio — Qt 6 + OpenGL 3.3 Core" 1020 600)
    (self 'set-style!
          "QWidget { background: #0b1120; color: #e2e8f0; font-family: sans-serif; font-size: 13px; }
           QPushButton { background: #1e293b; border: 1px solid #334155; border-radius: 6px; padding: 6px 12px; color: #f8fafc; }
           QPushButton:hover { background: #334155; }
           QComboBox { background: #1e293b; border: 1px solid #334155; border-radius: 5px; padding: 4px 8px; }")

    (setq scene (Scene3D 740 560))
    (scene 'set-bg! "#0b1120")
    (scene 'set-orbit! orbit-yaw 26.0 8.2 '(0.0 0.4 0.0))
    (scene 'set-light! '(7.0 10.0 8.0) '(1.0 0.98 0.94) 0.26 0.52 56.0)

    ;; Scene contents
    (scene 'add-grid! 4.5 1.0 "#25324a")
    (scene 'add-axes! 2.2)

    (setq surf-id
          (scene 'add-surface! (compute-wave-height phase freq amp)
                 'x-min -3.6 'x-max 3.6 'z-min -3.6 'z-max 3.6 'colormap cmap))

    (setq cube-id
          (scene 'add-mesh! (mesh-cube 1.15)
                 'pos '(-2.1 1.15 0.6)
                 'rot '(18 32 0)
                 'texture (make-checker-texture)))

    (setq torus-id
          (scene 'add-mesh! (mesh-torus 0.92 0.28 40 24)
                 'color "#38bdf8"
                 'pos '(0.0 1.45 -1.35)
                 'rot '(55 15 0)))

    (setq sphere-id
          (scene 'add-mesh! (mesh-sphere 0.62 24 32)
                 'color "#f43f5e"
                 'pos '(2.1 1.25 0.7)))

    (let* ((t (tensor-linspace 0.0 6.283185 72))
           (v (tensor-stack (list (* 2.85 (cos t))
                                  (+ 2.35 (* 0.28 (sin (* t 5.0))))
                                  (* 2.85 (sin t))) 1)))
      (setq halo-id (scene 'add-points! v 'color "#facc15" 'size 5.0)))

    ;; Controls sidebar
    (let* ((title (Label "LiTorch 3D Controls"))
           (hint  (Label "Mouse: Left=Orbit | Right=Pan | Wheel=Zoom"))
           (sl-freq  (Slider 10 60 26))
           (sl-amp   (Slider 10 120 55))
           (sl-orbit (Slider 0 30 6))
           (cb-cmap  (ComboBox "viridis" "plasma" "coolwarm" "terrain"))
           (chk-wire (CheckBox "Wireframe Mode"))
           (chk-pause (CheckBox "Pause Animation"))
           (btn-reset (Button "Reset Camera"))
           (btn-save  (Button "Save Snapshot PNG"))
           (sidebar (VBox)))

      (setq lbl-freq   (Label "Wave Frequency: 2.6")
            lbl-amp    (Label "Wave Amplitude: 0.55")
            lbl-orbit  (Label "Auto-Orbit Speed: 0.6 deg/tick")
            lbl-status (Label "Ready — Hardware OpenGL 3.3 Core"))

      (title 'set-style! "font-size: 16px; font-weight: bold; color: #38bdf8;")
      (hint  'set-style! "font-size: 11px; color: #94a3b8;")
      (lbl-status 'set-style! "font-size: 11px; color: #4ade80;")

      (sl-freq 'on-change
        (lambda (v)
          (setq freq (/ v 10.0))
          (lbl-freq 'set-text! (format "Wave Frequency: ~a" freq))))

      (sl-amp 'on-change
        (lambda (v)
          (setq amp (/ v 100.0))
          (lbl-amp 'set-text! (format "Wave Amplitude: ~a" amp))))

      (sl-orbit 'on-change
        (lambda (v)
          (setq orbit-speed (/ v 10.0))
          (lbl-orbit 'set-text! (format "Auto-Orbit Speed: ~a deg/tick" orbit-speed))))

      (cb-cmap 'on-change
        (lambda (idx txt)
          (setq cmap (string->symbol txt))
          (self 'step-frame! 0.0)))

      (chk-wire 'on-toggle (lambda (on?) (scene 'set-wireframe! on?)))
      (chk-pause 'on-toggle (lambda (p?) (setq paused p?)))

      (btn-reset 'on-click
        (lambda ()
          (setq orbit-yaw 38.0)
          (scene 'set-orbit! orbit-yaw 26.0 8.2 '(0.0 0.4 0.0))
          (lbl-status 'set-text! "Camera reset to default orbit.")))

      (btn-save 'on-click
        (lambda ()
          (let ((path "/tmp/gl3d_demo_snapshot.png"))
            (scene 'save! path)
            (lbl-status 'set-text! (string-append "Saved: " path)))))

      (sidebar 'set-spacing! 10)
      (sidebar 'set-margins! 12 12 12 12)
      (sidebar 'add title)
      (sidebar 'add hint)
      (sidebar 'add lbl-freq)
      (sidebar 'add sl-freq)
      (sidebar 'add lbl-amp)
      (sidebar 'add sl-amp)
      (sidebar 'add lbl-orbit)
      (sidebar 'add sl-orbit)
      (sidebar 'add (Label "Surface Colormap:"))
      (sidebar 'add cb-cmap)
      (sidebar 'add chk-wire)
      (sidebar 'add chk-pause)
      (sidebar 'add btn-reset)
      (sidebar 'add btn-save)
      (sidebar 'add-stretch 1)
      (sidebar 'add lbl-status)

      (let ((root (HBox)))
        (root 'set-spacing! 8)
        (root 'set-margins! 8 8 8 8)
        (root 'add scene 4)
        (root 'add sidebar 1)
        (self 'set-layout! root)))

    ;; 30 FPS animation timer
    (setq timer (Timer))
    (timer 'on-timeout (lambda ()
                         (when (not paused)
                           (self 'step-frame! 0.11)))))

  (method (step-frame! dt)
    (setq phase (+ phase dt))
    (let* ((h (compute-wave-height phase freq amp))
           (m (mesh-surface h -3.6 3.6 -3.6 3.6 cmap))
           (deg (* phase 28.0)))
      (scene 'update-vertices! surf-id m)
      (scene 'set-transform! cube-id
             (list -2.1 (+ 1.15 (* 0.20 (sin phase))) 0.6)
             (list (* deg 0.7) deg 12.0)
             1.0)
      (scene 'set-transform! torus-id
             '(0.0 1.45 -1.35)
             (list (+ 55.0 (* 20.0 (sin (* phase 0.8)))) (* deg 0.9) 0.0)
             1.0)
      (scene 'set-transform! sphere-id
             (list (+ 1.8 (* 0.55 (cos (* phase 1.2))))
                   (+ 1.25 (* 0.30 (sin (* phase 1.6))))
                   (+ 0.5 (* 0.55 (sin (* phase 1.2)))))
             '(0 0 0)
             1.0)
      (scene 'set-transform! halo-id '(0 0 0) (list 0.0 (* deg -0.35) 0.0) 1.0)
      (when (> orbit-speed 0.0)
        (scene 'orbit-delta! orbit-speed 0.0)))))

;; ==================== Entrypoint ====================

(define studio (Studio3D))
(studio 'show)

(if *smoke-test*
    (begin
      (for (i 0 5) (studio 'step-frame! 0.35))
      (app 'process-events)
      (let* ((frame ((studio 'scene) '->tensor))
             (out "/tmp/gl3d_demo_frame.png"))
        ((studio 'scene) 'save! out)
        (println (format "gl3d_demo smoke-test OK: frame shape=~a saved=~a"
                         (frame 'shape) out)))
      (studio 'close)
      (app 'process-events))
    (begin
      ((studio 'timer) 'start! 33)
      (println "LiTorch 3D Studio running. Drag to orbit, right-drag to pan, scroll to zoom.")
      (app 'run)))
