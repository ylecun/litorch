;; examples/simulation-games/mujoco_demo.scm — Interactive MuJoCo 3D Robotics & PyTorch LQR Control Studio
;;
;; Demonstrates `lib/mujoco.scm` (`build/liblitorch_mujoco.so`) paired with:
;;   - PyTorch Discrete-Time Algebraic Riccati Equation (DARE) LQR synthesis directly
;;     from MuJoCo's finite-difference linearization `(sim 'transition-fd)`
;;   - Hardware-accelerated Qt 6 + OpenGL 3.3 Core `MjViewer` (Orbit/Pan/Zoom)
;;   - Live model switcher: Cart-Pole (LQR Balancing), Double Pendulum, and MuJoCo Humanoid
;;   - Interactive disturbance impulse ("Poke Pole"), Target X slider, LQR toggle, Wireframe
;;
;; Usage:
;;   ./litorch examples/simulation-games/mujoco_demo.scm                ; interactive Qt 6 + OpenGL 3D studio
;;   ./litorch examples/simulation-games/mujoco_demo.scm --smoke-test   ; verify PyTorch DARE-LQR & capture PNG

(import "mujoco")
(import "gl3d")

(define *smoke?* (and (member "--smoke-test" *args*) #t))

;; ==================== Built-In MJCF Robot Models ====================

(define *cartpole-xml* "
<mujoco model=\"cartpole\">
  <option timestep=\"0.01\" gravity=\"0 0 -9.81\" integrator=\"implicitfast\"/>
  <worldbody>
    <geom name=\"floor\" type=\"plane\" size=\"5 5 0.1\" rgba=\"0.12 0.16 0.24 1\"/>
    <geom name=\"rail\" type=\"capsule\" fromto=\"-2.4 0 1.0 2.4 0 1.0\" size=\"0.028\" rgba=\"0.55 0.64 0.76 1\" contype=\"0\" conaffinity=\"0\"/>
    <geom name=\"post_l\" type=\"cylinder\" pos=\"-2.4 0 0.5\" size=\"0.04 0.5\" rgba=\"0.35 0.42 0.52 1\" contype=\"0\" conaffinity=\"0\"/>
    <geom name=\"post_r\" type=\"cylinder\" pos=\" 2.4 0 0.5\" size=\"0.04 0.5\" rgba=\"0.35 0.42 0.52 1\" contype=\"0\" conaffinity=\"0\"/>
    <body name=\"cart\" pos=\"0 0 1.0\">
      <joint name=\"slider\" type=\"slide\" axis=\"1 0 0\" range=\"-2.1 2.1\" limited=\"true\" damping=\"0.05\"/>
      <geom name=\"cart_box\" type=\"box\" size=\"0.20 0.13 0.08\" mass=\"1.0\" rgba=\"0.22 0.74 0.97 1\"/>
      <body name=\"pole\" pos=\"0 0 0\">
        <joint name=\"hinge\" type=\"hinge\" axis=\"0 1 0\" damping=\"0.01\"/>
        <geom name=\"pole_rod\" type=\"capsule\" fromto=\"0 0 0 0 0 0.92\" size=\"0.036\" mass=\"0.28\" rgba=\"0.96 0.25 0.37 1\"/>
        <geom name=\"pole_bob\" type=\"sphere\" pos=\"0 0 0.92\" size=\"0.075\" mass=\"0.18\" rgba=\"0.98 0.80 0.08 1\"/>
        <site name=\"tip\" pos=\"0 0 0.92\" size=\"0.04\"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name=\"cart_motor\" joint=\"slider\" gear=\"25\" ctrllimited=\"true\" ctrlrange=\"-1.5 1.5\"/>
  </actuator>
</mujoco>")

(define *double-pendulum-xml* "
<mujoco model=\"double_pendulum\">
  <option timestep=\"0.005\" gravity=\"0 0 -9.81\" integrator=\"RK4\"/>
  <worldbody>
    <geom name=\"floor\" type=\"plane\" size=\"4 4 0.1\" rgba=\"0.12 0.16 0.24 1\"/>
    <geom name=\"stand\" type=\"cylinder\" pos=\"0 -0.18 1.05\" size=\"0.05 1.05\" rgba=\"0.40 0.48 0.58 1\" contype=\"0\" conaffinity=\"0\"/>
    <geom name=\"pivot\" type=\"sphere\" pos=\"0 0 2.0\" size=\"0.07\" rgba=\"0.78 0.84 0.92 1\" contype=\"0\" conaffinity=\"0\"/>
    <body name=\"link1\" pos=\"0 0 2.0\">
      <joint name=\"j1\" type=\"hinge\" axis=\"0 1 0\" damping=\"0.02\"/>
      <geom name=\"g1\" type=\"capsule\" fromto=\"0 0 0 0 0 0.72\" size=\"0.04\" mass=\"0.6\" rgba=\"0.22 0.74 0.97 1\"/>
      <geom name=\"j1_bob\" type=\"sphere\" pos=\"0 0 0.72\" size=\"0.075\" mass=\"0.3\" rgba=\"0.65 0.55 0.98 1\"/>
      <body name=\"link2\" pos=\"0 0 0.72\">
        <joint name=\"j2\" type=\"hinge\" axis=\"0 1 0\" damping=\"0.01\"/>
        <geom name=\"g2\" type=\"capsule\" fromto=\"0 0 0 0 0 0.72\" size=\"0.035\" mass=\"0.5\" rgba=\"0.96 0.25 0.37 1\"/>
        <geom name=\"j2_bob\" type=\"sphere\" pos=\"0 0 0.72\" size=\"0.08\" mass=\"0.35\" rgba=\"0.98 0.80 0.08 1\"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name=\"m1\" joint=\"j1\" gear=\"10\" ctrllimited=\"true\" ctrlrange=\"-1 1\"/>
  </actuator>
</mujoco>")

;; ==================== PyTorch DARE-LQR Solver from MuJoCo Linearization ====================

(define (solve-dare-lqr A B Q R . rest)
  "Solve the Discrete-Time Algebraic Riccati Equation via value iteration in PyTorch tensors.\nReturns optimal state-feedback gain matrix K such that u = -K (x - x_target)."
  (let* ((iters (if (null? rest) 200 (car rest)))
         (AT (A 'transpose 0 1))
         (BT (B 'transpose 0 1)))
    (let loop ((k 0) (P Q))
      (if (>= k iters)
          (let* ((S  (+ R (@ BT (@ P B))))
                 (Sinv (linalg-inv S)))
            (@ Sinv (@ BT (@ P A))))
          (let* ((S  (+ R (@ BT (@ P B))))
                 (K  (@ (linalg-inv S) (@ BT (@ P A))))
                 (Pn (+ Q (@ AT (@ P (- A (@ B K)))))))
            (loop (+ k 1) Pn))))))

(define (compute-cartpole-lqr sim)
  (sim 'reset!)
  (sim 'set-qpos! '(0.0 0.0))
  (sim 'set-qvel! '(0.0 0.0))
  (sim 'set-ctrl! '(0.0))
  (sim 'forward!)
  (let* ((ab (sim 'transition-fd 1e-6 #t))
         (A  (car ab))
         (B  (cadr ab))
         (Q  (tensor '((12.0 0.0 0.0 0.0)
                       (0.0 80.0 0.0 0.0)
                       (0.0  0.0 4.0 0.0)
                       (0.0  0.0 0.0 8.0)) 'dtype 'float64))
         (R  (tensor '((1.5)) 'dtype 'float64)))
    (solve-dare-lqr A B Q R 250)))

;; ==================== Interactive Qt 6 Studio Window ====================

(define app (Application))
(define *has-humanoid?* (file-exists? ".opt/mujoco/model/humanoid/humanoid.xml"))

(define-class MuJoCoStudio (Window)
  (fields sim viewer lqr-K timer
          (mode 'cartpole)
          (lqr-on? #t)
          (paused? #f)
          (target-x 0.0)
          lbl-info lbl-target sl-target chk-lqr chk-pause chk-wire cb-model)

  (constructor ()
    (super 'init (format "LiTorch MuJoCo ~a Studio — PyTorch LQR + OpenGL 3D" (mj-version)) 1040 600)
    (self 'set-style!
          "QWidget { background: #0b1120; color: #e2e8f0; font-family: sans-serif; font-size: 13px; }
           QPushButton { background: #1e293b; border: 1px solid #334155; border-radius: 6px; padding: 6px 12px; color: #f8fafc; }
           QPushButton:hover { background: #334155; }
           QComboBox { background: #1e293b; border: 1px solid #334155; border-radius: 5px; padding: 4px 8px; }")

    (setq sim (MjSim *cartpole-xml*)
          lqr-K (compute-cartpole-lqr sim))
    (sim 'reset!)
    (sim 'set-qpos! '(0.0 0.22))
    (sim 'forward!)

    (setq viewer (MjViewer sim 750 560))
    (viewer 'set-orbit! 14.0 18.0 4.2 '(0.0 1.0 0.0))

    ;; Sidebar controls
    (let* ((title    (Label (format "MuJoCo ~a Control" (mj-version))))
           (hint     (Label "Mouse: Left=Orbit | Right=Pan | Wheel=Zoom"))
           (btn-poke (Button "Impulse Kick (Poke!)"))
           (btn-rst  (Button "Reset Simulation"))
           (btn-save (Button "Save 3D Snapshot PNG"))
           (sidebar  (VBox)))
      (setq cb-model   (if *has-humanoid?*
                           (ComboBox "Cart-Pole (PyTorch LQR)" "Double Pendulum" "MuJoCo Humanoid")
                           (ComboBox "Cart-Pole (PyTorch LQR)" "Double Pendulum"))
            chk-lqr    (CheckBox "PyTorch DARE-LQR Control")
            lbl-target (Label "Cart Target X: 0.00 m")
            sl-target  (Slider -150 150 0)
            chk-pause  (CheckBox "Pause Simulation")
            chk-wire   (CheckBox "Wireframe Mode")
            lbl-info   (Label "Ready."))

      (title 'set-style! "font-size: 16px; font-weight: bold; color: #38bdf8;")
      (hint  'set-style! "font-size: 11px; color: #94a3b8;")
      (lbl-info 'set-style! "font-family: monospace; font-size: 11px; color: #4ade80;")
      (chk-lqr 'set-checked! #t)

      (cb-model 'on-change (lambda (idx txt) (self 'switch-model! idx)))
      (chk-lqr  'on-toggle (lambda (b) (setq lqr-on? b)))
      (chk-pause 'on-toggle (lambda (b) (setq paused? b)))
      (chk-wire 'on-toggle (lambda (b) (viewer 'set-wireframe! b)))
      (sl-target 'on-change
        (lambda (v)
          (setq target-x (/ v 100.0))
          (lbl-target 'set-text! (format "Cart Target X: ~a m" target-x))))

      (btn-poke 'on-click (lambda () (self 'impulse-kick!)))
      (btn-rst  'on-click (lambda () (self 'reset-current!)))
      (btn-save 'on-click
        (lambda ()
          (viewer 'save! "/tmp/mujoco_demo_snapshot.png")
          (lbl-info 'set-text! "Saved /tmp/mujoco_demo_snapshot.png")))

      (sidebar 'set-spacing! 9)
      (sidebar 'set-margins! 12 12 12 12)
      (sidebar 'add title)
      (sidebar 'add hint)
      (sidebar 'add (Label "Physics Model:"))
      (sidebar 'add cb-model)
      (sidebar 'add chk-lqr)
      (sidebar 'add lbl-target)
      (sidebar 'add sl-target)
      (sidebar 'add btn-poke)
      (sidebar 'add btn-rst)
      (sidebar 'add chk-pause)
      (sidebar 'add chk-wire)
      (sidebar 'add btn-save)
      (sidebar 'add-stretch 1)
      (sidebar 'add lbl-info)

      (let ((root (HBox)))
        (root 'set-spacing! 8)
        (root 'set-margins! 8 8 8 8)
        (root 'add (field viewer 'scene) 4)
        (root 'add sidebar 1)
        (self 'set-layout! root)))

    (setq timer (Timer))
    (timer 'on-timeout (lambda ()
                         (when (not paused?)
                           (self 'step-sim!)))))

  (method (switch-model! idx)
    (cond
      ((= idx 0)
       (setq mode 'cartpole
             sim (MjSim *cartpole-xml*)
             lqr-K (compute-cartpole-lqr sim))
       (set-field! viewer 'sim sim)
       (viewer 'rebuild-scene!)
       (viewer 'set-orbit! 14.0 18.0 4.2 '(0.0 1.0 0.0)))
      ((= idx 1)
       (setq mode 'double-pendulum
             sim (MjSim *double-pendulum-xml*))
       (set-field! viewer 'sim sim)
       (viewer 'rebuild-scene!)
       (viewer 'set-orbit! 12.0 15.0 4.0 '(0.0 1.6 0.0)))
      ((and (= idx 2) *has-humanoid?*)
       (setq mode 'humanoid
             sim (MjSim ".opt/mujoco/model/humanoid/humanoid.xml"))
       (set-field! viewer 'sim sim)
       (viewer 'rebuild-scene!)
       (viewer 'set-orbit! 45.0 18.0 3.6 '(0.0 1.0 0.0))))
    (self 'reset-current!))

  (method (reset-current!)
    (sim 'reset!)
    (cond
      ((eq? mode 'cartpole)
       (sim 'set-qpos! '(0.0 0.22)))
      ((eq? mode 'double-pendulum)
       (sim 'set-qpos! '(2.45 -1.15))))
    (sim 'forward!)
    (viewer 'sync!))

  (method (impulse-kick!)
    (cond
      ((eq? mode 'cartpole)
       (let* ((v (sim 'qvel))
              (v0 ((v 'select 0 0) 'item))
              (v1 ((v 'select 0 1) 'item)))
         (sim 'set-qvel! (list v0 (+ v1 2.2)))))
      ((eq? mode 'double-pendulum)
       (let* ((v (sim 'qvel))
              (v0 ((v 'select 0 0) 'item))
              (v1 ((v 'select 0 1) 'item)))
         (sim 'set-qvel! (list (+ v0 3.0) (- v1 2.5)))))
      (else
       (let ((v (sim 'qvel)))
         (sim 'set-qvel! (+ v (* 0.35 (tensor-ones (v 'shape) 'dtype 'float64))))))))

  (method (step-sim!)
    (let ((u-val 0.0))
      (cond
        ((eq? mode 'cartpole)
         ;; Run 2 steps of 0.01s = 20ms (~50 FPS real-time)
         (for* (k 0 2)
           (if lqr-on?
               (let* ((q  (sim 'qpos))
                      (v  (sim 'qvel))
                      (x  (tensor (list (list (- ((q 'select 0 0) 'item) target-x))
                                        (list ((q 'select 0 1) 'item))
                                        (list ((v 'select 0 0) 'item))
                                        (list ((v 'select 0 1) 'item))) 'dtype 'float64))
                      (u  (- ((((@ lqr-K x) 'select 0 0) 'select 0 0) 'item)))
                      (uc (max -1.5 (min 1.5 u))))
                 (setq u-val uc)
                 (sim 'set-ctrl! (list uc)))
               (sim 'set-ctrl! '(0.0)))
           (sim 'step! 1)))
        ((eq? mode 'double-pendulum)
         (sim 'step! 4))
        (else
         (sim 'step! 4)))
      (viewer 'sync!)
      (let* ((q (sim 'qpos))
             (q0 ((q 'select 0 0) 'item))
             (q1 (if (> (sim 'nq) 1) ((q 'select 0 1) 'item) 0.0)))
        (lbl-info 'set-text!
          (format "t=~as  q0=~a  q1=~a\nu=~a  contacts=~a"
                  (/ (round (* (sim 'time) 100.0)) 100.0)
                  (/ (round (* q0 1000.0)) 1000.0)
                  (/ (round (* q1 1000.0)) 1000.0)
                  (/ (round (* u-val 100.0)) 100.0)
                  (length (sim 'contacts))))))))

;; ==================== Entrypoint ====================

(define studio (MuJoCoStudio))
(studio 'show)

(if *smoke?*
    (begin
      ;; Run 100 ticks (= 2.0 seconds of LQR Cart-Pole stabilization from 0.22 rad!)
      (for* (i 0 100) (studio 'step-sim!))
      (app 'process-events)
      (let* ((sim   (field studio 'sim))
             (q     (sim 'qpos))
             (angle (abs ((q 'select 0 1) 'item)))
             (out   "/tmp/mujoco_demo_frame.png"))
        ((field studio 'viewer) 'save! out)
        (assert-equal (< angle 0.03) #t "PyTorch DARE-LQR stabilized inverted pendulum")
        (println (format "PASS: mujoco_demo smoke-test | t=~as | final |angle|=~a rad | saved=~a"
                         (/ (round (* (sim 'time) 100.0)) 100.0)
                         (/ (round (* angle 10000.0)) 10000.0)
                         out)))
      (studio 'close)
      (app 'process-events))
    (begin
      ((field studio 'timer) 'start! 20)
      (println "LiTorch MuJoCo Studio running! Drag to orbit, click 'Impulse Kick' to test LQR recovery.")
      (app 'run)))
