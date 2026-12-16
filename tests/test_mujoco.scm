;; tests/test_mujoco.scm — MuJoCo Physics, Dynamics, Linearization & 3D Viewer Test Suite

(println "=== Running test_mujoco.scm ===")

(import "mujoco")

(println "MuJoCo version:" (mj-version))
(assert-equal (> (string-length (mj-version)) 0) #t "mj-version non-empty")

;; ==================== 1. Inline MJCF Cart-Pole Model ====================

(define cartpole-xml "
<mujoco model=\"cartpole\">
  <option timestep=\"0.005\" gravity=\"0 0 -9.81\" integrator=\"implicitfast\"/>
  <worldbody>
    <light pos=\"0 -2 4\" dir=\"0 0.4 -1\"/>
    <geom name=\"floor\" type=\"plane\" size=\"4 4 0.1\" rgba=\"0.14 0.18 0.26 1\"/>
    <geom name=\"rail\" type=\"capsule\" fromto=\"-2 0 1 2 0 1\" size=\"0.025\" rgba=\"0.55 0.62 0.72 1\" contype=\"0\" conaffinity=\"0\"/>
    <body name=\"cart\" pos=\"0 0 1\">
      <joint name=\"slider\" type=\"slide\" axis=\"1 0 0\" range=\"-1.8 1.8\" limited=\"true\"/>
      <geom name=\"cart_geom\" type=\"box\" size=\"0.18 0.12 0.08\" mass=\"1.0\" rgba=\"0.22 0.74 0.97 1\"/>
      <body name=\"pole\" pos=\"0 0 0\">
        <joint name=\"hinge\" type=\"hinge\" axis=\"0 1 0\"/>
        <geom name=\"pole_geom\" type=\"capsule\" fromto=\"0 0 0 0 0 0.85\" size=\"0.035\" mass=\"0.25\" rgba=\"0.96 0.25 0.37 1\"/>
        <site name=\"tip\" pos=\"0 0 0.85\" size=\"0.05\"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name=\"slide_motor\" joint=\"slider\" gear=\"15\" ctrllimited=\"true\" ctrlrange=\"-1 1\"/>
  </actuator>
  <sensor>
    <jointpos name=\"cart_pos\" joint=\"slider\"/>
    <jointpos name=\"pole_angle\" joint=\"hinge\"/>
  </sensor>
  <keyframe>
    <key name=\"tilted\" qpos=\"0.1 0.25\" qvel=\"0 0\"/>
  </keyframe>
</mujoco>")

(define model (MjModel cartpole-xml))
(assert-equal (model 'nq) 2 "cartpole nq = 2")
(assert-equal (model 'nv) 2 "cartpole nv = 2")
(assert-equal (model 'nu) 1 "cartpole nu = 1")
(assert-equal (model 'nsite) 1 "cartpole nsite = 1")
(assert-equal (model 'nsensordata) 2 "cartpole nsensordata = 2")
(assert-equal (model 'nkey) 1 "cartpole nkey = 1")
(assert-equal (>= (model 'name->id 'body "pole") 0) #t "lookup body 'pole'")
(assert-equal (model 'id->name 'actuator 0) "slide_motor" "lookup actuator 0 name")
(assert-equal ((model 'ctrl-range) 'shape) '(1 2) "ctrl-range shape")

;; Binary .mjb save & reload round-trip
(model 'save-binary! "/tmp/litorch_test_cartpole.mjb")
(let ((m2 (MjModel "/tmp/litorch_test_cartpole.mjb")))
  (assert-equal (m2 'nq) 2 "binary .mjb reload nq = 2")
  (assert-equal (m2 'nu) 1 "binary .mjb reload nu = 1"))

;; ==================== 2. Stepping, Energy Conservation & Sensors ====================

(model 'enable-energy! #t)
(define sim (model 'make-sim))
(sim 'reset! "tilted")
(assert-equal (< (abs (- (((sim 'qpos) 'select 0 1) 'item) 0.25)) 1e-6) #t "reset to keyframe 'tilted'")
(assert-equal (< (abs (- (((sim 'sensordata) 'select 0 1) 'item) 0.25)) 1e-6) #t "sensor reads pole angle")

(let* ((e0 (sim 'energy))
       (et0 (+ (car e0) (cadr e0))))
  (sim 'step! 200) ;; 1.0 second free fall/swing
  (let* ((e1 (sim 'energy))
         (et1 (+ (car e1) (cadr e1))))
    (assert-equal (> (sim 'time) 0.99) #t "sim time advanced to ~1.0s")
    (assert-equal (< (abs (- et1 et0)) 0.15) #t "implicitfast approximately conserves total energy")))

;; ==================== 3. Jacobians, Mass Matrix, Bias Forces & Linearization ====================

(sim 'reset!)
(sim 'set-qpos! '(0.0 0.1))
(sim 'set-qvel! '(0.0 0.0))
(sim 'forward!)

;; Verify site Jacobian Jp against finite difference of site-pos
(let* ((jacs (sim 'jac-site "tip"))
       (Jp   (car jacs))
       (p0   (sim 'site-pos "tip"))
       (eps  1e-5))
  (assert-equal (Jp 'shape) '(3 2) "site Jp shape is [3, nv]")
  (sim 'set-qpos! (list 0.0 (+ 0.1 eps)))
  (sim 'forward!)
  (let* ((p1    (sim 'site-pos "tip"))
         (fd    (/ (- p1 p0) eps))
         (jcol1 (Jp 'select 1 1))
         (err   (((( - fd jcol1) 'abs) 'max) 'item)))
    (assert-equal (< err 1e-4) #t "analytical site Jacobian matches finite difference")))

;; Dense joint-space mass matrix M(q) is symmetric & positive definite
(let* ((M (sim 'mass-matrix))
       (asym (((( - M (M 'transpose 0 1)) 'abs) 'max) 'item)))
  (assert-equal (M 'shape) '(2 2) "mass matrix shape [2, 2]")
  (assert-equal (< asym 1e-10) #t "mass matrix is symmetric")
  (assert-equal (> (((M 'select 0 0) 'select 0 0) 'item) 1.0) #t "cart+pole inertia > 1.0"))

;; Finite-difference transition matrices (A, B) for discrete LQR control
(sim 'reset!)
(let* ((ab (sim 'transition-fd))
       (A  (car ab))
       (B  (cadr ab)))
  (assert-equal (A 'shape) '(4 4) "transition-fd A shape [4, 4]")
  (assert-equal (B 'shape) '(4 1) "transition-fd B shape [4, 1]")
  (assert-equal (> (((B 'abs) 'max) 'item) 1e-3) #t "control input sensitivity B non-zero"))

;; ==================== 4. Deterministic State Snapshot / Restore ====================

(sim 'reset! "tilted")
(sim 'set-ctrl! '(0.35))
(sim 'step! 25)
(define snap (sim 'get-state))
(sim 'step! 40)
(define qpos-run1 (sim 'qpos))

(sim 'set-state! snap)
(sim 'set-ctrl! '(0.35))
(sim 'step! 40)
(define qpos-run2 (sim 'qpos))
(assert-equal (< ((((- qpos-run1 qpos-run2) 'abs) 'max) 'item) 1e-12) #t
              "state snapshot/restore is bit-exact deterministic")

;; ==================== 5. Contacts Detection (Falling Sphere on Floor) ====================

(define drop-xml "
<mujoco model=\"drop\">
  <option timestep=\"0.005\"/>
  <worldbody>
    <geom name=\"ground\" type=\"plane\" size=\"3 3 0.1\"/>
    <body name=\"ball\" pos=\"0 0 0.5\">
      <freejoint/>
      <geom name=\"ball_geom\" type=\"sphere\" size=\"0.12\" mass=\"1.0\"/>
    </body>
  </worldbody>
</mujoco>")

(let ((dsim (MjSim drop-xml)))
  (assert-equal (length (dsim 'contacts)) 0 "no contacts initially in midair")
  (dsim 'step! 200) ;; 1.0 s -> ball lands on ground plane
  (assert-equal (> (length (dsim 'contacts)) 0) #t "ball generates ground contact after falling"))

;; ==================== 6. Qt 6 + OpenGL 3.3 Core MjViewer 3D Rendering ====================

(import "gl3d")
(define app (Application))
(sim 'reset! "tilted")
(define viewer (MjViewer sim 480 360))
(viewer 'set-orbit! 18.0 18.0 3.2 '(0.0 1.0 0.0))
(viewer 'show "MuJoCo Test Viewer")
(app 'process-events)

(define frame (viewer '->tensor))
(assert-equal (= (length (frame 'shape)) 3) #t "MjViewer ->tensor is 3D RGBA")
(assert-equal (= (list-ref (frame 'shape) 2) 4) #t "MjViewer ->tensor has 4 channels")
(assert-equal (viewer 'save! "/tmp/litorch_test_mujoco.png") #t "MjViewer save! PNG succeeds")
(viewer 'close)
(app 'process-events)

;; Optional check on bundled MuJoCo Humanoid XML if present
(when (file-exists? ".opt/mujoco/model/humanoid/humanoid.xml")
  (let ((hsim (MjSim ".opt/mujoco/model/humanoid/humanoid.xml")))
    (hsim 'step! 10)
    (assert-equal (> (hsim 'nq) 20) #t "bundled MuJoCo Humanoid loaded & stepped cleanly")))

(println "=== test_mujoco.scm PASSED ===")
