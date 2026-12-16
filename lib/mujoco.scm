;; lib/mujoco.scm — LiTorch Object-Oriented MuJoCo Physics & Robotics Interface
;;
;; Load via: (import "mujoco")
;;
;; Backed by `build/liblitorch_mujoco.so` (Google DeepMind MuJoCo C SDK).
;; Provides:
;;   - `MjModel`  : MJCF/URDF/MJB model loading, introspection, actuator/joint ranges, geom metadata
;;   - `MjSim`    : High-speed stepping, PyTorch Tensor qpos/qvel/ctrl/sensors/kinematics,
;;                  Jacobians (`jac-body`, `jac-site`), dense mass matrix `M(q)`, Coriolis/gravity
;;                  `bias-forces`, active contacts, finite-difference LQR linearization (`transition-fd`),
;;                  and deterministic physics state snapshots (`get-state` / `set-state!`)
;;   - `MjViewer` : Hardware-accelerated Qt 6 + OpenGL 3.3 Core 3D viewer (`lib/gl3d.scm`)
;;                  that automatically renders every MuJoCo geom (`plane`, `sphere`, `box`,
;;                  `cylinder`, `capsule`, `ellipsoid`, `mesh`) with interactive Orbit/Pan/Zoom
;;                  and headless `->tensor` / `save!` capture.

(try mj-version
     (catch _
       (ffi-load-extension (or (resolve-load-path "build/liblitorch_mujoco.so")
                               "build/liblitorch_mujoco.so"))))

(define (%mj-is-xml-string? s)
  (and (string? s)
       (let ((len (string-length s)))
         (let loop ((i 0))
           (cond ((>= i len) #f)
                 ((let ((c (substring s i (+ i 1))))
                    (or (string=? c " ") (string=? c "\n") (string=? c "\r") (string=? c "\t")))
                  (loop (+ i 1)))
                 (else (string=? (substring s i (+ i 1)) "<")))))))

;; ==================== MjModel Class ====================

(define-class MjModel ()
  "Compiled MuJoCo physics model (`mjModel`) with introspection and name lookup."
  (fields handle info-cache)

  (constructor (source)
    "Load a MuJoCo model from an MJCF/URDF `.xml` file path, a `.mjb` binary path, or an inline MJCF XML string."
    (cond
      ((%mj-is-xml-string? source)
       (setq handle (mj-load-xml-string source)))
      ((and (string? source)
            (>= (string-length source) 4)
            (string=? (substring source (- (string-length source) 4) (string-length source)) ".mjb"))
       (setq handle (mj-load-binary source)))
      ((string? source)
       (setq handle (mj-load-xml source)))
      (else
       (setq handle source)))
    (setq info-cache (mj-model-info handle)))

  (method (info)        "Return `#dict` of model dimensions, timestep, and gravity." (mj-model-info handle))
  (method (nq)          "Number of generalized position coordinates." (dict-ref info-cache "nq"))
  (method (nv)          "Number of degrees of freedom (velocity coordinates)." (dict-ref info-cache "nv"))
  (method (nu)          "Number of actuators / control inputs." (dict-ref info-cache "nu"))
  (method (na)          "Number of actuator activation states." (dict-ref info-cache "na"))
  (method (nbody)       "Number of rigid bodies (including world body 0)." (dict-ref info-cache "nbody"))
  (method (njnt)        "Number of joints." (dict-ref info-cache "njnt"))
  (method (ngeom)       "Number of collision/visual geoms." (dict-ref info-cache "ngeom"))
  (method (nsite)       "Number of sites." (dict-ref info-cache "nsite"))
  (method (nsensordata) "Total length of `sensordata` vector." (dict-ref info-cache "nsensordata"))
  (method (nkey)        "Number of keyframes defined in the model." (dict-ref info-cache "nkey"))
  (method (timestep)    "Current integration timestep in seconds." (dict-ref (mj-model-info handle) "timestep"))

  (method (set-timestep! dt)
    "Set integration timestep `dt` in seconds."
    (mj-set-timestep! handle dt)
    (setq info-cache (mj-model-info handle))
    self)

  (method (set-gravity! gvec)
    "Set world gravity vector `[gx gy gz]` (list or 3-element tensor)."
    (mj-set-gravity! handle gvec)
    (setq info-cache (mj-model-info handle))
    self)

  (method (enable-energy! . rest)
    "Enable or disable potential/kinetic energy computation (`mjENBL_ENERGY`)."
    (let ((en (if (null? rest) #t (car rest))))
      (mj-enable-energy! handle en))
    self)

  (method (name->id obj-type name)
    "Look up integer ID for named object (`obj-type`: 'body, 'joint, 'geom, 'site, 'actuator, 'sensor, 'camera, 'key, 'tendon). Returns -1 if not found."
    (mj-name->id handle obj-type name))

  (method (id->name obj-type id)
    "Look up string name of object `id` (or #f if unnamed)."
    (mj-id->name handle obj-type id))

  (method (names obj-type)
    "Return list of all names for `obj-type` (e.g. 'body, 'joint, 'actuator, 'geom, 'site, 'sensor)."
    (mj-names handle obj-type))

  (method (ctrl-range . rest)
    "Return `[nu, 2]` tensor of actuator control limits (default `float32`)."
    (apply mj-ctrl-range handle rest))

  (method (jnt-range . rest)
    "Return `[njnt, 2]` tensor of joint limits (default `float32`)."
    (apply mj-jnt-range handle rest))

  (method (geoms)
    "Return list of geom descriptors: `(id name type body-id data-id (sx sy sz) (r g b a))`."
    (mj-geom-info handle))

  (method (mesh-data mesh-id)
    "Extract MuJoCo mesh asset `mesh-id` as `(list verts-[N,3]-f32 indices-[3F]-i64)`."
    (mj-mesh-data handle mesh-id))

  (method (save-binary! path)
    "Save compiled binary `.mjb` model to `path`."
    (mj-save-binary handle path)
    self)

  (method (make-sim)
    "Create a new `MjSim` simulation instance for this model."
    (MjSim self)))

;; ==================== MjSim Class ====================

(define-class MjSim ()
  "MuJoCo simulation state (`mjData`) paired with its `MjModel`, exposing PyTorch Tensor physics, kinematics, dynamics, and LQR linearization."
  (fields model data)

  (constructor (model-or-source)
    "Create an `MjSim` from an `MjModel`, an `.xml`/`.mjb` path, or an inline MJCF XML string."
    (setq model (if (is-a? model-or-source MjModel)
                    model-or-source
                    (MjModel model-or-source)))
    (setq data (mj-data-new (field model 'handle))))

  ;; ---- Model dimension shortcuts ----
  (method (nq)       (model 'nq))
  (method (nv)       (model 'nv))
  (method (nu)       (model 'nu))
  (method (timestep) (model 'timestep))

  ;; ---- Stepping & Kinematics / Dynamics ----
  (method (reset! . rest)
    "Reset simulation to initial state or optional keyframe ID (or keyframe name)."
    (if (null? rest)
        (mj-reset! data)
        (let* ((k (car rest))
               (kid (if (integer? k) k (model 'name->id 'key k))))
          (mj-reset! data kid)))
    self)

  (method (step! . rest)
    "Advance simulation by `nsteps` (default 1) MuJoCo timesteps in native C++."
    (let ((n (if (null? rest) 1 (car rest))))
      (mj-step! data n))
    self)

  (method (step1!)      "Run first half of `mj_step` (position/velocity-dependent stage)." (mj-step1! data) self)
  (method (step2!)      "Run second half of `mj_step` (control/acceleration & integration)." (mj-step2! data) self)
  (method (forward!)    "Compute forward dynamics & kinematics without advancing time." (mj-forward! data) self)
  (method (inverse!)    "Compute inverse dynamics (`qfrc-inverse` from current `qpos`, `qvel`, `qacc`)." (mj-inverse! data) self)
  (method (kinematics!) "Compute forward kinematics only." (mj-kinematics! data) self)

  ;; ---- Time & Energy ----
  (method (time)         "Current simulation time in seconds." (mj-time data))
  (method (set-time! t)  "Set simulation clock in seconds." (mj-set-time! data t) self)
  (method (energy)       "Return `(list potential-energy kinetic-energy)` (call `(model 'enable-energy! #t)` first)." (mj-energy data))

  ;; ---- Generalized State & Controls (PyTorch Tensors) ----
  (method (qpos . rest)        "Return `[nq]` generalized position tensor (optional dtype `'float32` / `'float64`)." (apply mj-qpos data rest))
  (method (set-qpos! v)        "Set `qpos` from a Tensor or list of length `nq`." (mj-set-qpos! data v) self)
  (method (qvel . rest)        "Return `[nv]` generalized velocity tensor." (apply mj-qvel data rest))
  (method (set-qvel! v)        "Set `qvel` from a Tensor or list of length `nv`." (mj-set-qvel! data v) self)
  (method (qacc . rest)        "Return `[nv]` generalized acceleration tensor." (apply mj-qacc data rest))
  (method (ctrl . rest)        "Return `[nu]` actuator control tensor." (apply mj-ctrl data rest))
  (method (set-ctrl! v)        "Set all `nu` actuator controls from a Tensor, list, or scalar (if `nu=1`)." (mj-set-ctrl! data v) self)
  (method (set-actuator! id-or-name val)
    "Set a single actuator control by integer index or actuator name."
    (let ((idx (if (integer? id-or-name) id-or-name (model 'name->id 'actuator id-or-name))))
      (when (< idx 0) (error "MjSim.set-actuator!: unknown actuator" id-or-name))
      (mj-set-ctrl-at! data idx val))
    self)

  (method (qfrc-applied . rest)     "Return `[nv]` externally applied generalized forces." (apply mj-qfrc-applied data rest))
  (method (set-qfrc-applied! v)     "Set `[nv]` externally applied generalized forces." (mj-set-qfrc-applied! data v) self)
  (method (xfrc-applied . rest)     "Return `[nbody, 6]` externally applied Cartesian wrenches." (apply mj-xfrc-applied data rest))
  (method (set-xfrc-applied! v)     "Set `[nbody, 6]` externally applied Cartesian wrenches." (mj-set-xfrc-applied! data v) self)
  (method (qfrc-bias . rest)        "Return `[nv]` Coriolis + centrifugal + gravity bias forces `C(q,qdot) + g(q)`." (apply mj-qfrc-bias data rest))
  (method (qfrc-inverse . rest)     "Return `[nv]` inverse dynamics torque vector." (apply mj-qfrc-inverse data rest))
  (method (sensordata . rest)       "Return `[nsensordata]` sensor reading tensor." (apply mj-sensordata data rest))

  ;; ---- World-Frame Kinematics ----
  (method (xpos . rest)        "Return `[nbody, 3]` body world positions." (apply mj-xpos data rest))
  (method (xquat . rest)       "Return `[nbody, 4]` body world quaternions `(w,x,y,z)`." (apply mj-xquat data rest))
  (method (xmat . rest)        "Return `[nbody, 3, 3]` body world rotation matrices." (apply mj-xmat data rest))
  (method (cvel . rest)        "Return `[nbody, 6]` body spatial velocities." (apply mj-cvel data rest))
  (method (subtree-com . rest) "Return `[nbody, 3]` subtree centers of mass." (apply mj-subtree-com data rest))
  (method (geom-xpos . rest)   "Return `[ngeom, 3]` geom world positions." (apply mj-geom-xpos data rest))
  (method (geom-xmat . rest)   "Return `[ngeom, 3, 3]` geom world rotation matrices." (apply mj-geom-xmat data rest))
  (method (site-xpos . rest)   "Return `[nsite, 3]` site world positions." (apply mj-site-xpos data rest))
  (method (site-xmat . rest)   "Return `[nsite, 3, 3]` site world rotation matrices." (apply mj-site-xmat data rest))

  ;; Name-aware pose lookups
  (method (body-pos id-or-name . rest)
    "Return `[3]` world position tensor of body (by int ID or name)."
    (let ((id (if (integer? id-or-name) id-or-name (model 'name->id 'body id-or-name))))
      (when (< id 0) (error "MjSim.body-pos: unknown body" id-or-name))
      ((apply mj-xpos data rest) 'select 0 id)))

  (method (site-pos id-or-name . rest)
    "Return `[3]` world position tensor of site (by int ID or name)."
    (let ((id (if (integer? id-or-name) id-or-name (model 'name->id 'site id-or-name))))
      (when (< id 0) (error "MjSim.site-pos: unknown site" id-or-name))
      ((apply mj-site-xpos data rest) 'select 0 id)))

  (method (geom-pos id-or-name . rest)
    "Return `[3]` world position tensor of geom (by int ID or name)."
    (let ((id (if (integer? id-or-name) id-or-name (model 'name->id 'geom id-or-name))))
      (when (< id 0) (error "MjSim.geom-pos: unknown geom" id-or-name))
      ((apply mj-geom-xpos data rest) 'select 0 id)))

  ;; ---- Robotics, Dynamics, Contacts & Linearization ----
  (method (jac-body id-or-name . rest)
    "Return `(list Jp-[3,nv] Jr-[3,nv])` translational & rotational Jacobians for a body."
    (let ((id (if (integer? id-or-name) id-or-name (model 'name->id 'body id-or-name))))
      (when (< id 0) (error "MjSim.jac-body: unknown body" id-or-name))
      (apply mj-jac-body data id rest)))

  (method (jac-site id-or-name . rest)
    "Return `(list Jp-[3,nv] Jr-[3,nv])` translational & rotational Jacobians for a site."
    (let ((id (if (integer? id-or-name) id-or-name (model 'name->id 'site id-or-name))))
      (when (< id 0) (error "MjSim.jac-site: unknown site" id-or-name))
      (apply mj-jac-site data id rest)))

  (method (mass-matrix . rest)
    "Return `[nv, nv]` dense joint-space inertia matrix `M(q)`."
    (apply mj-full-mass-matrix data rest))

  (method (contacts)
    "Return list of active contacts: `(geom1 geom2 dist (px py pz) (nx ny nz))`."
    (mj-contacts data))

  (method (transition-fd . rest)
    "Compute finite-difference discrete transition Jacobians `(list A B)` via `mjd_transitionFD`.\nOptional `[eps=1e-6] [centered?=#t]`."
    (apply mj-transition-fd data rest))

  (method (get-state)
    "Capture full deterministic physics state (`mjSTATE_FULLPHYSICS`) as a 1D float64 tensor."
    (mj-get-state data))

  (method (set-state! state-tensor)
    "Restore full deterministic physics state from a tensor returned by `get-state`."
    (mj-set-state! data state-tensor)
    self))

;; ==================== MjViewer (Qt 6 + OpenGL 3.3 Core 3D Renderer) ====================

;; MuJoCo Z-up -> OpenGL Y-up proper rotation matrix C in SO(3): (x, y, z)_mj -> (x, z, -y)_gl
(define %mj-zup->yup
  ((tensor '((1.0  0.0  0.0)
             (0.0  0.0  1.0)
             (0.0 -1.0  0.0))) 'to 'float32))

;; Align gl3d's Y-up primitives (cylinder, plane) onto MuJoCo's Z-up geom local axis: Rx(+90 deg)
(define %mj-y->z-local
  ((tensor '((1.0  0.0  0.0)
             (0.0  0.0 -1.0)
             (0.0  1.0  0.0))) 'to 'float32))

(define (%mj-make-capsule radius half-len)
  ;; Build a smooth MuJoCo Z-axis capsule (radius r, cylinder half-length hl) by combining
  ;; an open cylinder + two hemispherical caps along local +/-Z.
  (let* ((seg 24)
         (rings 8)
         (cols (+ seg 1))
         (theta (tensor-linspace 0.0 (* 2.0 3.141592653589793) cols))
         ;; Latitude phi from 0 (+Z pole) to pi (-Z pole) with equator split at +/- half-len
         (phi-top (tensor-linspace 0.0 (* 0.5 3.141592653589793) (+ rings 1)))
         (phi-bot (tensor-linspace (* 0.5 3.141592653589793) 3.141592653589793 (+ rings 1)))
         (phi (tensor-cat (list phi-top phi-bot) 0))
         (z-off (tensor-cat (list (tensor-full (list (+ rings 1)) half-len)
                                  (tensor-full (list (+ rings 1)) (- half-len))) 0))
         (rows (* 2 (+ rings 1)))
         (pp ((phi 'unsqueeze 1) 'expand (list rows cols)))
         (tt ((theta 'unsqueeze 0) 'expand (list rows cols)))
         (zo ((z-off 'unsqueeze 1) 'expand (list rows cols)))
         (sp (sin pp))
         (nx (* sp (cos tt)))
         (ny (* sp (sin tt)))
         (nz (cos pp))
         (vx (* nx radius))
         (vy (* ny radius))
         (vz (+ (* nz radius) zo))
         (verts   ((tensor-stack (list vx vy vz) 2) 'reshape '(-1 3)))
         (normals ((tensor-stack (list nx ny nz) 2) 'reshape '(-1 3)))
         (uu (((tensor-linspace 0.0 1.0 cols) 'unsqueeze 0) 'expand (list rows cols)))
         (vv (((tensor-linspace 0.0 1.0 rows) 'unsqueeze 1) 'expand (list rows cols)))
         (uvs ((tensor-stack (list uu vv) 2) 'reshape '(-1 2)))
         (idx (%gl3d-grid-indices rows cols #f)))
    (mesh-make (verts 'to 'float32) (normals 'to 'float32) (uvs 'to 'float32) idx)))

(define (%mj-make-geom-matrix pos-mj rmat-mj local-rot scale-xyz)
  ;; Build [4, 4] float32 OpenGL model matrix for a MuJoCo geom:
  ;;   R_gl = C * R_mj * local_rot * diag(scale_xyz)
  ;;   t_gl = C * pos_mj
  (let* ((R-base (@ %mj-zup->yup rmat-mj))
         (R1 (if local-rot (@ R-base local-rot) R-base))
         (R2 (if scale-xyz
                 (* R1 ((tensor (list scale-xyz)) 'to 'float32))
                 R1))
         (t-gl (@ %mj-zup->yup (pos-mj 'reshape '(3 1))))
         (top  (tensor-cat (list R2 t-gl) 1))
         (bot  ((tensor '((0.0 0.0 0.0 1.0))) 'to 'float32)))
    (tensor-cat (list top bot) 0)))

(define-class MjViewer ()
  "Hardware-accelerated Qt 6 + OpenGL 3.3 Core 3D viewer for any `MjSim` simulation.\nEmbeds directly into Qt 6 layouts via `(viewer 'scene)` or opens standalone via `(viewer 'show)`."
  (fields sim scene (win #f) (geom-entries '()))

  (constructor (simulation . rest)
    "Create an `MjViewer`: `(MjViewer sim [width=760] [height=540])`."
    (import "gl3d")
    (let ((w (if (>= (length rest) 1) (car rest) 760))
          (h (if (>= (length rest) 2) (cadr rest) 540)))
      (setq sim simulation
            scene (Scene3D w h))
      (scene 'set-bg! "#0d1321")
      (scene 'set-orbit! 42.0 24.0 4.5 '(0.0 0.5 0.0))
      (scene 'set-light! '(5.0 9.0 6.0) '(1.0 0.98 0.94) 0.28 0.48 48.0)
      (self 'rebuild-scene!)
      (self 'sync!)))

  (method (rebuild-scene!)
    "Create 3D meshes in `Scene3D` for every geom in `(sim 'model)`."
    (scene 'clear!)
    (setq geom-entries '())
    (let* ((mdl   (field sim 'model))
           (geoms (mdl 'geoms))
           (has-plane #f))
      (for-each
        (lambda (g)
          (let* ((gid    (list-ref g 0))
                 (gtype  (list-ref g 2))
                 (dataid (list-ref g 4))
                 (sz     (list-ref g 5))
                 (rgba   (list-ref g 6))
                 (sx     (car sz)) (sy (cadr sz)) (sz2 (caddr sz))
                 ;; Ensure visible default alpha/color if model left it near-black/zero
                 (col    (if (< (list-ref rgba 3) 0.05) '(0.75 0.78 0.85 1.0) rgba)))
            (cond
              ((eq? gtype 'plane)
               (setq has-plane #t)
               (let* ((pw (if (> sx 0.01) (* 2.0 sx) 14.0))
                      (pd (if (> sy 0.01) (* 2.0 sy) 14.0))
                      (oid (scene 'add-mesh! (mesh-plane pw pd 4 4) 'color col)))
                 (scene 'add-grid! (* 0.5 (min pw 12.0)) 0.5 "#2a3952")
                 (setq geom-entries (cons (list gid oid %mj-y->z-local #f) geom-entries))))

              ((eq? gtype 'sphere)
               (let ((oid (scene 'add-mesh! (mesh-sphere (max 0.005 sx) 16 24) 'color col)))
                 (setq geom-entries (cons (list gid oid #f #f) geom-entries))))

              ((eq? gtype 'ellipsoid)
               (let ((oid (scene 'add-mesh! (mesh-sphere 1.0 16 24) 'color col)))
                 (setq geom-entries (cons (list gid oid #f (list (max 0.005 sx) (max 0.005 sy) (max 0.005 sz2)))
                                          geom-entries))))

              ((eq? gtype 'box)
               (let ((oid (scene 'add-mesh! (mesh-cube 2.0) 'color col)))
                 (setq geom-entries (cons (list gid oid #f (list (max 0.002 sx) (max 0.002 sy) (max 0.002 sz2)))
                                          geom-entries))))

              ((eq? gtype 'cylinder)
               (let ((oid (scene 'add-mesh! (mesh-cylinder (max 0.005 sx) (* 2.0 (max 0.005 sy)) 24 #t) 'color col)))
                 (setq geom-entries (cons (list gid oid %mj-y->z-local #f) geom-entries))))

              ((eq? gtype 'capsule)
               (let ((oid (scene 'add-mesh! (%mj-make-capsule (max 0.005 sx) (max 0.002 sy)) 'color col)))
                 (setq geom-entries (cons (list gid oid #f #f) geom-entries))))

              ((and (eq? gtype 'mesh) (>= dataid 0))
               (let* ((md (mdl 'mesh-data dataid))
                      (m  (mesh-make (car md) #f #f (cadr md)))
                      (oid (scene 'add-mesh! m 'color col)))
                 (setq geom-entries (cons (list gid oid #f #f) geom-entries)))))))
        geoms)
      (when (not has-plane)
        (scene 'add-grid! 5.0 0.5 "#25324a")))
    (setq geom-entries (reverse geom-entries))
    self)

  (method (sync!)
    "Update all 3D geom transforms in `Scene3D` from the current MuJoCo simulation pose."
    (let ((gpos (sim 'geom-xpos 'float32))
          (gmat (sim 'geom-xmat 'float32)))
      (for-each
        (lambda (e)
          (let* ((gid (list-ref e 0))
                 (oid (list-ref e 1))
                 (lrot (list-ref e 2))
                 (lscl (list-ref e 3))
                 (M (%mj-make-geom-matrix (gpos 'select 0 gid) (gmat 'select 0 gid) lrot lscl)))
            (scene 'set-matrix! oid M)))
        geom-entries))
    self)

  (method (set-orbit! yaw pitch dist . rest)
    "Set viewer camera orbit `(yaw pitch dist [target])` in OpenGL Y-up coordinates."
    (apply scene 'set-orbit! yaw pitch dist rest)
    self)

  (method (set-wireframe! b) "Toggle wireframe mode." (scene 'set-wireframe! b) self)
  (method (->tensor)         "Capture current 3D frame as `[H, W, 4]` uint8 RGBA PyTorch tensor." (scene '->tensor))
  (method (save! path)       "Save current 3D frame to image file (e.g. PNG)." (scene 'save! path))

  (method (show . rest)
    "Show the viewer inside a standalone top-level Qt 6 Window (optional title string)."
    (let ((title (if (null? rest) "LiTorch MuJoCo 3D Viewer" (car rest))))
      (when (not win)
        (setq win (Window title (scene 'width) (scene 'height)))
        (win 'set-layout! (VBox scene)))
      (win 'show)
      self))

  (method (close)
    "Close standalone viewer window if open."
    (when win (win 'close))
    self))
