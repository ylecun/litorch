;; 3D Graphics Library (`lib/gl3d.scm`) Test Suite
;; Runs headlessly with QT_QPA_PLATFORM=offscreen (uses automatic software Z-buffer fallback
;; when GLX/EGL is unavailable, or hardware OpenGL 3.3 Core when a display is present).

(println "=== Running test_gl3d.scm ===")

(import "gl3d")

(define app (Application))

;; 1. Procedural mesh generators
(let ((cube (mesh-cube 2.0)))
  (assert-equal (mesh? cube) #t "mesh-cube returns mesh")
  (assert-equal ((mesh-vertices cube) 'shape) '(24 3) "cube has 24 vertices")
  (assert-equal ((mesh-normals cube) 'shape) '(24 3) "cube has 24 normals")
  (assert-equal ((mesh-uvs cube) 'shape) '(24 2) "cube has 24 uvs")
  (assert-equal ((mesh-indices cube) 'shape) '(36) "cube has 36 indices (12 tris)"))

(let ((plane (mesh-plane 4.0 4.0 4 4)))
  (assert-equal ((mesh-vertices plane) 'shape) '(25 3) "4x4 plane has 25 vertices")
  (assert-equal ((mesh-indices plane) 'shape) '(96) "4x4 plane has 96 indices"))

(let* ((sph (mesh-sphere 1.5 12 18))
       (n   (mesh-normals sph))
       (nlen (sqrt (tensor-sum (* n n) 1))))
  (assert-equal ((mesh-vertices sph) 'shape) (list (* 13 19) 3) "sphere vertex count")
  (assert-equal (< (abs (- ((nlen 'min) 'item) 1.0)) 1e-4) #t "sphere normals unit min")
  (assert-equal (< (abs (- ((nlen 'max) 'item) 1.0)) 1e-4) #t "sphere normals unit max"))

(let ((cyl (mesh-cylinder 0.5 2.0 16 #t))
      (cyl-open (mesh-cylinder 0.5 2.0 16 #f)))
  (assert-equal (> (car ((mesh-vertices cyl) 'shape))
                   (car ((mesh-vertices cyl-open) 'shape))) #t "capped cylinder has extra cap verts"))

(let* ((tor (mesh-torus 1.2 0.35 20 12))
       (n (mesh-normals tor))
       (nlen (sqrt (tensor-sum (* n n) 1))))
  (assert-equal ((mesh-vertices tor) 'shape) (list (* 21 13) 3) "torus vertex count")
  (assert-equal (< (abs (- ((nlen 'mean) 'item) 1.0)) 1e-4) #t "torus normals unit length"))

;; 2. Heightfield surface & colormaps
(let* ((x (tensor-linspace -3.0 3.0 24))
       (z (tensor-linspace -3.0 3.0 20))
       (xx ((x 'unsqueeze 0) 'expand '(20 24)))
       (zz ((z 'unsqueeze 1) 'expand '(20 24)))
       (r  (sqrt (+ (* xx xx) (* zz zz) 1e-4)))
       (h  (/ (sin (* r 2.5)) (+ r 0.5)))
       (surf (mesh-surface h -3.0 3.0 -3.0 3.0 'viridis))
       (cols (mesh-colors surf)))
  (assert-equal ((mesh-vertices surf) 'shape) '(480 3) "surface vertex count")
  (assert-equal (cols 'shape) '(480 3) "surface vertex colors shape")
  (assert-equal (>= ((cols 'min) 'item) -1e-5) #t "colormap min >= 0")
  (assert-equal (<= ((cols 'max) 'item) 1.0001) #t "colormap max <= 1"))

;; 3. Wavefront .obj loader (quad + triangles, automatic smooth normals)
(let ((obj-path "/tmp/litorch_test_pyramid.obj"))
  (write-file obj-path
              (string-append
                "# Simple pyramid\n"
                "v -1.0 0.0 -1.0\n"
                "v  1.0 0.0 -1.0\n"
                "v  1.0 0.0  1.0\n"
                "v -1.0 0.0  1.0\n"
                "v  0.0 1.5  0.0\n"
                "f 1 2 3 4\n"
                "f 1 2 5\n"
                "f 2 3 5\n"
                "f 3 4 5\n"
                "f 4 1 5\n"))
  (let* ((m (mesh-load-obj obj-path))
         (n (mesh-normals m))
         (nlen (sqrt (tensor-sum (* n n) 1))))
    (assert-equal (mesh? m) #t "mesh-load-obj returns mesh")
    (assert-equal ((mesh-vertices m) 'shape) '(5 3) "OBJ vertex count")
    ;; 1 quad (2 tris) + 4 side tris = 6 tris = 18 indices
    (assert-equal ((mesh-indices m) 'shape) '(18) "OBJ triangulated index count")
    (assert-equal (< (abs (- ((nlen 'mean) 'item) 1.0)) 1e-3) #t "OBJ auto-computed unit normals")))

;; 4. 4x4 homogeneous transform matrices
(let* ((T (mat4-translate 1.0 2.0 3.0))
       (R (mat4-rotate-y 90.0))
       (S (mat4-scale 2.0))
       (M (mat4-mul T R S))
       (p ((tensor '((1.0) (0.0) (0.0) (1.0))) 'to 'float32))
       (q (@ M p)))
  ;; Scale (1,0,0)->(2,0,0), rotateY +90deg -> (0,0,-2), translate +(1,2,3) -> (1,2,1)
  (assert-equal (< (abs (- (((q 'select 0 0) 'select 0 0) 'item) 1.0)) 1e-4) #t "mat4 X")
  (assert-equal (< (abs (- (((q 'select 0 1) 'select 0 0) 'item) 2.0)) 1e-4) #t "mat4 Y")
  (assert-equal (< (abs (- (((q 'select 0 2) 'select 0 0) 'item) 1.0)) 1e-4) #t "mat4 Z"))

;; 5. Scene3D embedded inside Qt 6 Window + VBox + Controls
(define win (Window "LiTorch 3D Test" 480 360))
(define scene (Scene3D 480 360))
(assert-equal (is-a? scene Scene3D) #t "scene is-a Scene3D")
(assert-equal (is-a? scene Widget) #t "scene is-a Widget")

(define lbl (Label "3D Viewport Active"))
(win 'set-layout! (VBox lbl scene))

(scene 'set-bg! "#0f172a")
(scene 'set-orbit! 35.0 28.0 7.5 '(0 0.3 0))
(scene 'set-perspective! 45.0 0.1 100.0)
(scene 'set-light! '(6.0 9.0 7.0) '(1.0 0.98 0.94) 0.25 0.5 48.0)

;; Add ground grid & RGB axes
(define grid-id (scene 'add-grid! 4.0 1.0 "#334155"))
(define axes-id (scene 'add-axes! 2.0))

;; Add procedural checkerboard texture onto a cube
(define checker
  (let* ((u (tensor-arange 0 32 1))
         (uu ((u 'unsqueeze 0) 'expand '(32 32)))
         (vv ((u 'unsqueeze 1) 'expand '(32 32)))
         (pat (tensor-clamp (floor (+ (sin (* uu 0.8)) (sin (* vv 0.8)))) 0.0 1.0))
         (r (+ 0.2 (* 0.75 pat)))
         (g (+ 0.35 (* 0.55 (- 1.0 pat))))
         (b (+ 0.75 (* 0.2 pat))))
    ((tensor-stack (list r g b) 2) 'to 'float32)))

(define cube-id (scene 'add-mesh! (mesh-cube 1.3)
                       'pos '(-1.8 0.75 0.5)
                       'rot '(15 35 0)
                       'texture checker))
(define sphere-id (scene 'add-mesh! (mesh-sphere 0.85 20 28)
                         'color "#f72585"
                         'pos '(1.7 0.95 0.6)))
(define torus-id (scene 'add-mesh! (mesh-torus 0.95 0.30 32 20)
                        'color "#4cc9f0"
                        'pos '(0.0 1.2 -1.4)
                        'rot '(55 20 0)))

;; Add a wave heightfield surface
(define (make-wave phase)
  (let* ((xs (tensor-linspace -3.2 3.2 28))
         (zs (tensor-linspace -3.2 3.2 28))
         (xx ((xs 'unsqueeze 0) 'expand '(28 28)))
         (zz ((zs 'unsqueeze 1) 'expand '(28 28)))
         (rr (sqrt (+ (* xx xx) (* zz zz) 0.05))))
    (- (* 0.45 (cos (- (* rr 2.2) phase)) (/ 1.0 (+ 1.0 (* 0.15 rr)))) 0.65)))

(define surf-id (scene 'add-surface! (make-wave 0.0)
                       'x-min -3.2 'x-max 3.2
                       'z-min -3.2 'z-max 3.2
                       'colormap 'viridis))

;; Add point cloud halo
(define pts-id
  (let* ((t (tensor-linspace 0.0 6.28318 48))
         (x (* 2.6 (cos t)))
         (y (+ 2.1 (* 0.25 (sin (* t 4.0)))))
         (z (* 2.6 (sin t)))
         (v (tensor-stack (list x y z) 1)))
    (scene 'add-points! v 'color "#fde047" 'size 5.0)))

;; 6. Render to tensor and save PNG
(win 'show)
(app 'process-events)

(define img-t (scene '->tensor))
(define shp (img-t 'shape))
(assert-equal (= (length shp) 3) #t "->tensor is 3D [H, W, 4]")
(assert-equal (= (list-ref shp 2) 4) #t "->tensor has 4 RGBA channels")
(assert-equal (> (car shp) 0) #t "->tensor height > 0")
(assert-equal (> (cadr shp) 0) #t "->tensor width > 0")

;; Verify the rendered frame has bright shaded pixels (not blank background)
(define max-val (((img-t 'slice 2 0 3) 'max) 'item))
(define min-val (((img-t 'slice 2 0 3) 'min) 'item))
(assert-equal (> (- max-val min-val) 80) #t "rendered 3D scene has rich shading contrast")

(define out-png "/tmp/litorch_test_gl3d.png")
(assert-equal (scene 'save! out-png) #t "save! PNG succeeds")
(assert-equal (file-exists? out-png) #t "saved PNG exists on disk")

;; 7. Live updates: update-vertices!, set-matrix!, set-color!, set-visible!, wireframe, remove!, clear!
(scene 'update-vertices! surf-id (mesh-surface (make-wave 1.5) -3.2 3.2 -3.2 3.2 'plasma))
(scene 'set-matrix! cube-id (mat4-mul (mat4-translate -1.8 0.9 0.5) (mat4-rotate-y 60.0)))
(scene 'set-color! sphere-id "#22c55e")
(scene 'set-visible! pts-id #f)
(scene 'set-wireframe! #t)
(define img-wire (scene '->tensor))
(assert-equal (img-wire 'shape) shp "wireframe render preserves shape")
(scene 'set-wireframe! #f)

(scene 'set-uniform! "uTime" 1.25)
(scene 'set-uniform! "uAccent" '(1.0 0.5 0.2))
(scene 'set-camera! '(4.0 3.0 5.0) '(0 0 0) '(0 1 0))

(scene 'remove! pts-id)
(scene 'clear!)
(win 'close)
(app 'process-events)

(println "=== test_gl3d.scm PASSED ===")
