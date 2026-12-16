;; examples/graphics/cgal_demo.scm — Interactive CGAL 6.x Exact 3D CAD & Geometry Studio
;;
;; Demonstrates exact Boundary-Representation (B-Rep) solid modeling with `lib/cgal.scm`
;; paired with interactive Qt 6 + OpenGL visualization (`lib/opencsg.scm` CSGViewer):
;;   1. Exact CSG Widget           — compiled from an OpenCSG AST via `csg->cgal`
;;   2. Minkowski-Rounded Bracket  — exact 3D Minkowski sum (Box ⊕ Sphere) \ bolt holes
;;   3. Convex-Hull Structural Arm — `cgal-hull` of two mounting hubs \ bores & pocket
;;   4. Cutaway Sectioned Gear     — exact half-space `clip` exposing interior cross-section
;;
;; Interactive Controls:
;;   - Left-drag: Orbit | Right-drag / Shift+drag: Pan | Wheel: Zoom
;;   - Switch between 4 exact CGAL models & live mesh processing filters
;;     (Exact B-Rep, Isotropic Remesh, Simplify, Loop Subdivide, Curvature Smooth)
;;   - Live exact telemetry (faces, watertight status, volume, area, inertia diagonal)
;;   - One-click exact binary STL & OBJ export!
;;
;; Run:
;;   ./litorch examples/graphics/cgal_demo.scm
;;   QT_QPA_PLATFORM=offscreen ./litorch examples/graphics/cgal_demo.scm --smoke-test

(import "cgal")
(import "opencsg")

(define *smoke?* (and (member "--smoke-test" *args*) #t))
(define *repl?*  (and (member "--repl" *args*) #t))

;; ==================== 4 Exact CGAL B-Rep Solid Generators ====================

;; 1. Exact CSG Widget compiled straight from an OpenCSG AST (`csg->cgal` bridge!)
(define (make-exact-widget)
  (let* ((cyl (csg-cylinder 0.55 3.0 'segments 28))
         (ast (csg-difference
                (csg-intersection (csg-cube 2.0) (csg-sphere 1.34 'segments 28 'rings 18))
                cyl
                (csg-rotate 90 0 0 cyl)
                (csg-rotate 0 0 90 cyl))))
    (list (csg->cgal ast) '(0.28 0.68 0.94))))

;; 2. Minkowski-Rounded Mechanical Mounting Bracket: (Box ⊕ Sphere) \ (Bolt Holes + Slot)
(define (make-minkowski-bracket)
  (let* ((core    (cgal-cube '(1.7 0.45 1.0)))
         (bevel   (cgal-sphere 0.16 'segments 12 'rings 8))
         (rounded (cgal-minkowski core bevel))
         (bolt    (cgal-cylinder 0.17 1.4 'segments 24))
         (slot    (cgal-cube '(0.55 1.4 0.36)))
         (part    (cgal- rounded
                         (bolt.translate -0.68 0.0 0.0)
                         (bolt.translate  0.68 0.0 0.0)
                         slot)))
    (list part '(0.92 0.68 0.24))))

;; 3. Convex-Hull Structural Link Arm: Hull(Big Boss, Small Boss) \ (Shaft Bores + Web Pocket)
(define (make-hull-arm)
  (let* ((boss-a (cgal-cylinder 0.68 0.55 'segments 28))
         (boss-b ((cgal-cylinder 0.44 0.55 'segments 28) 'translate 1.75 0.0 0.0))
         (body   ((cgal-hull boss-a boss-b) 'translate -0.78 0.0 0.0))
         (bore-a ((cgal-cylinder 0.34 1.2 'segments 24) 'translate -0.78 0.0 0.0))
         (bore-b ((cgal-cylinder 0.22 1.2 'segments 24) 'translate  0.97 0.0 0.0))
         (pocket ((cgal-cylinder 0.26 1.2 'segments 20) 'translate  0.16 0.0 0.0))
         (part   (cgal- body bore-a bore-b pocket)))
    (list part '(0.32 0.82 0.66))))

;; 4. Exact Half-Space Cutaway of a Perforated Hub-Torus
(define (make-cutaway-assembly)
  (let* ((tor   (cgal-torus 1.10 0.34 'major-seg 36 'minor-seg 18))
         (hub   (cgal-cylinder 0.72 0.85 'segments 32))
         (bore  (cgal-cylinder 0.38 1.50 'segments 28))
         (solid (cgal- (cgal+ tor hub) bore))
         ;; Exact watertight cutaway along Z <= 0.15
         (cut   (solid.clip '(0.0 0.0 0.15) '(0.0 0.0 1.0) #t)))
    (list cut '(0.86 0.44 0.74))))

;; Cache base exact solids so switching post-processing modes is instant
(define *base-cache* (make-dict))
(define (get-base-model idx)
  (let ((k (format "m~a" idx)))
    (or (dict-ref *base-cache* k #f)
        (let ((res (case idx
                     ((0) (make-exact-widget))
                     ((1) (make-minkowski-bracket))
                     ((2) (make-hull-arm))
                     (else (make-cutaway-assembly)))))
          (dict-set! *base-cache* k res)
          res))))

(define (apply-filter mesh mode)
  (case mode
    ((0) mesh)
    ((1) (mesh.remesh 0.18 2))
    ((2) (mesh.simplify 0.40))
    ((3) (mesh.subdivide 1 'loop))
    (else (mesh.smooth 3 0.002))))

;; ==================== Build Interactive Qt 6 Studio ====================

(define *model-idx*  0)
(define *filter-idx* 0)
(define *active-mesh* #f)
(define *spinning?*  #t)

(define (fmt3 x) (/ (round (* x 1000.0)) 1000.0))

(define win    (Window (format "LiTorch CGAL Exact 3D CAD Studio (~a)" (cgal-version)) 1080 740))
(define root   (VBox))
(define viewer (CSGViewer))
(viewer.set-camera! 0.62 0.46 4.6 0.0 0.0 0.0)

(define bar1     (HBox))
(define cb-model (ComboBox "1. Exact CSG Widget (csg->cgal)"
                           "2. Minkowski-Rounded Bracket"
                           "3. Convex-Hull Structural Arm"
                           "4. Cutaway Sectioned Hub-Torus"))
(define cb-proc  (ComboBox "Mesh: Exact B-Rep"
                           "Mesh: Isotropic Remesh"
                           "Mesh: Simplify (40%)"
                           "Mesh: Loop Subdivide"
                           "Mesh: Curvature Smooth"))
(define chk-spin (CheckBox "Auto-Spin"))
(chk-spin.set-checked! #t)
(define chk-wire (CheckBox "Wireframe"))
(define btn-stl  (Button "Export Exact STL"))
(define btn-obj  (Button "Export OBJ"))
(define lbl-stat (Label ""))

(define (refresh-model!)
  (let* ((pair (get-base-model *model-idx*))
         (base (car pair))
         (col  (cadr pair))
         (mesh (apply-filter base *filter-idx*))
         (st   (mesh.stats))
         (I    (dict-ref st 'inertia))
         (ixx  (((I.select 0 0) 'select 0 0) 'item))
         (iyy  (((I.select 0 1) 'select 0 1) 'item))
         (izz  (((I.select 0 2) 'select 0 2) 'item)))
    (setq *active-mesh* mesh)
    (viewer.set-solid! (mesh.->csg 'color col 'smooth? #f))
    (lbl-stat.set-text!
      (format "~a | faces=~a | closed?=~a | V=~a | A=~a | I=(~a, ~a, ~a)"
              (cgal-version)
              (dict-ref st 'faces)
              (dict-ref st 'closed?)
              (fmt3 (dict-ref st 'volume))
              (fmt3 (dict-ref st 'area))
              (fmt3 ixx) (fmt3 iyy) (fmt3 izz)))))

(cb-model.on-change
  (lambda (idx text)
    (setq *model-idx* idx)
    (refresh-model!)))

(cb-proc.on-change
  (lambda (idx text)
    (setq *filter-idx* idx)
    (refresh-model!)))

(chk-spin.on-toggle (lambda (on?) (setq *spinning?* on?)))
(chk-wire.on-toggle (lambda (on?) (viewer.set-wireframe! on?)))

(btn-stl.on-click
  (lambda ()
    (let* ((path "/tmp/litorch_cgal_exact.stl")
           (nf   (*active-mesh* 'save! path #t)))
      (lbl-stat.set-text! (format "Saved exact binary STL: ~a (~a faces)" path nf))
      (println (format "[CGAL] Saved exact binary STL: ~a (~a faces)" path nf)))))

(btn-obj.on-click
  (lambda ()
    (let* ((path "/tmp/litorch_cgal_exact.obj")
           (nf   (*active-mesh* 'save! path #f)))
      (lbl-stat.set-text! (format "Saved exact OBJ: ~a (~a faces)" path nf))
      (println (format "[CGAL] Saved exact OBJ: ~a (~a faces)" path nf)))))

(bar1.add cb-model)
(bar1.add cb-proc)
(bar1.add chk-spin)
(bar1.add chk-wire)
(bar1.add btn-stl)
(bar1.add btn-obj)

(root.add bar1)
(root.add viewer 1)
(root.add lbl-stat)
(win.set-layout! root)
(refresh-model!)

(define spin-timer (Timer))
(spin-timer.on-timeout (lambda () (when *spinning?* (viewer.orbit-delta! 0.015))))

(if *smoke?*
    (begin
      (for (i 0 3)
        (setq *model-idx* i *filter-idx* 0)
        (refresh-model!)
        (let ((png (format "/tmp/cgal_model_~a.png" i)))
          (viewer.save! png 320 240)
          (println (format "Rendered CGAL model #~a -> ~a | ~a" i png (lbl-stat.text)))))
      (setq *model-idx* 0 *filter-idx* 0)
      (refresh-model!)
      (let ((nf (*active-mesh* 'save! "/tmp/cgal_exact_widget.stl" #t)))
        (println (format "Exported exact binary STL /tmp/cgal_exact_widget.stl (~a faces)" nf)))
      (println "PASS: cgal_demo smoke-test"))
    (begin
      (win.show)
      (spin-timer.start! 25)
      (unless *repl?*
        ((Application) 'run))))
