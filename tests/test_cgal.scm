;; tests/test_cgal.scm — Automated test suite for LiTorch CGAL 6.x Exact Geometry Interface

(import "cgal")

(define (assert-true cond msg)
  (unless cond
    (error (string-append "ASSERT FAILED: " msg))))

(unprotect! 'assert-near)
(define (assert-near a b tol msg)
  (unless (<= (abs (- a b)) tol)
    (error (format "ASSERT-NEAR FAILED (~a): got ~a, expected ~a (tol ~a)" msg a b tol))))

(println "=== Running test_cgal.scm ===")
(println "CGAL version:" (cgal-version))
(assert-true (string? (cgal-version)) "cgal-version returns string")

;; 1. Exact Cube volume, area, centroid, and inertia tensor
(define cube2 (cgal-cube 2.0))
(assert-true (cube2.closed?) "cube is closed")
(assert-true (cube2.valid?) "cube is valid")
(assert-true (not (cube2.self-intersects?)) "cube has no self-intersections")
(assert-near (cube2.volume) 8.0 1e-4 "cube 2x2x2 volume == 8.0")
(assert-near (cube2.area) 24.0 1e-4 "cube 2x2x2 area == 24.0")
(let ((I (cube2.inertia)))
  (assert-true (equal? I.shape '(3 3)) "inertia tensor is [3, 3]")
  ;; For unit-density cube of side s=2, mass=8: I_xx = I_yy = I_zz = (1/6) * m * s^2 = 16/3
  (assert-near (((I.select 0 0) 'select 0 0) 'item) (/ 16.0 3.0) 1e-3 "cube I_xx == 16/3")
  (assert-near (((I.select 0 1) 'select 0 1) 'item) (/ 16.0 3.0) 1e-3 "cube I_yy == 16/3")
  (assert-near (((I.select 0 0) 'select 0 1) 'item) 0.0 1e-4 "cube I_xy == 0"))

;; 2. Primitives sanity check (sphere, cylinder, cone, prism, torus, extrusions)
(define sph (cgal-sphere 1.0 'segments 32 'rings 20))
(assert-true (sph.closed?) "sphere closed")
(assert-near (sph.volume) (* (/ 4.0 3.0) *cgal-pi*) 0.08 "sphere volume ~ 4/3 pi")

(define cyl (cgal-cylinder 0.5 2.0 'segments 36))
(assert-true (cyl.closed?) "cylinder closed")
(assert-near (cyl.volume) (* *cgal-pi* 0.25 2.0) 0.03 "cylinder volume ~ pi*r^2*h")

(define cone (cgal-cone 1.0 3.0 'segments 32))
(assert-true (cone.closed?) "cone closed")
(assert-near (cone.volume) (* (/ 1.0 3.0) *cgal-pi* 3.0) 0.05 "cone volume ~ pi")

(define tor (cgal-torus 1.5 0.4 'major-seg 36 'minor-seg 18))
(assert-true (tor.closed?) "torus closed")
(assert-near (tor.volume) (* 2.0 *cgal-pi* *cgal-pi* 1.5 0.16) 0.15 "torus volume ~ 2*pi^2*R*r^2")

(define hex-ext (cgal-extrude-linear '((1 0) (0.5 0.866) (-0.5 0.866) (-1 0) (-0.5 -0.866) (0.5 -0.866))
                                     2.0 'twist 30.0 'slices 8))
(assert-true (hex-ext.closed?) "twisted linear extrude closed")
(assert-true (> (hex-ext.volume) 4.5) "twisted linear extrude positive volume")

(define lathe (cgal-extrude-rotate '((0.6 -0.5) (1.0 -0.5) (1.0 0.5) (0.6 0.5)) 'segments 32))
(assert-true (lathe.closed?) "rotational extrude closed")
(assert-near (lathe.volume) (* *cgal-pi* (- 1.0 0.36) 1.0) 0.05 "hollow cylinder lathe volume")

;; 3. Exact 3D Booleans (PMP corefine + exact Nef_polyhedron_3)
(define pillar (cgal-cube '(1.0 3.0 1.0)))
(define hollowed (cube2.difference pillar))
(assert-true (hollowed.closed?) "hollowed cube closed")
(assert-true (not (hollowed.self-intersects?)) "hollowed cube no self-intersections")
(assert-near (hollowed.volume) 6.0 1e-4 "cube(2) \\ pillar(1x3x1) exact volume == 6.0")

;; Verify exact Nef boolean mode explicitly
(define hollowed-nef (cube2.difference pillar #t))
(assert-true (hollowed-nef.closed?) "Nef difference closed")
(assert-near (hollowed-nef.volume) 6.0 1e-4 "Nef difference exact volume == 6.0")

;; Classic CSG Widget: (Cube ∩ Sphere) \ (CylX U CylY U CylZ)
(define drill (cgal-cylinder 0.55 3.0 'segments 28))
(define widget
  (cgal- (cgal& cube2 (cgal-sphere 1.34 'segments 28 'rings 18))
         drill
         (drill.rotate 90 0 0)
         (drill.rotate 0 0 90)))
(assert-true (widget.closed?) "exact CSG widget is closed")
(assert-true (widget.valid?) "exact CSG widget is valid")
(assert-true (and (> (widget.volume) 2.5) (< (widget.volume) 5.5))
             "exact CSG widget volume in expected range")
(println (format "Exact CSG Widget: faces=~a volume=~a area=~a closed?=~a"
                 (widget.num-faces) (widget.volume) (widget.area) (widget.closed?)))

;; 4. Exact Half-Space Clipping & Hole Filling
(define half-cube (cube2.clip '(0 0 0) '(0 1 0) #t))
(assert-true (half-cube.closed?) "closed clip produces watertight solid")
(assert-near (half-cube.volume) 4.0 1e-4 "half-cube clipped at y=0 has exact volume 4.0")

(define open-half (cube2.clip '(0 0 0) '(0 1 0) #f))
(assert-true (not (open-half.closed?)) "open clip leaves boundary hole")
(define repaired (open-half.fill-holes))
(assert-true (repaired.closed?) "fill-holes makes open mesh watertight again")
(assert-near (repaired.volume) 4.0 1e-3 "repaired half-cube volume == 4.0")

;; 5. Exact 3D Convex Hull (meshes + point cloud Tensor)
(define c-left  (cube2.translate -1.0 0.0 0.0))
(define c-right (cube2.translate  1.0 0.0 0.0))
(define hull-two (cgal-hull c-left c-right))
(assert-true (hull-two.closed?) "convex hull closed")
(assert-near (hull-two.volume) 16.0 1e-4 "hull of cubes at x=-1,+1 has volume 4x2x2=16.0")

(define tet-pts (tensor '((0 0 0) (1 0 0) (0 1 0) (0 0 1) (0.1 0.1 0.1)) 'dtype 'float32))
(define tet-hull (cgal-hull tet-pts))
(assert-near (tet-hull.volume) (/ 1.0 6.0) 1e-4 "unit tetrahedron hull volume == 1/6")

;; 6. Exact 3D Minkowski Sum (A ⊕ B)
(define u1 (cgal-cube 1.0))
(define msum-cube (cgal-minkowski u1 u1))
(assert-true (msum-cube.closed?) "Minkowski sum cube ⊕ cube closed")
(assert-near (msum-cube.volume) 8.0 1e-4 "unit cube ⊕ unit cube has exact volume 8.0")

;; Rounded box: cube(1) ⊕ small sphere(r=0.25) -> V = 1 + 6*(0.25) + 3*pi*(0.25^2) + (4/3)*pi*(0.25^3) ~ 3.1545
(define small-ball (cgal-sphere 0.25 'segments 12 'rings 8))
(define rounded-box (cgal-minkowski u1 small-ball))
(assert-true (rounded-box.closed?) "Minkowski rounded box closed")
(assert-true (and (> (rounded-box.volume) 2.8) (< (rounded-box.volume) 3.3))
             "Minkowski rounded box volume in expected range")
(println (format "Minkowski rounded box: faces=~a volume=~a"
                 (rounded-box.num-faces) (rounded-box.volume)))

;; 7. Mesh Processing: Remesh, Simplify, Smooth, Subdivide, Split Components, Mirror
(define remeshed (cube2.remesh 0.4 3))
(assert-true (> (remeshed.num-faces) (cube2.num-faces)) "isotropic remesh increases face count")
(assert-near (remeshed.volume) 8.0 0.05 "isotropic remesh approximately preserves cube volume")

(define simp (remeshed.simplify 0.35))
(assert-true (< (simp.num-faces) (remeshed.num-faces)) "simplify reduces face count")

(define sub (cube2.subdivide 1 'loop))
(assert-true (= (sub.num-faces) (* 4 (cube2.num-faces))) "Loop subdivision quadruples face count")

(define sm (sub.smooth 2 0.001))
(assert-true (sm.closed?) "smoothed mesh stays closed")

(define two-shells ((cube2.translate -3.0 0.0 0.0) 'merge (cube2.translate 3.0 0.0 0.0)))
(define parts (two-shells.split-components))
(assert-true (= (length parts) 2) "split-components separates 2 disjoint shells")

(define mirrored (cube2.mirror 1 0 0))
(assert-near (mirrored.volume) 8.0 1e-4 "mirror preserves outward orientation and positive volume")

;; 8. Exact AABB-Tree Spatial Queries (SDF, Inside?, Raycast) -> PyTorch Tensors
(define qpts (tensor '((0.0 0.0 0.0)   ; inside cube2 center -> sdf = -1.0
                       (1.0 0.0 0.0)   ; on face -> sdf = 0.0
                       (3.0 0.0 0.0))  ; outside -> sdf = +2.0
                     'dtype 'float32))
(define sdf-res (cube2.sdf qpts))
(define sdf-vals (car sdf-res))
(assert-near ((sdf-vals.select 0 0) 'item) -1.0 1e-4 "SDF at cube center == -1.0")
(assert-near ((sdf-vals.select 0 1) 'item)  0.0 1e-4 "SDF on cube face == 0.0")
(assert-near ((sdf-vals.select 0 2) 'item)  2.0 1e-4 "SDF outside cube == +2.0")

;; Inside test on hollowed cube (origin is in the drilled hole, (0.75, 0, 0) is solid!)
(define hpts (tensor '((0.0 0.0 0.0) (0.75 0.0 0.0) (2.0 0.0 0.0)) 'dtype 'float32))
(define hins (hollowed.inside? hpts))
(assert-true (not ((hins.select 0 0) 'item)) "origin inside drilled hole is OUTSIDE solid")
(assert-true      ((hins.select 0 1) 'item)  "(0.75,0,0) is INSIDE solid wall")
(assert-true (not ((hins.select 0 2) 'item)) "(2,0,0) is OUTSIDE solid")

;; Raycast against exact CSG widget: ray down Z through center hole misses; offset ray hits front face at z=+1
(define ro (tensor '((0.0 0.0 5.0) (0.75 0.0 5.0)) 'dtype 'float32))
(define rd (tensor '((0.0 0.0 -1.0) (0.0 0.0 -1.0)) 'dtype 'float32))
(define rc (widget.raycast ro rd))
(define hits (car rc))
(define dists (cadr rc))
(define norms (caddr rc))
(assert-true (not ((hits.select 0 0) 'item)) "ray through center Z hole misses")
(assert-true      ((hits.select 0 1) 'item)  "ray at x=0.75 hits solid face")
(assert-near ((dists.select 0 1) 'item) 4.0 1e-3 "exact hit distance == 4.0 (z=5 -> z=1)")
(assert-near (((norms.select 0 1) 'select 0 2) 'item) 1.0 1e-3 "front face normal == +Z")

;; 9. Exact 2D Straight-Skeleton Polygon Offsetting
(define sq2d '((-1 -1) (1 -1) (1 1) (-1 1)))
(define inset-polys (cgal-poly2d-offset sq2d -0.25))
(assert-true (= (length inset-polys) 1) "inset square produces 1 polygon")
(define inset-ext (cgal-extrude-linear (car inset-polys) 1.0))
(assert-near (inset-ext.volume) 2.25 1e-3 "1.5x1.5x1.0 inset prism volume == 2.25")

(define outset-polys (cgal-poly2d-offset sq2d 0.5))
(assert-true (= (length outset-polys) 1) "outset square produces 1 polygon")
(define outset-ext (cgal-extrude-linear (car outset-polys) 1.0))
(assert-near (outset-ext.volume) 9.0 1e-3 "3x3x1.0 outset prism volume == 9.0")

;; 10. Watertight Binary STL & OBJ File Round-Trip
(define n-stl (widget.save! "/tmp/test_cgal_widget.stl" #t))
(assert-true (= n-stl (widget.num-faces)) "STL face count matches exact mesh")
(define loaded-stl (cgal-load "/tmp/test_cgal_widget.stl"))
(assert-true (loaded-stl.closed?) "reloaded binary STL is watertight")
(assert-near (loaded-stl.volume) (widget.volume) 1e-3 "reloaded STL preserves exact volume")

(widget.save! "/tmp/test_cgal_widget.obj" #f)
(define loaded-obj (cgal-load "/tmp/test_cgal_widget.obj"))
(assert-near (loaded-obj.volume) (widget.volume) 1e-3 "reloaded OBJ preserves exact volume")

;; 11. PyTorch Tensor round-trip (`->tensors` flat & smooth)
(let* ((flat-tn   (widget.->tensors #f))
       (smooth-tn (widget.->tensors #t)))
  (assert-true (= (car ((caddr flat-tn) 'shape)) (widget.num-faces)) "flat tensor faces match")
  (assert-true (= (car ((car smooth-tn) 'shape)) (widget.num-vertices)) "smooth tensor verts match"))

;; 12. OpenCSG <-> CGAL Bridge (`csg->cgal` and `mesh.->csg`)
(when (resolve-load-path "build/liblitorch_opencsg.so")
  (import "opencsg")
  (let* ((csg-part (csg-difference (csg-cube 2.0) (csg-cube '(1.0 3.0 1.0))))
         (exact-m  (csg->cgal csg-part))
         (back-csg (exact-m.->csg 'color '(0.3 0.7 0.9))))
    (assert-true (exact-m.closed?) "csg->cgal produces closed exact mesh")
    (assert-near (exact-m.volume) 6.0 1e-4 "csg->cgal exact volume == 6.0")
    (assert-true (eq? (dict-ref back-csg 'kind) 'prim) "mesh.->csg produces OpenCSG prim node")))

(println "PASS: test_cgal.scm")
