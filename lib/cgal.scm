;; ============================================================================
;; lib/cgal.scm — Exact Computational Geometry & B-Rep Solid Modeling (CGAL 6.x)
;; ============================================================================
;;
;; Exact Boundary-Representation (B-Rep) 3D solid modeling powered by CGAL 6.x:
;;   - Exact 3D Booleans (`union`, `difference`, `intersection`) via PMP
;;     corefinement with automatic `Nef_polyhedron_3<Epeck>` exact fallback
;;   - Exact 3D Convex Hull (`cgal-hull`) & 3D Minkowski Sum (`cgal-minkowski`)
;;   - Half-space plane clipping (`clip`), isotropic remeshing (`remesh`),
;;     Lindstrom-Turk simplification (`simplify`), curvature smoothing (`smooth`),
;;     Loop / Catmull-Clark / Sqrt3 subdivision (`subdivide`), hole filling,
;;     and connected-component splitting
;;   - Exact mass/physics properties: volume, surface area, centroid, 3x3
;;     unit-density inertia tensor, manifold & self-intersection checks
;;   - Vectorized AABB-tree Signed Distance Fields (`sdf`), point-in-solid
;;     (`inside?`), and ray-casting (`raycast`) with PyTorch Tensor I/O
;;   - Exact 2D straight-skeleton polygon offsetting (`cgal-poly2d-offset`)
;;   - Watertight binary STL, OBJ, OFF, and PLY file I/O
;;   - Seamless bridge (`csg->cgal` & `mesh.->csg`) to `lib/opencsg.scm` ASTs!
;;
;; Build extension:
;;   bash scripts/setup_cgal.sh    ; installs CGAL 6.x + Boost + GMP + MPFR + Eigen
;;   make cgal                     ; builds build/liblitorch_cgal.so
;;
;; Quick start:
;;   (import "cgal")
;;   (define m
;;     (cgal- (cgal& (cgal-cube 2.0) (cgal-sphere 1.34))
;;            (cgal-cylinder 0.55 3.0)
;;            ((cgal-cylinder 0.55 3.0) 'rotate 90 0 0)
;;            ((cgal-cylinder 0.55 3.0) 'rotate 0 0 90)))
;;   (println "Exact volume:" (m.volume) "closed?" (m.closed?))
;;   (m.save! "/tmp/widget_exact.stl")

(try cgal-version
     (catch _
       (ffi-load-extension (or (resolve-load-path "build/liblitorch_cgal.so")
                               "build/liblitorch_cgal.so"))))

;; ==================== Internal Math & Option Helpers ====================

(define *cgal-pi* 3.141592653589793)
(define (%cgal-deg->rad d) (* d (/ *cgal-pi* 180.0)))

(define (%cgal-parse-opts args defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs args))
      (when (not (null? xs))
        (when (null? (cdr xs)) (error "cgal: option missing value:" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (%cgal-mat4-translate dx dy dz)
  (tensor (list (list 1.0 0.0 0.0 (* 1.0 dx))
                (list 0.0 1.0 0.0 (* 1.0 dy))
                (list 0.0 0.0 1.0 (* 1.0 dz))
                (list 0.0 0.0 0.0 1.0)) 'dtype 'float32))

(define (%cgal-mat4-scale sx sy sz)
  (tensor (list (list (* 1.0 sx) 0.0 0.0 0.0)
                (list 0.0 (* 1.0 sy) 0.0 0.0)
                (list 0.0 0.0 (* 1.0 sz) 0.0)
                (list 0.0 0.0 0.0 1.0)) 'dtype 'float32))

(define (%cgal-mat4-rot-x deg)
  (let* ((r (%cgal-deg->rad deg)) (c (cos r)) (s (sin r)))
    (tensor (list (list 1.0 0.0 0.0 0.0)
                  (list 0.0 c   (- s) 0.0)
                  (list 0.0 s   c     0.0)
                  (list 0.0 0.0 0.0 1.0)) 'dtype 'float32)))

(define (%cgal-mat4-rot-y deg)
  (let* ((r (%cgal-deg->rad deg)) (c (cos r)) (s (sin r)))
    (tensor (list (list c     0.0 s   0.0)
                  (list 0.0   1.0 0.0 0.0)
                  (list (- s) 0.0 c   0.0)
                  (list 0.0   0.0 0.0 1.0)) 'dtype 'float32)))

(define (%cgal-mat4-rot-z deg)
  (let* ((r (%cgal-deg->rad deg)) (c (cos r)) (s (sin r)))
    (tensor (list (list c   (- s) 0.0 0.0)
                  (list s   c     0.0 0.0)
                  (list 0.0 0.0   1.0 0.0)
                  (list 0.0 0.0   0.0 1.0)) 'dtype 'float32)))

(define (%cgal-mat4-mirror nx ny nz)
  (let* ((l  (sqrt (+ (* nx nx) (* ny ny) (* nz nz))))
         (ux (/ nx (max l 1e-9)))
         (uy (/ ny (max l 1e-9)))
         (uz (/ nz (max l 1e-9))))
    (tensor (list (list (- 1.0 (* 2.0 ux ux)) (* -2.0 ux uy)        (* -2.0 ux uz)        0.0)
                  (list (* -2.0 uy ux)        (- 1.0 (* 2.0 uy uy)) (* -2.0 uy uz)        0.0)
                  (list (* -2.0 uz ux)        (* -2.0 uz uy)        (- 1.0 (* 2.0 uz uz)) 0.0)
                  (list 0.0                   0.0                   0.0                   1.0))
            'dtype 'float32)))

(define (%cgal-unwrap x)
  (if (is-a? x CGALMesh) (field x 'handle) x))

;; ==================== CGALMesh OOP Class ====================

(define-class CGALMesh ()
  "Exact CGAL 3D Surface_mesh solid with booleans, hull, Minkowski sum, remeshing, SDF, raycast, and I/O."
  (fields handle)

  (constructor args
    "Construct a CGALMesh via:
  (CGALMesh 'from-handle raw-handle)
  (CGALMesh verts faces)               ; [V,3] float32 & [F,3] int64 Tensors or lists
  (CGALMesh \"path.stl\")                ; load STL / OBJ / OFF / PLY file"
    (cond
      ((and (= (length args) 2) (eq? (car args) 'from-handle))
       (setq handle (cadr args)))
      ((and (= (length args) 1) (string? (car args)))
       (setq handle (cgal-read-mesh (car args))))
      ((= (length args) 2)
       (let ((vt (if (tensor? (car args))  ((car args) 'to 'float32) (tensor (car args) 'dtype 'float32)))
             (ft (if (tensor? (cadr args)) ((cadr args) 'to 'int64)  (tensor (cadr args) 'dtype 'int64))))
         (setq handle (cgal-mesh-from-tensors vt ft))))
      (else
       (error "CGALMesh: expected (verts faces), (\"path\"), or ('from-handle ptr)"))))

  (method (copy)
    "Return a deep copy of this CGALMesh."
    (CGALMesh 'from-handle (cgal-mesh-copy handle)))

  ;; ---- Exact Booleans & Clipping ----

  (method (union other . rest)
    "Exact 3D boolean union (self U other). Optional `[exact-nef?]` forces Nef_polyhedron_3."
    (CGALMesh 'from-handle (apply cgal-union handle (%cgal-unwrap other) rest)))

  (method (difference other . rest)
    "Exact 3D boolean difference (self \\ other). Optional `[exact-nef?]` forces Nef_polyhedron_3."
    (CGALMesh 'from-handle (apply cgal-difference handle (%cgal-unwrap other) rest)))

  (method (intersection other . rest)
    "Exact 3D boolean intersection (self ∩ other). Optional `[exact-nef?]` forces Nef_polyhedron_3."
    (CGALMesh 'from-handle (apply cgal-intersection handle (%cgal-unwrap other) rest)))

  (method (clip plane-point plane-normal . rest)
    "Clip solid by half-space dot(x - plane-point, plane-normal) <= 0. Optional `[close?=#t]`."
    (CGALMesh 'from-handle (apply cgal-clip handle plane-point plane-normal rest)))

  (method (hull . others)
    "Compute the exact 3D convex hull of this mesh (and any optional extra meshes/point tensors)."
    (CGALMesh 'from-handle
      (apply cgal-convex-hull handle
             (map (lambda (o) (if (is-a? o CGALMesh) (field o 'handle) o)) others))))

  (method (minkowski other)
    "Compute the exact 3D Minkowski sum (self ⊕ other) via CGAL::Nef_polyhedron_3."
    (CGALMesh 'from-handle (cgal-minkowski-sum handle (%cgal-unwrap other))))

  (method (merge . others)
    "Fast disjoint concatenation of meshes without boolean clipping."
    (CGALMesh 'from-handle (apply cgal-mesh-merge handle (map %cgal-unwrap others))))

  ;; ---- Affine Transforms (Non-Mutating) ----

  (method (transform mat4)
    "Apply a 4x4 affine matrix (Tensor or nested list) and return a new CGALMesh."
    (let ((mt (if (tensor? mat4) (mat4.to 'float32) (tensor mat4 'dtype 'float32))))
      (CGALMesh 'from-handle (cgal-mesh-transform handle mt))))

  (method (translate dx dy dz)
    "Return a translated copy of this mesh by `(dx, dy, dz)`."
    (self 'transform (%cgal-mat4-translate dx dy dz)))

  (method (rotate ax ay az)
    "Return a rotated copy by `(ax, ay, az)` degrees around X, Y, Z (Rz * Ry * Rx)."
    (self 'transform (@ (%cgal-mat4-rot-z az) (@ (%cgal-mat4-rot-y ay) (%cgal-mat4-rot-x ax)))))

  (method (scale sx . rest)
    "Return a scaled copy: `(m.scale s)` uniformly or `(m.scale sx sy sz)` per-axis."
    (if (null? rest)
        (self 'transform (%cgal-mat4-scale sx sx sx))
        (self 'transform (%cgal-mat4-scale sx (car rest) (cadr rest)))))

  (method (mirror nx ny nz)
    "Return a copy mirrored across the plane through the origin with normal `(nx, ny, nz)`."
    (self 'transform (%cgal-mat4-mirror nx ny nz)))

  ;; ---- Mesh Processing & Repair ----

  (method (remesh target-edge-len . rest)
    "Isotropic remeshing to uniform `target-edge-len` (optional `iters=3`)."
    (CGALMesh 'from-handle (apply cgal-isotropic-remesh handle target-edge-len rest)))

  (method (simplify stop-ratio)
    "Lindstrom-Turk edge-collapse simplification retaining `stop-ratio` in (0, 1) of edges."
    (CGALMesh 'from-handle (cgal-simplify handle stop-ratio)))

  (method (smooth . rest)
    "Mean-curvature flow shape smoothing (optional `iters=3` `time-step=0.001`)."
    (CGALMesh 'from-handle (apply cgal-smooth handle rest)))

  (method (subdivide . rest)
    "Subdivide surface mesh: `(m.subdivide [iters=1] [method='loop|'catmull-clark|'sqrt3])`."
    (CGALMesh 'from-handle (apply cgal-subdivide handle rest)))

  (method (fill-holes)
    "Triangulate, refine, and fair all boundary holes to produce a watertight solid."
    (CGALMesh 'from-handle (cgal-fill-holes handle)))

  (method (split-components)
    "Split disconnected shells into a list of separate `CGALMesh` objects."
    (map (lambda (h) (CGALMesh 'from-handle h)) (cgal-split-components handle)))

  ;; ---- Exact Measurements & Spatial Queries ----

  (method (stats)
    "Return dict with vertices, faces, edges, closed?, valid?, self-intersects?, area, volume, centroid, bbox-min, bbox-max, inertia."
    (cgal-stats handle))

  (method (num-vertices) "Return vertex count." (dict-ref (cgal-stats handle) 'vertices))
  (method (num-faces)    "Return face count."   (dict-ref (cgal-stats handle) 'faces))
  (method (closed?)      "Return #t if mesh is closed (watertight)." (dict-ref (cgal-stats handle) 'closed?))
  (method (valid?)       "Return #t if halfedge topology is valid."  (dict-ref (cgal-stats handle) 'valid?))
  (method (self-intersects?) "Return #t if mesh self-intersects."    (dict-ref (cgal-stats handle) 'self-intersects?))
  (method (area)         "Return exact surface area."                (dict-ref (cgal-stats handle) 'area))
  (method (volume)       "Return exact enclosed volume."             (dict-ref (cgal-stats handle) 'volume))
  (method (centroid)     "Return `[3]` float32 center of mass."      (dict-ref (cgal-stats handle) 'centroid))
  (method (inertia)      "Return `[3, 3]` float32 unit-density inertia tensor about centroid."
    (dict-ref (cgal-stats handle) 'inertia))
  (method (bbox)         "Return `(list bbox-min[3] bbox-max[3])`."
    (let ((st (cgal-stats handle)))
      (list (dict-ref st 'bbox-min) (dict-ref st 'bbox-max))))

  (method (sdf points)
    "Exact AABB-tree Signed Distance Field for `[N, 3]` points -> `(list sdf[N] closest[N,3])` (negative inside)."
    (let ((pt (if (tensor? points) points (tensor points 'dtype 'float32))))
      (cgal-signed-distance handle pt)))

  (method (inside? points)
    "Exact point-in-solid test for `[N, 3]` points -> `[N]` bool Tensor."
    (let ((pt (if (tensor? points) points (tensor points 'dtype 'float32))))
      (cgal-inside? handle pt)))

  (method (raycast origins dirs)
    "Exact AABB-tree ray-casting for `[N, 3]` rays -> `(list hits[N] dists[N] normals[N,3])`."
    (let ((ot (if (tensor? origins) origins (tensor origins 'dtype 'float32)))
          (dt (if (tensor? dirs)    dirs    (tensor dirs 'dtype 'float32))))
      (cgal-raycast handle ot dt)))

  ;; ---- PyTorch Tensor, File & OpenCSG / Scene3D Export ----

  (method (->tensors . rest)
    "Export mesh as `(list verts[V,3] normals[V,3] faces[F,3])` PyTorch Tensors (optional `[smooth?=#f]`)."
    (apply cgal-mesh-to-tensors handle rest))

  (method (->csg . opts)
    "Convert this exact CGALMesh into an `opencsg` leaf solid node for `CSGViewer` preview.
Options: `'color '(r g b)`, `'convexity 2`, `'smooth? #f`."
    (let* ((cfg  (%cgal-parse-opts opts '((color . #f) (convexity . 2) (smooth? . #f))))
           (tn   (cgal-mesh-to-tensors handle (dict-ref cfg 'smooth? #f)))
           (d    (make-dict)))
      (setq d.kind 'prim
            d.verts (car tn)
            d.normals (cadr tn)
            d.indices (caddr tn)
            d.convexity (dict-ref cfg 'convexity 2)
            d.color (dict-ref cfg 'color #f))
      d))

  (method (save! path . rest)
    "Write exact mesh to `.stl` (binary by default), `.obj`, `.off`, or `.ply`; returns face count."
    (apply cgal-write-mesh handle path rest)))

;; ==================== Exact Primitive Solid Constructors ====================

(define (cgal-cube size . opts)
  "Create an exact CGAL box (`size` = scalar or `(sx sy sz)`). Options: `'center #t`."
  (let* ((cfg     (%cgal-parse-opts opts '((center . #t))))
         (center? (dict-ref cfg 'center #t))
         (sx (* 1.0 (if (pair? size) (car size) size)))
         (sy (* 1.0 (if (pair? size) (cadr size) size)))
         (sz (* 1.0 (if (pair? size) (caddr size) size)))
         (x0 (if center? (* -0.5 sx) 0.0)) (x1 (+ x0 sx))
         (y0 (if center? (* -0.5 sy) 0.0)) (y1 (+ y0 sy))
         (z0 (if center? (* -0.5 sz) 0.0)) (z1 (+ z0 sz))
         (verts (tensor (list (list x0 y0 z0) (list x1 y0 z0) (list x1 y1 z0) (list x0 y1 z0)
                              (list x0 y0 z1) (list x1 y0 z1) (list x1 y1 z1) (list x0 y1 z1))
                        'dtype 'float32))
         (faces (tensor '((0 2 1) (0 3 2)
                          (4 5 6) (4 6 7)
                          (0 1 5) (0 5 4)
                          (3 7 6) (3 6 2)
                          (0 4 7) (0 7 3)
                          (1 2 6) (1 6 5))
                        'dtype 'int64)))
    (CGALMesh verts faces)))

(define (cgal-sphere radius . opts)
  "Create an exact watertight CGAL UV sphere. Options: `'segments 28`, `'rings 18`."
  (let* ((cfg   (%cgal-parse-opts opts '((segments . 28) (rings . 18))))
         (segs  (max 8 (dict-ref cfg 'segments 28)))
         (rings (max 4 (dict-ref cfg 'rings 18)))
         (r     (* 1.0 radius))
         (vlist (list (list 0.0 r 0.0)))
         (tlist '()))
    ;; Intermediate rings 1..rings-1
    (for (j 1 (- rings 1))
      (let* ((phi (* *cgal-pi* (/ (* 1.0 j) rings)))
             (sp  (sin phi)) (cp (cos phi)))
        (for (i 0 (- segs 1))
          (let* ((th (* 2.0 *cgal-pi* (/ (* 1.0 i) segs))))
            (setq vlist (cons (list (* r sp (cos th)) (* r cp) (* r sp (sin th))) vlist))))))
    ;; South pole
    (setq vlist (cons (list 0.0 (- r) 0.0) vlist))
    (let* ((verts (tensor (reverse vlist) 'dtype 'float32))
           (south (+ 1 (* (- rings 1) segs))))
      ;; Top cap
      (for (i 0 (- segs 1))
        (let ((in (modulo (+ i 1) segs)))
          (setq tlist (cons (list 0 (+ 1 in) (+ 1 i)) tlist))))
      ;; Middle quads
      (for (j 0 (- rings 3))
        (let ((r0 (+ 1 (* j segs)))
              (r1 (+ 1 (* (+ j 1) segs))))
          (for (i 0 (- segs 1))
            (let ((in (modulo (+ i 1) segs)))
              (setq tlist (cons (list (+ r0 i) (+ r0 in) (+ r1 in)) tlist)
                    tlist (cons (list (+ r0 i) (+ r1 in) (+ r1 i)) tlist))))))
      ;; Bottom cap
      (let ((rlast (+ 1 (* (- rings 2) segs))))
        (for (i 0 (- segs 1))
          (let ((in (modulo (+ i 1) segs)))
            (setq tlist (cons (list south (+ rlast i) (+ rlast in)) tlist)))))
      (CGALMesh verts (tensor (reverse tlist) 'dtype 'int64)))))

(define (cgal-cylinder . args)
  "Create a watertight CGAL cylinder or frustum along Y:
  (cgal-cylinder r h ['segments 32] ['center #t])
  (cgal-cylinder r-bottom r-top h ['segments 32] ['center #t])"
  (let* ((has-r2? (and (>= (length args) 3) (number? (caddr args))))
         (r1      (* 1.0 (car args)))
         (r2      (* 1.0 (if has-r2? (cadr args) (car args))))
         (h       (* 1.0 (if has-r2? (caddr args) (cadr args))))
         (opts    (if has-r2? (cdddr args) (cddr args)))
         (cfg     (%cgal-parse-opts opts '((segments . 32) (center . #t))))
         (segs    (max 3 (dict-ref cfg 'segments 32)))
         (center? (dict-ref cfg 'center #t))
         (y0      (if center? (* -0.5 h) 0.0))
         (y1      (+ y0 h))
         (vlist   '())
         (tlist   '()))
    (cond
      ((< r2 1e-7) ; Pointed cone (top apex)
       (for (i 0 (- segs 1))
         (let ((th (* 2.0 *cgal-pi* (/ (* 1.0 i) segs))))
           (setq vlist (cons (list (* r1 (cos th)) y0 (* r1 (sin th))) vlist))))
       (let ((bctr segs) (apex (+ segs 1)))
         (setq vlist (cons (list 0.0 y0 0.0) vlist)
               vlist (cons (list 0.0 y1 0.0) vlist))
         (for (i 0 (- segs 1))
           (let ((in (modulo (+ i 1) segs)))
             (setq tlist (cons (list bctr i in) tlist)
                   tlist (cons (list apex in i) tlist))))))
      ((< r1 1e-7) ; Inverted cone (bottom apex)
       (for (i 0 (- segs 1))
         (let ((th (* 2.0 *cgal-pi* (/ (* 1.0 i) segs))))
           (setq vlist (cons (list (* r2 (cos th)) y1 (* r2 (sin th))) vlist))))
       (let ((tctr segs) (apex (+ segs 1)))
         (setq vlist (cons (list 0.0 y1 0.0) vlist)
               vlist (cons (list 0.0 y0 0.0) vlist))
         (for (i 0 (- segs 1))
           (let ((in (modulo (+ i 1) segs)))
             (setq tlist (cons (list tctr in i) tlist)
                   tlist (cons (list apex i in) tlist))))))
      (else ; Cylinder / Frustum
       (for (i 0 (- segs 1))
         (let ((th (* 2.0 *cgal-pi* (/ (* 1.0 i) segs))))
           (setq vlist (cons (list (* r1 (cos th)) y0 (* r1 (sin th))) vlist))))
       (for (i 0 (- segs 1))
         (let ((th (* 2.0 *cgal-pi* (/ (* 1.0 i) segs))))
           (setq vlist (cons (list (* r2 (cos th)) y1 (* r2 (sin th))) vlist))))
       (let ((bctr (* 2 segs)) (tctr (+ (* 2 segs) 1)))
         (setq vlist (cons (list 0.0 y0 0.0) vlist)
               vlist (cons (list 0.0 y1 0.0) vlist))
         (for (i 0 (- segs 1))
           (let ((in (modulo (+ i 1) segs)))
             (setq tlist (cons (list bctr i in) tlist)
                   tlist (cons (list tctr (+ segs in) (+ segs i)) tlist)
                   tlist (cons (list i (+ segs i) in) tlist)
                   tlist (cons (list in (+ segs i) (+ segs in)) tlist)))))))
    (CGALMesh (tensor (reverse vlist) 'dtype 'float32)
              (tensor (reverse tlist) 'dtype 'int64))))

(define (cgal-cone radius height . opts)
  "Create a watertight CGAL cone along Y."
  (apply cgal-cylinder radius 0.0 height opts))

(define (cgal-prism n-sides radius height . opts)
  "Create a regular `n-sides` CGAL prism along Y."
  (apply cgal-cylinder radius height 'segments n-sides opts))

(define (cgal-torus major-r minor-r . opts)
  "Create a watertight CGAL torus in the XZ plane. Options: `'major-seg 36`, `'minor-seg 18`."
  (let* ((cfg (%cgal-parse-opts opts '((major-seg . 36) (minor-seg . 18))))
         (ms  (max 8 (dict-ref cfg 'major-seg 36)))
         (ns  (max 6 (dict-ref cfg 'minor-seg 18)))
         (R   (* 1.0 major-r))
         (r   (* 1.0 minor-r))
         (vlist '())
         (tlist '()))
    (for (i 0 (- ms 1))
      (let* ((u (* 2.0 *cgal-pi* (/ (* 1.0 i) ms))) (cu (cos u)) (su (sin u)))
        (for (j 0 (- ns 1))
          (let* ((v (* 2.0 *cgal-pi* (/ (* 1.0 j) ns))) (cv (cos v)) (sv (sin v))
                 (rr (+ R (* r cv))))
            (setq vlist (cons (list (* rr cu) (* r sv) (* rr su)) vlist))))))
    (for (i 0 (- ms 1))
      (let ((in (modulo (+ i 1) ms)))
        (for (j 0 (- ns 1))
          (let* ((jn (modulo (+ j 1) ns))
                 (a (+ (* i ns) j))  (b (+ (* in ns) j))
                 (c (+ (* i ns) jn)) (d (+ (* in ns) jn)))
            (setq tlist (cons (list a c d) tlist)
                  tlist (cons (list a d b) tlist))))))
    (CGALMesh (tensor (reverse vlist) 'dtype 'float32)
              (tensor (reverse tlist) 'dtype 'int64))))

(define (cgal-extrude-linear poly-2d height . opts)
  "Linear extrusion of a 2D polygon `((x0 z0) ...)` along Y into a watertight CGALMesh.
Options: `'center #t`, `'twist 0.0`, `'slices 1`, `'scale 1.0`."
  (let* ((cfg     (%cgal-parse-opts opts '((center . #t) (twist . 0.0) (slices . 1) (scale . 1.0))))
         (center? (dict-ref cfg 'center #t))
         (twist   (* 1.0 (dict-ref cfg 'twist 0.0)))
         (slices  (max 1 (dict-ref cfg 'slices (if (> (abs twist) 1e-4) 16 1))))
         (scl     (* 1.0 (dict-ref cfg 'scale 1.0)))
         (h       (* 1.0 height))
         (y0      (if center? (* -0.5 h) 0.0))
         (n       (length poly-2d))
         (area2   (let loop ((i 0) (acc 0.0))
                    (if (>= i n) acc
                        (let* ((p (list-ref poly-2d i))
                               (q (list-ref poly-2d (modulo (+ i 1) n))))
                          (loop (+ i 1) (+ acc (- (* (car p) (cadr q)) (* (car q) (cadr p)))))))))
         (pts     (if (< area2 0.0) (reverse poly-2d) poly-2d))
         (cx      (/ (fold-left (lambda (a p) (+ a (car p)))  0.0 pts) n))
         (cz      (/ (fold-left (lambda (a p) (+ a (cadr p))) 0.0 pts) n))
         (vlist   '())
         (tlist   '()))
    (for (s 0 slices)
      (let* ((t  (/ (* 1.0 s) slices))
             (y  (+ y0 (* t h)))
             (sc (+ 1.0 (* t (- scl 1.0))))
             (a  (%cgal-deg->rad (* t twist)))
             (ca (cos a)) (sa (sin a)))
        (for (i 0 (- n 1))
          (let* ((p  (list-ref pts i))
                 (px (* sc (car p)))
                 (pz (* sc (cadr p))))
            (setq vlist (cons (list (- (* px ca) (* pz sa)) y (+ (* px sa) (* pz ca))) vlist))))))
    (let* ((b-ctr (* (+ slices 1) n))
           (t-ctr (+ b-ctr 1))
           (ta    (%cgal-deg->rad twist))
           (tcx   (* scl (- (* cx (cos ta)) (* cz (sin ta)))))
           (tcz   (* scl (+ (* cx (sin ta)) (* cz (cos ta))))))
      (setq vlist (cons (list cx y0 cz) vlist)
            vlist (cons (list tcx (+ y0 h) tcz) vlist))
      (for (s 0 (- slices 1))
        (let ((r0 (* s n)) (r1 (* (+ s 1) n)))
          (for (i 0 (- n 1))
            (let ((in (modulo (+ i 1) n)))
              (setq tlist (cons (list (+ r0 i) (+ r1 i) (+ r0 in)) tlist)
                    tlist (cons (list (+ r0 in) (+ r1 i) (+ r1 in)) tlist))))))
      (let ((top-row (* slices n)))
        (for (i 0 (- n 1))
          (let ((in (modulo (+ i 1) n)))
            (setq tlist (cons (list b-ctr i in) tlist)
                  tlist (cons (list t-ctr (+ top-row in) (+ top-row i)) tlist))))))
    (CGALMesh (tensor (reverse vlist) 'dtype 'float32)
              (tensor (reverse tlist) 'dtype 'int64))))

(define (cgal-extrude-rotate profile-2d . opts)
  "Rotational extrusion (lathe) of a 2D closed profile `((r0 y0) ...)` around Y into a watertight CGALMesh.
Options: `'segments 32`."
  (let* ((cfg   (%cgal-parse-opts opts '((segments . 32))))
         (segs  (max 6 (dict-ref cfg 'segments 32)))
         (m     (length profile-2d))
         (vlist '())
         (tlist '()))
    (for (s 0 (- segs 1))
      (let* ((th (* 2.0 *cgal-pi* (/ (* 1.0 s) segs))) (c (cos th)) (sn (sin th)))
        (for (i 0 (- m 1))
          (let* ((p (list-ref profile-2d i))
                 (r (max 0.0 (* 1.0 (car p))))
                 (y (* 1.0 (cadr p))))
            (setq vlist (cons (list (* r c) y (* r sn)) vlist))))))
    (for (s 0 (- segs 1))
      (let ((s1 (modulo (+ s 1) segs)))
        (for (i 0 (- m 1))
          (let* ((i1 (modulo (+ i 1) m))
                 (a (+ (* s m) i))  (b (+ (* s1 m) i))
                 (c (+ (* s m) i1)) (d (+ (* s1 m) i1)))
            (setq tlist (cons (list a c d) tlist)
                  tlist (cons (list a d b) tlist))))))
    (CGALMesh (tensor (reverse vlist) 'dtype 'float32)
              (tensor (reverse tlist) 'dtype 'int64))))

;; ==================== N-ary Combinators, Hull, Minkowski & Patterns ====================

(define (cgal-union* first . rest)
  "N-ary exact CGAL boolean union of one or more `CGALMesh`es."
  (fold-left (lambda (acc m) (acc.union m)) first rest))

(define (cgal-difference* base . subs)
  "N-ary exact CGAL boolean difference: `base \\ (sub1 U sub2 U ...)`."
  (fold-left (lambda (acc m) (acc.difference m)) base subs))

(define (cgal-intersection* first . rest)
  "N-ary exact CGAL boolean intersection of one or more `CGALMesh`es."
  (fold-left (lambda (acc m) (acc.intersection m)) first rest))

(define cgal+ cgal-union*)
(define cgal- cgal-difference*)
(define cgal& cgal-intersection*)

(define (cgal-hull . items)
  "Compute the exact 3D convex hull of one or more `CGALMesh`es and/or `[N, 3]` point Tensors/lists."
  (let ((raw (map (lambda (x)
                    (cond ((is-a? x CGALMesh) (field x 'handle))
                          ((tensor? x) x)
                          ((pair? x) (tensor x 'dtype 'float32))
                          (else x)))
                  items)))
    (CGALMesh 'from-handle (apply cgal-convex-hull raw))))

(define (cgal-minkowski a b)
  "Compute the exact 3D Minkowski sum `a ⊕ b` of two closed `CGALMesh` solids."
  (a.minkowski b))

(define (cgal-load path)
  "Load a `.stl`, `.obj`, `.off`, or `.ply` file as a `CGALMesh`."
  (CGALMesh path))

(define (cgal-polar-array n radius mesh . opts)
  "Replicate `mesh` `n` times in a circle of `radius` around `'axis` ('y default), unioned (or merged if `'merge? #t`)."
  (let* ((cfg    (%cgal-parse-opts opts '((axis . y) (rotate-items? . #t) (merge? . #f))))
         (axis   (dict-ref cfg 'axis 'y))
         (rot?   (dict-ref cfg 'rotate-items? #t))
         (merge? (dict-ref cfg 'merge? #f))
         (items  '()))
    (for (i 0 (- n 1))
      (let* ((deg (* 360.0 (/ (* 1.0 i) n)))
             (rad (%cgal-deg->rad deg))
             (c   (cos rad)) (s (sin rad))
             (m1  (cond
                    ((eq? axis 'y)
                     ((if rot? (mesh.rotate 0 (- deg) 0) mesh) 'translate (* radius c) 0.0 (* radius s)))
                    ((eq? axis 'z)
                     ((if rot? (mesh.rotate 0 0 deg) mesh) 'translate (* radius c) (* radius s) 0.0))
                    (else
                     ((if rot? (mesh.rotate deg 0 0) mesh) 'translate 0.0 (* radius c) (* radius s))))))
        (setq items (cons m1 items))))
    (let ((ordered (reverse items)))
      (if merge?
          (apply (car ordered) 'merge (cdr ordered))
          (apply cgal-union* ordered)))))

(define (cgal-linear-array n dx dy dz mesh . opts)
  "Replicate `mesh` `n` times spaced by `(dx, dy, dz)`."
  (let* ((cfg    (%cgal-parse-opts opts '((merge? . #f))))
         (merge? (dict-ref cfg 'merge? #f))
         (items  '()))
    (for (i 0 (- n 1))
      (setq items (cons (mesh.translate (* i dx) (* i dy) (* i dz)) items)))
    (let ((ordered (reverse items)))
      (if merge?
          (apply (car ordered) 'merge (cdr ordered))
          (apply cgal-union* ordered)))))

;; ==================== Exact Bridge from `lib/opencsg.scm` CSG Trees ====================

(define (csg->cgal solid . rest)
  "Compile ANY `lib/opencsg.scm` CSG tree (`csg-cube`, `csg-difference`, `csg-union`,
`csg-intersection`, `csg-translate`, `csg-rotate`, `csg-scale`, `csg-mirror`, etc.)
into an exact, watertight, sharp-edged `CGALMesh` B-Rep solid!
Optional `[exact-nef?=#f]` forces `Nef_polyhedron_3<Epeck>` for every boolean."
  (let ((exact-nef? (if (null? rest) #f (car rest))))
    (define (eval-node node)
      (cond
        ((is-a? node CGALMesh) node)
        ((not (dict? node)) (error "csg->cgal: expected CSG node dict or CGALMesh, got" node))
        (else
         (let ((k (dict-ref node 'kind #f)))
           (cond
             ((eq? k 'prim)
              (CGALMesh (dict-ref node 'verts) (dict-ref node 'indices)))
             ((eq? k 'color)
              (eval-node (dict-ref node 'child)))
             ((eq? k 'xform)
              (let ((m (eval-node (dict-ref node 'child))))
                (m.transform (dict-ref node 'mat4))))
             ((eq? k 'union)
              (let ((cs (dict-ref node 'children)))
                (when (null? cs) (error "csg->cgal: empty union"))
                (fold-left (lambda (acc c) (acc.union (eval-node c) exact-nef?))
                           (eval-node (car cs)) (cdr cs))))
             ((eq? k 'inter)
              (let ((cs (dict-ref node 'children)))
                (when (null? cs) (error "csg->cgal: empty intersection"))
                (fold-left (lambda (acc c) (acc.intersection (eval-node c) exact-nef?))
                           (eval-node (car cs)) (cdr cs))))
             ((eq? k 'diff)
              (let ((base (eval-node (dict-ref node 'base)))
                    (subs (dict-ref node 'subs)))
                (fold-left (lambda (acc s) (acc.difference (eval-node s) exact-nef?))
                           base subs)))
             (else
              (error "csg->cgal: unknown CSG node kind" k)))))))
    (eval-node solid)))

;; ==================== Quick Interactive Viewer Bridge ====================

(define (cgal-show mesh-or-csg . opts)
  "Display a `CGALMesh` (or `opencsg` solid) interactively in a Qt 6 OpenGL `Scene3D` window.
Options: `'title \"LiTorch CGAL\"`, `'width 900`, `'height 680`, `'color '(0.32 0.72 0.94)`, `'smooth? #f`.
Returns `(list window scene)` (non-blocking inside the live REPL!)."
  (import "gl3d")
  (let* ((cfg     (%cgal-parse-opts opts '((title . "LiTorch CGAL Exact B-Rep")
                                           (width . 900) (height . 680)
                                           (color . (0.32 0.72 0.94))
                                           (smooth? . #f))))
         (m       (if (is-a? mesh-or-csg CGALMesh) mesh-or-csg (csg->cgal mesh-or-csg)))
         (tn      (m.->tensors (dict-ref cfg 'smooth? #f)))
         (col     (dict-ref cfg 'color '(0.32 0.72 0.94)))
         (win     (Window (dict-ref cfg 'title "LiTorch CGAL Exact B-Rep")
                          (dict-ref cfg 'width 900) (dict-ref cfg 'height 680)))
         (lay     (VBox))
         (sc      (Scene3D)))
    (sc.set-mesh! 'solid (car tn) (cadr tn) (caddr tn) col)
    (lay.add sc 1)
    (win.set-layout! lay)
    (win.show)
    (list win sc)))
