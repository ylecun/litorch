;; ============================================================================
;; lib/opencsg.scm — Parametric 3D Solid Modeling & OpenCSG Interface for LiTorch
;; ============================================================================
;;
;; Construct 3D solids programmatically in Lisp (OpenSCAD-style) and render them
;; in real time with hardware OpenCSG 1.8.2 inside Qt 6 + non-blocking Live REPL,
;; cast rays against CSG solids into PyTorch tensors, and export watertight binary STL!
;;
;; Build extension:
;;   ./scripts/setup_opencsg.sh    ; installs OpenCSG 1.8.2 into .opt/opencsg & builds
;;   make opencsg                  ; builds build/liblitorch_opencsg.so
;;
;; Quick start:
;;   (import "opencsg")
;;   (define part
;;     (csg-difference
;;       (csg-intersection (csg-cube 2.0 'color '(0.25 0.65 0.95))
;;                         (csg-sphere 1.32 'color '(0.95 0.72 0.25)))
;;       (csg-cylinder 0.55 3.0 'color '(0.92 0.35 0.32))
;;       (csg-rotate 90 0 0 (csg-cylinder 0.55 3.0 'color '(0.32 0.85 0.45)))
;;       (csg-rotate 0 0 90 (csg-cylinder 0.55 3.0 'color '(0.75 0.45 0.95)))))
;;   (define v (csg-show part))

(import "gui")

(try opencsg-version
     (catch _
       (ffi-load-extension (or (resolve-load-path "build/liblitorch_opencsg.so")
                               "build/liblitorch_opencsg.so"))))

;; ==================== Internal Math & 4x4 Transform Helpers ====================

(define *csg-pi* 3.141592653589793)
(define (%csg-deg->rad d) (* d (/ *csg-pi* 180.0)))

(define (%csg-parse-opts args defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs args))
      (when (not (null? xs))
        (when (null? (cdr xs)) (error "opencsg: option missing value:" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (%csg-mat4-eye) (tensor-eye 4 'dtype 'float32))

(define (%csg-mat4-translate dx dy dz)
  (tensor (list (list 1.0 0.0 0.0 (* 1.0 dx))
                (list 0.0 1.0 0.0 (* 1.0 dy))
                (list 0.0 0.0 1.0 (* 1.0 dz))
                (list 0.0 0.0 0.0 1.0)) 'dtype 'float32))

(define (%csg-mat4-scale sx sy sz)
  (tensor (list (list (* 1.0 sx) 0.0 0.0 0.0)
                (list 0.0 (* 1.0 sy) 0.0 0.0)
                (list 0.0 0.0 (* 1.0 sz) 0.0)
                (list 0.0 0.0 0.0 1.0)) 'dtype 'float32))

(define (%csg-mat4-rot-x deg)
  (let* ((r (%csg-deg->rad deg)) (c (cos r)) (s (sin r)))
    (tensor (list (list 1.0 0.0 0.0 0.0)
                  (list 0.0 c   (- s) 0.0)
                  (list 0.0 s   c     0.0)
                  (list 0.0 0.0 0.0 1.0)) 'dtype 'float32)))

(define (%csg-mat4-rot-y deg)
  (let* ((r (%csg-deg->rad deg)) (c (cos r)) (s (sin r)))
    (tensor (list (list c     0.0 s   0.0)
                  (list 0.0   1.0 0.0 0.0)
                  (list (- s) 0.0 c   0.0)
                  (list 0.0   0.0 0.0 1.0)) 'dtype 'float32)))

(define (%csg-mat4-rot-z deg)
  (let* ((r (%csg-deg->rad deg)) (c (cos r)) (s (sin r)))
    (tensor (list (list c   (- s) 0.0 0.0)
                  (list s   c     0.0 0.0)
                  (list 0.0 0.0   1.0 0.0)
                  (list 0.0 0.0   0.0 1.0)) 'dtype 'float32)))

(define (%csg-mat4-mirror nx ny nz)
  (let* ((l  (sqrt (+ (* nx nx) (* ny ny) (* nz nz))))
         (ux (/ nx (max l 1e-9)))
         (uy (/ ny (max l 1e-9)))
         (uz (/ nz (max l 1e-9))))
    (tensor (list (list (- 1.0 (* 2.0 ux ux)) (* -2.0 ux uy)        (* -2.0 ux uz)        0.0)
                  (list (* -2.0 uy ux)        (- 1.0 (* 2.0 uy uy)) (* -2.0 uy uz)        0.0)
                  (list (* -2.0 uz ux)        (* -2.0 uz uy)        (- 1.0 (* 2.0 uz uz)) 0.0)
                  (list 0.0                   0.0                   0.0                   1.0))
            'dtype 'float32)))

(define (%csg-det3 mat4)
  (let* ((m (mat4 [0:3, 0:3]))
         (a (((m.select 0 0) 'select 0 0) 'item)) (b (((m.select 0 0) 'select 0 1) 'item)) (c (((m.select 0 0) 'select 0 2) 'item))
         (d (((m.select 0 1) 'select 0 0) 'item)) (e (((m.select 0 1) 'select 0 1) 'item)) (f (((m.select 0 1) 'select 0 2) 'item))
         (g (((m.select 0 2) 'select 0 0) 'item)) (h (((m.select 0 2) 'select 0 1) 'item)) (k (((m.select 0 2) 'select 0 2) 'item)))
    (+ (* a (- (* e k) (* f h)))
       (- (* b (- (* d k) (* f g))))
       (* c (- (* d h) (* e g))))))

;; Compute per-vertex smooth/flat normals from verts [V,3] and tris [T,3]
(define (%csg-compute-face-normals verts tris)
  (let* ((v0 (nn-embedding (tris.select 1 0) verts))
         (v1 (nn-embedding (tris.select 1 1) verts))
         (v2 (nn-embedding (tris.select 1 2) verts))
         (e1 (- v1 v0))
         (e2 (- v2 v0))
         (nx (- (* (e1.select 1 1) (e2.select 1 2)) (* (e1.select 1 2) (e2.select 1 1))))
         (ny (- (* (e1.select 1 2) (e2.select 1 0)) (* (e1.select 1 0) (e2.select 1 2))))
         (nz (- (* (e1.select 1 0) (e2.select 1 1)) (* (e1.select 1 1) (e2.select 1 0))))
         (fn (tensor-stack (list nx ny nz) 1))
         (ln (+ (tensor-sqrt ((* fn fn) 'sum -1 #t)) 1e-9)))
    (/ fn ln)))

;; Build flat-shaded (unshared-vertex) mesh from indexed vertices + triangles for crisp sharp edges
(define (%csg-flat-mesh verts tris)
  (let* ((v0 (nn-embedding (tris.select 1 0) verts)) ; [T, 3]
         (v1 (nn-embedding (tris.select 1 1) verts))
         (v2 (nn-embedding (tris.select 1 2) verts))
         (nt (car v0.shape))
         (fn (%csg-compute-face-normals verts tris)) ; [T, 3]
         (vp ((tensor-stack (list v0 v1 v2) 1) 'reshape (list (* nt 3) 3)))
         (np ((tensor-stack (list fn fn fn) 1) 'reshape (list (* nt 3) 3)))
         (ix ((tensor-arange 0 (* nt 3) 'dtype 'int64) 'reshape (list nt 3))))
    (list vp np ix)))

;; Transform a primitive's (verts, normals, indices) by 4x4 matrix `M`
(define (%csg-transform-mesh verts normals tris M)
  (let* ((rot   (M [0:3, 0:3]))                          ; [3, 3]
         (tvec  ((M [0:3, 3]) 'reshape '(1 3)))          ; [1, 3]
         (v-out (+ (@ verts (rot.t)) tvec))
         ;; Normal matrix = (M_{3x3}^{-1})^T
         (inv-m (linalg-inv rot))
         (n-raw (@ normals inv-m))
         (n-len (+ (tensor-sqrt ((* n-raw n-raw) 'sum -1 #t)) 1e-9))
         (n-out (/ n-raw n-len))
         (neg?  (< (%csg-det3 M) 0.0)))
    (if neg?
        ;; Mirror reflection flips handedness -> flip triangle winding & negate normals!
        (let ((flipped (tensor-stack (list (tris.select 1 0) (tris.select 1 2) (tris.select 1 1)) 1)))
          (list v-out (- 0.0 n-out) flipped))
        (list v-out n-out tris))))

;; ==================== CSG Solid AST Representation ====================
;; Each node is a dict with 'kind:
;;   'prim  : 'verts, 'normals, 'indices, 'convexity, 'color
;;   'union : 'children (list of nodes)
;;   'inter : 'children (list of nodes)
;;   'diff  : 'base (node), 'subs (list of nodes)
;;   'xform : 'mat4 (Tensor 4x4), 'child (node)
;;   'color : 'rgb (list r g b), 'child (node)

(define (%csg-make-prim verts normals indices convexity color)
  (let ((d (make-dict)))
    (setq d.kind      'prim
          d.verts     verts
          d.normals   normals
          d.indices   indices
          d.convexity convexity
          d.color     (or color '(0.36 0.68 0.94)))
    d))

;; ==================== Built-In Closed 3D Primitives ====================

(define (csg-cube . args)
  "Create a 3D cube or rectangular box.
Usage:
  (csg-cube [size=1.0] ['center #t] ['color '(r g b)])
`size` may be a scalar or `(list sx sy sz)`."
  (let* ((has-sz? (and (not (null? args)) (not (symbol? (car args)))))
         (sz      (if has-sz? (car args) 1.0))
         (opts    (if has-sz? (cdr args) args))
         (cfg     (%csg-parse-opts opts '((center . #t) (color . #f))))
         (center? (dict-ref cfg 'center #t))
         (col     (dict-ref cfg 'color #f))
         (sx      (if (list? sz) (* 1.0 (car sz))   (* 1.0 sz)))
         (sy      (if (list? sz) (* 1.0 (cadr sz))  (* 1.0 sz)))
         (szv     (if (list? sz) (* 1.0 (caddr sz)) (* 1.0 sz)))
         (x0 (if center? (* -0.5 sx) 0.0)) (x1 (+ x0 sx))
         (y0 (if center? (* -0.5 sy) 0.0)) (y1 (+ y0 sy))
         (z0 (if center? (* -0.5 szv) 0.0)) (z1 (+ z0 szv))
         (verts (tensor (list (list x0 y0 z0) (list x1 y0 z0) (list x1 y1 z0) (list x0 y1 z0)
                              (list x0 y0 z1) (list x1 y0 z1) (list x1 y1 z1) (list x0 y1 z1))
                        'dtype 'float32))
         (tris  (tensor '((4 5 6) (4 6 7)   ; +Z
                          (1 0 3) (1 3 2)   ; -Z
                          (5 1 2) (5 2 6)   ; +X
                          (0 4 7) (0 7 3)   ; -X
                          (7 6 2) (7 2 3)   ; +Y
                          (0 1 5) (0 5 4))  ; -Y
                        'dtype 'int64))
         (fm (%csg-flat-mesh verts tris)))
    (%csg-make-prim (car fm) (cadr fm) (caddr fm) 1 col)))

(define (csg-sphere radius . opts)
  "Create a smooth UV sphere of `radius` centered at origin.
Usage: (csg-sphere radius ['segments 28] ['rings 18] ['color '(r g b)])"
  (let* ((cfg   (%csg-parse-opts opts '((segments . 28) (rings . 18) (color . #f))))
         (segs  (max 6 (dict-ref cfg 'segments 28)))
         (rings (max 4 (dict-ref cfg 'rings 18)))
         (col   (dict-ref cfg 'color #f))
         (r     (* 1.0 radius))
         (vlist '())
         (nlist '())
         (tlist '()))
    ;; North pole (index 0)
    (setq vlist (cons (list 0.0 r 0.0) vlist)
          nlist (cons (list 0.0 1.0 0.0) nlist))
    ;; Interior latitude rings 1 .. rings-1
    (for (i 1 (- rings 1))
      (let* ((phi (* *csg-pi* (/ (* 1.0 i) rings)))
             (sp  (sin phi)) (cp (cos phi)))
        (for (j 0 (- segs 1))
          (let* ((th (* 2.0 *csg-pi* (/ (* 1.0 j) segs)))
                 (nx (* sp (cos th)))
                 (ny cp)
                 (nz (* sp (sin th))))
            (setq vlist (cons (list (* r nx) (* r ny) (* r nz)) vlist)
                  nlist (cons (list nx ny nz) nlist))))))
    ;; South pole
    (let ((sp-idx (+ 1 (* (- rings 1) segs))))
      (setq vlist (cons (list 0.0 (- r) 0.0) vlist)
            nlist (cons (list 0.0 -1.0 0.0) nlist))
      ;; North cap triangles (CCW outward)
      (for (j 0 (- segs 1))
        (let ((a (+ 1 j))
              (b (+ 1 (modulo (+ j 1) segs))))
          (setq tlist (cons (list 0 b a) tlist))))
      ;; Mid quads
      (for (i 0 (- rings 3))
        (let ((row0 (+ 1 (* i segs)))
              (row1 (+ 1 (* (+ i 1) segs))))
          (for (j 0 (- segs 1))
            (let ((jn (modulo (+ j 1) segs)))
              (let ((a (+ row0 j)) (b (+ row0 jn))
                    (c (+ row1 j)) (d (+ row1 jn)))
                (setq tlist (cons (list a b d) tlist)
                      tlist (cons (list a d c) tlist)))))))
      ;; South cap triangles
      (let ((last-row (+ 1 (* (- rings 2) segs))))
        (for (j 0 (- segs 1))
          (let ((a (+ last-row j))
                (b (+ last-row (modulo (+ j 1) segs))))
            (setq tlist (cons (list a b sp-idx) tlist))))))
    (%csg-make-prim (tensor (reverse vlist) 'dtype 'float32)
                    (tensor (reverse nlist) 'dtype 'float32)
                    (tensor (reverse tlist) 'dtype 'int64)
                    1 col)))

(define (csg-cylinder r1 . rest)
  "Create a cylinder or tapered frustum along the Y axis.
Usage:
  (csg-cylinder radius height ['segments 32] ['center #t] ['color '(r g b)])
  (csg-cylinder r-bottom r-top height ['segments 32] ['center #t] ['color '(r g b)])"
  (let* ((two-r?  (and (>= (length rest) 2) (number? (car rest)) (number? (cadr rest))))
         (rb      (* 1.0 r1))
         (rt      (if two-r? (* 1.0 (car rest)) rb))
         (h       (* 1.0 (if two-r? (cadr rest) (car rest))))
         (opts    (if two-r? (cddr rest) (cdr rest)))
         (cfg     (%csg-parse-opts opts '((segments . 32) (center . #t) (color . #f))))
         (segs    (max 3 (dict-ref cfg 'segments 32)))
         (center? (dict-ref cfg 'center #t))
         (col     (dict-ref cfg 'color #f))
         (y0      (if center? (* -0.5 h) 0.0))
         (y1      (+ y0 h))
         (vlist   '())
         (nlist   '())
         (tlist   '())
         (slope   (/ (- rb rt) (max h 1e-6)))
         (slen    (sqrt (+ 1.0 (* slope slope))))
         (ny-s    (/ slope slen))
         (nr-s    (/ 1.0 slen))
         ;; Vertex layout:
         ;;   0 .. segs-1           : bottom side ring
         ;;   segs .. 2*segs-1      : top side ring
         ;;   2*segs                : bottom cap center
         ;;   2*segs+1 .. 3*segs    : bottom cap ring
         ;;   3*segs+1              : top cap center
         ;;   3*segs+2 .. 4*segs+1  : top cap ring
         (idx-bc (* 2 segs))
         (idx-br (+ (* 2 segs) 1))
         (idx-tc (+ (* 3 segs) 1))
         (idx-tr (+ (* 3 segs) 2)))
    ;; Side rings (smooth radial normals)
    (for (j 0 (- segs 1))
      (let* ((th (* 2.0 *csg-pi* (/ (* 1.0 j) segs))) (c (cos th)) (s (sin th)))
        (setq vlist (cons (list (* rb c) y0 (* rb s)) vlist)
              nlist (cons (list (* nr-s c) ny-s (* nr-s s)) nlist))))
    (for (j 0 (- segs 1))
      (let* ((th (* 2.0 *csg-pi* (/ (* 1.0 j) segs))) (c (cos th)) (s (sin th)))
        (setq vlist (cons (list (* rt c) y1 (* rt s)) vlist)
              nlist (cons (list (* nr-s c) ny-s (* nr-s s)) nlist))))
    ;; Bottom cap (flat -Y normals)
    (setq vlist (cons (list 0.0 y0 0.0) vlist)
          nlist (cons (list 0.0 -1.0 0.0) nlist))
    (for (j 0 (- segs 1))
      (let* ((th (* 2.0 *csg-pi* (/ (* 1.0 j) segs))) (c (cos th)) (s (sin th)))
        (setq vlist (cons (list (* rb c) y0 (* rb s)) vlist)
              nlist (cons (list 0.0 -1.0 0.0) nlist))))
    ;; Top cap (flat +Y normals)
    (setq vlist (cons (list 0.0 y1 0.0) vlist)
          nlist (cons (list 0.0 1.0 0.0) nlist))
    (for (j 0 (- segs 1))
      (let* ((th (* 2.0 *csg-pi* (/ (* 1.0 j) segs))) (c (cos th)) (s (sin th)))
        (setq vlist (cons (list (* rt c) y1 (* rt s)) vlist)
              nlist (cons (list 0.0 1.0 0.0) nlist))))
    ;; Side triangles (CCW outward)
    (for (j 0 (- segs 1))
      (let* ((jn (modulo (+ j 1) segs))
             (b0 j) (b1 jn) (t0 (+ segs j)) (t1 (+ segs jn)))
        (when (> rb 1e-6) (setq tlist (cons (list b0 t0 b1) tlist)))
        (when (> rt 1e-6) (setq tlist (cons (list b1 t0 t1) tlist)))
        ;; Bottom cap (-Y outward)
        (when (> rb 1e-6)
          (setq tlist (cons (list idx-bc (+ idx-br j) (+ idx-br jn)) tlist)))
        ;; Top cap (+Y outward)
        (when (> rt 1e-6)
          (setq tlist (cons (list idx-tc (+ idx-tr jn) (+ idx-tr j)) tlist)))))
    (%csg-make-prim (tensor (reverse vlist) 'dtype 'float32)
                    (tensor (reverse nlist) 'dtype 'float32)
                    (tensor (reverse tlist) 'dtype 'int64)
                    1 col)))

(define (csg-cone radius height . opts)
  "Create a cone along Y with base `radius` and `height`.
Usage: (csg-cone radius height ['segments 32] ['center #t] ['color '(r g b)])"
  (apply csg-cylinder radius 0.0 height opts))

(define (csg-prism sides radius height . opts)
  "Create a regular N-sided prism (e.g. hex bolt head with sides=6) with crisp flat faces.
Usage: (csg-prism sides radius height ['center #t] ['color '(r g b)])"
  (let* ((cfg     (%csg-parse-opts opts '((center . #t) (color . #f))))
         (center? (dict-ref cfg 'center #t))
         (col     (dict-ref cfg 'color #f))
         (poly    (let loop ((i 0) (acc '()))
                    (if (>= i sides)
                        (reverse acc)
                        (let ((a (* 2.0 *csg-pi* (/ (* 1.0 i) sides))))
                          (loop (+ i 1) (cons (list (* radius (cos a)) (* radius (sin a))) acc)))))))
    (csg-extrude-linear poly height 'center center? 'color col)))

(define (csg-torus major-r minor-r . opts)
  "Create a smooth torus in the XZ plane (convexity=2 for OpenCSG Goldfeather).
Usage: (csg-torus major-r minor-r ['major-seg 36] ['minor-seg 18] ['color '(r g b)])"
  (let* ((cfg  (%csg-parse-opts opts '((major-seg . 36) (minor-seg . 18) (color . #f))))
         (ms   (max 8 (dict-ref cfg 'major-seg 36)))
         (ns   (max 6 (dict-ref cfg 'minor-seg 18)))
         (col  (dict-ref cfg 'color #f))
         (R    (* 1.0 major-r))
         (r    (* 1.0 minor-r))
         (vlist '())
         (nlist '())
         (tlist '()))
    (for (i 0 (- ms 1))
      (let* ((u (* 2.0 *csg-pi* (/ (* 1.0 i) ms))) (cu (cos u)) (su (sin u)))
        (for (j 0 (- ns 1))
          (let* ((v (* 2.0 *csg-pi* (/ (* 1.0 j) ns))) (cv (cos v)) (sv (sin v))
                 (rr (+ R (* r cv)))
                 (px (* rr cu)) (py (* r sv)) (pz (* rr su))
                 (nx (* cv cu)) (ny sv)       (nz (* cv su)))
            (setq vlist (cons (list px py pz) vlist)
                  nlist (cons (list nx ny nz) nlist))))))
    (for (i 0 (- ms 1))
      (let ((in (modulo (+ i 1) ms)))
        (for (j 0 (- ns 1))
          (let* ((jn (modulo (+ j 1) ns))
                 (a (+ (* i ns) j))   (b (+ (* in ns) j))
                 (c (+ (* i ns) jn))  (d (+ (* in ns) jn)))
            (setq tlist (cons (list a c d) tlist)
                  tlist (cons (list a d b) tlist))))))
    (%csg-make-prim (tensor (reverse vlist) 'dtype 'float32)
                    (tensor (reverse nlist) 'dtype 'float32)
                    (tensor (reverse tlist) 'dtype 'int64)
                    2 col)))

(define (csg-polyhedron verts indices . opts)
  "Create a custom solid from `[V, 3]` float32 `verts` and `[T, 3]` int64 `indices` (lists or Tensors).
Usage: (csg-polyhedron verts indices ['convexity 2] ['smooth? #f] ['color '(r g b)])"
  (let* ((cfg  (%csg-parse-opts opts '((convexity . 2) (smooth? . #f) (color . #f))))
         (conv (dict-ref cfg 'convexity 2))
         (col  (dict-ref cfg 'color #f))
         (vt   (if (tensor? verts)   (verts.to 'float32)   (tensor verts 'dtype 'float32)))
         (it   (if (tensor? indices) (indices.to 'int64)   (tensor indices 'dtype 'int64)))
         (fm   (%csg-flat-mesh vt it)))
    (%csg-make-prim (car fm) (cadr fm) (caddr fm) conv col)))

(define (csg-extrude-linear poly-2d height . opts)
  "OpenSCAD-style linear extrusion of a 2D polygon `((x0 z0) (x1 z1) ...)` along Y.
Supports `'twist` (degrees), `'slices`, `'scale` (top scale factor), `'center`, `'color`."
  (let* ((cfg     (%csg-parse-opts opts '((center . #t) (twist . 0.0) (slices . 1)
                                          (scale . 1.0) (convexity . 2) (color . #f))))
         (center? (dict-ref cfg 'center #t))
         (twist   (* 1.0 (dict-ref cfg 'twist 0.0)))
         (slices  (max 1 (dict-ref cfg 'slices (if (> (abs twist) 1e-4) 16 1))))
         (scl     (* 1.0 (dict-ref cfg 'scale 1.0)))
         (conv    (dict-ref cfg 'convexity 2))
         (col     (dict-ref cfg 'color #f))
         (h       (* 1.0 height))
         (y0      (if center? (* -0.5 h) 0.0))
         ;; Ensure CCW winding in XZ (signed area > 0 for outward side normals)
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
    ;; Vertices for slices 0..slices
    (for (s 0 slices)
      (let* ((t  (/ (* 1.0 s) slices))
             (y  (+ y0 (* t h)))
             (sc (+ 1.0 (* t (- scl 1.0))))
             (a  (%csg-deg->rad (* t twist)))
             (ca (cos a)) (sa (sin a)))
        (for (i 0 (- n 1))
          (let* ((p  (list-ref pts i))
                 (px (* sc (car p)))
                 (pz (* sc (cadr p)))
                 (rx (- (* px ca) (* pz sa)))
                 (rz (+ (* px sa) (* pz ca))))
            (setq vlist (cons (list rx y rz) vlist))))))
    ;; Bottom and top center vertices for fan caps
    (let* ((b-ctr (* (+ slices 1) n))
           (t-ctr (+ b-ctr 1))
           (ta    (%csg-deg->rad twist))
           (tcx   (* scl (- (* cx (cos ta)) (* cz (sin ta)))))
           (tcz   (* scl (+ (* cx (sin ta)) (* cz (cos ta))))))
      (setq vlist (cons (list cx y0 cz) vlist)
            vlist (cons (list tcx (+ y0 h) tcz) vlist))
      ;; Side walls
      (for (s 0 (- slices 1))
        (let ((r0 (* s n)) (r1 (* (+ s 1) n)))
          (for (i 0 (- n 1))
            (let ((in (modulo (+ i 1) n)))
              (setq tlist (cons (list (+ r0 i) (+ r1 i) (+ r0 in)) tlist)
                    tlist (cons (list (+ r0 in) (+ r1 i) (+ r1 in)) tlist))))))
      ;; Bottom cap (-Y) & Top cap (+Y)
      (let ((top-row (* slices n)))
        (for (i 0 (- n 1))
          (let ((in (modulo (+ i 1) n)))
            (setq tlist (cons (list b-ctr i in) tlist)
                  tlist (cons (list t-ctr (+ top-row in) (+ top-row i)) tlist))))))
    (let ((fm (%csg-flat-mesh (tensor (reverse vlist) 'dtype 'float32)
                              (tensor (reverse tlist) 'dtype 'int64))))
      (%csg-make-prim (car fm) (cadr fm) (caddr fm) conv col))))

(define (csg-extrude-rotate profile-2d . opts)
  "OpenSCAD-style rotational extrusion (lathe) of a 2D closed profile `((r0 y0) (r1 y1) ...)` around Y.
All radii `r >= 0`. Usage: (csg-extrude-rotate profile ['segments 32] ['convexity 2] ['color '(r g b)])"
  (let* ((cfg  (%csg-parse-opts opts '((segments . 32) (convexity . 2) (color . #f))))
         (segs (max 6 (dict-ref cfg 'segments 32)))
         (conv (dict-ref cfg 'convexity 2))
         (col  (dict-ref cfg 'color #f))
         (m    (length profile-2d))
         (vlist '())
         (tlist '()))
    (for (s 0 (- segs 1))
      (let* ((th (* 2.0 *csg-pi* (/ (* 1.0 s) segs))) (c (cos th)) (sn (sin th)))
        (for (i 0 (- m 1))
          (let* ((p (list-ref profile-2d i))
                 (r (max 0.0 (* 1.0 (car p))))
                 (y (* 1.0 (cadr p))))
            (setq vlist (cons (list (* r c) y (* r sn)) vlist))))))
    (for (s 0 (- segs 1))
      (let ((s1 (modulo (+ s 1) segs)))
        (for (i 0 (- m 1))
          (let* ((i1 (modulo (+ i 1) m))
                 (a (+ (* s m) i))   (b (+ (* s1 m) i))
                 (c (+ (* s m) i1))  (d (+ (* s1 m) i1)))
            (setq tlist (cons (list a c d) tlist)
                  tlist (cons (list a d b) tlist))))))
    (let ((fm (%csg-flat-mesh (tensor (reverse vlist) 'dtype 'float32)
                              (tensor (reverse tlist) 'dtype 'int64))))
      (%csg-make-prim (car fm) (cadr fm) (caddr fm) conv col))))

;; ==================== CSG Boolean Operators & Transforms ====================

(define (csg-union . solids)
  "Boolean union of one or more CSG solids (A U B U ...)."
  (let ((d (make-dict)))
    (setq d.kind 'union d.children solids)
    d))

(define (csg-intersection . solids)
  "Boolean intersection of one or more CSG solids (A ∩ B ∩ ...)."
  (let ((d (make-dict)))
    (setq d.kind 'inter d.children solids)
    d))

(define (csg-difference base . subs)
  "Boolean subtraction: `base \\ (sub1 U sub2 U ...)`."
  (let ((d (make-dict)))
    (setq d.kind 'diff d.base base d.subs subs)
    d))

(define csg+ csg-union)
(define csg- csg-difference)
(define csg& csg-intersection)

(define (csg-matrix mat4 solid)
  "Apply an arbitrary 4x4 affine transform `mat4` to `solid`."
  (let ((d (make-dict)))
    (setq d.kind 'xform d.mat4 (mat4.to 'float32) d.child solid)
    d))

(define (csg-translate dx dy dz solid)
  "Translate `solid` by `(dx, dy, dz)`."
  (csg-matrix (%csg-mat4-translate dx dy dz) solid))

(define (csg-rotate ax ay az solid)
  "Rotate `solid` by `(ax, ay, az)` degrees around X, Y, Z (OpenSCAD order: Rz * Ry * Rx)."
  (let ((M (@ (%csg-mat4-rot-z az) (@ (%csg-mat4-rot-y ay) (%csg-mat4-rot-x ax)))))
    (csg-matrix M solid)))

(define (csg-scale sx . rest)
  "Scale `solid` uniformly `(csg-scale s solid)` or per-axis `(csg-scale sx sy sz solid)`."
  (if (= (length rest) 1)
      (csg-matrix (%csg-mat4-scale sx sx sx) (car rest))
      (csg-matrix (%csg-mat4-scale sx (car rest) (cadr rest)) (caddr rest))))

(define (csg-mirror nx ny nz solid)
  "Mirror `solid` across the plane through the origin with normal `(nx, ny, nz)`."
  (csg-matrix (%csg-mat4-mirror nx ny nz) solid))

(define (csg-color r g b solid)
  "Override the RGB surface color `(r, g, b)` (0..1) of `solid`."
  (let ((d (make-dict)))
    (setq d.kind 'color d.rgb (list (* 1.0 r) (* 1.0 g) (* 1.0 b)) d.child solid)
    d))

;; ==================== Parametric CAD Pattern Helpers ====================

(define (csg-polar-array n radius solid . opts)
  "Replicate `solid` `n` times in a circle of `radius` around `'axis` ('y default, or 'x / 'z)."
  (let* ((cfg   (%csg-parse-opts opts '((axis . y) (rotate-items? . #t))))
         (axis  (dict-ref cfg 'axis 'y))
         (rot?  (dict-ref cfg 'rotate-items? #t))
         (items '()))
    (for (i 0 (- n 1))
      (let* ((deg (* 360.0 (/ (* 1.0 i) n)))
             (rad (%csg-deg->rad deg))
             (c   (cos rad)) (s (sin rad))
             (s1  (cond
                    ((eq? axis 'y)
                     (csg-translate (* radius c) 0.0 (* radius s)
                                    (if rot? (csg-rotate 0 (- deg) 0 solid) solid)))
                    ((eq? axis 'z)
                     (csg-translate (* radius c) (* radius s) 0.0
                                    (if rot? (csg-rotate 0 0 deg solid) solid)))
                    (else
                     (csg-translate 0.0 (* radius c) (* radius s)
                                    (if rot? (csg-rotate deg 0 0 solid) solid))))))
        (setq items (cons s1 items))))
    (apply csg-union (reverse items))))

(define (csg-linear-array n dx dy dz solid)
  "Replicate `solid` `n` times spaced by `(dx, dy, dz)`."
  (let ((items '()))
    (for (i 0 (- n 1))
      (setq items (cons (csg-translate (* i dx) (* i dy) (* i dz) solid) items)))
    (apply csg-union (reverse items))))

;; ==================== Exact DNF Normalization for OpenCSG ====================
;; Converts any arbitrarily nested CSG tree into a union of products:
;;   list-of-products, where each product is a list of `(op . leaf-prim-dict)`
;;   with `op` in `'intersection` or `'subtraction`.

(define (%csg-dnf-intersect prods-a prods-b)
  ;; (U_i P_i) ∩ (U_j Q_j) = U_{i,j} (P_i ++ Q_j)
  (let ((out '()))
    (for-each
      (lambda (pa)
        (for-each
          (lambda (pb)
            (setq out (cons (append pa pb) out)))
          prods-b))
      prods-a)
    (reverse out)))

(define (%csg-dnf-subtract-one-product prods-a prod-b)
  ;; A \ ((X_1 ∩ ... ∩ X_r) \ (Y_1 U ... U Y_s))
  ;;   = (U_i (A \ X_i)) U (U_j (A ∩ Y_j))
  (let ((out '()))
    (for-each
      (lambda (term)
        (let ((op   (car term))
              (leaf (cdr term)))
          (if (eq? op 'intersection)
              ;; Subtract X_i from every product in prods-a
              (for-each (lambda (pa) (setq out (cons (append pa (list (cons 'subtraction leaf))) out)))
                        prods-a)
              ;; Intersect Y_j with every product in prods-a
              (for-each (lambda (pa) (setq out (cons (append pa (list (cons 'intersection leaf))) out)))
                        prods-a))))
      prod-b)
    (reverse out)))

(define (%csg-dnf-subtract prods-a prods-b)
  ;; A \ (Q_1 U Q_2 U ...) = ((A \ Q_1) \ Q_2) ...
  (fold-left (lambda (acc qb) (%csg-dnf-subtract-one-product acc qb))
             prods-a prods-b))

(define (csg-compile-dnf solid . rest)
  "Normalize any CSG tree `solid` into OpenCSG Disjunctive Normal Form (list of flat CSG products)."
  (let* ((M   (if (>= (length rest) 1) (car rest) (%csg-mat4-eye)))
         (col (if (>= (length rest) 2) (cadr rest) #f))
         (k   solid.kind))
    (cond
      ((eq? k 'prim)
       (let* ((tr   (%csg-transform-mesh solid.verts solid.normals solid.indices M))
              (leaf (make-dict)))
         (setq leaf.verts     (car tr)
               leaf.normals   (cadr tr)
               leaf.indices   (caddr tr)
               leaf.convexity solid.convexity
               leaf.color     (or col solid.color))
         (list (list (cons 'intersection leaf)))))
      ((eq? k 'xform)
       (csg-compile-dnf solid.child (@ M solid.mat4) col))
      ((eq? k 'color)
       (csg-compile-dnf solid.child M (or col solid.rgb)))
      ((eq? k 'union)
       (apply append (map (lambda (ch) (csg-compile-dnf ch M col)) solid.children)))
      ((eq? k 'inter)
       (let ((cs solid.children))
         (if (null? cs)
             '()
             (fold-left (lambda (acc ch) (%csg-dnf-intersect acc (csg-compile-dnf ch M col)))
                        (csg-compile-dnf (car cs) M col)
                        (cdr cs)))))
      ((eq? k 'diff)
       (let ((base-p (csg-compile-dnf solid.base M col)))
         (fold-left (lambda (acc sub) (%csg-dnf-subtract acc (csg-compile-dnf sub M col)))
                    base-p solid.subs)))
      (else (error "csg-compile-dnf: unknown CSG node kind:" k)))))

;; ==================== CSGViewer Qt 6 Widget Class ====================

(define-class CSGViewer (Widget)
  "Hardware-accelerated OpenCSG 1.8.2 Qt 6 viewport (`Widget` subclass).
Embeds in any LiTorch `Window`/`VBox`/`HBox` with interactive Orbit/Pan/Zoom mouse controls,
live non-blocking REPL updates, vectorized CSG ray-casting, PNG/Tensor capture, and binary STL export.

Usage:
  (define v (CSGViewer [solid]))
  (v.set-solid! my-solid)
  (v.set-camera! yaw pitch dist tx ty tz [fov])
  (v.set-algorithm! 'automatic | 'goldfeather | 'scs)
  (v.save! \"out.png\" [w h])
  (v.export-stl! \"part.stl\" [resolution=48])"

  (fields (current-solid #f))

  (constructor rest
    (setq handle (opencsg-widget-create))
    (when (not (null? rest))
      (self.set-solid! (car rest))))

  (method (set-solid! solid)
    "Compile `solid` to DNF and upload all CSG products to OpenCSG."
    (setq current-solid solid)
    (opencsg-clear! handle)
    (let ((products (csg-compile-dnf solid)))
      (for-each
        (lambda (prod)
          (opencsg-begin-product! handle)
          (for-each
            (lambda (term)
              (let* ((op   (car term))
                     (leaf (cdr term))
                     (rgb  leaf.color))
                (opencsg-add-primitive! handle
                  leaf.verts leaf.normals leaf.indices
                  op leaf.convexity
                  (car rgb) (cadr rgb) (caddr rgb))))
            prod))
        products))
    (opencsg-update! handle)
    self)

  (method (clear!)
    "Remove all solids from the viewport."
    (setq current-solid #f)
    (opencsg-clear! handle)
    self)

  (method (set-camera! yaw pitch dist tx ty tz . rest)
    "Set orbit camera parameters (radians, distance, target XYZ, optional FOV degrees)."
    (apply opencsg-set-camera! handle yaw pitch dist tx ty tz rest)
    self)

  (method (orbit-delta! dyaw . rest)
    "Increment camera orbit yaw (and optional pitch) by delta radians."
    (apply opencsg-orbit-delta! handle dyaw rest)
    self)

  (method (set-algorithm! algo)
    "Set OpenCSG algorithm: `'automatic` (default), `'goldfeather`, or `'scs`."
    (opencsg-set-option! handle 'algorithm algo)
    self)

  (method (set-depth-complexity! mode)
    "Set depth complexity strategy: `'no-sampling`, `'occlusion-query`, or `'depth-complexity`."
    (opencsg-set-option! handle 'depth-complexity mode)
    self)

  (method (set-bg! r g b)
    "Set viewport background RGB color (0..1)."
    (opencsg-set-bg! handle r g b)
    self)

  (method (set-grid! grid? axes?)
    "Show or hide the reference floor grid and RGB XYZ axes."
    (opencsg-set-grid! handle grid? axes?)
    self)

  (method (set-wireframe! wire?)
    "Toggle wireframe overlay mode."
    (opencsg-set-wireframe! handle wire?)
    self)

  (method (stats)
    "Return dict with `'products`, `'primitives`, `'triangles`, and `'algorithm`."
    (opencsg-stats handle))

  (method (raycast origins dirs)
    "Cast `[N, 3]` rays against the exact CSG solid -> `(list hits[N] dists[N] normals[N,3])`."
    (opencsg-raycast handle origins dirs))

  (method (->tensor . rest)
    "Capture rendered view as `[H, W, 4]` uint8 PyTorch RGBA Tensor."
    (apply opencsg-capture-tensor handle rest))

  (method (save! path . rest)
    "Save rendered CSG view to PNG at `path` (optional `width height`)."
    (apply opencsg-save-png! handle path rest))

  (method (export-stl! path . rest)
    "Extract watertight binary STL mesh of the CSG solid via Surface Nets (optional `resolution=48`)."
    (apply opencsg-export-stl! handle path rest)))

(define (csg-show solid . opts)
  "Quick one-liner to display any CSG `solid` in an interactive non-blocking Qt 6 OpenCSG window.
Returns `(list window viewer)` so you can update `(v.set-solid! ...)` live from the REPL!"
  (let* ((cfg    (%csg-parse-opts opts '((title . "LiTorch OpenCSG") (width . 900) (height . 680))))
         (win    (Window (dict-ref cfg 'title "LiTorch OpenCSG")
                         (dict-ref cfg 'width 900) (dict-ref cfg 'height 680)))
         (layout (VBox))
         (viewer (CSGViewer solid)))
    (layout.add viewer 1)
    (win.set-layout! layout)
    (win.show)
    (list win viewer)))
