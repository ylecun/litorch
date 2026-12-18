;; LiTorch 3D Graphics Library (`lib/gl3d.scm`)
;;
;; Hardware-accelerated Qt 6 OpenGL 3.3 Core 3D rendering widget (`Scene3D`),
;; vectorized PyTorch procedural mesh generators, Wavefront .obj loading,
;; heightfield surface plotting, and 4x4 homogeneous transform helpers.
;;
;; Because `Scene3D` inherits from `Widget` (`lib/gui.scm`), it embeds directly
;; inside `Window`, `VBox`, `HBox`, and `Grid` layouts alongside buttons,
;; sliders, timers, and the non-blocking Live REPL.

(import "gui")

(try gl3d-new
     (catch _
       (ffi-load-extension (or (resolve-load-path "build/liblitorch_gl3d.so")
                               "build/liblitorch_gl3d.so"))))

(define %gl3d-pi 3.141592653589793)

;; ==================== Internal Helpers ====================

(define (%gl3d-parse-opts opts)
  ;; Parse alternating key-value option list: ('color "#fff" 'pos '(0 1 0) ...)
  (let loop ((xs opts) (acc '()))
    (cond
      ((null? xs) acc)
      ((null? (cdr xs))
       (error "gl3d: odd number of keyword option arguments near" (car xs)))
      (else
       (loop (cddr xs) (cons (cons (car xs) (cadr xs)) acc))))))

(define (%gl3d-opt alist key default)
  (let ((p (assq key alist)))
    (if p (cdr p) default)))

(define (%gl3d-deg->rad deg)
  (* deg (/ %gl3d-pi 180.0)))

(define (%gl3d-grid-indices rows cols flip-winding?)
  ;; Build triangle indices for a (rows x cols) vertex grid (row-major).
  ;; Returns 1D int64 tensor of length (rows - 1) * (cols - 1) * 6.
  (let* ((r (tensor-arange 0 (- rows 1) 1))
         (c (tensor-arange 0 (- cols 1) 1))
         (rr ((r 'unsqueeze 1) 'expand (list (- rows 1) (- cols 1))))
         (cc ((c 'unsqueeze 0) 'expand (list (- rows 1) (- cols 1))))
         (i0 (+ (* rr cols) cc))
         (i1 (+ i0 1))
         (i2 (+ i0 cols))
         (i3 (+ i2 1))
         (tris (if flip-winding?
                   (tensor-stack (list i0 i1 i3 i0 i3 i2) 2)
                   (tensor-stack (list i0 i2 i3 i0 i3 i1) 2))))
    ((tris 'reshape '(-1)) 'to 'int64)))

;; ==================== Mesh Record Helpers ====================

(define (mesh-make verts normals uvs indices . rest)
  "Construct a 3D mesh record from PyTorch tensors (verts [N,3], normals [N,3] or #f, uvs [N,2] or #f, indices [M] or #f, [colors [N,3] or #f])."
  (let ((colors (if (null? rest) #f (car rest))))
    (list 'mesh verts normals uvs indices colors)))

(define (mesh? x)
  "Return #t if x is a 3D mesh record."
  (and (pair? x) (eq? (car x) 'mesh)))

(define (mesh-vertices m) "Return the [N, 3] vertex positions tensor of mesh m." (list-ref m 1))
(define (mesh-normals m)  "Return the [N, 3] vertex normals tensor (or #f) of mesh m." (list-ref m 2))
(define (mesh-uvs m)      "Return the [N, 2] texture UV tensor (or #f) of mesh m." (list-ref m 3))
(define (mesh-indices m)  "Return the [M] triangle index tensor (or #f) of mesh m." (list-ref m 4))
(define (mesh-colors m)   "Return the [N, 3] per-vertex RGB tensor (or #f) of mesh m." (list-ref m 5))

;; ==================== Vectorized Colormaps ====================

(define (%gl3d-colormap-lut name)
  ;; 5-stop RGB LUTs in [0, 1] for smooth heightfield shading
  (cond
    ((eq? name 'plasma)
     '((0.05 0.03 0.53) (0.49 0.01 0.66) (0.80 0.28 0.47) (0.97 0.58 0.25) (0.94 0.98 0.13)))
    ((eq? name 'coolwarm)
     '((0.23 0.30 0.75) (0.55 0.69 0.99) (0.87 0.87 0.87) (0.96 0.63 0.50) (0.71 0.02 0.15)))
    ((eq? name 'terrain)
     '((0.12 0.27 0.55) (0.18 0.58 0.48) (0.46 0.74 0.34) (0.76 0.65 0.42) (0.96 0.97 0.98)))
    (else ;; 'viridis
     '((0.27 0.00 0.33) (0.23 0.32 0.55) (0.13 0.57 0.55) (0.37 0.79 0.38) (0.99 0.91 0.14)))))

(define (gl3d-colormap t . rest)
  "Map a 1D or ND float tensor t (values normalized to [0,1]) to RGB colors [..., 3] using 'viridis (default), 'plasma, 'coolwarm, or 'terrain."
  (let* ((cmap (if (null? rest) 'viridis (car rest)))
         (stops (%gl3d-colormap-lut cmap))
         (x (tensor-clamp ((t 'to 'cpu) 'to 'float32) 0.0 1.0))
         (s (* x 4.0))
         (c0 (tensor (list-ref stops 0)))
         (c1 (tensor (list-ref stops 1)))
         (c2 (tensor (list-ref stops 2)))
         (c3 (tensor (list-ref stops 3)))
         (c4 (tensor (list-ref stops 4)))
         (w0 (tensor-clamp (- 1.0 s) 0.0 1.0))
         (w1 (tensor-clamp (- 1.0 (abs (- s 1.0))) 0.0 1.0))
         (w2 (tensor-clamp (- 1.0 (abs (- s 2.0))) 0.0 1.0))
         (w3 (tensor-clamp (- 1.0 (abs (- s 3.0))) 0.0 1.0))
         (w4 (tensor-clamp (- s 3.0) 0.0 1.0))
         (shape (append (x 'shape) '(1)))
         (u0 (w0 'reshape shape))
         (u1 (w1 'reshape shape))
         (u2 (w2 'reshape shape))
         (u3 (w3 'reshape shape))
         (u4 (w4 'reshape shape)))
    (+ (* u0 c0) (* u1 c1) (* u2 c2) (* u3 c3) (* u4 c4))))

;; ==================== Procedural Mesh Generators ====================

(define (mesh-cube . rest)
  "Create a unit-centered cube mesh of edge length `size` (default 1.0) with crisp flat normals and per-face UVs."
  (let* ((sz (if (null? rest) 1.0 (car rest)))
         (h (* 0.5 sz))
         (nh (- h))
         (verts (tensor (list
                          ;; +Z (front)
                          (list nh nh h) (list h nh h) (list h h h) (list nh h h)
                          ;; -Z (back)
                          (list h nh nh) (list nh nh nh) (list nh h nh) (list h h nh)
                          ;; +X (right)
                          (list h nh h) (list h nh nh) (list h h nh) (list h h h)
                          ;; -X (left)
                          (list nh nh nh) (list nh nh h) (list nh h h) (list nh h nh)
                          ;; +Y (top)
                          (list nh h h) (list h h h) (list h h nh) (list nh h nh)
                          ;; -Y (bottom)
                          (list nh nh nh) (list h nh nh) (list h nh h) (list nh nh h))))
         (norms (tensor '((0 0 1) (0 0 1) (0 0 1) (0 0 1)
                          (0 0 -1) (0 0 -1) (0 0 -1) (0 0 -1)
                          (1 0 0) (1 0 0) (1 0 0) (1 0 0)
                          (-1 0 0) (-1 0 0) (-1 0 0) (-1 0 0)
                          (0 1 0) (0 1 0) (0 1 0) (0 1 0)
                          (0 -1 0) (0 -1 0) (0 -1 0) (0 -1 0))))
         (uvs (tensor '((0 0) (1 0) (1 1) (0 1)
                        (0 0) (1 0) (1 1) (0 1)
                        (0 0) (1 0) (1 1) (0 1)
                        (0 0) (1 0) (1 1) (0 1)
                        (0 0) (1 0) (1 1) (0 1)
                        (0 0) (1 0) (1 1) (0 1))))
         (idx ((tensor '(0 1 2 0 2 3
                         4 5 6 4 6 7
                         8 9 10 8 10 11
                         12 13 14 12 14 15
                         16 17 18 16 18 19
                         20 21 22 20 22 23)) 'to 'int64)))
    (mesh-make (verts 'to 'float32) (norms 'to 'float32) (uvs 'to 'float32) idx)))

(define (mesh-plane . rest)
  "Create a horizontal XZ plane mesh: (mesh-plane [w=4.0] [d=4.0] [nx=1] [nz=1])."
  (let* ((w  (if (>= (length rest) 1) (list-ref rest 0) 4.0))
         (d  (if (>= (length rest) 2) (list-ref rest 1) w))
         (nx (if (>= (length rest) 3) (list-ref rest 2) 1))
         (nz (if (>= (length rest) 4) (list-ref rest 3) nx))
         (cols (+ nx 1))
         (rows (+ nz 1))
         (xs (tensor-linspace (* -0.5 w) (* 0.5 w) cols))
         (zs (tensor-linspace (* -0.5 d) (* 0.5 d) rows))
         (us (tensor-linspace 0.0 1.0 cols))
         (vs (tensor-linspace 0.0 1.0 rows))
         (xx ((xs 'unsqueeze 0) 'expand (list rows cols)))
         (zz ((zs 'unsqueeze 1) 'expand (list rows cols)))
         (yy (tensor-zeros (list rows cols)))
         (uu ((us 'unsqueeze 0) 'expand (list rows cols)))
         (vv ((vs 'unsqueeze 1) 'expand (list rows cols)))
         (verts ((tensor-stack (list xx yy zz) 2) 'reshape '(-1 3)))
         (normals (tensor-cat (list (tensor-zeros (list (* rows cols) 1))
                                    (tensor-ones  (list (* rows cols) 1))
                                    (tensor-zeros (list (* rows cols) 1))) 1))
         (uvs ((tensor-stack (list uu vv) 2) 'reshape '(-1 2)))
         (idx (%gl3d-grid-indices rows cols #f)))
    (mesh-make (verts 'to 'float32) (normals 'to 'float32) (uvs 'to 'float32) idx)))

(define (mesh-sphere . rest)
  "Create a smooth UV sphere mesh: (mesh-sphere [radius=1.0] [stacks=24] [slices=36])."
  (let* ((radius (if (>= (length rest) 1) (list-ref rest 0) 1.0))
         (stacks (if (>= (length rest) 2) (list-ref rest 1) 24))
         (slices (if (>= (length rest) 3) (list-ref rest 2) 36))
         (rows (+ stacks 1))
         (cols (+ slices 1))
         (phi   (tensor-linspace 0.0 %gl3d-pi rows))
         (theta (tensor-linspace 0.0 (* 2.0 %gl3d-pi) cols))
         (pp ((phi 'unsqueeze 1) 'expand (list rows cols)))
         (tt ((theta 'unsqueeze 0) 'expand (list rows cols)))
         (sp (sin pp))
         (nx (* sp (cos tt)))
         (ny (cos pp))
         (nz (* sp (sin tt)))
         (normals ((tensor-stack (list nx ny nz) 2) 'reshape '(-1 3)))
         (verts (* normals radius))
         (uu (((tensor-linspace 0.0 1.0 cols) 'unsqueeze 0) 'expand (list rows cols)))
         (vv (((tensor-linspace 0.0 1.0 rows) 'unsqueeze 1) 'expand (list rows cols)))
         (uvs ((tensor-stack (list uu vv) 2) 'reshape '(-1 2)))
         (idx (%gl3d-grid-indices rows cols #t)))
    (mesh-make (verts 'to 'float32) (normals 'to 'float32) (uvs 'to 'float32) idx)))

(define (mesh-torus . rest)
  "Create a smooth torus mesh in the XZ plane: (mesh-torus [R=1.0] [r=0.35] [major-seg=40] [minor-seg=24])."
  (let* ((R   (if (>= (length rest) 1) (list-ref rest 0) 1.0))
         (r   (if (>= (length rest) 2) (list-ref rest 1) 0.35))
         (maj (if (>= (length rest) 3) (list-ref rest 2) 40))
         (min (if (>= (length rest) 4) (list-ref rest 3) 24))
         (rows (+ min 1))
         (cols (+ maj 1))
         (u (tensor-linspace 0.0 (* 2.0 %gl3d-pi) cols))
         (v (tensor-linspace 0.0 (* 2.0 %gl3d-pi) rows))
         (uu ((u 'unsqueeze 0) 'expand (list rows cols)))
         (vv ((v 'unsqueeze 1) 'expand (list rows cols)))
         (cu (cos uu)) (su (sin uu))
         (cv (cos vv)) (sv (sin vv))
         (rad (+ R (* r cv)))
         (vx (* rad cu))
         (vy (* r sv))
         (vz (* rad su))
         (nx (* cv cu))
         (ny sv)
         (nz (* cv su))
         (verts   ((tensor-stack (list vx vy vz) 2) 'reshape '(-1 3)))
         (normals ((tensor-stack (list nx ny nz) 2) 'reshape '(-1 3)))
         (tu (((tensor-linspace 0.0 1.0 cols) 'unsqueeze 0) 'expand (list rows cols)))
         (tv (((tensor-linspace 0.0 1.0 rows) 'unsqueeze 1) 'expand (list rows cols)))
         (uvs ((tensor-stack (list tu tv) 2) 'reshape '(-1 2)))
         (idx (%gl3d-grid-indices rows cols #f)))
    (mesh-make (verts 'to 'float32) (normals 'to 'float32) (uvs 'to 'float32) idx)))

(define (mesh-cylinder . rest)
  "Create a cylinder mesh along the Y axis: (mesh-cylinder [radius=0.5] [height=1.5] [segments=32] [caps?=#t])."
  (let* ((rad  (if (>= (length rest) 1) (list-ref rest 0) 0.5))
         (h    (if (>= (length rest) 2) (list-ref rest 1) 1.5))
         (seg  (if (>= (length rest) 3) (list-ref rest 2) 32))
         (caps (if (>= (length rest) 4) (list-ref rest 3) #t))
         (hh   (* 0.5 h))
         (cols (+ seg 1))
         (theta (tensor-linspace 0.0 (* 2.0 %gl3d-pi) cols))
         (ct (cos theta))
         (st (sin theta))
         (ys (tensor (list hh (- hh))))
         (cc ((ct 'unsqueeze 0) 'expand (list 2 cols)))
         (ss ((st 'unsqueeze 0) 'expand (list 2 cols)))
         (yy ((ys 'unsqueeze 1) 'expand (list 2 cols)))
         (s-verts   ((tensor-stack (list (* cc rad) yy (* ss rad)) 2) 'reshape '(-1 3)))
         (s-normals ((tensor-stack (list cc (tensor-zeros (list 2 cols)) ss) 2) 'reshape '(-1 3)))
         (s-uu (((tensor-linspace 0.0 1.0 cols) 'unsqueeze 0) 'expand (list 2 cols)))
         (s-vv (((tensor '(1.0 0.0)) 'unsqueeze 1) 'expand (list 2 cols)))
         (s-uvs ((tensor-stack (list s-uu s-vv) 2) 'reshape '(-1 2)))
         (s-idx (%gl3d-grid-indices 2 cols #t)))
    (if (not caps)
        (mesh-make (s-verts 'to 'float32) (s-normals 'to 'float32) (s-uvs 'to 'float32) s-idx)
        (let* ((nv-side (* 2 cols))
               ;; Top cap: center + ring
               (top-c (tensor (list (list 0.0 hh 0.0))))
               (top-ring (tensor-stack (list (* ct rad) (tensor-full (list cols) hh) (* st rad)) 1))
               (top-v (tensor-cat (list top-c top-ring) 0))
               (top-n (tensor-cat (list (tensor-zeros (list (+ cols 1) 1))
                                        (tensor-ones  (list (+ cols 1) 1))
                                        (tensor-zeros (list (+ cols 1) 1))) 1))
               (top-uv (tensor-cat (list (tensor '((0.5 0.5)))
                                         (tensor-stack (list (+ 0.5 (* 0.5 ct)) (+ 0.5 (* 0.5 st))) 1)) 0))
               (k (tensor-arange 0 seg 1))
               (top-c-idx (tensor-full (list seg) nv-side))
               (top-i1 (+ (+ nv-side 1) k))
               (top-i2 (+ (+ nv-side 2) k))
               (top-idx (((tensor-stack (list top-c-idx top-i2 top-i1) 1) 'reshape '(-1)) 'to 'int64))
               ;; Bottom cap: center + ring
               (nv-bot (+ nv-side cols 1))
               (bot-c (tensor (list (list 0.0 (- hh) 0.0))))
               (bot-ring (tensor-stack (list (* ct rad) (tensor-full (list cols) (- hh)) (* st rad)) 1))
               (bot-v (tensor-cat (list bot-c bot-ring) 0))
               (bot-n (tensor-cat (list (tensor-zeros (list (+ cols 1) 1))
                                        (tensor-full  (list (+ cols 1) 1) -1.0)
                                        (tensor-zeros (list (+ cols 1) 1))) 1))
               (bot-uv top-uv)
               (bot-c-idx (tensor-full (list seg) nv-bot))
               (bot-i1 (+ (+ nv-bot 1) k))
               (bot-i2 (+ (+ nv-bot 2) k))
               (bot-idx (((tensor-stack (list bot-c-idx bot-i1 bot-i2) 1) 'reshape '(-1)) 'to 'int64)))
          (mesh-make ((tensor-cat (list s-verts top-v bot-v) 0) 'to 'float32)
                     ((tensor-cat (list s-normals top-n bot-n) 0) 'to 'float32)
                     ((tensor-cat (list s-uvs top-uv bot-uv) 0) 'to 'float32)
                     (tensor-cat (list s-idx top-idx bot-idx) 0))))))

(define (mesh-surface z-grid . rest)
  "Build a 3D heightfield surface mesh from a 2D [H, W] PyTorch tensor `z-grid`.\nUsage: (mesh-surface z-grid [x-min=-3] [x-max=3] [z-min=-3] [z-max=3] [colormap='viridis])"
  (let* ((y ((z-grid 'to 'cpu) 'to 'float32))
         (shp (y 'shape))
         (H (car shp))
         (W (cadr shp))
         (x-min (if (>= (length rest) 1) (list-ref rest 0) -3.0))
         (x-max (if (>= (length rest) 2) (list-ref rest 1)  3.0))
         (z-min (if (>= (length rest) 3) (list-ref rest 2) -3.0))
         (z-max (if (>= (length rest) 4) (list-ref rest 3)  3.0))
         (cmap  (if (>= (length rest) 5) (list-ref rest 4) 'viridis))
         (xs (tensor-linspace x-min x-max W))
         (zs (tensor-linspace z-min z-max H))
         (xx ((xs 'unsqueeze 0) 'expand (list H W)))
         (zz ((zs 'unsqueeze 1) 'expand (list H W)))
         (dx (/ (- x-max x-min) (max 1 (- W 1))))
         (dz (/ (- z-max z-min) (max 1 (- H 1))))
         ;; Vectorized central finite differences with boundary clamping
         (y-pad-x (tensor-cat (list (y 'slice 1 0 1) y (y 'slice 1 (- W 1) W)) 1))
         (dydx (/ (- (y-pad-x 'slice 1 2 (+ W 2)) (y-pad-x 'slice 1 0 W)) (* 2.0 dx)))
         (y-pad-z (tensor-cat (list (y 'slice 0 0 1) y (y 'slice 0 (- H 1) H)) 0))
         (dydz (/ (- (y-pad-z 'slice 0 2 (+ H 2)) (y-pad-z 'slice 0 0 H)) (* 2.0 dz)))
         (nx (- dydx))
         (ny (tensor-ones (list H W)))
         (nz (- dydz))
         (nlen (sqrt (+ (* nx nx) (* ny ny) (* nz nz) 1e-12)))
         (verts ((tensor-stack (list xx y zz) 2) 'reshape '(-1 3)))
         (norms ((tensor-stack (list (/ nx nlen) (/ ny nlen) (/ nz nlen)) 2) 'reshape '(-1 3)))
         (uu (((tensor-linspace 0.0 1.0 W) 'unsqueeze 0) 'expand (list H W)))
         (vv (((tensor-linspace 0.0 1.0 H) 'unsqueeze 1) 'expand (list H W)))
         (uvs ((tensor-stack (list uu vv) 2) 'reshape '(-1 2)))
         (idx (%gl3d-grid-indices H W #f))
         (colors (if cmap
                     (let* ((ymin ((y 'min) 'item))
                            (ymax ((y 'max) 'item))
                            (span (max 1e-6 (- ymax ymin)))
                            (norm-y (/ (- y ymin) span)))
                       ((gl3d-colormap norm-y cmap) 'reshape '(-1 3)))
                     #f)))
    (mesh-make (verts 'to 'float32) (norms 'to 'float32) (uvs 'to 'float32) idx colors)))

(define (mesh-load-obj path)
  "Load a Wavefront .obj 3D model file into a mesh record (computing smooth normals automatically if absent)."
  (let ((parts (gl3d-load-obj path)))
    (mesh-make (list-ref parts 0)
               (list-ref parts 1)
               (list-ref parts 2)
               (list-ref parts 3))))

(define (mesh-grid . rest)
  "Build line vertices [N, 3] for an XZ ground grid: (mesh-grid [half-extent=5.0] [step=1.0])."
  (let* ((half (if (>= (length rest) 1) (list-ref rest 0) 5.0))
         (step (if (>= (length rest) 2) (list-ref rest 1) 1.0))
         (n (inexact->exact (floor (/ half step))))
         (pts '()))
    (let loop ((i (- n)))
      (when (<= i n)
        (let ((v (* i step)))
          (setq pts (cons (list v 0.0 (- half))
                          (cons (list v 0.0 half)
                                (cons (list (- half) 0.0 v)
                                      (cons (list half 0.0 v) pts))))))
        (loop (+ i 1))))
    ((tensor pts) 'to 'float32)))

(define (mesh-axes . rest)
  "Build RGB XYZ coordinate axis line geometry: returns (list verts [6,3] colors [6,3])."
  (let ((len (if (null? rest) 2.0 (car rest))))
    (list ((tensor (list (list 0.0 0.0 0.0) (list len 0.0 0.0)
                         (list 0.0 0.0 0.0) (list 0.0 len 0.0)
                         (list 0.0 0.0 0.0) (list 0.0 0.0 len))) 'to 'float32)
          ((tensor '((0.95 0.25 0.25) (0.95 0.25 0.25)
                     (0.25 0.90 0.35) (0.25 0.90 0.35)
                     (0.28 0.58 0.98) (0.28 0.58 0.98))) 'to 'float32))))

;; ==================== 4x4 Homogeneous Transform Matrices ====================

(define (mat4-identity)
  "Return a [4, 4] float32 identity matrix tensor."
  ((tensor-eye 4) 'to 'float32))

(define (mat4-translate tx ty tz)
  "Return a [4, 4] float32 translation matrix tensor."
  ((tensor (list (list 1.0 0.0 0.0 tx)
                 (list 0.0 1.0 0.0 ty)
                 (list 0.0 0.0 1.0 tz)
                 (list 0.0 0.0 0.0 1.0))) 'to 'float32))

(define (mat4-scale sx . rest)
  "Return a [4, 4] float32 scale matrix tensor: (mat4-scale s) or (mat4-scale sx sy sz)."
  (let ((sy (if (>= (length rest) 1) (list-ref rest 0) sx))
        (sz (if (>= (length rest) 2) (list-ref rest 1) sx)))
    ((tensor (list (list sx  0.0 0.0 0.0)
                   (list 0.0 sy  0.0 0.0)
                   (list 0.0 0.0 sz  0.0)
                   (list 0.0 0.0 0.0 1.0))) 'to 'float32)))

(define (mat4-rotate-x deg)
  "Return a [4, 4] float32 rotation matrix about the X axis (angle in degrees)."
  (let* ((r (%gl3d-deg->rad deg)) (c (cos r)) (s (sin r)))
    ((tensor (list (list 1.0 0.0 0.0 0.0)
                   (list 0.0 c (- s) 0.0)
                   (list 0.0 s   c   0.0)
                   (list 0.0 0.0 0.0 1.0))) 'to 'float32)))

(define (mat4-rotate-y deg)
  "Return a [4, 4] float32 rotation matrix about the Y axis (angle in degrees)."
  (let* ((r (%gl3d-deg->rad deg)) (c (cos r)) (s (sin r)))
    ((tensor (list (list c   0.0 s   0.0)
                   (list 0.0 1.0 0.0 0.0)
                   (list (- s) 0.0 c 0.0)
                   (list 0.0 0.0 0.0 1.0))) 'to 'float32)))

(define (mat4-rotate-z deg)
  "Return a [4, 4] float32 rotation matrix about the Z axis (angle in degrees)."
  (let* ((r (%gl3d-deg->rad deg)) (c (cos r)) (s (sin r)))
    ((tensor (list (list c (- s) 0.0 0.0)
                   (list s   c   0.0 0.0)
                   (list 0.0 0.0 1.0 0.0)
                   (list 0.0 0.0 0.0 1.0))) 'to 'float32)))

(define (mat4-mul a . rest)
  "Multiply two or more [4, 4] transform matrices left-to-right."
  (let loop ((acc a) (xs rest))
    (if (null? xs) acc
        (loop (@ acc (car xs)) (cdr xs)))))

;; ==================== Scene3D Widget Class ====================

(define-class Scene3D (Widget)
  "Hardware-accelerated OpenGL 3.3 Core 3D viewport widget (inherits from Widget).\nSupports interactive mouse Orbit (left-drag), Pan (right-drag or Shift+left-drag), and Zoom (wheel)."
  (constructor args
    "Create a Scene3D widget with optional (width height), default 640x480."
    (setq handle (apply gl3d-new args)))

  (method (set-orbit! yaw pitch dist . rest)
    "Set orbit camera angles (degrees), distance, and optional target '(x y z)."
    (apply gl3d-set-orbit! handle yaw pitch dist rest)
    self)

  (method (orbit-delta! dyaw . rest)
    "Increment orbit camera yaw (and optional pitch) without overwriting user drag/zoom/pan; paused while mouse is held."
    (apply gl3d-orbit-delta! handle dyaw rest)
    self)

  (method (set-camera! eye . rest)
    "Set explicit look-at camera: (set-camera! eye [target='(0 0 0)] [up='(0 1 0)])."
    (apply gl3d-set-camera! handle eye rest)
    self)

  (method (set-perspective! fov . rest)
    "Set perspective projection: (set-perspective! fov-deg [near=0.05] [far=200.0])."
    (apply gl3d-set-perspective! handle fov rest)
    self)

  (method (set-bg! . args)
    "Set viewport background color: (set-bg! r g b) or (set-bg! \"#121826\")."
    (apply gl3d-set-bg! handle args)
    self)

  (method (set-light! pos . rest)
    "Configure primary light: (set-light! pos [color] [ambient] [specular] [shininess])."
    (apply gl3d-set-light! handle pos rest)
    self)

  (method (set-wireframe! enabled?)
    "Toggle wireframe polygon rendering mode."
    (gl3d-set-wireframe! handle enabled?)
    self)

  (method (add-mesh! mesh-or-verts . opts)
    "Add a triangle mesh to the scene and return its integer object ID.\nAccepts a mesh record from `mesh-*` or a raw [N,3] vertex tensor.\nKeyword options: 'color, 'pos, 'rot, 'scale, 'matrix, 'texture, 'unlit, 'vertex-colors, 'normals, 'uvs, 'indices."
    (let* ((kv (%gl3d-parse-opts opts))
           (is-m (mesh? mesh-or-verts))
           (verts   (if is-m (mesh-vertices mesh-or-verts) mesh-or-verts))
           (normals (if is-m (or (%gl3d-opt kv 'normals #f) (mesh-normals mesh-or-verts))
                             (%gl3d-opt kv 'normals #f)))
           (uvs     (if is-m (or (%gl3d-opt kv 'uvs #f) (mesh-uvs mesh-or-verts))
                             (%gl3d-opt kv 'uvs #f)))
           (indices (if is-m (or (%gl3d-opt kv 'indices #f) (mesh-indices mesh-or-verts))
                             (%gl3d-opt kv 'indices #f)))
           (vcols   (if is-m (or (%gl3d-opt kv 'vertex-colors #f) (mesh-colors mesh-or-verts))
                             (%gl3d-opt kv 'vertex-colors #f)))
           (color   (%gl3d-opt kv 'color (if vcols '(1.0 1.0 1.0 1.0) '(0.82 0.86 0.92 1.0))))
           (unlit   (%gl3d-opt kv 'unlit #f))
           (id      (gl3d-add-object! handle 'triangles verts normals vcols uvs indices color unlit 1.0))
           (pos     (%gl3d-opt kv 'pos #f))
           (rot     (%gl3d-opt kv 'rot #f))
           (scl     (%gl3d-opt kv 'scale #f))
           (mat     (%gl3d-opt kv 'matrix #f))
           (tex     (%gl3d-opt kv 'texture #f)))
      (when (or pos rot scl)
        (gl3d-set-transform! handle id (or pos '(0 0 0)) (or rot '(0 0 0)) (or scl 1.0)))
      (when mat (gl3d-set-matrix! handle id mat))
      (when tex (gl3d-set-texture! handle id tex))
      id))

  (method (add-points! verts . opts)
    "Add a 3D point cloud ([N,3] tensor) and return its object ID.\nKeyword options: 'color, 'vertex-colors, 'size (default 5.0), 'pos, 'rot, 'scale, 'matrix, 'unlit (default #t)."
    (let* ((kv (%gl3d-parse-opts opts))
           (vcols (%gl3d-opt kv 'vertex-colors #f))
           (color (%gl3d-opt kv 'color (if vcols '(1.0 1.0 1.0 1.0) '(0.35 0.85 1.0 1.0))))
           (unlit (%gl3d-opt kv 'unlit #t))
           (sz    (%gl3d-opt kv 'size 5.0))
           (id    (gl3d-add-object! handle 'points verts #f vcols #f #f color unlit sz))
           (pos   (%gl3d-opt kv 'pos #f))
           (rot   (%gl3d-opt kv 'rot #f))
           (scl   (%gl3d-opt kv 'scale #f))
           (mat   (%gl3d-opt kv 'matrix #f)))
      (when (or pos rot scl)
        (gl3d-set-transform! handle id (or pos '(0 0 0)) (or rot '(0 0 0)) (or scl 1.0)))
      (when mat (gl3d-set-matrix! handle id mat))
      id))

  (method (add-lines! verts . opts)
    "Add 3D line segments ([N,3] pairs or indexed) and return its object ID.\nKeyword options: 'indices, 'color, 'vertex-colors, 'width (default 1.5), 'pos, 'rot, 'scale, 'matrix, 'unlit (default #t)."
    (let* ((kv (%gl3d-parse-opts opts))
           (vcols (%gl3d-opt kv 'vertex-colors #f))
           (idx   (%gl3d-opt kv 'indices #f))
           (color (%gl3d-opt kv 'color (if vcols '(1.0 1.0 1.0 1.0) '(0.55 0.65 0.78 1.0))))
           (unlit (%gl3d-opt kv 'unlit #t))
           (w     (%gl3d-opt kv 'width 1.5))
           (id    (gl3d-add-object! handle 'lines verts #f vcols #f idx color unlit w))
           (pos   (%gl3d-opt kv 'pos #f))
           (rot   (%gl3d-opt kv 'rot #f))
           (scl   (%gl3d-opt kv 'scale #f))
           (mat   (%gl3d-opt kv 'matrix #f)))
      (when (or pos rot scl)
        (gl3d-set-transform! handle id (or pos '(0 0 0)) (or rot '(0 0 0)) (or scl 1.0)))
      (when mat (gl3d-set-matrix! handle id mat))
      id))

  (method (add-surface! z-grid . opts)
    "Add a 2D [H, W] PyTorch tensor heightfield surface and return its object ID.\nKeyword options: 'x-min, 'x-max, 'z-min, 'z-max, 'colormap (default 'viridis), 'color, 'pos, 'rot, 'scale, 'matrix."
    (let* ((kv (%gl3d-parse-opts opts))
           (xmin (%gl3d-opt kv 'x-min -3.0))
           (xmax (%gl3d-opt kv 'x-max  3.0))
           (zmin (%gl3d-opt kv 'z-min -3.0))
           (zmax (%gl3d-opt kv 'z-max  3.0))
           (cmap (%gl3d-opt kv 'colormap 'viridis))
           (m (mesh-surface z-grid xmin xmax zmin zmax cmap)))
      (apply self 'add-mesh! m opts)))

  (method (add-grid! . rest)
    "Add an XZ ground reference grid: (add-grid! [half-extent=5.0] [step=1.0] [color=\"#334155\"])."
    (let* ((half  (if (>= (length rest) 1) (list-ref rest 0) 5.0))
           (step  (if (>= (length rest) 2) (list-ref rest 1) 1.0))
           (color (if (>= (length rest) 3) (list-ref rest 2) "#334155")))
      (self 'add-lines! (mesh-grid half step) 'color color)))

  (method (add-axes! . rest)
    "Add RGB X/Y/Z coordinate axes at the origin: (add-axes! [length=2.0])."
    (let* ((len (if (null? rest) 2.0 (car rest)))
           (ax (mesh-axes len)))
      (self 'add-lines! (car ax) 'vertex-colors (cadr ax) 'width 2.5)))

  (method (update-vertices! id mesh-or-verts . rest)
    "Update vertex buffers of object `id` in-place (for real-time animation).\nAccepts either a mesh record or (verts [normals] [colors] [uvs] [indices])."
    (if (mesh? mesh-or-verts)
        (gl3d-update-vertices! handle id
                               (mesh-vertices mesh-or-verts)
                               (mesh-normals mesh-or-verts)
                               (mesh-colors mesh-or-verts)
                               (mesh-uvs mesh-or-verts)
                               (mesh-indices mesh-or-verts))
        (apply gl3d-update-vertices! handle id mesh-or-verts rest))
    self)

  (method (set-transform! id pos . rest)
    "Set object transform: (set-transform! id pos [rot-deg='(0 0 0)] [scale=1.0])."
    (apply gl3d-set-transform! handle id pos rest)
    self)

  (method (set-matrix! id mat4)
    "Set explicit [4, 4] homogeneous model matrix tensor for object `id`."
    (gl3d-set-matrix! handle id mat4)
    self)

  (method (set-color! id color)
    "Update base RGBA color (hex string or RGB/RGBA list/tensor) for object `id`."
    (gl3d-set-color! handle id color)
    self)

  (method (set-visible! id vis?)
    "Show or hide object `id`."
    (gl3d-set-visible! handle id vis?)
    self)

  (method (set-texture! id tex)
    "Bind a 2D texture from a PyTorch tensor ([H,W,3/4], [3/4,H,W], or [H,W]), an image path string, or #f to unbind."
    (gl3d-set-texture! handle id tex)
    self)

  (method (remove! id)
    "Remove object `id` from the scene and free its GPU buffers."
    (gl3d-remove! handle id)
    self)

  (method (clear!)
    "Remove all objects from the scene."
    (gl3d-clear! handle)
    self)

  (method (set-shader! vert-src . rest)
    "Install custom GLSL 3.30 vertex & fragment shader source strings, or pass #f to restore built-in Blinn-Phong."
    (apply gl3d-set-shader! handle vert-src rest)
    self)

  (method (set-uniform! name val)
    "Set a custom GLSL uniform (float, vec3 list/tensor, or [4,4] mat4 tensor)."
    (gl3d-set-uniform! handle name val)
    self)

  (method (->tensor)
    "Capture the rendered 3D viewport as an [H, W, 4] uint8 RGBA PyTorch tensor."
    (gl3d->tensor handle))

  (method (save! path)
    "Render and save the current 3D viewport to an image file (e.g. PNG)."
    (gl3d-save! handle path)))
