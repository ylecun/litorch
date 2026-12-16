;; packages/vecmath/init.scm — Clean Unprefixed Vector Math Package
;;
;; Notice: ZERO manual prefixes! Callers import this package as:
;;   (import "vecmath" as 'vm)
;;   (vm.dot '(1 2 3) '(4 5 6))     ; => 32
;;   (vm.cross '(1 0 0) '(0 1 0))   ; => (0 0 1)
;;   (define p (vm.Vec3 3 4 0))
;;   (p.length)                     ; => 5.0

(define __doc__ "Clean unprefixed 2D/3D vector & geometry math library.")

(define pi 3.141592653589793)
(define scale 1.0)

(define (%sq x) (* x x))  ; private helper (leading `%` -> hidden from `module-dir`)

(define (dot a b)
  "Euclidean dot product of numeric lists `a` and `b`."
  (fold-left + 0 (map * a b)))

(define (norm v)
  "Euclidean L2 norm of numeric list `v`."
  (sqrt (fold-left (lambda (acc x) (+ acc (%sq x))) 0.0 v)))

(define (normalize v)
  "Return unit vector in direction of `v`."
  (let ((n (norm v)))
    (if (= n 0.0) v (map (lambda (x) (/ x n)) v))))

(define (cross a b)
  "3D vector cross product of 3-element lists `a` and `b`."
  (let ((ax (car a)) (ay (cadr a)) (az (caddr a))
        (bx (car b)) (by (cadr b)) (bz (caddr b)))
    (list (- (* ay bz) (* az by))
          (- (* az bx) (* ax bz))
          (- (* ax by) (* ay bx)))))

(define (lerp a b t)
  "Linear interpolation between numeric lists `a` and `b` at parameter `t`."
  (map (lambda (x y) (+ x (* t (- y x)))) a b))

(define (scaled-norm v)
  "Return `(* scale (norm v))` — demonstrates live module variable mutation."
  (* scale (norm v)))

(define-class Vec3 ()
  "Simple 3D vector class inside the `vecmath` package."
  (fields (x 0.0) (y 0.0) (z 0.0))
  (constructor (x0 y0 z0)
    (setq x (* 1.0 x0) y (* 1.0 y0) z (* 1.0 z0)))
  (method (length) "Return L2 length." (sqrt (+ (%sq x) (%sq y) (%sq z))))
  (method (add other) "Vector addition." (Vec3 (+ x other.x) (+ y other.y) (+ z other.z)))
  (method (to-list) "Convert to `(x y z)` list." (list x y z)))

(export pi scale dot norm normalize cross lerp scaled-norm Vec3)
