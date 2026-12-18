;; Automated test suite for lib/ad_compile.scm (Source-to-Source AD -> Zero-Tape C++17)

(import "ad_compile")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))

(define (approx= a b tol) (< (abs (- a b)) tol))

(println "=== Running test_ad_compile.scm ===")

;; 1. Pure-Scheme Source-to-Source Reverse-Mode AST (`ad-vjp-ast`)
;;    Rosenbrock with shared `let*` intermediates:
;;    f(x, y) = (1 - x)^2 + 100*(y - x^2)^2
;;    df/dx = -2(1-x) - 400x(y-x^2),  df/dy = 200(y-x^2)
(define rosen-ast
  (ad-vjp-ast '(x y)
    '(let* ((a (- 1.0 x))
            (b (- y (* x x))))
       (+ (* a a) (* 100.0 (* b b))))))
(chk "ad-vjp-ast produces executable lambda AST"
     (and (pair? rosen-ast) (eq? (car rosen-ast) 'lambda)))

(define rosen-scm (eval rosen-ast))
(define rv (rosen-scm 1.2 1.5))
;; At (1.2, 1.5): a = -0.2, b = 1.5 - 1.44 = 0.06
;; val = 0.04 + 0.36 = 0.40
;; df/dx = 0.4 - 480*0.06 = 0.4 - 28.8 = -28.4
;; df/dy = 200*0.06 = 12.0
(chk "Scheme VJP value matches exact analytical (0.40)"  (approx= (list-ref rv 0) 0.40 1e-10))
(chk "Scheme VJP df/dx matches exact analytical (-28.4)" (approx= (list-ref rv 1) -28.4 1e-10))
(chk "Scheme VJP df/dy matches exact analytical (12.0)"  (approx= (list-ref rv 2) 12.0 1e-10))

;; 2. Zero-Tape C++17 `define-native-vjp` with deep shared `let*` chain + transcendentals!
(define-native-vjp (deep-energy-vg (x double) (y double) (z double))
  (let* ((r2 (+ (* x x) (* y y) (* z z)))
         (r  (sqrt (+ r2 1.0)))
         (s  (nn-sigmoid (* 0.5 r)))
         (w  (tanh (- (* x y) z))))
    (+ (* s (exp (- (* 0.25 r)))) (* 0.5 (* w w)) (sin (+ x z)))))

(define nv (deep-energy-vg 0.7 -1.1 0.4))
(define nv-list (nv '->list))

;; Cross-check against PyTorch autograd (true float64)!
(define tx (tensor 0.7 'dtype 'float64 'requires-grad #t))
(define ty (tensor -1.1 'dtype 'float64 'requires-grad #t))
(define tz (tensor 0.4 'dtype 'float64 'requires-grad #t))
(define tr2 (+ (* tx tx) (* ty ty) (* tz tz)))
(define tr  (sqrt (+ tr2 1.0)))
(define ts  (nn-sigmoid (* 0.5 tr)))
(define tw  (tanh (- (* tx ty) tz)))
(define tout (+ (* ts (exp (- (* 0.25 tr)))) (* 0.5 (* tw tw)) (sin (+ tx tz))))
(tout 'backward!)

(chk "C++17 VJP value matches PyTorch float64 (< 1e-12)" (approx= (list-ref nv-list 0) (tout 'item) 1e-12))
(chk "C++17 VJP d/dx matches PyTorch float64 (< 1e-12)"  (approx= (list-ref nv-list 1) ((tx 'grad) 'item) 1e-12))
(chk "C++17 VJP d/dy matches PyTorch float64 (< 1e-12)"  (approx= (list-ref nv-list 2) ((ty 'grad) 'item) 1e-12))
(chk "C++17 VJP d/dz matches PyTorch float64 (< 1e-12)"  (approx= (list-ref nv-list 3) ((tz 'grad) 'item) 1e-12))

;; 3. Control-flow branching (`if`) inside Source-to-Source Reverse AD!
;;    Huber loss: if |r| <= 1 -> 0.5*r^2 else |r| - 0.5
(define-native-vjp (huber-vg (pred double) (target double))
  (let* ((r (- pred target)))
    (if (> r 1.0)
        (- r 0.5)
        (if (< r -1.0)
            (- (- r) 0.5)
            (* 0.5 (* r r))))))

(define h-quad ((huber-vg 0.6 0.2) '->list))    ;; r = 0.4 -> val=0.08, d/dpred=0.4, d/dtarget=-0.4
(define h-pos  ((huber-vg 3.0 0.5) '->list))    ;; r = 2.5 -> val=2.0,  d/dpred=1.0, d/dtarget=-1.0
(define h-neg  ((huber-vg -2.0 0.5) '->list))   ;; r = -2.5 -> val=2.0, d/dpred=-1.0, d/dtarget=1.0

(chk "Huber quadratic branch exact val & grad"
     (and (approx= (list-ref h-quad 0) 0.08 1e-12)
          (approx= (list-ref h-quad 1) 0.4 1e-12)
          (approx= (list-ref h-quad 2) -0.4 1e-12)))
(chk "Huber positive linear branch exact val & grad"
     (and (approx= (list-ref h-pos 0) 2.0 1e-12)
          (approx= (list-ref h-pos 1) 1.0 1e-12)
          (approx= (list-ref h-pos 2) -1.0 1e-12)))
(chk "Huber negative linear branch exact val & grad"
     (and (approx= (list-ref h-neg 0) 2.0 1e-12)
          (approx= (list-ref h-neg 1) -1.0 1e-12)
          (approx= (list-ref h-neg 2) 1.0 1e-12)))

;; 4. Forward-Mode AD (`define-native-jvp`): verify JVP == dot(grad, tangent)!
(define-native-jvp (deep-energy-jvp (x double) (y double) (z double))
  (let* ((r2 (+ (* x x) (* y y) (* z z)))
         (r  (sqrt (+ r2 1.0)))
         (s  (nn-sigmoid (* 0.5 r)))
         (w  (tanh (- (* x y) z))))
    (+ (* s (exp (- (* 0.25 r)))) (* 0.5 (* w w)) (sin (+ x z)))))

(define dx 0.3)
(define dy -0.7)
(define dz 1.1)
(define jvp-res ((deep-energy-jvp 0.7 -1.1 0.4 dx dy dz) '->list))
(define expected-jvp (+ (* (list-ref nv-list 1) dx)
                        (* (list-ref nv-list 2) dy)
                        (* (list-ref nv-list 3) dz)))
(chk "C++17 JVP value matches VJP value (< 1e-12)"
     (approx= (list-ref jvp-res 0) (list-ref nv-list 0) 1e-12))
(chk "C++17 Forward JVP matches Reverse dot(grad, v) (< 1e-12)"
     (approx= (list-ref jvp-res 1) expected-jvp 1e-12))

;; 5. OpenMP Batched Zero-Tape C++17 VJP (`define-native-vjp-batch`)
(define-native-vjp-batch (rosen-batch-vg (x double) (y double))
  (let* ((a (- 1.0 x))
         (b (- y (* x x))))
    (+ (* a a) (* 100.0 (* b b)))))

(define pts (tensor '((1.0 1.0) (1.2 1.5) (0.0 0.0))))
(define b-out (rosen-batch-vg pts))
(define b-rows (b-out '->list))
(chk "Batched OpenMP VJP shape is [3, 3]" (equal? (b-out 'shape) '(3 3)))
(chk "Batched VJP row 0 (minimum at (1,1)): val=0, grad=(0,0)"
     (and (approx= (list-ref (list-ref b-rows 0) 0) 0.0 1e-10)
          (approx= (list-ref (list-ref b-rows 0) 1) 0.0 1e-10)
          (approx= (list-ref (list-ref b-rows 0) 2) 0.0 1e-10)))
(chk "Batched VJP row 1 (1.2, 1.5): val=0.40, grad=(-28.4, 12.0)"
     (and (approx= (list-ref (list-ref b-rows 1) 0) 0.40 1e-5)
          (approx= (list-ref (list-ref b-rows 1) 1) -28.4 1e-4)
          (approx= (list-ref (list-ref b-rows 1) 2) 12.0 1e-4)))

;; Benchmark: 50,000 points batched zero-tape C++17 OpenMP VJP!
(define big-pts (tensor-randn '(50000 2)))
(define t0 (time-ms))
(define big-out (rosen-batch-vg big-pts))
(define dt (- (time-ms) t0))
(println (format "  Zero-tape OpenMP C++17 VJP on 50,000 points: ~a ms (shape ~a)" dt (big-out 'shape)))
(chk "50,000-point batched VJP completed with shape [50000, 3]"
     (equal? (big-out 'shape) '(50000 3)))

(println (format "test_ad_compile.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_ad_compile.scm failed"))
