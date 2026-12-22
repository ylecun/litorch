;; Automated test suite for lib/sym.scm (Symbolic Algebra -> Fused C++17 Native & Autograd Kernels)

(import "sym")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))

(println "=== Running test_sym.scm ===")

;; 1. Algebraic simplification
(chk "simplify (+ x 0)"   (eq? (sym-simplify '(+ x 0)) 'x))
(chk "simplify (* x 1)"   (eq? (sym-simplify '(* x 1)) 'x))
(chk "simplify (* x 0)"   (=   (sym-simplify '(* x 0)) 0))
(chk "simplify (- x x)"   (=   (sym-simplify '(- x x)) 0))
(chk "simplify log(exp)"  (eq? (sym-simplify '(log (exp x))) 'x))

;; 2. Symbolic differentiation, gradient, Jacobian, Hessian, Taylor, LaTeX
(define d-gauss (sym-diff '(exp (- (expt x 2))) 'x))
(define f-dgauss (sym->lambda d-gauss '(x)))
;; d/dx exp(-x^2) = -2*x*exp(-x^2); at x=0.5 -> -1.0 * exp(-0.25)
(chk "sym-diff Gaussian exact at x=0.5"
     (< (abs (- (f-dgauss 0.5) (- (exp -0.25)))) 1e-12))

(define h-mat (sym-hessian '(+ (* 3 (expt x 2)) (* 2 x y) (* 5 (expt y 2))) '(x y)))
(chk "sym-hessian H_xx = 6" (= (caar h-mat) 6))
(chk "sym-hessian H_xy = 2" (= (cadar h-mat) 2))
(chk "sym-hessian H_yy = 10" (= (cadr (cadr h-mat)) 10))

(define tay-sin (sym-taylor '(sin x) 'x 0 5))
(define f-tay (sym->lambda tay-sin '(x)))
(chk "sym-taylor sin(x) order 5 accurate at x=0.2"
     (< (abs (- (f-tay 0.2) (sin 0.2))) 1e-8))

(chk "sym->latex renders fraction"
     (string=? (sym->latex '(/ x (+ y 1))) "\\frac{x}{(y + 1)}"))

;; 3. Homoiconic Codegen: Symbolic -> Fused C++17 Scalar Kernel
(sym->native-scalar 'sym-swish-scalar '(* x (sigmoid (* beta x))) '(x beta))
(let ((expected (* 1.5 (/ 1.0 (+ 1.0 (exp (* -2.0 1.5)))))))
  (chk "sym->native-scalar Swish exact"
       (< (abs (- (sym-swish-scalar 1.5 2.0) expected)) 1e-12)))

;; 4. Symbolic -> Fused OpenMP C++17 Elementwise Tensor Kernel
(sym->native-tensor 'sym-swish-tensor '(* x (sigmoid (* b x))) '(x b))
(define tx (tensor '(0.5 1.0 -1.5 2.0)))
(define tb (tensor '(1.0 2.0  0.5 1.5)))
(define ty (sym-swish-tensor tx tb))
(define ref-y (* tx (/ 1.0 (+ 1.0 (exp (- (* tb tx)))))))
(chk "sym->native-tensor matches PyTorch reference"
     (< (((tensor-abs (- ty ref-y)) 'max) 'item) 1e-5))

;; 5. CROWN JEWEL: Symbolic -> Fused C++17 PyTorch Autograd Kernel (analytical forward + backward!)
(sym->native-autograd 'sym-gelu-like '(* x (sigmoid (* 1.702 x))) '(x))
(define ax (tensor '(0.5 -1.0 2.0 0.0) 'requires-grad #t))
(define ay (sym-gelu-like ax))
(define loss (tensor-sum (* ay ay)))
(loss 'backward!)

;; Compare analytical backward against PyTorch's own autograd!
(define rx (tensor '(0.5 -1.0 2.0 0.0) 'requires-grad #t))
(define ry (* rx (nn-sigmoid (* 1.702 rx))))
(define rloss (tensor-sum (* ry ry)))
(rloss 'backward!)

(chk "sym->native-autograd forward matches PyTorch"
     (< (((tensor-abs (- ay ry)) 'max) 'item) 1e-5))
(chk "sym->native-autograd analytical backward matches PyTorch autograd"
     (< (((tensor-abs (- (ax 'grad) (rx 'grad))) 'max) 'item) 1e-5))

;; 6. Broadcasting & unbroadcast gradient reduction (prevents OOB reads on mismatched shapes!)
(sym->native-tensor 'sym-bcast-tensor '(+ (* x w) b) '(x w b))
(let* ((x   (tensor '((1.0 2.0 3.0) (4.0 5.0 6.0))))  ; [2, 3]
       (w   (tensor '(0.5 -1.0 2.0)))                ; [3]
       (b   (tensor '((10.0) (20.0))))               ; [2, 1]
       (out (sym-bcast-tensor x w b))
       (ref (+ (* x w) b)))
  (chk "sym->native-tensor broadcasts [2,3], [3], [2,1] -> [2,3]"
       (equal? (out 'shape) '(2 3)))
  (chk "sym->native-tensor broadcasted values match PyTorch"
       (< (((tensor-abs (- out ref)) 'max) 'item) 1e-5)))

(sym->native-autograd 'sym-bcast-ag '(* (sigmoid (+ x b)) s) '(x b s))
(let* ((x  (tensor '((0.3 -0.7 1.1) (-0.2 0.5 0.9)) 'requires-grad #t))
       (b  (tensor '(0.1 -0.2 0.3) 'requires-grad #t))
       (s  (tensor '(2.5) 'requires-grad #t))
       (y  (sym-bcast-ag x b s))
       (rx (tensor '((0.3 -0.7 1.1) (-0.2 0.5 0.9)) 'requires-grad #t))
       (rb (tensor '(0.1 -0.2 0.3) 'requires-grad #t))
       (rs (tensor '(2.5) 'requires-grad #t))
       (ry (* (nn-sigmoid (+ rx rb)) rs)))
  ((tensor-sum (* y y)) 'backward!)
  ((tensor-sum (* ry ry)) 'backward!)
  (chk "sym->native-autograd broadcasted forward shape & values"
       (and (equal? (y 'shape) '(2 3))
            (< (((tensor-abs (- y ry)) 'max) 'item) 1e-5)))
  (chk "sym->native-autograd grad_x matches PyTorch"
       (< (((tensor-abs (- (x 'grad) (rx 'grad))) 'max) 'item) 1e-5))
  (chk "sym->native-autograd unbroadcasted grad_b shape [3] & values"
       (and (equal? ((b 'grad) 'shape) '(3))
            (< (((tensor-abs (- (b 'grad) (rb 'grad))) 'max) 'item) 1e-5)))
  (chk "sym->native-autograd unbroadcasted grad_s shape [1] & values"
       (and (equal? ((s 'grad) 'shape) '(1))
            (< (((tensor-abs (- (s 'grad) (rs 'grad))) 'max) 'item) 1e-5))))

;; 7. float64 precision preservation (no silent float32 truncation!) & non-grad inputs
(let* ((x64  (tensor '((0.25 -0.5 0.75) (1.25 -1.5 0.125)) 'dtype 'float64 'requires-grad #t))
       (b64  (tensor '(0.1 -0.2 0.3) 'dtype 'float64)) ;; requires-grad = #f
       (s64  (tensor '(1.5) 'dtype 'float64 'requires-grad #t))
       (y64  (sym-bcast-ag x64 b64 s64))
       (rx64 (tensor '((0.25 -0.5 0.75) (1.25 -1.5 0.125)) 'dtype 'float64 'requires-grad #t))
       (rb64 (tensor '(0.1 -0.2 0.3) 'dtype 'float64))
       (rs64 (tensor '(1.5) 'dtype 'float64 'requires-grad #t))
       (ry64 (* (nn-sigmoid (+ rx64 rb64)) rs64)))
  ((tensor-sum (* y64 y64)) 'backward!)
  ((tensor-sum (* ry64 ry64)) 'backward!)
  (chk "sym->native-autograd preserves float64 dtype"
       (eq? (y64 'dtype) 'float64))
  (chk "sym->native-autograd float64 forward precision (< 1e-12)"
       (< (((tensor-abs (- y64 ry64)) 'max) 'item) 1e-12))
  (chk "sym->native-autograd float64 backward precision (< 1e-12)"
       (and (< (((tensor-abs (- (x64 'grad) (rx64 'grad))) 'max) 'item) 1e-12)
            (< (((tensor-abs (- (s64 'grad) (rs64 'grad))) 'max) 'item) 1e-12))))

;; 8. Incompatible shapes raise a clean error (no OOB memory corruption)
(chk "sym->native-tensor rejects incompatible shapes cleanly"
     (try (begin (sym-bcast-tensor (tensor '(1.0 2.0 3.0)) (tensor '(1.0 2.0)) (tensor '(0.0))) #f)
          (catch _ #t)))

(println (format "test_sym.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_sym.scm failed"))
