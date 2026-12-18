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

(println (format "test_sym.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_sym.scm failed"))
