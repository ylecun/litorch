;; Automated test suite for `packages/nummath/optim.scm` numerical optimization library:
;;   - Linear CG (dense SPD matrix & matrix-free operator)
;;   - Nonlinear CG: Fletcher-Reeves, Polak-Ribiere (+), Hestenes-Stiefel, Dai-Yuan, Hager-Zhang
;;   - Quasi-Newton: BFGS & Limited-Memory BFGS (L-BFGS Two-Loop Recursion)
;;   - Hessian-Free Newton-CG (Pearlmutter HVP), Barzilai-Borwein, GradientDescent, Nelder-Mead
;;   - Explicit analytical gradient mode & direct PyTorch `Module` training

(import "nummath.optim")
(import "nnlib")

(println "=== Running test_optim.scm ===")
(torch-manual-seed! 42)

(define (approx= a b tol) (< (abs (- a b)) tol))

;; Classic N-dimensional Rosenbrock banana valley: min at (1, 1, ..., 1), f* = 0
(define (rosenbrock x)
  (let* ((n  (x 'size 0))
         (x0 (x 'narrow 0 0 (- n 1)))
         (x1 (x 'narrow 0 1 (- n 1)))
         (t1 (x1 'sub (x0 'mul x0)))
         (t2 ((x0 'neg) 'add 1.0)))
    ((((t1 'mul t1) 'mul 100.0) 'add (t2 'mul t2)) 'sum)))

;; Beale's function: min at (3, 0.5), f* = 0
(define (beale xy)
  (let* ((x  (xy 'select 0 0))
         (y  (xy 'select 0 1))
         (t1 (((x 'mul ((y 'neg) 'add 1.0)) 'neg) 'add 1.5))
         (t2 (((x 'mul (((y 'mul y) 'neg) 'add 1.0)) 'neg) 'add 2.25))
         (t3 (((x 'mul ((((y 'mul y) 'mul y) 'neg) 'add 1.0)) 'neg) 'add 2.625)))
    (((t1 'mul t1) 'add (t2 'mul t2)) 'add (t3 'mul t3))))

;; ==================== 1. Linear Conjugate Gradient (Ax = b) ====================

(let* ((M (tensor-randn '(16 16) 'dtype 'float64))
       (A ((tensor-matmul (M 'transpose 0 1) M) 'add ((tensor-eye 16 'dtype 'float64) 'mul 0.5)))
       (x-true (tensor-randn '(16) 'dtype 'float64))
       (b (tensor-matmul A x-true))
       (res (linear-cg A b 'tol 1e-10)))
  (assert (dict-ref res 'converged?) "linear-cg dense SPD converged")
  (assert (< (((((dict-ref res 'x) 'sub x-true) 'abs) 'max) 'item) 1e-7)
          "linear-cg recovers exact solution x_true"))

;; Matrix-free operator (1D tridiagonal Laplacian: (Av)_i = 2 v_i - v_{i-1} - v_{i+1})
(let* ((n 20)
       (matvec (lambda (v)
                 (let ((left  (tensor-cat (list (tensor-zeros '(1) 'dtype 'float64) (v 'narrow 0 0 (- n 1))) 0))
                       (right (tensor-cat (list (v 'narrow 0 1 (- n 1)) (tensor-zeros '(1) 'dtype 'float64)) 0)))
                   (((v 'mul 2.0) 'sub left) 'sub right))))
       (b (tensor-ones (list n) 'dtype 'float64))
       (res (linear-cg matvec b 'tol 1e-10)))
  (assert (dict-ref res 'converged?) "matrix-free linear-cg converged")
  (assert (< (((((matvec (dict-ref res 'x)) 'sub b) 'abs) 'max) 'item) 1e-7)
          "matrix-free linear-cg residual < 1e-7"))

;; ==================== 2. 2D Rosenbrock Across ALL Methods ====================

(let ((x0 (tensor '(-1.2 1.0) 'dtype 'float64))
      (ones2 (tensor '(1.0 1.0) 'dtype 'float64)))
  (for-each
    (lambda (spec)
      (let* ((meth (car spec))
             (maxit (cadr spec))
             (ftol (caddr spec))
             (res  (minimize rosenbrock x0 'method meth 'max-iter maxit 'tol 1e-6))
             (fval (dict-ref res 'fun))
             (xopt (dict-ref res 'x))
             (err  ((((xopt 'sub ones2) 'abs) 'max) 'item)))
        (assert (< fval ftol)
                (format "~a on 2D Rosenbrock: f=~a (< ~a), nit=~a, err=~a"
                        meth fval ftol (dict-ref res 'nit) err))))
    '((lbfgs             120 1e-9)
      (bfgs              120 1e-9)
      (newton-cg         120 1e-9)
      (polak-ribiere     250 1e-8)
      (cg-pr             300 1e-8)
      (fletcher-reeves   350 1e-6)
      (hestenes-stiefel  250 1e-8)
      (dai-yuan          350 1e-6)
      (hager-zhang       250 1e-8)
      (barzilai-borwein  400 1e-6)
      (nelder-mead       400 1e-6))))

;; ==================== 3. High-Dimensional 10D Rosenbrock (L-BFGS, BFGS, PR+, HZ) ====================

(let* ((x0 (tensor '(-1.2 1.0 -1.2 1.0 -1.2 1.0 -1.2 1.0 -1.2 1.0) 'dtype 'float64))
       (ones10 (tensor-ones '(10) 'dtype 'float64)))
  (for-each
    (lambda (spec)
      (let* ((meth  (car spec))
             (maxit (cadr spec))
             (res   (minimize rosenbrock x0 'method meth 'max-iter maxit 'tol 1e-6))
             (fval  (dict-ref res 'fun))
             (err   (((((dict-ref res 'x) 'sub ones10) 'abs) 'max) 'item)))
        (assert (< fval 1e-7)
                (format "~a on 10D Rosenbrock: f=~a, err=~a, nit=~a"
                        meth fval err (dict-ref res 'nit)))))
    '((lbfgs         150)
      (bfgs          150)
      (polak-ribiere 400)
      (hager-zhang   400))))

;; ==================== 4. Beale's Function & Explicit Analytical Gradient ====================

(let* ((x0  (tensor '(1.0 0.2) 'dtype 'float64))
       (res (minimize beale x0 'method 'bfgs 'max-iter 80 'tol 1e-7))
       (x*  (dict-ref res 'x)))
  (assert (< (dict-ref res 'fun) 1e-9) "BFGS solves Beale's function")
  (assert (approx= ((x* 'select 0 0) 'item) 3.0 1e-4) "Beale x* == 3.0")
  (assert (approx= ((x* 'select 0 1) 'item) 0.5 1e-4) "Beale y* == 0.5"))

;; Explicit analytical gradient (no autograd needed!): f(x) = 0.5 * sum((x - c)^2 * w)
(let* ((c    (tensor '(2.0 -3.0 4.5) 'dtype 'float64))
       (w    (tensor '(1.0 10.0 5.0) 'dtype 'float64))
       (f2   (lambda (x) (((((x 'sub c) 'mul (x 'sub c)) 'mul w) 'sum) 'mul 0.5)))
       (g    (lambda (x) ((x 'sub c) 'mul w)))
       (res  (minimize f2 (tensor-zeros '(3) 'dtype 'float64) 'method 'cg-pr+ 'grad g 'tol 1e-9)))
  (assert (dict-ref res 'converged?) "explicit analytical grad PR+ CG converged")
  (assert (< (((((dict-ref res 'x) 'sub c) 'abs) 'max) 'item) 1e-7) "explicit grad recovers exact c"))

;; ==================== 5. Training Real PyTorch `Module`s via LBFGS, BFGS & PolakRibiereCG ====================

(let ((X (tensor '((0.0 0.0) (0.0 1.0) (1.0 0.0) (1.0 1.0))))
      (Y (tensor '((0.0) (1.0) (1.0) (0.0)))))
  (for-each
    (lambda (spec)
      (torch-manual-seed! 123)
      (let* ((name (car spec))
             (mk   (cadr spec))
             (net  (Sequential (Linear 2 8) (Tanh) (Linear 8 1)))
             (opt  (mk (net 'parameters)))
             (res  (opt 'optimize! (lambda () (nn-mse-loss (net X) Y)) 80 1e-5)))
        (assert (< (dict-ref res 'fun) 1e-4)
                (format "Module XOR training with ~a: loss=~a (< 1e-4), nit=~a"
                        name (dict-ref res 'fun) (dict-ref res 'nit)))))
    (list (list "LBFGS"          (lambda (ps) (LBFGS ps 'history-size 10)))
          (list "BFGS"           (lambda (ps) (BFGS ps)))
          (list "PolakRibiereCG" (lambda (ps) (PolakRibiereCG ps)))
          (list "FletcherReeves" (lambda (ps) (FletcherReevesCG ps))))))

(println "PASS: test_optim.scm")
