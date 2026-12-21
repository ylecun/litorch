;; ============================================================================
;; tests/test_symreg.scm — Automated Test Suite for `packages/symreg`
;; ============================================================================
;;
;; Verifies:
;;   1. Core AST operations: eval-expr, simplify-expr, snap-constants, diff-expr,
;;      expr->infix, expr->latex, expr->pytorch, expr->fn.
;;   2. PyTorch Autograd constant optimization (`optimize-constants`) on nonlinear
;;      trigonometric/polynomial expressions.
;;   3. SINDy sparse regression (`symreg-sindy`) on multi-variable polynomial + trig
;;      ground truth (exact recovery + Pareto front).
;;   4. SINDy ODE discovery (`sindy-discover-ode`) on the chaotic Lorenz system
;;      integrated via RK4 directly from trajectory data!
;;   5. Evolutionary GP + PyTorch Autograd (`symreg-evolve` / `SymbolicRegressor`)
;;      discovering nonlinear analytical laws & nested expressions.
;;   6. Differentiable Equation Learner (`EQLRegressor`) neural-symbolic discovery
;;      with L1 sparsity & symbolic extraction.
;;   7. Unified Hybrid Auto-Discovery (`sr.fit ... 'method 'auto`).

(import "symreg" as 'sr)

(define *tests-passed* 0)
(define *tests-failed* 0)

(define (assert-true msg cond)
  (if cond
      (setq *tests-passed* (+ *tests-passed* 1))
      (begin
        (setq *tests-failed* (+ *tests-failed* 1))
        (display (format "  FAIL: ~a\n" msg)))))

(define (assert-eq msg expected actual)
  (assert-true (format "~a (expected ~a, got ~a)" msg expected actual)
               (equal? expected actual)))

(unprotect! 'assert-near)
(define (assert-near msg expected actual tol)
  (assert-true (format "~a (expected ~a +- ~a, got ~a)" msg expected tol actual)
               (<= (abs (- expected actual)) tol)))

(define (string-contains? hay needle)
  (let ((nh (string-length hay)) (nn (string-length needle)))
    (if (> nn nh) #f
        (let lp ((i 0))
          (cond ((> (+ i nn) nh) #f)
                ((string=? (substring hay i (+ i nn)) needle) #t)
                (else (lp (+ i 1))))))))

(display "=== Testing packages/symreg (Symbolic Regression Suite) ===\n")

;; ---- 1. Symbolic AST, Simplifier, Differentiation & Exporters ----
(display "[1/7] Symbolic AST, simplifier, symbolic diff, infix/LaTeX/PyTorch export...\n")
(assert-eq "simplify x + 0 -> x"          'x  (sr.simplify-expr '(+ x 0)))
(assert-eq "simplify 1 * x -> x"          'x  (sr.simplify-expr '(* 1 x)))
(assert-eq "simplify 0 * sin(x) -> 0"     0.0 (sr.simplify-expr '(* 0 (sin x))))
(assert-eq "simplify x - x -> 0"          0.0 (sr.simplify-expr '(- x x)))
(assert-eq "simplify x * x -> (sq x)"    '(sq x) (sr.simplify-expr '(* x x)))
(assert-eq "simplify neg(neg(x)) -> x"    'x  (sr.simplify-expr '(neg (neg x))))
(assert-eq "simplify 2 + (3 + x)"         '(+ 5.0 x) (sr.simplify-expr '(+ 2 (+ 3 x))))
(assert-eq "simplify constant fold"       5.0 (sr.simplify-expr '(+ 2 (* 1.5 2))))
(assert-eq "snap-constants 1.9999 -> 2.0" '(* 2.0 x) (sr.snap-constants '(* 1.9999 x) 1e-3))

;; Symbolic differentiation check vs numeric derivative!
(let* ((e   '(+ (* 2.5 (sin (sq x))) (* 3.0 x)))
       (de  (sr.diff-expr e 'x))
       (fn  (sr.expr->fn e '(x)))
       (dfn (sr.expr->fn de '(x)))
       (xs  (tensor '(-1.5 -0.4 0.7 1.3) 'dtype 'float64))
       (eps 1e-6)
       (num-d (/ (- (fn (+ xs eps)) (fn (- xs eps))) (* 2.0 eps)))
       (ana-d (dfn xs))
       (err   (((tensor-abs (- num-d ana-d)) 'max) 'item)))
  (assert-true (format "symbolic diff matches finite diff (err=~a)" err) (< err 1e-5)))

(let ((e '(+ (* 2.5 (sin x0)) (sq x1))))
  (assert-true "infix has sin(x0)"     (string-contains? (sr.expr->infix e) "sin(x0)"))
  (assert-true "infix has x1^2"        (string-contains? (sr.expr->infix e) "x1^2"))
  (assert-true "latex has \\sin"       (string-contains? (sr.expr->latex e) "\\sin"))
  (assert-true "latex formats x_0"     (string-contains? (sr.expr->latex e) "x_0"))
  (assert-true "pytorch has torch.sin" (string-contains? (sr.expr->pytorch e) "torch.sin")))

;; ---- 2. PyTorch Autograd Constant Optimization ----
(display "[2/7] PyTorch Autograd constant optimization...\n")
(let* ((x      (tensor-linspace -2.5 2.5 80))
       (x64    (tensor-to x 'float64))
       (y-true (+ (* 3.2 (tensor-sin (* 1.5 x64))) (* -0.75 x64) 1.4))
       (env    (let ((d (make-dict))) (dict-set! d 'x x64) d))
       (y-var  ((tensor-var y-true) 'item))
       ;; Start with wrong constants inside the right structure!
       (init-e '(+ (* 1.0 (sin (* 1.0 x))) (+ (* 0.5 x) 0.0)))
       (res    (sr.optimize-constants init-e env y-true y-var 'steps 120 'lr 0.15 'restarts 2))
       (mse    (cadr res))
       (r2     (caddr res)))
  (assert-true (format "autograd const opt MSE < 1e-6 (got ~a)" mse) (< mse 1e-6))
  (assert-true (format "autograd const opt R^2 > 0.99999 (got ~a)" r2) (> r2 0.99999)))

;; ---- 3. SINDy Sparse Regression (Multi-variable Polynomial + Trig) ----
(display "[3/7] SINDy STLSQ multi-variable equation discovery...\n")
(let* ((N    150)
       (x0   (- (* 4.0 (tensor-rand (list N) 'dtype 'float64)) 2.0))
       (x1   (- (* 4.0 (tensor-rand (list N) 'dtype 'float64)) 2.0))
       (X    (tensor-stack (list x0 x1) 1))
       ;; Ground truth: 2.5 * sin(x0) + 0.5 * x0 * x1 - 1.5 * x1^2 + 3.0
       (y    (+ (* 2.5 (tensor-sin x0)) (* 0.5 x0 x1) (* -1.5 x1 x1) 3.0))
       (res  (sr.symreg-sindy X y 'var-names '(x0 x1) 'poly-degree 2 'include-trig? #t))
       (best (dict-ref res 'best))
       (mse  (dict-ref best 'mse))
       (r2   (dict-ref best 'r2))
       (eqs  (sr.expr->infix (dict-ref best 'expr))))
  (display (format "  SINDy discovered: ~a (MSE=~a, R^2=~a)\n" eqs mse r2))
  (assert-true "SINDy Pareto front non-empty" (pair? (dict-ref res 'pareto-front)))
  (assert-true (format "SINDy MSE < 1e-10 (got ~a)" mse) (< mse 1e-10))
  (assert-true (format "SINDy R^2 > 0.999999 (got ~a)" r2) (> r2 0.999999))
  (assert-true "SINDy recovered sin(x0)" (string-contains? eqs "sin(x0)")))

;; ---- 4. SINDy Governing ODE Discovery (Chaotic Lorenz System!) ----
(display "[4/7] SINDy ODE discovery on Lorenz attractor trajectory...\n")
;; Integrate Lorenz system with RK4:
;;   dx/dt = 10(y - x), dy/dt = x(28 - z) - y, dz/dt = x*y - (8/3)*z
(let* ((dt 0.005) (N 600)
       (sigma 10.0) (rho 28.0) (beta (/ 8.0 3.0))
       (rhs (lambda (s)
              (let ((x (car s)) (y (cadr s)) (z (caddr s)))
                (list (* sigma (- y x))
                      (- (* x (- rho z)) y)
                      (- (* x y) (* beta z))))))
       (add-s (lambda (a b c) (list (+ (car a) (* c (car b)))
                                    (+ (cadr a) (* c (cadr b)))
                                    (+ (caddr a) (* c (caddr b))))))
       (ts '()) (states '()) (cur '(1.0 1.0 1.0)))
  (for* (i 0 N)
    (setq ts (cons (* i dt) ts)
          states (cons cur states))
    (let* ((k1 (rhs cur))
           (k2 (rhs (add-s cur k1 (* 0.5 dt))))
           (k3 (rhs (add-s cur k2 (* 0.5 dt))))
           (k4 (rhs (add-s cur k3 dt)))
           (nx (+ (car cur)   (* (/ dt 6.0) (+ (car k1)   (* 2.0 (car k2))   (* 2.0 (car k3))   (car k4)))))
           (ny (+ (cadr cur)  (* (/ dt 6.0) (+ (cadr k1)  (* 2.0 (cadr k2))  (* 2.0 (cadr k3))  (cadr k4)))))
           (nz (+ (caddr cur) (* (/ dt 6.0) (+ (caddr k1) (* 2.0 (caddr k2)) (* 2.0 (caddr k3)) (caddr k4))))))
      (setq cur (list nx ny nz))))
  (let* ((t-t  (tensor (reverse ts) 'dtype 'float64))
         (X-t  (tensor (reverse states) 'dtype 'float64))
         (ode  (sr.sindy-discover-ode t-t X-t 'var-names '(x y z) 'poly-degree 2 'include-trig? #f 'threshold 0.2))
         (r2s  (dict-ref ode 'r2s))
         (infs (dict-ref ode 'infix-equations)))
    (for-each (lambda (s) (display (format "  ~a\n" s))) infs)
    (assert-eq "Lorenz discovers 3 ODEs" 3 (length infs))
    (assert-true (format "Lorenz dx/dt R^2 > 0.999 (got ~a)" (list-ref r2s 0)) (> (list-ref r2s 0) 0.999))
    (assert-true (format "Lorenz dy/dt R^2 > 0.999 (got ~a)" (list-ref r2s 1)) (> (list-ref r2s 1) 0.999))
    (assert-true (format "Lorenz dz/dt R^2 > 0.999 (got ~a)" (list-ref r2s 2)) (> (list-ref r2s 2) 0.999))))

;; ---- 5. Hybrid Evolutionary GP + PyTorch Autograd (`SymbolicRegressor`) ----
(display "[5/7] Evolutionary GP + PyTorch Autograd (nested nonlinear physics law)...\n")
;; Kinetic energy + gravitational potential or rational nonlinear function:
;; y = 0.5 * m * v^2  (pure GP discovery with no SINDy!)
(let* ((N   80)
       (m   (+ 0.5 (* 3.0 (tensor-rand (list N) 'dtype 'float64))))
       (v   (- (* 6.0 (tensor-rand (list N) 'dtype 'float64)) 3.0))
       (X   (tensor-stack (list m v) 1))
       (y   (* 0.5 m v v))
       (reg (sr.SymbolicRegressor 'method 'gp 'var-names '(m v)
                                  'unary-ops '(sq neg) 'binary-ops '(+ - *)
                                  'n-generations 30 'pop-size 40 'opt-steps 25
                                  'seed 42)))
  (reg 'fit! X y)
  (let* ((b   (reg 'best))
         (mse (dict-ref b 'mse))
         (r2  (dict-ref b 'r2))
         (pred (reg 'predict X))
         (pmse ((tensor-mean (* (- pred y) (- pred y))) 'item)))
    (display (format "  GP discovered: ~a (MSE=~a, R^2=~a)\n" (reg 'equation) mse r2))
    (assert-true "GP Pareto report formatted" (string-contains? (reg 'report) "Complexity"))
    (assert-true (format "GP kinetic energy R^2 > 0.9999 (got ~a)" r2) (> r2 0.9999))
    (assert-true (format "GP predict MSE matches (< 1e-4, got ~a)" pmse) (< pmse 1e-4))))

;; ---- 6. Differentiable Equation Learner (`EQLRegressor`) ----
(display "[6/7] Differentiable Equation Learner (EQL) neural-symbolic discovery...\n")
(let* ((N   120)
       (x   (tensor-to (tensor-linspace -2.5 2.5 N) 'float64))
       (y   (+ (* 2.0 (tensor-sin x)) (* 0.5 x x)))
       (eql (sr.EQLRegressor)))
  (eql 'fit! x y 'var-names '(x) 'epochs 320 'polish-epochs 120 'lr 0.05 'lambda-l1 0.005 'prune-tol 0.08 'seed 42)
  (display (format "  EQL discovered: ~a (MSE=~a, R^2=~a)\n" (eql 'equation) (eql 'mse) (eql 'r2)))
  (assert-true (format "EQL R^2 > 0.99 (got ~a)" (eql 'r2)) (> (eql 'r2) 0.99))
  (assert-true "EQL to-latex non-empty" (> (string-length (eql 'to-latex)) 0)))

;; ---- 7. Unified Hybrid Auto-Discovery (`sr.fit ... 'method 'auto`) ----
(display "[7/7] Unified hybrid auto-discovery (`sr.fit` with nested non-basis law)...\n")
;; Nested rational/nonlinear expression NOT in SINDy polynomial library: y = 3.0 / (1.0 + x^2)
(let* ((x   (tensor-to (tensor-linspace -3.0 3.0 90) 'float64))
       (y   (/ 3.0 (+ 1.0 (* x x))))
       (reg (sr.fit x y 'method 'auto 'var-names '(x)
                    'unary-ops '(sq inv) 'binary-ops '(+ - * /)
                    'poly-degree 2 'include-trig? #f
                    'n-generations 30 'pop-size 45 'opt-steps 25 'seed 11))
       (b   (reg 'best))
       (r2  (dict-ref b 'r2)))
  (display (format "  Auto discovered: ~a (MSE=~a, R^2=~a)\n" (reg 'equation) (dict-ref b 'mse) r2))
  (assert-true (format "Hybrid auto R^2 > 0.995 (got ~a)" r2) (> r2 0.995)))

(display (format "\n=== Symbolic Regression Tests Complete: ~a passed, ~a failed ===\n" *tests-passed* *tests-failed*))
(when (> *tests-failed* 0)
  (error "test_symreg: failures detected"))
