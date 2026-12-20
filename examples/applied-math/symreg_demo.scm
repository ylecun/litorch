;; ============================================================================
;; examples/applied-math/symreg_demo.scm — Symbolic Regression Discovery Showcase
;; ============================================================================
;;
;; Demonstrates all three symbolic regression engines in `packages/symreg`:
;;   1. SINDy (STLSQ) on a multi-variable physics/trig law
;;   2. SINDy ODE Discovery (`sindy-discover-ode`) recovering the chaotic Lorenz
;;      attractor equations directly from an RK4 trajectory
;;   3. Hybrid Evolutionary GP + PyTorch Autograd (`SymbolicRegressor`) discovering
;;      the Lorentzian resonance curve `3 / (1 + x^2)` & Pareto frontier
;;   4. Differentiable Equation Learner (`EQLRegressor`) neural-symbolic discovery
;;
;; Visualizes the discovered fits, Pareto frontier, and Lorenz phase portrait
;; using `packages/plot`!
;;
;; Usage:
;;   ./litorch examples/applied-math/symreg_demo.scm              ; Print + Interactive Qt 6 plots
;;   ./litorch examples/applied-math/symreg_demo.scm --smoke-test ; Print + Save /tmp/symreg_demo.png

(import "symreg" as 'sr)
(import "plot"   as 'plt)

(define *smoke-test?* (and (member "--smoke-test" *args*) #t))

(display "====================================================================\n")
(display "  LiTorch Symbolic Regression Showcase (`packages/symreg`)\n")
(display "====================================================================\n\n")

;; ---- 1. Hybrid GP + PyTorch Autograd: Lorentzian Resonance 3 / (1 + x^2) ----
(display "[1] Evolutionary GP + PyTorch Autograd — Discovering 3 / (1 + x^2)...\n")
(define x-lor (tensor-to (tensor-linspace -3.5 3.5 100) 'float64))
(define y-lor (/ 3.0 (+ 1.0 (* x-lor x-lor))))
(define y-lor-noisy (+ y-lor (* 0.02 (tensor-randn '(100) 'dtype 'float64))))

(define gp-reg (sr.SymbolicRegressor 'method 'gp 'var-names '(x)
                                     'unary-ops '(sq inv) 'binary-ops '(+ - * /)
                                     'n-generations 30 'pop-size 45 'opt-steps 25 'seed 11))
(gp-reg 'fit! x-lor y-lor-noisy)
(display (gp-reg 'report))
(display (format "\n  Best Equation : ~a\n" (gp-reg 'equation)))
(display (format "  LaTeX         : ~a\n" (gp-reg 'to-latex)))
(display (format "  PyTorch       : ~a\n" (gp-reg 'to-pytorch)))
(display (format "  Derivative    : d/dx = ~a\n\n" (sr.expr->infix (gp-reg 'diff 'x))))

;; ---- 2. SINDy Governing ODE Discovery: Chaotic Lorenz Attractor ----
(display "[2] SINDy ODE Discovery — Recovering Chaotic Lorenz Attractor from Trajectory...\n")
(define lorenz-data
  (let* ((dt 0.005) (N 1000)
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
      (setq ts (cons (* i dt) ts) states (cons cur states))
      (let* ((k1 (rhs cur))
             (k2 (rhs (add-s cur k1 (* 0.5 dt))))
             (k3 (rhs (add-s cur k2 (* 0.5 dt))))
             (k4 (rhs (add-s cur k3 dt))))
        (setq cur (list (+ (car cur)   (* (/ dt 6.0) (+ (car k1)   (* 2.0 (car k2))   (* 2.0 (car k3))   (car k4))))
                        (+ (cadr cur)  (* (/ dt 6.0) (+ (cadr k1)  (* 2.0 (cadr k2))  (* 2.0 (cadr k3))  (cadr k4))))
                        (+ (caddr cur) (* (/ dt 6.0) (+ (caddr k1) (* 2.0 (caddr k2)) (* 2.0 (caddr k3)) (caddr k4))))))))
    (cons (tensor (reverse ts) 'dtype 'float64)
          (tensor (reverse states) 'dtype 'float64))))

(define lorenz-ode
  (sr.sindy-discover-ode (car lorenz-data) (cdr lorenz-data)
                         'var-names '(x y z) 'poly-degree 2 'include-trig? #f 'threshold 0.25))
(for-each (lambda (eq-s r2)
            (display (format "  ~a   (R^2 = ~a)\n" eq-s (/ (round (* r2 100000.0)) 100000.0))))
          (dict-ref lorenz-ode 'infix-equations)
          (dict-ref lorenz-ode 'r2s))
(newline)

;; ---- 3. Differentiable Equation Learner (EQL) ----
(display "[3] Differentiable Equation Learner (EQL) — Discovering 2*sin(x) + 0.5*x^2...\n")
(define x-eql (tensor-to (tensor-linspace -2.8 2.8 120) 'float64))
(define y-eql (+ (* 2.0 (tensor-sin x-eql)) (* 0.5 x-eql x-eql)))
(define eql   (sr.EQLRegressor))
(eql 'fit! x-eql y-eql 'var-names '(x) 'epochs 320 'polish-epochs 120 'lr 0.05 'lambda-l1 0.005 'prune-tol 0.08 'seed 42)
(display (format "  EQL Equation : ~a  (MSE=~a, R^2=~a)\n" (eql 'equation) (eql 'mse) (eql 'r2)))
(display (format "  LaTeX        : ~a\n\n" (eql 'to-latex)))

;; ---- 4. Visualize Everything with `packages/plot`! ----
(plt.use-style 'dark)
(define fa   (plt.subplots 2 2 'figsize '(12.2 8.2) 'dpi 100))
(define fig  (car fa))
(define axes (cadr fa))
(define r0   (car axes))
(define r1   (cadr axes))

;; Panel (0,0): GP + Autograd fit vs noisy data
(let ((ax (list-ref r0 0)))
  (ax 'scatter x-lor y-lor-noisy 'c "#38bdf8" 's 18 'alpha 0.65 'label "Noisy Data")
  (ax 'plot x-lor y-lor "w--" 'lw 1.4 'label "True: 3/(1+x^2)")
  (ax 'plot x-lor (gp-reg 'predict x-lor) "r-" 'lw 2.4 'label (format "GP: ~a" (gp-reg 'equation)))
  (ax 'set-title! "1. Evolutionary GP + PyTorch Autograd")
  (ax 'set-xlabel! "x")
  (ax 'set-ylabel! "y")
  (ax 'legend 'loc 'upper-right))

;; Panel (0,1): Pareto Frontier (Complexity vs Log MSE)
(let* ((ax    (list-ref r0 1))
       (front (gp-reg 'pareto-front))
       (cs    (map (lambda (e) (* 1.0 (dict-ref e 'size))) front))
       (ms    (map (lambda (e) (max 1e-10 (dict-ref e 'mse))) front)))
  (ax 'plot cs ms "o-" 'color "#f59e0b" 'lw 2.2 'ms 5.5 'label "Pareto Front")
  (ax 'set-yscale! 'log)
  (ax 'set-title! "2. Complexity vs Accuracy Pareto Frontier")
  (ax 'set-xlabel! "Expression Complexity (nodes)")
  (ax 'set-ylabel! "MSE (log scale)")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-right))

;; Panel (1,0): SINDy Lorenz Attractor (x-z phase butterfly)
(let* ((ax (list-ref r1 0))
       (X  (cdr lorenz-data))
       (N  (car (X 'shape)))
       (lx ((tensor-index-select X 1 (tensor '(0) 'dtype 'int64)) 'reshape (list N)))
       (lz ((tensor-index-select X 1 (tensor '(2) 'dtype 'int64)) 'reshape (list N))))
  (ax 'plot lx lz "-" 'color "#22d3ee" 'lw 1.4 'label "Lorenz Trajectory")
  (ax 'set-title! "3. SINDy Discovered Lorenz Attractor (x-z)")
  (ax 'set-xlabel! "x(t)")
  (ax 'set-ylabel! "z(t)")
  (ax 'legend 'loc 'upper-right))

;; Panel (1,1): Differentiable EQL Neural-Symbolic Fit
(let ((ax (list-ref r1 1)))
  (ax 'scatter x-eql y-eql 'c "#a78bfa" 's 18 'alpha 0.65 'label "True: 2*sin(x) + 0.5*x^2")
  (ax 'plot x-eql (eql 'predict x-eql) "g-" 'lw 2.4 'label (format "EQL: ~a" (eql 'equation)))
  (ax 'set-title! "4. Differentiable Equation Learner (EQL)")
  (ax 'set-xlabel! "x")
  (ax 'set-ylabel! "y")
  (ax 'legend 'loc 'upper-left))

(fig 'suptitle! "LiTorch Symbolic Regression (`packages/symreg` — GP + Autograd, SINDy & EQL)")

(if *smoke-test?*
    (begin
      (fig 'savefig "/tmp/symreg_demo.png")
      (display "[symreg_demo] Saved /tmp/symreg_demo.png\n"))
    (fig 'show 'controls? #t 'block? #t))
