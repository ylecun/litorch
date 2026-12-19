;; ============================================================================
;; packages/symreg/init.scm — Symbolic Regression Suite (`packages/symreg`)
;; ============================================================================
;;
;; Exploits LiTorch's homoiconicity (expressions ARE Lisp S-expressions!) +
;; native PyTorch Autograd (`optim-adam`) to discover closed-form analytical
;; equations and governing ODEs directly from PyTorch Tensors!
;;
;; Quick start:
;;   (import "symreg" as 'sr)
;;   (define X (tensor-linspace -3.0 3.0 120))
;;   (define y (+ (* 2.5 (sin X)) (* 0.5 X X) -1.0))
;;
;;   ;; 1. Unified hybrid SINDy + Evolutionary GP + PyTorch Autograd:
;;   (define model (sr.SymbolicRegressor 'method 'auto 'var-names '(x) 'seed 42))
;;   (model 'fit! X y)
;;   (display (model 'report))
;;   (model 'equation)    ; -> "2.5*sin(x) + 0.5*x^2 - 1"
;;   (model 'to-latex)    ; -> LaTeX formula
;;   (model 'to-pytorch)  ; -> Python/PyTorch expression
;;
;;   ;; 2. Discover governing ODE systems dx/dt = f(x) from trajectories (SINDy):
;;   (define ode (sr.sindy-discover-ode t-grid States 'var-names '(x y z) 'poly-degree 2))
;;
;;   ;; 3. Differentiable Equation Learner (EQL) neural-symbolic network:
;;   (define eql (sr.EQLRegressor))
;;   (eql 'fit! X y 'var-names '(x))
;;   (eql 'equation)

(define __doc__ "Homoiconic symbolic regression suite: PySR-style Evolutionary GP + PyTorch Autograd constant optimization, SINDy sparse equation/ODE discovery (STLSQ), Differentiable Equation Learner (EQL), algebraic simplifier, symbolic differentiation, Pareto frontier, and LaTeX/PyTorch export.")

(load "expr.scm")
(load "evolve.scm")
(load "sindy.scm")

(define (fit X y . opts)
  "Convenience one-liner: `(sr.fit X y ['method 'auto|'gp|'sindy|'eql] [opts...])` returning a fitted `SymbolicRegressor` (or `EQLRegressor`)."
  (let* ((cfg (%sr-parse-kw opts))
         (m   (dict-ref cfg 'method 'auto)))
    (if (eq? m 'eql)
        (let ((e (EQLRegressor)))
          (apply e 'fit! X y opts))
        (let ((reg (apply SymbolicRegressor opts)))
          (reg 'fit! X y)))))
