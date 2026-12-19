;; ============================================================================
;; packages/pde/pinn.scm — Physics-Informed Neural Networks & Inverse PDEs
;; ============================================================================
;;
;; Powered by LiTorch's exact higher-order PyTorch `autograd-grad` (`create-graph? = #t`),
;; `lib/nnlib` neural modules, and `packages/nummath/optim.scm`!
;;
;; Provides:
;;   - Higher-order exact PDE derivatives via PyTorch double-backprop:
;;       `pinn-deriv`      (exact `du/dx` with `create-graph? = #t`!)
;;       `pinn-deriv2`     (exact `d^2u/dx^2` with `create-graph? = #t`!)
;;       `pinn-laplacian`  (exact `d^2u/dx^2 + d^2u/dy^2 + ...` for N-D coordinates!)
;;   - `PINN` class (MLP with smooth `Tanh`/`SiLU` activations + Adam & L-BFGS training!)
;;   - `inverse-pde-fit`: Differentiable inverse PDE solver recovering unknown physical
;;     parameters (diffusivity, wave speed, source terms) directly from sparse observations
;;     by backpropagating PyTorch autograd through the PDE time-stepper!

(import "nnlib")

;; ==================== 1. Exact Higher-Order Autograd PDE Derivatives ====================

(define (pinn-deriv u x)
  "Compute exact 1st partial derivative `du/dx` with `create-graph? = #t` so 2nd derivatives & training grads flow cleanly!"
  (car (autograd-grad u x (tensor-ones-like u) #t #t)))

(define (pinn-deriv2 u x)
  "Compute exact 2nd partial derivative `d^2u/dx^2` via PyTorch double-backpropagation (`create-graph? = #t`)!"
  (let ((du (pinn-deriv u x)))
    (car (autograd-grad du x (tensor-ones-like du) #t #t))))

(define (pinn-laplacian u coords)
  "Compute exact Laplacian `sum_k d^2u / dx_k^2` for list of coordinate tensors `coords` (`(list x y ...)`)."
  (fold-left (lambda (acc xi) (+ acc (pinn-deriv2 u xi)))
             (tensor-zeros-like u)
             coords))

;; ==================== 2. Physics-Informed Neural Network (`PINN`) ====================

(define-class PINN (Module)
  "Smooth Physics-Informed Neural Network (Raissi et al. 2019) using `Tanh` (infinitely differentiable!)
with built-in `train-pinn!` supporting Adam + optional L-BFGS polishing!
Usage: `(PINN in-dim hidden-dim out-dim [n-hidden=3])`"
  (fields net in-dim out-dim)
  (constructor (d-in d-hid d-out . rest)
    (let* ((n-hid (if (pair? rest) (car rest) 3))
           (layers (list (Linear d-in d-hid) (Tanh))))
      (for* (_i 0 (- n-hid 1))
        (setq layers (append layers (list (Linear d-hid d-hid) (Tanh)))))
      (setq layers (append layers (list (Linear d-hid d-out)))
            net    (apply Sequential layers)
            in-dim d-in
            out-dim d-out)))

  (method (submodules) (list net))

  (method (forward . coords)
    "Evaluate `u(x1, x2, ...)`. Accepts either a single `[N, D]` tensor or separate `[N, 1]` coordinate tensors!"
    (if (= (length coords) 1)
        (net (car coords))
        (net (tensor-cat coords 1))))

  (method (train-pinn! loss-fn . rest)
    "Train PINN minimizing physics + boundary residual `(loss-fn self)`.
Options: `'adam-steps 400`, `'lr 1e-2`, `'lbfgs-steps 0`, `'verbose? #f`.
Returns dict `'loss-init`, `'loss-final`, `'history`."
    (let ((adam-steps 400) (lr 1e-2) (lbfgs-steps 0) (verbose? #f))
      (let lp ((xs rest))
        (when (and (pair? xs) (pair? (cdr xs)))
          (cond ((eq? (car xs) 'adam-steps)  (setq adam-steps  (cadr xs)))
                ((eq? (car xs) 'lr)          (setq lr          (* 1.0 (cadr xs))))
                ((eq? (car xs) 'lbfgs-steps) (setq lbfgs-steps (cadr xs)))
                ((eq? (car xs) 'verbose?)    (setq verbose?    (cadr xs))))
          (lp (cddr xs))))
      (let* ((params (self 'parameters))
             (opt    (optim-adam params lr))
             (hist   '())
             (loss0  #f)
             (lossf  0.0))
        (for* (step 0 adam-steps)
          (opt 'zero-grad!)
          (let* ((L  (loss-fn self))
                 (lv (L 'item)))
            (unless loss0 (setq loss0 lv))
            (setq lossf lv)
            (when (or (= step 0) (= (modulo (+ step 1) 50) 0))
              (setq hist (cons lv hist))
              (when verbose?
                (println (format "  [PINN Adam ~a/~a] loss = ~a" (+ step 1) adam-steps lv))))
            (L 'backward!)
            (opt 'step!)))
        ;; Optional L-BFGS polishing (from packages/nummath/optim.scm!) for crisp PDE residuals
        (when (> lbfgs-steps 0)
          (let ((lbfgs (LBFGS params 'history 10)))
            (let ((res (lbfgs 'optimize! (lambda () (loss-fn self)) lbfgs-steps 1e-9)))
              (setq lossf (dict-ref res 'f))
              (when verbose?
                (println (format "  [PINN L-BFGS] final loss = ~a" lossf))))))
        (let ((d (make-dict)))
          (dict-set! d 'loss-init  loss0)
          (dict-set! d 'loss-final lossf)
          (dict-set! d 'history    (reverse hist))
          d)))))

;; ==================== 3. Differentiable Inverse PDE Solver (`inverse-pde-fit`) ====================

(define (inverse-pde-fit forward-pde-fn target-u init-params . rest)
  "Differentiable Inverse PDE Solver!
Recovers unknown physical parameters (e.g., diffusivity `alpha`, wave speed `c`, or spatially-varying field)
by backpropagating PyTorch autograd directly through a differentiable PDE solver `forward-pde-fn(params)`!
Options: `'steps 150`, `'lr 0.05`, `'reg-fn #f`.
Returns dict `'params`, `'loss-init`, `'loss-final`, `'pred`."
  (let ((steps 150) (lr 0.05) (reg-fn #f))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'steps)  (setq steps  (cadr xs)))
              ((eq? (car xs) 'lr)     (setq lr     (* 1.0 (cadr xs))))
              ((eq? (car xs) 'reg-fn) (setq reg-fn (cadr xs))))
        (lp (cddr xs))))
    (let* ((plist  (if (list? init-params) init-params (list init-params)))
           (params (map (lambda (p) (tensor-requires-grad! ((p 'detach) 'clone) #t)) plist))
           (opt    (optim-adam params lr))
           (loss0  #f)
           (lossf  0.0))
      (for* (_step 0 steps)
        (opt 'zero-grad!)
        (let* ((pred (forward-pde-fn (if (list? init-params) params (car params))))
               (diff (- pred target-u))
               (L    (+ (tensor-mean (* diff diff))
                        (if reg-fn (reg-fn (if (list? init-params) params (car params))) 0.0)))
               (lv   (L 'item)))
          (unless loss0 (setq loss0 lv))
          (setq lossf lv)
          (L 'backward!)
          (opt 'step!)))
      (let* ((out-p (if (list? init-params) params (car params)))
             (pred  (no-grad (forward-pde-fn out-p)))
             (d     (make-dict)))
        (dict-set! d 'params     out-p)
        (dict-set! d 'loss-init  loss0)
        (dict-set! d 'loss-final lossf)
        (dict-set! d 'pred       pred)
        d))))
