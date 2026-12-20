;; ============================================================================
;; packages/fixedpoint/core.scm — Exact O(1)-Memory Implicit Differentiation Core
;; ============================================================================
;;
;; Implements the Almeida (1987) / Pineda (1987) / LeCun (1988) / Bai-Kolter-Koltun (2019) /
;; Amos (2022) Implicit Differentiation engine via native PyTorch `autograd-function`:
;;
;;   Forward (under `no-grad`, O(1) memory — NO trajectory stored!):
;;     z* = solve(z = f_theta(z, x))
;;
;;   1-Step Differentiable Re-evaluation + Custom Adjoint Hook:
;;     z_eval = f_theta(detach(z*), x)
;;     y      = %fp-adjoint-hook(spec, z_eval)
;;
;;   Backward (given outer gradient v = dL/dz*):
;;     Solves the Almeida-Pineda-LeCun adjoint equation:
;;       (I - J_f(z*, x)^T) lam* = v
;;     via matrix-free VJP calls, then returns `lam*` into `z_eval`, so PyTorch's
;;     native autograd automatically computes EXACT gradients for ALL parameters
;;     theta AND upstream inputs x in O(1) memory:
;;       dL/dtheta = (df/dtheta)^T lam*,   dL/dx = (df/dx)^T lam*.

;; ---- Native PyTorch `autograd-function` Adjoint Hook ----

(define %fp-adjoint-hook
  (autograd-function
    ;; Forward: identity on `z-eval`, stores backward spec dict in `ctx`
    (lambda (ctx spec z-eval)
      (dict-set! ctx 'spec spec)
      (z-eval 'clone))
    ;; Backward: solve (I - J_f^T) lam* = grad-out in O(1) memory and return lam*
    (lambda (ctx grad-out)
      (let* ((spec       (dict-ref ctx 'spec))
             (f-fn       (dict-ref spec 'f-fn))
             (z-star     (dict-ref spec 'z-star))
             (bwd-solver (dict-ref spec 'bwd-solver 'anderson))
             (bwd-max-it (dict-ref spec 'bwd-max-iter 40))
             (bwd-tol    (dict-ref spec 'bwd-tol 1e-5))
             (bwd-damp   (dict-ref spec 'bwd-damping 1.0))
             (bwd-m      (dict-ref spec 'bwd-m 5))
             (bwd-reg    (dict-ref spec 'bwd-reg 1e-6))
             (info-dict  (dict-ref spec 'info #f)))
        (if (eq? bwd-solver 'jfb)
            (begin
              (when info-dict
                (dict-set! info-dict 'bwd-residual 0.0)
                (dict-set! info-dict 'bwd-iters 0))
              (grad-out 'detach))
            (enable-grad
              ;; Build ONLY a single-step graph at z* for matrix-free VJPs u -> J_f(z*)^T u
              (let* ((z-req (((z-star 'detach) 'clone) 'requires-grad! #t))
                     (fz    ((f-fn z-req) 'add (z-req 'mul 0.0)))
                     (vjp   (lambda (u)
                              (let ((g (car (autograd-grad (list fz) (list z-req) (list u) #t #f))))
                                (g 'detach))))
                     (sol   (fp-solve-adjoint vjp (grad-out 'detach)
                              'solver   bwd-solver
                              'max-iter bwd-max-it
                              'tol      bwd-tol
                              'damping  bwd-damp
                              'm        bwd-m
                              'reg      bwd-reg
                              'f-fn     f-fn
                              'z-star   z-star)))
                (when info-dict
                  (dict-set! info-dict 'bwd-residual (dict-ref sol 'residual 0.0))
                  (dict-set! info-dict 'bwd-iters    (dict-ref sol 'iters 0)))
                ((dict-ref sol 'lam) 'detach))))))))

;; ---- Standalone Functional Implicit Fixed-Point Operator ----

(define (implicit-fixed-point f-fn z0 . opts)
  "Functional O(1)-memory differentiable fixed-point layer for ANY closure `f-fn: z -> f(z)`.
Solves `z* = f-fn(z*)` under `no-grad`, then attaches exact Almeida-Pineda-LeCun implicit
differentiation (or `'jfb` / `'phantom`) so standard `(loss 'backward!)` computes exact
gradients with respect to all captured parameters and inputs without BPTT!

Options:
  `'fwd-solver 'anderson | 'picard | 'broyden | 'ode` (default `'anderson`)
  `'bwd-solver 'anderson | 'rbp | 'neumann | 'gmres | 'bicgstab | 'exact | 'jfb | 'phantom`
  `'fwd-max-iter 60`, `'bwd-max-iter 40`, `'tol 1e-5`, `'damping 1.0`, `'phantom-steps 3`, `'info #f`."
  (let* ((cfg        (%nn-parse-opts opts '((fwd-solver . anderson) (bwd-solver . anderson)
                                            (fwd-max-iter . 60) (bwd-max-iter . 40)
                                            (tol . 1e-5) (damping . 1.0) (m . 5) (dt . 0.1)
                                            (phantom-steps . 3) (phantom-damping . 0.5)
                                            (bwd-reg . 1e-6) (info . #f))))
         (fwd-solver (dict-ref cfg 'fwd-solver 'anderson))
         (bwd-solver (dict-ref cfg 'bwd-solver 'anderson))
         (fwd-max-it (dict-ref cfg 'fwd-max-iter 60))
         (bwd-max-it (dict-ref cfg 'bwd-max-iter 40))
         (tol        (dict-ref cfg 'tol 1e-5))
         (damp       (dict-ref cfg 'damping 1.0))
         (m-hist     (dict-ref cfg 'm 5))
         (dt-ode     (dict-ref cfg 'dt 0.1))
         (info       (or (dict-ref cfg 'info #f) (make-dict)))
         ;; 1. Forward equilibrium solve under `no-grad` (zero trajectory memory!)
         (fwd-res    (fp-solve f-fn (z0 'detach)
                       'solver   fwd-solver
                       'max-iter fwd-max-it
                       'tol      tol
                       'damping  damp
                       'm        m-hist
                       'dt       dt-ode))
         (z-star     ((dict-ref fwd-res 'z) 'detach)))
    (dict-set! info 'fwd-residual   (dict-ref fwd-res 'residual 0.0))
    (dict-set! info 'fwd-iters      (dict-ref fwd-res 'iters 0))
    (dict-set! info 'fwd-converged? (dict-ref fwd-res 'converged? #f))
    ;; 2. Attach backward differentiation rule
    (cond
      ((eq? bwd-solver 'phantom)
       ;; K-step damped Phantom Gradient (Geng et al. 2021): O(K) memory unroll from detach(z*)
       (let ((ksteps (max 1 (dict-ref cfg 'phantom-steps 3)))
             (pdamp  (* 1.0 (dict-ref cfg 'phantom-damping 0.5))))
         (let loop ((k 0) (z z-star))
           (if (>= k ksteps)
               z
               (let ((fz (f-fn z)))
                 (loop (+ k 1)
                       (if (= pdamp 1.0)
                           fz
                           ((z 'mul (- 1.0 pdamp)) 'add (fz 'mul pdamp)))))))))
      ((eq? bwd-solver 'jfb)
       ;; 1-step Jacobian-Free Backprop (Fung et al. 2022)
       (f-fn z-star))
      (else
       ;; Exact O(1)-memory Almeida-Pineda-LeCun implicit differentiation via `autograd-function`!
       (let* ((z-eval (f-fn z-star))
              (spec   (make-dict)))
         (dict-set! spec 'f-fn         f-fn)
         (dict-set! spec 'z-star       z-star)
         (dict-set! spec 'bwd-solver   bwd-solver)
         (dict-set! spec 'bwd-max-iter bwd-max-it)
         (dict-set! spec 'bwd-tol      tol)
         (dict-set! spec 'bwd-damping  damp)
         (dict-set! spec 'bwd-m        m-hist)
         (dict-set! spec 'bwd-reg      (dict-ref cfg 'bwd-reg 1e-6))
         (dict-set! spec 'info         info)
         (%fp-adjoint-hook spec z-eval))))))

;; ---- Jacobian Stability Diagnostics & Regularization (Bai et al. 2021) ----

(define (jacobian-frobenius-reg f-fn z . opts)
  "Differentiable Hutchinson estimate of normalized Jacobian Frobenius norm squared:
  `E_eps[ ||J_f(z)^T eps||_2^2 ] / D ≈ (1 / D) * ||J_f(z)||_F^2`
(Bai et al. 2021, 'Stabilizing Equilibrium Models by Jacobian Regularization').
Supports higher-order autograd (`create-graph? = #t`) so it can be added directly to a training loss!"
  (let* ((cfg    (%nn-parse-opts opts '((n-proj . 1))))
         (nproj  (max 1 (dict-ref cfg 'n-proj 1)))
         (dev    (z 'device))
         (dt     (z 'dtype))
         (zf     (%fp-flatten z))
         (d      (* 1.0 (zf 'size 1)))
         (z-req  (((z 'detach) 'clone) 'requires-grad! #t))
         (fz     ((f-fn z-req) 'add (z-req 'mul 0.0))))
    (let loop ((k 0) (acc #f))
      (if (>= k nproj)
          (acc 'div (* 1.0 nproj))
          (let* ((eps (tensor-randn (z 'shape) 'device dev 'dtype dt))
                 (vjp (car (autograd-grad (list fz) (list z-req) (list eps) #t #t)))
                 (vf  (%fp-flatten vjp))
                 (n2  (((vf 'mul vf) 'sum 1) 'mean))
                 (val (n2 'div d)))
            (loop (+ k 1) (if acc (acc 'add val) val)))))))

(define (spectral-radius-estimate f-fn z . opts)
  "Estimate local spectral radius `rho(J_f(z))` (or largest singular value `sigma_max(J_f(z))`
for asymmetric Jacobians) via power iteration using matrix-free VJPs.
A discrete fixed point is locally contracting when `< 1.0`."
  (let* ((cfg   (%nn-parse-opts opts '((iters . 15))))
         (iters (max 3 (dict-ref cfg 'iters 15)))
         (dev   (z 'device))
         (dt    (z 'dtype)))
    (enable-grad
      (let* ((z-req (((z 'detach) 'clone) 'requires-grad! #t))
             (fz    ((f-fn z-req) 'add (z-req 'mul 0.0)))
             (u0    (tensor-randn (z 'shape) 'device dev 'dtype dt))
             (un0   (max 1e-8 ((((u0 'mul u0) 'sum) 'sqrt) 'item))))
        (let loop ((k 0) (u (u0 'div un0)) (ray 0.0))
          (if (>= k iters)
              ray
              (let* ((jtu  ((car (autograd-grad (list fz) (list z-req) (list u) (< (+ k 1) iters) #f)) 'detach))
                     (nrm  ((((jtu 'mul jtu) 'sum) 'sqrt) 'item)))
                (if (< nrm 1e-10)
                    0.0
                    (loop (+ k 1) (jtu 'div nrm) nrm)))))))))

;; ============================================================================
;; Base Classes: `FixedPointSystem` & `ContinuousFixedPoint`
;; ============================================================================

(define-class FixedPointSystem (Module)
  "Base class (`< Module`) for implicit fixed-point dynamical systems:
  `z_{k+1} = f_theta(z_k, x)`  with equilibrium  `z* = f_theta(z*, x)`.

Unlike scalar EBMs (`lib/nnlib/ebm.scm`), `f_theta` need NOT be the gradient of an energy;
unlike diffusion/flow models (`packages/diffusion`), we need NOT supervise the whole vector field.
Instead, parameters `theta` are trained solely through the fixed points `z*` via O(1)-memory
Almeida-Pineda-LeCun / Amos Implicit Differentiation — zero BPTT trajectory storage!

Subclasses override `(method (step-fn z x) ...)` (or pass a `transition` Module/fn)."
  (fields transition state-dim
          fwd-solver bwd-solver fwd-max-iter bwd-max-iter
          tol damping anderson-m dt phantom-steps phantom-damping
          last-info)

  (constructor (trans . opts)
    (let* ((cfg (%nn-parse-opts opts '((state-dim . #f)
                                       (fwd-solver . anderson) (bwd-solver . anderson)
                                       (fwd-max-iter . 60) (bwd-max-iter . 40)
                                       (tol . 1e-5) (damping . 1.0) (m . 5) (dt . 0.1)
                                       (phantom-steps . 3) (phantom-damping . 0.5)
                                       (device . cpu)))))
      (setq device          (dict-ref cfg 'device 'cpu)
            transition      trans
            state-dim       (dict-ref cfg 'state-dim #f)
            fwd-solver      (dict-ref cfg 'fwd-solver 'anderson)
            bwd-solver      (dict-ref cfg 'bwd-solver 'anderson)
            fwd-max-iter    (dict-ref cfg 'fwd-max-iter 60)
            bwd-max-iter    (dict-ref cfg 'bwd-max-iter 40)
            tol             (dict-ref cfg 'tol 1e-5)
            damping         (dict-ref cfg 'damping 1.0)
            anderson-m      (dict-ref cfg 'm 5)
            dt              (dict-ref cfg 'dt 0.1)
            phantom-steps   (dict-ref cfg 'phantom-steps 3)
            phantom-damping (dict-ref cfg 'phantom-damping 0.5)
            last-info       (make-dict))))

  (method (submodules)
    (if (and transition (is-a? transition Module)) (list transition) '()))

  (method (step-fn z x)
    "Single dynamical step `f_theta(z, x)`. Override in subclasses or provide `transition`."
    (if transition
        (if x (transition z x) (transition z))
        (error "FixedPointSystem.step-fn: override step-fn or pass a transition Module/fn")))

  (method (step z . rest)
    "Evaluate one step `f_theta(z, [x])`."
    (let ((x (if (pair? rest) (car rest) #f)))
      (self 'step-fn z x)))

  (method (residual z . rest)
    "Fixed-point residual `f_theta(z, [x]) - z` (zero at a fixed point)."
    (let ((x (if (pair? rest) (car rest) #f)))
      ((self 'step-fn z x) 'sub z)))

  (method (default-init x)
    "Default initial state `z_0` (zeros matching batch size of `x` and `state-dim`)."
    (cond
      ((and x state-dim)
       (tensor-zeros (list (x 'size 0) state-dim) 'device (x 'device) 'dtype (x 'dtype)))
      (x
       (tensor-zeros (x 'shape) 'device (x 'device) 'dtype (x 'dtype)))
      (else
       (error "FixedPointSystem: provide initial state `'z0` when `x` is #f"))))

  (method (solve x . opts)
    "Solve for the fixed point `z* = f_theta(z*, x)` under `no-grad`.
Returns dict with `'z`, `'residual`, `'iters`, `'converged?`, and optional `'trajectory`."
    (let* ((cfg    (%nn-parse-opts opts (list (cons 'z0 #f)
                                              (cons 'solver fwd-solver)
                                              (cons 'max-iter fwd-max-iter)
                                              (cons 'tol tol)
                                              (cons 'damping damping)
                                              (cons 'm anderson-m)
                                              (cons 'dt dt)
                                              (cons 'return-trajectory #f))))
           (z0     (or (dict-ref cfg 'z0 #f) (self 'default-init x)))
           (f-at-x (lambda (z) (self 'step-fn z x))))
      (fp-solve f-at-x z0
        'solver            (dict-ref cfg 'solver fwd-solver)
        'max-iter          (dict-ref cfg 'max-iter fwd-max-iter)
        'tol               (dict-ref cfg 'tol tol)
        'damping           (dict-ref cfg 'damping damping)
        'm                 (dict-ref cfg 'm anderson-m)
        'dt                (dict-ref cfg 'dt dt)
        'return-trajectory (dict-ref cfg 'return-trajectory #f))))

  (method (forward . args)
    "Differentiable forward pass returning fixed point `z*` with O(1)-memory implicit differentiation!
Calling conventions:
  `(sys x)`                      — conditioned on input `x`, default `z0 = 0`
  `(sys x 'z0 z-init ...)`       — explicit initial state and/or solver overrides
  `(sys #f 'z0 z-init ...)`      — autonomous dynamical system starting from `z-init`."
    (let* ((x      (if (and (pair? args) (not (symbol? (car args)))) (car args) #f))
           (opts   (if (and (pair? args) (not (symbol? (car args)))) (cdr args) args))
           (cfg    (%nn-parse-opts opts (list (cons 'z0 #f)
                                              (cons 'fwd-solver fwd-solver)
                                              (cons 'bwd-solver bwd-solver)
                                              (cons 'fwd-max-iter fwd-max-iter)
                                              (cons 'bwd-max-iter bwd-max-iter)
                                              (cons 'tol tol)
                                              (cons 'damping damping)
                                              (cons 'm anderson-m)
                                              (cons 'dt dt)
                                              (cons 'phantom-steps phantom-steps)
                                              (cons 'phantom-damping phantom-damping))))
           (z0     (or (dict-ref cfg 'z0 #f) (self 'default-init x)))
           (f-at-x (lambda (z) (self 'step-fn z x))))
      (implicit-fixed-point f-at-x z0
        'fwd-solver      (dict-ref cfg 'fwd-solver fwd-solver)
        'bwd-solver      (dict-ref cfg 'bwd-solver bwd-solver)
        'fwd-max-iter    (dict-ref cfg 'fwd-max-iter fwd-max-iter)
        'bwd-max-iter    (dict-ref cfg 'bwd-max-iter bwd-max-iter)
        'tol             (dict-ref cfg 'tol tol)
        'damping         (dict-ref cfg 'damping damping)
        'm               (dict-ref cfg 'm anderson-m)
        'dt              (dict-ref cfg 'dt dt)
        'phantom-steps   (dict-ref cfg 'phantom-steps phantom-steps)
        'phantom-damping (dict-ref cfg 'phantom-damping phantom-damping)
        'info            last-info)))

  (method (jacobian-reg z . rest)
    "Differentiable Jacobian Frobenius regularization `(1/D) ||J_f(z, x)||_F^2` (Bai et al. 2021)."
    (let* ((x    (if (and (pair? rest) (not (symbol? (car rest)))) (car rest) #f))
           (opts (if (and (pair? rest) (not (symbol? (car rest)))) (cdr rest) rest)))
      (apply jacobian-frobenius-reg (lambda (zv) (self 'step-fn zv x)) z opts)))

  (method (spectral-radius z . rest)
    "Estimate local spectral radius `rho(J_f(z, x))` (< 1 indicates local attractor stability)."
    (let* ((x    (if (and (pair? rest) (not (symbol? (car rest)))) (car rest) #f))
           (opts (if (and (pair? rest) (not (symbol? (car rest)))) (cdr rest) rest)))
      (apply spectral-radius-estimate (lambda (zv) (self 'step-fn zv x)) z opts)))

  (method (attractor-loss z-target . rest)
    "Train `f_theta` to have **stable attracting fixed points** at `z-target` (optional `x`)
WITHOUT needing an energy function or supervising a full vector field!

Combines three complementary terms:
  1. Equilibrium condition: `fp-weight * MSE(f_theta(z_target, x), z_target)`
  2. Implicit basin-of-attraction pull (O(1) memory, NO BPTT!):
     perturbs `z0 = z_target + noise-std * eps`, solves `z* = forward(x, 'z0 z0)`,
     and minimizes `basin-weight * MSE(z*, z_target)` via Almeida-Pineda implicit diff!
  3. Contractive Jacobian stability penalty:
     `jac-weight * relu(jacobian-reg(z_target, x) - contraction-target^2)`."
    (let* ((x    (if (and (pair? rest) (not (symbol? (car rest)))) (car rest) #f))
           (opts (if (and (pair? rest) (not (symbol? (car rest)))) (cdr rest) rest))
           (cfg  (%nn-parse-opts opts '((noise-std . 0.2) (fp-weight . 2.0)
                                        (basin-weight . 0.3) (jac-weight . 0.6)
                                        (contraction-target . 0.25) (n-proj . 1))))
           (nstd (dict-ref cfg 'noise-std 0.2))
           (w-fp (dict-ref cfg 'fp-weight 2.0))
           (w-bs (dict-ref cfg 'basin-weight 0.3))
           (w-jc (dict-ref cfg 'jac-weight 0.6))
           (ctar (dict-ref cfg 'contraction-target 0.25))
           (dev  (z-target 'device))
           (dtp  (z-target 'dtype))
           (tot  (tensor 0.0 'device dev 'dtype dtp)))
      ;; 1. Exact fixed-point condition: f(z_target, x) = z_target
      (when (> w-fp 0.0)
        (let* ((res (self 'residual z-target x))
               (lfp ((res 'mul res) 'mean)))
          (set! tot (tot 'add (lfp 'mul w-fp)))))
      ;; 2. Implicit basin-of-attraction pull from noisy initial state z0
      (when (> w-bs 0.0)
        (let* ((z0  (z-target 'add ((tensor-randn (z-target 'shape) 'device dev 'dtype dtp) 'mul nstd)))
               (zs  (self 'forward x 'z0 z0))
               (err (zs 'sub z-target))
               (lbs ((err 'mul err) 'mean)))
          (set! tot (tot 'add (lbs 'mul w-bs)))))
      ;; 3. Local Jacobian contraction stability (keeps rho(J_f) < 1)
      (when (> w-jc 0.0)
        (let* ((jr  (self 'jacobian-reg z-target x 'n-proj (dict-ref cfg 'n-proj 1)))
               (pen (nn-relu (jr 'sub (* ctar ctar)))))
          (set! tot (tot 'add (pen 'mul w-jc)))))
      tot)))

(define-class ContinuousFixedPoint (FixedPointSystem)
  "Base class (`< FixedPointSystem < Module`) for continuous-time dynamical systems:
  `dz/dt = F_theta(z, x)`  with equilibrium  `F_theta(z*, x) = 0`
(Almeida 1987; Pineda 1987; LeCun 1988).

Subclasses override `(method (drift z x) ...)` returning `F_theta(z, x)`.
Converts cleanly to the equivalent discrete map `step-fn(z, x) = z + dt * F_theta(z, x)`,
whose fixed points are identically `F_theta(z*, x) = 0` and whose implicit gradient is
mathematically identical to `(-J_F^T)^{-1} dF/dtheta` (independent of `dt`)!"
  (fields)

  (constructor (drift-net . opts)
    (apply super 'init drift-net opts))

  (method (drift z x)
    "Continuous-time vector field `dz/dt = F_theta(z, x)`."
    (if transition
        (if x (transition z x) (transition z))
        (error "ContinuousFixedPoint.drift: override drift or pass a drift-net Module/fn")))

  (method (step-fn z x)
    "Equivalent Euler step `z + dt * F_theta(z, x)` sharing the exact equilibria and implicit gradient."
    (z 'add ((self 'drift z x) 'mul dt)))

  (method (solve x . opts)
    "Solve `F_theta(z*, x) = 0` via `'ode` integration (RK4/Heun/Euler) or `'anderson`/`'broyden`."
    (let* ((cfg    (%nn-parse-opts opts (list (cons 'z0 #f)
                                              (cons 'solver fwd-solver)
                                              (cons 'max-iter fwd-max-iter)
                                              (cons 'tol tol)
                                              (cons 'damping damping)
                                              (cons 'm anderson-m)
                                              (cons 'dt dt)
                                              (cons 'method 'rk4)
                                              (cons 'return-trajectory #f))))
           (z0     (or (dict-ref cfg 'z0 #f) (self 'default-init x)))
           (solver (dict-ref cfg 'solver fwd-solver)))
      (if (eq? solver 'ode)
          (fp-solve-ode (lambda (z) (self 'drift z x)) z0
            'max-iter          (dict-ref cfg 'max-iter fwd-max-iter)
            'tol               (dict-ref cfg 'tol tol)
            'dt                (dict-ref cfg 'dt dt)
            'method            (dict-ref cfg 'method 'rk4)
            'return-trajectory (dict-ref cfg 'return-trajectory #f))
          (apply super 'solve x opts)))))

;; ============================================================================
;; EBM Ecosystem Bridges: `FixedPointInfer (< Inferencer)` & `AttractorLoss (< EBMLoss)`
;; ============================================================================

(define-class FixedPointInfer (Inferencer)
  "Wraps any `FixedPointSystem` as a standard `lib/nnlib` `Inferencer`!
Calling `(inf 'infer x)` or `(inf 'infer-info x)` solves the fixed point `z*(x)` and
returns the converged equilibrium state (plus residual / iterations / trajectory)."
  (fields sys (solver #f) (max-iter #f) (tol #f) (z0 #f) (return-trajectory #f))

  (constructor (fp-sys . opts)
    (let ((cfg (%nn-parse-opts opts '((solver . #f) (max-iter . #f) (tol . #f)
                                      (z0 . #f) (return-trajectory . #f)))))
      (super 'init fp-sys)
      (setq sys               fp-sys
            solver            (dict-ref cfg 'solver #f)
            max-iter          (dict-ref cfg 'max-iter #f)
            tol               (dict-ref cfg 'tol #f)
            z0                (dict-ref cfg 'z0 #f)
            return-trajectory (dict-ref cfg 'return-trajectory #f))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg    (%nn-parse-opts opts (list (cons 'solver solver)
                                              (cons 'max-iter max-iter)
                                              (cons 'tol tol)
                                              (cons 'z0 z0)
                                              (cons 'y-init #f)
                                              (cons 'return-trajectory return-trajectory))))
           (x      (if (pair? obs-list) (car obs-list) #f))
           (init-z (or (dict-ref cfg 'y-init #f) (dict-ref cfg 'z0 z0)))
           (res    (sys 'solve x
                     'z0                init-z
                     'solver            (or (dict-ref cfg 'solver solver) (field sys 'fwd-solver))
                     'max-iter          (or (dict-ref cfg 'max-iter max-iter) (field sys 'fwd-max-iter))
                     'tol               (or (dict-ref cfg 'tol tol) (field sys 'tol))
                     'return-trajectory (dict-ref cfg 'return-trajectory return-trajectory)))
           (out    (make-dict)))
      (dict-set! out 'y          (dict-ref res 'z))
      (dict-set! out 'energy     (dict-ref res 'residual))
      (dict-set! out 'residual   (dict-ref res 'residual))
      (dict-set! out 'steps-run  (dict-ref res 'iters))
      (dict-set! out 'converged? (dict-ref res 'converged?))
      (when (dict-ref res 'trajectory #f)
        (dict-set! out 'trajectory (dict-ref res 'trajectory)))
      out)))

(define-class AttractorLoss (EBMLoss)
  "Adapts `(fp-sys 'attractor-loss z-target [x])` as a standard `lib/nnlib` `EBMLoss`
(compatible with `Trainer` and `(optim-adam (loss-obj 'parameters) lr)`)."
  (fields noise-std fp-weight basin-weight jac-weight contraction-target)

  (constructor (fp-sys . opts)
    (let ((cfg (%nn-parse-opts opts '((noise-std . 0.2) (fp-weight . 2.0)
                                      (basin-weight . 0.3) (jac-weight . 0.6)
                                      (contraction-target . 0.25)))))
      (super 'init fp-sys)
      (setq noise-std          (dict-ref cfg 'noise-std 0.2)
            fp-weight          (dict-ref cfg 'fp-weight 2.0)
            basin-weight       (dict-ref cfg 'basin-weight 0.3)
            jac-weight         (dict-ref cfg 'jac-weight 0.6)
            contraction-target (dict-ref cfg 'contraction-target 0.25))))

  (method (loss . args)
    ;; Supports `(loss z-target)` (autonomous) or `(loss x z-target)` (conditioned)
    (if (= (length args) 1)
        (ebm 'attractor-loss (car args)
             'noise-std noise-std 'fp-weight fp-weight
             'basin-weight basin-weight 'jac-weight jac-weight
             'contraction-target contraction-target)
        (ebm 'attractor-loss (cadr args) (car args)
             'noise-std noise-std 'fp-weight fp-weight
             'basin-weight basin-weight 'jac-weight jac-weight
             'contraction-target contraction-target))))
