;; ============================================================================
;; lib/control.scm — Trajectory Optimization & Model Predictive Control (MPC)
;; ============================================================================
;;
;; Load via: (import "control")
;;
;; Unifies sampling-based, second-order, and gradient-based optimal control
;; directly on PyTorch Tensors (works with differentiable physics, CTP-JEPA
;; world models, Energy-Based Models, and MuJoCo simulators):
;;   - `CEMPlanner`   : Vectorized Cross-Entropy Method
;;   - `MPPIPlanner`  : Model Predictive Path Integral Control
;;   - `ILQRPlanner`  : Iterative LQR (Riccati backward pass + LM line search)
;;   - `ShootingMPC`  : Differentiable Direct Shooting (Adam BPTT)
;;   - Built-in differentiable environments: `pendulum-step`, `point-mass-2d-step`

;; ==================== Helpers ====================

(define (%ctrl-parse-opts opts defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs opts))
      (when (pair? xs)
        (when (null? (cdr xs)) (error "control: missing option value for" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (%ctrl-clamp u u-min u-max)
  (if (and u-min u-max)
      (tensor-clamp u u-min u-max)
      u))

;; ==================== Built-in Differentiable Environments ====================

(define (pendulum-step x u . rest)
  "Differentiable inverted pendulum dynamics (single `[2]` or batched `[N, 2]`).
State `x = [theta, theta_dot]` where `theta = 0` is upright; torque `u` in `[-u_max, u_max]`.
Optional `[dt=0.05] [g=9.81] [l=1.0] [m=1.0] [damping=0.05]`."
  (let* ((dt (if (>= (length rest) 1) (car rest) 0.05))
         (g  (if (>= (length rest) 2) (cadr rest) 9.81))
         (l  (if (>= (length rest) 3) (caddr rest) 1.0))
         (m  (if (>= (length rest) 4) (cadddr rest) 1.0))
         (b  (if (>= (length rest) 5) (list-ref rest 4) 0.05))
         (batched? (= (x 'ndim) 2))
         (th   (if batched? (x [:, 0:1]) (x [0:1])))
         (thd  (if batched? (x [:, 1:2]) (x [1:2])))
         (uu   (if (= (u 'ndim) (th 'ndim)) u (u 'reshape (th 'shape))))
         (thdd (+ (* (/ g l) (sin th))
                  (- (* b thd))
                  (/ uu (* m l l))))
         (thd-next (+ thd (* dt thdd)))
         (th-next  (+ th  (* dt thd-next))))
    (tensor-cat (list th-next thd-next) (if batched? 1 0))))

(define (point-mass-2d-step x u . rest)
  "Differentiable 2D double integrator (`x = [px, py, vx, vy]`, `u = [ax, ay]`, single or batched `[N, 4]`).
Optional `[dt=0.1] [drag=0.05]`."
  (let* ((dt   (if (>= (length rest) 1) (car rest) 0.1))
         (drag (if (>= (length rest) 2) (cadr rest) 0.05))
         (batched? (= (x 'ndim) 2))
         (pos  (if batched? (x [:, 0:2]) (x [0:2])))
         (vel  (if batched? (x [:, 2:4]) (x [2:4])))
         (vel2 (+ (* (- 1.0 drag) vel) (* dt u)))
         (pos2 (+ pos (* dt vel2))))
    (tensor-cat (list pos2 vel2) (if batched? 1 0))))

;; ==================== 1. CEMPlanner (Cross-Entropy Method) ====================

(define-class CEMPlanner ()
  "Vectorized Cross-Entropy Method (CEM) trajectory optimizer & receding-horizon MPC planner.
`step-fn`: `(lambda (X U) -> X-next)` supporting batched `[N, S]` and `[N, A]` tensors.
`cost-fn`: `(lambda (X U t) -> cost-[N])` returning per-sample scalar cost tensor `[N]`."
  (fields step-fn cost-fn act-dim horizon num-samples num-elites iters
          u-min u-max init-std alpha warm-mean)

  (constructor (step-f cost-f a-dim . opts)
    (let ((cfg (%ctrl-parse-opts opts
                 '((horizon . 15) (num-samples . 256) (num-elites . 32) (iters . 6)
                   (u-min . -2.0) (u-max . 2.0) (init-std . 1.0) (alpha . 0.25)))))
      (setq step-fn     step-f
            cost-fn     cost-f
            act-dim     a-dim
            horizon     (dict-ref cfg 'horizon 15)
            num-samples (dict-ref cfg 'num-samples 256)
            num-elites  (dict-ref cfg 'num-elites 32)
            iters       (dict-ref cfg 'iters 6)
            u-min       (dict-ref cfg 'u-min -2.0)
            u-max       (dict-ref cfg 'u-max 2.0)
            init-std    (dict-ref cfg 'init-std 1.0)
            alpha       (dict-ref cfg 'alpha 0.25)
            warm-mean   (tensor-zeros (list horizon act-dim)))))

  (method (reset!)
    (setq warm-mean (tensor-zeros (list horizon act-dim)))
    self)

  (method (plan x0)
    "Optimize an action sequence from state `x0` (`[S]`). Returns `(list u0 u-seq best-cost)`."
    (no-grad
      (let* ((mean (warm-mean 'clone))
             (std  (* (tensor-ones (list horizon act-dim)) init-std))
             (x0-b ((x0 'unsqueeze 0) 'expand (list num-samples (x0 'numel))))
             (best-u mean)
             (best-c 1e30))
        (for* (_iter 0 iters)
          (let* ((eps (tensor-randn (list num-samples horizon act-dim)))
                 (U   (%ctrl-clamp (+ (mean 'unsqueeze 0) (* (std 'unsqueeze 0) eps)) u-min u-max))
                 (costs (tensor-zeros (list num-samples)))
                 (cur (x0-b 'clone)))
            (for* (t 0 horizon)
              (let* ((ut (U [:, t, :]))
                     (ct (cost-fn cur ut t)))
                (setq costs (+ costs (ct 'reshape (list num-samples)))
                      cur   (step-fn cur ut))))
            ;; Select top num-elites lowest-cost trajectories
            (let* ((tk   (tensor-topk (- costs) num-elites))
                   (eidx (cadr tk))
                   (elites (tensor-index-select U 0 eidx))
                   (new-m (elites 'mean 0))
                   (new-s (+ (tensor-std elites 0) 1e-3))
                   (min-idx (inexact->exact ((eidx [0]) 'item)))
                   (min-c ((costs [min-idx]) 'item)))
              (when (< min-c best-c)
                (setq best-c min-c
                      best-u ((U [min-idx, :, :]) 'clone)))
              (setq mean (+ (* alpha mean) (* (- 1.0 alpha) new-m))
                    std  (+ (* alpha std)  (* (- 1.0 alpha) new-s))))))
        ;; Warm-start shift for next receding-horizon step
        (if (> horizon 1)
            (setq warm-mean (tensor-cat (list (mean [1:, :]) (tensor-zeros (list 1 act-dim))) 0))
            (setq warm-mean (tensor-zeros (list 1 act-dim))))
        (list (best-u [0, :]) best-u best-c)))))

;; ==================== 2. MPPIPlanner (Model Predictive Path Integral) ====================

(define-class MPPIPlanner ()
  "Model Predictive Path Integral (MPPI) stochastic trajectory optimizer.
Weights sampled perturbations via `w_k = softmax(-cost_k / temp)`."
  (fields step-fn cost-fn act-dim horizon num-samples iters
          temp noise-std u-min u-max warm-u)

  (constructor (step-f cost-f a-dim . opts)
    (let ((cfg (%ctrl-parse-opts opts
                 '((horizon . 15) (num-samples . 256) (iters . 4)
                   (temp . 1.0) (noise-std . 0.6) (u-min . -2.0) (u-max . 2.0)))))
      (setq step-fn     step-f
            cost-fn     cost-f
            act-dim     a-dim
            horizon     (dict-ref cfg 'horizon 15)
            num-samples (dict-ref cfg 'num-samples 256)
            iters       (dict-ref cfg 'iters 4)
            temp        (dict-ref cfg 'temp 1.0)
            noise-std   (dict-ref cfg 'noise-std 0.6)
            u-min       (dict-ref cfg 'u-min -2.0)
            u-max       (dict-ref cfg 'u-max 2.0)
            warm-u      (tensor-zeros (list horizon act-dim)))))

  (method (reset!)
    (setq warm-u (tensor-zeros (list horizon act-dim)))
    self)

  (method (plan x0)
    "Optimize action sequence from `x0` (`[S]`). Returns `(list u0 u-seq mean-cost)`."
    (no-grad
      (let* ((U-nom (warm-u 'clone))
             (x0-b  ((x0 'unsqueeze 0) 'expand (list num-samples (x0 'numel))))
             (last-cost 0.0))
        (for* (_iter 0 iters)
          (let* ((eps   (* (tensor-randn (list num-samples horizon act-dim)) noise-std))
                 (U     (%ctrl-clamp (+ (U-nom 'unsqueeze 0) eps) u-min u-max))
                 (dU    (- U (U-nom 'unsqueeze 0)))
                 (costs (tensor-zeros (list num-samples)))
                 (cur   (x0-b 'clone)))
            (for* (t 0 horizon)
              (let* ((ut (U [:, t, :]))
                     (ct (cost-fn cur ut t)))
                (setq costs (+ costs (ct 'reshape (list num-samples)))
                      cur   (step-fn cur ut))))
            (let* ((cmin  ((costs 'min) 'item))
                   (w     (nn-softmax (/ (- (- costs cmin)) temp) 0))
                   (w3    ((w 'unsqueeze 1) 'unsqueeze 2))
                   (upd   ((* w3 dU) 'sum 0)))
              (setq U-nom (%ctrl-clamp (+ U-nom upd) u-min u-max)
                    last-cost cmin))))
        (if (> horizon 1)
            (setq warm-u (tensor-cat (list (U-nom [1:, :]) (tensor-zeros (list 1 act-dim))) 0))
            (setq warm-u (tensor-zeros (list 1 act-dim))))
        (list (U-nom [0, :]) U-nom last-cost)))))

;; ==================== 3. ShootingMPC (Differentiable Autograd BPTT) ====================

(define-class ShootingMPC ()
  "Differentiable Direct Shooting MPC using PyTorch autograd (Adam backpropagation through time)."
  (fields step-fn cost-fn act-dim horizon iters lr u-min u-max warm-u)

  (constructor (step-f cost-f a-dim . opts)
    (let ((cfg (%ctrl-parse-opts opts
                 '((horizon . 15) (iters . 40) (lr . 0.1) (u-min . -2.0) (u-max . 2.0)))))
      (setq step-fn step-f
            cost-fn cost-f
            act-dim a-dim
            horizon (dict-ref cfg 'horizon 15)
            iters   (dict-ref cfg 'iters 40)
            lr      (dict-ref cfg 'lr 0.1)
            u-min   (dict-ref cfg 'u-min -2.0)
            u-max   (dict-ref cfg 'u-max 2.0)
            warm-u  (tensor-zeros (list horizon act-dim)))))

  (method (reset!)
    (setq warm-u (tensor-zeros (list horizon act-dim)))
    self)

  (method (plan x0)
    "Optimize action sequence via autograd BPTT from `x0`. Returns `(list u0 u-seq final-cost)`."
    (let* ((U-raw ((warm-u 'clone) 'requires-grad! #t))
           (opt   (optim-adam (list U-raw) lr))
           (last-loss 0.0))
      (for* (_k 0 iters)
        (optim-zero-grad! opt)
        (let ((cur (x0 'detach))
              (tot (tensor 0.0)))
          (for* (t 0 horizon)
            (let* ((ut (%ctrl-clamp (U-raw [t, :]) u-min u-max))
                   (ct (cost-fn cur ut t)))
              (setq tot (+ tot ct)
                    cur (step-fn cur ut))))
          (setq last-loss (tot 'item))
          (tot 'backward!)
          (optim-step! opt)))
      (let ((U-opt (no-grad (%ctrl-clamp (U-raw 'detach) u-min u-max))))
        (if (> horizon 1)
            (setq warm-u (tensor-cat (list (U-opt [1:, :]) (tensor-zeros (list 1 act-dim))) 0))
            (setq warm-u (tensor-zeros (list 1 act-dim))))
        (list (U-opt [0, :]) U-opt last-loss)))))

;; ==================== 4. ILQRPlanner (Iterative LQR with Riccati & Line Search) ====================

(define (%ctrl-mv M v)
  ((tensor-matmul M (v 'unsqueeze 1)) 'squeeze 1))

(define (%ctrl-dot a b)
  (tensor-sum (* a b)))

(define (%ctrl-basis dim idx val)
  (let loop ((i 0) (acc '()))
    (if (>= i dim)
        (tensor (reverse acc))
        (loop (+ i 1) (cons (if (= i idx) val 0.0) acc)))))

(define (%ctrl-fd-jacobian fn x u eps)
  "Central finite-difference Jacobians `(list A B)` of `fn(x, u)` w.r.t. `x` (`[S]`) and `u` (`[A]`)."
  (no-grad
    (let* ((s  (x 'numel))
           (a  (u 'numel))
           (A-cols '())
           (B-cols '()))
      (for* (i 0 s)
        (let* ((dx (%ctrl-basis s i eps))
               (fp (fn (+ x dx) u))
               (fm (fn (- x dx) u)))
          (setq A-cols (cons (/ (- fp fm) (* 2.0 eps)) A-cols))))
      (for* (j 0 a)
        (let* ((du (%ctrl-basis a j eps))
               (fp (fn x (+ u du)))
               (fm (fn x (- u du))))
          (setq B-cols (cons (/ (- fp fm) (* 2.0 eps)) B-cols))))
      (list (tensor-stack (reverse A-cols) 1)
            (tensor-stack (reverse B-cols) 1)))))

(define-class ILQRPlanner ()
  "Iterative LQR (iLQR) nonlinear trajectory optimizer with quadratic stage/terminal costs,
central finite-difference dynamics linearizations `(A_t, B_t)` (works on both PyTorch & MuJoCo!),
regularized Riccati backward pass, and backtracking line search."
  (fields step-fn state-dim act-dim horizon Q R Qf x-goal iters reg u-min u-max warm-u)

  (constructor (step-f s-dim a-dim . opts)
    (let* ((cfg (%ctrl-parse-opts opts
                  '((horizon . 20) (iters . 15) (reg . 1e-3)
                    (u-min . -5.0) (u-max . 5.0) (x-goal . #f)
                    (Q . #f) (R . #f) (Qf . #f)))))
      (setq step-fn   step-f
            state-dim s-dim
            act-dim   a-dim
            horizon   (dict-ref cfg 'horizon 20)
            iters     (dict-ref cfg 'iters 15)
            reg       (dict-ref cfg 'reg 1e-3)
            u-min     (dict-ref cfg 'u-min -5.0)
            u-max     (dict-ref cfg 'u-max 5.0)
            x-goal    (or (dict-ref cfg 'x-goal #f) (tensor-zeros (list s-dim)))
            Q         (or (dict-ref cfg 'Q #f) (tensor-eye s-dim))
            R         (or (dict-ref cfg 'R #f) (* (tensor-eye a-dim) 0.05))
            Qf        (or (dict-ref cfg 'Qf #f) (* (tensor-eye s-dim) 10.0))
            warm-u    (tensor-zeros (list horizon a-dim)))))

  (method (%rollout x0 U-seq)
    (no-grad
      (let ((xs (list x0))
            (cur x0)
            (cost 0.0))
        (for* (t 0 horizon)
          (let* ((ut (%ctrl-clamp (U-seq [t, :]) u-min u-max))
                 (dx (- cur x-goal))
                 (cx (+ (* 0.5 ((%ctrl-dot dx (%ctrl-mv Q dx)) 'item))
                        (* 0.5 ((%ctrl-dot ut (%ctrl-mv R ut)) 'item)))))
            (setq cost (+ cost cx)
                  cur  (step-fn cur ut)
                  xs   (cons cur xs))))
        (let ((dxf (- cur x-goal)))
          (setq cost (+ cost (* 0.5 ((%ctrl-dot dxf (%ctrl-mv Qf dxf)) 'item)))))
        (list (reverse xs) cost))))

  (method (plan x0)
    "Run iLQR from `x0` (`[S]`). Returns `(list u0 u-seq final-cost)`."
    (no-grad
      (let* ((U    (warm-u 'clone))
             (ro   (self '%rollout x0 U))
             (Xs   (car ro))
             (cost (cadr ro))
             (mu   reg))
        (for* (_iter 0 iters)
          ;; 1. Linearize dynamics along current trajectory
          (let ((As (make-vector horizon))
                (Bs (make-vector horizon)))
            (for* (t 0 horizon)
              (let ((ab (%ctrl-fd-jacobian step-fn (list-ref Xs t) (U [t, :]) 1e-4)))
                (vector-set! As t (car ab))
                (vector-set! Bs t (cadr ab))))
            ;; 2. Backward Riccati pass
            (let* ((xN (list-ref Xs horizon))
                   (Vx (%ctrl-mv Qf (- xN x-goal)))
                   (Vxx (Qf 'clone))
                   (ks (make-vector horizon))
                   (Ks (make-vector horizon))
                   (I-u (tensor-eye act-dim)))
              (let loop ((t (- horizon 1)))
                (when (>= t 0)
                  (let* ((xt  (list-ref Xs t))
                         (ut  (U [t, :]))
                         (At  (vector-ref As t))
                         (Bt  (vector-ref Bs t))
                         (lx  (%ctrl-mv Q (- xt x-goal)))
                         (lu  (%ctrl-mv R ut))
                         (Qx  (+ lx (%ctrl-mv (At 't) Vx)))
                         (Qu  (+ lu (%ctrl-mv (Bt 't) Vx)))
                         (Qxx (+ Q (tensor-matmul (At 't) (tensor-matmul Vxx At))))
                         (Quu (+ R (tensor-matmul (Bt 't) (tensor-matmul Vxx Bt)) (* I-u mu)))
                         (Qux (tensor-matmul (Bt 't) (tensor-matmul Vxx At)))
                         (Quu-inv (linalg-inv Quu))
                         (kt  (- (%ctrl-mv Quu-inv Qu)))
                         (Kt  (- (tensor-matmul Quu-inv Qux))))
                    (vector-set! ks t kt)
                    (vector-set! Ks t Kt)
                    (setq Vx  (+ Qx (%ctrl-mv (Kt 't) (%ctrl-mv Quu kt))
                                    (%ctrl-mv (Kt 't) Qu)
                                    (%ctrl-mv (Qux 't) kt))
                          Vxx (+ Qxx (tensor-matmul (Kt 't) (tensor-matmul Quu Kt))
                                     (tensor-matmul (Kt 't) Qux)
                                     (tensor-matmul (Qux 't) Kt)))
                    (setq Vxx (* 0.5 (+ Vxx (Vxx 't)))))
                  (loop (- t 1))))
              ;; 3. Forward pass with backtracking line search
              (let ls-loop ((alphas '(1.0 0.5 0.25 0.1 0.03)))
                (if (null? alphas)
                    (setq mu (min 1e4 (* mu 5.0)))
                    (let* ((a (car alphas))
                           (us-new '())
                           (cur x0)
                           (xs-new (list x0))
                           (c-new 0.0))
                      (for* (t 0 horizon)
                        (let* ((dx  (- cur (list-ref Xs t)))
                               (ut  (%ctrl-clamp (+ (U [t, :]) (* a (vector-ref ks t))
                                                    (%ctrl-mv (vector-ref Ks t) dx))
                                                 u-min u-max))
                               (eg  (- cur x-goal))
                               (st-c (+ (* 0.5 ((%ctrl-dot eg (%ctrl-mv Q eg)) 'item))
                                        (* 0.5 ((%ctrl-dot ut (%ctrl-mv R ut)) 'item)))))
                          (setq us-new (cons ut us-new)
                                c-new  (+ c-new st-c)
                                cur    (step-fn cur ut)
                                xs-new (cons cur xs-new))))
                      (let ((dxf (- cur x-goal)))
                        (setq c-new (+ c-new (* 0.5 ((%ctrl-dot dxf (%ctrl-mv Qf dxf)) 'item)))))
                      (if (< c-new cost)
                          (setq U (tensor-stack (reverse us-new) 0)
                                Xs (reverse xs-new)
                                cost c-new
                                mu (max 1e-6 (* mu 0.5)))
                          (ls-loop (cdr alphas)))))))))
        (if (> horizon 1)
            (setq warm-u (tensor-cat (list (U [1:, :]) (tensor-zeros (list 1 act-dim))) 0))
            (setq warm-u (tensor-zeros (list 1 act-dim))))
        (list (U [0, :]) U cost)))))
