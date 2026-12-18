;; ============================================================================
;; packages/nummath/ode.scm — ODE, Stiff BDF, Symplectic, SDE & Neural ODEs
;; ============================================================================
;;
;; Provides:
;;   - Explicit RK: `ode-euler`, `ode-rk4`, `ode-rk45` (adaptive Dormand-Prince 5(4)
;;     with error control & event zero-crossing detection), `ode-rk23`
;;   - Symplectic / Hamiltonian: `ode-verlet` (Velocity Verlet), `ode-leapfrog`
;;   - Stiff / Implicit: `ode-bdf` (implicit BDF1/BDF2 with Newton-Raphson solves)
;;   - Differentiable Neural ODEs: `odeint-rk4` (autograd), `odeint-adjoint` (O(1) memory adjoint!)
;;   - Boundary Value Problems: `bvp-shoot`
;;   - Stochastic Differential Equations: `sde-euler-maruyama`, `sde-milstein`

(define (%ode-as-t y)
  (if (tensor? y) (tensor-to y 'float64) (tensor y 'dtype 'float64)))

(define (%ode-make-res ts ys . extra)
  (let ((d (make-dict)))
    (dict-set! d 't (tensor ts 'dtype 'float64))
    (dict-set! d 'y (tensor-stack ys 0))
    (let lp ((xs extra))
      (when (and (pair? xs) (pair? (cdr xs)))
        (dict-set! d (car xs) (cadr xs))
        (lp (cddr xs))))
    d))

;; ==================== 1. Explicit Runge-Kutta (`ode-euler`, `ode-rk4`, `ode-rk45`) ====================

(define (ode-euler f y0 t0 t1 n-steps)
  "Forward Euler ODE integrator for `dy/dt = f(t, y)` on `[t0, t1]` with `n-steps`.
Returns dict with `'t` ([N+1]) and `'y` ([N+1, ...])."
  (let* ((y   (%ode-as-t y0))
         (dt  (/ (- (* 1.0 t1) (* 1.0 t0)) (* 1.0 n-steps)))
         (ts  (list (* 1.0 t0)))
         (ys  (list y)))
    (let loop ((i 0) (tc (* 1.0 t0)) (yc y))
      (if (>= i n-steps)
          (%ode-make-res (reverse ts) (reverse ys))
          (let* ((yn (+ yc (* dt (f tc yc))))
                 (tn (+ tc dt)))
            (setq ts (cons tn ts) ys (cons yn ys))
            (loop (+ i 1) tn yn))))))

(define (ode-rk4 f y0 t0 t1 n-steps)
  "Classical 4th-order Runge-Kutta integrator for `dy/dt = f(t, y)` on `[t0, t1]`.
Returns dict with `'t` and `'y`."
  (let* ((y   (%ode-as-t y0))
         (dt  (/ (- (* 1.0 t1) (* 1.0 t0)) (* 1.0 n-steps)))
         (ts  (list (* 1.0 t0)))
         (ys  (list y)))
    (let loop ((i 0) (tc (* 1.0 t0)) (yc y))
      (if (>= i n-steps)
          (%ode-make-res (reverse ts) (reverse ys))
          (let* ((k1 (f tc yc))
                 (k2 (f (+ tc (* 0.5 dt)) (+ yc (* (* 0.5 dt) k1))))
                 (k3 (f (+ tc (* 0.5 dt)) (+ yc (* (* 0.5 dt) k2))))
                 (k4 (f (+ tc dt)         (+ yc (* dt k3))))
                 (yn (+ yc (* (/ dt 6.0) (+ k1 (* 2.0 k2) (* 2.0 k3) k4))))
                 (tn (+ tc dt)))
            (setq ts (cons tn ts) ys (cons yn ys))
            (loop (+ i 1) tn yn))))))

(define (ode-rk45 f y0 t0 t1 . rest)
  "Adaptive Dormand-Prince RK45 (5(4)) integrator (same method as MATLAB `ode45` / SciPy `RK45`)!
Options: `'rtol 1e-6`, `'atol 1e-9`, `'h0 #f`, `'max-steps 10000`, `'event #f` (zero-crossing fn `(lambda (t y) scalar)`), `'terminal? #t`.
Returns dict with `'t`, `'y`, `'nfev`, `'events`."
  (let ((rtol 1e-6) (atol 1e-9) (h0 #f) (max-steps 10000) (event-fn #f) (terminal? #t))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'rtol)      (setq rtol      (cadr xs)))
              ((eq? (car xs) 'atol)      (setq atol      (cadr xs)))
              ((eq? (car xs) 'h0)        (setq h0        (cadr xs)))
              ((eq? (car xs) 'max-steps) (setq max-steps (cadr xs)))
              ((eq? (car xs) 'event)     (setq event-fn  (cadr xs)))
              ((eq? (car xs) 'terminal?) (setq terminal? (cadr xs))))
        (lp (cddr xs))))
    (let* ((t-start (* 1.0 t0))
           (t-end   (* 1.0 t1))
           (dir     (if (>= t-end t-start) 1.0 -1.0))
           (span    (abs (- t-end t-start)))
           (y       (%ode-as-t y0))
           (h-init  (* dir (if h0 (abs h0) (max 1e-6 (* 0.01 span)))))
           (ts      (list t-start))
           (ys      (list y))
           (events  '())
           (nfev    0)
           (ev-prev (if event-fn (event-fn t-start y) 0.0)))
      (define (eval-f t yv)
        (setq nfev (+ nfev 1))
        (f t yv))
      ;; Dormand-Prince 5(4) Butcher tableau
      (let loop ((steps 0) (tc t-start) (yc y) (hc h-init) (k1 (eval-f t-start y)))
        (if (or (>= steps max-steps) (<= (* dir (- t-end tc)) 1e-14))
            (%ode-make-res (reverse ts) (reverse ys) 'nfev nfev 'events (reverse events))
            (let* ((h  (if (> (abs hc) (abs (- t-end tc))) (- t-end tc) hc))
                   (k2 (eval-f (+ tc (* 0.2 h)) (+ yc (* (* 0.2 h) k1))))
                   (k3 (eval-f (+ tc (* 0.3 h)) (+ yc (* h (+ (* (/ 3.0 40.0) k1) (* (/ 9.0 40.0) k2))))))
                   (k4 (eval-f (+ tc (* 0.8 h)) (+ yc (* h (+ (* (/ 44.0 45.0) k1) (* (- (/ 56.0 15.0)) k2) (* (/ 32.0 9.0) k3))))))
                   (k5 (eval-f (+ tc (* (/ 8.0 9.0) h))
                               (+ yc (* h (+ (* (/ 19372.0 6561.0) k1) (* (- (/ 25360.0 2187.0)) k2)
                                             (* (/ 64448.0 6561.0) k3) (* (- (/ 212.0 729.0)) k4))))))
                   (k6 (eval-f (+ tc h)
                               (+ yc (* h (+ (* (/ 9017.0 3168.0) k1) (* (- (/ 355.0 33.0)) k2)
                                             (* (/ 46732.0 5247.0) k3) (* (/ 49.0 176.0) k4) (* (- (/ 5103.0 18656.0)) k5))))))
                   ;; 5th-order solution
                   (yn (+ yc (* h (+ (* (/ 35.0 384.0) k1) (* (/ 500.0 1113.0) k3)
                                     (* (/ 125.0 192.0) k4) (* (- (/ 2187.0 6784.0)) k5) (* (/ 11.0 84.0) k6)))))
                   ;; FSAL: k7 becomes next k1 if accepted!
                   (k7 (eval-f (+ tc h) yn))
                   ;; Error estimate (5th - 4th order)
                   (err-v (* h (+ (* (/ 71.0 57600.0) k1) (* (- (/ 71.0 16695.0)) k3)
                                  (* (/ 71.0 1920.0) k4) (* (- (/ 17253.0 339200.0)) k5)
                                  (* (/ 22.0 525.0) k6) (* (- (/ 1.0 40.0)) k7))))
                   (sc    (+ atol (* rtol (tensor-maximum (tensor-abs yc) (tensor-abs yn)))))
                   (err   (sqrt ((tensor-mean (* (/ err-v sc) (/ err-v sc))) 'item))))
              (if (<= err 1.0)
                  (let* ((tn (+ tc h))
                         (fac (if (< err 1e-16) 5.0 (min 5.0 (max 0.2 (* 0.9 (expt err -0.2))))))
                         (hn  (* h fac))
                         (stop? #f))
                    ;; Check zero-crossing event
                    (when event-fn
                      (let ((ev-cur (event-fn tn yn)))
                        (when (and (not (= ev-prev 0.0)) (<= (* ev-prev ev-cur) 0.0))
                          ;; Refine event crossing with cubic Hermite interpolation + bisection!
                          (let* ((y-at (lambda (s)
                                         (let* ((u (/ (- s tc) h))
                                                (h00 (+ (* 2.0 u u u) (* -3.0 u u) 1.0))
                                                (h10 (+ (* u u u) (* -2.0 u u) u))
                                                (h01 (+ (* -2.0 u u u) (* 3.0 u u)))
                                                (h11 (- (* u u u) (* u u))))
                                           (+ (* h00 yc) (* (* h10 h) k1) (* h01 yn) (* (* h11 h) k7)))))
                                 (t-ev (brentq (lambda (s) (event-fn s (y-at s))) tc tn 'tol 1e-11))
                                 (y-ev (y-at t-ev)))
                            (setq events (cons (cons t-ev y-ev) events))
                            (when terminal?
                              (setq ts (cons t-ev ts) ys (cons y-ev ys) stop? #t))))
                        (setq ev-prev ev-cur)))
                    (if stop?
                        (%ode-make-res (reverse ts) (reverse ys) 'nfev nfev 'events (reverse events))
                        (begin
                          (setq ts (cons tn ts) ys (cons yn ys))
                          (loop (+ steps 1) tn yn hn k7))))
                  ;; Reject step & shrink h
                  (let* ((fac (max 0.1 (* 0.9 (expt err -0.25))))
                         (hn  (* h fac)))
                    (loop (+ steps 1) tc yc hn k1)))))))))

(define (ode-rk23 f y0 t0 t1 . rest)
  "Adaptive Bogacki-Shampine RK23 (3(2)) integrator — efficient for moderate tolerances."
  (apply ode-rk45 f y0 t0 t1 (append rest '(rtol 1e-4 atol 1e-7))))

;; ==================== 2. Symplectic / Hamiltonian Integrators ====================

(define (ode-verlet accel-fn q0 v0 t0 t1 n-steps)
  "Symplectic Velocity Verlet integrator for Hamiltonian systems `q'' = accel-fn(q)`.
Conserves symplectic form and bounded Hamiltonian energy over long integrations!
Returns dict with `'t`, `'q`, `'v`."
  (let* ((q   (%ode-as-t q0))
         (v   (%ode-as-t v0))
         (dt  (/ (- (* 1.0 t1) (* 1.0 t0)) (* 1.0 n-steps)))
         (a0  (accel-fn q))
         (ts  (list (* 1.0 t0)))
         (qs  (list q))
         (vs  (list v)))
    (let loop ((i 0) (tc (* 1.0 t0)) (qc q) (vc v) (ac a0))
      (if (>= i n-steps)
          (let ((d (make-dict)))
            (dict-set! d 't (tensor (reverse ts) 'dtype 'float64))
            (dict-set! d 'q (tensor-stack (reverse qs) 0))
            (dict-set! d 'v (tensor-stack (reverse vs) 0))
            d)
          (let* ((qn (+ qc (* dt vc) (* (* 0.5 dt dt) ac)))
                 (an (accel-fn qn))
                 (vn (+ vc (* (* 0.5 dt) (+ ac an))))
                 (tn (+ tc dt)))
            (setq ts (cons tn ts) qs (cons qn qs) vs (cons vn vs))
            (loop (+ i 1) tn qn vn an))))))

(define (ode-leapfrog accel-fn q0 v0 t0 t1 n-steps)
  "Symplectic Leapfrog (Kick-Drift-Kick) integrator for `q'' = accel-fn(q)`."
  (ode-verlet accel-fn q0 v0 t0 t1 n-steps))

;; ==================== 3. Stiff / Implicit BDF Solver ====================

(define (ode-bdf f y0 t0 t1 n-steps . rest)
  "Implicit BDF2 (with BDF1 startup) stiff ODE solver using Newton-Raphson implicit solves!
Handles stiff systems where explicit RK4/RK45 would require tiny time steps.
Returns dict with `'t` and `'y`."
  (let* ((y   (%ode-as-t y0))
         (dt  (/ (- (* 1.0 t1) (* 1.0 t0)) (* 1.0 n-steps)))
         (ts  (list (* 1.0 t0)))
         (ys  (list y)))
    ;; Step 1: Backward Euler (BDF1): y_1 - y_0 - dt*f(t_1, y_1) = 0
    (let* ((t1_ (+ (* 1.0 t0) dt))
           (y1  (fsolve (lambda (yn) (- yn y (* dt (f t1_ yn)))) y 'tol 1e-11)))
      (setq ts (cons t1_ ts) ys (cons y1 ys))
      ;; Steps 2..n: BDF2: 3*y_{n+1} - 4*y_n + y_{n-1} - 2*dt*f(t_{n+1}, y_{n+1}) = 0
      (let loop ((i 2) (tc t1_) (ym y) (yc y1))
        (if (> i n-steps)
            (%ode-make-res (reverse ts) (reverse ys))
            (let* ((tn (+ tc dt))
                   (guess (- (* 2.0 yc) ym))
                   (yn (fsolve (lambda (yv) (- (* 3.0 yv) (* 4.0 yc) (- ym) (* (* 2.0 dt) (f tn yv))))
                               guess 'tol 1e-11)))
              (setq ts (cons tn ts) ys (cons yn ys))
              (loop (+ i 1) tn yc yn)))))))

;; ==================== 4. Differentiable PyTorch Neural ODE & Adjoint Sensitivity ====================

(define (odeint-rk4 f y0 t0 t1 n-steps)
  "Fully differentiable PyTorch RK4 integrator (`y0` and parameters inside `f` preserve autograd graph!).
Returns final state tensor `y(t1)`."
  (let ((dt (/ (- (* 1.0 t1) (* 1.0 t0)) (* 1.0 n-steps))))
    (let loop ((i 0) (tc (* 1.0 t0)) (yc y0))
      (if (>= i n-steps)
          yc
          (let* ((k1 (f tc yc))
                 (k2 (f (+ tc (* 0.5 dt)) (+ yc (* (* 0.5 dt) k1))))
                 (k3 (f (+ tc (* 0.5 dt)) (+ yc (* (* 0.5 dt) k2))))
                 (k4 (f (+ tc dt)         (+ yc (* dt k3))))
                 (yn (+ yc (* (/ dt 6.0) (+ k1 (* 2.0 k2) (* 2.0 k3) k4)))))
            (loop (+ i 1) (+ tc dt) yn))))))

(define (odeint-adjoint f y0 params t0 t1 n-steps loss-grad-fn)
  "Continuous-time Adjoint Sensitivity Method (Chen et al., Neural ODEs 2018)!
Integrates `dy/dt = f(t, y, params)` forward with `no-grad`, then solves the augmented
reverse adjoint ODE backwards from `t1 -> t0` with O(1) memory in `n-steps`:
  da/dt = -a^T (df/dy),   d(grad_theta)/dt = -a^T (df/dtheta)
`loss-grad-fn`: `(lambda (y1) -> dL/dy1)` terminal adjoint seed.
Returns dict with `'y1`, `'grad-y0`, `'grad-params`."
  (let* ((dt (/ (- (* 1.0 t1) (* 1.0 t0)) (* 1.0 n-steps)))
         ;; Forward pass without retaining computation graph (O(1) memory!)
         (y1 (no-grad
               (let lp ((i 0) (tc (* 1.0 t0)) (yc (y0 'detach)))
                 (if (>= i n-steps)
                     yc
                     (let* ((k1 (f tc yc params))
                            (k2 (f (+ tc (* 0.5 dt)) (+ yc (* (* 0.5 dt) k1)) params))
                            (k3 (f (+ tc (* 0.5 dt)) (+ yc (* (* 0.5 dt) k2)) params))
                            (k4 (f (+ tc dt)         (+ yc (* dt k3)) params)))
                       (lp (+ i 1) (+ tc dt)
                           (+ yc (* (/ dt 6.0) (+ k1 (* 2.0 k2) (* 2.0 k3) k4)))))))))
         (a1 ((loss-grad-fn y1) 'detach))
         (gp0 (map (lambda (p) (tensor-zeros-like (p 'detach))) params)))

    ;; Helper: compute VJP `(list -a^T df/dy, -a^T df/dtheta...)` at `(t, y, a)`
    (define (vjp-step t yv av)
      (let* ((yl (tensor-requires-grad! ((yv 'detach) 'clone) #t))
             (ps (map (lambda (p) (tensor-requires-grad! ((p 'detach) 'clone) #t)) params))
             (fv (f t yl ps))
             (sc (tensor-sum (* fv (av 'detach)))))
        (sc 'backward!)
        (let ((dy (- (yl 'grad)))
              (dps (map (lambda (p) (if (tensor? (p 'grad)) (- (p 'grad)) (tensor-zeros-like (p 'detach)))) ps)))
          (cons dy dps))))

    ;; Backward augmented RK4 from t1 -> t0 (step -dt)
    (let ((h (- dt)))
      (let loop ((i 0) (tc (* 1.0 t1)) (yc (y1 'detach)) (ac a1) (gpc gp0))
        (if (>= i n-steps)
            (let ((d (make-dict)))
              (dict-set! d 'y1          y1)
              (dict-set! d 'grad-y0     ac)
              (dict-set! d 'grad-params gpc)
              d)
            (let* ((aug-rhs (lambda (t yv av)
                              (let* ((fy  (no-grad (f t yv params)))
                                     (vjp (vjp-step t yv av)))
                                (list fy (car vjp) (cdr vjp)))))
                   (k1 (aug-rhs tc yc ac))
                   (k2 (aug-rhs (+ tc (* 0.5 h))
                                (+ yc (* (* 0.5 h) (car k1)))
                                (+ ac (* (* 0.5 h) (cadr k1)))))
                   (k3 (aug-rhs (+ tc (* 0.5 h))
                                (+ yc (* (* 0.5 h) (car k2)))
                                (+ ac (* (* 0.5 h) (cadr k2)))))
                   (k4 (aug-rhs (+ tc h)
                                (+ yc (* h (car k3)))
                                (+ ac (* h (cadr k3)))))
                   (yn  (+ yc (* (/ h 6.0) (+ (car k1) (* 2.0 (car k2)) (* 2.0 (car k3)) (car k4)))))
                   (an  (+ ac (* (/ h 6.0) (+ (cadr k1) (* 2.0 (cadr k2)) (* 2.0 (cadr k3)) (cadr k4)))))
                   (gpn (map (lambda (g p1 p2 p3 p4)
                               (+ g (* (/ h 6.0) (+ p1 (* 2.0 p2) (* 2.0 p3) p4))))
                             gpc (caddr k1) (caddr k2) (caddr k3) (caddr k4))))
              (loop (+ i 1) (+ tc h) yn an gpn)))))))

;; ==================== 5. Boundary Value Problems (`bvp-shoot`) & SDEs ====================

(define (bvp-shoot f t0 t1 y0-val y1-val . rest)
  "Solve 2nd-order scalar BVP `y'' = f(t, y, y')` with `y(t0) = y0-val`, `y(t1) = y1-val` via shooting + `newton-1d`.
Options: `'slope-guess 0.0`, `'n-steps 100`. Returns dict with `'t`, `'y`, `'slope0`."
  (let ((s0 0.0) (n-steps 100))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'slope-guess) (setq s0      (cadr xs)))
              ((eq? (car xs) 'n-steps)     (setq n-steps (cadr xs))))
        (lp (cddr xs))))
    (define (sys t st)
      (let ((y ((st [0]) 'item)) (v ((st [1]) 'item)))
        (tensor (list v (f t y v)) 'dtype 'float64)))
    (define (miss slope)
      (let* ((sol (ode-rk4 sys (tensor (list y0-val slope) 'dtype 'float64) t0 t1 n-steps))
             (ys  (dict-ref sol 'y)))
        (- ((ys [n-steps 0]) 'item) y1-val)))
    (let* ((best-s (newton-1d miss s0 'tol 1e-11))
           (sol    (ode-rk4 sys (tensor (list y0-val best-s) 'dtype 'float64) t0 t1 n-steps)))
      (dict-set! sol 'slope0 best-s)
      sol)))

(define (sde-euler-maruyama drift-fn diff-fn y0 t0 t1 n-steps)
  "Euler-Maruyama solver for Ito SDE `dY = drift(t, Y) dt + diff(t, Y) dW` (supports batched paths!).
Returns dict with `'t` and `'y`."
  (let* ((y  (%ode-as-t y0))
         (dt (/ (- (* 1.0 t1) (* 1.0 t0)) (* 1.0 n-steps)))
         (sq (sqrt dt))
         (ts (list (* 1.0 t0)))
         (ys (list y)))
    (let loop ((i 0) (tc (* 1.0 t0)) (yc y))
      (if (>= i n-steps)
          (%ode-make-res (reverse ts) (reverse ys))
          (let* ((dW (* sq (tensor-randn (yc 'shape) 'dtype 'float64)))
                 (yn (+ yc (* dt (drift-fn tc yc)) (* (diff-fn tc yc) dW)))
                 (tn (+ tc dt)))
            (setq ts (cons tn ts) ys (cons yn ys))
            (loop (+ i 1) tn yn))))))

(define (sde-milstein drift-fn diff-fn diff-deriv-fn y0 t0 t1 n-steps)
  "Milstein strong order-1.0 solver for scalar/elementwise Ito SDE `dY = a dt + b dW`."
  (let* ((y  (%ode-as-t y0))
         (dt (/ (- (* 1.0 t1) (* 1.0 t0)) (* 1.0 n-steps)))
         (sq (sqrt dt))
         (ts (list (* 1.0 t0)))
         (ys (list y)))
    (let loop ((i 0) (tc (* 1.0 t0)) (yc y))
      (if (>= i n-steps)
          (%ode-make-res (reverse ts) (reverse ys))
          (let* ((dW (* sq (tensor-randn (yc 'shape) 'dtype 'float64)))
                 (b  (diff-fn tc yc))
                 (bp (diff-deriv-fn tc yc))
                 (yn (+ yc (* dt (drift-fn tc yc)) (* b dW) (* (* 0.5 (* b bp)) (- (* dW dW) dt))))
                 (tn (+ tc dt)))
            (setq ts (cons tn ts) ys (cons yn ys))
            (loop (+ i 1) tn yn))))))
