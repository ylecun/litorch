;; ============================================================================
;; packages/fixedpoint/solvers.scm — Forward Fixed-Point & Matrix-Free Adjoint Solvers
;; ============================================================================
;;
;; Forward fixed-point / equilibrium solvers (run under `no-grad`, O(1) memory):
;;   - `fp-solve-picard`    : Damped Picard iteration z_{k+1} = (1-b) z_k + b f(z_k)
;;   - `fp-solve-anderson`  : Batched Anderson Acceleration (Type-II, Walker & Ni 2011)
;;   - `fp-solve-broyden`   : Limited-memory Broyden quasi-Newton root finder on f(z) - z = 0
;;   - `fp-solve-ode`       : Continuous-time equilibrium integrator for dz/dt = F(z) (Euler/Heun/RK4)
;;   - `fp-solve`           : Unified dispatcher ('picard | 'anderson | 'broyden | 'ode)
;;
;; Matrix-free linear adjoint solvers for the Almeida-Pineda-LeCun equation:
;;   (I - J_f^T) lam = v    <==>    lam = J_f^T lam + v
;; using ONLY reverse-mode VJP calls `u -> J_f^T u`:
;;   - `fp-adjoint-rbp`      : Classic Almeida-Pineda Recurrent Backpropagation / Neumann series
;;   - `fp-adjoint-anderson` : Anderson-accelerated adjoint fixed-point solver
;;   - `fp-adjoint-gmres`    : Matrix-free GMRES (Arnoldi Krylov) for arbitrary non-symmetric (I - J_f^T)
;;   - `fp-adjoint-bicgstab` : Matrix-free BiCGSTAB for non-symmetric (I - J_f^T)
;;   - `fp-adjoint-exact`    : Exact dense Jacobian build + `linalg-solve` (for small/medium dims & grad checks)
;;   - `fp-adjoint-jfb`      : Jacobian-Free Backprop (Fung et al. 2022: lam = v)
;;   - `fp-solve-adjoint`    : Unified dispatcher ('rbp | 'neumann | 'anderson | 'gmres | 'bicgstab | 'exact | 'jfb)

;; ---- Shape & Batch Reduction Helpers ----

(define (%fp-flatten t)
  "Flatten `[B, ...]` -> `[B, D]` (or 1D `[D]` -> `[1, D]`)."
  (let ((nd (t 'ndim)))
    (cond
      ((<= nd 1) (t 'reshape (list 1 -1)))
      ((= nd 2)  t)
      (else      (t 'reshape (list (t 'size 0) -1))))))

(define (%fp-inf-norm t)
  "Scalar max-abs norm ||t||_inf."
  (((t 'abs) 'max) 'item))

(define (%fp-rel-residual diff ref)
  "Relative RMS residual ||diff||_2 / (||ref||_2 + 1e-6)."
  (let* ((dn ((((diff 'mul diff) 'sum) 'sqrt) 'item))
         (rn ((((ref  'mul ref)  'sum) 'sqrt) 'item)))
    (/ dn (+ rn 1e-6))))

(define (%fp-batch-dot a b)
  "Per-batch inner product `[B, ...], [B, ...]` -> `[B, 1]`."
  (let ((af (%fp-flatten a))
        (bf (%fp-flatten b)))
    ((af 'mul bf) 'sum 1 #t)))

(define (%fp-broadcast-b1 s target)
  "Broadcast `[B, 1]` scalar tensor `s` to match `target`'s shape `[B, ...]`."
  (let ((nd (target 'ndim)))
    (cond
      ((<= nd 1) (s 'reshape '(-1)))
      ((= nd 2)  s)
      (else
       (let ((sh (cons (s 'size 0)
                       (let loop ((k (- nd 1)) (acc '()))
                         (if (<= k 0) acc (loop (- k 1) (cons 1 acc)))))))
         (s 'reshape sh))))))

;; ============================================================================
;; 1. Forward Fixed-Point & Equilibrium Solvers
;; ============================================================================

(define (fp-solve-picard f z0 . opts)
  "Damped Picard fixed-point iteration: `z_{k+1} = (1 - damping)*z_k + damping*f(z_k)`."
  (let* ((cfg    (%nn-parse-opts opts '((max-iter . 80) (tol . 1e-5) (damping . 1.0)
                                        (return-trajectory . #f))))
         (max-it (dict-ref cfg 'max-iter 80))
         (tol    (dict-ref cfg 'tol 1e-5))
         (damp   (* 1.0 (dict-ref cfg 'damping 1.0)))
         (rtraj? (dict-ref cfg 'return-trajectory #f)))
    (no-grad
      (let loop ((k 0) (z (z0 'detach)) (res 1e9) (traj (if rtraj? (list (z0 'detach)) '())))
        (if (>= k max-it)
            (let ((d (make-dict)))
              (dict-set! d 'z z) (dict-set! d 'residual res)
              (dict-set! d 'iters k) (dict-set! d 'converged? (<= res tol))
              (when rtraj? (dict-set! d 'trajectory (reverse traj)))
              d)
            (let* ((fz   (f z))
                   (diff (fz 'sub z))
                   (r    (%fp-rel-residual diff fz))
                   (zn   (if (= damp 1.0) fz (z 'add (diff 'mul damp))))
                   (nt   (if rtraj? (cons zn traj) traj)))
              (if (<= r tol)
                  (let ((d (make-dict)))
                    (dict-set! d 'z zn) (dict-set! d 'residual r)
                    (dict-set! d 'iters (+ k 1)) (dict-set! d 'converged? #t)
                    (when rtraj? (dict-set! d 'trajectory (reverse nt)))
                    d)
                  (loop (+ k 1) zn r nt))))))))

(define (fp-solve-anderson f z0 . opts)
  "Batched Anderson Acceleration (Type-II, Walker & Ni 2011; Bai et al. 2019 DEQ solver).
Maintains a sliding window of the last `m` iterates and residuals, solving a tiny
`(m+1) x (m+1)` constrained least-squares system per batch element via `linalg-solve`."
  (let* ((cfg    (%nn-parse-opts opts '((max-iter . 50) (tol . 1e-5) (m . 5)
                                        (beta . 1.0) (lam . 1e-4) (return-trajectory . #f))))
         (max-it (dict-ref cfg 'max-iter 50))
         (tol    (dict-ref cfg 'tol 1e-5))
         (m-max  (max 2 (dict-ref cfg 'm 5)))
         (beta   (* 1.0 (dict-ref cfg 'beta 1.0)))
         (lam    (* 1.0 (dict-ref cfg 'lam 1e-4)))
         (rtraj? (dict-ref cfg 'return-trajectory #f))
         (orig-sh (z0 'shape))
         (dev    (z0 'device))
         (dt     (z0 'dtype)))
    (no-grad
      (let* ((x0   (%fp-flatten (z0 'detach)))
             (b    (x0 'size 0))
             (d    (x0 'size 1))
             (fx0  (%fp-flatten (f (x0 'reshape orig-sh))))
             (g0   (fx0 'sub x0))
             (r0   (%fp-rel-residual g0 fx0))
             (traj (if rtraj? (list (z0 'detach)) '())))
        (if (<= r0 tol)
            (let ((out (make-dict)))
              (dict-set! out 'z (fx0 'reshape orig-sh)) (dict-set! out 'residual r0)
              (dict-set! out 'iters 1) (dict-set! out 'converged? #t)
              (when rtraj? (dict-set! out 'trajectory (reverse (cons (fx0 'reshape orig-sh) traj))))
              out)
            (let ((x1 (x0 'add (g0 'mul beta))))
              (let loop ((k 1)
                         (xs (list x1 x0))        ; newest first
                         (fs (list))
                         (gs (list g0))
                         (cur-x x1)
                         (last-r r0)
                         (tr (if rtraj? (cons (x1 'reshape orig-sh) traj) traj)))
                (let* ((fx  (%fp-flatten (f (cur-x 'reshape orig-sh))))
                       (gx  (fx 'sub cur-x))
                       (r   (%fp-rel-residual gx fx))
                       (fs1 (cons fx (if (= k 1) (list fx0) fs)))
                       (gs1 (cons gx gs)))
                  (if (or (<= r tol) (>= (+ k 1) max-it))
                      (let ((out (make-dict))
                            (zf  (fx 'reshape orig-sh)))
                        (dict-set! out 'z zf) (dict-set! out 'residual r)
                        (dict-set! out 'iters (+ k 1)) (dict-set! out 'converged? (<= r tol))
                        (when rtraj? (dict-set! out 'trajectory (reverse (cons zf tr))))
                        out)
                      ;; Trim history to `m-max` most recent entries
                      (let* ((take-n (lambda (lst n)
                                       (let lp ((ys lst) (i 0) (acc '()))
                                         (if (or (null? ys) (>= i n))
                                             (reverse acc)
                                             (lp (cdr ys) (+ i 1) (cons (car ys) acc))))))
                             (xs-h (take-n xs  m-max))
                             (fs-h (take-n fs1 m-max))
                             (gs-h (take-n gs1 m-max))
                             (mk   (length gs-h))
                             ;; Stack X, F, G: [B, mk, D]
                             (Xmat (tensor-stack xs-h 1))
                             (Fmat (tensor-stack fs-h 1))
                             (Gmat (tensor-stack gs-h 1))
                             ;; Normal equations for min ||G^T alpha||^2 + lam ||alpha||^2 s.t. sum(alpha)=1
                             ;; Augmented matrix H: [B, mk+1, mk+1]
                             ;;   [ G G^T + lam*I   1 ] [ alpha ] = [ 0 ]
                             ;;   [      1^T        0 ] [  mu   ]   [ 1 ]
                             (GGT  (Gmat 'matmul (Gmat 'transpose 1 2))) ; [B, mk, mk]
                             (eye  ((tensor-eye mk 'device dev 'dtype dt) 'unsqueeze 0))
                             ;; Scale-invariant Tikhonov ridge so regularization never swamps small residuals!
                             (g-sc (((((Gmat 'mul Gmat) 'sum 2) 'mean 1) 'reshape (list b 1 1)) 'mul lam))
                             (topL (GGT 'add (eye 'mul (g-sc 'add 1e-12))))
                             (ones (tensor-ones (list b mk 1) 'device dev 'dtype dt))
                             (top  (tensor-cat (list topL ones) 2)) ; [B, mk, mk+1]
                             (bot  (tensor-cat (list (tensor-ones  (list b 1 mk) 'device dev 'dtype dt)
                                                     (tensor-zeros (list b 1 1)  'device dev 'dtype dt)) 2))
                             (H    (tensor-cat (list top bot) 1))   ; [B, mk+1, mk+1]
                             (rhs  (tensor-cat (list (tensor-zeros (list b mk 1) 'device dev 'dtype dt)
                                                     (tensor-ones  (list b 1  1) 'device dev 'dtype dt)) 1))
                             (sol  (try (linalg-solve H rhs)
                                        (catch _ #f)))
                             (xnext
                               (if sol
                                   (let* ((alpha  ((sol 'narrow 1 0 mk) 'transpose 1 2)) ; [B, 1, mk]
                                          (x-mix  ((alpha 'matmul Xmat) 'squeeze 1))     ; [B, D]
                                          (f-mix  ((alpha 'matmul Fmat) 'squeeze 1)))    ; [B, D]
                                     (if (= beta 1.0)
                                         f-mix
                                         ((x-mix 'mul (- 1.0 beta)) 'add (f-mix 'mul beta))))
                                   ;; Fallback damped Picard step if Gram matrix is singular
                                   (cur-x 'add (gx 'mul beta)))))
                        (loop (+ k 1)
                              (cons xnext xs-h)
                              fs-h
                              gs-h
                              xnext
                              r
                              (if rtraj? (cons (xnext 'reshape orig-sh) tr) tr))))))))))))

(define (fp-solve-broyden f z0 . opts)
  "Limited-memory Broyden's method (good Broyden, Bai et al. 2019) solving `g(z) = f(z) - z = 0`.
Uses Sherman-Morrison low-rank updates to maintain `B_k ≈ J_g^{-1}` without forming dense matrices."
  (let* ((cfg    (%nn-parse-opts opts '((max-iter . 40) (tol . 1e-5) (damping . 1.0)
                                        (return-trajectory . #f))))
         (max-it (dict-ref cfg 'max-iter 40))
         (tol    (dict-ref cfg 'tol 1e-5))
         (damp   (* 1.0 (dict-ref cfg 'damping 1.0)))
         (rtraj? (dict-ref cfg 'return-trajectory #f))
         (orig-sh (z0 'shape)))
    (no-grad
      (let* ((x0   (%fp-flatten (z0 'detach)))
             (fx0  (%fp-flatten (f (x0 'reshape orig-sh))))
             (g0   (fx0 'sub x0))
             (r0   (%fp-rel-residual g0 fx0))
             (traj (if rtraj? (list (z0 'detach)) '())))
        ;; Apply B_k * v where B_k = -I + sum_i u_i (w_i^T v)
        (define (apply-B us ws v)
          (let loop ((ul us) (wl ws) (acc (v 'mul -1.0)))
            (if (null? ul)
                acc
                (let ((coef (%fp-batch-dot (car wl) v))) ; [B, 1]
                  (loop (cdr ul) (cdr wl) (acc 'add ((car ul) 'mul coef)))))))
        (if (<= r0 tol)
            (let ((out (make-dict)))
              (dict-set! out 'z (fx0 'reshape orig-sh)) (dict-set! out 'residual r0)
              (dict-set! out 'iters 1) (dict-set! out 'converged? #t)
              (when rtraj? (dict-set! out 'trajectory (reverse (cons (fx0 'reshape orig-sh) traj))))
              out)
            (let loop ((k 0) (x x0) (g g0) (us '()) (ws '()) (last-r r0) (tr traj))
              (if (>= k max-it)
                  (let ((out (make-dict))
                        (zf  (x 'reshape orig-sh)))
                    (dict-set! out 'z zf) (dict-set! out 'residual last-r)
                    (dict-set! out 'iters k) (dict-set! out 'converged? (<= last-r tol))
                    (when rtraj? (dict-set! out 'trajectory (reverse tr)))
                    out)
                  ;; Step: dx = -damp * B_k * g_k  (Note: when B_0 = -I, dx = +damp * g_k = damp*(f(x)-x))
                  (let* ((dx   ((apply-B us ws g) 'mul (- damp)))
                         (xn   (x 'add dx))
                         (fxn  (%fp-flatten (f (xn 'reshape orig-sh))))
                         (gn   (fxn 'sub xn))
                         (rn   (%fp-rel-residual gn fxn))
                         (ntr  (if rtraj? (cons (xn 'reshape orig-sh) tr) tr)))
                    (if (<= rn tol)
                        (let ((out (make-dict))
                              (zf  (xn 'reshape orig-sh)))
                          (dict-set! out 'z zf) (dict-set! out 'residual rn)
                          (dict-set! out 'iters (+ k 1)) (dict-set! out 'converged? #t)
                          (when rtraj? (dict-set! out 'trajectory (reverse ntr)))
                          out)
                        ;; Broyden low-rank update:
                        ;;   dg = g_{k+1} - g_k
                        ;;   u_k = (dx - B_k dg) / (dx^T B_k dg)
                        ;;   w_k = B_k^T dx   (or simplified good-Broyden w_k = dg / ||dg||^2 -> Broyden-II!)
                        ;; Use Bad Broyden / Broyden Type-II: B_{k+1} = B_k + ((dx - B_k dg) / ||dg||^2) dg^T
                        ;; (clean, numerically stable, requires NO B_k^T transpose!)
                        (let* ((dg    (gn 'sub g))
                               (Bdg   (apply-B us ws dg))
                               (dg2   ((%fp-batch-dot dg dg) 'clamp 1e-10 1e12))
                               (uk    ((dx 'sub Bdg) 'div dg2))
                               (wk    dg)
                               ;; Keep at most 20 rank-1 factors
                               (us1   (let ((l (append us (list uk)))) (if (> (length l) 20) (cdr l) l)))
                               (ws1   (let ((l (append ws (list wk)))) (if (> (length l) 20) (cdr l) l))))
                          (loop (+ k 1) xn gn us1 ws1 rn ntr)))))))))))

(define (fp-solve-ode F z0 . opts)
  "Integrate continuous-time dynamical system `dz/dt = F(z)` to equilibrium `F(z*) = 0`.
Supports `'method 'euler | 'heun | 'rk4` (default `'rk4`), stopping when `||F(z)||_inf <= tol`."
  (let* ((cfg    (%nn-parse-opts opts '((max-iter . 100) (dt . 0.1) (tol . 1e-5)
                                        (method . rk4) (return-trajectory . #f))))
         (max-it (dict-ref cfg 'max-iter 100))
         (dt     (* 1.0 (dict-ref cfg 'dt 0.1)))
         (meth   (dict-ref cfg 'method 'rk4))
         (tol    (dict-ref cfg 'tol 1e-5))
         (rtraj? (dict-ref cfg 'return-trajectory #f)))
    (no-grad
      (let loop ((k 0) (z (z0 'detach)) (res 1e9) (traj (if rtraj? (list (z0 'detach)) '())))
        (let* ((k1 (F z))
               (r  (%fp-rel-residual k1 (z 'add k1))))
          (if (or (<= r tol) (>= k max-it))
              (let ((d (make-dict)))
                (dict-set! d 'z z) (dict-set! d 'residual r)
                (dict-set! d 'iters k) (dict-set! d 'converged? (<= r tol))
                (when rtraj? (dict-set! d 'trajectory (reverse traj)))
                d)
              (let ((zn
                      (cond
                        ((eq? meth 'euler)
                         (z 'add (k1 'mul dt)))
                        ((eq? meth 'heun)
                         (let* ((zp (z 'add (k1 'mul dt)))
                                (k2 (F zp)))
                           (z 'add ((k1 'add k2) 'mul (* 0.5 dt)))))
                        (else ; rk4
                         (let* ((k2 (F (z 'add (k1 'mul (* 0.5 dt)))))
                                (k3 (F (z 'add (k2 'mul (* 0.5 dt)))))
                                (k4 (F (z 'add (k3 'mul dt))))
                                (inc (((k1 'add (k2 'mul 2.0)) 'add (k3 'mul 2.0)) 'add k4)))
                           (z 'add (inc 'mul (/ dt 6.0))))))))
                (loop (+ k 1) zn r (if rtraj? (cons zn traj) traj)))))))))

(define (fp-solve f z0 . opts)
  "Unified forward fixed-point solver dispatcher (`'solver 'anderson | 'picard | 'broyden | 'ode`)."
  (let* ((cfg    (%nn-parse-opts opts '((solver . anderson) (max-iter . 60) (tol . 1e-5)
                                        (damping . 1.0) (m . 5) (beta . 1.0) (lam . 1e-4)
                                        (dt . 0.1) (method . rk4) (return-trajectory . #f))))
         (solver (dict-ref cfg 'solver 'anderson)))
    (cond
      ((eq? solver 'picard)
       (fp-solve-picard f z0
         'max-iter (dict-ref cfg 'max-iter 60) 'tol (dict-ref cfg 'tol 1e-5)
         'damping (dict-ref cfg 'damping 1.0) 'return-trajectory (dict-ref cfg 'return-trajectory #f)))
      ((eq? solver 'broyden)
       (fp-solve-broyden f z0
         'max-iter (dict-ref cfg 'max-iter 60) 'tol (dict-ref cfg 'tol 1e-5)
         'damping (dict-ref cfg 'damping 1.0) 'return-trajectory (dict-ref cfg 'return-trajectory #f)))
      ((eq? solver 'ode)
       ;; For `'ode` when called with discrete map `f`, drift is `F(z) = f(z) - z`
       (fp-solve-ode (lambda (z) ((f z) 'sub z)) z0
         'max-iter (dict-ref cfg 'max-iter 60) 'tol (dict-ref cfg 'tol 1e-5)
         'dt (dict-ref cfg 'dt 0.1) 'method (dict-ref cfg 'method 'rk4)
         'return-trajectory (dict-ref cfg 'return-trajectory #f)))
      (else ; 'anderson
       (fp-solve-anderson f z0
         'max-iter (dict-ref cfg 'max-iter 60) 'tol (dict-ref cfg 'tol 1e-5)
         'm (dict-ref cfg 'm 5) 'beta (dict-ref cfg 'beta 1.0) 'lam (dict-ref cfg 'lam 1e-4)
         'return-trajectory (dict-ref cfg 'return-trajectory #f))))))

;; ============================================================================
;; 2. Matrix-Free Adjoint Linear Solvers for `(I - J_f^T) lam = v`
;; ============================================================================

(define (fp-adjoint-jfb vjp-fn v . opts)
  "Jacobian-Free Backprop (Fung et al. 2022): 0-iteration identity approximation `lam = v`."
  (let ((d (make-dict)))
    (dict-set! d 'lam (v 'detach))
    (dict-set! d 'residual 0.0)
    (dict-set! d 'iters 0)
    d))

(define (fp-adjoint-rbp vjp-fn v . opts)
  "Classic Almeida (1987) / Pineda (1987) Recurrent Backpropagation (Neumann series):
iterates the linear adjoint dynamics `lam_{k+1} = (1-damp)*lam_k + damp*(J_f^T lam_k + v)`."
  (let* ((cfg    (%nn-parse-opts opts '((max-iter . 50) (tol . 1e-5) (damping . 1.0))))
         (max-it (dict-ref cfg 'max-iter 50))
         (tol    (dict-ref cfg 'tol 1e-5))
         (damp   (* 1.0 (dict-ref cfg 'damping 1.0)))
         (vd     (v 'detach)))
    (let loop ((k 0) (lam vd) (res 1e9))
      (if (>= k max-it)
          (let ((d (make-dict)))
            (dict-set! d 'lam lam) (dict-set! d 'residual res) (dict-set! d 'iters k) d)
          (let* ((jtl  (vjp-fn lam))
                 (rhs  (jtl 'add vd))
                 (diff (rhs 'sub lam))
                 (r    (%fp-rel-residual diff vd))
                 (ln   (if (= damp 1.0) rhs (lam 'add (diff 'mul damp)))))
            (if (<= r tol)
                (let ((d (make-dict)))
                  (dict-set! d 'lam ln) (dict-set! d 'residual r) (dict-set! d 'iters (+ k 1)) d)
                (loop (+ k 1) ln r)))))))

(define (fp-adjoint-anderson vjp-fn v . opts)
  "Anderson-accelerated solver for the adjoint fixed-point equation `lam = J_f^T lam + v`."
  (let* ((cfg    (%nn-parse-opts opts '((max-iter . 40) (tol . 1e-5) (m . 5) (beta . 1.0) (lam . 1e-4))))
         (vd     (v 'detach))
         ;; Wrap vjp-fn so `fp-solve-anderson` works inside its `no-grad` while `vjp-fn` enables grad!
         (step   (lambda (u) ((enable-grad (vjp-fn u)) 'add vd)))
         (res    (fp-solve-anderson step vd
                   'max-iter (dict-ref cfg 'max-iter 40)
                   'tol      (dict-ref cfg 'tol 1e-5)
                   'm        (dict-ref cfg 'm 5)
                   'beta     (dict-ref cfg 'beta 1.0)
                   'lam      (dict-ref cfg 'lam 1e-4)))
         (d      (make-dict)))
    (dict-set! d 'lam      (dict-ref res 'z))
    (dict-set! d 'residual (dict-ref res 'residual))
    (dict-set! d 'iters    (dict-ref res 'iters))
    d))

(define (fp-adjoint-bicgstab vjp-fn v . opts)
  "Matrix-free BiCGSTAB solving `(I - J_f^T) lam = v` for arbitrary non-symmetric `J_f`."
  (let* ((cfg    (%nn-parse-opts opts '((max-iter . 40) (tol . 1e-5))))
         (max-it (dict-ref cfg 'max-iter 40))
         (tol    (dict-ref cfg 'tol 1e-5))
         (orig-sh (v 'shape))
         (b      (%fp-flatten (v 'detach)))
         (dev    (b 'device))
         (dt     (b 'dtype))
         (bnorm  (max 1e-8 ((((b 'mul b) 'sum) 'sqrt) 'item)))
         (matvec (lambda (u-flat)
                   (let ((jtu (%fp-flatten (enable-grad (vjp-fn (u-flat 'reshape orig-sh))))))
                     (u-flat 'sub jtu)))))
    (let* ((x0   (tensor-zeros (b 'shape) 'device dev 'dtype dt))
           (r0   b)
           (rhat r0)
           (bsz  (b 'size 0))
           (ones (tensor-ones (list bsz 1) 'device dev 'dtype dt))
           (p0   (tensor-zeros (b 'shape) 'device dev 'dtype dt))
           (v0   (tensor-zeros (b 'shape) 'device dev 'dtype dt)))
      (let loop ((k 0) (x x0) (r r0) (rho ones) (alpha ones) (omega ones) (p p0) (vv v0))
        (let ((rnorm (/ ((((r 'mul r) 'sum) 'sqrt) 'item) bnorm)))
          (if (or (<= rnorm tol) (>= k max-it))
              (let ((d (make-dict)))
                (dict-set! d 'lam (x 'reshape orig-sh))
                (dict-set! d 'residual rnorm)
                (dict-set! d 'iters k)
                d)
              (let* ((rho-n  (%fp-batch-dot rhat r))
                     (safe-r (let ((s (rho 'abs))) (if (< ((s 'min) 'item) 1e-12) (rho 'add 1e-12) rho)))
                     (safe-w (let ((s (omega 'abs))) (if (< ((s 'min) 'item) 1e-12) (omega 'add 1e-12) omega)))
                     (beta   ((rho-n 'div safe-r) 'mul (alpha 'div safe-w)))
                     (p-n    (r 'add (beta 'mul (p 'sub (omega 'mul vv)))))
                     (v-n    (matvec p-n))
                     (rv     (%fp-batch-dot rhat v-n))
                     (safe-rv (let ((s (rv 'abs))) (if (< ((s 'min) 'item) 1e-12) (rv 'add 1e-12) rv)))
                     (alpha-n (rho-n 'div safe-rv))
                     (h      (x 'add (alpha-n 'mul p-n)))
                     (s-vec  (r 'sub (alpha-n 'mul v-n)))
                     (snorm  (/ ((((s-vec 'mul s-vec) 'sum) 'sqrt) 'item) bnorm)))
                (if (<= snorm tol)
                    (let ((d (make-dict)))
                      (dict-set! d 'lam (h 'reshape orig-sh))
                      (dict-set! d 'residual snorm)
                      (dict-set! d 'iters (+ k 1))
                      d)
                    (let* ((t-vec  (matvec s-vec))
                           (tt     ((%fp-batch-dot t-vec t-vec) 'clamp 1e-12 1e12))
                           (om-n   ((%fp-batch-dot t-vec s-vec) 'div tt))
                           (x-n    (h 'add (om-n 'mul s-vec)))
                           (r-n    (s-vec 'sub (om-n 'mul t-vec))))
                      (loop (+ k 1) x-n r-n rho-n alpha-n om-n p-n v-n))))))))))

(define (fp-adjoint-gmres vjp-fn v . opts)
  "Matrix-free GMRES (Arnoldi Krylov subspace) solving `(I - J_f^T) lam = v`.
Monotonically minimizes `||(I - J_f^T) lam - v||_2` for ANY non-symmetric Jacobian `J_f`
(even when `rho(J_f) >= 1` or eigenvalues are complex where RBP/Neumann diverges!)."
  (let* ((cfg    (%nn-parse-opts opts '((max-iter . 30) (tol . 1e-5))))
         (max-it (dict-ref cfg 'max-iter 30))
         (tol    (dict-ref cfg 'tol 1e-5))
         (orig-sh (v 'shape))
         (b      (%fp-flatten (v 'detach))) ; [B, D]
         (bsz    (b 'size 0))
         (d      (b 'size 1))
         (m-cap  (min max-it d))
         (dev    (b 'device))
         (dt     (b 'dtype))
         (matvec (lambda (u-flat)
                   (let ((jtu (%fp-flatten (enable-grad (vjp-fn (u-flat 'reshape orig-sh))))))
                     (u-flat 'sub jtu))))
         (beta0  (((%fp-batch-dot b b) 'clamp 1e-16 1e20) 'sqrt)) ; [B, 1]
         (b-tot  (max 1e-8 ((((b 'mul b) 'sum) 'sqrt) 'item))))
    ;; Solve per-batch Krylov subspace in parallel across batch B!
    ;; Q_list stores orthonormal basis vectors q_0..q_k, each [B, D].
    ;; H_cols stores columns of upper Hessenberg H_k, each [B, k+2].
    (let* ((q0 (b 'div beta0)))
      (let loop ((k 0) (qs (list q0)) (h-cols '()))
        (if (>= k m-cap)
            ;; Solve least squares min || H y - beta0 e_1 || via normal equations H^T H y = H^T (beta0 e_1)
            (let* ((m-act (length h-cols))
                   (Qmat  (tensor-stack (let lp ((xs (reverse qs)) (i 0) (acc '()))
                                          (if (>= i m-act) (reverse acc) (lp (cdr xs) (+ i 1) (cons (car xs) acc))))
                                        2)) ; [B, D, m]
                   ;; Pad each column of H to length m+1
                   (Hpad  (tensor-stack
                            (map (lambda (col)
                                   (let ((len (col 'size 1)))
                                     (if (< len (+ m-act 1))
                                         (tensor-cat (list col (tensor-zeros (list bsz (- (+ m-act 1) len)) 'device dev 'dtype dt)) 1)
                                         col)))
                                 (reverse h-cols))
                            2)) ; [B, m+1, m]
                   (e1    (tensor-cat (list beta0 (tensor-zeros (list bsz m-act) 'device dev 'dtype dt)) 1)) ; [B, m+1]
                   (HT    (Hpad 'transpose 1 2)) ; [B, m, m+1]
                   (HTH   ((HT 'matmul Hpad) 'add (((tensor-eye m-act 'device dev 'dtype dt) 'unsqueeze 0) 'mul 1e-10)))
                   (HTrhs (HT 'matmul (e1 'unsqueeze 2))) ; [B, m, 1]
                   (y     (linalg-solve HTH HTrhs))       ; [B, m, 1]
                   (x     ((Qmat 'matmul y) 'squeeze 2))  ; [B, D]
                   (res-v ((matvec x) 'sub b))
                   (rn    (/ ((((res-v 'mul res-v) 'sum) 'sqrt) 'item) b-tot))
                   (out   (make-dict)))
              (dict-set! out 'lam (x 'reshape orig-sh))
              (dict-set! out 'residual rn)
              (dict-set! out 'iters m-act)
              out)
            ;; Arnoldi step k
            (let* ((qk    (car qs))
                   (w0    (matvec qk))
                   (qrev  (reverse qs)) ; q_0 .. q_k
                   ;; Modified Gram-Schmidt orthogonalization against q_0 .. q_k
                   (mgs   (let lp ((ql qrev) (w w0) (hs '()))
                            (if (null? ql)
                                (cons w (reverse hs))
                                (let* ((qi (car ql))
                                       (hi (%fp-batch-dot qi w)) ; [B, 1]
                                       (wn (w 'sub (hi 'mul qi))))
                                  (lp (cdr ql) wn (cons hi hs))))))
                   (w1    (car mgs))
                   (hs    (cdr mgs))
                   (hnrm  (((%fp-batch-dot w1 w1) 'clamp 1e-16 1e20) 'sqrt)) ; [B, 1]
                   (col-k (tensor-cat (append hs (list hnrm)) 1)) ; [B, k+2]
                   (qnext (w1 'div hnrm))
                   (hnew  (cons col-k h-cols))
                   (qnew  (cons qnext qs)))
              ;; Check early convergence every 3 steps (or if Arnoldi breaks down)
              (if (or (< ((hnrm 'max) 'item) 1e-7)
                      (and (> k 0) (= (modulo (+ k 1) 3) 0)))
                  (let* ((m-act (+ k 1))
                         (Hpad  (tensor-stack
                                  (map (lambda (col)
                                         (let ((len (col 'size 1)))
                                           (if (< len (+ m-act 1))
                                               (tensor-cat (list col (tensor-zeros (list bsz (- (+ m-act 1) len)) 'device dev 'dtype dt)) 1)
                                               col)))
                                       (reverse hnew))
                                  2))
                         (e1    (tensor-cat (list beta0 (tensor-zeros (list bsz m-act) 'device dev 'dtype dt)) 1))
                         (HT    (Hpad 'transpose 1 2))
                         (HTH   ((HT 'matmul Hpad) 'add (((tensor-eye m-act 'device dev 'dtype dt) 'unsqueeze 0) 'mul 1e-10)))
                         (y     (linalg-solve HTH (HT 'matmul (e1 'unsqueeze 2))))
                         (rvec  (((Hpad 'matmul y) 'squeeze 2) 'sub e1))
                         (rn    (/ ((((rvec 'mul rvec) 'sum) 'sqrt) 'item) b-tot)))
                    (if (or (<= rn tol) (< ((hnrm 'max) 'item) 1e-7))
                        (let* ((Qmat (tensor-stack (reverse qs) 2)) ; [B, D, m-act]
                               (x    ((Qmat 'matmul y) 'squeeze 2))
                               (out  (make-dict)))
                          (dict-set! out 'lam (x 'reshape orig-sh))
                          (dict-set! out 'residual rn)
                          (dict-set! out 'iters m-act)
                          out)
                        (loop (+ k 1) qnew hnew)))
                  (loop (+ k 1) qnew hnew))))))))

(define (fp-adjoint-exact f-fn z-star v . opts)
  "Exact dense Jacobian solve `(I - J_f^T + reg*I) lam = v` via `linalg-solve`.
Builds `J_f^T` column-by-column via `D` VJPs (ideal for small/medium state dims & gradient verification)."
  (let* ((cfg     (%nn-parse-opts opts '((reg . 1e-6))))
         (reg     (* 1.0 (dict-ref cfg 'reg 1e-6)))
         (orig-sh (z-star 'shape))
         (zf      (%fp-flatten (z-star 'detach)))
         (vf      (%fp-flatten (v 'detach)))
         (bsz     (zf 'size 0))
         (d       (zf 'size 1))
         (dev     (zf 'device))
         (dt      (zf 'dtype)))
    (enable-grad
      (let* ((z-req (((z-star 'detach) 'clone) 'requires-grad! #t))
             (fz    ((f-fn z-req) 'add (z-req 'mul 0.0)))
             (fzf   (%fp-flatten fz))
             ;; Build J_f^T of shape [B, D, D]: column j is J_f^T e_j = grad_{z}(fzf[:, j].sum())
             (cols
               (let loop ((j 0) (acc '()))
                 (if (>= j d)
                     (reverse acc)
                     (let* ((ej  (tensor-zeros (list bsz d) 'device dev 'dtype dt))
                            (_   (let ((m (tensor-zeros (list 1 d) 'device dev 'dtype dt)))
                                   #f))
                            (s   ((fzf 'select 1 j) 'sum))
                            (gj  (%fp-flatten (car (autograd-grad (list s) (list z-req) '() (< (+ j 1) d) #f)))))
                       (loop (+ j 1) (cons (gj 'detach) acc))))))
             (JfT   (tensor-stack cols 2)) ; [B, D, D] where JfT[:, i, j] = d f_j / d z_i
             (eye   ((tensor-eye d 'device dev 'dtype dt) 'unsqueeze 0))
             (A     ((eye 'mul (+ 1.0 reg)) 'sub JfT))
             (lam-f ((linalg-solve A (vf 'unsqueeze 2)) 'squeeze 2))
             (out   (make-dict)))
        (dict-set! out 'lam (lam-f 'reshape orig-sh))
        (dict-set! out 'residual 0.0)
        (dict-set! out 'iters 1)
        out))))

(define (fp-solve-adjoint vjp-fn v . opts)
  "Unified adjoint linear solver dispatcher for `(I - J_f^T) lam = v`.
Supports `'solver 'rbp | 'neumann | 'anderson | 'gmres | 'bicgstab | 'jfb | 'exact`."
  (let* ((cfg    (%nn-parse-opts opts '((solver . anderson) (max-iter . 40) (tol . 1e-5)
                                        (damping . 1.0) (m . 5) (beta . 1.0) (lam . 1e-4)
                                        (reg . 1e-6) (f-fn . #f) (z-star . #f))))
         (solver (dict-ref cfg 'solver 'anderson)))
    (cond
      ((or (eq? solver 'rbp) (eq? solver 'neumann))
       (fp-adjoint-rbp vjp-fn v
         'max-iter (dict-ref cfg 'max-iter 40) 'tol (dict-ref cfg 'tol 1e-5)
         'damping (dict-ref cfg 'damping 1.0)))
      ((eq? solver 'gmres)
       (fp-adjoint-gmres vjp-fn v
         'max-iter (dict-ref cfg 'max-iter 40) 'tol (dict-ref cfg 'tol 1e-5)))
      ((eq? solver 'bicgstab)
       (fp-adjoint-bicgstab vjp-fn v
         'max-iter (dict-ref cfg 'max-iter 40) 'tol (dict-ref cfg 'tol 1e-5)))
      ((eq? solver 'jfb)
       (fp-adjoint-jfb vjp-fn v))
      ((eq? solver 'exact)
       (let ((ffn (dict-ref cfg 'f-fn #f))
             (zs  (dict-ref cfg 'z-star #f)))
         (if (and ffn zs)
             (fp-adjoint-exact ffn zs v 'reg (dict-ref cfg 'reg 1e-6))
             (fp-adjoint-gmres vjp-fn v 'max-iter (dict-ref cfg 'max-iter 40) 'tol (dict-ref cfg 'tol 1e-5)))))
      (else ; 'anderson
       (fp-adjoint-anderson vjp-fn v
         'max-iter (dict-ref cfg 'max-iter 40) 'tol (dict-ref cfg 'tol 1e-5)
         'm (dict-ref cfg 'm 5) 'beta (dict-ref cfg 'beta 1.0) 'lam (dict-ref cfg 'lam 1e-4))))))
