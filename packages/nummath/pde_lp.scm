;; ============================================================================
;; packages/nummath/pde_lp.scm — Numerical Diff, PDEs & Constrained/Global Opt
;; ============================================================================
;;
;; Provides:
;;   - Numerical Differentiation:
;;       `finite-diff-weights` (Fornberg's algorithm for arbitrary order & grids!),
;;       `num-diff`, `cheb-diff-matrix` (spectral Chebyshev differentiation matrix!),
;;       `fourier-diff` (exact FFT spectral derivative!)
;;   - PDE Solvers:
;;       `poisson-2d-fft` (exact O(N log N) 2D Dirichlet Poisson via 2D DST-I!),
;;       `poisson-2d-sor` (2D Successive Over-Relaxation),
;;       `heat-1d-cn` (unconditionally stable Crank-Nicolson 1D heat equation),
;;       `wave-1d` (2nd-order explicit 1D wave equation),
;;       `pde-mol` (Method of Lines wrapping adaptive `ode-rk45`!)
;;   - Constrained, Convex, Derivative-Free & Global Optimization:
;;       `linprog` (Two-Phase Revised Simplex LP solver!),
;;       `nnls` (Lawson-Hanson Non-Negative Least Squares!),
;;       `quadprog` (ADMM Quadratic Programming min 0.5 x^T Q x + c^T x s.t. A x <= b!),
;;       `admm-lasso` (ADMM L1-regularized Lasso!),
;;       `nelder-mead` (derivative-free simplex optimization!),
;;       `differential-evolution` (global stochastic optimizer!)

;; ==================== 1. Numerical & Spectral Differentiation ====================

(define (finite-diff-weights x-nodes x0 max-deriv)
  "Fornberg (1988) algorithm computing exact finite-difference stencil weights for derivatives 0..`max-deriv`
at point `x0` on arbitrary (uniform or non-uniform!) grid `x-nodes`.
Returns a list of weight vectors (row `m` gives weights for the `m`-th derivative)."
  (let* ((xv (if (vector? x-nodes) x-nodes (list->vector (map (lambda (v) (* 1.0 v)) x-nodes))))
         (N  (- (vector-length xv) 1))
         (M  max-deriv)
         (x0 (* 1.0 x0))
         ;; 3D table stored as nested vectors: c[m][n][nu] -> keep current and prev n
         (c  (make-vector (+ M 1) #f)))
    (for* (m 0 (+ M 1))
      (let ((rows (make-vector (+ N 1) #f)))
        (for* (n 0 (+ N 1)) (vector-set! rows n (make-vector (+ N 1) 0.0)))
        (vector-set! c m rows)))
    (define (cget m n nu) (vector-ref (vector-ref (vector-ref c m) n) nu))
    (define (cset! m n nu val) (vector-set! (vector-ref (vector-ref c m) n) nu val))
    (cset! 0 0 0 1.0)
    (let ((c1 1.0) (c4 (- (vector-ref xv 0) x0)))
      (for* (n 1 (+ N 1))
        (let ((mn (min n M)) (c2 1.0) (c5 c4) (xn (vector-ref xv n)))
          (setq c4 (- xn x0))
          (for* (nu 0 n)
            (let ((c3 (- xn (vector-ref xv nu))))
              (setq c2 (* c2 c3))
              (when (= nu (- n 1))
                (let lp ((m mn))
                  (when (>= m 1)
                    (cset! m n n (/ (* c1 (- (* m (cget (- m 1) (- n 1) (- n 1)))
                                             (* c5 (cget m (- n 1) (- n 1))))) c2))
                    (lp (- m 1))))
                (cset! 0 n n (- (/ (* c1 c5 (cget 0 (- n 1) (- n 1))) c2))))
              (let lp ((m mn))
                (when (>= m 1)
                  (cset! m n nu (/ (- (* c4 (cget m (- n 1) nu))
                                      (* m (cget (- m 1) (- n 1) nu))) c3))
                  (lp (- m 1))))
              (cset! 0 n nu (/ (* c4 (cget 0 (- n 1) nu)) c3))))
          (setq c1 c2))))
    (let lp ((m 0) (acc '()))
      (if (> m M)
          (reverse acc)
          (lp (+ m 1) (cons (vector->list (vector-ref (vector-ref c m) N)) acc))))))

(define (num-diff f x . rest)
  "High-order numerical derivative `f^(order)(x)` using Fornberg 5-point/7-point stencil (default order=1)."
  (let ((order (if (pair? rest) (car rest) 1))
        (h     (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) 1e-3)))
    (let* ((half  (max 2 (+ order 1)))
           (nodes (let lp ((k (- half)) (a '()))
                    (if (> k half) (reverse a) (lp (+ k 1) (cons (+ (* 1.0 x) (* k h)) a)))))
           (ws    (list-ref (finite-diff-weights nodes x order) order)))
      (fold-left (lambda (acc p) (+ acc (* (car p) (f (cdr p))))) 0.0 (map cons ws nodes)))))

(define (cheb-diff-matrix n)
  "Trefethen's `(n+1) x (n+1)` Chebyshev spectral differentiation matrix `D` + nodes `x` on `[-1, 1]`.
Returns `(cons D x)` float64 tensors."
  (let* ((xs (make-vector (+ n 1) 0.0))
         (cs (make-vector (+ n 1) 1.0))
         (D  (tensor-zeros (list (+ n 1) (+ n 1)) 'dtype 'float64)))
    (for* (j 0 (+ n 1))
      (vector-set! xs j (cos (/ (* j PI) n)))
      (vector-set! cs j (* (if (or (= j 0) (= j n)) 2.0 1.0) (if (= (modulo j 2) 0) 1.0 -1.0))))
    (for* (i 0 (+ n 1))
      (let ((rsum 0.0))
        (for* (j 0 (+ n 1))
          (unless (= i j)
            (let ((val (/ (vector-ref cs i) (* (vector-ref cs j) (- (vector-ref xs i) (vector-ref xs j))))))
              (tensor-set! D i j val)
              (setq rsum (+ rsum val)))))
        (tensor-set! D i i (- rsum))))
    (cons D (tensor (vector->list xs) 'dtype 'float64))))

(define (fourier-diff u L . rest)
  "Exact spectral `order`-th derivative (default 1) of periodic 1D tensor `u` on domain `[0, L)` via FFT!"
  (let* ((ord (if (pair? rest) (car rest) 1))
         (ut  (if (tensor? u) (tensor-to u 'float64) (tensor u 'dtype 'float64)))
         (n   (ut 'numel))
         (F   (fft-fft ut))
         (re  (tensor-real F))
         (im  (tensor-imag F))
         (ks  (let lp ((k 0) (a '()))
                (if (>= k n)
                    (reverse a)
                    (let ((f (cond ((< k (quotient n 2)) k)
                                   ((and (= (modulo n 2) 0) (= k (quotient n 2))) 0)
                                   (else (- k n)))))
                      (lp (+ k 1) (cons (* (/ (* 2.0 PI) (* 1.0 L)) f) a))))))
         (k   (tensor ks 'dtype 'float64))
         (kp  (tensor-pow k ord))
         (m   (modulo ord 4))
         ;; Multiply F by (i*k)^ord
         (nre (cond ((= m 0) (* kp re))
                    ((= m 1) (- (* kp im)))
                    ((= m 2) (- (* kp re)))
                    (else    (* kp im))))
         (nim (cond ((= m 0) (* kp im))
                    ((= m 1) (* kp re))
                    ((= m 2) (- (* kp im)))
                    (else    (- (* kp re))))))
    (tensor-real (fft-ifft (tensor-complex nre nim)))))

;; ==================== 2. PDE Solvers (2D FFT Poisson, Crank-Nicolson Heat, Wave, MOL) ====================

(define (poisson-2d-fft rhs dx dy)
  "Exact O(N log N) 2D Poisson solver for `nabla^2 u = rhs` on interior `[Nx, Ny]` grid with zero Dirichlet BCs!
Uses separable 2D orthonormal DST-I (exact diagonalization of the 5-point discrete Laplacian!)."
  (let* ((F   (tensor-to rhs 'float64))
         (sh  (F 'shape))
         (nx  (car sh)) (ny (cadr sh))
         ;; 2D DST-I: along rows then along columns
         (r1  (tensor-stack (let lp ((i 0) (a '())) (if (>= i nx) (reverse a) (lp (+ i 1) (cons (dst (F [i :])) a)))) 0))
         (Fh  (tensor-stack (let lp ((j 0) (a '())) (if (>= j ny) (reverse a) (lp (+ j 1) (cons (dst (r1 [: j])) a)))) 1))
         ;; Exact eigenvalues of 5-point Laplacian: lam_{p,q} = 2*(cos(p*pi/(nx+1)) - 1)/dx^2 + 2*(cos(q*pi/(ny+1)) - 1)/dy^2
         (px  (tensor (let lp ((p 1) (a '())) (if (> p nx) (reverse a) (lp (+ p 1) (cons (/ (* 2.0 (- (cos (/ (* p PI) (+ nx 1))) 1.0)) (* dx dx)) a)))) 'dtype 'float64))
         (py  (tensor (let lp ((q 1) (a '())) (if (> q ny) (reverse a) (lp (+ q 1) (cons (/ (* 2.0 (- (cos (/ (* q PI) (+ ny 1))) 1.0)) (* dy dy)) a)))) 'dtype 'float64))
         (lam (+ (px 'unsqueeze 1) (py 'unsqueeze 0)))
         (Uh  (/ Fh lam))
         ;; Inverse 2D DST-I
         (c1  (tensor-stack (let lp ((j 0) (a '())) (if (>= j ny) (reverse a) (lp (+ j 1) (cons (idst (Uh [: j])) a)))) 1))
         (U   (tensor-stack (let lp ((i 0) (a '())) (if (>= i nx) (reverse a) (lp (+ i 1) (cons (idst (c1 [i :])) a)))) 0)))
    U))

(define (heat-1d-cn u0 alpha dx dt n-steps)
  "Unconditionally stable 2nd-order Crank-Nicolson solver for 1D heat equation `u_t = alpha * u_xx` (zero Dirichlet BCs).
`u0` is interior grid values `[N]`. Returns final `[N]` tensor after `n-steps`."
  (let* ((u  (tensor-to u0 'float64))
         (n  (u 'numel))
         (r  (* 0.5 alpha (/ dt (* dx dx))))
         (lo (make-vector n (- r)))
         (dg (make-vector n (+ 1.0 (* 2.0 r))))
         (up (make-vector n (- r))))
    (vector-set! lo 0 0.0)
    (vector-set! up (- n 1) 0.0)
    (let loop ((step 0) (cur (list->vector (u '->list))))
      (if (>= step n-steps)
          (tensor (vector->list cur) 'dtype 'float64)
          (let ((rhs (make-vector n 0.0)))
            (for* (i 0 n)
              (let ((um (if (> i 0) (vector-ref cur (- i 1)) 0.0))
                    (uc (vector-ref cur i))
                    (upv (if (< i (- n 1)) (vector-ref cur (+ i 1)) 0.0)))
                (vector-set! rhs i (+ (* r um) (* (- 1.0 (* 2.0 r)) uc) (* r upv)))))
            (loop (+ step 1) (%tridiag-solve lo dg up rhs)))))))

(define (wave-1d u0 v0 c dx dt n-steps)
  "Explicit 2nd-order finite-difference solver for 1D wave equation `u_tt = c^2 u_xx` (zero Dirichlet BCs; requires CFL c*dt/dx <= 1)."
  (let* ((u  (tensor-to u0 'float64))
         (v  (tensor-to v0 'float64))
         (n  (u 'numel))
         (s2 (expt (/ (* c dt) dx) 2)))
    (define (lap vec)
      (let ((z (tensor-zeros '(1) 'dtype 'float64)))
        (+ (tensor-cat (list z (vec [0:(- n 1)])) 0)
           (* -2.0 vec)
           (tensor-cat (list (vec [1:n]) z) 0))))
    ;; Taylor startup step u^1 = u^0 + dt*v^0 + 0.5 * s^2 * lap(u^0)
    (let ((u1 (+ u (* dt v) (* (* 0.5 s2) (lap u)))))
      (let loop ((step 1) (um u) (uc u1))
        (if (>= step n-steps)
            uc
            (let ((un (- (+ (* 2.0 uc) (* s2 (lap uc))) um)))
              (loop (+ step 1) uc un)))))))

(define (pde-mol spatial-rhs u0 t0 t1 . rest)
  "Method of Lines (MOL) PDE solver: wraps spatial semi-discretization `du/dt = spatial-rhs(t, u)` into adaptive `ode-rk45`!"
  (apply ode-rk45 spatial-rhs u0 t0 t1 rest))

;; ==================== 3. Linear Programming (Two-Phase Simplex), NNLS, QP & ADMM ====================

(define (linprog c A-ub b-ub . rest)
  "Solve Linear Program `min c^T x` subject to `A_ub x <= b_ub, x >= 0` via Two-Phase Revised Simplex!
Returns dict `'status` (`'optimal`, `'unbounded`, `'infeasible`), `'x`, `'fun`."
  (let* ((ct (if (tensor? c)    (tensor-to c 'float64)    (tensor c 'dtype 'float64)))
         (At (if (tensor? A-ub) (tensor-to A-ub 'float64) (tensor A-ub 'dtype 'float64)))
         (bt (if (tensor? b-ub) (tensor-to b-ub 'float64) (tensor b-ub 'dtype 'float64)))
         (m  (car (At 'shape))) (n (cadr (At 'shape)))
         ;; Flip any row with b_i < 0 and introduce slack/surplus + artificial variables if needed
         (need-p1? #f))
    (for* (i 0 m) (when (< ((bt [i]) 'item) 0.0) (setq need-p1? #t)))
    (let* ((art-rows (let lp ((i 0) (a '()))
                       (if (>= i m) (reverse a)
                           (lp (+ i 1) (if (< ((bt [i]) 'item) 0.0) (cons i a) a)))))
           (n-art (length art-rows))
           (n-tot (+ n m n-art))
           ;; Tableau: (m+1) x (n-tot + 1), last col is RHS
           (tab   (make-vector (* (+ m 1) (+ n-tot 1)) 0.0))
           (basis (make-vector m 0)))
      (define (tref r col) (vector-ref tab (+ (* r (+ n-tot 1)) col)))
      (define (tset! r col val) (vector-set! tab (+ (* r (+ n-tot 1)) col) val))
      ;; Populate constraint rows
      (let ((art-idx 0))
        (for* (i 0 m)
          (let ((bi ((bt [i]) 'item)))
            (if (>= bi 0.0)
                (begin
                  (for* (j 0 n) (tset! i j ((At [i j]) 'item)))
                  (tset! i (+ n i) 1.0)
                  (tset! i n-tot bi)
                  (vector-set! basis i (+ n i)))
                (begin
                  ;; Multiply row by -1: -A_i x - s_i + a_k = -b_i >= 0
                  (for* (j 0 n) (tset! i j (- ((At [i j]) 'item))))
                  (tset! i (+ n i) -1.0)
                  (tset! i (+ n m art-idx) 1.0)
                  (tset! i n-tot (- bi))
                  (vector-set! basis i (+ n m art-idx))
                  (setq art-idx (+ art-idx 1)))))))

      (define (pivot! pr pc)
        (let ((pv (tref pr pc)))
          (for* (j 0 (+ n-tot 1)) (tset! pr j (/ (tref pr j) pv)))
          (for* (r 0 (+ m 1))
            (unless (= r pr)
              (let ((f (tref r pc)))
                (when (> (abs f) 1e-15)
                  (for* (j 0 (+ n-tot 1))
                    (tset! r j (- (tref r j) (* f (tref pr j)))))))))
          (vector-set! basis pr pc)))

      (define (run-simplex! max-col)
        (let loop ((it 0))
          (if (>= it 2000)
              'optimal
              ;; Bland's rule: first column with reduced cost < -1e-11
              (let ((enter (let lp ((j 0))
                             (cond ((>= j max-col) -1)
                                   ((< (tref m j) -1e-11) j)
                                   (else (lp (+ j 1)))))))
                (if (< enter 0)
                    'optimal
                    ;; Minimum ratio test
                    (let ((leave -1) (best-r 1e300))
                      (for* (i 0 m)
                        (let ((aij (tref i enter)))
                          (when (> aij 1e-12)
                            (let ((rat (/ (tref i n-tot) aij)))
                              (when (< rat (- best-r 1e-13))
                                (setq best-r rat leave i))))))
                      (if (< leave 0)
                          'unbounded
                          (begin (pivot! leave enter) (loop (+ it 1))))))))))

      (let ((status 'optimal))
        ;; Phase 1 if any artificial variables exist
        (when need-p1?
          (for* (j 0 (+ n-tot 1)) (tset! m j 0.0))
          (for* (k 0 n-art) (tset! m (+ n m k) 1.0))
          ;; Eliminate basic artificial vars from objective row
          (for* (i 0 m)
            (when (>= (vector-ref basis i) (+ n m))
              (for* (j 0 (+ n-tot 1)) (tset! m j (- (tref m j) (tref i j))))))
          (run-simplex! n-tot)
          (when (> (abs (tref m n-tot)) 1e-8)
            (setq status 'infeasible)))
        ;; Phase 2: original objective c^T x
        (when (eq? status 'optimal)
          (for* (j 0 (+ n-tot 1)) (tset! m j 0.0))
          (for* (j 0 n) (tset! m j ((ct [j]) 'item)))
          ;; Eliminate basic variables from objective row
          (for* (i 0 m)
            (let* ((bi (vector-ref basis i))
                   (cb (if (< bi n) ((ct [bi]) 'item) 0.0)))
              (when (> (abs cb) 1e-15)
                (for* (j 0 (+ n-tot 1)) (tset! m j (- (tref m j) (* cb (tref i j))))))))
          (setq status (run-simplex! (+ n m))))
        (let ((xv (make-vector n 0.0)) (d (make-dict)))
          (when (eq? status 'optimal)
            (for* (i 0 m)
              (let ((bi (vector-ref basis i)))
                (when (< bi n) (vector-set! xv bi (max 0.0 (tref i n-tot)))))))
          (let ((xt (tensor (vector->list xv) 'dtype 'float64)))
            (dict-set! d 'status status)
            (dict-set! d 'x      xt)
            (dict-set! d 'fun    ((tensor-dot ct xt) 'item))
            d))))))

(define (nnls A b . rest)
  "Lawson-Hanson Non-Negative Least Squares solving `min_{x >= 0} ||A x - b||_2`!
Returns dict `'x` and `'residual`."
  (let* ((At (tensor-to A 'float64))
         (bt (tensor-to b 'float64))
         (n  (cadr (At 'shape)))
         (x  (tensor-zeros (list n) 'dtype 'float64))
         (P  (make-vector n #f))) ; passive (active-nonzero) set
    (let outer ((it 0))
      (let* ((w (tensor-mv (At 't) (- bt (tensor-mv At x))))
             ;; Find max w_j among j not in P
             (best-j -1) (best-w 1e-10))
        (for* (j 0 n)
          (when (and (not (vector-ref P j)) (> ((w [j]) 'item) best-w))
            (setq best-w ((w [j]) 'item) best-j j)))
        (if (or (< best-j 0) (>= it (* 5 n)))
            (let ((d (make-dict)))
              (dict-set! d 'x x)
              (dict-set! d 'residual ((linalg-norm (- (tensor-mv At x) bt)) 'item))
              d)
            (begin
              (vector-set! P best-j #t)
              (let inner ((k 0))
                (let* ((p-idx (let lp ((j 0) (a '())) (if (>= j n) (reverse a) (lp (+ j 1) (if (vector-ref P j) (cons j a) a)))))
                       (Ap    (tensor-stack (map (lambda (j) (At [: j])) p-idx) 1))
                       (sp    (car (linalg-lstsq Ap bt)))
                       (s     (tensor-zeros (list n) 'dtype 'float64)))
                  (for* (idx 0 (length p-idx))
                    (tensor-set! s (list-ref p-idx idx) ((sp [idx]) 'item)))
                  ;; Check if all s_j > 0 for j in P
                  (let ((all-pos? #t) (alpha 1.0))
                    (for-each (lambda (j)
                                (let ((sj ((s [j]) 'item)))
                                  (when (<= sj 0.0)
                                    (setq all-pos? #f)
                                    (let ((xj ((x [j]) 'item)))
                                      (setq alpha (min alpha (/ xj (- xj sj))))))))
                              p-idx)
                    (if (or all-pos? (>= k (* 5 n)))
                        (setq x s)
                        (begin
                          (setq x (+ x (* alpha (- s x))))
                          (for-each (lambda (j)
                                      (when (<= ((x [j]) 'item) 1e-13)
                                        (tensor-set! x j 0.0)
                                        (vector-set! P j #f)))
                                    p-idx)
                          (inner (+ k 1)))))))
              (outer (+ it 1))))))))

(define (quadprog Q c A b . rest)
  "OSQP-style ADMM Quadratic Program solver: `min 0.5 x^T Q x + c^T x` subject to `A x <= b`!
Options: `'rho 1.0`, `'iters 500`, `'tol 1e-7`. Returns dict `'x`, `'fun`, `'max-violation`."
  (let ((rho 1.0) (iters 500) (tol 1e-7))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'rho)   (setq rho   (* 1.0 (cadr xs))))
              ((eq? (car xs) 'iters) (setq iters (cadr xs)))
              ((eq? (car xs) 'tol)   (setq tol   (cadr xs))))
        (lp (cddr xs))))
    (let* ((Qt  (tensor-to Q 'float64))
           (ct  (tensor-to c 'float64))
           (At  (tensor-to A 'float64))
           (bt  (tensor-to b 'float64))
           (n   (ct 'numel))
           (m   (bt 'numel))
           ;; Pre-factor (Q + rho A^T A) once!
           (Kinv (linalg-inv (+ Qt (* rho (tensor-matmul (At 't) At)) (* 1e-10 (tensor-eye n 'dtype 'float64)))))
           (x   (tensor-zeros (list n) 'dtype 'float64))
           (z   (bt 'clone))
           (u   (tensor-zeros (list m) 'dtype 'float64)))
      (let loop ((k 0) (xc x) (zc z) (uc u))
        (if (>= k iters)
            (let* ((viol (((tensor-maximum (- (tensor-mv At xc) bt) (tensor-zeros-like bt)) 'max) 'item))
                   (fun  (+ (* 0.5 ((tensor-dot xc (tensor-mv Qt xc)) 'item)) ((tensor-dot ct xc) 'item)))
                   (d    (make-dict)))
              (dict-set! d 'x xc) (dict-set! d 'fun fun) (dict-set! d 'max-violation viol) d)
            (let* ((rhs (- (* rho (tensor-mv (At 't) (- zc uc))) ct))
                   (xn  (tensor-mv Kinv rhs))
                   (Ax  (tensor-mv At xn))
                   ;; Project z onto {z <= b}
                   (zn  (tensor-minimum (+ Ax uc) bt))
                   (un  (+ uc (- Ax zn)))
                   (pr  ((linalg-norm (- Ax zn)) 'item))
                   (dr  (* rho ((linalg-norm (- zn zc)) 'item))))
              (if (and (> k 10) (< pr tol) (< dr tol))
                  (loop iters xn zn un)
                  (loop (+ k 1) xn zn un))))))))

(define (admm-lasso A b lam . rest)
  "ADMM solver for L1-regularized Lasso: `min 0.5 ||A x - b||_2^2 + lam * ||x||_1`!
Options: `'rho 1.0`, `'iters 400`, `'tol 1e-7`. Returns optimal sparse vector `x`."
  (let ((rho 1.0) (iters 400) (tol 1e-7))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'rho)   (setq rho   (* 1.0 (cadr xs))))
              ((eq? (car xs) 'iters) (setq iters (cadr xs)))
              ((eq? (car xs) 'tol)   (setq tol   (cadr xs))))
        (lp (cddr xs))))
    (let* ((At   (tensor-to A 'float64))
           (bt   (tensor-to b 'float64))
           (n    (cadr (At 'shape)))
           (ATb  (tensor-mv (At 't) bt))
           (Kinv (linalg-inv (+ (tensor-matmul (At 't) At) (* rho (tensor-eye n 'dtype 'float64)))))
           (thr  (/ (* 1.0 lam) rho))
           (zero (tensor-zeros (list n) 'dtype 'float64)))
      (define (soft-thresh v k)
        (* (tensor-sign v) (tensor-maximum (- (tensor-abs v) k) zero)))
      (let loop ((k 0) (z zero) (u zero))
        (let* ((x  (tensor-mv Kinv (+ ATb (* rho (- z u)))))
               (zn (soft-thresh (+ x u) thr))
               (un (+ u (- x zn))))
          (if (or (>= k iters)
                  (and (> k 10) (< ((linalg-norm (- x zn)) 'item) tol) (< ((linalg-norm (- zn z)) 'item) tol)))
              zn
              (loop (+ k 1) zn un)))))))

;; ==================== 4. Derivative-Free (`nelder-mead`) & Global (`differential-evolution`) ====================

(define (nelder-mead f x0 . rest)
  "Nelder-Mead downhill simplex derivative-free optimizer minimizing `f(x-tensor)`.
Options: `'tol 1e-9`, `'max-iter 1000`, `'step 0.2`. Returns dict `'x`, `'fun`, `'iters`."
  (let ((tol 1e-9) (max-iter 1000) (step 0.2))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'tol)      (setq tol      (cadr xs)))
              ((eq? (car xs) 'max-iter) (setq max-iter (cadr xs)))
              ((eq? (car xs) 'step)     (setq step     (cadr xs))))
        (lp (cddr xs))))
    (let* ((x   (if (tensor? x0) (tensor-to (x0 'detach) 'float64) (tensor x0 'dtype 'float64)))
           (n   (x 'numel))
           (sim (let lp ((i 0) (a (list (cons (f x) x))))
                  (if (>= i n)
                      a
                      (let ((v (x 'clone)))
                        (tensor-set! v i (+ ((v [i]) 'item) (* step (max 1.0 (abs ((v [i]) 'item))))))
                        (lp (+ i 1) (cons (cons (f v) v) a)))))))
      (define (sort-sim s)
        (let ms ((lst s))
          (let ((len (length lst)))
            (if (<= len 1) lst
                (let* ((mid (quotient len 2))
                       (l (let lp ((i 0) (q lst) (a '())) (if (>= i mid) (reverse a) (lp (+ i 1) (cdr q) (cons (car q) a)))))
                       (r (let lp ((i 0) (q lst)) (if (>= i mid) q (lp (+ i 1) (cdr q))))))
                  (let mg ((a (ms l)) (b (ms r)) (acc '()))
                    (cond ((null? a) (append (reverse acc) b))
                          ((null? b) (append (reverse acc) a))
                          ((<= (caar a) (caar b)) (mg (cdr a) b (cons (car a) acc)))
                          (else (mg a (cdr b) (cons (car b) acc))))))))))
      (let loop ((it 0) (s (sort-sim sim)))
        (let* ((f-best  (caar s))
               (f-worst (car (list-ref s n))))
          (if (or (>= it max-iter) (< (- f-worst f-best) tol))
              (let ((d (make-dict)))
                (dict-set! d 'x (cdar s)) (dict-set! d 'fun f-best) (dict-set! d 'iters it) d)
              ;; Centroid of best n vertices
              (let* ((init-n (let lp ((i 0) (q s) (a '())) (if (>= i n) (reverse a) (lp (+ i 1) (cdr q) (cons (car q) a)))))
                     (cent   (/ (fold-left (lambda (acc p) (+ acc (cdr p))) (tensor-zeros-like x) init-n) (* 1.0 n)))
                     (xw     (cdr (list-ref s n)))
                     (f2w    (car (list-ref s (- n 1))))
                     ;; Reflection
                     (xr     (+ cent (- cent xw)))
                     (fr     (f xr)))
                (cond
                  ((and (>= fr f-best) (< fr f2w))
                   (loop (+ it 1) (sort-sim (append init-n (list (cons fr xr))))))
                  ((< fr f-best)
                   ;; Expansion
                   (let* ((xe (+ cent (* 2.0 (- xr cent)))) (fe (f xe)))
                     (loop (+ it 1) (sort-sim (append init-n (list (if (< fe fr) (cons fe xe) (cons fr xr))))))))
                  (else
                   ;; Contraction
                   (let* ((xc (+ cent (* 0.5 (- xw cent)))) (fc (f xc)))
                     (if (< fc f-worst)
                         (loop (+ it 1) (sort-sim (append init-n (list (cons fc xc)))))
                         ;; Shrink toward best vertex
                         (let* ((xb (cdar s))
                                (shrunk (cons (car s)
                                              (map (lambda (p)
                                                     (let ((v (+ xb (* 0.5 (- (cdr p) xb)))))
                                                       (cons (f v) v)))
                                                   (cdr s)))))
                           (loop (+ it 1) (sort-sim shrunk))))))))))))))

(define (differential-evolution f lower upper . rest)
  "Global derivative-free Differential Evolution (DE/rand/1/bin) minimizing `f(x-tensor)` over box `[lower, upper]`!
Options: `'pop-size 30`, `'gens 120`, `'F 0.7`, `'CR 0.8`. Returns dict `'x`, `'fun`."
  (let ((pop-n 30) (gens 120) (F 0.7) (CR 0.8))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'pop-size) (setq pop-n (cadr xs)))
              ((eq? (car xs) 'gens)     (setq gens  (cadr xs)))
              ((eq? (car xs) 'F)        (setq F     (* 1.0 (cadr xs))))
              ((eq? (car xs) 'CR)       (setq CR    (* 1.0 (cadr xs)))))
        (lp (cddr xs))))
    (let* ((lo  (tensor lower 'dtype 'float64))
           (hi  (tensor upper 'dtype 'float64))
           (dim (lo 'numel))
           (pop (make-vector pop-n #f))
           (fit (make-vector pop-n 0.0)))
      (for* (i 0 pop-n)
        (let ((ind (+ lo (* (tensor-rand (list dim) 'dtype 'float64) (- hi lo)))))
          (vector-set! pop i ind)
          (vector-set! fit i (f ind))))
      (for* (_g 0 gens)
        (for* (i 0 pop-n)
          ;; Pick 3 distinct indices != i
          (let* ((pick (lambda (excl)
                         (let lp ()
                           (let ((r ((tensor-randint 0 pop-n '(1)) 'item)))
                             (if (memq r excl) (lp) r)))))
                 (r1 (pick (list i)))
                 (r2 (pick (list i r1)))
                 (r3 (pick (list i r1 r2)))
                 (mut (tensor-clamp (+ (vector-ref pop r1) (* F (- (vector-ref pop r2) (vector-ref pop r3))))
                                    lo hi))
                 (jrand ((tensor-randint 0 dim '(1)) 'item))
                 (trial ((vector-ref pop i) 'clone)))
            (for* (j 0 dim)
              (when (or (= j jrand) (< ((tensor-rand '(1)) 'item) CR))
                (tensor-set! trial j ((mut [j]) 'item))))
            (let ((ft (f trial)))
              (when (<= ft (vector-ref fit i))
                (vector-set! pop i trial)
                (vector-set! fit i ft))))))
      (let ((bi 0) (bf (vector-ref fit 0)))
        (for* (i 1 pop-n)
          (when (< (vector-ref fit i) bf) (setq bf (vector-ref fit i) bi i)))
        (let ((d (make-dict)))
          (dict-set! d 'x (vector-ref pop bi))
          (dict-set! d 'fun bf)
          d)))))
