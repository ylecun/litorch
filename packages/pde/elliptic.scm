;; ============================================================================
;; packages/pde/elliptic.scm — Elliptic PDE Solvers (Spectral, Multigrid & PCG)
;; ============================================================================
;;
;; Provides:
;;   - Direct O(N log N) Spectral/FFT Solvers:
;;       `poisson-2d-dirichlet`  (exact 2D DST-I + arbitrary non-zero Dirichlet BC lifting!)
;;       `poisson-2d-neumann`    (exact 2D DCT-II — zero-mean compatible!)
;;       `poisson-2d-periodic`   (exact 2D FFT — zero-mean!)
;;       `helmholtz-2d`          (exact spectral solver for `(nabla^2 + k^2) u = f`!)
;;       `biharmonic-2d-dirichlet` (exact spectral Navier plate solver `nabla^4 u = f`!)
;;   - Optimal O(N) Geometric Multigrid:
;;       `multigrid-poisson-2d`  (V-cycle geometric multigrid: Red-Black Gauss-Seidel
;;                                smoother + Full-Weighting restriction + Bilinear prolongation!)
;;   - Heterogeneous / Variable-Coefficient Elliptic Solver:
;;       `solve-var-elliptic-2d` (matrix-free PCG for `-div(a(x,y) grad u) + c(x,y) u = f`!)

;; ==================== 1. 2D Spectral Transform Helpers ====================

(define (%el-dst2d M)
  (let* ((sh (M 'shape)) (nx (car sh)) (ny (cadr sh))
         (r1 (tensor-stack (let lp ((i 0) (a '())) (if (>= i nx) (reverse a) (lp (+ i 1) (cons (dst (M [i :])) a)))) 0)))
    (tensor-stack (let lp ((j 0) (a '())) (if (>= j ny) (reverse a) (lp (+ j 1) (cons (dst (r1 [: j])) a)))) 1)))

(define (%el-dct2d M)
  (let* ((sh (M 'shape)) (nx (car sh)) (ny (cadr sh))
         (r1 (tensor-stack (let lp ((i 0) (a '())) (if (>= i nx) (reverse a) (lp (+ i 1) (cons (dct (M [i :])) a)))) 0)))
    (tensor-stack (let lp ((j 0) (a '())) (if (>= j ny) (reverse a) (lp (+ j 1) (cons (dct (r1 [: j])) a)))) 1)))

(define (%el-idct2d M)
  (let* ((sh (M 'shape)) (nx (car sh)) (ny (cadr sh))
         (c1 (tensor-stack (let lp ((j 0) (a '())) (if (>= j ny) (reverse a) (lp (+ j 1) (cons (idct (M [: j])) a)))) 1)))
    (tensor-stack (let lp ((i 0) (a '())) (if (>= i nx) (reverse a) (lp (+ i 1) (cons (idct (c1 [i :])) a)))) 0)))

(define (%el-dst-eigs nx ny dx dy)
  (let ((px (tensor (let lp ((p 1) (a '()))
                      (if (> p nx) (reverse a)
                          (lp (+ p 1) (cons (/ (* 2.0 (- (cos (/ (* p PI) (+ nx 1))) 1.0)) (* dx dx)) a))))
                    'dtype 'float64))
        (py (tensor (let lp ((q 1) (a '()))
                      (if (> q ny) (reverse a)
                          (lp (+ q 1) (cons (/ (* 2.0 (- (cos (/ (* q PI) (+ ny 1))) 1.0)) (* dy dy)) a))))
                    'dtype 'float64)))
    (+ (px 'unsqueeze 1) (py 'unsqueeze 0))))

(define (%el-dct-eigs nx ny dx dy)
  (let ((px (tensor (let lp ((p 0) (a '()))
                      (if (>= p nx) (reverse a)
                          (lp (+ p 1) (cons (/ (* 2.0 (- (cos (/ (* p PI) nx)) 1.0)) (* dx dx)) a))))
                    'dtype 'float64))
        (py (tensor (let lp ((q 0) (a '()))
                      (if (>= q ny) (reverse a)
                          (lp (+ q 1) (cons (/ (* 2.0 (- (cos (/ (* q PI) ny)) 1.0)) (* dy dy)) a))))
                    'dtype 'float64)))
    (+ (px 'unsqueeze 1) (py 'unsqueeze 0))))

(define (%el-fft-eigs nx ny dx dy)
  (let ((px (tensor (let lp ((p 0) (a '()))
                      (if (>= p nx) (reverse a)
                          (lp (+ p 1) (cons (/ (* 2.0 (- (cos (/ (* 2.0 PI p) nx)) 1.0)) (* dx dx)) a))))
                    'dtype 'float64))
        (py (tensor (let lp ((q 0) (a '()))
                      (if (>= q ny) (reverse a)
                          (lp (+ q 1) (cons (/ (* 2.0 (- (cos (/ (* 2.0 PI q) ny)) 1.0)) (* dy dy)) a))))
                    'dtype 'float64)))
    (+ (px 'unsqueeze 1) (py 'unsqueeze 0))))

;; ==================== 2. Direct O(N log N) Spectral Elliptic Solvers ====================

(define (poisson-2d-dirichlet rhs dx dy . rest)
  "Exact O(N log N) 2D Poisson solver `nabla^2 u = rhs` on `[Nx, Ny]` interior grid with Dirichlet BCs!
Optional boundary vectors `'bc-top`, `'bc-bottom`, `'bc-left`, `'bc-right` (each a scalar or 1D tensor)
are lifted automatically into the RHS so arbitrary inhomogeneous Dirichlet BCs are solved exactly!"
  (let* ((F  (tensor-to (rhs 'clone) 'float64))
         (sh (F 'shape)) (nx (car sh)) (ny (cadr sh))
         (invx (/ 1.0 (* dx dx))) (invy (/ 1.0 (* dy dy))))
    ;; Lift non-zero Dirichlet boundary values into interior RHS: u_xx = (u_{i-1} - 2u_i + u_{i+1})/dx^2
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (let ((k (car xs)) (v (cadr xs)))
          (cond
            ((eq? k 'bc-top)    (tensor-set! F 0 (- (F [0 :]) (* invx v))))
            ((eq? k 'bc-bottom) (tensor-set! F (- nx 1) (- (F [(- nx 1) :]) (* invx v))))
            ((eq? k 'bc-left)
             (for* (i 0 nx)
               (let ((vi (if (tensor? v) ((v [i]) 'item) (* 1.0 v))))
                 (tensor-set! F i 0 (- ((F [i 0]) 'item) (* invy vi))))))
            ((eq? k 'bc-right)
             (for* (i 0 nx)
               (let ((vi (if (tensor? v) ((v [i]) 'item) (* 1.0 v))))
                 (tensor-set! F i (- ny 1) (- ((F [i (- ny 1)]) 'item) (* invy vi))))))))
        (lp (cddr xs))))
    (let* ((Fh  (%el-dst2d F))
           (lam (%el-dst-eigs nx ny dx dy)))
      (%el-dst2d (/ Fh lam)))))

(define (poisson-2d-neumann rhs dx dy)
  "Exact O(N log N) 2D Poisson solver `nabla^2 u = rhs` with homogeneous Neumann BCs (du/dn = 0) via 2D DCT-II.
Returns unique zero-mean solution."
  (let* ((F   (tensor-to rhs 'float64))
         (sh  (F 'shape)) (nx (car sh)) (ny (cadr sh))
         (Fh  (%el-dct2d (- F (tensor-mean F))))
         (lam (%el-dct-eigs nx ny dx dy)))
    (tensor-set! lam 0 0 1.0)
    (let ((Uh (/ Fh lam)))
      (tensor-set! Uh 0 0 0.0)
      (%el-idct2d Uh))))

(define (poisson-2d-periodic rhs dx dy)
  "Exact O(N log N) 2D periodic Poisson solver `nabla^2 u = rhs` via 2D FFT (unique zero-mean solution)."
  (let* ((F   (tensor-to rhs 'float64))
         (sh  (F 'shape)) (nx (car sh)) (ny (cadr sh))
         (Fh  (fft-fft2 (- F (tensor-mean F))))
         (lam (%el-fft-eigs nx ny dx dy)))
    (tensor-set! lam 0 0 1.0)
    (let ((Uh (/ Fh lam)))
      (tensor-set! Uh 0 0 0.0)
      (tensor-real (fft-ifft2 Uh)))))

(define (helmholtz-2d rhs k dx dy . rest)
  "Exact O(N log N) 2D Helmholtz solver `(nabla^2 + k^2) u = rhs` (`'bc 'dirichlet` default or `'periodic`).
Note: pass imaginary/negative `k^2` via `'sigma` for screened Poisson `(nabla^2 - sigma) u = rhs`!"
  (let ((bc 'dirichlet) (k2 (* (* 1.0 k) (* 1.0 k))))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'bc)    (setq bc (cadr xs)))
              ((eq? (car xs) 'sigma) (setq k2 (- (* 1.0 (cadr xs))))))
        (lp (cddr xs))))
    (let* ((F  (tensor-to rhs 'float64))
           (sh (F 'shape)) (nx (car sh)) (ny (cadr sh)))
      (if (eq? bc 'periodic)
          (let* ((Fh  (fft-fft2 F))
                 (lam (+ (%el-fft-eigs nx ny dx dy) k2)))
            (tensor-real (fft-ifft2 (/ Fh lam))))
          (let* ((Fh  (%el-dst2d F))
                 (lam (+ (%el-dst-eigs nx ny dx dy) k2)))
            (%el-dst2d (/ Fh lam)))))))

(define (biharmonic-2d-dirichlet rhs dx dy)
  "Exact O(N log N) 2D Navier-plate Biharmonic solver `nabla^4 u = rhs` (`u = 0, nabla^2 u = 0` on boundary)."
  (let* ((F   (tensor-to rhs 'float64))
         (sh  (F 'shape)) (nx (car sh)) (ny (cadr sh))
         (Fh  (%el-dst2d F))
         (lam (%el-dst-eigs nx ny dx dy)))
    (%el-dst2d (/ Fh (* lam lam)))))

;; ==================== 3. Optimal O(N) Geometric Multigrid V-Cycle ====================

(define (%mg-rb-gs! u f h n-sweeps)
  "Red-Black Gauss-Seidel smoother for `-nabla^2 u = f` on interior `[N, N]` grid with zero Dirichlet BCs."
  (let* ((n  (car (u 'shape)))
         (h2 (* h h))
         (i-idx (tensor-arange 0 n 1))
         (j-idx (tensor-arange 0 n 1))
         (red-mask   (= (tensor-remainder (+ (i-idx 'unsqueeze 1) (j-idx 'unsqueeze 0)) 2) 0))
         (black-mask (= (tensor-remainder (+ (i-idx 'unsqueeze 1) (j-idx 'unsqueeze 0)) 2) 1)))
    (define (nbr-sum M)
      (let ((p (%pde-pad-2d M 'dirichlet)))
        (+ (p [2:(+ n 2) 1:(+ n 1)]) (p [0:n 1:(+ n 1)])
           (p [1:(+ n 1) 2:(+ n 2)]) (p [1:(+ n 1) 0:n]))))
    (let loop ((s 0) (cur u))
      (if (>= s n-sweeps)
          cur
          (let* ((u-red (* 0.25 (+ (nbr-sum cur) (* h2 f))))
                 (cur1  (tensor-where red-mask u-red cur))
                 (u-blk (* 0.25 (+ (nbr-sum cur1) (* h2 f))))
                 (cur2  (tensor-where black-mask u-blk cur1)))
            (loop (+ s 1) cur2))))))

(define (%mg-residual u f h)
  ;; Residual r = f - (-nabla^2 u) = f + laplacian(u)
  (+ f (laplacian-2d u h h 'bc 'dirichlet)))

(define (%mg-restrict r)
  "Full-Weighting 2D restriction from `(2m+1) x (2m+1)` -> `m x m` interior grid."
  (let* ((n  (car (r 'shape)))
         (p  (%pde-pad-2d r 'dirichlet))
         (m  (quotient (- n 1) 2))
         (out (tensor-zeros (list m m) 'dtype 'float64)))
    (for* (ic 0 m)
      (let ((i (+ (* 2 ic) 2))) ; 1-based padded index of fine node (2*ic + 1)
        (for* (jc 0 m)
          (let ((j (+ (* 2 jc) 2)))
            (let ((val (* 0.0625
                          (+ (* 4.0 ((p [i j]) 'item))
                             (* 2.0 (+ ((p [(- i 1) j]) 'item) ((p [(+ i 1) j]) 'item)
                                       ((p [i (- j 1)]) 'item) ((p [i (+ j 1)]) 'item)))
                             ((p [(- i 1) (- j 1)]) 'item) ((p [(- i 1) (+ j 1)]) 'item)
                             ((p [(+ i 1) (- j 1)]) 'item) ((p [(+ i 1) (+ j 1)]) 'item)))))
              (tensor-set! out ic jc val))))))
    out))

(define (%mg-prolong ec)
  "Bilinear 2D prolongation from `m x m` -> `(2m+1) x (2m+1)` interior grid."
  (let* ((m   (car (ec 'shape)))
         (nf  (+ (* 2 m) 1))
         (pc  (%pde-pad-2d ec 'dirichlet))
         (ef  (tensor-zeros (list nf nf) 'dtype 'float64)))
    (for* (i 0 nf)
      (for* (j 0 nf)
        (let ((ic (quotient (+ i 1) 2))
              (jc (quotient (+ j 1) 2))
              (ei (= (modulo i 2) 1))
              (ej (= (modulo j 2) 1)))
          (cond
            ((and ei ej)
             (tensor-set! ef i j ((pc [ic jc]) 'item)))
            (ei
             (tensor-set! ef i j (* 0.5 (+ ((pc [ic jc]) 'item) ((pc [ic (+ jc 1)]) 'item)))))
            (ej
             (tensor-set! ef i j (* 0.5 (+ ((pc [ic jc]) 'item) ((pc [(+ ic 1) jc]) 'item)))))
            (else
             (tensor-set! ef i j (* 0.25 (+ ((pc [ic jc]) 'item) ((pc [ic (+ jc 1)]) 'item)
                                            ((pc [(+ ic 1) jc]) 'item) ((pc [(+ ic 1) (+ jc 1)]) 'item)))))))))
    ef))

(define (%mg-vcycle u f h nu1 nu2)
  (let ((n (car (u 'shape))))
    (if (<= n 3)
        ;; Exact coarse solve via 20 RB-GS sweeps on <= 3x3 grid
        (%mg-rb-gs! u f h 30)
        (let* ((u1  (%mg-rb-gs! u f h nu1))
               (r   (%mg-residual u1 f h))
               (rc  (%mg-restrict r))
               (ec0 (tensor-zeros-like rc))
               (ec  (%mg-vcycle ec0 rc (* 2.0 h) nu1 nu2))
               (u2  (+ u1 (%mg-prolong ec))))
          (%mg-rb-gs! u2 f h nu2)))))

(define (multigrid-poisson-2d neg-rhs h . rest)
  "Optimal O(N) Geometric Multigrid V-cycle solver for `-nabla^2 u = neg-rhs` on `(2^k - 1) x (2^k - 1)` grid!
Options: `'cycles 12`, `'tol 1e-10`, `'nu1 2`, `'nu2 2`.
Returns dict `'u`, `'residual`, `'cycles`."
  (let ((cycles 12) (tol 1e-10) (nu1 2) (nu2 2))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'cycles) (setq cycles (cadr xs)))
              ((eq? (car xs) 'tol)    (setq tol    (cadr xs)))
              ((eq? (car xs) 'nu1)    (setq nu1    (cadr xs)))
              ((eq? (car xs) 'nu2)    (setq nu2    (cadr xs))))
        (lp (cddr xs))))
    (let* ((f  (tensor-to neg-rhs 'float64))
           (u0 (tensor-zeros-like f))
           (fn (max 1.0 ((linalg-norm f) 'item))))
      (let loop ((c 0) (u u0))
        (let* ((r    (%mg-residual u f h))
               (rnrm ((linalg-norm r) 'item)))
          (if (or (>= c cycles) (< (/ rnrm fn) tol))
              (let ((d (make-dict)))
                (dict-set! d 'u u) (dict-set! d 'residual rnrm) (dict-set! d 'cycles c) d)
              (loop (+ c 1) (%mg-vcycle u f h nu1 nu2))))))))

;; ==================== 4. Variable-Coefficient Elliptic Solver (`solve-var-elliptic-2d`) ====================

(define (solve-var-elliptic-2d a-field c-field rhs dx dy . rest)
  "Solve heterogeneous 2D elliptic PDE `-div(a(x,y) grad u) + c(x,y) u = rhs` (zero Dirichlet BCs)
using matrix-free Jacobi-Preconditioned Conjugate Gradient!
`a-field`, `c-field`, `rhs` are `[Nx, Ny]` tensors (`a > 0`, `c >= 0`).
Returns dict `'u`, `'residual`, `'iters`."
  (let* ((A  (tensor-to a-field 'float64))
         (C  (if (tensor? c-field) (tensor-to c-field 'float64) (tensor-full-like A (* 1.0 c-field))))
         (F  (tensor-to rhs 'float64))
         (sh (F 'shape)) (nx (car sh)) (ny (cadr sh))
         (invx (/ 1.0 (* dx dx))) (invy (/ 1.0 (* dy dy)))
         ;; Harmonic-averaged face diffusivities (strictly symmetric positive-definite stencil!)
         (Ap (%pde-pad-2d A 'neumann))
         (ac (Ap [1:(+ nx 1) 1:(+ ny 1)]))
         (axp (* 0.5 (+ ac (Ap [2:(+ nx 2) 1:(+ ny 1)]))))
         (axm (* 0.5 (+ ac (Ap [0:nx       1:(+ ny 1)]))))
         (ayp (* 0.5 (+ ac (Ap [1:(+ nx 1) 2:(+ ny 2)]))))
         (aym (* 0.5 (+ ac (Ap [1:(+ nx 1) 0:ny]))))
         (diag (+ (* invx (+ axp axm)) (* invy (+ ayp aym)) C))
         (inv-diag (/ 1.0 (tensor-maximum diag (tensor-full-like diag 1e-12)))))
    (define (apply-op v-flat)
      (let* ((U  (v-flat 'reshape (list nx ny)))
             (Up (%pde-pad-2d U 'dirichlet))
             (uc (Up [1:(+ nx 1) 1:(+ ny 1)]))
             (uxp (Up [2:(+ nx 2) 1:(+ ny 1)]))
             (uxm (Up [0:nx       1:(+ ny 1)]))
             (uyp (Up [1:(+ nx 1) 2:(+ ny 2)]))
             (uym (Up [1:(+ nx 1) 0:ny]))
             (res (+ (* invx (- (* (+ axp axm) uc) (* axp uxp) (* axm uxm)))
                     (* invy (- (* (+ ayp aym) uc) (* ayp uyp) (* aym uym)))
                     (* C uc))))
        (res 'reshape (list (* nx ny)))))
    (let* ((inv-d-flat (inv-diag 'reshape (list (* nx ny))))
           (sol (apply cg-solve apply-op (F 'reshape (list (* nx ny)))
                       'precond (lambda (r) (* inv-d-flat r))
                       rest))
           (d   (make-dict)))
      (dict-set! d 'u        ((dict-ref sol 'x) 'reshape (list nx ny)))
      (dict-set! d 'residual (dict-ref sol 'residual))
      (dict-set! d 'iters    (dict-ref sol 'iters))
      d)))
