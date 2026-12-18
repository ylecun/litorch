;; ============================================================================
;; packages/nummath/quad.scm — Numerical Integration (Quadrature & QMC)
;; ============================================================================
;;
;; Provides:
;;   - `quad`             Adaptive Gauss-Kronrod (G7/K15) quadrature (like scipy.integrate.quad)
;;   - `gauss-legendre`   Golub-Welsch nodes & weights on [-1, 1]
;;   - `gauss-laguerre`   Golub-Welsch nodes & weights on [0, inf) with weight e^-x
;;   - `gauss-hermite`    Golub-Welsch nodes & weights on (-inf, inf) with weight e^(-x^2)
;;   - `gauss-chebyshev`  Exact Chebyshev-Gauss nodes & weights
;;   - `romberg`          Romberg Richardson-extrapolated quadrature
;;   - `tanh-sinh`        Double-exponential quadrature (handles endpoint singularities!)
;;   - `trapz`, `simpson`, `cumtrapz` (works on both Scheme lists and PyTorch tensors!)
;;   - `dblquad`          2D adaptive quadrature
;;   - `qmc-halton`, `qmc-integrate` (Quasi-Monte Carlo low-discrepancy integration)

;; ==================== 1. Adaptive Gauss-Kronrod (G7 / K15) ====================

;; 15-point Kronrod abscissae (positive half + 0) and weights, plus 7-point Gauss weights
(define %gk15-x
  (vector 0.0
          0.20778495500789847 0.40584515137739717 0.58608723546769113
          0.74153118559939444 0.86486442335976907 0.94910791234275852
          0.99145537112081264))

(define %gk15-wk
  (vector 0.20948214108472783
          0.20443294007529889 0.19035057806478541 0.16900472663926790
          0.14065325971552592 0.10479001032225018 0.06309209262997855
          0.02293532201052922))

;; Gauss-7 weights correspond to Kronrod indices 0, 2, 4, 6
(define %gk15-wg
  (vector 0.41795918367346939
          0.0 0.38183005050511894 0.0
          0.27970539148927667 0.0 0.12948496616886969 0.0))

(define (%gk15-panel f a b)
  (let* ((mid  (* 0.5 (+ a b)))
         (half (* 0.5 (- b a)))
         (f0   (f mid))
         (rk0  (* (vector-ref %gk15-wk 0) f0))
         (rg0  (* (vector-ref %gk15-wg 0) f0)))
    (let loop ((i 1) (rk rk0) (rg rg0))
      (if (>= i 8)
          (let ((vk (* half rk))
                (vg (* half rg)))
            (cons vk (abs (- vk vg))))
          (let* ((dx (* half (vector-ref %gk15-x i)))
                 (fs (+ (f (- mid dx)) (f (+ mid dx))))
                 (wk (vector-ref %gk15-wk i))
                 (wg (vector-ref %gk15-wg i)))
            (loop (+ i 1) (+ rk (* wk fs)) (+ rg (* wg fs))))))))

(define (quad f a b . rest)
  "Adaptive Gauss-Kronrod (G7/K15) quadrature of `f` on `[a, b]`.
Options: `'epsabs 1e-10`, `'epsrel 1e-10`, `'max-depth 20`, `'full? #f`.
Returns scalar integral (or `(cons value error-estimate)` when `'full? #t`)."
  (let ((epsabs 1e-10) (epsrel 1e-10) (max-depth 20) (full? #f))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'epsabs)    (setq epsabs    (cadr xs)))
              ((eq? (car xs) 'epsrel)    (setq epsrel    (cadr xs)))
              ((eq? (car xs) 'max-depth) (setq max-depth (cadr xs)))
              ((eq? (car xs) 'full?)     (setq full?     (cadr xs))))
        (lp (cddr xs))))
    (define (rec lo hi depth)
      (let* ((p   (%gk15-panel f lo hi))
             (val (car p))
             (err (cdr p))
             (tol (max epsabs (* epsrel (abs val)))))
        (if (or (<= err tol) (>= depth max-depth))
            p
            (let* ((mid (* 0.5 (+ lo hi)))
                   (l   (rec lo mid (+ depth 1)))
                   (r   (rec mid hi (+ depth 1))))
              (cons (+ (car l) (car r)) (+ (cdr l) (cdr r)))))))
    (let ((res (rec (* 1.0 a) (* 1.0 b) 0)))
      (if full? res (car res)))))

;; ==================== 2. Golub-Welsch Gaussian Quadrature Rules ====================

(define (%gw-jacobi diag offdiag mu0)
  "Compute Gaussian quadrature `(cons nodes-tensor weights-tensor)` from symmetric tridiagonal Jacobi matrix."
  (let* ((n (length diag))
         (J (tensor-zeros (list n n) 'dtype 'float64)))
    (for* (i 0 n)
      (tensor-set! J i i (list-ref diag i))
      (when (< i (- n 1))
        (let ((v (list-ref offdiag i)))
          (tensor-set! J i (+ i 1) v)
          (tensor-set! J (+ i 1) i v))))
    (let* ((eg    (linalg-eigh J))
           (evals (car eg))
           (evecs (cadr eg))
           (v0    (evecs [0 :]))
           (wts   (* mu0 (* v0 v0))))
      (cons evals wts))))

(define (gauss-legendre n)
  "Return `(cons nodes weights)` float64 tensors for n-point Gauss-Legendre quadrature on [-1, 1]."
  (let ((diag (let lp ((i 0) (a '())) (if (>= i n) a (lp (+ i 1) (cons 0.0 a)))))
        (off  (let lp ((k 1) (a '()))
                (if (>= k n)
                    (reverse a)
                    (lp (+ k 1) (cons (/ (* 1.0 k) (sqrt (- (* 4.0 k k) 1.0))) a))))))
    (%gw-jacobi diag off 2.0)))

(define (gauss-laguerre n)
  "Return `(cons nodes weights)` float64 tensors for n-point Gauss-Laguerre quadrature on [0, inf) (weight e^-x)."
  (let ((diag (let lp ((k 0) (a '())) (if (>= k n) (reverse a) (lp (+ k 1) (cons (+ (* 2.0 k) 1.0) a)))))
        (off  (let lp ((k 1) (a '())) (if (>= k n) (reverse a) (lp (+ k 1) (cons (* 1.0 k) a))))))
    (%gw-jacobi diag off 1.0)))

(define (gauss-hermite n)
  "Return `(cons nodes weights)` float64 tensors for n-point Gauss-Hermite quadrature on (-inf, inf) (weight e^(-x^2))."
  (let ((diag (let lp ((i 0) (a '())) (if (>= i n) a (lp (+ i 1) (cons 0.0 a)))))
        (off  (let lp ((k 1) (a '())) (if (>= k n) (reverse a) (lp (+ k 1) (cons (sqrt (* 0.5 k)) a))))))
    (%gw-jacobi diag off (sqrt PI))))

(define (gauss-chebyshev n)
  "Return `(cons nodes weights)` float64 tensors for n-point Gauss-Chebyshev quadrature on [-1, 1] (weight 1/sqrt(1-x^2))."
  (let ((xs '()) (ws '()) (w (/ PI (* 1.0 n))))
    (for* (k 1 (+ n 1))
      (setq xs (cons (cos (/ (* (- (* 2.0 k) 1.0) PI) (* 2.0 n))) xs)
            ws (cons w ws)))
    (cons (tensor (reverse xs) 'dtype 'float64)
          (tensor (reverse ws) 'dtype 'float64))))

;; ==================== 3. Romberg & Tanh-Sinh (Double-Exponential) ====================

(define (romberg f a b . rest)
  "Romberg integration with Richardson extrapolation of `f` on `[a, b]`.
Options: `'tol 1e-12`, `'max-order 12`."
  (let ((tol 1e-12) (max-order 12))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'tol)       (setq tol       (cadr xs)))
              ((eq? (car xs) 'max-order) (setq max-order (cadr xs))))
        (lp (cddr xs))))
    (let* ((a (* 1.0 a)) (b (* 1.0 b))
           (h (- b a))
           (r0 (vector (* 0.5 h (+ (f a) (f b))))))
      (let loop ((k 1) (prev r0) (hk h) (n 1))
        (if (> k max-order)
            (vector-ref prev (- (vector-length prev) 1))
            (let* ((h2   (* 0.5 hk))
                   (msum (let lp ((i 0) (s 0.0))
                           (if (>= i n) s (lp (+ i 1) (+ s (f (+ a (* (+ (* 2 i) 1) h2))))))))
                   (cur  (make-vector (+ k 1) 0.0)))
              (vector-set! cur 0 (+ (* 0.5 (vector-ref prev 0)) (* h2 msum)))
              (let lp-j ((j 1) (p4 4.0))
                (when (<= j k)
                  (vector-set! cur j (/ (- (* p4 (vector-ref cur (- j 1))) (vector-ref prev (- j 1)))
                                        (- p4 1.0)))
                  (lp-j (+ j 1) (* 4.0 p4))))
              (if (and (>= k 2) (< (abs (- (vector-ref cur k) (vector-ref prev (- k 1)))) tol))
                  (vector-ref cur k)
                  (loop (+ k 1) cur h2 (* 2 n)))))))))

(define (tanh-sinh f a b . rest)
  "Double-exponential (Tanh-Sinh) quadrature on `[a, b]` — excels on integrable endpoint singularities (e.g. 1/sqrt(x), log(x))!
Options: `'tol 1e-11`, `'max-level 8`."
  (let ((tol 1e-11) (max-level 8))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'tol)       (setq tol       (cadr xs)))
              ((eq? (car xs) 'max-level) (setq max-level (cadr xs))))
        (lp (cddr xs))))
    (let* ((a (* 1.0 a)) (b (* 1.0 b))
           (mid  (* 0.5 (+ a b)))
           (half (* 0.5 (- b a)))
           (hp   (* 0.5 PI)))
      (define (eval-t t)
        (let* ((sh   (sinh t))
               (ch   (cosh t))
               (arg  (* hp sh)))
          (if (> arg 350.0)
              0.0
              ;; Cancellation-free 1 - tanh(arg) = 2 / (exp(2*arg) + 1)
              (let* ((omt (if (> arg 18.0) (* 2.0 (exp (* -2.0 arg))) (/ 2.0 (+ (exp (* 2.0 arg)) 1.0))))
                     (c2  (cosh arg))
                     (w   (/ (* hp ch) (* c2 c2)))
                     (d   (* half omt))
                     (xp  (- b d))
                     (xm  (+ a d))
                     (vp  (if (and (> xp a) (< xp b)) (f xp) 0.0))
                     (vm  (if (and (> xm a) (< xm b)) (f xm) 0.0)))
                (* w (+ vp vm))))))
      (let loop ((lvl 1) (h 0.5) (prev 0.0))
        (let* ((s0   (* hp (f mid)))
               (sum  (let lp ((k 1) (acc s0))
                       (let* ((t (* k h))
                              (v (eval-t t)))
                         (if (or (> t 6.0) (and (> k 3) (< (abs v) 1e-16)))
                             acc
                             (lp (+ k 1) (+ acc v))))))
               (val  (* half h sum)))
          (if (or (>= lvl max-level) (and (>= lvl 3) (< (abs (- val prev)) tol)))
              val
              (loop (+ lvl 1) (* 0.5 h) val)))))))

;; ==================== 4. Tabulated Data Integration (`trapz`, `simpson`, `cumtrapz`) ====================

(define (trapz y . rest)
  "Composite trapezoidal rule on tensor or list `y`, with optional `x` grid or uniform spacing `dx` (default 1.0)."
  (let* ((yt (if (tensor? y) y (tensor y 'dtype 'float64)))
         (n  (yt 'numel)))
    (if (< n 2)
        0.0
        (let ((y0 (yt [0:(- n 1)]))
              (y1 (yt [1:n])))
          (cond
            ((null? rest)
             ((tensor-sum (* 0.5 (+ y0 y1))) 'item))
            ((number? (car rest))
             (* (car rest) ((tensor-sum (* 0.5 (+ y0 y1))) 'item)))
            (else
             (let* ((xt (if (tensor? (car rest)) (car rest) (tensor (car rest) 'dtype 'float64)))
                    (dx (- (xt [1:n]) (xt [0:(- n 1)]))))
               ((tensor-sum (* 0.5 (* dx (+ y0 y1)))) 'item))))))))

(define (cumtrapz y . rest)
  "Cumulative trapezoidal integral tensor of length N (starting at 0.0) — differentiable for tensors!"
  (let* ((yt (if (tensor? y) y (tensor y 'dtype 'float64)))
         (n  (yt 'numel))
         (y0 (yt [0:(- n 1)]))
         (y1 (yt [1:n]))
         (segs (cond
                 ((null? rest) (* 0.5 (+ y0 y1)))
                 ((number? (car rest)) (* (* 0.5 (car rest)) (+ y0 y1)))
                 (else
                  (let ((xt (if (tensor? (car rest)) (car rest) (tensor (car rest) 'dtype 'float64))))
                    (* 0.5 (* (- (xt [1:n]) (xt [0:(- n 1)])) (+ y0 y1)))))))
         (cs   (tensor-cumsum segs 0))
         (z    (tensor-zeros '(1) 'dtype (yt 'dtype) 'device (yt 'device))))
    (tensor-cat (list z cs) 0)))

(define (simpson y . rest)
  "Composite Simpson's 1/3 rule on uniformly spaced tensor or list `y` (optional spacing `dx`, default 1.0)."
  (let* ((yt (if (tensor? y) y (tensor y 'dtype 'float64)))
         (n  (yt 'numel))
         (dx (if (pair? rest) (* 1.0 (car rest)) 1.0)))
    (when (< n 3) (error "simpson: requires at least 3 samples"))
    (let* ((even-n (if (= (modulo n 2) 1) n (- n 1)))
           (vals   (yt '->list))
           (s      (let lp ((i 1) (acc (+ (list-ref vals 0) (list-ref vals (- even-n 1)))))
                     (if (>= i (- even-n 1))
                         acc
                         (lp (+ i 1) (+ acc (* (if (= (modulo i 2) 1) 4.0 2.0) (list-ref vals i)))))))
           (res    (* (/ dx 3.0) s)))
      ;; If n is even, add the last subinterval with trapezoidal rule
      (if (= even-n n)
          res
          (+ res (* 0.5 dx (+ (list-ref vals (- n 2)) (list-ref vals (- n 1)))))))))

;; ==================== 5. 2D Adaptive Quadrature & Quasi-Monte Carlo ====================

(define (dblquad f a b gfun hfun . rest)
  "Double integral int_a^b dx int_{gfun(x)}^{hfun(x)} dy f(x, y) via nested adaptive Gauss-Kronrod."
  (let ((g (if (procedure? gfun) gfun (lambda (_) gfun)))
        (h (if (procedure? hfun) hfun (lambda (_) hfun))))
    (apply quad (lambda (x) (apply quad (lambda (y) (f x y)) (g x) (h x) rest)) a b rest)))

(define %qmc-primes
  (vector 2 3 5 7 11 13 17 19 23 29 31 37 41 43 47 53 59 61 67 71 73 79 83 89 97 101 103 107 109 113))

(define (%van-der-corput idx base)
  (let loop ((n idx) (f (/ 1.0 base)) (r 0.0))
    (if (<= n 0)
        r
        (loop (quotient n base) (/ f base) (+ r (* f (modulo n base)))))))

(define (qmc-halton n dim)
  "Generate an `[n, dim]` float64 tensor of low-discrepancy Halton Quasi-Monte Carlo points in `[0, 1)^dim`."
  (when (> dim (vector-length %qmc-primes))
    (error "qmc-halton: dim exceeds 30"))
  (let ((rows '()))
    (for* (i 1 (+ n 1))
      (let ((pt '()))
        (for* (d 0 dim)
          (setq pt (cons (%van-der-corput i (vector-ref %qmc-primes d)) pt)))
        (setq rows (cons (reverse pt) rows))))
    (tensor (reverse rows) 'dtype 'float64)))

(define (qmc-integrate f lower upper . rest)
  "Quasi-Monte Carlo integration of `f(pt-list)` over box `[lower, upper]` using Halton sequence.
Options: `'n 4096`."
  (let* ((n    (if (and (pair? rest) (eq? (car rest) 'n)) (cadr rest) 4096))
         (dim  (length lower))
         (vol  (fold-left (lambda (acc p) (* acc (- (cdr p) (car p)))) 1.0 (map cons lower upper)))
         (pts  ((qmc-halton n dim) '->list))
         (sum  (fold-left
                 (lambda (acc u)
                   (let ((x (map (lambda (ui lo hi) (+ lo (* ui (- hi lo)))) u lower upper)))
                     (+ acc (f x))))
                 0.0 pts)))
    (* vol (/ sum (* 1.0 n)))))
