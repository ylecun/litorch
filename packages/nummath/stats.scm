;; ============================================================================
;; packages/nummath/stats.scm — Distributions, Hypothesis Tests, KDE & Kalman
;; ============================================================================
;;
;; Provides:
;;   - Distributions (exact PDF/CDF/PPF): `norm-pdf/cdf/ppf`, `t-pdf/cdf/ppf`,
;;     `chi2-pdf/cdf/ppf`, `f-cdf`, `gamma-pdf/cdf`, `beta-pdf/cdf`,
;;     `poisson-pmf/cdf`, `binom-pmf/cdf`
;;   - Descriptive & Correlation: `quantile`, `skewness`, `kurtosis`, `pearson-r`, `spearman-r`
;;   - Hypothesis Tests: `ttest-1samp`, `ttest-ind` (Student & Welch),
;;     `mann-whitney-u`, `chi2-gof`, `ks-1samp`, `anova-1way`
;;   - Nonparametric: `kde-1d`, `bootstrap-ci`
;;   - State-Space Filters & Spectral Analysis: `KalmanFilter` (+ `rts-smooth`),
;;     `ExtendedKalmanFilter`, `UnscentedKalmanFilter`, `welch-psd`, `lomb-scargle`

(define (%st-list x)
  (if (tensor? x) ((tensor-to x 'float64) '->list) (map (lambda (v) (* 1.0 v)) x)))

;; ==================== 1. Exact Probability Distributions ====================

(define (norm-pdf x . rest)
  "Normal PDF N(mu=0, sigma=1)."
  (let* ((mu  (if (pair? rest) (* 1.0 (car rest)) 0.0))
         (sig (if (and (pair? rest) (pair? (cdr rest))) (* 1.0 (cadr rest)) 1.0))
         (z   (/ (- x mu) sig)))
    (/ (exp (* -0.5 (* z z))) (* sig (sqrt (* 2.0 PI))))))

(define (norm-cdf x . rest)
  "Normal CDF Phi((x - mu) / sigma)."
  (let* ((mu  (if (pair? rest) (* 1.0 (car rest)) 0.0))
         (sig (if (and (pair? rest) (pair? (cdr rest))) (* 1.0 (cadr rest)) 1.0))
         (z   (/ (- x mu) (* sig (sqrt 2.0)))))
    (* 0.5 (+ 1.0 (erf z)))))

(define (norm-ppf p . rest)
  "Normal inverse CDF (quantile function) via `erfinv` (~1e-15 precision)."
  (let* ((mu  (if (pair? rest) (* 1.0 (car rest)) 0.0))
         (sig (if (and (pair? rest) (pair? (cdr rest))) (* 1.0 (cadr rest)) 1.0)))
    (+ mu (* sig (sqrt 2.0) (erfinv (- (* 2.0 (* 1.0 p)) 1.0))))))

(define (t-pdf x df)
  "Student's t probability density function with `df` degrees of freedom."
  (let* ((v (* 1.0 df)) (x (* 1.0 x))
         (lg (- (lgamma (* 0.5 (+ v 1.0))) (lgamma (* 0.5 v)) (* 0.5 (log (* v PI))))))
    (* (exp lg) (expt (+ 1.0 (/ (* x x) v)) (* -0.5 (+ v 1.0))))))

(define (t-cdf x df)
  "Exact Student's t CDF via regularized incomplete beta function `betainc`."
  (let* ((v (* 1.0 df)) (x (* 1.0 x))
         (u (/ v (+ v (* x x))))
         (ib (* 0.5 (betainc (* 0.5 v) 0.5 u))))
    (if (>= x 0.0) (- 1.0 ib) ib)))

(define (t-ppf p df)
  "Student's t inverse CDF (quantile) via `brentq` on exact `t-cdf`."
  (let ((p (* 1.0 p)))
    (cond
      ((= p 0.5) 0.0)
      (else
       (let loop ((hi 1.0))
         (if (and (< (t-cdf (- hi) df) p) (> (t-cdf hi df) p))
             (brentq (lambda (x) (- (t-cdf x df) p)) (- hi) hi 'tol 1e-12)
             (loop (* 2.0 hi))))))))

(define (chi2-pdf x df)
  "Chi-squared PDF with `df` degrees of freedom."
  (let ((x (* 1.0 x)) (k (* 0.5 (* 1.0 df))))
    (if (<= x 0.0) 0.0 (exp (- (+ (* (- k 1.0) (log x)) (- (* 0.5 x))) (+ (* k (log 2.0)) (lgamma k)))))))

(define (chi2-cdf x df)
  "Exact Chi-squared CDF via lower incomplete gamma `gammainc(df/2, x/2)`."
  (if (<= x 0.0) 0.0 (gammainc (* 0.5 df) (* 0.5 x))))

(define (chi2-ppf p df)
  "Chi-squared inverse CDF (quantile) via `brentq`."
  (let ((p (* 1.0 p)))
    (let loop ((hi (max 10.0 (* 4.0 df))))
      (if (> (chi2-cdf hi df) p)
          (brentq (lambda (x) (- (chi2-cdf x df) p)) 0.0 hi 'tol 1e-11)
          (loop (* 2.0 hi))))))

(define (f-cdf x d1 d2)
  "Exact Fisher-Snedecor F-distribution CDF via `betainc`."
  (let ((x (* 1.0 x)) (a (* 1.0 d1)) (b (* 1.0 d2)))
    (if (<= x 0.0) 0.0 (betainc (* 0.5 a) (* 0.5 b) (/ (* a x) (+ (* a x) b))))))

(define (gamma-pdf x shape . rest)
  "Gamma PDF with `shape` (alpha) and optional `scale` (theta=1.0)."
  (let ((sc (if (pair? rest) (* 1.0 (car rest)) 1.0)) (a (* 1.0 shape)) (x (* 1.0 x)))
    (if (<= x 0.0) 0.0 (exp (- (+ (* (- a 1.0) (log x)) (- (/ x sc))) (+ (* a (log sc)) (lgamma a)))))))

(define (gamma-cdf x shape . rest)
  "Exact Gamma CDF via `gammainc(shape, x/scale)`."
  (let ((sc (if (pair? rest) (* 1.0 (car rest)) 1.0)))
    (if (<= x 0.0) 0.0 (gammainc shape (/ (* 1.0 x) sc)))))

(define (beta-pdf x a b)
  "Beta PDF on `(0, 1)`."
  (if (or (<= x 0.0) (>= x 1.0)) 0.0
      (exp (- (+ (* (- a 1.0) (log x)) (* (- b 1.0) (log (- 1.0 x)))) (betaln a b)))))

(define (beta-cdf x a b) "Exact Beta CDF `betainc(a, b, x)`." (betainc a b x))

(define (poisson-pmf k lam)
  "Poisson PMF P(X = k) for integer k >= 0."
  (if (< k 0) 0.0 (exp (- (* k (log lam)) lam (lgamma (+ k 1.0))))))

(define (poisson-cdf k lam)
  "Exact Poisson CDF P(X <= k) = Q(k+1, lam)."
  (if (< k 0) 0.0 (gammaincc (+ (floor k) 1.0) lam)))

(define (binom-pmf k n p)
  "Binomial PMF C(n, k) p^k (1-p)^(n-k)."
  (if (or (< k 0) (> k n)) 0.0
      (* (binom n k) (expt p k) (expt (- 1.0 p) (- n k)))))

(define (binom-cdf k n p)
  "Exact Binomial CDF P(X <= k) via `betainc`."
  (cond ((< k 0) 0.0)
        ((>= k n) 1.0)
        (else (- 1.0 (betainc (+ (floor k) 1.0) (- n (floor k)) p)))))

;; ==================== 2. Descriptive Statistics, Correlations & Hypothesis Tests ====================

(define (%st-sort-nums xs)
  (let ((v (list->vector xs)) (n (length xs)))
    ;; Simple insertion/merge sort on vector for deterministic float64 sorting
    (define (msort lst)
      (let ((len (length lst)))
        (if (<= len 1)
            lst
            (let* ((mid (quotient len 2))
                   (left (let lp ((i 0) (s lst) (a '())) (if (>= i mid) (reverse a) (lp (+ i 1) (cdr s) (cons (car s) a)))))
                   (right (let lp ((i 0) (s lst)) (if (>= i mid) s (lp (+ i 1) (cdr s)))))
                   (sl (msort left)) (sr (msort right)))
              (let merge ((a sl) (b sr) (acc '()))
                (cond ((null? a) (append (reverse acc) b))
                      ((null? b) (append (reverse acc) a))
                      ((<= (car a) (car b)) (merge (cdr a) b (cons (car a) acc)))
                      (else (merge a (cdr b) (cons (car b) acc)))))))))
    (msort xs)))

(define (quantile xs q)
  "Linear-interpolated empirical quantile `q in [0, 1]` of list or tensor `xs`."
  (let* ((s   (list->vector (%st-sort-nums (%st-list xs))))
         (n   (vector-length s))
         (pos (* (* 1.0 q) (- n 1)))
         (lo  (inexact->exact (floor pos)))
         (hi  (min (- n 1) (+ lo 1)))
         (f   (- pos lo)))
    (+ (* (- 1.0 f) (vector-ref s lo)) (* f (vector-ref s hi)))))

(define (pearson-r x y)
  "Pearson correlation coefficient and two-sided p-value: returns dict `'r`, `'p-value`."
  (let* ((xt (if (tensor? x) (tensor-to x 'float64) (tensor x 'dtype 'float64)))
         (yt (if (tensor? y) (tensor-to y 'float64) (tensor y 'dtype 'float64)))
         (n  (xt 'numel))
         (dx (- xt (tensor-mean xt)))
         (dy (- yt (tensor-mean yt)))
         (r  (/ ((tensor-dot dx dy) 'item)
                (sqrt (* ((tensor-dot dx dx) 'item) ((tensor-dot dy dy) 'item)))))
         (df (- n 2))
         (t  (if (>= (abs r) 1.0) 1e12 (* r (sqrt (/ (* 1.0 df) (max 1e-15 (- 1.0 (* r r))))))))
         (pv (* 2.0 (- 1.0 (t-cdf (abs t) df))))
         (d  (make-dict)))
    (dict-set! d 'r r) (dict-set! d 'p-value pv) d))

(define (%st-ranks xs)
  "Average ranks (1-based, ties averaged) for Spearman / Mann-Whitney."
  (let* ((n (length xs))
         (indexed (let lp ((i 0) (s xs) (a '())) (if (null? s) (reverse a) (lp (+ i 1) (cdr s) (cons (cons (car s) i) a)))))
         (sorted  (let msort ((lst indexed))
                    (let ((len (length lst)))
                      (if (<= len 1) lst
                          (let* ((mid (quotient len 2))
                                 (l (let lp ((i 0) (s lst) (a '())) (if (>= i mid) (reverse a) (lp (+ i 1) (cdr s) (cons (car s) a)))))
                                 (r (let lp ((i 0) (s lst)) (if (>= i mid) s (lp (+ i 1) (cdr s))))))
                            (let merge ((a (msort l)) (b (msort r)) (acc '()))
                              (cond ((null? a) (append (reverse acc) b))
                                    ((null? b) (append (reverse acc) a))
                                    ((<= (caar a) (caar b)) (merge (cdr a) b (cons (car a) acc)))
                                    (else (merge a (cdr b) (cons (car b) acc))))))))))
         (sv (list->vector sorted))
         (rk (make-vector n 0.0)))
    (let lp ((i 0))
      (when (< i n)
        (let ((v (car (vector-ref sv i))))
          (let find-end ((j (+ i 1)))
            (if (and (< j n) (= (car (vector-ref sv j)) v))
                (find-end (+ j 1))
                (let ((avg-r (* 0.5 (+ (+ i 1) j))))
                  (for* (k i j) (vector-set! rk (cdr (vector-ref sv k)) avg-r))
                  (lp j)))))))
    (vector->list rk)))

(define (spearman-r x y)
  "Spearman rank correlation coefficient and two-sided p-value."
  (pearson-r (%st-ranks (%st-list x)) (%st-ranks (%st-list y))))

(define (ttest-1samp x popmean)
  "One-sample Student's t-test against `popmean`. Returns dict `'statistic`, `'p-value`, `'df`."
  (let* ((xs  (%st-list x))
         (n   (length xs))
         (m   (/ (fold-left + 0.0 xs) n))
         (s2  (/ (fold-left (lambda (a v) (+ a (* (- v m) (- v m)))) 0.0 xs) (- n 1)))
         (t   (/ (- m (* 1.0 popmean)) (sqrt (/ s2 n))))
         (df  (- n 1))
         (pv  (* 2.0 (- 1.0 (t-cdf (abs t) df))))
         (d   (make-dict)))
    (dict-set! d 'statistic t) (dict-set! d 'p-value pv) (dict-set! d 'df df) d))

(define (ttest-ind x y . rest)
  "Two-sample t-test (Welch by default; pass `'equal-var? #t` for pooled Student's t). Returns dict `'statistic`, `'p-value`, `'df`."
  (let* ((eq-var? (and (pair? rest) (eq? (car rest) 'equal-var?) (cadr rest)))
         (xs (%st-list x)) (ys (%st-list y))
         (nx (length xs))  (ny (length ys))
         (mx (/ (fold-left + 0.0 xs) nx))
         (my (/ (fold-left + 0.0 ys) ny))
         (vx (/ (fold-left (lambda (a v) (+ a (* (- v mx) (- v mx)))) 0.0 xs) (- nx 1)))
         (vy (/ (fold-left (lambda (a v) (+ a (* (- v my) (- v my)))) 0.0 ys) (- ny 1)))
         (se (if eq-var?
                 (let ((sp2 (/ (+ (* (- nx 1) vx) (* (- ny 1) vy)) (+ nx ny -2))))
                   (sqrt (* sp2 (+ (/ 1.0 nx) (/ 1.0 ny)))))
                 (sqrt (+ (/ vx nx) (/ vy ny)))))
         (df (if eq-var?
                 (+ nx ny -2.0)
                 (/ (expt (+ (/ vx nx) (/ vy ny)) 2)
                    (+ (/ (expt (/ vx nx) 2) (- nx 1)) (/ (expt (/ vy ny) 2) (- ny 1))))))
         (t  (/ (- mx my) se))
         (pv (* 2.0 (- 1.0 (t-cdf (abs t) df))))
         (d  (make-dict)))
    (dict-set! d 'statistic t) (dict-set! d 'p-value pv) (dict-set! d 'df df) d))

(define (mann-whitney-u x y)
  "Two-sided Mann-Whitney U nonparametric rank-sum test (normal approximation with continuity correction)."
  (let* ((xs (%st-list x)) (ys (%st-list y))
         (nx (length xs))  (ny (length ys))
         (rks (%st-ranks (append xs ys)))
         (rx (let lp ((i 0) (s rks) (a 0.0)) (if (>= i nx) a (lp (+ i 1) (cdr s) (+ a (car s))))))
         (u1 (- rx (* 0.5 nx (+ nx 1))))
         (mu (* 0.5 nx ny))
         (sig (sqrt (/ (* nx ny (+ nx ny 1.0)) 12.0)))
         (z  (/ (max 0.0 (- (abs (- u1 mu)) 0.5)) sig))
         (pv (* 2.0 (- 1.0 (norm-cdf z))))
         (d  (make-dict)))
    (dict-set! d 'statistic u1) (dict-set! d 'z z) (dict-set! d 'p-value pv) d))

(define (chi2-gof observed expected)
  "Pearson Chi-squared goodness-of-fit test returning dict `'statistic`, `'p-value`, `'df`."
  (let* ((obs (%st-list observed)) (expv (%st-list expected))
         (stat (fold-left (lambda (acc p) (+ acc (/ (expt (- (car p) (cdr p)) 2) (cdr p))))
                          0.0 (map cons obs expv)))
         (df (- (length obs) 1))
         (pv (- 1.0 (chi2-cdf stat df)))
         (d  (make-dict)))
    (dict-set! d 'statistic stat) (dict-set! d 'p-value pv) (dict-set! d 'df df) d))

(define (ks-1samp x cdf-fn)
  "One-sample Kolmogorov-Smirnov test comparing empirical sample `x` against continuous `cdf-fn`.
Returns dict `'statistic` (D) and asymptotic `'p-value`."
  (let* ((s  (%st-sort-nums (%st-list x)))
         (n  (length s))
         (D  (let lp ((i 0) (xs s) (dmax 0.0))
               (if (null? xs)
                   dmax
                   (let* ((f  (cdf-fn (car xs)))
                          (d1 (abs (- (/ (+ i 1.0) n) f)))
                          (d2 (abs (- f (/ (* 1.0 i) n)))))
                     (lp (+ i 1) (cdr xs) (max dmax d1 d2))))))
         ;; Stephens/Marsaglia asymptotic Kolmogorov survival function
         (en (sqrt (* 1.0 n)))
         (lam (* (+ en 0.12 (/ 0.11 en)) D))
         (pv (min 1.0 (max 0.0
               (* 2.0 (let lp ((k 1) (sgn 1.0) (acc 0.0))
                        (if (> k 50)
                            acc
                            (let ((term (* sgn (exp (* -2.0 k k lam lam)))))
                              (if (< (abs term) 1e-15) (+ acc term) (lp (+ k 1) (- sgn) (+ acc term))))))))))
         (d  (make-dict)))
    (dict-set! d 'statistic D) (dict-set! d 'p-value pv) d))

(define (anova-1way groups)
  "One-way ANOVA F-test across a list of sample groups. Returns dict `'statistic` (F), `'p-value`, `'df-between`, `'df-within`."
  (let* ((gs   (map %st-list groups))
         (k    (length gs))
         (all  (apply append gs))
         (N    (length all))
         (gm   (/ (fold-left + 0.0 all) N))
         (ssb  (fold-left (lambda (acc g)
                            (let ((mg (/ (fold-left + 0.0 g) (length g))))
                              (+ acc (* (length g) (expt (- mg gm) 2)))))
                          0.0 gs))
         (ssw  (fold-left (lambda (acc g)
                            (let ((mg (/ (fold-left + 0.0 g) (length g))))
                              (+ acc (fold-left (lambda (a v) (+ a (expt (- v mg) 2))) 0.0 g))))
                          0.0 gs))
         (dfb  (- k 1))
         (dfw  (- N k))
         (F    (/ (/ ssb dfb) (/ ssw dfw)))
         (pv   (- 1.0 (f-cdf F dfb dfw)))
         (d    (make-dict)))
    (dict-set! d 'statistic F) (dict-set! d 'p-value pv)
    (dict-set! d 'df-between dfb) (dict-set! d 'df-within dfw) d))

;; ==================== 3. Nonparametric KDE & Bootstrap ====================

(define (kde-1d samples xgrid . rest)
  "Gaussian Kernel Density Estimation on `xgrid` with Silverman's bandwidth rule (or explicit `'bw h`)."
  (let* ((st  (if (tensor? samples) (tensor-to samples 'float64) (tensor samples 'dtype 'float64)))
         (gt  (if (tensor? xgrid)   (tensor-to xgrid   'float64) (tensor xgrid   'dtype 'float64)))
         (n   (st 'numel))
         (sd  ((tensor-std st) 'item))
         (bw  (if (and (pair? rest) (eq? (car rest) 'bw))
                  (* 1.0 (cadr rest))
                  (* 1.06 sd (expt (* 1.0 n) -0.2))))
         (diff (/ (- (gt 'unsqueeze 1) (st 'unsqueeze 0)) bw))
         (kern (/ (exp (* -0.5 (* diff diff))) (* bw (sqrt (* 2.0 PI))))))
    (tensor-mean kern 1)))

(define (bootstrap-ci samples stat-fn . rest)
  "Percentile bootstrap confidence interval for `(stat-fn resample-tensor)`.
Options: `'n-boot 500`, `'alpha 0.05`. Returns dict `'estimate`, `'low`, `'high`, `'se`."
  (let ((n-boot 500) (alpha 0.05))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'n-boot) (setq n-boot (cadr xs)))
              ((eq? (car xs) 'alpha)  (setq alpha  (cadr xs))))
        (lp (cddr xs))))
    (let* ((st   (if (tensor? samples) (tensor-to samples 'float64) (tensor samples 'dtype 'float64)))
           (n    (st 'numel))
           (est  (stat-fn st))
           (vals '()))
      (for* (_i 0 n-boot)
        (let* ((idx (tensor-randint 0 n (list n)))
               (res (tensor-index-select st 0 idx)))
          (setq vals (cons (stat-fn res) vals))))
      (let* ((vt (tensor vals 'dtype 'float64))
             (d  (make-dict)))
        (dict-set! d 'estimate est)
        (dict-set! d 'low      (quantile vals (* 0.5 alpha)))
        (dict-set! d 'high     (quantile vals (- 1.0 (* 0.5 alpha))))
        (dict-set! d 'se       ((tensor-std vt) 'item))
        d))))

;; ==================== 4. Kalman Filter, RTS Smoother, EKF & UKF ====================

(define-class KalmanFilter ()
  "Linear-Gaussian Kalman Filter + Rauch-Tung-Striebel (RTS) Optimal Smoother!
State model: `x_{k+1} = F x_k + B u_k + w_k` (cov Q), `z_k = H x_k + v_k` (cov R).
Usage: `(KalmanFilter F H Q R x0 P0)`."
  (fields F H Q R x P)
  (constructor (F0 H0 Q0 R0 x0 P0)
    (setq F (tensor-to F0 'float64) H (tensor-to H0 'float64)
          Q (tensor-to Q0 'float64) R (tensor-to R0 'float64)
          x (tensor-to x0 'float64) P (tensor-to P0 'float64)))

  (method (predict! . rest)
    (let ((ctrl (if (pair? rest) (car rest) #f)))
      (setq x (if ctrl (+ (tensor-mv F x) ctrl) (tensor-mv F x))
            P (+ (tensor-matmul F (tensor-matmul P (F 't))) Q))
      (cons x P)))

  (method (update! z)
    (let* ((zt (tensor-to z 'float64))
           (y  (- zt (tensor-mv H x)))
           (S  (+ (tensor-matmul H (tensor-matmul P (H 't))) R))
           (K  (tensor-matmul P (tensor-matmul (H 't) (linalg-inv S))))
           (I  (tensor-eye (x 'numel) 'dtype 'float64))
           (IK (- I (tensor-matmul K H))))
      (setq x (+ x (tensor-mv K y))
            ;; Joseph stabilized covariance update
            P (+ (tensor-matmul IK (tensor-matmul P (IK 't)))
                 (tensor-matmul K (tensor-matmul R (K 't)))))
      (cons x P)))

  (method (filter-seq zs)
    "Filter a list/tensor of observations `zs` ([T, m]). Returns dict `'means`, `'covs`, `'pred-means`, `'pred-covs`."
    (let ((T (if (tensor? zs) (car (zs 'shape)) (length zs)))
          (ms '()) (ps '()) (pms '()) (pps '()))
      (for* (t 0 T)
        (let* ((pr (self 'predict!))
               (zt (if (tensor? zs) (zs [t :]) (list-ref zs t)))
               (up (self 'update! zt)))
          (setq pms (cons (car pr) pms) pps (cons (cdr pr) pps)
                ms  (cons (car up) ms)  ps  (cons (cdr up) ps))))
      (let ((d (make-dict)))
        (dict-set! d 'means      (tensor-stack (reverse ms) 0))
        (dict-set! d 'covs       (tensor-stack (reverse ps) 0))
        (dict-set! d 'pred-means (tensor-stack (reverse pms) 0))
        (dict-set! d 'pred-covs  (tensor-stack (reverse pps) 0))
        d)))

  (method (rts-smooth filt-res)
    "Rauch-Tung-Striebel (RTS) backward fixed-interval smoother from `filter-seq` result!
Returns dict `'means` and `'covs`."
    (let* ((ms  (dict-ref filt-res 'means))
           (ps  (dict-ref filt-res 'covs))
           (pms (dict-ref filt-res 'pred-means))
           (pps (dict-ref filt-res 'pred-covs))
           (T   (car (ms 'shape)))
           (sm  (make-vector T #f))
           (sp  (make-vector T #f)))
      (vector-set! sm (- T 1) (ms [(- T 1) :]))
      (vector-set! sp (- T 1) (ps [(- T 1) : :]))
      (let loop ((k (- T 2)))
        (when (>= k 0)
          (let* ((Pk  (ps [k : :]))
                 (Pkp (pps [(+ k 1) : :]))
                 (C   (tensor-matmul Pk (tensor-matmul (F 't) (linalg-inv Pkp))))
                 (xm  (+ (ms [k :]) (tensor-mv C (- (vector-ref sm (+ k 1)) (pms [(+ k 1) :])))))
                 (Pm  (+ Pk (tensor-matmul C (tensor-matmul (- (vector-ref sp (+ k 1)) Pkp) (C 't))))))
            (vector-set! sm k xm)
            (vector-set! sp k Pm)
            (loop (- k 1)))))
      (let ((d (make-dict)))
        (dict-set! d 'means (tensor-stack (vector->list sm) 0))
        (dict-set! d 'covs  (tensor-stack (vector->list sp) 0))
        d))))

(define-class ExtendedKalmanFilter ()
  "Extended Kalman Filter (EKF) for nonlinear dynamics `f(x)` and measurement `h(x)` with automatic Jacobians!"
  (fields f-fn h-fn Q R x P)
  (constructor (f h Q0 R0 x0 P0)
    (setq f-fn f h-fn h
          Q (tensor-to Q0 'float64) R (tensor-to R0 'float64)
          x (tensor-to x0 'float64) P (tensor-to P0 'float64)))

  (method (predict!)
    (let ((F (%rt-num-jacobian f-fn x 1e-6)))
      (setq x (tensor-to (f-fn x) 'float64)
            P (+ (tensor-matmul F (tensor-matmul P (F 't))) Q))
      (cons x P)))

  (method (update! z)
    (let* ((zt (tensor-to z 'float64))
           (H  (%rt-num-jacobian h-fn x 1e-6))
           (y  (- zt (tensor-to (h-fn x) 'float64)))
           (S  (+ (tensor-matmul H (tensor-matmul P (H 't))) R))
           (K  (tensor-matmul P (tensor-matmul (H 't) (linalg-inv S))))
           (I  (tensor-eye (x 'numel) 'dtype 'float64)))
      (setq x (+ x (tensor-mv K y))
            P (tensor-matmul (- I (tensor-matmul K H)) P))
      (cons x P))))

(define-class UnscentedKalmanFilter ()
  "Unscented Kalman Filter (UKF) using Merwe Scaled Sigma Points (no Jacobians required, 3rd-order Gaussian accuracy!)."
  (fields f-fn h-fn Q R x P alpha beta kappa)
  (constructor (f h Q0 R0 x0 P0 . rest)
    (setq f-fn f h-fn h
          Q (tensor-to Q0 'float64) R (tensor-to R0 'float64)
          x (tensor-to x0 'float64) P (tensor-to P0 'float64)
          alpha 0.1 beta 2.0 kappa 0.0))

  (method (%sigma-points mean cov)
    (let* ((n   (mean 'numel))
           (lam (- (* alpha alpha (+ n kappa)) n))
           (L   (linalg-cholesky (+ (* (+ n lam) (* 0.5 (+ cov (cov 't))))
                                    (* 1e-12 (tensor-eye n 'dtype 'float64)))))
           (pts (list mean))
           (wm  (list (/ lam (+ n lam))))
           (wc  (list (+ (/ lam (+ n lam)) (- 1.0 (* alpha alpha)) beta)))
           (w   (/ 0.5 (+ n lam))))
      (for* (i 0 n)
        (let ((col (L [: i])))
          (setq pts (append pts (list (+ mean col) (- mean col)))
                wm  (append wm  (list w w))
                wc  (append wc  (list w w)))))
      (list pts wm wc)))

  (method (predict!)
    (let* ((sp  (self '%sigma-points x P))
           (pts (car sp)) (wm (cadr sp)) (wc (caddr sp))
           (yp  (map (lambda (p) (tensor-to (f-fn p) 'float64)) pts))
           (xm  (fold-left (lambda (a pw) (+ a (* (cdr pw) (car pw))))
                           (tensor-zeros-like x) (map cons yp wm)))
           (Pm  (fold-left (lambda (a pw)
                             (let ((d (- (car pw) xm)))
                               (+ a (* (cdr pw) (tensor-outer d d)))))
                           Q (map cons yp wc))))
      (setq x xm P (* 0.5 (+ Pm (Pm 't))))
      (cons x P)))

  (method (update! z)
    (let* ((zt  (tensor-to z 'float64))
           (sp  (self '%sigma-points x P))
           (pts (car sp)) (wm (cadr sp)) (wc (caddr sp))
           (zp  (map (lambda (p) (tensor-to (h-fn p) 'float64)) pts))
           (zm  (fold-left (lambda (a pw) (+ a (* (cdr pw) (car pw))))
                           (tensor-zeros-like zt) (map cons zp wm)))
           (S   (fold-left (lambda (a pw)
                             (let ((d (- (car pw) zm)))
                               (+ a (* (cdr pw) (tensor-outer d d)))))
                           R (map cons zp wc)))
           (Pxz (fold-left (lambda (a triple)
                             (+ a (* (caddr triple) (tensor-outer (- (car triple) x) (- (cadr triple) zm)))))
                           (tensor-zeros (list (x 'numel) (zt 'numel)) 'dtype 'float64)
                           (map list pts zp wc)))
           (K   (tensor-matmul Pxz (linalg-inv S))))
      (setq x (+ x (tensor-mv K (- zt zm)))
            P (- P (tensor-matmul K (tensor-matmul S (K 't))))
            P (* 0.5 (+ P (P 't))))
      (cons x P))))

;; ==================== 5. Spectral Estimation (`welch-psd`, `lomb-scargle`) ====================

(define (welch-psd x fs . rest)
  "Welch's averaged periodogram PSD estimator (Hann window, 50% overlap).
Options: `'nperseg 256`. Returns dict `'freqs` and `'psd`."
  (let* ((xt (if (tensor? x) (tensor-to x 'float64) (tensor x 'dtype 'float64)))
         (n  (xt 'numel))
         (nseg (min n (if (and (pair? rest) (eq? (car rest) 'nperseg)) (cadr rest) 256)))
         (hop  (max 1 (quotient nseg 2)))
         (k    (tensor-arange 0 nseg 1 'dtype 'float64))
         (win  (* 0.5 (- 1.0 (cos (/ (* 2.0 PI k) (- nseg 1.0))))))
         (wnrm ((tensor-dot win win) 'item))
         (nbin (+ (quotient nseg 2) 1))
         (acc  (tensor-zeros (list nbin) 'dtype 'float64))
         (cnt  0))
    (let loop ((st 0))
      (when (<= (+ st nseg) n)
        (let* ((seg (- (xt [st:(+ st nseg)]) (tensor-mean (xt [st:(+ st nseg)]))))
               (F   (fft-rfft (* seg win)))
               (p   (* (tensor-abs F) (tensor-abs F))))
          (setq acc (+ acc p) cnt (+ cnt 1))
          (loop (+ st hop)))))
    (let* ((psd   (/ acc (* (max 1 cnt) (* 1.0 fs) wnrm)))
           (freqs (* (/ (* 1.0 fs) nseg) (tensor-arange 0 nbin 1 'dtype 'float64)))
           (d     (make-dict)))
      (dict-set! d 'freqs freqs) (dict-set! d 'psd psd) d)))

(define (lomb-scargle t y freqs)
  "Lomb-Scargle periodogram for UNEVENLY sampled time series `(t, y)` evaluated at angular frequencies `freqs` (rad/s)."
  (let* ((tt (if (tensor? t) (tensor-to t 'float64) (tensor t 'dtype 'float64)))
         (yt (if (tensor? y) (tensor-to y 'float64) (tensor y 'dtype 'float64)))
         (yc (- yt (tensor-mean yt)))
         (fs (if (tensor? freqs) (freqs '->list) freqs))
         (ps '()))
    (for-each
      (lambda (w)
        (let* ((wt2 (* (* 2.0 w) tt))
               (tau (/ (atan2 ((tensor-sum (sin wt2)) 'item) ((tensor-sum (cos wt2)) 'item)) (* 2.0 w)))
               (arg (* w (- tt tau)))
               (c   (cos arg)) (s (sin arg))
               (yc-c ((tensor-dot yc c) 'item))
               (yc-s ((tensor-dot yc s) 'item))
               (cc   ((tensor-dot c c) 'item))
               (ss   ((tensor-dot s s) 'item)))
          (setq ps (cons (* 0.5 (+ (/ (* yc-c yc-c) (max 1e-15 cc))
                                   (/ (* yc-s yc-s) (max 1e-15 ss)))) ps))))
      fs)
    (tensor (reverse ps) 'dtype 'float64)))
