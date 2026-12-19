;; ============================================================================
;; packages/nevergrad/benchmarks.scm — BBOB Benchmarks & Comparison Harness
;; ============================================================================
;;
;; Classic Black-Box Optimization Benchmark (BBOB / Nevergrad) functions
;; accepting either PyTorch Tensors or Scheme lists (all with known global min = 0):
;;   - `bench-sphere`      : sum(x_i^2)
;;   - `bench-ellipsoid`   : sum(10^(6*i/(D-1)) * x_i^2)  (ill-conditioned kappa=1e6!)
;;   - `bench-cigar`       : x_0^2 + 1e6 * sum_{i>0} x_i^2
;;   - `bench-rosenbrock`  : sum(100*(x_{i+1} - x_i^2)^2 + (1 - x_i)^2)  (min at 1)
;;   - `bench-rastrigin`   : 10*D + sum(x_i^2 - 10*cos(2*pi*x_i))        (highly multimodal!)
;;   - `bench-ackley`      : classic multimodal Ackley funnel
;;   - `bench-griewank`    : multimodal product-cosine basin
;;   - `bench-noisy-sphere`: sphere + Gaussian noise N(0, noise-std^2)
;;
;; Plus `benchmark-optimizers` to pit any list of Nevergrad solvers head-to-head!

(define (%ng-to-f64-list x)
  (cond ((tensor? x) ((tensor-to ((x 'detach) 'reshape (list (x 'numel))) 'float64) '->list))
        ((list? x)   (map (lambda (v) (* 1.0 v)) x))
        (else        (list (* 1.0 x)))))

(define (bench-sphere x)
  "Isotropic quadratic bowl `sum(x_i^2)` (global min = 0 at `0`)."
  (let ((xs (%ng-to-f64-list x)))
    (fold-left (lambda (acc v) (+ acc (* v v))) 0.0 xs)))

(define (bench-ellipsoid x)
  "Ill-conditioned ellipsoid `sum(10^(6*i/(D-1)) * x_i^2)` (condition number `10^6`, min = 0 at `0`)."
  (let* ((xs (%ng-to-f64-list x))
         (d  (max 2 (length xs))))
    (let lp ((s xs) (i 0) (acc 0.0))
      (if (null? s) acc
          (let ((w (expt 10.0 (* 6.0 (/ (* 1.0 i) (- d 1.0)))))
                (v (car s)))
            (lp (cdr s) (+ i 1) (+ acc (* w v v))))))))

(define (bench-cigar x)
  "Cigar valley `x_0^2 + 10^4 * sum_{i>0} x_i^2` (min = 0 at `0`)."
  (let ((xs (%ng-to-f64-list x)))
    (+ (* (car xs) (car xs))
       (* 1e4 (fold-left (lambda (acc v) (+ acc (* v v))) 0.0 (cdr xs))))))

(define (bench-rosenbrock x)
  "Non-convex curved banana valley `sum(100*(x_{i+1} - x_i^2)^2 + (1 - x_i)^2)` (min = 0 at `(1, ..., 1)`)."
  (let ((xs (%ng-to-f64-list x)))
    (let lp ((s xs) (acc 0.0))
      (if (or (null? s) (null? (cdr s))) acc
          (let* ((a (car s)) (b (cadr s))
                 (t1 (- b (* a a))) (t2 (- 1.0 a)))
            (lp (cdr s) (+ acc (* 100.0 t1 t1) (* t2 t2))))))))

(define (bench-rastrigin x)
  "Highly multimodal Rastrigin function `10*D + sum(x_i^2 - 10*cos(2*pi*x_i))` (min = 0 at `0`)."
  (let* ((xs (%ng-to-f64-list x))
         (d  (length xs)))
    (+ (* 10.0 d)
       (fold-left (lambda (acc v) (+ acc (- (* v v) (* 10.0 (cos (* 6.283185307179586 v)))))) 0.0 xs))))

(define (bench-ackley x)
  "Multimodal Ackley funnel (min = 0 at `0`)."
  (let* ((xs (%ng-to-f64-list x))
         (d  (max 1.0 (* 1.0 (length xs))))
         (s1 (fold-left (lambda (a v) (+ a (* v v))) 0.0 xs))
         (s2 (fold-left (lambda (a v) (+ a (cos (* 6.283185307179586 v)))) 0.0 xs)))
    (+ (- (* -20.0 (exp (* -0.2 (sqrt (/ s1 d)))))
          (exp (/ s2 d)))
       20.0 (exp 1.0))))

(define (bench-griewank x)
  "Multimodal Griewank function (min = 0 at `0`)."
  (let ((xs (%ng-to-f64-list x)))
    (let lp ((s xs) (i 1) (sm 0.0) (pr 1.0))
      (if (null? s)
          (+ 1.0 (/ sm 4000.0) (- pr))
          (let ((v (car s)))
            (lp (cdr s) (+ i 1) (+ sm (* v v)) (* pr (cos (/ v (sqrt (* 1.0 i)))))))))))

(define (bench-noisy-sphere x . rest)
  "Noisy sphere `sum(x_i^2) + N(0, std^2)` (default `std = 0.5`)."
  (let ((std (if (pair? rest) (* 1.0 (car rest)) 0.5)))
    (+ (bench-sphere x) (* std (%ng-randn)))))

;; ==================== Head-to-Head Multi-Optimizer Comparison ====================

(define (benchmark-optimizers fn param opt-names . opts)
  "Run a list of Nevergrad optimizer names head-to-head on `(fn, param)`!
Options: `'budget 200`, `'seed 42`, `'true-fn #f` (noiseless evaluator for scoring recommendations on noisy objectives!).
Returns list of result dicts sorted by best loss, each with `'name`, `'loss`, `'time-ms`, `'history`, `'recommendation`."
  (let* ((cfg     (%ng-parse-kw opts))
         (bgt     (dict-ref cfg 'budget 200))
         (sd      (dict-ref cfg 'seed 42))
         (true-fn (dict-ref cfg 'true-fn #f))
         (results '()))
    (for-each
      (lambda (oname)
        (seed! sd)
        (let* ((t0  (time-ms))
               (opt (make-optimizer oname param 'budget bgt))
               (rec (opt 'minimize fn))
               (dt  (- (time-ms) t0))
               (ev  (if true-fn (true-fn (rec 'value)) (opt 'best-loss)))
               (d   (make-dict)))
          (dict-set! d 'name           (opt 'name))
          (dict-set! d 'key            oname)
          (dict-set! d 'loss           ev)
          (dict-set! d 'time-ms        dt)
          (dict-set! d 'history        (opt 'history))
          (dict-set! d 'recommendation rec)
          (setq results (cons d results))))
      opt-names)
    (%ng-sort-by (reverse results) (lambda (d) (dict-ref d 'loss)))))

(define (benchmark-report results)
  "Format ranked ASCII comparison table from `(benchmark-optimizers ...)` results."
  (let ((lines (list
                 "Rank | Optimizer           |     Best Loss     |  Time (ms)"
                 "-----+---------------------+-------------------+-----------")))
    (let lp ((xs results) (r 1))
      (when (pair? xs)
        (let* ((d   (car xs))
               (nm  (dict-ref d 'name))
               (l   (dict-ref d 'loss))
               (ms  (/ (round (* (dict-ref d 'time-ms) 10.0)) 10.0))
               (ls  (if (and (> (abs l) 0.0) (< (abs l) 1e-3))
                        (let* ((ex (inexact->exact (floor (/ (log (abs l)) (log 10.0)))))
                               (mn (/ (round (* (/ l (expt 10.0 ex)) 100.0)) 100.0)))
                          (format "~ae~a" mn ex))
                        (format "~a" (/ (round (* l 100000.0)) 100000.0)))))
          (setq lines (append lines (list (format "  ~a  | ~a\t | ~a\t | ~a" r nm ls ms)))))
        (lp (cdr xs) (+ r 1))))
    (string-join lines "\n")))
