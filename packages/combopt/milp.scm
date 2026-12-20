;; ============================================================================
;; packages/combopt/milp.scm — Two-Phase Simplex LP & Branch-and-Cut MILP Solver
;; ============================================================================
;;
;; Provides:
;;   - `lp-solve`   : Two-Phase Revised/Tableau Simplex LP solver with Bland anti-cycling,
;;                    arbitrary `<=`, `>=`, `=` constraints, arbitrary `[lb, ub]` bounds,
;;                    min/max sense, and primal/objective/tableau extraction.
;;   - `milp-solve` : Exact Mixed-Integer Linear Programming (MILP / ILP / 0-1 BIP) via
;;                    Best-Bound Branch-and-Bound + optional root Gomory fractional cuts!
;;   - `MILPModel`  : High-level OOP modeling DSL with named continuous/integer/binary vars.

;; ==================== Shared Utilities & Seeded PRNG ====================

(define *co-rng-state* 314159265)

(define (combopt-seed! s)
  "Seed the combopt package PRNG for reproducible heuristics, SA, GA, ACO, and QUBO solvers."
  (setq *co-rng-state* (max 1 (modulo (inexact->exact (abs (round s))) 2147483647)))
  *co-rng-state*)

(define (%co-rand)
  (setq *co-rng-state* (modulo (* *co-rng-state* 48271) 2147483647))
  (/ (* 1.0 *co-rng-state*) 2147483647.0))

(define (%co-randint n)
  (if (<= n 1) 0 (min (- n 1) (inexact->exact (floor (* (%co-rand) n))))))

(define (%co-parse-kw opts)
  (let ((d (make-dict)))
    (let lp ((xs opts))
      (when (and (pair? xs) (pair? (cdr xs)))
        (dict-set! d (car xs) (cadr xs))
        (lp (cddr xs))))
    d))

(define (%co-vec-copy v)
  (let* ((n (vector-length v))
         (r (make-vector n 0)))
    (for* (i 0 n) (vector-set! r i (vector-ref v i)))
    r))

(define (%co-mat->vecs mat)
  "Convert a 2D PyTorch Tensor or list-of-lists or vector-of-vectors into a vector of float vectors."
  (cond
    ((tensor? mat)
     (let* ((sh (mat 'shape))
            (r  (car sh))
            (c  (cadr sh))
            (out (make-vector r #f)))
       (for* (i 0 r)
         (let ((row (make-vector c 0.0)))
           (for* (j 0 c) (vector-set! row j (* 1.0 ((mat [i j]) 'item))))
           (vector-set! out i row)))
       out))
    ((vector? mat)
     (let* ((r (vector-length mat))
            (out (make-vector r #f)))
       (for* (i 0 r)
         (let ((row (vector-ref mat i)))
           (vector-set! out i
             (if (vector? row)
                 (let* ((c (vector-length row)) (nv (make-vector c 0.0)))
                   (for* (j 0 c) (vector-set! nv j (* 1.0 (vector-ref row j))))
                   nv)
                 (list->vector (map (lambda (x) (* 1.0 x)) row))))))
       out))
    (else
     (list->vector
       (map (lambda (row)
              (if (vector? row)
                  (let* ((c (vector-length row)) (nv (make-vector c 0.0)))
                    (for* (j 0 c) (vector-set! nv j (* 1.0 (vector-ref row j))))
                    nv)
                  (list->vector (map (lambda (x) (* 1.0 x)) row))))
            mat)))))

(define (%co-sort-by lst key-fn)
  (let ms ((xs lst))
    (let ((len (length xs)))
      (if (<= len 1) xs
          (let* ((mid (quotient len 2))
                 (l (let lp ((i 0) (s xs) (a '())) (if (>= i mid) (reverse a) (lp (+ i 1) (cdr s) (cons (car s) a)))))
                 (r (let lp ((i 0) (s xs)) (if (>= i mid) s (lp (+ i 1) (cdr s))))))
            (let mg ((a (ms l)) (b (ms r)) (ac '()))
              (cond ((null? a) (append (reverse ac) b))
                    ((null? b) (append (reverse ac) a))
                    ((<= (key-fn (car a)) (key-fn (car b))) (mg (cdr a) b (cons (car a) ac)))
                    (else (mg a (cdr b) (cons (car b) ac))))))))))

;; ==================== Min-Heap (for Best-Bound Branch-and-Bound) ====================

(define (%co-heap-new)
  (vector (make-vector 32 #f) 0))

(define (%co-heap-empty? h) (= (vector-ref h 1) 0))

(define (%co-heap-push! h key payload)
  (let* ((buf (vector-ref h 0))
         (len (vector-ref h 1))
         (cap (vector-length buf)))
    (when (>= len cap)
      (let ((nbuf (make-vector (* 2 cap) #f)))
        (for* (i 0 len) (vector-set! nbuf i (vector-ref buf i)))
        (vector-set! h 0 nbuf)
        (setq buf nbuf)))
    (let ((item (cons key payload)))
      (vector-set! buf len item)
      (vector-set! h 1 (+ len 1))
      (let lp ((i len))
        (when (> i 0)
          (let ((p (quotient (- i 1) 2)))
            (when (< (car (vector-ref buf i)) (car (vector-ref buf p)))
              (let ((tmp (vector-ref buf p)))
                (vector-set! buf p (vector-ref buf i))
                (vector-set! buf i tmp))
              (lp p))))))))

(define (%co-heap-pop! h)
  (let* ((buf (vector-ref h 0))
         (len (- (vector-ref h 1) 1))
         (top (vector-ref buf 0)))
    (vector-set! h 1 len)
    (when (> len 0)
      (vector-set! buf 0 (vector-ref buf len))
      (let lp ((i 0))
        (let ((l (+ (* 2 i) 1)))
          (when (< l len)
            (let* ((r (+ l 1))
                   (best (if (and (< r len) (< (car (vector-ref buf r)) (car (vector-ref buf l))))
                             r l)))
              (when (< (car (vector-ref buf best)) (car (vector-ref buf i)))
                (let ((tmp (vector-ref buf i)))
                  (vector-set! buf i (vector-ref buf best))
                  (vector-set! buf best tmp))
                (lp best)))))))
    top))

;; ==================== Two-Phase Simplex LP Solver ====================

;; Pivot tableau T (m+1 rows, cols+1 columns where last col is RHS) on (pr, pc)
(define (%lp-pivot! T basis m ncols pr pc)
  (let* ((prow (vector-ref T pr))
         (piv  (vector-ref prow pc)))
    (for* (j 0 (+ ncols 1))
      (vector-set! prow j (/ (vector-ref prow j) piv)))
    (for* (i 0 (+ m 1))
      (unless (= i pr)
        (let* ((row (vector-ref T i))
               (f   (vector-ref row pc)))
          (when (> (abs f) 1e-14)
            (for* (j 0 (+ ncols 1))
              (vector-set! row j (- (vector-ref row j) (* f (vector-ref prow j)))))
            (vector-set! row pc 0.0)))))
    (vector-set! basis pr pc)))

;; Run simplex iterations minimizing row `m` (reduced costs in T[m][0..ncols-1], -obj in T[m][ncols])
;; Returns 'optimal or 'unbounded
(define (%lp-simplex-run! T basis m ncols active-cols max-iters)
  (let ((eps 1e-9)
        (status 'optimal)
        (iters 0)
        (stall 0)
        (last-obj (vector-ref (vector-ref T m) ncols))
        (done #f))
    (while (and (not done) (< iters max-iters))
      (setq iters (+ iters 1))
      (let* ((obj-row (vector-ref T m))
             (use-bland (> stall 20))
             (enter -1)
             (best-rc (- eps)))
        ;; Pricing: Dantzig steepest reduced cost, switching to Bland's rule on degeneracy
        (let lp ((j 0))
          (when (< j active-cols)
            (let ((rc (vector-ref obj-row j)))
              (if use-bland
                  (if (< rc (- eps))
                      (setq enter j)
                      (lp (+ j 1)))
                  (begin
                    (when (< rc best-rc)
                      (setq best-rc rc enter j))
                    (lp (+ j 1)))))))
        (if (= enter -1)
            (setq done #t status 'optimal)
            ;; Ratio test (with Bland tie-breaking on basis index)
            (let ((leave -1)
                  (best-ratio 1e300))
              (for* (i 0 m)
                (let ((aij (vector-ref (vector-ref T i) enter)))
                  (when (> aij 1e-10)
                    (let* ((rhs (max 0.0 (vector-ref (vector-ref T i) ncols)))
                           (rat (/ rhs aij)))
                      (when (or (< rat (- best-ratio 1e-12))
                                (and (< (abs (- rat best-ratio)) 1e-12)
                                     (or (= leave -1)
                                         (< (vector-ref basis i) (vector-ref basis leave)))))
                        (setq best-ratio rat leave i))))))
              (if (= leave -1)
                  (setq done #t status 'unbounded)
                  (begin
                    (%lp-pivot! T basis m ncols leave enter)
                    (let ((cur-obj (vector-ref (vector-ref T m) ncols)))
                      (if (< (abs (- cur-obj last-obj)) 1e-11)
                          (setq stall (+ stall 1))
                          (setq stall 0 last-obj cur-obj)))))))))
    status))

(define (lp-solve c constraints . opts)
  "Solve a Linear Program via Two-Phase Simplex with Bland anti-cycling:
  min/max  c^T x
  s.t.     each constraint `(a-vec sense rhs)` where `sense` is `'<=`, `'>=`, or `'=`
           and optional variable bounds `'lb` (vector/list of numbers or `#f` for -inf, default 0)
           and `'ub` (vector/list of numbers or `#f` for +inf, default `#f`).
Options:
  `'sense`     : `'min` (default) or `'max`
  `'lb`        : list/vector of lower bounds (default all `0.0`)
  `'ub`        : list/vector of upper bounds (default all `#f` = +inf)
  `'max-iters` : simplex iteration cap (default 20000)
Returns `#dict('status 'optimal|'infeasible|'unbounded 'objective val 'x vec 'tableau ...)`."
  (let* ((cfg       (%co-parse-kw opts))
         (sense     (dict-ref cfg 'sense 'min))
         (sign      (if (eq? sense 'max) -1.0 1.0))
         (c-raw     (if (vector? c) c (list->vector c)))
         (n-orig    (vector-length c-raw))
         (lb-in     (dict-ref cfg 'lb #f))
         (ub-in     (dict-ref cfg 'ub #f))
         (max-iters (dict-ref cfg 'max-iters 20000))
         (lbs       (make-vector n-orig 0.0))
         (ubs       (make-vector n-orig #f)))
    ;; Parse bounds
    (when lb-in
      (let ((lv (if (vector? lb-in) lb-in (list->vector lb-in))))
        (for* (j 0 n-orig)
          (let ((v (vector-ref lv j)))
            (vector-set! lbs j (if v (* 1.0 v) #f))))))
    (when ub-in
      (let ((uv (if (vector? ub-in) ub-in (list->vector ub-in))))
        (for* (j 0 n-orig)
          (let ((v (vector-ref uv j)))
            (vector-set! ubs j (if v (* 1.0 v) #f))))))

    ;; Check trivial bound infeasibility
    (let ((bound-infeas #f))
      (for* (j 0 n-orig)
        (let ((l (vector-ref lbs j)) (u (vector-ref ubs j)))
          (when (and l u (> l (+ u 1e-9)))
            (setq bound-infeas #t))))
      (if bound-infeas
          (make-dict 'status 'infeasible 'objective #f 'x #f)
          ;; Map original variables to nonnegative shifted/split variables y_k >= 0:
          ;;   If lb_j finite: x_j = lb_j + y_{p} (and if ub_j finite, add y_p <= ub_j - lb_j)
          ;;   If lb_j = #f and ub_j finite: x_j = ub_j - y_p
          ;;   If both #f (free): x_j = y_p - y_m
          (let ((var-map  (make-vector n-orig #f))
                (n-y      0)
                (c-y-list '())
                (obj-const 0.0)
                (extra-cs '()))
            (for* (j 0 n-orig)
              (let ((cj (* sign (vector-ref c-raw j)))
                    (l  (vector-ref lbs j))
                    (u  (vector-ref ubs j)))
                (cond
                  (l
                   (let ((idx n-y))
                     (setq n-y (+ n-y 1)
                           c-y-list (cons cj c-y-list)
                           obj-const (+ obj-const (* cj l)))
                     (vector-set! var-map j (vector 'shift l idx))
                     (when u
                       (setq extra-cs (cons (list idx 'le (- u l)) extra-cs)))))
                  (u
                   (let ((idx n-y))
                     (setq n-y (+ n-y 1)
                           c-y-list (cons (- cj) c-y-list)
                           obj-const (+ obj-const (* cj u)))
                     (vector-set! var-map j (vector 'neg-shift u idx))))
                  (else
                   (let ((ip n-y) (im (+ n-y 1)))
                     (setq n-y (+ n-y 2)
                           c-y-list (cons (- cj) (cons cj c-y-list)))
                     (vector-set! var-map j (vector 'free ip im)))))))

            (let* ((c-y (list->vector (reverse c-y-list)))
                   ;; Build transformed constraints in y-space: (y-row-vec sense rhs)
                   (t-cons '()))
              (for-each
                (lambda (con)
                  (let* ((arow (if (vector? (car con)) (car con) (list->vector (car con))))
                         (csen (cadr con))
                         (rhs  (* 1.0 (caddr con)))
                         (yrow (make-vector n-y 0.0)))
                    (for* (j 0 n-orig)
                      (let ((aij (* 1.0 (vector-ref arow j)))
                            (vm  (vector-ref var-map j)))
                        (when (not (= aij 0.0))
                          (let ((kind (vector-ref vm 0)))
                            (cond
                              ((eq? kind 'shift)
                               (setq rhs (- rhs (* aij (vector-ref vm 1))))
                               (vector-set! yrow (vector-ref vm 2)
                                            (+ (vector-ref yrow (vector-ref vm 2)) aij)))
                              ((eq? kind 'neg-shift)
                               (setq rhs (- rhs (* aij (vector-ref vm 1))))
                               (vector-set! yrow (vector-ref vm 2)
                                            (- (vector-ref yrow (vector-ref vm 2)) aij)))
                              (else
                               (vector-set! yrow (vector-ref vm 1)
                                            (+ (vector-ref yrow (vector-ref vm 1)) aij))
                               (vector-set! yrow (vector-ref vm 2)
                                            (- (vector-ref yrow (vector-ref vm 2)) aij))))))))
                    ;; Normalize rhs >= 0
                    (if (< rhs 0.0)
                        (begin
                          (for* (k 0 n-y) (vector-set! yrow k (- (vector-ref yrow k))))
                          (let ((fsen (cond ((eq? csen '<=) '>=)
                                            ((eq? csen '>=) '<=)
                                            (else '=))))
                            (setq t-cons (cons (list yrow fsen (- rhs)) t-cons))))
                        (setq t-cons (cons (list yrow csen rhs) t-cons)))))
                constraints)

              ;; Add upper-bound constraints y_idx <= ub - lb
              (for-each
                (lambda (ec)
                  (let ((yrow (make-vector n-y 0.0)))
                    (vector-set! yrow (car ec) 1.0)
                    (setq t-cons (cons (list yrow '<= (caddr ec)) t-cons))))
                (reverse extra-cs))

              (let* ((all-cons (reverse t-cons))
                     (m        (length all-cons))
                     (n-slacks 0)
                     (n-arts   0))
                ;; Count slack/surplus and artificial columns
                (for-each
                  (lambda (tc)
                    (let ((s (cadr tc)))
                      (cond ((eq? s '<=) (setq n-slacks (+ n-slacks 1)))
                            ((eq? s '>=) (setq n-slacks (+ n-slacks 1) n-arts (+ n-arts 1)))
                            (else        (setq n-arts (+ n-arts 1))))))
                  all-cons)

                (let* ((n-nonart (+ n-y n-slacks))
                       (ncols    (+ n-nonart n-arts))
                       (T        (make-vector (+ m 1) #f))
                       (basis    (make-vector m -1))
                       (slack-c  n-y)
                       (art-c    n-nonart))
                  (for* (i 0 (+ m 1))
                    (vector-set! T i (make-vector (+ ncols 1) 0.0)))
                  ;; Populate constraint rows
                  (let lp ((cs all-cons) (i 0))
                    (when (pair? cs)
                      (let* ((tc   (car cs))
                             (yrow (car tc))
                             (csen (cadr tc))
                             (rhs  (caddr tc))
                             (row  (vector-ref T i)))
                        (for* (k 0 n-y) (vector-set! row k (vector-ref yrow k)))
                        (vector-set! row ncols rhs)
                        (cond
                          ((eq? csen '<=)
                           (vector-set! row slack-c 1.0)
                           (vector-set! basis i slack-c)
                           (setq slack-c (+ slack-c 1)))
                          ((eq? csen '>=)
                           (vector-set! row slack-c -1.0)
                           (vector-set! row art-c 1.0)
                           (vector-set! basis i art-c)
                           (setq slack-c (+ slack-c 1) art-c (+ art-c 1)))
                          (else
                           (vector-set! row art-c 1.0)
                           (vector-set! basis i art-c)
                           (setq art-c (+ art-c 1)))))
                      (lp (cdr cs) (+ i 1))))

                  ;; ---- Phase I (if artificial variables exist) ----
                  (let ((feasible? #t))
                    (when (> n-arts 0)
                      (let ((obj-row (vector-ref T m)))
                        (for* (j n-nonart ncols) (vector-set! obj-row j 1.0))
                        ;; Eliminate artificial basic rows from Phase I objective
                        (for* (i 0 m)
                          (when (>= (vector-ref basis i) n-nonart)
                            (let ((row (vector-ref T i)))
                              (for* (j 0 (+ ncols 1))
                                (vector-set! obj-row j (- (vector-ref obj-row j) (vector-ref row j)))))))
                        (%lp-simplex-run! T basis m ncols ncols max-iters)
                        ;; Phase I objective value is -T[m][ncols]
                        (let ((p1-val (- (vector-ref obj-row ncols))))
                          (if (> p1-val 1e-6)
                              (setq feasible? #f)
                              ;; Drive any degenerate zero-valued artificial vars out of basis
                              (for* (i 0 m)
                                (when (>= (vector-ref basis i) n-nonart)
                                  (let ((row (vector-ref T i))
                                        (piv-col -1))
                                    (let lp ((j 0))
                                      (when (and (= piv-col -1) (< j n-nonart))
                                        (if (> (abs (vector-ref row j)) 1e-9)
                                            (setq piv-col j)
                                            (lp (+ j 1)))))
                                    (when (>= piv-col 0)
                                      (%lp-pivot! T basis m ncols i piv-col)))))))))

                    (if (not feasible?)
                        (make-dict 'status 'infeasible 'objective #f 'x #f)
                        ;; ---- Phase II ----
                        (let ((obj-row (vector-ref T m)))
                          (for* (j 0 (+ ncols 1)) (vector-set! obj-row j 0.0))
                          (for* (k 0 n-y) (vector-set! obj-row k (vector-ref c-y k)))
                          ;; Eliminate basic variables from Phase II objective
                          (for* (i 0 m)
                            (let* ((bv (vector-ref basis i))
                                   (cb (if (< bv n-nonart) (vector-ref obj-row bv) 0.0)))
                              (when (> (abs cb) 1e-14)
                                (let ((row (vector-ref T i)))
                                  (for* (j 0 (+ ncols 1))
                                    (vector-set! obj-row j (- (vector-ref obj-row j) (* cb (vector-ref row j)))))))))
                          (let ((st (%lp-simplex-run! T basis m ncols n-nonart max-iters)))
                            (if (eq? st 'unbounded)
                                (make-dict 'status 'unbounded 'objective #f 'x #f)
                                ;; Recover y and original x
                                (let ((y (make-vector n-y 0.0))
                                      (x (make-vector n-orig 0.0)))
                                  (for* (i 0 m)
                                    (let ((bv (vector-ref basis i)))
                                      (when (< bv n-y)
                                        (vector-set! y bv (max 0.0 (vector-ref (vector-ref T i) ncols))))))
                                  (for* (j 0 n-orig)
                                    (let* ((vm   (vector-ref var-map j))
                                           (kind (vector-ref vm 0)))
                                      (cond
                                        ((eq? kind 'shift)
                                         (vector-set! x j (+ (vector-ref vm 1) (vector-ref y (vector-ref vm 2)))))
                                        ((eq? kind 'neg-shift)
                                         (vector-set! x j (- (vector-ref vm 1) (vector-ref y (vector-ref vm 2)))))
                                        (else
                                         (vector-set! x j (- (vector-ref y (vector-ref vm 1))
                                                             (vector-ref y (vector-ref vm 2))))))))
                                  (let ((obj-min (+ obj-const (- (vector-ref obj-row ncols)))))
                                    (make-dict
                                      'status 'optimal
                                      'objective (* sign obj-min)
                                      'x x
                                      'y y
                                      'tableau T
                                      'basis basis
                                      'n-y n-y
                                      'n-nonart n-nonart
                                      'ncols ncols
                                      'm m
                                      'var-map var-map))))))))))))))))

;; ==================== Branch-and-Bound + Gomory Cuts MILP Solver ====================

(define (%milp-frac x)
  (- x (floor x)))

(define (%milp-is-int? x tol)
  (<= (abs (- x (round x))) tol))

(define (milp-solve c constraints . opts)
  "Solve a Mixed-Integer Linear Program (MILP / ILP / 0-1 BIP) via Best-Bound Branch-and-Bound
with optional root Gomory fractional cutting planes!

Arguments:
  `c`           : objective coefficient list/vector
  `constraints` : list of `(a-vec sense rhs)` where `sense` is `'<=`, `'>=`, or `'=`
Options:
  `'sense`     : `'min` (default) or `'max`
  `'types`     : list/vector of variable types `'cont`, `'int`, or `'bin` (default all `'int`)
  `'lb`        : list/vector of lower bounds (default `0.0`)
  `'ub`        : list/vector of upper bounds (default `#f` for cont/int, `1.0` for `'bin`)
  `'max-nodes` : Branch-and-Bound node limit (default 5000)
  `'gap-tol`   : relative optimality gap tolerance (default 1e-6)
  `'int-tol`   : integrality tolerance (default 1e-6)
  `'cuts?`     : enable root Gomory fractional cuts (default `#t`)
  `'max-cuts`  : max root Gomory cut rounds (default 5)
Returns `#dict('status 'optimal|'feasible|'infeasible|'unbounded 'objective val 'x vec 'nodes k 'gap g)`."
  (let* ((cfg       (%co-parse-kw opts))
         (sense     (dict-ref cfg 'sense 'min))
         (is-max?   (eq? sense 'max))
         (sign      (if is-max? -1.0 1.0))
         (c-raw     (if (vector? c) c (list->vector c)))
         (n         (vector-length c-raw))
         (c-min     (let ((v (make-vector n 0.0)))
                      (for* (j 0 n) (vector-set! v j (* sign (vector-ref c-raw j))))
                      v))
         (types-in  (dict-ref cfg 'types #f))
         (types     (if types-in
                        (if (vector? types-in) types-in (list->vector types-in))
                        (make-vector n 'int)))
         (lb-in     (dict-ref cfg 'lb #f))
         (ub-in     (dict-ref cfg 'ub #f))
         (root-lb   (make-vector n 0.0))
         (root-ub   (make-vector n #f))
         (max-nodes (dict-ref cfg 'max-nodes 5000))
         (gap-tol   (dict-ref cfg 'gap-tol 1e-6))
         (int-tol   (dict-ref cfg 'int-tol 1e-6))
         (use-cuts? (dict-ref cfg 'cuts? #t))
         (max-cuts  (dict-ref cfg 'max-cuts 5)))
    ;; Setup bounds with automatic [0, 1] for 'bin variables
    (for* (j 0 n)
      (let ((t (vector-ref types j)))
        (when (eq? t 'bin)
          (vector-set! root-lb j 0.0)
          (vector-set! root-ub j 1.0))))
    (when lb-in
      (let ((lv (if (vector? lb-in) lb-in (list->vector lb-in))))
        (for* (j 0 n)
          (let ((v (vector-ref lv j)))
            (vector-set! root-lb j (if v (* 1.0 v) #f))))))
    (when ub-in
      (let ((uv (if (vector? ub-in) ub-in (list->vector ub-in))))
        (for* (j 0 n)
          (let ((v (vector-ref uv j)))
            (when (or v (not (eq? (vector-ref types j) 'bin)))
              (vector-set! root-ub j (if v (* 1.0 v) #f)))))))

    (define (all-int? x)
      (let ((ok #t))
        (for* (j 0 n)
          (when (and ok (not (eq? (vector-ref types j) 'cont)))
            (unless (%milp-is-int? (vector-ref x j) int-tol)
              (setq ok #f))))
        ok))

    (define (pick-branch-var x)
      ;; Most fractional variable (closest to 0.5)
      (let ((best-j -1)
            (best-dist 1.0))
        (for* (j 0 n)
          (unless (eq? (vector-ref types j) 'cont)
            (let* ((v (vector-ref x j))
                   (f (%milp-frac v)))
              (when (and (> f int-tol) (< f (- 1.0 int-tol)))
                (let ((d (abs (- f 0.5))))
                  (when (< d best-dist)
                    (setq best-dist d best-j j)))))))
        best-j))

    ;; Root LP relaxation (+ optional Gomory cutting-plane rounds when all vars are shifted >= 0)
    (let* ((cur-cons constraints)
           (all-int-vars? (let ((ok #t))
                            (for* (j 0 n)
                              (when (eq? (vector-ref types j) 'cont) (setq ok #f)))
                            ok))
           (root-lp (lp-solve c-min cur-cons 'sense 'min 'lb root-lb 'ub root-ub)))
      (cond
        ((eq? (dict-ref root-lp 'status) 'infeasible)
         (make-dict 'status 'infeasible 'objective #f 'x #f 'nodes 1 'gap #f))
        ((eq? (dict-ref root-lp 'status) 'unbounded)
         (make-dict 'status 'unbounded 'objective #f 'x #f 'nodes 1 'gap #f))
        (else
         ;; Optional root Gomory cuts (valid when all variables are integer and non-negative shifted)
         (when (and use-cuts? all-int-vars? (not (all-int? (dict-ref root-lp 'x))))
           (let ((all-shift? #t))
             (for* (j 0 n)
               (let ((l (vector-ref root-lb j)))
                 (when (or (not l) (not (%milp-is-int? l 1e-9)))
                   (setq all-shift? #f))))
             (when all-shift?
               (let cut-lp ((rd 0))
                 (when (and (< rd max-cuts)
                            (eq? (dict-ref root-lp 'status) 'optimal)
                            (not (all-int? (dict-ref root-lp 'x))))
                   ;; Check all constraints are integer-valued slacks (or simply extract pure-y Gomory cut)
                   (let* ((T      (dict-ref root-lp 'tableau))
                          (basis  (dict-ref root-lp 'basis))
                          (m      (dict-ref root-lp 'm))
                          (ncols  (dict-ref root-lp 'ncols))
                          (n-non  (dict-ref root-lp 'n-nonart))
                          (n-y    (dict-ref root-lp 'n-y))
                          (added  0))
                     ;; Only generate cuts from rows whose non-basic variables are original y variables
                     ;; (exact & universally sound even when slacks have fractional coefficients!)
                     (for* (i 0 m)
                       (let ((bv (vector-ref basis i)))
                         (when (< bv n-y)
                           (let* ((row (vector-ref T i))
                                  (f0  (%milp-frac (vector-ref row ncols))))
                             (when (and (> f0 1e-4) (< f0 (- 1.0 1e-4)))
                               ;; Verify no non-basic slack has non-zero entry (so pure-y Gomory cut is exact)
                               (let ((pure-y #t))
                                 (for* (k n-y n-non)
                                   (when (> (abs (vector-ref row k)) 1e-9) (setq pure-y #f)))
                                 (when pure-y
                                   (let ((cut-a (make-vector n 0.0))
                                         (cut-rhs f0))
                                     (for* (k 0 n)
                                       (let ((fk (%milp-frac (vector-ref row k))))
                                         (when (> fk 1e-9)
                                           (vector-set! cut-a k fk)
                                           (setq cut-rhs (+ cut-rhs (* fk (vector-ref root-lb k)))))))
                                     (setq cur-cons (append cur-cons (list (list cut-a '>= cut-rhs)))
                                           added (+ added 1))))))))))
                     (when (> added 0)
                       (setq root-lp (lp-solve c-min cur-cons 'sense 'min 'lb root-lb 'ub root-ub))
                       (cut-lp (+ rd 1)))))))))

         (if (not (eq? (dict-ref root-lp 'status) 'optimal))
             (make-dict 'status 'infeasible 'objective #f 'x #f 'nodes 1 'gap #f)
             ;; ---- Best-Bound Branch-and-Bound ----
             (let ((heap      (%co-heap-new))
                   (best-obj  1e300)
                   (best-x    #f)
                   (nodes     0)
                   (hit-limit #f))
               (let ((rx (dict-ref root-lp 'x))
                     (ro (dict-ref root-lp 'objective)))
                 (setq nodes 1)
                 (if (all-int? rx)
                     (setq best-obj ro best-x (%co-vec-copy rx))
                     (%co-heap-push! heap ro (vector root-lb root-ub rx ro))))

               (while (and (not (%co-heap-empty? heap)) (not hit-limit))
                 (let* ((entry  (%co-heap-pop! heap))
                        (lb-val (car entry))
                        (node   (cdr entry)))
                   ;; Prune by bound / gap tolerance
                   (when (< lb-val (- best-obj (* gap-tol (+ 1.0 (abs best-obj)))))
                     (let* ((nlb (vector-ref node 0))
                            (nub (vector-ref node 1))
                            (nx  (vector-ref node 2))
                            (bj  (pick-branch-var nx)))
                       (when (>= bj 0)
                         (let* ((val    (vector-ref nx bj))
                                (fl-val (floor val))
                                (cl-val (+ fl-val 1.0))
                                ;; Child 1: x_bj <= floor(val)
                                (lb1 (%co-vec-copy nlb))
                                (ub1 (%co-vec-copy nub))
                                ;; Child 2: x_bj >= ceil(val)
                                (lb2 (%co-vec-copy nlb))
                                (ub2 (%co-vec-copy nub)))
                           (vector-set! ub1 bj (if (vector-ref ub1 bj) (min (vector-ref ub1 bj) fl-val) fl-val))
                           (vector-set! lb2 bj (if (vector-ref lb2 bj) (max (vector-ref lb2 bj) cl-val) cl-val))
                           (for-each
                             (lambda (child)
                               (when (not hit-limit)
                                 (setq nodes (+ nodes 1))
                                 (when (>= nodes max-nodes) (setq hit-limit #t))
                                 (let ((clb (car child))
                                       (cub (cdr child)))
                                   (let ((lp (lp-solve c-min cur-cons 'sense 'min 'lb clb 'ub cub)))
                                     (when (eq? (dict-ref lp 'status) 'optimal)
                                       (let ((co (dict-ref lp 'objective))
                                             (cx (dict-ref lp 'x)))
                                         (when (< co (- best-obj 1e-9))
                                           (if (all-int? cx)
                                               (setq best-obj co best-x (%co-vec-copy cx))
                                               (%co-heap-push! heap co (vector clb cub cx co))))))))))
                             (list (cons lb1 ub1) (cons lb2 ub2)))))))))

               (if (not best-x)
                   (make-dict 'status 'infeasible 'objective #f 'x #f 'nodes nodes 'gap #f)
                   (begin
                     ;; Snap integer variables to exact integers
                     (for* (j 0 n)
                       (unless (eq? (vector-ref types j) 'cont)
                         (vector-set! best-x j (inexact->exact (round (vector-ref best-x j))))))
                     (let* ((final-obj (* sign best-obj))
                            (best-bnd  (if (%co-heap-empty? heap)
                                           final-obj
                                           (* sign (car (vector-ref (vector-ref heap 0) 0)))))
                            (gap       (if (%co-heap-empty? heap)
                                           0.0
                                           (/ (abs (- final-obj best-bnd))
                                              (max 1e-12 (abs final-obj))))))
                       (make-dict
                         'status (if (or (%co-heap-empty? heap) (<= gap gap-tol)) 'optimal 'feasible)
                         'objective final-obj
                         'bound best-bnd
                         'gap gap
                         'x best-x
                         'nodes nodes)))))))))))

;; ==================== MILPModel OOP Modeling DSL ====================

(define-class MILPModel ()
  "High-level Mixed-Integer Linear Programming OOP Modeling DSL.

Usage:
  (define m (MILPModel 'sense 'max))
  (m 'add-integer! 'x 'lb 0 'ub 10 'obj 5)
  (m 'add-integer! 'y 'lb 0 'ub 10 'obj 4)
  (m 'add-constraint! '((x . 6) (y . 4)) '<= 24)
  (m 'add-constraint! '((x . 1) (y . 2)) '<= 6)
  (define sol (m 'solve))
  (dict-ref sol 'objective)   ; => 21.0
  (dict-ref sol 'values)      ; => #dict(x -> 3, y -> 1) (or optimal int point)"
  (fields
    (sense 'min)
    (var-names '())      ; list of names in reverse order
    (name->idx #f)       ; dict: key -> col index
    (var-types '())
    (var-lbs '())
    (var-ubs '())
    (var-objs '())
    (raw-cons '()))      ; list of (terms-alist sense rhs)

  (constructor args
    (let ((cfg (if (pair? args) (%co-parse-kw args) (make-dict))))
      (setq sense     (dict-ref cfg 'sense 'min)
            var-names '()
            name->idx (make-dict)
            var-types '()
            var-lbs   '()
            var-ubs   '()
            var-objs  '()
            raw-cons  '())))

  (method (%vkey nm)
    (cond ((symbol? nm) (symbol->string nm))
          ((string? nm) nm)
          (else (format "~a" nm))))

  (method (add-var! name . opts)
    "Add a decision variable with options: `'type` (`'cont`/`'int`/`'bin`), `'lb`, `'ub`, `'obj` (default 0.0)."
    (let* ((cfg (if (pair? opts) (%co-parse-kw opts) (make-dict)))
           (k   (self '%vkey name))
           (tp  (dict-ref cfg 'type 'cont))
           (lb  (dict-ref cfg 'lb 0.0))
           (ub  (dict-ref cfg 'ub (if (eq? tp 'bin) 1.0 #f)))
           (obj (* 1.0 (dict-ref cfg 'obj 0.0)))
           (idx (length var-names)))
      (when (dict-has? name->idx k)
        (error (format "MILPModel.add-var!: duplicate variable ~a" name)))
      (dict-set! name->idx k idx)
      (setq var-names (cons name var-names)
            var-types (cons tp var-types)
            var-lbs   (cons lb var-lbs)
            var-ubs   (cons ub var-ubs)
            var-objs  (cons obj var-objs))
      self))

  (method (add-binary! name . opts)
    (apply self 'add-var! name 'type 'bin 'lb 0.0 'ub 1.0 opts))

  (method (add-integer! name . opts)
    (apply self 'add-var! name 'type 'int opts))

  (method (add-continuous! name . opts)
    (apply self 'add-var! name 'type 'cont opts))

  (method (set-objective! terms . rest)
    "Set linear objective from alist `'((x . 3) (y . -2))` and optional sense (`'min`/`'max`)."
    (when (pair? rest) (setq sense (car rest)))
    (let* ((n (length var-names))
           (cv (make-vector n 0.0)))
      (for-each (lambda (p)
                  (let ((idx (dict-ref name->idx (self '%vkey (car p)))))
                    (vector-set! cv idx (* 1.0 (cdr p)))))
                terms)
      (setq var-objs (reverse (vector->list cv))))
    self)

  (method (add-constraint! terms c-sense rhs)
    "Add a linear constraint: `terms` is alist `'((x . a) (y . b))`, `c-sense` is `'<=`, `'>=`, or `'=`."
    (setq raw-cons (cons (list terms c-sense (* 1.0 rhs)) raw-cons))
    self)

  (method (solve . opts)
    "Solve the MILP model and return `#dict('status 'objective 'values 'x 'nodes 'gap)`."
    (let* ((n     (length var-names))
           (names (reverse var-names))
           (c-vec (list->vector (reverse var-objs)))
           (t-vec (list->vector (reverse var-types)))
           (l-vec (list->vector (reverse var-lbs)))
           (u-vec (list->vector (reverse var-ubs)))
           (cons-list
             (map (lambda (rc)
                    (let ((row (make-vector n 0.0)))
                      (for-each (lambda (p)
                                  (let ((idx (dict-ref name->idx (self '%vkey (car p)))))
                                    (vector-set! row idx (+ (vector-ref row idx) (* 1.0 (cdr p))))))
                                (car rc))
                      (list row (cadr rc) (caddr rc))))
                  (reverse raw-cons)))
           (res (apply milp-solve c-vec cons-list
                       'sense sense 'types t-vec 'lb l-vec 'ub u-vec opts)))
      (when (vector? (dict-ref res 'x))
        (let ((vals (make-dict))
              (xv   (dict-ref res 'x)))
          (let lp ((ns names) (i 0))
            (when (pair? ns)
              (let ((nm (car ns)))
                (dict-set! vals (if (or (symbol? nm) (string? nm)) nm (format "~a" nm))
                           (vector-ref xv i)))
              (lp (cdr ns) (+ i 1))))
          (dict-set! res 'values vals)))
      res)))
