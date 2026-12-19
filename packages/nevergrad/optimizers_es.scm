;; ============================================================================
;; packages/nevergrad/optimizers_es.scm — BaseOptimizer, QMC, (1+1)-ES, CMA-ES
;; ============================================================================
;;
;; Implements Nevergrad's Ask-and-Tell `BaseOptimizer` plus:
;;   - `RandomSearch`   : standard isotropic Gaussian / uniform baseline
;;   - `HaltonSearch`   : Quasi-Monte Carlo low-discrepancy Halton sequence -> N(0, I)
;;   - `LHSSearch`      : Latin Hypercube Sampling (stratified one-shot exploration)
;;   - `OnePlusOne`     : (1+1)-ES with 1/5th success rule (`'gaussian`, `'cauchy`, `'fast-ga`)
;;   - `CMA`            : Hansen's full Covariance Matrix Adaptation ES (rank-1 + rank-mu + CSA)
;;   - `DiagonalCMA`    : O(D) separable CMA-ES for high-dimensional spaces
;;   - `TBPSA`          : Nevergrad's Test-Based Population-Size Adaptation for noisy objectives

;; ==================== Numeric / Vector Helpers ====================

(define (%ng-vadd a b)   (map + a b))
(define (%ng-vsub a b)   (map - a b))
(define (%ng-vscale s a) (map (lambda (x) (* s x)) a))
(define (%ng-vnorm a)    (sqrt (fold-left (lambda (acc x) (+ acc (* x x))) 0.0 a)))
(define (%ng-vdot a b)   (fold-left + 0.0 (map * a b)))

(define (%ng-sort-by lst key-fn)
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

;; Beasley-Springer-Moro approximation of inverse standard normal CDF `Phi^-1(u)` for QMC!
(define (%ng-inv-norm u)
  (let* ((p (max 1e-9 (min (- 1.0 1e-9) (* 1.0 u))))
         (q (- p 0.5)))
    (if (<= (abs q) 0.42)
        (let ((r (* q q)))
          (/ (* q (+ -25.44106049637 (* r (+ 41.39119773534 (* r (+ -18.61500062529 (* r 2.50662823884)))))))
             (+ 1.0 (* r (+ -8.47351093090 (* r (+ 23.08336743743 (* r (+ -21.06224101826 (* r 3.13082909833))))))))))
        (let* ((r (if (> q 0.0) (- 1.0 p) p))
               (s (log (- (log r))))
               (v (+ 0.3374754822726147
                     (* s (+ 0.9761690190917186
                             (* s (+ 0.1607979714918209
                                     (* s (+ 0.0276438810333863
                                             (* s (+ 0.0038405729373609
                                                     (* s (+ 0.0003951896511919
                                                             (* s (+ 0.0000321767881768
                                                                     (* s (+ 0.0000002888167364
                                                                             (* s 0.0000003960315187))))))))))))))))))
          (if (< q 0.0) (- v) v)))))

(define %ng-primes
  #(2 3 5 7 11 13 17 19 23 29 31 37 41 43 47 53 59 61 67 71
    73 79 83 89 97 101 103 107 109 113 127 131 137 139 149 151
    157 163 167 173 179 181 191 193 197 199 211 223 227 229))

(define (%ng-van-der-corput idx base)
  (let lp ((n idx) (f (/ 1.0 base)) (r 0.0))
    (if (<= n 0) r
        (lp (quotient n base) (/ f base) (+ r (* f (modulo n base)))))))

;; ==================== BaseOptimizer (Ask-and-Tell Interface) ====================

(define-class BaseOptimizer ()
  "Nevergrad-style Ask-and-Tell zeroth-order optimizer base class.
Standard interface shared by all optimizers:
  - `(opt 'ask)`                             -> `Candidate`
  - `(opt 'tell cand loss [constraints])`    -> records evaluation
  - `(opt 'minimize fn ['verbosity 0] ['callback #f])` -> runs full budget & returns best `Candidate`
  - `(opt 'minimize-parallel fn pool)`       -> evaluates batches in parallel across a `WorkerPool`!
  - `(opt 'provide-recommendation)`          -> returns best recommended `Candidate`
  - `(opt 'history)`                         -> list of `(eval-count . best-loss)` pairs"
  (fields
    (name "BaseOptimizer")
    (param #f)
    (dim 1)
    (budget 100)
    (num-workers 1)
    (num-ask 0)
    (num-tell 0)
    (best-cand #f)
    (best-loss 1e300)
    (best-feasible? #f)
    (best-violation 1e300)
    (conv-hist '())     ; reversed list of `(num-tell . best-loss)`
    (archive '()))      ; recent `(cand . eff-loss)` pairs

  (method (%init-base! nm p opts)
    (let ((cfg (%ng-parse-kw opts)))
      (setq name nm
            param (%ng-ensure-param p)
            dim   (param 'dimension)
            budget (dict-ref cfg 'budget 100)
            num-workers (max 1 (dict-ref cfg 'num-workers 1))
            num-ask 0 num-tell 0
            best-cand #f best-loss 1e300 best-feasible? #f best-violation 1e300
            conv-hist '() archive '())
      (when (dict-ref cfg 'seed #f)
        (seed! (dict-ref cfg 'seed)))
      cfg))

  (method (name) name)
  (method (dimension) dim)
  (method (budget) budget)
  (method (num-ask) num-ask)
  (method (num-tell) num-tell)
  (method (best-loss) best-loss)
  (method (history) (reverse conv-hist))

  (method (%internal-ask) (param 'sample))
  (method (%internal-tell! _cand _loss) #t)
  (method (%internal-recommend) best-cand)

  (method (ask)
    "Request the next `Candidate` to evaluate."
    (setq num-ask (+ num-ask 1))
    (self '%internal-ask))

  (method (tell cand loss . rest)
    "Report evaluated scalar `loss` (and optional list of constraint violations `c_i <= 0`) for `cand`."
    (let* ((raw-l (if (tensor? loss) ((loss 'detach) 'item) (* 1.0 loss)))
           (l     (if (and (= raw-l raw-l) (< (abs raw-l) 1e30)) raw-l 1e30))
           (cs    (if (pair? rest) (car rest) '()))
           (viol  (fold-left (lambda (acc c) (+ acc (max 0.0 (* 1.0 c)))) 0.0 cs))
           (feas? (<= viol 1e-12))
           ;; Penalty-augmented loss for constraint-unaware internal algorithms
           (eff-l (if feas? l (+ l 1e6 (* 1e4 viol)))))
      (cand 'set-loss! l)
      (cand 'set-constraints! cs)
      (setq num-tell (+ num-tell 1))
      ;; Update best candidate (feasible always beats infeasible; among feasible, lowest loss wins)
      (let ((better?
             (cond
               ((not best-cand) #t)
               ((and feas? (not best-feasible?)) #t)
               ((and (not feas?) best-feasible?) #f)
               (feas? (< l best-loss))
               (else (or (< viol best-violation) (and (= viol best-violation) (< l best-loss)))))))
        (when better?
          (setq best-cand cand best-loss l best-feasible? feas? best-violation viol)))
      (setq conv-hist (cons (cons num-tell best-loss) conv-hist)
            archive   (cons (cons cand eff-l) archive))
      (self '%internal-tell! cand eff-l)
      self))

  (method (provide-recommendation)
    "Return the recommended `Candidate` (best observed, or population mean for noisy solvers like `TBPSA`)."
    (or (self '%internal-recommend) best-cand (param 'spawn-child (param 'standardized-data))))

  (method (minimize fn . opts)
    "Run ask-and-tell optimization loop on black-box objective `fn` for remaining `budget` evaluations!
`fn` receives `(cand 'value)` and returns a scalar loss (or `(cons loss constraints-list)` when `'constrained? #t`).
Options: `'verbosity 0`, `'callback #f` (`(lambda (opt cand loss) ...)`), `'constrained? #f`."
    (let* ((cfg   (%ng-parse-kw opts))
           (verb  (dict-ref cfg 'verbosity 0))
           (cb    (dict-ref cfg 'callback #f))
           (cons? (dict-ref cfg 'constrained? #f))
           (rem   (max 0 (- budget num-tell))))
      (for* (i 0 rem)
        (let* ((cand (self 'ask))
               (res  (fn (cand 'value))))
          (if (and cons? (pair? res))
              (self 'tell cand (car res) (cdr res))
              (self 'tell cand res))
          (when cb (cb self cand (cand 'loss)))
          (when (and (> verb 0) (or (= i 0) (= (modulo (+ i 1) (max 1 (quotient rem 10))) 0) (= i (- rem 1))))
            (display (format "  [~a eval ~a/~a] loss=~a  best=~a\n"
                             name num-tell budget (cand 'loss) best-loss)))))
      (self 'provide-recommendation)))

  (method (minimize-parallel remote-fn-sym pool . opts)
    "Evaluate `num-workers` candidates in parallel per batch on a `WorkerPool` (`lib/remote.scm`)!"
    (let* ((bs  (max 1 (min num-workers (pool 'size))))
           (rem (max 0 (- budget num-tell))))
      (let lp ((done 0))
        (when (< done rem)
          (let* ((k     (min bs (- rem done)))
                 (cands (let g ((i 0) (a '())) (if (>= i k) (reverse a) (g (+ i 1) (cons (self 'ask) a)))))
                 (vals  (map (lambda (c) (c 'value)) cands))
                 (losses (pool 'pmap remote-fn-sym vals)))
            (for-each (lambda (c l) (self 'tell c l)) cands losses)
            (lp (+ done k)))))
      (self 'provide-recommendation))))

;; ==================== 1. RandomSearch, HaltonSearch (QMC) & LHSSearch ====================

(define-class RandomSearch (BaseOptimizer)
  "Isotropic Gaussian Random Search baseline."
  (fields (scale 1.0))
  (constructor (p . opts)
    (let ((cfg (self '%init-base! "RandomSearch" p opts)))
      (setq scale (* 1.0 (dict-ref cfg 'scale 1.0)))))
  (method (%internal-ask)
    (let ((z0 (param 'standardized-data)))
      (param 'spawn-child (%ng-vadd z0 (%ng-vscale scale (%ng-randn-vec dim)))))))

(define-class HaltonSearch (BaseOptimizer)
  "Quasi-Monte Carlo low-discrepancy Halton sequence mapped through inverse Gaussian CDF (`Phi^-1`).
Excels at parallel one-shot exploration and warm-starting!"
  (fields (scale 1.0) (qmc-idx 0) (shifts '()))
  (constructor (p . opts)
    (let ((cfg (self '%init-base! "HaltonSearch" p opts)))
      (setq scale (* 1.0 (dict-ref cfg 'scale 1.0))
            qmc-idx 0
            ;; Cranley-Patterson random shift preserves low discrepancy while remaining randomized!
            shifts (%ng-rand-vec dim))))
  (method (%internal-ask)
    (setq qmc-idx (+ qmc-idx 1))
    (let* ((z0 (param 'standardized-data))
           (z  (let lp ((j 0) (acc '()))
                 (if (>= j dim) (reverse acc)
                     (let* ((base (vector-ref %ng-primes (modulo j (vector-length %ng-primes))))
                            (u0   (%ng-van-der-corput qmc-idx base))
                            (u    (+ u0 (list-ref shifts j)))
                            (u1   (if (>= u 1.0) (- u 1.0) u))
                            (g    (%ng-inv-norm u1)))
                       (lp (+ j 1) (cons (+ (list-ref z0 j) (* scale g)) acc)))))))
      (param 'spawn-child z))))

(define-class LHSSearch (BaseOptimizer)
  "Latin Hypercube Sampling (stratified across all `budget` quantile strata per dimension)."
  (fields (scale 1.0) (plan '()) (cursor 0))
  (constructor (p . opts)
    (let ((cfg (self '%init-base! "LHSSearch" p opts)))
      (setq scale (* 1.0 (dict-ref cfg 'scale 1.0)) cursor 0)
      ;; Pre-generate stratified permutations for each dimension
      (let* ((N (max 2 budget))
             (cols (let lp ((j 0) (acc '()))
                     (if (>= j dim) (reverse acc)
                         (let ((v (make-vector N 0)))
                           (for* (i 0 N) (vector-set! v i i))
                           ;; Fisher-Yates shuffle
                           (for* (i 0 (- N 1))
                             (let* ((r (+ i (%ng-randint (- N i))))
                                    (tmp (vector-ref v i)))
                               (vector-set! v i (vector-ref v r))
                               (vector-set! v r tmp)))
                           (lp (+ j 1) (cons v acc)))))))
        (setq plan cols))))
  (method (%internal-ask)
    (let* ((N  (max 2 budget))
           (k  (modulo cursor N))
           (z0 (param 'standardized-data))
           (z  (let lp ((j 0) (acc '()))
                 (if (>= j dim) (reverse acc)
                     (let* ((stratum (vector-ref (list-ref plan j) k))
                            (u       (/ (+ stratum (%ng-rand)) (* 1.0 N)))
                            (g       (%ng-inv-norm u)))
                       (lp (+ j 1) (cons (+ (list-ref z0 j) (* scale g)) acc)))))))
      (setq cursor (+ cursor 1))
      (param 'spawn-child z))))

;; ==================== 2. OnePlusOne ((1+1)-ES with 1/5th Rule & FastGA) ====================

(define-class OnePlusOne (BaseOptimizer)
  "Nevergrad `(1+1)-ES` with 1/5th success-rule step-size adaptation!
Options: `'sigma 1.0`, `'mutation 'gaussian|'cauchy|'fast-ga` (heavy-tailed discrete/mixed mutation!)."
  (fields
    (sigma 1.0)
    (mutation 'gaussian)
    (center '())
    (center-loss 1e300))

  (constructor (p . opts)
    (let ((cfg (self '%init-base! "OnePlusOne" p opts)))
      (setq sigma    (* 1.0 (dict-ref cfg 'sigma 1.0))
            mutation (dict-ref cfg 'mutation (if (param 'discrete?) 'fast-ga 'gaussian))
            center   (param 'standardized-data)
            center-loss 1e300)))

  (method (%internal-ask)
    (if (= num-ask 1)
        (param 'spawn-child center)
        (let* ((step-v
                (cond
                  ((eq? mutation 'cauchy)
                   (let lp ((j 0) (a '())) (if (>= j dim) (reverse a) (lp (+ j 1) (cons (* sigma (%ng-cauchy)) a)))))
                  ((eq? mutation 'fast-ga)
                   ;; Heavy-tailed sparse coordinate mutation (Nevergrad FastGA / discrete 1+1)
                   (let* ((rate (min 1.0 (/ (max 1.0 (expt (+ 1.0 (* (%ng-rand) dim)) -0.5)) (max 1.0 (* 1.0 dim)))))
                          (forced (%ng-randint dim)))
                     (let lp ((j 0) (a '()))
                       (if (>= j dim) (reverse a)
                           (lp (+ j 1)
                               (cons (if (or (= j forced) (< (%ng-rand) (max rate (/ 1.0 dim))))
                                         (* sigma (%ng-randn))
                                         0.0)
                                     a))))))
                  (else
                   (%ng-vscale sigma (%ng-randn-vec dim))))))
          (param 'spawn-child (%ng-vadd center step-v)))))

  (method (%internal-tell! cand eff-l)
    (if (<= eff-l center-loss)
        (begin
          (setq center (cand 'data) center-loss eff-l
                sigma  (min 1e3 (* sigma 1.5))))
        (setq sigma (max 1e-9 (* sigma (expt 1.5 -0.25)))))))

;; ==================== 3. CMA-ES (Hansen's Full Covariance Matrix Adaptation) ====================

(define-class CMA (BaseOptimizer)
  "Hansen's full Covariance Matrix Adaptation Evolution Strategy (`CMA-ES`):
rank-1 + rank-mu covariance matrix updates, evolution paths `p_sigma`/`p_c`,
cumulative step-size adaptation (CSA), and `linalg-eigh` eigendecomposition!
Options: `'sigma 1.0`, `'popsize #f` (auto `4 + floor(3*ln(D))`), `'budget 200`."
  (fields
    (sigma 1.0)
    (lam 6) (mu 3)
    (weights '()) (mueff 1.0)
    (cc 0.0) (cs 0.0) (c1 0.0) (cmu 0.0) (damps 1.0) (chiN 1.0)
    (mean-t #f)     ; [D] float64 Tensor
    (pc-t #f)       ; [D] float64 Tensor
    (ps-t #f)       ; [D] float64 Tensor
    (C-t #f)        ; [D, D] symmetric positive-definite covariance Tensor
    (B-t #f)        ; [D, D] eigenvectors Tensor
    (D-t #f)        ; [D] sqrt(eigenvalues) Tensor
    (invsqrtC-t #f) ; [D, D] C^(-1/2) Tensor
    (gen-buf '())   ; current generation `(cand . eff-loss)` list
    (eigen-age 0))

  (constructor (p . opts)
    (let* ((cfg (self '%init-base! "CMA" p opts))
           (n   (* 1.0 dim))
           (l0  (or (dict-ref cfg 'popsize #f)
                    (max num-workers (+ 4 (inexact->exact (floor (* 3.0 (log (max 2.0 n)))))))))
           (m0  (max 1 (quotient l0 2)))
           ;; Log-linear recombination weights
           (raw-w (let lp ((i 1) (a '()))
                    (if (> i m0) (reverse a)
                        (lp (+ i 1) (cons (- (log (+ (* 0.5 l0) 0.5)) (log (* 1.0 i))) a)))))
           (sum-w (fold-left + 0.0 raw-w))
           (ws    (map (lambda (w) (/ w sum-w)) raw-w))
           (meff  (/ 1.0 (fold-left (lambda (ac w) (+ ac (* w w))) 0.0 ws)))
           (cc0   (/ (+ 4.0 (/ meff n)) (+ n 4.0 (/ (* 2.0 meff) n))))
           (cs0   (/ (+ meff 2.0) (+ n meff 5.0)))
           (c10   (/ 2.0 (+ (* (+ n 1.3) (+ n 1.3)) meff)))
           (cmu0  (min (- 1.0 c10)
                       (/ (* 2.0 (+ meff -2.0 (/ 1.0 meff)))
                          (+ (* (+ n 2.0) (+ n 2.0)) meff))))
           (dmp0  (+ 1.0 (* 2.0 (max 0.0 (- (sqrt (/ (- meff 1.0) (+ n 1.0))) 1.0))) cs0))
           (chi0  (* (sqrt n) (- 1.0 (/ 1.0 (* 4.0 n)) (/ 1.0 (* 21.0 n n))))))
      (setq sigma (* 1.0 (dict-ref cfg 'sigma 1.0))
            lam l0 mu m0 weights ws mueff meff
            cc cc0 cs cs0 c1 c10 cmu cmu0 damps dmp0 chiN chi0
            mean-t     (tensor (param 'standardized-data) 'dtype 'float64)
            pc-t       (tensor-zeros (list dim) 'dtype 'float64)
            ps-t       (tensor-zeros (list dim) 'dtype 'float64)
            C-t        (tensor-eye dim 'dtype 'float64)
            B-t        (tensor-eye dim 'dtype 'float64)
            D-t        (tensor-ones (list dim) 'dtype 'float64)
            invsqrtC-t (tensor-eye dim 'dtype 'float64)
            gen-buf    '()
            eigen-age  0)))

  (method (%update-eigen!)
    (let* ((Csym (* 0.5 (+ C-t (tensor-t C-t))))
           (eig  (try (linalg-eigh Csym) (catch _ #f))))
      (when eig
        (let* ((evals (tensor-clamp (car eig) 1e-14 1e14))
               (evecs (cadr eig))
               (sqD   (tensor-sqrt evals))
               (invD  (/ 1.0 sqD))
               (Bt    (tensor-t evecs))
               (invC  (tensor-mm evecs (* (invD 'view (list dim 1)) Bt))))
          (setq B-t evecs D-t sqD invsqrtC-t invC)))))

  (method (%internal-ask)
    ;; Sample x = mean + sigma * (B @ (D * z)), z ~ N(0, I)
    (let* ((z  (tensor (%ng-randn-vec dim) 'dtype 'float64))
           (Dz (* D-t z))
           (y  ((tensor-mm B-t (Dz 'view (list dim 1))) 'reshape (list dim)))
           (x  (+ mean-t (* sigma y))))
      (param 'spawn-child (x '->list))))

  (method (%internal-tell! cand eff-l)
    (setq gen-buf (cons (cons cand eff-l) gen-buf))
    (when (>= (length gen-buf) lam)
      (let* ((sorted   (%ng-sort-by gen-buf cdr))
             (top-mu   (let lp ((xs sorted) (i 0) (a '()))
                         (if (or (null? xs) (>= i mu)) (reverse a) (lp (cdr xs) (+ i 1) (cons (car xs) a)))))
             (old-mean mean-t)
             ;; Weighted recombination mean_new = sum w_i x_i
             (new-mean (let lp ((xs top-mu) (ws weights) (acc (tensor-zeros (list dim) 'dtype 'float64)))
                         (if (null? xs) acc
                             (lp (cdr xs) (cdr ws) (+ acc (* (car ws) ((caar xs) 'data-tensor)))))))
             (y-mean   (/ (- new-mean old-mean) (max 1e-12 sigma)))
             ;; Evolution path p_sigma (CSA)
             (Cinv-y   ((tensor-mm invsqrtC-t (y-mean 'view (list dim 1))) 'reshape (list dim)))
             (new-ps   (+ (* (- 1.0 cs) ps-t) (* (sqrt (* cs (- 2.0 cs) mueff)) Cinv-y)))
             (ps-norm  ((linalg-norm new-ps) 'item))
             (hsig     (if (< (/ ps-norm (sqrt (max 1e-12 (- 1.0 (expt (- 1.0 cs) (* 2.0 (/ num-tell lam)))))))
                              (* (+ 1.4 (/ 2.0 (+ dim 1.0))) chiN))
                           1.0 0.0))
             ;; Evolution path p_c
             (new-pc   (+ (* (- 1.0 cc) pc-t) (* hsig (sqrt (* cc (- 2.0 cc) mueff)) y-mean)))
             ;; Rank-mu covariance term
             (rank-mu  (let lp ((xs top-mu) (ws weights) (acc (tensor-zeros (list dim dim) 'dtype 'float64)))
                         (if (null? xs) acc
                             (let* ((yi  (/ (- ((caar xs) 'data-tensor) old-mean) (max 1e-12 sigma)))
                                    (out (tensor-mm (yi 'view (list dim 1)) (yi 'view (list 1 dim)))))
                               (lp (cdr xs) (cdr ws) (+ acc (* (car ws) out)))))))
             (rank-1   (tensor-mm (new-pc 'view (list dim 1)) (new-pc 'view (list 1 dim))))
             (dc       (* (- 1.0 hsig) cc (- 2.0 cc)))
             (new-C    (+ (* (+ (- 1.0 c1 cmu) (* c1 dc)) C-t)
                          (* c1 rank-1)
                          (* cmu rank-mu)))
             (new-sig  (max 1e-10 (min 1e3 (* sigma (exp (* (/ cs damps) (- (/ ps-norm chiN) 1.0))))))))
        (setq mean-t new-mean ps-t new-ps pc-t new-pc C-t new-C sigma new-sig
              gen-buf '() eigen-age (+ eigen-age 1))
        ;; Refresh eigendecomposition periodically (every gen for small D, every ~D/10 for larger D)
        (when (>= eigen-age (max 1 (quotient dim 10)))
          (setq eigen-age 0)
          (self '%update-eigen!))))))

;; ==================== 4. DiagonalCMA (O(D) Separable CMA-ES for High-D!) ====================

(define-class DiagonalCMA (BaseOptimizer)
  "O(D) Separable / Diagonal CMA-ES — scales effortlessly to hundreds or thousands of dimensions!"
  (fields
    (sigma 1.0)
    (lam 8) (mu 4)
    (weights '()) (mueff 1.0)
    (cc 0.0) (cs 0.0) (c1 0.0) (cmu 0.0) (damps 1.0) (chiN 1.0)
    (mean-t #f) (pc-t #f) (ps-t #f) (diagC-t #f) (diagD-t #f)
    (gen-buf '()))

  (constructor (p . opts)
    (let* ((cfg (self '%init-base! "DiagonalCMA" p opts))
           (n   (* 1.0 dim))
           (l0  (or (dict-ref cfg 'popsize #f)
                    (max num-workers (+ 4 (inexact->exact (floor (* 3.0 (log (max 2.0 n)))))))))
           (m0  (max 1 (quotient l0 2)))
           (raw-w (let lp ((i 1) (a '()))
                    (if (> i m0) (reverse a)
                        (lp (+ i 1) (cons (- (log (+ (* 0.5 l0) 0.5)) (log (* 1.0 i))) a)))))
           (sum-w (fold-left + 0.0 raw-w))
           (ws    (map (lambda (w) (/ w sum-w)) raw-w))
           (meff  (/ 1.0 (fold-left (lambda (ac w) (+ ac (* w w))) 0.0 ws)))
           (cc0   (/ (+ 4.0 (/ meff n)) (+ n 4.0 (/ (* 2.0 meff) n))))
           (cs0   (/ (+ meff 2.0) (+ n meff 5.0)))
           (c10   (min 0.5 (/ (+ n 2.0) (* 3.0 (+ (* (+ n 1.3) (+ n 1.3)) meff)))))
           (cmu0  (min (- 1.0 c10)
                       (/ (* (+ n 2.0) 2.0 (+ meff -2.0 (/ 1.0 meff)))
                          (* 3.0 (+ (* (+ n 2.0) (+ n 2.0)) meff)))))
           (dmp0  (+ 1.0 (* 2.0 (max 0.0 (- (sqrt (/ (- meff 1.0) (+ n 1.0))) 1.0))) cs0))
           (chi0  (* (sqrt n) (- 1.0 (/ 1.0 (* 4.0 n)) (/ 1.0 (* 21.0 n n))))))
      (setq sigma (* 1.0 (dict-ref cfg 'sigma 1.0))
            lam l0 mu m0 weights ws mueff meff
            cc cc0 cs cs0 c1 c10 cmu cmu0 damps dmp0 chiN chi0
            mean-t  (tensor (param 'standardized-data) 'dtype 'float64)
            pc-t    (tensor-zeros (list dim) 'dtype 'float64)
            ps-t    (tensor-zeros (list dim) 'dtype 'float64)
            diagC-t (tensor-ones (list dim) 'dtype 'float64)
            diagD-t (tensor-ones (list dim) 'dtype 'float64)
            gen-buf '())))

  (method (%internal-ask)
    (let* ((z (tensor (%ng-randn-vec dim) 'dtype 'float64))
           (x (+ mean-t (* sigma (* diagD-t z)))))
      (param 'spawn-child (x '->list))))

  (method (%internal-tell! cand eff-l)
    (setq gen-buf (cons (cons cand eff-l) gen-buf))
    (when (>= (length gen-buf) lam)
      (let* ((sorted   (%ng-sort-by gen-buf cdr))
             (top-mu   (let lp ((xs sorted) (i 0) (a '()))
                         (if (or (null? xs) (>= i mu)) (reverse a) (lp (cdr xs) (+ i 1) (cons (car xs) a)))))
             (old-mean mean-t)
             (new-mean (let lp ((xs top-mu) (ws weights) (acc (tensor-zeros (list dim) 'dtype 'float64)))
                         (if (null? xs) acc
                             (lp (cdr xs) (cdr ws) (+ acc (* (car ws) ((caar xs) 'data-tensor)))))))
             (y-mean   (/ (- new-mean old-mean) (max 1e-12 sigma)))
             (new-ps   (+ (* (- 1.0 cs) ps-t) (* (sqrt (* cs (- 2.0 cs) mueff)) (/ y-mean diagD-t))))
             (ps-norm  ((linalg-norm new-ps) 'item))
             (new-pc   (+ (* (- 1.0 cc) pc-t) (* (sqrt (* cc (- 2.0 cc) mueff)) y-mean)))
             (rank-mu  (let lp ((xs top-mu) (ws weights) (acc (tensor-zeros (list dim) 'dtype 'float64)))
                         (if (null? xs) acc
                             (let ((yi (/ (- ((caar xs) 'data-tensor) old-mean) (max 1e-12 sigma))))
                               (lp (cdr xs) (cdr ws) (+ acc (* (car ws) (* yi yi))))))))
             (new-dC   (tensor-clamp (+ (* (- 1.0 c1 cmu) diagC-t)
                                        (* c1 (* new-pc new-pc))
                                        (* cmu rank-mu))
                                     1e-12 1e12))
             (new-sig  (max 1e-10 (min 1e3 (* sigma (exp (* (/ cs damps) (- (/ ps-norm chiN) 1.0))))))))
        (setq mean-t new-mean ps-t new-ps pc-t new-pc diagC-t new-dC
              diagD-t (tensor-sqrt new-dC) sigma new-sig gen-buf '())))))

;; ==================== 5. TBPSA (Test-Based Population-Size Adaptation for Noisy Objectives) ====================

(define-class TBPSA (BaseOptimizer)
  "Nevergrad's Test-Based Population-Size Adaptation (`TBPSA`) specialized for NOISY black-box objectives!
Automatically grows population size when noise hides progress, shrinks step size smoothly,
and recommends the empirical population mean (resistant to single noisy outliers!)."
  (fields
    (popsize 8)
    (mean '())
    (sigma 1.0)
    (gen-buf '())
    (prev-median 1e300))

  (constructor (p . opts)
    (let ((cfg (self '%init-base! "TBPSA" p opts)))
      (setq popsize (max 4 (dict-ref cfg 'popsize (* 4 dim)))
            sigma   (* 1.0 (dict-ref cfg 'sigma 1.0))
            mean    (param 'standardized-data)
            gen-buf '()
            prev-median 1e300)))

  (method (%internal-ask)
    (let* ((sig-i (* sigma (exp (* 0.25 (%ng-randn)))))
           (z     (%ng-vadd mean (%ng-vscale sig-i (%ng-randn-vec dim))))
           (m     (make-dict)))
      (dict-set! m 'sigma sig-i)
      (param 'spawn-child z m)))

  (method (%internal-tell! cand eff-l)
    (setq gen-buf (cons (cons cand eff-l) gen-buf))
    (when (>= (length gen-buf) popsize)
      (let* ((sorted (%ng-sort-by gen-buf cdr))
             (mu     (max 2 (quotient popsize 2)))
             (top    (let lp ((xs sorted) (i 0) (a '()))
                       (if (or (null? xs) (>= i mu)) (reverse a) (lp (cdr xs) (+ i 1) (cons (car xs) a)))))
             (med    (cdr (list-ref sorted mu)))
             (new-m  (let lp ((xs top) (acc (let z ((j 0) (a '())) (if (>= j dim) a (z (+ j 1) (cons 0.0 a))))))
                       (if (null? xs)
                           (%ng-vscale (/ 1.0 mu) acc)
                           (lp (cdr xs) (%ng-vadd acc ((caar xs) 'data))))))
             (new-s  (/ (fold-left (lambda (ac p) (+ ac (dict-ref ((car p) 'meta) 'sigma sigma))) 0.0 top)
                        (* 1.0 mu))))
        ;; Test-based population size adaptation: grow pop when noisy median fails to improve!
        (if (< med prev-median)
            (setq popsize (max 4 (inexact->exact (floor (* popsize 0.95)))))
            (setq popsize (min (max 8 (quotient budget 3)) (inexact->exact (ceiling (* popsize 1.25))))))
        (setq mean new-m sigma (max 1e-7 (min 1e2 new-s)) prev-median med gen-buf '()))))

  (method (%internal-recommend)
    (param 'spawn-child mean)))
