;; ============================================================================
;; packages/nevergrad/optimizers_more.scm — DE, PSO, SPSA, Simplex, Powell, BO & NGOpt
;; ============================================================================

;; ==================== 6. Differential Evolution (`DE` & `TwoPointsDE`) ====================

(define-class DE (BaseOptimizer)
  "Differential Evolution (`DE/rand/1/bin`, `DE/best/1/bin`, and Nevergrad's `TwoPointsDE`).
Options: `'popsize #f`, `'F 0.7`, `'CR 0.5`, `'crossover 'binomial|'twopoints`, `'strategy 'rand|'best`, `'scale 1.0`."
  (fields
    (popsize 15)
    (F 0.7) (CR 0.5)
    (crossover 'binomial)
    (strategy 'rand)
    (scale 1.0)
    (pop-x #f)      ; vector of latent lists
    (pop-f #f)      ; vector of losses
    (init-idx 0)
    (cursor 0))

  (constructor (p . opts)
    (let* ((cfg (self '%init-base! "DE" p opts))
           (ps  (max 5 (or (dict-ref cfg 'popsize #f) (min 40 (max 10 (* 4 dim)))))))
      (setq popsize   ps
            F         (* 1.0 (dict-ref cfg 'F 0.7))
            CR        (* 1.0 (dict-ref cfg 'CR 0.5))
            crossover (dict-ref cfg 'crossover 'binomial)
            strategy  (dict-ref cfg 'strategy 'rand)
            scale     (* 1.0 (dict-ref cfg 'scale 1.4))
            pop-x     (make-vector ps #f)
            pop-f     (make-vector ps 1e300)
            init-idx  0
            cursor    0)))

  (method (%pick-distinct forbid k)
    (let lp ((acc '()))
      (if (>= (length acc) k)
          acc
          (let ((r (%ng-randint popsize)))
            (if (or (= r forbid) (member r acc))
                (lp acc)
                (lp (cons r acc)))))))

  (method (%best-pop-idx)
    (let ((bi 0) (bf 1e300))
      (for* (i 0 popsize)
        (let ((v (vector-ref pop-f i)))
          (when (< v bf) (setq bf v bi i))))
      bi))

  (method (%internal-ask)
    (let ((meta (make-dict)))
      (if (< init-idx popsize)
          (let* ((idx init-idx)
                 (z0  (param 'standardized-data))
                 (z   (if (= idx 0) z0 (%ng-vadd z0 (%ng-vscale scale (%ng-randn-vec dim))))))
            (setq init-idx (+ init-idx 1))
            (dict-set! meta 'slot idx)
            (param 'spawn-child z meta))
          (let* ((idx  (modulo cursor popsize))
                 (_    (setq cursor (+ cursor 1)))
                 (base (vector-ref pop-x idx))
                 (ds   (self '%pick-distinct idx 3))
                 (xa   (if (or (eq? strategy 'best) (and (eq? crossover 'twopoints) (< (%ng-rand) 0.5)))
                           (vector-ref pop-x (self '%best-pop-idx))
                           (vector-ref pop-x (list-ref ds 0))))
                 (xb   (vector-ref pop-x (list-ref ds 1)))
                 (xc   (vector-ref pop-x (list-ref ds 2)))
                 ;; Dithered F in [0.45, 0.95] prevents stagnation on rugged multimodal landscapes!
                 (Fj   (* F (+ 0.65 (* 0.7 (%ng-rand)))))
                 (mut  (%ng-vadd xa (%ng-vscale Fj (%ng-vsub xb xc))))
                 (trial
                  (if (eq? crossover 'twopoints)
                      ;; Nevergrad signature TwoPointsDE circular contiguous slice crossover!
                      (let* ((a (%ng-randint dim))
                             (b (%ng-randint dim))
                             (lo (min a b)) (hi (max a b)))
                        (let lp ((j 0) (acc '()))
                          (if (>= j dim) (reverse acc)
                              (lp (+ j 1)
                                  (cons (if (and (>= j lo) (<= j hi)) (list-ref mut j) (list-ref base j))
                                        acc)))))
                      ;; Classic binomial crossover
                      (let ((jrand (%ng-randint dim)))
                        (let lp ((j 0) (acc '()))
                          (if (>= j dim) (reverse acc)
                              (lp (+ j 1)
                                  (cons (if (or (= j jrand) (< (%ng-rand) CR)) (list-ref mut j) (list-ref base j))
                                        acc))))))))
            (dict-set! meta 'slot idx)
            (param 'spawn-child trial meta)))))

  (method (%internal-tell! cand eff-l)
    (let ((idx (dict-ref (cand 'meta) 'slot 0)))
      (when (or (not (vector-ref pop-x idx)) (<= eff-l (vector-ref pop-f idx)))
        (vector-set! pop-x idx (cand 'data))
        (vector-set! pop-f idx eff-l)))))

(define-class TwoPointsDE (DE)
  "Nevergrad's signature `TwoPointsDE` (Differential Evolution with two-point crossover — excels on multimodal/rugged landscapes!)."
  (constructor (p . opts)
    (apply super 'init p (append opts '(crossover twopoints)))
    (setq name "TwoPointsDE")))

;; ==================== 7. Particle Swarm Optimization (`PSO`) ====================

(define-class PSO (BaseOptimizer)
  "Clerc-Kennedy constricted Particle Swarm Optimization (`PSO`).
Options: `'popsize #f`, `'omega 0.7298`, `'phip 1.4962`, `'phig 1.4962`, `'scale 1.0`."
  (fields
    (popsize 20)
    (omega 0.7298) (phip 1.4962) (phig 1.4962) (scale 1.0)
    (pos #f) (vel #f) (pbest-x #f) (pbest-f #f)
    (gbest-x #f) (gbest-f 1e300)
    (cursor 0))

  (constructor (p . opts)
    (let* ((cfg (self '%init-base! "PSO" p opts))
           (ps  (max 6 (or (dict-ref cfg 'popsize #f) (min 40 (max 12 (* 3 dim)))))))
      (setq popsize ps
            omega   (* 1.0 (dict-ref cfg 'omega 0.7298))
            phip    (* 1.0 (dict-ref cfg 'phip 1.4962))
            phig    (* 1.0 (dict-ref cfg 'phig 1.4962))
            scale   (* 1.0 (dict-ref cfg 'scale 1.0))
            pos     (make-vector ps #f)
            vel     (make-vector ps #f)
            pbest-x (make-vector ps #f)
            pbest-f (make-vector ps 1e300)
            gbest-x (param 'standardized-data)
            gbest-f 1e300
            cursor  0)
      (let ((z0 (param 'standardized-data)))
        (for* (i 0 ps)
          (vector-set! pos i (if (= i 0) z0 (%ng-vadd z0 (%ng-vscale scale (%ng-randn-vec dim)))))
          (vector-set! vel i (%ng-vscale (* 0.2 scale) (%ng-randn-vec dim)))))))

  (method (%internal-ask)
    (let* ((idx (modulo cursor popsize))
           (_   (setq cursor (+ cursor 1)))
           (meta (make-dict)))
      (when (>= cursor popsize)
        ;; Update particle velocity & position once initialized
        (let* ((xi (vector-ref pos idx))
               (vi (vector-ref vel idx))
               (pb (or (vector-ref pbest-x idx) xi))
               (gb (or gbest-x xi))
               (new-v (let lp ((j 0) (acc '()))
                        (if (>= j dim) (reverse acc)
                            (let ((rp (%ng-rand)) (rg (%ng-rand)))
                              (lp (+ j 1)
                                  (cons (+ (* omega (list-ref vi j))
                                           (* phip rp (- (list-ref pb j) (list-ref xi j)))
                                           (* phig rg (- (list-ref gb j) (list-ref xi j))))
                                        acc))))))
               (new-x (%ng-vadd xi new-v)))
          (vector-set! vel idx new-v)
          (vector-set! pos idx new-x)))
      (dict-set! meta 'slot idx)
      (param 'spawn-child (vector-ref pos idx) meta)))

  (method (%internal-tell! cand eff-l)
    (let ((idx (dict-ref (cand 'meta) 'slot 0)))
      (when (< eff-l (vector-ref pbest-f idx))
        (vector-set! pbest-f idx eff-l)
        (vector-set! pbest-x idx (cand 'data)))
      (when (< eff-l gbest-f)
        (setq gbest-f eff-l gbest-x (cand 'data))))))

;; ==================== 8. SPSA (2-Eval Simultaneous Perturbation Gradient Estimator!) ====================

(define-class SPSA (BaseOptimizer)
  "Simultaneous Perturbation Stochastic Approximation (`SPSA`, Spall 1992) with Adam momentum!
Estimates the FULL D-dimensional gradient in ONLY 2 function evaluations per step using Rademacher +/-1 perturbations.
Ideal for high-dimensional or noisy black-box objectives!
Options: `'lr 0.15`, `'c 0.1`, `'gamma 0.101`, `'alpha 0.602`."
  (fields
    (x-cur '())
    (lr 0.15) (c0 0.1) (gamma 0.101)
    (step-k 0)
    (phase 'plus)   ; 'plus -> 'minus -> update
    (delta '())
    (f-plus 0.0)
    (m-vec '())
    (v-vec '()))

  (constructor (p . opts)
    (let ((cfg (self '%init-base! "SPSA" p opts)))
      (setq x-cur (param 'standardized-data)
            lr    (* 1.0 (dict-ref cfg 'lr 0.15))
            c0    (* 1.0 (dict-ref cfg 'c 0.1))
            gamma (* 1.0 (dict-ref cfg 'gamma 0.101))
            step-k 0 phase 'plus delta '() f-plus 0.0
            m-vec (let lp ((i 0) (a '())) (if (>= i dim) a (lp (+ i 1) (cons 0.0 a))))
            v-vec (let lp ((i 0) (a '())) (if (>= i dim) a (lp (+ i 1) (cons 0.0 a)))))))

  (method (%internal-ask)
    (let* ((ck   (/ c0 (expt (+ 1.0 step-k) gamma)))
           (meta (make-dict)))
      (if (eq? phase 'plus)
          (let ((d (let lp ((i 0) (a '()))
                     (if (>= i dim) (reverse a)
                         (lp (+ i 1) (cons (if (< (%ng-rand) 0.5) -1.0 1.0) a))))))
            (setq delta d phase 'minus)
            (dict-set! meta 'side 'plus)
            (dict-set! meta 'ck ck)
            (param 'spawn-child (%ng-vadd x-cur (%ng-vscale ck d)) meta))
          (begin
            (setq phase 'plus)
            (dict-set! meta 'side 'minus)
            (dict-set! meta 'ck ck)
            (param 'spawn-child (%ng-vsub x-cur (%ng-vscale ck delta)) meta)))))

  (method (%internal-tell! cand eff-l)
    (let ((side (dict-ref (cand 'meta) 'side 'plus))
          (ck   (dict-ref (cand 'meta) 'ck c0)))
      (if (eq? side 'plus)
          (setq f-plus eff-l)
          ;; Compute 2-point gradient estimate g_j = (f+ - f-) / (2 * ck * delta_j) + Adam update!
          (let* ((_    (setq step-k (+ step-k 1)))
                 (df   (/ (- f-plus eff-l) (max 1e-12 (* 2.0 ck))))
                 (g    (map (lambda (dj) (/ df dj)) delta))
                 (b1   0.85) (b2 0.99) (eps 1e-8)
                 (nm   (map (lambda (m gi) (+ (* b1 m) (* (- 1.0 b1) gi))) m-vec g))
                 (nv   (map (lambda (v gi) (+ (* b2 v) (* (- 1.0 b2) gi gi))) v-vec g))
                 (bc1  (- 1.0 (expt b1 step-k)))
                 (bc2  (- 1.0 (expt b2 step-k)))
                 (step-lr (* lr (+ 0.1 (* 0.9 (/ 1.0 (sqrt (+ 1.0 (* 0.04 step-k))))))))
                 (nx   (map (lambda (xj mj vj)
                              (- xj (* step-lr (/ (/ mj bc1) (+ (sqrt (/ vj bc2)) eps)))))
                            x-cur nm nv)))
            (setq m-vec nm v-vec nv x-cur nx))))))

;; ==================== 9. Nelder-Mead Simplex (`NelderMead`) ====================

(define-class NelderMead (BaseOptimizer)
  "Derivative-free Nelder-Mead Simplex optimizer (reflection, expansion, contraction, shrink) in Ask-and-Tell form!"
  (fields
    (step-init 0.5)
    (simplex '())       ; list of `(z-list . loss)` of length D+1
    (init-i 0)
    (state 'init)       ; 'init | 'reflect | 'expand | 'contract | 'shrink
    (centroid '())
    (x-ref '()) (f-ref 1e300)
    (shrink-i 1))

  (constructor (p . opts)
    (let ((cfg (self '%init-base! "NelderMead" p opts)))
      (setq step-init (* 1.0 (dict-ref cfg 'step 0.5))
            simplex '() init-i 0 state 'init centroid '() x-ref '() f-ref 1e300 shrink-i 1)))

  (method (%compute-centroid sorted)
    ;; Mean of best D vertices (excluding worst vertex at index D)
    (let ((acc (let lp ((j 0) (a '())) (if (>= j dim) a (lp (+ j 1) (cons 0.0 a))))))
      (for* (i 0 dim)
        (setq acc (%ng-vadd acc (car (list-ref sorted i)))))
      (%ng-vscale (/ 1.0 dim) acc)))

  (method (%internal-ask)
    (cond
      ((eq? state 'init)
       (let* ((z0 (param 'standardized-data))
              (z  (if (= init-i 0)
                      z0
                      (let lp ((j 0) (acc '()))
                        (if (>= j dim) (reverse acc)
                            (lp (+ j 1) (cons (+ (list-ref z0 j) (if (= j (- init-i 1)) step-init 0.0)) acc)))))))
         (setq init-i (+ init-i 1))
         (param 'spawn-child z)))
      ((eq? state 'reflect)
       (let* ((sorted (%ng-sort-by simplex cdr))
              (xw     (car (list-ref sorted dim)))
              (c      (self '%compute-centroid sorted))
              (xr     (%ng-vadd c (%ng-vsub c xw))))
         (setq simplex sorted centroid c x-ref xr)
         (param 'spawn-child xr)))
      ((eq? state 'expand)
       (let ((xe (%ng-vadd centroid (%ng-vscale 2.0 (%ng-vsub x-ref centroid)))))
         (param 'spawn-child xe)))
      ((eq? state 'contract)
       (let* ((xw (car (list-ref simplex dim)))
              (xc (if (< f-ref (cdr (list-ref simplex dim)))
                      (%ng-vadd centroid (%ng-vscale 0.5 (%ng-vsub x-ref centroid)))
                      (%ng-vadd centroid (%ng-vscale 0.5 (%ng-vsub xw centroid))))))
         (param 'spawn-child xc)))
      ((eq? state 'shrink)
       (let* ((xb (car (car simplex)))
              (xi (car (list-ref simplex shrink-i)))
              (xs (%ng-vadd xb (%ng-vscale 0.5 (%ng-vsub xi xb)))))
         (param 'spawn-child xs)))
      (else (param 'sample))))

  (method (%replace-at lst idx item)
    (let lp ((xs lst) (i 0) (acc '()))
      (if (null? xs) (reverse acc)
          (lp (cdr xs) (+ i 1) (cons (if (= i idx) item (car xs)) acc)))))

  (method (%internal-tell! cand eff-l)
    (let ((z (cand 'data)))
      (cond
        ((eq? state 'init)
         (setq simplex (append simplex (list (cons z eff-l))))
         (when (>= (length simplex) (+ dim 1))
           (setq state 'reflect)))
        ((eq? state 'reflect)
         (let ((f-best   (cdr (car simplex)))
               (f-second (cdr (list-ref simplex (- dim 1))))
               (f-worst  (cdr (list-ref simplex dim))))
           (setq f-ref eff-l)
           (cond
             ((< eff-l f-best)
              (setq state 'expand))
             ((< eff-l f-second)
              (setq simplex (self '%replace-at simplex dim (cons z eff-l))
                    state 'reflect))
             (else
              (setq state 'contract)))))
        ((eq? state 'expand)
         (if (< eff-l f-ref)
             (setq simplex (self '%replace-at simplex dim (cons z eff-l)))
             (setq simplex (self '%replace-at simplex dim (cons x-ref f-ref))))
         (setq state 'reflect))
        ((eq? state 'contract)
         (let ((f-worst (cdr (list-ref simplex dim))))
           (if (< eff-l (min f-ref f-worst))
               (setq simplex (self '%replace-at simplex dim (cons z eff-l))
                     state 'reflect)
               (setq state 'shrink shrink-i 1))))
        ((eq? state 'shrink)
         (setq simplex (self '%replace-at simplex shrink-i (cons z eff-l))
               shrink-i (+ shrink-i 1))
         (when (> shrink-i dim)
           (setq state 'reflect)))))))

;; ==================== 10. Powell's Conjugate Direction Method (`Powell`) ====================

(define-class Powell (BaseOptimizer)
  "Powell's derivative-free conjugate direction method with adaptive 1D pattern line searches!"
  (fields
    (x-cur '()) (f-cur 1e300)
    (dirs '())       ; list of D direction vectors
    (dir-idx 0)
    (x-cycle-start '())
    (step-sz 0.5)
    (probe-side 'pos)
    (f-pos 1e300)
    (improved-dir? #f)
    (inited? #f))

  (constructor (p . opts)
    (let ((cfg (self '%init-base! "Powell" p opts)))
      (setq x-cur (param 'standardized-data)
            f-cur 1e300
            step-sz (* 1.0 (dict-ref cfg 'step 0.6))
            dir-idx 0 probe-side 'pos f-pos 1e300 improved-dir? #f inited? #f
            x-cycle-start (param 'standardized-data)
            dirs (let lp ((i 0) (acc '()))
                   (if (>= i dim) (reverse acc)
                       (lp (+ i 1)
                           (cons (let e ((j 0) (v '()))
                                   (if (>= j dim) (reverse v) (e (+ j 1) (cons (if (= i j) 1.0 0.0) v))))
                                 acc)))))))

  (method (%internal-ask)
    (if (not inited?)
        (param 'spawn-child x-cur)
        (let* ((d (list-ref dirs dir-idx))
               (s (if (eq? probe-side 'pos) step-sz (- step-sz))))
          (param 'spawn-child (%ng-vadd x-cur (%ng-vscale s d))))))

  (method (%internal-tell! cand eff-l)
    (if (not inited?)
        (setq inited? #t x-cur (cand 'data) f-cur eff-l x-cycle-start (cand 'data))
        (cond
          ((eq? probe-side 'pos)
           (if (< eff-l f-cur)
               (begin
                 (setq x-cur (cand 'data) f-cur eff-l improved-dir? #t
                       step-sz (min 4.0 (* step-sz 1.15))))
               (setq f-pos eff-l probe-side 'neg)))
          (else
           (if (< eff-l f-cur)
               (setq x-cur (cand 'data) f-cur eff-l improved-dir? #t
                     step-sz (min 4.0 (* step-sz 1.15)) probe-side 'pos)
               (begin
                 ;; Advance to next direction
                 (setq probe-side 'pos
                       dir-idx (+ dir-idx 1))
                 (when (>= dir-idx dim)
                   ;; Replace the direction most aligned with net displacement `disp` to keep basis full-rank!
                   (let* ((disp (%ng-vsub x-cur x-cycle-start))
                          (dn   (%ng-vnorm disp)))
                     (when (> dn 1e-8)
                       (let ((unit (%ng-vscale (/ 1.0 dn) disp))
                             (best-k 0) (best-align -1.0))
                         (for* (k 0 dim)
                           (let ((al (abs (%ng-vdot (list-ref dirs k) unit))))
                             (when (> al best-align)
                               (setq best-align al best-k k))))
                         (when (> best-align 0.5)
                           (setq dirs
                                 (let lp ((ds dirs) (k 0) (acc '()))
                                   (if (null? ds) (reverse acc)
                                       (lp (cdr ds) (+ k 1) (cons (if (= k best-k) unit (car ds)) acc))))))))
                     (unless improved-dir?
                       (setq step-sz (max 1e-9 (* step-sz 0.5))))
                     (setq dir-idx 0 improved-dir? #f x-cycle-start x-cur))))))))))

;; ==================== 11. Gaussian Process Bayesian Optimization (`BayesOpt`) ====================

(define-class BayesOpt (BaseOptimizer)
  "Sample-efficient Gaussian Process Bayesian Optimization (`Matérn-5/2` kernel + `linalg-cholesky`/`linalg-solve`
+ Expected Improvement / UCB acquisition over Halton/random candidate pool)!
Ideal for expensive black-box objectives & hyperparameter tuning with small budgets (15–80 evals).
Options: `'init-points #f`, `'acq 'ei|'ucb`, `'kappa 2.0`, `'lengthscale 1.0`, `'noise 1e-5`."
  (fields
    (n-init 6)
    (acq 'ei)
    (kappa 2.0)
    (ls 1.0)
    (noise 1e-5)
    (pool-size 160)
    (obs-x '())    ; list of latent lists
    (obs-y '())    ; list of scalar losses
    (qmc #f))

  (constructor (p . opts)
    (let ((cfg (self '%init-base! "BayesOpt" p opts)))
      (setq n-init    (max 4 (or (dict-ref cfg 'init-points #f) (min (quotient budget 3) (max 5 (+ dim 3)))))
            acq       (dict-ref cfg 'acq 'ei)
            kappa     (* 1.0 (dict-ref cfg 'kappa 2.0))
            ls        (* 1.0 (dict-ref cfg 'lengthscale (sqrt (* 1.0 dim))))
            noise     (* 1.0 (dict-ref cfg 'noise 1e-5))
            pool-size (dict-ref cfg 'pool-size 160)
            obs-x     '()
            obs-y     '()
            qmc       (HaltonSearch param 'budget (max 20 n-init) 'scale 1.2))))

  ;; Vectorized Matérn-5/2 kernel matrix K(A [m, D], B [n, D]) -> [m, n]
  (method (%matern52 A B)
    (let* ((A2  (tensor-sum (* A A) 1))
           (B2  (tensor-sum (* B B) 1))
           (m   (car (A 'shape)))
           (n   (car (B 'shape)))
           (d2  (tensor-clamp (+ (A2 'view (list m 1)) (B2 'view (list 1 n))
                                 (* -2.0 (tensor-mm A (tensor-t B))))
                              0.0 1e12))
           (r   (/ (tensor-sqrt (+ d2 1e-12)) (max 1e-6 ls)))
           (s5r (* 2.23606797749979 r)))
      (* (+ 1.0 s5r (* (/ 5.0 3.0) (* r r))) (tensor-exp (- s5r)))))

  ;; Standard normal PDF and CDF (Abramowitz & Stegun) for Expected Improvement
  (method (%norm-pdf z) (* 0.3989422804014327 (exp (* -0.5 z z))))
  (method (%norm-cdf z)
    (let* ((az (abs z))
           (t1 (/ 1.0 (+ 1.0 (* 0.2316419 az))))
           (poly (* t1 (+ 0.319381530 (* t1 (+ -0.356563782 (* t1 (+ 1.781477937 (* t1 (+ -1.821255978 (* t1 1.330274429))))))))))
           (p  (- 1.0 (* (self '%norm-pdf az) poly))))
      (if (>= z 0.0) p (- 1.0 p))))

  (method (%internal-ask)
    (if (< (length obs-x) n-init)
        (qmc 'ask)
        (try
          (let* ((N    (length obs-x))
                 (Xtr  (tensor obs-x 'dtype 'float64))                         ; [N, D]
                 (yraw (tensor obs-y 'dtype 'float64))                         ; [N]
                 (ym   ((tensor-mean yraw) 'item))
                 (ys   (max 1e-6 (sqrt ((tensor-var yraw) 'item))))
                 (yn   (/ (- yraw ym) ys))                                     ; standardized targets
                 (ybest ((yn 'min) 'item))
                 ;; Fit GP kernel + Cholesky/solve
                 (K    (+ (self '%matern52 Xtr Xtr) (* (+ noise 1e-5) (tensor-eye N 'dtype 'float64))))
                 (alpha (linalg-solve K (yn 'view (list N 1))))                ; [N, 1]
                 ;; Build candidate pool: half global Gaussian, half local perturbations around best!
                 (best-z (if best-cand (best-cand 'data) (param 'standardized-data)))
                 (z0     (param 'standardized-data))
                 (cands  (let lp ((i 0) (acc '()))
                           (if (>= i pool-size) (reverse acc)
                               (let ((z (cond
                                          ((< i (quotient pool-size 2))
                                           (%ng-vadd z0 (%ng-vscale 1.4 (%ng-randn-vec dim))))
                                          ((< i (quotient (* 3 pool-size) 4))
                                           (%ng-vadd best-z (%ng-vscale 0.35 (%ng-randn-vec dim))))
                                          (else
                                           (%ng-vadd best-z (%ng-vscale 0.08 (%ng-randn-vec dim)))))))
                                 (lp (+ i 1) (cons z acc))))))
                 (Xte   (tensor cands 'dtype 'float64))                        ; [M, D]
                 (Ks    (self '%matern52 Xte Xtr))                             ; [M, N]
                 (mu    (((tensor-mm Ks alpha) 'reshape (list pool-size)) '->list))
                 (V     (linalg-solve K (tensor-t Ks)))                        ; [N, M]
                 (var-t (tensor-clamp (- 1.0 (tensor-sum (* (tensor-t Ks) V) 0)) 1e-9 10.0))
                 (stds  ((tensor-sqrt var-t) '->list))
                 (best-i 0) (best-acq -1e300))
            (for* (i 0 pool-size)
              (let* ((m  (list-ref mu i))
                     (sd (list-ref stds i))
                     (sc (if (eq? acq 'ucb)
                             (- (* kappa sd) m)   ; minimize m - kappa*sd <=> maximize kappa*sd - m
                             (let* ((imp (- ybest m 0.01))
                                    (zz  (/ imp (max 1e-9 sd))))
                               (+ (* imp (self '%norm-cdf zz)) (* sd (self '%norm-pdf zz)))))))
                (when (> sc best-acq)
                  (setq best-acq sc best-i i))))
            (param 'spawn-child (list-ref cands best-i)))
          (catch _ (param 'sample)))))

  (method (%internal-tell! cand eff-l)
    (setq obs-x (append obs-x (list (cand 'data)))
          obs-y (append obs-y (list eff-l)))))

;; ==================== 12. NGOpt (Nevergrad's Automatic Meta-Optimizer Wizard!) ====================

(define-class NGOpt (BaseOptimizer)
  "Nevergrad's signature Automatic Meta-Optimizer Wizard (`NGOpt`)!
Automatically selects the best derivative-free algorithm based on:
  - Problem dimension `D`
  - Evaluation `budget`
  - Discrete / mixed vs continuous `Parameter` instrumentation
  - Bounded vs unbounded search space
  - Optional `'noisy? #t` flag
Delegates all `ask`/`tell`/`provide-recommendation` calls transparently to the chosen solver!"
  (fields
    (delegate #f)
    (chosen-name ""))

  (constructor (p . opts)
    (let* ((cfg    (self '%init-base! "NGOpt" p opts))
           (noisy? (dict-ref cfg 'noisy? #f))
           (disc?  (param 'discrete?))
           (bnd?   (param 'bounded?))
           (choice
            (cond
              (noisy?
               (cons "TBPSA" (apply TBPSA param opts)))
              (disc?
               (if (and (>= budget (* 6 dim)) (<= dim 25))
                   (cons "TwoPointsDE" (apply TwoPointsDE param opts))
                   (cons "OnePlusOne"  (apply OnePlusOne param (append opts '(mutation fast-ga))))))
              ((and (<= budget 55) (<= dim 12))
               (cons "BayesOpt" (apply BayesOpt param opts)))
              ((> dim 40)
               (if (>= budget (* 3 dim))
                   (cons "DiagonalCMA" (apply DiagonalCMA param opts))
                   (cons "SPSA"        (apply SPSA param opts))))
              ((and bnd? (>= budget (* 12 dim)))
               (cons "TwoPointsDE" (apply TwoPointsDE param opts)))
              (else
               (cons "CMA" (apply CMA param opts))))))
      (setq chosen-name (car choice)
            delegate    (cdr choice)
            name        (format "NGOpt(~a)" chosen-name))))

  (method (chosen) chosen-name)
  (method (%internal-ask) (delegate 'ask))
  (method (%internal-tell! cand eff-l) (delegate 'tell cand eff-l))
  (method (%internal-recommend) (delegate 'provide-recommendation)))

;; ==================== Optimizer Registry & Factory ====================

(define *ng-optimizer-registry*
  (list (cons 'NGOpt        NGOpt)
        (cons 'CMA          CMA)
        (cons 'DiagonalCMA  DiagonalCMA)
        (cons 'OnePlusOne   OnePlusOne)
        (cons 'DE           DE)
        (cons 'TwoPointsDE  TwoPointsDE)
        (cons 'PSO          PSO)
        (cons 'SPSA         SPSA)
        (cons 'TBPSA        TBPSA)
        (cons 'NelderMead   NelderMead)
        (cons 'Powell       Powell)
        (cons 'BayesOpt     BayesOpt)
        (cons 'HaltonSearch HaltonSearch)
        (cons 'LHSSearch    LHSSearch)
        (cons 'RandomSearch RandomSearch)))

(define (optimizers)
  "Return list of all registered Nevergrad optimizer names."
  (map car *ng-optimizer-registry*))

(define (make-optimizer opt-name param . opts)
  "Instantiate any Nevergrad optimizer by symbol/string name (e.g. `(ng.make-optimizer 'CMA param 'budget 300)`)."
  (let* ((sym (if (string? opt-name) (string->symbol opt-name) opt-name))
         (hit (assoc sym *ng-optimizer-registry*)))
    (unless hit
      (error "nevergrad: unknown optimizer (see `(ng.optimizers)`):" opt-name))
    (apply (cdr hit) param opts)))
