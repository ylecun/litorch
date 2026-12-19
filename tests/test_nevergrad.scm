;; ============================================================================
;; tests/test_nevergrad.scm — Automated Test Suite for `packages/nevergrad`
;; ============================================================================
;;
;; Verifies:
;;   1. Parameterization (`Array`, `Scalar`, `Log`, `Choice`, `TransitionChoice`,
;;      `Instrumentation`, `Tuple`) encoding/decoding & bounds/integer casting.
;;   2. Continuous ill-conditioned optimization: `CMA` vs `DiagonalCMA` vs `Powell`
;;      vs `NelderMead` on Ellipsoid (kappa=1e6) & Rosenbrock!
;;   3. Multimodal optimization: `TwoPointsDE` & `PSO` on Rastrigin / Ackley.
;;   4. High-dimensional zeroth-order optimization: `DiagonalCMA` & `SPSA` (D=40).
;;   5. Noisy black-box optimization: `TBPSA` recommending accurate mean on noisy sphere.
;;   6. Sample-efficient GP `BayesOpt` (budget=35) on smooth 2D objective.
;;   7. Mixed continuous/log/discrete/categorical hyperparameter tuning via `NGOpt`.
;;   8. Constrained black-box optimization (`c(x) <= 0`) + parallel `WorkerPool` batching.

(import "nevergrad" as 'ng)
(import "remote")

(define *tests-passed* 0)
(define *tests-failed* 0)

(define (assert-true msg cond)
  (if cond
      (setq *tests-passed* (+ *tests-passed* 1))
      (begin
        (setq *tests-failed* (+ *tests-failed* 1))
        (display (format "  FAIL: ~a\n" msg)))))

(define (assert-eq msg expected actual)
  (assert-true (format "~a (expected ~a, got ~a)" msg expected actual)
               (equal? expected actual)))

(display "=== Testing packages/nevergrad (Zeroth-Order Optimization) ===\n")

;; ---- 1. Parameterization (`ng.p.*` Instrumentation) ----
(display "[1/8] Parameterization (Array, Scalar, Log, Choice, TransitionChoice, Instrumentation)...\n")
(let* ((p-arr (ng.Array '(2 3) 'lower -1.0 'upper 2.0))
       (c-arr (p-arr 'sample))
       (v-arr (c-arr 'value)))
  (assert-eq   "Array dim = 6"         6      (p-arr 'dimension))
  (assert-eq   "Array shape = (2 3)"   '(2 3) (v-arr 'shape))
  (assert-true "Array respects bounds" (and (>= ((v-arr 'min) 'item) -1.0001)
                                            (<= ((v-arr 'max) 'item)  2.0001))))

(let* ((p-log (ng.Log 'lower 1e-4 'upper 1e-1))
       (v-log ((p-log 'sample) 'value)))
  (assert-true "Log stays in [1e-4, 1e-1]" (and (>= v-log 1e-4) (<= v-log 1e-1))))

(let* ((p-int (ng.Scalar 'lower 1 'upper 8 'integer? #t))
       (v-int ((p-int 'sample) 'value)))
  (assert-true "Integer Scalar is int in [1,8]" (and (integer? v-int) (>= v-int 1) (<= v-int 8))))

(let* ((space (ng.Instrumentation
                'lr     (ng.Log 'lower 1e-4 'upper 1e-1)
                'hidden (ng.TransitionChoice '(32 64 128 256))
                'act    (ng.Choice '("relu" "gelu" "tanh"))
                'w      (ng.Array '(3) 'lower -2.0 'upper 2.0)))
       (cand  (space 'sample))
       (cfg   (cand 'value)))
  (assert-eq   "Instrumentation total dim = 1+1+3+3 = 8" 8 (space 'dimension))
  (assert-true "Instrumentation discrete? = #t"          (space 'discrete?))
  (assert-true "Instrumentation decodes 'act in list"    (not (not (member (dict-ref cfg 'act) '("relu" "gelu" "tanh")))))
  (assert-true "Instrumentation decodes 'hidden in list" (not (not (member (dict-ref cfg 'hidden) '(32 64 128 256)))))
  (assert-eq   "Instrumentation decodes 'w shape (3)"    '(3) ((dict-ref cfg 'w) 'shape)))

;; ---- 2. CMA-ES on Ill-Conditioned Ellipsoid (kappa=1e6) & Rosenbrock ----
(display "[2/8] CMA-ES, Powell & NelderMead on Ellipsoid (kappa=1e6) and Rosenbrock...\n")
(let* ((opt-cma (ng.CMA (ng.Array '(4) 'init 2.0) 'budget 1200 'sigma 1.2 'seed 42))
       (rec-cma (opt-cma 'minimize ng.bench-ellipsoid))
       (loss    (ng.bench-ellipsoid (rec-cma 'value))))
  (display (format "  CMA Ellipsoid (D=4, kappa=1e6): loss = ~a\n" loss))
  (assert-true (format "CMA solves Ellipsoid < 1e-2 (got ~a)" loss) (< loss 1e-2))
  (assert-eq   "CMA history length = 1200" 1200 (length (opt-cma 'history))))

(let* ((opt-nm (ng.NelderMead (ng.Array '(2) 'init -1.2) 'budget 220 'seed 42))
       (rec-nm (opt-nm 'minimize ng.bench-rosenbrock))
       (loss   (ng.bench-rosenbrock (rec-nm 'value))))
  (display (format "  NelderMead Rosenbrock (D=2): loss = ~a\n" loss))
  (assert-true (format "NelderMead solves 2D Rosenbrock < 1e-2 (got ~a)" loss) (< loss 1e-2)))

(let* ((opt-pw (ng.Powell (ng.Array '(3) 'init 1.5) 'budget 220 'seed 42))
       (rec-pw (opt-pw 'minimize ng.bench-sphere))
       (loss   (ng.bench-sphere (rec-pw 'value))))
  (assert-true (format "Powell solves 3D sphere < 1e-4 (got ~a)" loss) (< loss 1e-4)))

;; ---- 3. Multimodal Optimization (`TwoPointsDE` & `PSO` on Ackley) ----
(display "[3/8] TwoPointsDE & PSO on multimodal Ackley function...\n")
(let* ((p      (ng.Array '(4) 'lower -5.0 'upper 5.0 'init 2.5))
       (opt-de (ng.TwoPointsDE p 'budget 450 'seed 7))
       (rec-de (opt-de 'minimize ng.bench-ackley))
       (l-de   (ng.bench-ackley (rec-de 'value)))
       (opt-ps (ng.PSO p 'budget 350 'seed 7))
       (rec-ps (opt-ps 'minimize ng.bench-ackley))
       (l-ps   (ng.bench-ackley (rec-ps 'value))))
  (display (format "  Ackley (D=4): TwoPointsDE=~a, PSO=~a\n" l-de l-ps))
  (assert-true (format "TwoPointsDE Ackley < 0.5 (got ~a)" l-de) (< l-de 0.5))
  (assert-true (format "PSO Ackley < 1.5 (got ~a)" l-ps)         (< l-ps 1.5)))

;; ---- 4. High-Dimensional Optimization (`DiagonalCMA` & `SPSA`, D=40) ----
(display "[4/8] High-dimensional DiagonalCMA & SPSA (D=40)...\n")
(let* ((p40     (ng.Array '(40) 'init 1.5))
       (init-l  (ng.bench-sphere ((p40 'spawn-child (p40 'standardized-data)) 'value)))
       (opt-dc  (ng.DiagonalCMA p40 'budget 600 'sigma 0.8 'seed 42))
       (rec-dc  (opt-dc 'minimize ng.bench-sphere))
       (l-dc    (ng.bench-sphere (rec-dc 'value)))
       (opt-sp  (ng.SPSA p40 'budget 300 'lr 0.25 'c 0.1 'seed 42))
       (rec-sp  (opt-sp 'minimize ng.bench-sphere))
       (l-sp    (ng.bench-sphere (rec-sp 'value))))
  (display (format "  Sphere (D=40): init=~a -> DiagonalCMA=~a, SPSA=~a\n" init-l l-dc l-sp))
  (assert-true (format "DiagonalCMA reduces D=40 sphere >10x (got ~a)" l-dc) (< l-dc (* 0.1 init-l)))
  (assert-true (format "SPSA reduces D=40 sphere >10x (got ~a)" l-sp)        (< l-sp (* 0.1 init-l))))

;; ---- 5. Noisy Black-Box Optimization (`TBPSA`) ----
(display "[5/8] TBPSA on noisy sphere (noise std=0.6)...\n")
(let* ((p       (ng.Array '(3) 'init 2.0))
       (opt-tb  (ng.TBPSA p 'budget 260 'sigma 1.0 'seed 42))
       (rec-tb  (opt-tb 'minimize (lambda (x) (ng.bench-noisy-sphere x 0.6))))
       (true-l  (ng.bench-sphere (rec-tb 'value))))
  (display (format "  TBPSA noisy sphere true loss at mean rec = ~a\n" true-l))
  (assert-true (format "TBPSA denoises sphere < 0.35 (got ~a)" true-l) (< true-l 0.35)))

;; ---- 6. Sample-Efficient GP Bayesian Optimization (`BayesOpt`) ----
(display "[6/8] GP Bayesian Optimization (Matérn-5/2 + EI, budget=35)...\n")
(let* ((p       (ng.Array '(2) 'lower -3.0 'upper 3.0))
       (target  (lambda (x)
                  (let* ((xs (x '->list)) (a (- (car xs) 1.1)) (b (+ (cadr xs) 0.7)))
                    (+ (* a a) (* 2.0 b b)))))
       (opt-bo  (ng.BayesOpt p 'budget 35 'acq 'ei 'seed 42))
       (rec-bo  (opt-bo 'minimize target))
       (l-bo    (target (rec-bo 'value))))
  (display (format "  BayesOpt (budget=35): loss = ~a at ~a\n" l-bo ((rec-bo 'value) '->list)))
  (assert-true (format "BayesOpt finds optimum < 0.15 in 35 evals (got ~a)" l-bo) (< l-bo 0.15)))

;; ---- 7. Mixed Hyperparameter Optimization & `NGOpt` Wizard ----
(display "[7/8] NGOpt wizard on mixed continuous/log/discrete/categorical HPO...\n")
(let* ((space (ng.Instrumentation
                'lr     (ng.Log 'lower 1e-4 'upper 1e-1)
                'hidden (ng.TransitionChoice '(16 32 64 128 256))
                'act    (ng.Choice '("relu" "gelu" "tanh"))
                'reg    (ng.Scalar 'lower 0.0 'upper 1.0)))
       ;; Synthetic HPO objective minimized at act="gelu", hidden=128, lr=0.005, reg=0.2
       (hpo-fn (lambda (cfg)
                 (let* ((lr   (dict-ref cfg 'lr))
                        (hid  (dict-ref cfg 'hidden))
                        (act  (dict-ref cfg 'act))
                        (reg  (dict-ref cfg 'reg))
                        (l-lr (let ((d (- (/ (log lr) (log 10.0)) (/ (log 0.005) (log 10.0))))) (* d d)))
                        (l-h  (let ((d (/ (- hid 128.0) 128.0))) (* d d)))
                        (l-a  (cond ((string=? act "gelu") 0.0) ((string=? act "relu") 0.35) (else 0.8)))
                        (l-r  (* (- reg 0.2) (- reg 0.2))))
                   (+ l-lr l-h l-a l-r))))
       (opt   (ng.NGOpt space 'budget 120 'seed 42))
       (rec   (opt 'minimize hpo-fn))
       (best  (rec 'value))
       (loss  (hpo-fn best)))
  (display (format "  NGOpt[~a] HPO: loss=~a | act=~a hidden=~a lr=~a reg=~a\n"
                   (opt 'chosen) loss (dict-ref best 'act) (dict-ref best 'hidden)
                   (dict-ref best 'lr) (dict-ref best 'reg)))
  (assert-true (format "NGOpt HPO loss < 0.12 (got ~a)" loss) (< loss 0.12))
  (assert-eq   "NGOpt found optimal activation gelu" "gelu" (dict-ref best 'act)))

;; ---- 8. Constrained Optimization, QMC, Benchmark Harness & Parallel WorkerPool ----
(display "[8/8] Constrained optimization, QMC, benchmark harness & parallel WorkerPool...\n")
(let* ((opt (ng.TwoPointsDE (ng.Array '(2) 'lower -3.0 'upper 3.0) 'budget 260 'seed 42))
       ;; Minimize (a-2)^2 + (b-2)^2 subject to a^2 + b^2 <= 1  => opt at (1/sqrt(2), 1/sqrt(2)), loss=(2-0.7071)^2*2 ~= 3.343
       (rec (opt 'minimize
              (lambda (x)
                (let* ((xs (x '->list)) (a (car xs)) (b (cadr xs))
                       (l  (+ (* (- a 2.0) (- a 2.0)) (* (- b 2.0) (- b 2.0))))
                       (c1 (- (+ (* a a) (* b b)) 1.0)))
                  (cons l (list c1))))
              'constrained? #t))
       (v   ((rec 'value) '->list))
       (r2  (+ (* (car v) (car v)) (* (cadr v) (cadr v)))))
  (assert-true (format "Constrained solution feasible r^2 <= 1.01 (got ~a)" r2) (<= r2 1.01))
  (assert-true (format "Constrained loss near 3.343 (got ~a)" (rec 'loss)) (< (rec 'loss) 3.6)))

;; QMC & Benchmark harness
(let ((res (ng.benchmark-optimizers ng.bench-sphere (ng.Array '(3) 'init 1.5)
             '(CMA OnePlusOne HaltonSearch LHSSearch RandomSearch)
             'budget 60 'seed 42)))
  (assert-eq   "Benchmark returned 5 solvers" 5 (length res))
  (assert-true "Benchmark report formatted"   (> (string-length (ng.benchmark-report res)) 80)))

;; Parallel WorkerPool ask-and-tell batching!
(let* ((pool (WorkerPool 2))
       (_    (pool 'broadcast '(define (par-obj x) ((tensor-sum (* x x)) 'item))))
       (opt  (ng.CMA (ng.Array '(4) 'init 2.0) 'budget 80 'num-workers 2 'seed 42))
       (rec  (opt 'minimize-parallel 'par-obj pool))
       (loss (ng.bench-sphere (rec 'value))))
  (pool 'close)
  (assert-true (format "Parallel WorkerPool CMA loss < 0.2 (got ~a)" loss) (< loss 0.2)))

(display (format "\n=== Nevergrad Tests Complete: ~a passed, ~a failed ===\n" *tests-passed* *tests-failed*))
(when (> *tests-failed* 0)
  (error "test_nevergrad: failures detected"))
