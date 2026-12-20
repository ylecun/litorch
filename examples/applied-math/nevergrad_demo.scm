;; ============================================================================
;; examples/applied-math/nevergrad_demo.scm — Zeroth-Order Optimization Showcase
;; ============================================================================
;;
;; Head-to-head benchmark of Meta/Facebook Nevergrad-style gradient-free
;; optimizers (`packages/nevergrad`) across four distinct black-box regimes:
;;   1. Ill-conditioned Ellipsoid (kappa = 10^6): CMA vs DiagonalCMA vs TwoPointsDE vs PSO vs SPSA vs Random
;;   2. Rugged Multimodal Ackley (D=5): TwoPointsDE vs PSO vs CMA vs OnePlusOne vs HaltonSearch
;;   3. Sample-Efficient Low-Budget GP BayesOpt (budget = 40) on 2D Branin-like contour + sampled points
;;   4. Mixed Continuous / Log / Discrete / Categorical Hyperparameter Tuning (`ng.Instrumentation` + `NGOpt`)
;;
;; Visualizes all 4 benchmarks cleanly using `packages/plot`!
;;
;; Usage:
;;   ./litorch examples/applied-math/nevergrad_demo.scm              ; Print tables + Interactive Qt 6 plots
;;   ./litorch examples/applied-math/nevergrad_demo.scm --smoke-test ; Print tables + Save /tmp/nevergrad_demo.png

(import "nevergrad" as 'ng)
(import "plot"      as 'plt)

(define *smoke-test?* (and (member "--smoke-test" *args*) #t))

(display "====================================================================\n")
(display "  LiTorch Zeroth-Order Optimization Showcase (`packages/nevergrad`)\n")
(display "====================================================================\n\n")

;; ---- 1. Ill-Conditioned Ellipsoid (D=4, kappa=10^6) ----
(display "[1] Ill-Conditioned Ellipsoid (D=4, kappa=10^6, budget=1000)...\n")
(define res-ellip
  (ng.benchmark-optimizers ng.bench-ellipsoid (ng.Array '(4) 'init 2.0)
    '(CMA DiagonalCMA Powell TwoPointsDE PSO SPSA RandomSearch)
    'budget 1000 'seed 42))
(display (ng.benchmark-report res-ellip))
(display "\n\n")

;; ---- 2. Multimodal Ackley (D=5, bounded [-5, 5]) ----
(display "[2] Multimodal Ackley (D=5, bounded [-5, 5], budget=320)...\n")
(define res-ack
  (ng.benchmark-optimizers ng.bench-ackley (ng.Array '(5) 'lower -5.0 'upper 5.0 'init 2.8)
    '(TwoPointsDE CMA PSO OnePlusOne HaltonSearch RandomSearch)
    'budget 320 'seed 7))
(display (ng.benchmark-report res-ack))
(display "\n\n")

;; ---- 3. Sample-Efficient GP Bayesian Optimization (budget=40) on 2D Multimodal Bowl ----
(display "[3] Sample-Efficient GP BayesOpt (Matérn-5/2 + EI, budget=40)...\n")
(define (bowl-2d x)
  (let* ((xs (if (tensor? x) (x '->list) x))
         (a (car xs)) (b (cadr xs)))
    (+ (* 0.35 (- a 1.1) (- a 1.1))
       (* 0.45 (+ b 0.8) (+ b 0.8))
       (* -0.8 (exp (- (+ (* (- a 1.1) (- a 1.1)) (* (+ b 0.8) (+ b 0.8))))))
       (* -0.45 (exp (- (+ (* (+ a 1.4) (+ a 1.4)) (* (- b 1.2) (- b 1.2))))))
       0.85)))

(define bo-pts-x '())
(define bo-pts-y '())
(define opt-bo (ng.BayesOpt (ng.Array '(2) 'lower -2.5 'upper 2.5) 'budget 40 'acq 'ei 'seed 42))
(define rec-bo
  (opt-bo 'minimize
    (lambda (x)
      (let ((xs (x '->list)))
        (setq bo-pts-x (append bo-pts-x (list (car xs)))
              bo-pts-y (append bo-pts-y (list (cadr xs)))))
      (bowl-2d x))))
(display (format "  BayesOpt best loss = ~a at ~a\n\n" (rec-bo 'loss) ((rec-bo 'value) '->list)))

;; ---- 4. Mixed Continuous / Log / Discrete / Categorical HPO (`NGOpt` Wizard) ----
(display "[4] Mixed-Space Neural Hyperparameter Tuning (`ng.Instrumentation` + `NGOpt`)...\n")
(define hpo-space
  (ng.Instrumentation
    'lr     (ng.Log 'lower 1e-4 'upper 1e-1)
    'hidden (ng.TransitionChoice '(16 32 64 128 256))
    'act    (ng.Choice '("relu" "gelu" "silu" "tanh"))
    'drop   (ng.Scalar 'lower 0.0 'upper 0.5)
    'layers (ng.Scalar 'lower 1 'upper 6 'integer? #t)))

(define (sim-hpo-loss cfg)
  (let* ((lr   (dict-ref cfg 'lr))
         (hid  (dict-ref cfg 'hidden))
         (act  (dict-ref cfg 'act))
         (drp  (dict-ref cfg 'drop))
         (lay  (dict-ref cfg 'layers))
         (l-lr (let ((d (- (/ (log lr) (log 10.0)) (/ (log 0.003) (log 10.0))))) (* 0.6 d d)))
         (l-h  (let ((d (/ (- hid 128.0) 128.0))) (* 0.5 d d)))
         (l-a  (cond ((string=? act "gelu") 0.0) ((string=? act "silu") 0.12) ((string=? act "relu") 0.3) (else 0.7)))
         (l-d  (* 1.2 (- drp 0.15) (- drp 0.15)))
         (l-l  (* 0.08 (- lay 3.0) (- lay 3.0))))
    (+ 0.05 l-lr l-h l-a l-d l-l)))

(define res-hpo
  (ng.benchmark-optimizers sim-hpo-loss hpo-space
    '(NGOpt TwoPointsDE OnePlusOne HaltonSearch RandomSearch)
    'budget 100 'seed 42))
(display (ng.benchmark-report res-hpo))
(let ((best ((dict-ref (car res-hpo) 'recommendation) 'value)))
  (display (format "\n  Best Config: lr=~a, hidden=~a, act=~a, drop=~a, layers=~a\n\n"
                   (/ (round (* (dict-ref best 'lr) 100000.0)) 100000.0)
                   (dict-ref best 'hidden) (dict-ref best 'act)
                   (/ (round (* (dict-ref best 'drop) 1000.0)) 1000.0)
                   (dict-ref best 'layers))))

;; ---- 5. Visualize All 4 Benchmarks with `packages/plot`! ----
(plt.use-style 'dark)
(define fa   (plt.subplots 2 2 'figsize '(12.8 8.4) 'dpi 100))
(define fig  (car fa))
(define axes (cadr fa))
(define r0   (car axes))
(define r1   (cadr axes))

;; Panel (0, 0): Ellipsoid log-loss convergence
(let ((ax (list-ref r0 0)))
  (for-each
    (lambda (d)
      (let* ((h  (dict-ref d 'history))
             (xs (map car h))
             (ys (map (lambda (p) (max 1e-8 (cdr p))) h)))
        (ax 'plot xs ys 'lw 2.0 'label (dict-ref d 'name))))
    res-ellip)
  (ax 'set-yscale! 'log)
  (ax 'set-title! "1. Ill-Conditioned Ellipsoid (D=4, kappa=1e6)")
  (ax 'set-xlabel! "Function Evaluations")
  (ax 'set-ylabel! "Best Loss (log)")
  (ax 'grid! #t)
  (ax 'legend 'loc 'lower-left))

;; Panel (0, 1): Multimodal Ackley convergence
(let ((ax (list-ref r0 1)))
  (for-each
    (lambda (d)
      (let* ((h  (dict-ref d 'history))
             (xs (map car h))
             (ys (map (lambda (p) (max 1e-4 (cdr p))) h)))
        (ax 'plot xs ys 'lw 2.0 'label (dict-ref d 'name))))
    res-ack)
  (ax 'set-yscale! 'log)
  (ax 'set-title! "2. Multimodal Ackley (D=5, Bounded)")
  (ax 'set-xlabel! "Function Evaluations")
  (ax 'set-ylabel! "Best Loss (log)")
  (ax 'grid! #t)
  (ax 'legend 'loc 'lower-left))

;; Panel (1, 0): GP BayesOpt 2D Contour + Sampled Acquisition Trajectory
(let* ((ax (list-ref r1 0))
       (g  (tensor-linspace -2.5 2.5 32))
       (gv (g '->list))
       (Z  (tensor-zeros '(32 32) 'dtype 'float64)))
  (for* (r 0 32)
    (for* (c 0 32)
      (tensor-set! Z r c (bowl-2d (list (list-ref gv c) (list-ref gv r))))))
  (ax 'contourf g g Z 'levels 12 'cmap 'viridis)
  (let ((idxs (let lp ((i 1) (a '())) (if (> i (length bo-pts-x)) (reverse a) (lp (+ i 1) (cons (* 1.0 i) a))))))
    (ax 'scatter bo-pts-x bo-pts-y 'c idxs 's 34 'cmap 'plasma 'edgecolor "#ffffff" 'alpha 0.92))
  (let ((bv ((rec-bo 'value) '->list)))
    (ax 'scatter (list (car bv)) (list (cadr bv)) 'c "#22c55e" 's 110 'marker "*" 'edgecolor "#ffffff" 'label "Best"))
  (ax 'colorbar 'label "Eval #")
  (ax 'set-title! "3. GP BayesOpt (40 Evals, Matérn-5/2 + EI)")
  (ax 'set-xlabel! "x0")
  (ax 'set-ylabel! "x1"))

;; Panel (1, 1): Mixed Hyperparameter Tuning (`NGOpt` vs baselines)
(let ((ax (list-ref r1 1)))
  (for-each
    (lambda (d)
      (let* ((h  (dict-ref d 'history))
             (xs (map car h))
             (ys (map cdr h)))
        (ax 'plot xs ys 'lw 2.0 'label (dict-ref d 'name))))
    res-hpo)
  (ax 'set-title! "4. Mixed-Space HPO (Log + Discrete + Categorical)")
  (ax 'set-xlabel! "Trials")
  (ax 'set-ylabel! "Validation Loss")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-right))

(fig 'suptitle! "LiTorch Zeroth-Order Optimization (`packages/nevergrad` — CMA, DE, PSO, SPSA, BO & NGOpt)")

(if *smoke-test?*
    (begin
      (fig 'savefig "/tmp/nevergrad_demo.png")
      (display "[nevergrad_demo] Saved /tmp/nevergrad_demo.png\n"))
    (fig 'show 'controls? #t 'block? #t))
