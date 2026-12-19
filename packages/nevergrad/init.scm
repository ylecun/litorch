;; ============================================================================
;; packages/nevergrad/init.scm — Zeroth-Order Optimization Suite (`nevergrad`)
;; ============================================================================
;;
;; Inspired directly by Meta / Facebook's Nevergrad!
;;
;; Quick start (just like `import nevergrad as ng` in Python):
;;   (import "nevergrad" as 'ng)
;;
;;   ;; 1. One-line black-box minimization with NGOpt automatic wizard:
;;   (define rec (ng.minimize ng.bench-rosenbrock (ng.Array '(5) 'init 0.0)
;;                            'optimizer 'NGOpt 'budget 600 'seed 42))
;;   (rec 'value)   ; -> PyTorch Tensor near [1, 1, 1, 1, 1]
;;
;;   ;; 2. Mixed continuous / log / discrete / categorical hyperparameter tuning:
;;   (define space (ng.Instrumentation
;;                   'lr     (ng.Log 'lower 1e-4 'upper 1e-1)
;;                   'hidden (ng.TransitionChoice '(32 64 128 256))
;;                   'act    (ng.Choice '("relu" "gelu" "tanh"))
;;                   'drop   (ng.Scalar 'lower 0.0 'upper 0.5)))
;;   (define opt (ng.NGOpt space 'budget 80))
;;   (for* (_ 0 80)
;;     (let* ((cand (opt 'ask))
;;            (loss (eval-my-model (cand 'value))))
;;       (opt 'tell cand loss)))
;;   (define best ((opt 'provide-recommendation) 'value))
;;
;;   ;; 3. Parallel multi-worker evaluation with `lib/remote.scm`:
;;   ;; (opt 'minimize-parallel 'remote-objective pool)

(define __doc__ "Meta/Facebook Nevergrad-inspired gradient-free (zeroth-order / black-box) optimization package: ask-and-tell API, mixed parameterization (Array, Scalar, Log, Choice, TransitionChoice, Instrumentation), CMA-ES, DiagonalCMA, (1+1)-ES, DE/TwoPointsDE, PSO, SPSA, TBPSA, Nelder-Mead, Powell, Halton/LHS QMC, GP Bayesian Optimization, NGOpt wizard, constrained & parallel optimization, and BBOB benchmarks.")

(load "instrumentation.scm")
(load "optimizers_es.scm")
(load "optimizers_more.scm")
(load "benchmarks.scm")

(define (minimize fn param . opts)
  "Convenience one-liner: `(ng.minimize fn param ['optimizer 'NGOpt] ['budget 200] ['seed #f] [opts...])` -> best `Candidate`!"
  (let* ((cfg  (%ng-parse-kw opts))
         (onm  (dict-ref cfg 'optimizer 'NGOpt))
         (opt  (apply make-optimizer onm param opts)))
    (apply opt 'minimize fn opts)))
