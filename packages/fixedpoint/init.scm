;; ============================================================================
;; packages/fixedpoint/init.scm — Implicit Fixed-Point Dynamical Systems Package
;; ============================================================================
;;
;; Unifies classical Recurrent Backpropagation (Almeida 1987; Pineda 1987; LeCun 1988)
;; with modern Deep Equilibrium Models (Bai et al. 2019; Winston & Kolter 2020) and
;; Implicit Optimization Layers (Amos & Kolter 2017; Amos 2022):
;;
;;   Module (lib/nnlib)
;;    └── FixedPointSystem             (general non-conservative dynamics z_{k+1} = f_theta(z_k, x))
;;         ├── ContinuousFixedPoint    (continuous-time dz/dt = F_theta(z, x), F(z*, x) = 0)
;;         │    └── AlmeidaPinedaRNN   (Almeida 1987 / Pineda 1987 / LeCun 1988 RBP network)
;;         ├── DEQLayer                (Deep Equilibrium Model, Bai et al. 2019)
;;         ├── MonotoneDEQ             (monDEQ, Winston & Kolter 2020 — provably unique attractor)
;;         ├── AttractorMemory         (non-conservative pattern/manifold attractor network)
;;         ├── ImplicitOptLayer        (Amos OptNet — differentiable box/simplex/QP KKT layer)
;;         └── EnergyFixedPoint        (bridge: any scalar EBM -> O(1)-memory bilevel fixed point)
;;
;;   Inferencer / EBMLoss bridges:
;;     FixedPointInfer (< Inferencer), AttractorLoss (< EBMLoss)
;;
;; Usage:
;;   (import "fixedpoint" as 'fp)

(define __doc__ "Implicit Fixed-Point Dynamical Systems, Almeida-Pineda-LeCun Recurrent Backpropagation (RBP), Deep Equilibrium Models (DEQ / monDEQ), Attractor Networks & Amos Implicit Optimization Layers.")

(import "nnlib")

;; Re-export key nnlib/EBM base classes into the module namespace
(let ((mod (current-module)))
  (when mod
    (for-each
      (lambda (kv) (module-set! mod (car kv) (cdr kv)))
      (list
        (cons 'Module Module) (cons 'EBM EBM) (cons 'Cost Cost)
        (cons 'Inferencer Inferencer) (cons 'EBMLoss EBMLoss)))))

(load "solvers.scm")
(load "core.scm")
(load "models.scm")

(export
  ;; Re-exported base classes
  Module EBM Cost Inferencer EBMLoss
  ;; Forward & Adjoint Solvers
  fp-solve-picard fp-solve-anderson fp-solve-broyden fp-solve-ode fp-solve
  fp-adjoint-jfb fp-adjoint-rbp fp-adjoint-anderson fp-adjoint-bicgstab
  fp-adjoint-gmres fp-adjoint-exact fp-solve-adjoint
  ;; Functional Implicit Differentiation & Stability Diagnostics
  implicit-fixed-point jacobian-frobenius-reg spectral-radius-estimate
  ;; Base Classes & EBM Bridges
  FixedPointSystem ContinuousFixedPoint FixedPointInfer AttractorLoss
  ;; Canonical Fixed-Point Model Families
  AlmeidaPinedaRNN DEQLayer MonotoneDEQ AttractorMemory ImplicitOptLayer EnergyFixedPoint)
