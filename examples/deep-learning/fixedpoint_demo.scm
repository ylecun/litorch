;; examples/deep-learning/fixedpoint_demo.scm
;; Implicit Fixed-Point Dynamical Systems, Almeida-Pineda-LeCun RBP, DEQ & Amos OptNet Demo
;;
;; Demonstrates `packages/fixedpoint`: training neural dynamical systems through their
;; fixed points z* = f_theta(z*, x) in O(1) memory (NO BPTT trajectory storage!),
;; without constraining dynamics to be -grad E and without supervising a full vector field:
;;
;;   1. Exact Gradient Verification: O(1)-memory RBP / Anderson / GMRES / BiCGSTAB vs 80-step BPTT
;;   2. AlmeidaPinedaRNN (1987/1988) trained via classic RBP inside Sequential
;;   3. MonotoneDEQ (Winston & Kolter 2020): non-symmetric W with provably unique global attractor
;;   4. AttractorMemory: placing 4 non-conservative stable fixed points & recalling noisy patterns
;;   5. ImplicitOptLayer (Amos OptNet): differentiating through Simplex & Box-constrained convex QPs
;;   6. EnergyFixedPoint: O(1)-memory bilevel implicit differentiation through argmin_z E_theta(x, z)
;;
;; Usage:
;;   ./litorch examples/deep-learning/fixedpoint_demo.scm

(import "nnlib" as 'nn)
(import "fixedpoint" as 'fp)

(torch-manual-seed! 42)
(define (fmt4 x) (/ (round (* x 10000.0)) 10000.0))
(define (fmt3 x) (/ (round (* x 1000.0)) 1000.0))
(define (max-diff a b) ((((a 'sub b) 'abs) 'max) 'item))
(define (repeat-fn n fn) (let loop ((i 0)) (when (< i n) (fn i) (loop (+ i 1)))))

(println "======================================================================")
(println "  LiTorch Implicit Fixed-Point & Almeida-Pineda-LeCun RBP Demo")
(println "======================================================================")

;; ----------------------------------------------------------------------------
;; 1. Exact O(1)-Memory Implicit Gradients vs 80-Step Unrolled BPTT
;; ----------------------------------------------------------------------------
(println "\n--- 1. Exact Implicit Differentiation vs 80-Step BPTT (AlmeidaPinedaRNN) ---")
(let* ((rnn (fp.AlmeidaPinedaRNN 4 8 'act 'tanh 'init-scale 0.45 'tol 1e-6))
       (x   (((tensor-randn '(6 4)) 'detach) 'requires-grad! #t))
       (tgt (tensor-randn '(6 8)))
       (W   (field (field rnn 'W-rec) 'weight))
       (U   (field (field rnn 'W-in)  'weight))
       ;; Unroll 80 steps of BPTT (O(T) memory) as ground-truth gradient reference
       (ref (begin
              (W 'zero-grad!) (U 'zero-grad!) (x 'zero-grad!)
              (let loop ((k 0) (z (tensor-zeros '(6 8))))
                (if (>= k 80)
                    (let ((l (((z 'sub tgt) 'mul (z 'sub tgt)) 'mean)))
                      (l 'backward!)
                      (list ((W 'grad) 'clone) ((U 'grad) 'clone) ((x 'grad) 'clone)))
                    (loop (+ k 1) (rnn 'step-fn z x)))))))
  (for-each
    (lambda (solver)
      (W 'zero-grad!) (U 'zero-grad!) (x 'zero-grad!)
      (let* ((z* (rnn 'forward x 'fwd-solver 'anderson 'bwd-solver solver 'tol 1e-6))
             (l  (((z* 'sub tgt) 'mul (z* 'sub tgt)) 'mean)))
        (l 'backward!)
        (let ((info (field rnn 'last-info)))
          (println (format "  ~a: max|dW_err|=~a  max|dx_err|=~a  (fwd ~a it, bwd ~a it)"
                           solver
                           (fmt4 (max-diff (W 'grad) (car ref)))
                           (fmt4 (max-diff (x 'grad) (caddr ref)))
                           (dict-ref info 'fwd-iters)
                           (dict-ref info 'bwd-iters 0))))))
    '(rbp anderson gmres bicgstab exact)))

;; ----------------------------------------------------------------------------
;; 2. AlmeidaPinedaRNN Trained via Classic RBP (Zero BPTT) on Nonlinear XOR
;; ----------------------------------------------------------------------------
(println "\n--- 2. AlmeidaPinedaRNN + Classic RBP (Zero BPTT) on XOR ---")
(let* ((net (nn.Sequential
              (nn.Linear 2 8)
              (nn.Tanh)
              (fp.AlmeidaPinedaRNN 8 12 'out-dim 1 'act 'tanh 'bwd-solver 'rbp 'tol 1e-5)))
       (X   (tensor '((-1.0 -1.0) (-1.0 1.0) (1.0 -1.0) (1.0 1.0))))
       (Y   (tensor '((-1.0) (1.0) (1.0) (-1.0))))
       (opt (optim-adam (net 'parameters) 0.03))
       (l0  0.0) (lf 0.0))
  (repeat-fn 90 (lambda (i)
    (opt 'zero-grad!)
    (let* ((p (net X))
           (l (((p 'sub Y) 'mul (p 'sub Y)) 'mean)))
      (when (= i 0) (set! l0 (l 'item)))
      (l 'backward!) (opt 'step!)
      (set! lf (l 'item)))))
  (println "  MSE:" (fmt4 l0) "->" (fmt4 lf)
           " | predictions:" (map fmt3 ((no-grad ((net X) 'reshape '(-1))) '->list))))

;; ----------------------------------------------------------------------------
;; 3. MonotoneDEQ (Provably Unique Global Fixed Point with Asymmetric W)
;; ----------------------------------------------------------------------------
(println "\n--- 3. MonotoneDEQ (Winston & Kolter 2020: Unique Global Attractor) ---")
(let* ((mdeq (fp.MonotoneDEQ 4 8 'm 0.25 'alpha 0.5 'fwd-solver 'anderson 'bwd-solver 'anderson 'tol 1e-6))
       (W    (mdeq 'weight-matrix))
       (x    (tensor-randn '(4 4)))
       (z-lo (dict-ref (mdeq 'solve x 'z0 (tensor-full '(4 8) -5.0)) 'z))
       (z-hi (dict-ref (mdeq 'solve x 'z0 (tensor-full '(4 8)  5.0)) 'z)))
  (println "  Asymmetry ||W - W^T||_inf =" (fmt4 (max-diff W (W 'transpose 0 1))) "(non-conservative!)")
  (println "  Uniqueness ||z*(z0=-5) - z*(z0=+5)||_inf =" (fmt4 (max-diff z-lo z-hi))))

;; ----------------------------------------------------------------------------
;; 4. Non-Conservative AttractorMemory (4 Stable Fixed Points without Energy!)
;; ----------------------------------------------------------------------------
(println "\n--- 4. AttractorMemory (4 Non-Conservative Stable Attractors & Recall) ---")
(let* ((mem      (fp.AttractorMemory 2 'hidden 48 'depth 2 'step-size 0.5 'bound 2.5))
       (aloss    (fp.AttractorLoss mem 'noise-std 0.25 'fp-weight 2.0 'basin-weight 0.3
                                       'jac-weight 0.6 'contraction-target 0.25))
       (patterns (tensor '(( 1.0  1.0) (-1.0  1.0) (-1.0 -1.0) ( 1.0 -1.0))))
       (opt      (optim-adam (aloss 'parameters) 0.01)))
  (repeat-fn 160 (lambda (_)
    (opt 'zero-grad!)
    (let ((l (aloss 'loss patterns)))
      (l 'backward!) (opt 'step!))))
  (let* ((res     ((((mem 'residual patterns) 'abs) 'max) 'item))
         (rho     (mem 'spectral-radius patterns 'iters 15))
         (corrupt (patterns 'add (tensor '((0.25 -0.20) (-0.18 0.25) (0.20 0.22) (-0.22 -0.18)))))
         (rec     (mem 'recall corrupt 'steps 80)))
    (println "  Max fixed-point residual at patterns:" (fmt4 res)
             " | local spectral radius rho(J_f):" (fmt3 rho))
    (println "  Max recall error from +/-0.25 noise:" (fmt4 (max-diff rec patterns)))))

;; ----------------------------------------------------------------------------
;; 5. ImplicitOptLayer (Brandon Amos OptNet: Differentiable Simplex & Box QP)
;; ----------------------------------------------------------------------------
(println "\n--- 5. ImplicitOptLayer (Amos OptNet: Learning Q & q(x) via Simplex KKT Diff) ---")
(let* ((qp  (fp.ImplicitOptLayer 4 'in-dim 4 'constraint 'simplex 'eps 0.15 'tol 1e-6))
       (x   (tensor '((1.0 0.0 -0.5 0.2) (-0.3 1.0 0.4 -0.8))))
       (tgt (tensor '((0.6 0.1  0.3 0.0) ( 0.0 0.5 0.2  0.3))))
       (opt (optim-adam (qp 'parameters) 0.08))
       (l0  0.0) (lf 0.0))
  (repeat-fn 70 (lambda (i)
    (opt 'zero-grad!)
    (let* ((z* (qp x))
           (l  (((z* 'sub tgt) 'mul (z* 'sub tgt)) 'mean)))
      (when (= i 0) (set! l0 (l 'item)))
      (l 'backward!) (opt 'step!)
      (set! lf (l 'item)))))
  (let ((zf (no-grad (qp x))))
    (println "  Simplex QP MSE:" (fmt4 l0) "->" (fmt4 lf)
             " | row sums:" (map fmt3 ((zf 'sum 1) '->list)))))

;; ----------------------------------------------------------------------------
;; 6. EnergyFixedPoint (Bilevel O(1)-Memory Implicit Differentiation of Scalar EBM)
;; ----------------------------------------------------------------------------
(println "\n--- 6. EnergyFixedPoint (O(1)-Memory Bilevel EBM Unification Bridge) ---")
(let* ((ebm    (nn.RegressorEBM (nn.Linear 2 2) (nn.MSECost)))
       (efp    (fp.EnergyFixedPoint ebm 'state-dim 2 'step-size 0.25
                                    'fwd-solver 'picard 'bwd-solver 'gmres 'tol 1e-5))
       (X      (tensor '((1.0 0.0) (0.0 1.0) (1.0 1.0) (-1.0 0.5))))
       (W-true (tensor '((1.2 -0.5) (0.4 0.9))))
       (Y      (X 'matmul (W-true 'transpose 0 1)))
       (opt    (optim-adam (efp 'parameters) 0.08))
       (l0     0.0) (lf 0.0))
  (repeat-fn 50 (lambda (i)
    (opt 'zero-grad!)
    (let* ((z* (efp X))
           (l  (((z* 'sub Y) 'mul (z* 'sub Y)) 'mean)))
      (when (= i 0) (set! l0 (l 'item)))
      (l 'backward!) (opt 'step!)
      (set! lf (l 'item)))))
  (println "  Bilevel EBM argmin MSE:" (fmt4 l0) "->" (fmt4 lf)))

(println "\n=== Implicit Fixed-Point & RBP Demo Complete ===")
