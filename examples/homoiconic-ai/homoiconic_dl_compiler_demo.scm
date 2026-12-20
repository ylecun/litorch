;; ============================================================================
;; examples/homoiconic-ai/homoiconic_dl_compiler_demo.scm
;; ============================================================================
;;
;; Live Showcase of LiTorch's Homoiconic Deep Learning Compiler Suite:
;;   1. `lib/dl_opt.scm`       — Algebraic/numerical rewrites, DP MatMul chain
;;                               optimization, CSE, automatic C++17 autograd
;;                               kernel fusion (`define-optimized`), and
;;                               Conv2d+BatchNorm2d inference folding.
;;   2. `lib/shape_verify.scm` — Static Z3 symbolic shape verification,
;;                               counterexample synthesis, and backwards input
;;                               shape solving (`solve-valid-input-shape`).
;;   3. `lib/ad_compile.scm`   — Source-to-source Reverse (VJP) & Forward (JVP)
;;                               AD compiled to zero-tape OpenMP C++17 native
;;                               kernels (`define-native-vjp`, `-batch`, `-jvp`).
;;
;; Run: ./litorch examples/homoiconic-ai/homoiconic_dl_compiler_demo.scm

(import "nnlib")
(import "dl_opt")
(import "shape_verify")
(import "ad_compile")

(torch-manual-seed! 7)

(println "========================================================================")
(println "  LiTorch Homoiconic Deep Learning Compiler Suite — Live Demo")
(println "========================================================================\n")

;; ----------------------------------------------------------------------------
;; PART 1: Graph Rewrites, DP MatMul Optimization, & Automatic C++17 Fusion
;; ----------------------------------------------------------------------------
(println "--- [1] Graph Optimizer & Automatic C++17 Kernel Fuser (lib/dl_opt.scm) ---")

(define raw-expr '(log (tensor-sum (exp (+ (* x (nn-sigmoid x)) (nn-relu (nn-relu y)))) -1)))
(println "  Before rewrite:" raw-expr)
(println "  After  rewrite:" (dl-rewrite raw-expr))

(define sh (make-dict))
(dict-set! sh 'A '(256 128))
(dict-set! sh 'B '(128 8))
(dict-set! sh 'C '(8 128))
(define bad-mm '(tensor-matmul A (tensor-matmul B C)))
(define opt-mm (dl-opt-matmul bad-mm sh))
(define fl0 (dl-matmul-flops bad-mm sh))
(define fl1 (dl-matmul-flops opt-mm sh))
(println (format "  MatMul Chain DP: ~a -> ~a" bad-mm opt-mm))
(println (format "  Exact FLOPs: ~a -> ~a (~a x fewer FLOPs!)"
                 fl0 fl1 (/ (round (* 10.0 (/ (* 1.0 fl0) fl1))) 10.0)))

;; Auto-fused C++17 PyTorch autograd kernel (forward + analytical backward!)
(define-optimized (swish-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.25 (* y y))))

(define gx (tensor-randn '(1024) 'requires-grad #t))
(define gy (tensor-randn '(1024) 'requires-grad #t))
(define gout (swish-gate gx gy))
((tensor-sum gout) 'backward!)
(println (format "  define-optimized fused C++17 kernel: out norm = ~a, |dL/dx| mean = ~a"
                 ((tensor-sum (* gout gout)) 'item)
                 (((tensor-abs (gx 'grad)) 'mean) 'item)))

;; Conv2d + BatchNorm2d Inference Folding
(define raw-cnn (Sequential (Conv2d 3 16 3 1 1) (BatchNorm2d 16) (ReLU) (Dropout 0.3) (Identity) (Conv2d 16 8 3 1 1) (BatchNorm2d 8)))
(raw-cnn 'train!)
(for* (_i 0 3) (raw-cnn (tensor-randn '(2 3 16 16))))
(raw-cnn 'eval!)
(define opt-cnn (optimize-sequential raw-cnn))
(define img (tensor-randn '(2 3 16 16)))
(define max-diff (((tensor-abs (- (raw-cnn img) (opt-cnn img))) 'max) 'item))
(println (format "  Conv+BN Folding: ~a layers -> ~a layers (max numerical diff = ~a)\n"
                 (raw-cnn 'length) (opt-cnn 'length) max-diff))

;; ----------------------------------------------------------------------------
;; PART 2: Z3 Static Symbolic Shape Verification & Backwards Shape Solving
;; ----------------------------------------------------------------------------
(println "--- [2] Z3 Symbolic Shape Verification & Synthesis (lib/shape_verify.scm) ---")

(define lenet
  (Sequential
    (Conv2d 3 8 3 1 0)
    (ReLU)
    (MaxPool2d 2 2)
    (Conv2d 8 16 3 1 0)
    (ReLU)
    (MaxPool2d 2 2)
    (Flatten)
    (Linear 256 10)))

;; Ask Z3 to verify arbitrary (B, 3, H, W) — Z3 catches the bug and produces a counterexample!
(define check-any (verify-model-shapes lenet '(B 3 H W)))
(println (format "  Unconstrained LeNet check: status=~a at layer ~a (~a)"
                 (dict-ref check-any 'status) (dict-ref check-any 'layer-index) (dict-ref check-any 'layer-type)))
(println "  Reason:        " (dict-ref check-any 'reason))
(println "  Counterexample:" (dict-ref check-any 'counterexample))

;; Now ask Z3 to SOLVE BACKWARDS: What square image size (H = W) makes LeNet valid?
(define sol (solve-valid-input-shape lenet '(B 3 H W) '((= B 4) (= H W) (<= H 64))))
(define valid-in (dict-ref sol 'input-shape))
(println (format "  Z3 Backwards Synthesis: input ~a -> output ~a" valid-in (dict-ref sol 'output-shape)))
(println (format "  Verified live in PyTorch: (lenet (randn ~a)) => shape ~a"
                 valid-in ((lenet (tensor-randn valid-in)) 'shape)))

;; Verify Transformer Multi-Head Attention AST symbolically for ALL (B, H, T, S, D, Dv)!
(define attn-check
  (verify-expr-shapes
    '(tensor-matmul (nn-softmax (tensor-matmul Q (tensor-transpose K -2 -1)) -1) V)
    '((Q . (B H T D)) (K . (B H S D)) (V . (B H S Dv)))))
(println (format "  Transformer Attention AST: status=~a, output-shape=~a (~a Z3 obligations discharged)\n"
                 (dict-ref attn-check 'status) (dict-ref attn-check 'output-shape) (dict-ref attn-check 'checks)))

;; ----------------------------------------------------------------------------
;; PART 3: Source-to-Source AD -> Zero-Tape OpenMP C++17 Native Gradients
;; ----------------------------------------------------------------------------
(println "--- [3] Source-to-Source AD -> Zero-Tape C++17 (lib/ad_compile.scm) ---")

(define-native-vjp-batch (rosen-batch-vg (x double) (y double))
  (let* ((a (- 1.0 x))
         (b (- y (* x x))))
    (+ (* a a) (* 100.0 (* b b)))))

;; Warm up OpenMP threads, then benchmark 100,000 simultaneous forward+backward VJPs!
(define pts (tensor-randn '(100000 2)))
(rosen-batch-vg (tensor-randn '(16 2)))
(define t0 (time-ms))
(define vg (rosen-batch-vg pts))
(define dt (- (time-ms) t0))
(println (format "  100,000 Rosenbrock (value + exact d/dx, d/dy) with ZERO autograd tape: ~a ms (shape ~a)"
                 dt (vg 'shape)))
(println (format "  Inspectable reverse-mode AST preview (first form): ~a"
                 (car (ad-vjp-ast '(x y) '(let* ((a (- 1.0 x))) (* a a))))))
(println "\nDemo complete!")
