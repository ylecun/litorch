;; ============================================================================
;; examples/homoiconic-ai/triton_gpu_demo.scm — Effortless AOT Triton GPU Demo
;; ============================================================================
;; Demonstrates zero-Python-at-runtime AOT Triton GPU acceleration on Intel Arc
;; XPU (SPIR-V via SYCL + Level Zero) or NVIDIA CUDA (CUBIN/PTX):
;;   1. 1-line inline GPU fusion (`triton-map`) with scalar + 1D bias broadcast
;;   2. Transparent `nnlib` auto-Triton acceleration (`RMSNorm` & `SwiGLUMLP`)
;;   3. Streaming `triton-cross-entropy` on a 32,000-token LLM vocabulary
;;   4. Automatic GPU fusion in `dl_opt` (`define-optimized` with Triton backend)
;;   5. Live GPU benchmarks: Fused Triton SPIR-V vs Eager PyTorch XPU/CUDA

(import "nnlib")
(import "triton")
(import "dl_opt")

(println "=====================================================================")
(println "  LiTorch Zero-Python AOT Triton GPU Demo  (backend:" (triton-backend) ")")
(println "=====================================================================")

(unless (triton-available?)
  (println "No MPS, XPU, or CUDA GPU detected. Build with `make triton` (macOS) or `make USE_XPU=1 torch triton` / `USE_CUDA=1`.")
  (exit 0))

(define dev (triton-backend))

(define (bench-ms thunk warmup iters)
  (let wlp ((i 0))
    (when (< i warmup) (thunk) (wlp (+ i 1))))
  (triton-sync!)
  (let ((t0 (time-ms)))
    (let lp ((i 0))
      (when (< i iters) (thunk) (lp (+ i 1))))
    (triton-sync!)
    (/ (- (time-ms) t0) (* 1.0 iters))))

;; 1. 1-line inline `triton-map` with scalar + 1D last-dim bias broadcast
(println "\n--- 1. 1-Line Inline `triton-map` (Tensor + 1D Bias Broadcast + Scalar) ---")
(let* ((x (tensor-randn '(256 1024) 'dtype 'float32 'device dev 'requires-grad #t))
       (b (tensor-randn '(1024)     'dtype 'float32 'device dev 'requires-grad #t))
       (y (triton-map (lambda (u bias s) (+ (* s (nn-silu u)) bias)) x b 0.5))
       (ref (+ (* 0.5 (nn-silu (tensor-detach x))) (tensor-detach b))))
  (tensor-backward! (tensor-sum y))
  (println "  [256 x 1024] max abs err vs PyTorch:" (tensor-item (tensor-max (tensor-abs (- y ref))))))

;; 2. Transparent `nnlib` RMSNorm & SwiGLUMLP (auto-dispatches to Triton on GPU!)
(println "\n--- 2. Automatic `nnlib` RMSNorm Benchmark [4096 x 1024] ---")
(let* ((rn (RMSNorm 1024 'device dev))
       (x  (tensor-randn '(4096 1024) 'dtype 'float32 'device dev)))
  (nn-enable-triton! #f)
  (define eager-ms (bench-ms (lambda () (no-grad (rn x))) 5 30))
  (nn-enable-triton! 'auto)
  (define tri-ms   (bench-ms (lambda () (no-grad (rn x))) 5 30))
  (println (format "  Eager PyTorch RMSNorm : ~a ms/iter" eager-ms))
  (println (format "  Auto-Triton RMSNorm   : ~a ms/iter  (~ax speedup)" tri-ms (/ eager-ms tri-ms))))

;; 3. Streaming Cross-Entropy on a 32,000-token LLM vocabulary (zero [N, V] softmax tensor!)
(println "\n--- 3. Streaming `triton-cross-entropy` (N=512, V=32000 LLM vocab) ---")
(let* ((N 512)
       (V 32000)
       (logits  (tensor-randn (list N V) 'dtype 'float32 'device dev 'requires-grad #t))
       (targets (tensor-to (tensor-randint 0 V (list N) 'device dev) 'int64))
       (l-tri   (triton-cross-entropy logits targets))
       (l-ref   (nn-cross-entropy (tensor-detach logits) targets)))
  (tensor-backward! l-tri)
  (println (format "  Loss diff vs PyTorch  : ~a" (abs (- (tensor-item l-tri) (tensor-item l-ref)))))
  (let ((eager-ms (bench-ms (lambda () (no-grad (nn-cross-entropy logits targets))) 3 15))
        (tri-ms   (bench-ms (lambda () (no-grad (triton-cross-entropy logits targets))) 3 15)))
    (println (format "  Eager Cross-Entropy   : ~a ms/iter" eager-ms))
    (println (format "  Triton Cross-Entropy  : ~a ms/iter  (~ax speedup)" tri-ms (/ eager-ms tri-ms)))))

;; 4. `define-optimized` in `packages/dl_opt` (automatic Triton GPU backend!)
(println "\n--- 4. `dl_opt` `define-optimized` Automatic Triton GPU Fusion (4M floats) ---")
(define-optimized (opt-swiglu-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x))
     (* 0.5 (nn-softplus (- x y)))))

(let* ((n 4194304)
       (x (tensor-randn (list n) 'dtype 'float32 'device dev))
       (y (tensor-randn (list n) 'dtype 'float32 'device dev))
       (eager-ms (bench-ms (lambda () (+ (* (nn-sigmoid (+ x y)) (tanh x))
                                         (* 0.5 (nn-softplus (- x y))))) 5 30))
       (tri-ms   (bench-ms (lambda () (opt-swiglu-gate x y)) 5 30)))
  (println (format "  Eager PyTorch (9 ops) : ~a ms/iter" eager-ms))
  (println (format "  define-optimized GPU  : ~a ms/iter  (~ax speedup)" tri-ms (/ eager-ms tri-ms))))

(println "\n--- 5. Cache Stats ---")
(println " " (triton-stats))
