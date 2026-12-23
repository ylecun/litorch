;; ============================================================================
;; examples/neural/triton_gpu_demo.scm — Zero-Python AOT Triton GPU Kernels Demo
;; ============================================================================
;; Demonstrates Path 1 (`packages/triton`) on Intel Arc XPU (SPIR-V via SYCL +
;; Level Zero) or NVIDIA CUDA (CUBIN/PTX):
;;   1. Homoiconic S-expression Triton DSL (`define-triton`) — RMSNorm
;;   2. Raw inline `@triton.jit` Python (`define-triton-py`) — Fused Row Softmax
;;   3. Automatic homoiconic forward+backward GPU kernel fusion (`define-triton-fused`)
;;   4. Live GPU microbenchmark: Fused Triton SPIR-V vs Eager PyTorch XPU/CUDA

(import "triton")

(println "=====================================================================")
(println "  LiTorch Zero-Python AOT Triton GPU Demo  (backend:" (triton-backend) ")")
(println "=====================================================================")

(unless (triton-available?)
  (println "No XPU or CUDA GPU detected. Build with `make USE_XPU=1 torch triton` (or USE_CUDA=1).")
  (exit 0))

(define dev (triton-backend))

;; 1. Homoiconic S-Expression Triton DSL: Fused RMSNorm
(define-triton (triton-rmsnorm-kernel (out-ptr ptr) (in-ptr ptr) (w-ptr ptr)
                                      (row-stride i32) (n-cols i32) (eps fp32)
                                      (BLOCK constexpr 1024))
  (let* ((row     (tl-program-id 0))
         (offs    (tl-arange 0 BLOCK))
         (mask    (< offs n-cols))
         (base    (* row row-stride))
         (x       (tl-cast (tl-load (+ in-ptr base offs) 'mask mask 'other 0.0) tl-float32))
         (w       (tl-cast (tl-load (+ w-ptr offs) 'mask mask 'other 0.0) tl-float32))
         (mean-sq (/ (tl-sum (* x x) 'axis 0) n-cols))
         (y       (* x (tl-rsqrt (+ mean-sq eps)) w)))
    (tl-store (+ out-ptr base offs) y 'mask mask)))

;; 2. Automatic Homoiconic Forward + Backward GPU Kernel Fusion
(define-triton-fused (fused-swiglu-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x))
     (* 0.5 (nn-softplus (- x y)))))

(println "\n--- 1. Verifying Fused RMSNorm (DSL -> AOT SPIR-V) ---")
(let* ((rows 1024)
       (cols 1024)
       (eps 1e-5)
       (x (tensor-randn (list rows cols) 'dtype 'float32 'device dev))
       (w (tensor-randn (list cols) 'dtype 'float32 'device dev))
       (y-tri (tensor-empty (list rows cols) 'dtype 'float32 'device dev))
       (y-ref (* x (tensor-rsqrt (+ (tensor-mean (* x x) -1 #t) eps)) w)))
  (triton-rmsnorm-kernel rows y-tri x w cols cols eps)
  (triton-sync!)
  (println "  [1024 x 1024] max abs err vs PyTorch:"
           (tensor-item (tensor-max (tensor-abs (- y-tri y-ref))))))

(println "\n--- 2. Verifying define-triton-fused (Auto Forward + Analytical Backward) ---")
(let* ((n 1048576)
       (x (tensor-randn (list n) 'dtype 'float32 'device dev 'requires-grad #t))
       (y (tensor-randn (list n) 'dtype 'float32 'device dev 'requires-grad #t))
       (out (fused-swiglu-gate x y))
       (xr (tensor-detach x))
       (yr (tensor-detach y)))
  (tensor-backward! (tensor-sum out))
  (tensor-requires-grad! xr #t)
  (tensor-requires-grad! yr #t)
  (let ((ref (+ (* (nn-sigmoid (+ xr yr)) (tanh xr))
                (* 0.5 (nn-softplus (- xr yr))))))
    (tensor-backward! (tensor-sum ref))
    (println "  [1M elems] fwd max err:" (tensor-item (tensor-max (tensor-abs (- out ref)))))
    (println "  [1M elems] dx  max err:" (tensor-item (tensor-max (tensor-abs (- (tensor-grad x) (tensor-grad xr))))))
    (println "  [1M elems] dy  max err:" (tensor-item (tensor-max (tensor-abs (- (tensor-grad y) (tensor-grad yr))))))))

(println "\n--- 3. Live GPU Benchmark: Single-Pass Fused Triton vs Eager PyTorch (4M floats) ---")
(let* ((n 4194304)
       (iters 40)
       (x (tensor-randn (list n) 'dtype 'float32 'device dev))
       (y (tensor-randn (list n) 'dtype 'float32 'device dev)))
  ;; Warmup both paths (also compiles & caches SPIR-V if cold)
  (let loop ((i 0))
    (when (< i 5)
      (fused-swiglu-gate x y)
      (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 (nn-softplus (- x y))))
      (loop (+ i 1))))
  (triton-sync!)

  ;; Time eager PyTorch (9 separate GPU kernel launches + global memory round-trips)
  (let ((t0 (time-ms)))
    (let loop ((i 0))
      (when (< i iters)
        (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 (nn-softplus (- x y))))
        (loop (+ i 1))))
    (triton-sync!)
    (let ((eager-ms (/ (- (time-ms) t0) iters)))
      ;; Time fused Triton AOT SPIR-V (1 GPU kernel launch, ZERO Python!)
      (let ((t1 (time-ms)))
        (let loop ((i 0))
          (when (< i iters)
            (fused-swiglu-gate x y)
            (loop (+ i 1))))
        (triton-sync!)
        (let* ((tri-ms (/ (- (time-ms) t1) iters))
               (speedup (/ eager-ms tri-ms)))
          (println "  Eager PyTorch (" dev "):" eager-ms "ms/iter")
          (println "  Fused Triton  (" dev "):" tri-ms "ms/iter")
          (println "  Speedup:              " speedup "x"))))))

(println "\n--- 4. Cache Stats ---")
(println " " (triton-stats))
