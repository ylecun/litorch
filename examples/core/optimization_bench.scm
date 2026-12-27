;; ============================================================================
;; examples/core/optimization_bench.scm
;; Reproducible Performance & Optimization Benchmark Suite for LiTorch
;; ============================================================================
;;
;; Benchmarks common deep learning architectures (MLP, ConvNet/ResNet-18,
;; LLaMA-style TransformerBlock, and GPT) plus custom kernels and data loading
;; across LiTorch's optimization stack:
;;   - CPU FP32 (oneDNN + OpenMP)
;;   - GPU FP32 & AMP bfloat16 (`with-autocast`)
;;   - Automatic AOT Triton GPU dispatch (`nn-enable-triton!`, `define-triton-fused`,
;;     `triton-cross-entropy`)
;;   - Homoiconic DL compiler (`dl_opt`: `define-optimized`, `optimize-sequential`
;;     Conv2d+BN folding) & source-to-source OpenMP AD (`ad_compile`: `define-native-vjp`)
;;   - Native C++17 + OpenMP `parallel-for` (`define-native`)
;;   - Zero-GIL C++17 `PrefetchDataLoader` (`lib/data.scm`)
;;   - OpenVINO inference compilation (`lib/openvino.scm`: `ov-export-module`)
;;
;; Usage:
;;   ./litorch examples/core/optimization_bench.scm

(import "nnlib")
(import "dl_opt")
(import "ad_compile")

(define *has-gpu?*   (not (eq? (torch-default-device) 'cpu)))
(define *gpu-dev*    (torch-default-device))
(define *has-triton?*
  (try (begin (import "triton") (triton-available?)) (catch _ #f)))
(define *has-ov?*
  (try (begin (import "openvino") (openvino-available?)) (catch _ #f)))
(define *has-data?*
  (try (begin (import "data") #t) (catch _ #f)))

(define (fmt2 x) (/ (round (* x 100.0)) 100.0))
(define (fmt1 x) (/ (round (* x 10.0)) 10.0))

(define (sync-dev! dev)
  (cond ((eq? dev 'xpu)  (torch-xpu-synchronize!))
        ((eq? dev 'cuda) (torch-cuda-synchronize!))
        ((eq? dev 'mps)  (torch-mps-synchronize!))))

;; Warmup `warm` times, then measure mean ms across `iters` runs with device sync
(define (bench-ms dev warm iters thunk)
  (for (_ 0 warm) (thunk))
  (sync-dev! dev)
  (let ((t0 (time-ms)))
    (for (_ 0 iters) (thunk))
    (sync-dev! dev)
    (/ (- (time-ms) t0) (* 1.0 iters))))

(println "=========================================================================")
(println "LiTorch Performance & Optimization Benchmark Suite")
(println "=========================================================================")
(println (format "PyTorch ~a | Devices: ~a | Default: ~a | Threads: ~a | oneDNN: ~a | OpenMP: ~a"
                 (torch-version) (torch-devices) *gpu-dev*
                 (torch-num-threads) (torch-mkldnn-available?) (torch-openmp-available?)))
(println (format "Triton: ~a~a | OpenVINO: ~a~a | PrefetchDataLoader: ~a"
                 *has-triton?* (if *has-triton?* (format " (~a)" (triton-backend)) "")
                 *has-ov?*     (if *has-ov?* (format " ~a" (ov-devices)) "")
                 *has-data?*))
(println "")

;; ============================================================================
;; 1. MLP (4-layer 1024-wide MLP, Batch=256)
;; ============================================================================
(println "=== 1. MLP (4-layer, 1024 hidden, B=256) ===")
(let* ((make-mlp (lambda (dev)
                   (let ((m (Sequential
                              (Linear 512 1024) (GELU)
                              (Linear 1024 1024) (GELU)
                              (Linear 1024 1024) (GELU)
                              (Linear 1024 10))))
                     (m 'to! dev) m)))
       (run-train (lambda (dev amp?)
                    (let* ((m   (make-mlp dev))
                           (opt (optim-adamw (m 'parameters) 1e-3))
                           (x   (tensor-randn '(256 512) 'device dev))
                           (y   (tensor-randint 0 10 '(256) 'dtype 'int64 'device dev)))
                      (bench-ms dev 3 12
                        (lambda ()
                          (opt 'zero-grad!)
                          (let ((loss (if amp?
                                          (with-autocast dev 'bfloat16
                                            (nn-cross-entropy (m 'forward x) y))
                                          (nn-cross-entropy (m 'forward x) y))))
                            (loss 'backward!)
                            (opt 'step!)))))))
       (run-infer (lambda (dev amp?)
                    (let* ((m (make-mlp dev))
                           (x (tensor-randn '(256 512) 'device dev)))
                      (m 'eval!)
                      (bench-ms dev 4 20
                        (lambda ()
                          (no-grad
                            (if amp?
                                (with-autocast dev 'bfloat16 (m 'forward x))
                                (m 'forward x)))))))))
  (let* ((t-cpu   (run-train 'cpu #f))
         (i-cpu   (run-infer 'cpu #f)))
    (println (format "  Train CPU FP32          : ~a ms/step" (fmt2 t-cpu)))
    (when *has-gpu?*
      (let* ((t-gpu   (run-train *gpu-dev* #f))
             (t-amp   (run-train *gpu-dev* #t)))
        (println (format "  Train ~a FP32          : ~a ms/step (~ax vs CPU)" *gpu-dev* (fmt2 t-gpu) (fmt2 (/ t-cpu t-gpu))))
        (println (format "  Train ~a AMP bf16      : ~a ms/step (~ax vs CPU)" *gpu-dev* (fmt2 t-amp) (fmt2 (/ t-cpu t-amp))))))
    (println (format "  Infer CPU FP32 (no-grad): ~a ms/batch" (fmt2 i-cpu)))
    (when *has-gpu?*
      (let* ((i-gpu   (run-infer *gpu-dev* #f))
             (i-amp   (run-infer *gpu-dev* #t)))
        (println (format "  Infer ~a FP32          : ~a ms/batch (~ax vs CPU)" *gpu-dev* (fmt2 i-gpu) (fmt2 (/ i-cpu i-gpu))))
        (println (format "  Infer ~a AMP bf16      : ~a ms/batch (~ax vs CPU)" *gpu-dev* (fmt2 i-amp) (fmt2 (/ i-cpu i-amp))))))
    (when *has-ov?*
      (let* ((m (make-mlp 'cpu))
             (x (tensor-randn '(256 512))))
        (m 'eval!)
        (for-each (lambda (ovd)
                    (try
                      (let* ((ovm (ov-export-module m '(256 512) 'device ovd 'name "mlp_bench"))
                             (ms  (bench-ms 'cpu 4 20 (lambda () (ovm x)))))
                        (println (format "  Infer OpenVINO (~a)    : ~a ms/batch (~ax vs CPU)" ovd (fmt2 ms) (fmt2 (/ i-cpu ms)))))
                      (catch e (println (format "  Infer OpenVINO (~a) skipped: ~a" ovd e)))))
                  (ov-devices))))))

;; ============================================================================
;; 2. ConvNet — ResNet-18 (CIFAR-style small-stem 3x64x64, B=32) + Conv+BN Folding
;; ============================================================================
(println "\n=== 2. ConvNet (ResNet-18, 3x64x64, B=32) ===")
(let* ((run-train (lambda (dev amp?)
                    (let* ((m   (ResNet18 'num-classes 100 'small-stem #t 'device dev))
                           (opt (optim-adamw (m 'parameters) 1e-3))
                           (x   (tensor-randn '(32 3 64 64) 'device dev))
                           (y   (tensor-randint 0 100 '(32) 'dtype 'int64 'device dev)))
                      (bench-ms dev 2 6
                        (lambda ()
                          (opt 'zero-grad!)
                          (let ((loss (if amp?
                                          (with-autocast dev 'bfloat16
                                            (nn-cross-entropy (m 'forward x) y))
                                          (nn-cross-entropy (m 'forward x) y))))
                            (loss 'backward!)
                            (opt 'step!)))))))
       (run-infer (lambda (dev amp?)
                    (let* ((m (ResNet18 'num-classes 100 'small-stem #t 'device dev))
                           (x (tensor-randn '(32 3 64 64) 'device dev)))
                      (m 'eval!)
                      (bench-ms dev 3 10
                        (lambda ()
                          (no-grad
                            (if amp?
                                (with-autocast dev 'bfloat16 (m 'forward x))
                                (m 'forward x)))))))))
  (let* ((t-cpu (run-train 'cpu #f))
         (i-cpu (run-infer 'cpu #f)))
    (println (format "  Train CPU FP32          : ~a ms/step" (fmt2 t-cpu)))
    (when *has-gpu?*
      (let* ((t-gpu (run-train *gpu-dev* #f))
             (t-amp (run-train *gpu-dev* #t)))
        (println (format "  Train ~a FP32          : ~a ms/step (~ax vs CPU)" *gpu-dev* (fmt2 t-gpu) (fmt2 (/ t-cpu t-gpu))))
        (println (format "  Train ~a AMP bf16      : ~a ms/step (~ax vs CPU)" *gpu-dev* (fmt2 t-amp) (fmt2 (/ t-cpu t-amp))))))
    (println (format "  Infer CPU FP32 (no-grad): ~a ms/batch" (fmt2 i-cpu)))
    (when *has-gpu?*
      (let* ((i-gpu (run-infer *gpu-dev* #f))
             (i-amp (run-infer *gpu-dev* #t)))
        (println (format "  Infer ~a FP32          : ~a ms/batch (~ax vs CPU)" *gpu-dev* (fmt2 i-gpu) (fmt2 (/ i-cpu i-gpu))))
        (println (format "  Infer ~a AMP bf16      : ~a ms/batch (~ax vs CPU)" *gpu-dev* (fmt2 i-amp) (fmt2 (/ i-cpu i-amp))))))
    (when *has-ov?*
      (let* ((m (ResNet18 'num-classes 100 'small-stem #t 'device 'cpu))
             (x (tensor-randn '(32 3 64 64))))
        (m 'eval!)
        (for-each (lambda (ovd)
                    (try
                      (let* ((ovm (ov-export-module m '(32 3 64 64) 'device ovd 'name "resnet18_bench"))
                             (ms  (bench-ms 'cpu 2 8 (lambda () (ovm x)))))
                        (println (format "  Infer OpenVINO (~a)    : ~a ms/batch (~ax vs CPU)" ovd (fmt2 ms) (fmt2 (/ i-cpu ms)))))
                      (catch e (println (format "  Infer OpenVINO (~a) skipped: ~a" ovd e)))))
                  (ov-devices))))))

;; Sequential Conv2d+BatchNorm2d Folding (dl_opt `optimize-sequential`)
(println "\n=== 2b. Sequential Conv2d+BN Inference Folding (`optimize-sequential`, B=32, 3x64x64) ===")
(let* ((net (Sequential
              (Conv2d 3 32 3 1 1)  (BatchNorm2d 32)  (ReLU) (Dropout 0.1)
              (Conv2d 32 64 3 1 1) (BatchNorm2d 64)  (ReLU) (MaxPool2d 2)
              (Conv2d 64 64 3 1 1) (BatchNorm2d 64)  (ReLU) (AdaptiveAvgPool2d '(1 1))
              (Flatten) (Linear 64 10)))
       (x   (tensor-randn '(32 3 64 64))))
  (net 'eval!)
  (let* ((folded (optimize-sequential net))
         (ms-raw (bench-ms 'cpu 3 15 (lambda () (no-grad (net 'forward x)))))
         (ms-fld (bench-ms 'cpu 3 15 (lambda () (no-grad (folded 'forward x))))))
    (println (format "  CPU Eager (Conv+BN+Drop): ~a ms/batch" (fmt2 ms-raw)))
    (println (format "  CPU Folded (dl_opt)     : ~a ms/batch (~ax faster)" (fmt2 ms-fld) (fmt2 (/ ms-raw ms-fld))))
    (when *has-ov?*
      (for-each (lambda (ovd)
                  (try
                    (let* ((ovm (ov-export-module folded '(32 3 64 64) 'device ovd 'name "conv_folded"))
                           (ms  (bench-ms 'cpu 3 15 (lambda () (ovm x)))))
                      (println (format "  OpenVINO (~a)          : ~a ms/batch (~ax vs Eager CPU)" ovd (fmt2 ms) (fmt2 (/ ms-raw ms)))))
                    (catch e (println (format "  OpenVINO (~a) skipped: ~a" ovd e)))))
                (ov-devices)))))

;; ============================================================================
;; 3. LLaMA-Style Transformer Block (RMSNorm + SwiGLUMLP, D=512, H=8, B=8, T=256)
;; ============================================================================
(println "\n=== 3. TransformerBlock (LLaMA-style RMSNorm + SwiGLU, D=512, H=8, B=8, T=256) ===")
(let* ((run-tb-train (lambda (dev amp? triton?)
                       (nn-enable-triton! triton?)
                       (let* ((blk (TransformerBlock 512 8 'norm 'rmsnorm 'mlp 'swiglu 'device dev))
                              (opt (optim-adamw (blk 'parameters) 3e-4))
                              (x   (tensor-randn '(8 256 512) 'device dev)))
                         (bench-ms dev 3 10
                           (lambda ()
                             (opt 'zero-grad!)
                             (let ((loss (if amp?
                                             (with-autocast dev 'bfloat16 (tensor-mean (** (blk 'forward x) 2)))
                                             (tensor-mean (** (blk 'forward x) 2)))))
                               (loss 'backward!)
                               (opt 'step!)))))))
       (run-tb-infer (lambda (dev amp? triton?)
                       (nn-enable-triton! triton?)
                       (let* ((blk (TransformerBlock 512 8 'norm 'rmsnorm 'mlp 'swiglu 'device dev))
                              (x   (tensor-randn '(8 256 512) 'device dev)))
                         (blk 'eval!)
                         (bench-ms dev 3 15
                           (lambda ()
                             (no-grad
                               (if amp?
                                   (with-autocast dev 'bfloat16 (blk 'forward x))
                                   (blk 'forward x)))))))))
  (let* ((t-cpu (run-tb-train 'cpu #f #f))
         (i-cpu (run-tb-infer 'cpu #f #f)))
    (println (format "  Train CPU FP32             : ~a ms/step" (fmt2 t-cpu)))
    (when *has-gpu?*
      (let* ((t-g0  (run-tb-train *gpu-dev* #f #f))
             (t-g1  (if *has-triton?* (run-tb-train *gpu-dev* #f #t) t-g0))
             (t-amp (run-tb-train *gpu-dev* #t *has-triton?*)))
        (println (format "  Train ~a FP32 (Triton OFF): ~a ms/step (~ax vs CPU)" *gpu-dev* (fmt2 t-g0) (fmt2 (/ t-cpu t-g0))))
        (when *has-triton?*
          (println (format "  Train ~a FP32 (Triton ON) : ~a ms/step (~ax vs CPU)" *gpu-dev* (fmt2 t-g1) (fmt2 (/ t-cpu t-g1)))))
        (println (format "  Train ~a AMP bf16+Triton  : ~a ms/step (~ax vs CPU)" *gpu-dev* (fmt2 t-amp) (fmt2 (/ t-cpu t-amp))))))
    (println (format "  Infer CPU FP32 (no-grad)   : ~a ms/batch" (fmt2 i-cpu)))
    (when *has-gpu?*
      (let* ((i-g0  (run-tb-infer *gpu-dev* #f #f))
             (i-g1  (if *has-triton?* (run-tb-infer *gpu-dev* #f #t) i-g0))
             (i-amp (run-tb-infer *gpu-dev* #t *has-triton?*)))
        (println (format "  Infer ~a FP32 (Triton OFF): ~a ms/batch (~ax vs CPU)" *gpu-dev* (fmt2 i-g0) (fmt2 (/ i-cpu i-g0))))
        (when *has-triton?*
          (println (format "  Infer ~a FP32 (Triton ON) : ~a ms/batch (~ax vs CPU)" *gpu-dev* (fmt2 i-g1) (fmt2 (/ i-cpu i-g1)))))
        (println (format "  Infer ~a AMP bf16+Triton  : ~a ms/batch (~ax vs CPU)" *gpu-dev* (fmt2 i-amp) (fmt2 (/ i-cpu i-amp)))))))
  (nn-enable-triton! 'auto))

;; ============================================================================
;; 4. GPT Language Model (6 layers, 6 heads, 384 dim, V=8192, B=4, T=128)
;; ============================================================================
(println "\n=== 4. GPT Language Model (6L/6H/384D, V=8192, B=4, T=128, RMSNorm+SwiGLU) ===")
(let* ((run-gpt-train (lambda (dev amp? triton?)
                        (nn-enable-triton! triton?)
                        (let* ((gpt (GPT 8192 128 6 6 384 'norm 'rmsnorm 'mlp 'swiglu 'device dev))
                               (opt (optim-adamw (gpt 'parameters) 3e-4))
                               (idx (tensor-randint 0 8192 '(4 128) 'dtype 'int64 'device dev))
                               (tgt (tensor-randint 0 8192 '(4 128) 'dtype 'int64 'device dev)))
                          (bench-ms dev 2 8
                            (lambda ()
                              (opt 'zero-grad!)
                              (let ((loss (if amp?
                                              (with-autocast dev 'bfloat16 (gpt 'loss idx tgt))
                                              (gpt 'loss idx tgt))))
                                (loss 'backward!)
                                (opt 'step!)))))))
       (run-gpt-infer (lambda (dev amp? triton?)
                        (nn-enable-triton! triton?)
                        (let* ((gpt (GPT 8192 128 6 6 384 'norm 'rmsnorm 'mlp 'swiglu 'device dev))
                               (idx (tensor-randint 0 8192 '(4 128) 'dtype 'int64 'device dev)))
                          (gpt 'eval!)
                          (bench-ms dev 3 12
                            (lambda ()
                              (no-grad
                                (if amp?
                                    (with-autocast dev 'bfloat16 (gpt 'forward idx))
                                    (gpt 'forward idx)))))))))
  (let* ((t-cpu (run-gpt-train 'cpu #f #f))
         (i-cpu (run-gpt-infer 'cpu #f #f)))
    (println (format "  Train CPU FP32             : ~a ms/step (~a tok/s)"
                     (fmt2 t-cpu) (fmt1 (/ (* 512.0 1000.0) t-cpu))))
    (when *has-gpu?*
      (let* ((t-g0  (run-gpt-train *gpu-dev* #f #f))
             (t-g1  (if *has-triton?* (run-gpt-train *gpu-dev* #f #t) t-g0))
             (t-amp (run-gpt-train *gpu-dev* #t *has-triton?*)))
        (println (format "  Train ~a FP32 (Triton OFF): ~a ms/step (~a tok/s, ~ax vs CPU)"
                         *gpu-dev* (fmt2 t-g0) (fmt1 (/ (* 512.0 1000.0) t-g0)) (fmt2 (/ t-cpu t-g0))))
        (when *has-triton?*
          (println (format "  Train ~a FP32 (Triton ON) : ~a ms/step (~a tok/s, ~ax vs CPU)"
                           *gpu-dev* (fmt2 t-g1) (fmt1 (/ (* 512.0 1000.0) t-g1)) (fmt2 (/ t-cpu t-g1)))))
        (println (format "  Train ~a AMP bf16+Triton  : ~a ms/step (~a tok/s, ~ax vs CPU)"
                         *gpu-dev* (fmt2 t-amp) (fmt1 (/ (* 512.0 1000.0) t-amp)) (fmt2 (/ t-cpu t-amp))))))
    (println (format "  Infer CPU FP32 (prefill)   : ~a ms/batch (~a tok/s)"
                     (fmt2 i-cpu) (fmt1 (/ (* 512.0 1000.0) i-cpu))))
    (when *has-gpu?*
      (let* ((i-g0  (run-gpt-infer *gpu-dev* #f #f))
             (i-amp (run-gpt-infer *gpu-dev* #t *has-triton?*)))
        (println (format "  Infer ~a FP32 (Triton OFF): ~a ms/batch (~a tok/s, ~ax vs CPU)"
                         *gpu-dev* (fmt2 i-g0) (fmt1 (/ (* 512.0 1000.0) i-g0)) (fmt2 (/ i-cpu i-g0))))
        (println (format "  Infer ~a AMP bf16+Triton  : ~a ms/batch (~a tok/s, ~ax vs CPU)"
                         *gpu-dev* (fmt2 i-amp) (fmt1 (/ (* 512.0 1000.0) i-amp)) (fmt2 (/ i-cpu i-amp)))))))
  (nn-enable-triton! 'auto))

;; Large-vocab LLM Cross-Entropy (`N=512, V=32000`): Eager vs Tiled Streaming Triton
(when *has-triton?*
  (println "\n=== 4b. LLM Head Cross-Entropy (N=512 tokens, V=32,000 vocab, fwd+bwd) ===")
  (let* ((lg-e (tensor-randn '(512 32000) 'dtype 'float32 'device *gpu-dev* 'requires-grad #t))
         (lg-t (tensor-randn '(512 32000) 'dtype 'float32 'device *gpu-dev* 'requires-grad #t))
         (tgt  (tensor-randint 0 32000 '(512) 'dtype 'int64 'device *gpu-dev*))
         (ms-e (bench-ms *gpu-dev* 3 15 (lambda ()
                                          (let ((l (nn-cross-entropy lg-e tgt)))
                                            (l 'backward!)
                                            (tensor-zero-grad! lg-e)))))
         (ms-t (bench-ms *gpu-dev* 3 15 (lambda ()
                                          (let ((l (triton-cross-entropy lg-t tgt)))
                                            (l 'backward!)
                                            (tensor-zero-grad! lg-t))))))
    (println (format "  ~a Eager nn-cross-entropy       : ~a ms" *gpu-dev* (fmt2 ms-e)))
    (println (format "  ~a Tiled triton-cross-entropy   : ~a ms (~ax faster)" *gpu-dev* (fmt2 ms-t) (fmt2 (/ ms-e ms-t))))))

;; ============================================================================
;; 5. Custom Subgraph Fusion: Eager vs dl_opt (C++17) vs ad_compile (OpenMP) vs Triton GPU
;; ============================================================================
(println "\n=== 5. Custom 9-Op Gated Subgraph (4,194,304 floats, fwd + bwd) ===")
(define (eager-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 (nn-softplus (- x y)))))

(define-optimized (fused-gate-cpu x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 (nn-softplus (- x y))))
  'backend 'native)

(define-native-vjp-batch (vjp-gate-omp (x double) (y double))
  (+ (* (/ 1.0 (+ 1.0 (exp (- (+ x y))))) (tanh x))
     (* 0.5 (log (+ 1.0 (exp (- x y)))))))

(let* ((N   4194304)
       (x   (tensor-randn (list N) 'dtype 'float32 'requires-grad #t))
       (y   (tensor-randn (list N) 'dtype 'float32 'requires-grad #t))
       (xy  (tensor-stack (list (x 'detach) (y 'detach)) 1))
       (go  (tensor-ones  (list N) 'dtype 'float32))
       (ms-eager (bench-ms 'cpu 2 8 (lambda ()
                                      (let ((o (eager-gate x y)))
                                        (o 'backward! go)
                                        (tensor-zero-grad! x) (tensor-zero-grad! y)))))
       (ms-dlopt (bench-ms 'cpu 2 8 (lambda ()
                                      (let ((o (fused-gate-cpu x y)))
                                        (o 'backward! go)
                                        (tensor-zero-grad! x) (tensor-zero-grad! y)))))
       (ms-vjp   (bench-ms 'cpu 2 8 (lambda () (vjp-gate-omp xy)))))
  (println (format "  CPU Eager PyTorch (9 ops)       : ~a ms" (fmt2 ms-eager)))
  (println (format "  CPU dl_opt C++17 fused autograd : ~a ms (~ax vs Eager CPU)" (fmt2 ms-dlopt) (fmt2 (/ ms-eager ms-dlopt))))
  (println (format "  CPU ad_compile OpenMP VJP       : ~a ms (~ax vs Eager CPU)" (fmt2 ms-vjp) (fmt2 (/ ms-eager ms-vjp))))
  (when *has-triton?*
    (define-triton-fused (fused-gate-gpu x y)
      (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 (nn-softplus (- x y)))))
    (let* ((xg  (tensor-randn (list N) 'dtype 'float32 'device *gpu-dev* 'requires-grad #t))
           (yg  (tensor-randn (list N) 'dtype 'float32 'device *gpu-dev* 'requires-grad #t))
           (gog (tensor-ones  (list N) 'dtype 'float32 'device *gpu-dev*))
           (ms-ge (bench-ms *gpu-dev* 3 15 (lambda ()
                                             (let ((o (eager-gate xg yg)))
                                               (o 'backward! gog)
                                               (tensor-zero-grad! xg) (tensor-zero-grad! yg)))))
           (ms-gt (bench-ms *gpu-dev* 3 15 (lambda ()
                                             (let ((o (fused-gate-gpu xg yg)))
                                               (o 'backward! gog)
                                               (tensor-zero-grad! xg) (tensor-zero-grad! yg))))))
      (println (format "  ~a Eager PyTorch (9 ops)       : ~a ms (~ax vs Eager CPU)" *gpu-dev* (fmt2 ms-ge) (fmt2 (/ ms-eager ms-ge))))
      (println (format "  ~a AOT Triton fused fwd+bwd    : ~a ms (~ax vs Eager ~a, ~ax vs CPU)"
                       *gpu-dev* (fmt2 ms-gt) (fmt2 (/ ms-ge ms-gt)) *gpu-dev* (fmt2 (/ ms-eager ms-gt)))))))

;; ============================================================================
;; 6. Native C++17 vs OpenMP `parallel-for` (Custom 4M-Element Kernel)
;; ============================================================================
(println "\n=== 6. Custom Native Kernel: 1-Thread C++17 vs OpenMP `parallel-for` (4M floats) ===")
(define-native (custom-norm-1t (x tensor) (out tensor) -> void)
  (let ((px (tensor-data-f32 x))
        (po (tensor-data-f32 out))
        (n  (tensor-numel x)))
    (for (i 0 n)
      (let ((v (aref px i)))
        (aset! po i (/ v (sqrt (+ (* v v) 1.0))))))))

(define-native (custom-norm-omp (x tensor) (out tensor) -> void)
  (let ((px (tensor-data-f32 x))
        (po (tensor-data-f32 out))
        (n  (tensor-numel x)))
    (parallel-for (i 0 n)
      (let ((v (aref px i)))
        (aset! po i (/ v (sqrt (+ (* v v) 1.0))))))))

(let* ((x   (tensor-randn '(4194304) 'dtype 'float32))
       (out (tensor-empty '(4194304) 'dtype 'float32))
       (m1  (bench-ms 'cpu 3 25 (lambda () (custom-norm-1t x out))))
       (mp  (bench-ms 'cpu 3 25 (lambda () (custom-norm-omp x out)))))
  (println (format "  define-native (1 thread, -O3)   : ~a ms" (fmt2 m1)))
  (println (format "  define-native + OpenMP (~a thr) : ~a ms (~ax speedup)" (torch-num-threads) (fmt2 mp) (fmt2 (/ m1 mp)))))

;; ============================================================================
;; 7. Data Loading: Scheme DataLoader vs Zero-GIL C++17 PrefetchDataLoader
;; ============================================================================
(when *has-data?*
  (println "\n=== 7. Data Loading (16,384 samples x [3, 32, 32], B=64, 1 full epoch) ===")
  (let* ((X (tensor-randn '(16384 3 32 32) 'dtype 'float32))
         (Y (tensor-randint 0 10 '(16384) 'dtype 'int64))
         (dl-scm (DataLoader X Y 'batch-size 64 'shuffle #t 'num-workers 0))
         (dl-cpp (DataLoader X Y 'batch-size 64 'shuffle #t 'num-workers 4 'prefetch 8))
         (ms-scm (bench-ms 'cpu 1 3 (lambda () (dl-scm 'for-each-batch (lambda (_bx _by) #t)))))
         (ms-cpp (bench-ms 'cpu 1 3 (lambda () (dl-cpp 'for-each-batch (lambda (_bx _by) #t))))))
    (println (format "  Scheme DataLoader (0 workers)   : ~a ms/epoch" (fmt2 ms-scm)))
    (println (format "  C++17 PrefetchDataLoader (4 thr): ~a ms/epoch (~ax faster)" (fmt2 ms-cpp) (fmt2 (/ ms-scm ms-cpp))))
    (dl-cpp 'close!)))

(println "\nDone.")
