;; ============================================================================
;; examples/homoiconic-ai/xla_gpu_bench.scm
;; Cross-Platform Benchmark: PyTorch Eager vs LiTorch AOT Triton vs OpenXLA/PJRT
;; ============================================================================
;;
;; Benchmarks identical workloads on GPU (Apple Silicon Metal/MPS, NVIDIA CUDA,
;; or Intel Arc XPU) with all tensors kept 100% resident in device memory:
;;   1. RMSNorm Forward ([4096 x 1024] FP32, plus [65536 x 4096] BF16 on CUDA)
;;   2. 9-Op Gated Subgraph Fusion (4.19M FP32, plus 67.1M FP32 on CUDA — Fwd & Fwd+Bwd)
;;   3. Streaming Cross-Entropy (N=512, V=32000 FP32, plus N=4096, V=128256 BF16 on CUDA)
;;   4. 4-Layer MLP (B=256, 512->1024->1024->1024->10, GELU — Fwd & Fwd+Bwd)
;;   5. LLaMA SwiGLU MLP Block ([2048 x 1024, H=2816] — Fwd & Fwd+Bwd)
;;   6. LLaMA Causal Transformer Block (B=8, T=256, D=512, H=8 — Fwd & Fwd+Bwd)
;;   7. 6-Layer LLaMA Transformer Stack (6L, B=8, T=256, D=512, H=8 — Fwd & Fwd+Bwd)
;;   8. Datacenter CUDA Scaling (B=16, T=512, D=1024, H=16 Transformer + 4-GPU Shardy SPMD)
;;
;; Usage:
;;   ./litorch examples/homoiconic-ai/xla_gpu_bench.scm

(import "nnlib")
(import "dl_opt")
(import "xla")

(define *has-triton?*
  (try (begin (import "triton") (triton-available?)) (catch _ #f)))

(define dev (torch-default-device))
(define has-xla? (xla-available?))

(when has-xla?
  ;; Prefer active GPU PJRT plugin over CPU simulation when benchmarking GPU
  (cond
    ((and (eq? dev 'cuda) (file-exists? ".opt/pjrt/lib/pjrt_c_api_cuda_plugin.so"))
     (xla-init! 'cuda))
    ((and (eq? dev 'mps) (file-exists? ".opt/pjrt/lib/pjrt_c_api_mps_plugin.dylib"))
     (xla-init! 'mps))
    (else
     (xla-init!))))

(when (eq? dev 'cuda)
  (try (torch-enable-hopper-sdp! #t) (catch _ #f)))

(define (fmt3 x) (/ (round (* x 1000.0)) 1000.0))
(define (fmt2 x) (/ (round (* x 100.0)) 100.0))

(define (sync-torch!)
  (cond ((eq? dev 'cuda) (torch-cuda-synchronize!))
        ((eq? dev 'mps)  (torch-mps-synchronize!))
        ((eq? dev 'xpu)  (torch-xpu-synchronize!))))

;; Median latency (ms) across `iters` timed runs after `warm` warmups (Torch/Triton)
(define (sort-nums xs)
  (if (null? xs)
      '()
      (let* ((p (car xs))
             (lo (let lp ((r (cdr xs)) (a '()))
                   (cond ((null? r) a)
                         ((< (car r) p) (lp (cdr r) (cons (car r) a)))
                         (else (lp (cdr r) a)))))
             (hi (let lp ((r (cdr xs)) (a '()))
                   (cond ((null? r) a)
                         ((>= (car r) p) (lp (cdr r) (cons (car r) a)))
                         (else (lp (cdr r) a))))))
        (append (sort-nums lo) (list p) (sort-nums hi)))))

;; Median of 3 synchronized batches of `iters` runs (matches `triton_gpu_demo.scm` & `optimization_bench.scm`!)
(define (bench-torch warm iters thunk)
  (let wlp ((i 0))
    (when (< i warm) (thunk) (wlp (+ i 1))))
  (sync-torch!)
  (let ((samples '()))
    (let tlp ((trial 0))
      (when (< trial 3)
        (sync-torch!)
        (let ((t0 (time-ms)))
          (let lp ((i 0))
            (when (< i iters) (thunk) (lp (+ i 1))))
          (sync-torch!)
          (set! samples (cons (/ (- (time-ms) t0) (* 1.0 iters)) samples)))
        (tlp (+ trial 1))))
    (cadr (sort-nums samples))))

;; Median of 3 batches of `iters` persistent on-device XLA PJRT executions
(define (bench-xla warm iters step-and-free-thunk)
  (let wlp ((i 0))
    (when (< i warm) (step-and-free-thunk) (wlp (+ i 1))))
  (let ((samples '()))
    (let tlp ((trial 0))
      (when (< trial 3)
        (let ((t0 (time-ms)))
          (let lp ((i 0))
            (when (< i iters) (step-and-free-thunk) (lp (+ i 1))))
          (set! samples (cons (/ (- (time-ms) t0) (* 1.0 iters)) samples)))
        (tlp (+ trial 1))))
    (cadr (sort-nums samples))))

(println "=========================================================================")
(println "  LiTorch GPU Benchmark: PyTorch Eager vs AOT Triton vs OpenXLA / PJRT")
(println "=========================================================================")
(println "PyTorch:" (torch-version) "| Torch Device:" dev "| Triton:" (if *has-triton?* (triton-backend) 'none))
(when has-xla?
  (println "OpenXLA PJRT:" (xla-backend) "| Devices:" (length (xla-devices))
           "|" (map (lambda (d) (dict-ref d 'name)) (xla-devices))))
(println "")

;; ============================================================================
;; 1. RMSNorm Forward ([4096 x 1024] FP32)
;; ============================================================================
(println "=== 1. RMSNorm Forward [4096 x 1024] (FP32) ===")
(let* ((rn (RMSNorm 1024 'device dev))
       (x  (tensor-randn '(4096 1024) 'dtype 'float32 'device dev))
       (w  (rn.weight 'detach)))
  (nn-enable-triton! #f)
  (define t-eager (bench-torch 6 25 (lambda () (no-grad (rn x)))))
  (println (format "  PyTorch Eager (~a)   : ~a ms" dev (fmt3 t-eager)))
  (when *has-triton?*
    (nn-enable-triton! #t)
    (let ((t-tri (bench-torch 6 25 (lambda () (no-grad (rn x))))))
      (println (format "  LiTorch AOT Triton   : ~a ms (~ax vs Eager)" (fmt3 t-tri) (fmt2 (/ t-eager t-tri))))))
  (when has-xla?
    (let* ((xla-rn (xla-jit (lambda (in-x in-w) (xla-rms-norm in-x in-w 1e-6)) 'name "rmsnorm_f32"))
           (bx (xla-device-put x))
           (bw (xla-device-put w))
           (t-xla (bench-xla 6 25 (lambda () (let ((bo (xla-rn bx bw))) (xla-device-free! bo))))))
      (xla-device-free! (list bx bw))
      (println (format "  LiTorch OpenXLA PJRT : ~a ms (~ax vs Eager)" (fmt3 t-xla) (fmt2 (/ t-eager t-xla)))))))

;; ============================================================================
;; 2. 9-Op Gated Subgraph Fusion (4,194,304 FP32 — Forward & Forward+Backward)
;; ============================================================================
(println "\n=== 2. 9-Op Gated Subgraph [4,194,304 FP32] (Forward & Forward+Backward) ===")
(when *has-triton?*
  (define-triton-fused (tri-gated9 a b)
    (+ (* (nn-sigmoid (+ a b)) (tanh a))
       (* 0.5 (nn-softplus (- a b))))))

(define-xla (xla-gated9-fwd a b)
  (+ (* (nn-sigmoid (+ a b)) (tanh a))
     (* 0.5 (nn-softplus (- a b)))))

(define-xla-grad (xla-gated9-vag a b)
  (mean (+ (* (nn-sigmoid (+ a b)) (tanh a))
           (* 0.5 (nn-softplus (- a b))))))

(let* ((n 4194304)
       (x (tensor-randn (list n) 'dtype 'float32 'device dev))
       (y (tensor-randn (list n) 'dtype 'float32 'device dev))
       (t-efwd (bench-torch 6 25
                 (lambda ()
                   (no-grad
                     (+ (* (nn-sigmoid (+ x y)) (tanh x))
                        (* 0.5 (nn-softplus (- x y))))))))
       (xr (tensor-detach x))
       (yr (tensor-detach y)))
  (tensor-requires-grad! xr #t)
  (tensor-requires-grad! yr #t)
  (let ((t-ebwd (bench-torch 5 20
                  (lambda ()
                    (tensor-zero-grad! xr)
                    (tensor-zero-grad! yr)
                    (let ((l (tensor-mean (+ (* (nn-sigmoid (+ xr yr)) (tanh xr))
                                             (* 0.5 (nn-softplus (- xr yr)))))))
                      (tensor-backward! l))))))
    (println (format "  PyTorch Eager (~a)   : Fwd ~a ms | Fwd+Bwd ~a ms" dev (fmt3 t-efwd) (fmt3 t-ebwd)))
    (when *has-triton?*
      (let ((t-tfwd (bench-torch 6 25 (lambda () (no-grad (tri-gated9 x y)))))
            (t-tbwd (bench-torch 5 20
                      (lambda ()
                        (tensor-zero-grad! xr)
                        (tensor-zero-grad! yr)
                        (tensor-backward! (tensor-mean (tri-gated9 xr yr)))))))
        (println (format "  LiTorch AOT Triton   : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                         (fmt3 t-tfwd) (fmt2 (/ t-efwd t-tfwd))
                         (fmt3 t-tbwd) (fmt2 (/ t-ebwd t-tbwd))))))
    (when has-xla?
      (let* ((bx (xla-device-put x))
             (by (xla-device-put y))
             (t-xfwd (bench-xla 6 25 (lambda () (xla-device-free! (xla-gated9-fwd bx by)))))
             (t-xbwd (bench-xla 5 20 (lambda () (xla-device-free! (xla-gated9-vag bx by))))))
        (xla-device-free! (list bx by))
        (println (format "  LiTorch OpenXLA PJRT : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                         (fmt3 t-xfwd) (fmt2 (/ t-efwd t-xfwd))
                         (fmt3 t-xbwd) (fmt2 (/ t-ebwd t-xbwd))))))))

;; ============================================================================
;; 3. Cross-Entropy [N=512, V=32000] (FP32 Forward & Forward+Backward)
;; ============================================================================
(println "\n=== 3. Vocabulary Softmax / Cross-Entropy [512 x 32000] (FP32) ===")
(let* ((N 512) (V 32000)
       (logits  (tensor-randn (list N V) 'dtype 'float32 'device dev))
       (targets (tensor-to (tensor-randint 0 V (list N) 'device dev) 'int64))
       (lr (tensor-detach logits)))
  (tensor-requires-grad! lr #t)
  (let ((t-efwd (bench-torch 4 20 (lambda () (no-grad (nn-cross-entropy logits targets)))))
        (t-ebwd (bench-torch 4 15 (lambda ()
                                    (tensor-zero-grad! lr)
                                    (tensor-backward! (nn-cross-entropy lr targets))))))
    (println (format "  PyTorch Eager (~a)   : Fwd ~a ms | Fwd+Bwd ~a ms" dev (fmt3 t-efwd) (fmt3 t-ebwd)))
    (when *has-triton?*
      (let ((t-tfwd (bench-torch 4 20 (lambda () (no-grad (triton-cross-entropy logits targets)))))
            (t-tbwd (bench-torch 4 15 (lambda ()
                                        (tensor-zero-grad! lr)
                                        (tensor-backward! (triton-cross-entropy lr targets))))))
        (println (format "  LiTorch AOT Triton   : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                         (fmt3 t-tfwd) (fmt2 (/ t-efwd t-tfwd))
                         (fmt3 t-tbwd) (fmt2 (/ t-ebwd t-tbwd))))))
    (when has-xla?
      ;; Fused XLA log-softmax + integer target selection (no [N, V] one-hot buffer!)
      (let* ((tgt-cpu (tensor-to targets 'cpu))
             (cls-ids (tensor-reshape (tensor-arange 0 V 'dtype 'int64) (list 1 V)))
             (xla-ce-fn (lambda (lg tgt cids)
                          (let* ((m   (xla-max lg -1 #t))
                                 (shf (xla-sub lg m))
                                 (lse (xla-log (xla-sum (xla-exp shf) -1 #t)))
                                 (lp  (xla-sub shf lse))
                                 (sel (xla-where (xla-eq (xla-reshape tgt (list N 1)) cids) lp 0.0)))
                            (xla-neg (xla-mean (xla-sum sel -1))))))
             (xla-ce-fwd (xla-jit xla-ce-fn 'name "ce_fwd"))
             (xla-ce-vag (xla-value-and-grad xla-ce-fn 'argnums '(0) 'name "ce_vag"))
             (bl (xla-device-put logits))
             (bt (xla-device-put tgt-cpu))
             (bc (xla-device-put cls-ids))
             (t-xfwd (bench-xla 4 20 (lambda () (xla-device-free! (xla-ce-fwd bl bt bc)))))
             (t-xbwd (bench-xla 4 15 (lambda () (xla-device-free! (xla-ce-vag bl bt bc))))))
        (xla-device-free! (list bl bt bc))
        (println (format "  LiTorch OpenXLA PJRT : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                         (fmt3 t-xfwd) (fmt2 (/ t-efwd t-xfwd))
                         (fmt3 t-xbwd) (fmt2 (/ t-ebwd t-xbwd))))))))

;; ============================================================================
;; 4. 4-Layer MLP (B=256, 512 -> 1024 -> 1024 -> 1024 -> 10, GELU)
;; ============================================================================
(define (run-mlp-bench dt label)
  (println (format "\n=== 4. 4-Layer MLP [B=256, 512->1024x3->10] (~a) ===" label))
  (let* ((m (Sequential
              (Linear 512 1024) (GELU)
              (Linear 1024 1024) (GELU)
              (Linear 1024 1024) (GELU)
              (Linear 1024 10)))
         (_ (begin (m 'to! dev) (when (eq? dt 'bfloat16) (m 'to-dtype! 'bfloat16))))
         (x (tensor-randn '(256 512) 'dtype dt 'device dev))
         (y (tensor-randn '(256 10)  'dtype dt 'device dev))
         (params (m 'parameters)))
    (nn-enable-triton! #f)
    (let* ((t-efwd (bench-torch 5 25 (lambda () (no-grad (m 'forward x)))))
           (t-ebwd (bench-torch 5 20
                     (lambda ()
                       (for-each (lambda (p) (tensor-zero-grad! p)) params)
                       (let ((p (m 'forward x)))
                         (tensor-backward! (tensor-mean (* (- p y) (- p y)))))))))
      (println (format "  PyTorch Eager (~a)   : Fwd ~a ms | Fwd+Bwd ~a ms" dev (fmt3 t-efwd) (fmt3 t-ebwd)))
      (when (eq? dev 'cuda)
        (nn-enable-triton! #t)
        (let* ((g-fwd (torch-make-cuda-graph (lambda () (no-grad (m 'forward x)))))
               (g-bwd (torch-make-cuda-graph
                        (lambda ()
                          (for-each (lambda (p) (tensor-zero-grad! p)) params)
                          (let ((p (m 'forward x)))
                            (tensor-backward! (tensor-mean (* (- p y) (- p y))))))))
               (t-gfwd (bench-torch 5 25 (lambda () (g-fwd))))
               (t-gbwd (bench-torch 5 20 (lambda () (g-bwd)))))
          (println (format "  LiTorch CUDA Graph   : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                           (fmt3 t-gfwd) (fmt2 (/ t-efwd t-gfwd))
                           (fmt3 t-gbwd) (fmt2 (/ t-ebwd t-gbwd))))))
      (when has-xla?
        (let* ((mlp-xla-fwd
                 (xla-jit
                   (lambda (ix w1 b1 w2 b2 w3 b3 w4 b4)
                     (let* ((h1 (xla-gelu (xla-linear ix w1 b1)))
                            (h2 (xla-gelu (xla-linear h1 w2 b2)))
                            (h3 (xla-gelu (xla-linear h2 w3 b3))))
                       (xla-linear h3 w4 b4)))
                   'name "mlp4_fwd"))
               (mlp-xla-vag
                 (xla-value-and-grad
                   (lambda (ix iy w1 b1 w2 b2 w3 b3 w4 b4)
                     (let* ((h1 (xla-gelu (xla-linear ix w1 b1)))
                            (h2 (xla-gelu (xla-linear h1 w2 b2)))
                            (h3 (xla-gelu (xla-linear h2 w3 b3)))
                            (pr (xla-linear h3 w4 b4)))
                       (xla-mse-loss pr iy)))
                   'argnums '(2 3 4 5 6 7 8 9)
                   'name "mlp4_vag"))
               (bx  (xla-device-put x))
               (by  (xla-device-put y))
               (bw1 (xla-device-put (tensor-detach (list-ref params 0))))
               (bb1 (xla-device-put (tensor-detach (list-ref params 1))))
               (bw2 (xla-device-put (tensor-detach (list-ref params 2))))
               (bb2 (xla-device-put (tensor-detach (list-ref params 3))))
               (bw3 (xla-device-put (tensor-detach (list-ref params 4))))
               (bb3 (xla-device-put (tensor-detach (list-ref params 5))))
               (bw4 (xla-device-put (tensor-detach (list-ref params 6))))
               (bb4 (xla-device-put (tensor-detach (list-ref params 7))))
               (t-xfwd (bench-xla 5 25 (lambda () (xla-device-free! (mlp-xla-fwd bx bw1 bb1 bw2 bb2 bw3 bb3 bw4 bb4)))))
               (t-xbwd (bench-xla 5 20 (lambda () (xla-device-free! (mlp-xla-vag bx by bw1 bb1 bw2 bb2 bw3 bb3 bw4 bb4))))))
          (xla-device-free! (list bx by bw1 bb1 bw2 bb2 bw3 bb3 bw4 bb4))
          (println (format "  LiTorch OpenXLA PJRT : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                           (fmt3 t-xfwd) (fmt2 (/ t-efwd t-xfwd))
                           (fmt3 t-xbwd) (fmt2 (/ t-ebwd t-xbwd)))))))))

(run-mlp-bench 'float32 "FP32")
(run-mlp-bench 'bfloat16 "BF16")

;; ============================================================================
;; 5. LLaMA SwiGLU MLP Block ([2048 x 1024], Hidden=2816, FP32 & BF16)
;; ============================================================================
(define (run-swiglu-bench M D H dt label)
  (println (format "\n=== 5. LLaMA SwiGLU Block [~ax~a, H=~a] (~a) ===" M D H label))
  (let* ((sw (SwiGLUMLP D 'hidden-dim H 'device dev))
         (_  (when (eq? dt 'bfloat16) (sw 'to-dtype! 'bfloat16)))
         (x  (tensor-randn (list M D) 'dtype dt 'device dev))
         (xr (tensor-detach x))
         (params (sw 'parameters)))
    (tensor-requires-grad! xr #t)
    (nn-enable-triton! #f)
    (let* ((t-efwd (bench-torch 5 25 (lambda () (no-grad (sw 'forward x)))))
           (t-ebwd (bench-torch 5 20
                     (lambda ()
                       (tensor-zero-grad! xr)
                       (for-each (lambda (p) (tensor-zero-grad! p)) params)
                       (let ((o (sw 'forward xr)))
                         (tensor-backward! (tensor-mean (* o o))))))))
      (println (format "  PyTorch Eager (~a)   : Fwd ~a ms | Fwd+Bwd ~a ms" dev (fmt3 t-efwd) (fmt3 t-ebwd)))
      (when *has-triton?*
        (nn-enable-triton! #t)
        (let* ((t-tfwd (bench-torch 5 25 (lambda () (no-grad (sw 'forward x)))))
               (t-tbwd (bench-torch 5 20
                         (lambda ()
                           (tensor-zero-grad! xr)
                           (for-each (lambda (p) (tensor-zero-grad! p)) params)
                           (let ((o (sw 'forward xr)))
                             (tensor-backward! (tensor-mean (* o o))))))))
          (println (format "  LiTorch AOT Triton   : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                           (fmt3 t-tfwd) (fmt2 (/ t-efwd t-tfwd))
                           (fmt3 t-tbwd) (fmt2 (/ t-ebwd t-tbwd)))))
        (when (eq? dev 'cuda)
          (let* ((g-fwd (torch-make-cuda-graph (lambda () (no-grad (sw 'forward x)))))
                 (g-bwd (torch-make-cuda-graph
                          (lambda ()
                            (tensor-zero-grad! xr)
                            (for-each (lambda (p) (tensor-zero-grad! p)) params)
                            (let ((o (sw 'forward xr)))
                              (tensor-backward! (tensor-mean (* o o)))))))
                 (t-gfwd (bench-torch 5 25 (lambda () (g-fwd))))
                 (t-gbwd (bench-torch 5 20 (lambda () (g-bwd)))))
            (println (format "  LiTorch Triton+Graph : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                             (fmt3 t-gfwd) (fmt2 (/ t-efwd t-gfwd))
                             (fmt3 t-gbwd) (fmt2 (/ t-ebwd t-gbwd)))))))
      (when has-xla?
        (let* ((wg (tensor-randn (list H D) 'dtype dt))
               (wu (tensor-randn (list H D) 'dtype dt))
               (wd (tensor-randn (list D H) 'dtype dt))
               (sw-fn (lambda (ix w-gate w-up w-down)
                        (let* ((g (xla-silu (xla-linear ix w-gate)))
                               (u (xla-linear ix w-up)))
                          (xla-linear (xla-mul g u) w-down))))
               (sw-fwd (xla-jit sw-fn 'name "swiglu_fwd"))
               (sw-vag (xla-value-and-grad
                         (lambda (ix w-gate w-up w-down)
                           (let ((o (sw-fn ix w-gate w-up w-down)))
                             (xla-mean (xla-mul o o))))
                         'name "swiglu_vag"))
               (bx  (xla-device-put x))
               (bwg (xla-device-put wg))
               (bwu (xla-device-put wu))
               (bwd (xla-device-put wd))
               (t-xfwd (bench-xla 5 25 (lambda () (xla-device-free! (sw-fwd bx bwg bwu bwd)))))
               (t-xbwd (bench-xla 5 20 (lambda () (xla-device-free! (sw-vag bx bwg bwu bwd))))))
          (xla-device-free! (list bx bwg bwu bwd))
          (println (format "  LiTorch OpenXLA PJRT : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                           (fmt3 t-xfwd) (fmt2 (/ t-efwd t-xfwd))
                           (fmt3 t-xbwd) (fmt2 (/ t-ebwd t-xbwd)))))))))

(run-swiglu-bench 2048 1024 2816 'float32 "FP32")
(run-swiglu-bench 2048 1024 2816 'bfloat16 "BF16")

;; ============================================================================
;; 6 & 7. LLaMA Causal Transformer Block & 6-Layer Transformer Stack
;; ============================================================================
;; Helper building 1 LLaMA Transformer layer in pure XLA IR (`RMSNorm + Causal MHA + SwiGLU`)
(define (make-causal-mask-tensor T dt)
  ;; Additive causal mask `(1 1 T T)`: `0.0` for `j <= i`, `-1e4` for `j > i`
  (let* ((idx (tensor-arange 0 T 'dtype 'int64))
         (r   (tensor-reshape idx (list T 1)))
         (c   (tensor-reshape idx (list 1 T)))
         ;; `(c > r)` is strictly upper-triangular -> `-1e4`, else `0.0`
         (upper (tensor-to (> c r) dt)))
    (tensor-reshape (* upper -10000.0) (list 1 1 T T))))

(define (xla-llama-block x mask B T D H Hd eps rn1 wq wk wv wo rn2 wg wu wd)
  (let* ((BT   (* B T))
         (xn1  (xla-reshape (xla-rms-norm x rn1 eps) (list BT D)))
         (q    (xla-transpose (xla-reshape (xla-linear xn1 wq) (list B T H Hd)) '(0 2 1 3)))
         (k    (xla-transpose (xla-reshape (xla-linear xn1 wk) (list B T H Hd)) '(0 2 1 3)))
         (v    (xla-transpose (xla-reshape (xla-linear xn1 wv) (list B T H Hd)) '(0 2 1 3)))
         (sc   (xla-add (xla-mul (xla-matmul q (xla-transpose k 2 3)) (/ 1.0 (sqrt (* 1.0 Hd)))) mask))
         (pr   (xla-softmax sc -1))
         (ctx  (xla-reshape (xla-transpose (xla-matmul pr v) '(0 2 1 3)) (list BT D)))
         (ao   (xla-reshape (xla-linear ctx wo) (list B T D)))
         (h1   (xla-add x ao))
         (xn2  (xla-reshape (xla-rms-norm h1 rn2 eps) (list BT D)))
         (mo   (xla-reshape (xla-linear (xla-mul (xla-silu (xla-linear xn2 wg))
                                                 (xla-linear xn2 wu))
                                        wd)
                            (list B T D))))
    (xla-add h1 mo)))

(define (run-transformer-bench n-layers B T D H dt label)
  (println (format "\n=== ~a-Layer LLaMA Transformer [B=~a, T=~a, D=~a, H=~a] (~a) ==="
                   n-layers B T D H label))
  (let* ((Hd (quotient D H))
         (Hff (let ((raw (inexact->exact (floor (* (/ 8.0 3.0) D)))))
                (* 64 (quotient (+ raw 63) 64))))
         (blks (let lp ((i 0) (acc '()))
                 (if (>= i n-layers)
                     acc
                     (let ((b (TransformerBlock D H 'n-layer n-layers 'norm 'rmsnorm 'mlp 'swiglu 'device dev)))
                       (when (eq? dt 'bfloat16) (b 'to-dtype! 'bfloat16))
                       (lp (+ i 1) (cons b acc))))))
         (all-params (let lp ((bs blks) (acc '()))
                       (if (null? bs) acc (lp (cdr bs) (append acc ((car bs) 'parameters))))))
         (x  (tensor-randn (list B T D) 'dtype dt 'device dev))
         (xr (tensor-detach x))
         (run-stack (lambda (inp)
                      (if (= n-layers 1)
                          ((car blks) 'forward inp)
                          (let lp ((bs blks) (delta #f) (res inp))
                            (if (null? bs)
                                (res 'add delta)
                                (let ((p ((car bs) 'forward-stream delta res)))
                                  (lp (cdr bs) (car p) (cadr p)))))))))
    (tensor-requires-grad! xr #t)
    (nn-enable-triton! #f)
    (let* ((t-efwd (bench-torch 4 15 (lambda () (no-grad (run-stack x)))))
           (t-ebwd (bench-torch 3 12
                     (lambda ()
                       (tensor-zero-grad! xr)
                       (for-each (lambda (p) (tensor-zero-grad! p)) all-params)
                       (let ((o (run-stack xr)))
                         (tensor-backward! (tensor-mean (* o o))))))))
      (println (format "  PyTorch Eager (~a)   : Fwd ~a ms | Fwd+Bwd ~a ms" dev (fmt3 t-efwd) (fmt3 t-ebwd)))
      (when *has-triton?*
        (nn-enable-triton! #t)
        (let* ((t-tfwd (bench-torch 4 15 (lambda () (no-grad (run-stack x)))))
               (t-tbwd (bench-torch 3 12
                         (lambda ()
                           (tensor-zero-grad! xr)
                           (for-each (lambda (p) (tensor-zero-grad! p)) all-params)
                           (let ((o (run-stack xr)))
                             (tensor-backward! (tensor-mean (* o o))))))))
          (println (format "  LiTorch AOT Triton   : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                           (fmt3 t-tfwd) (fmt2 (/ t-efwd t-tfwd))
                           (fmt3 t-tbwd) (fmt2 (/ t-ebwd t-tbwd)))))
        (when (eq? dev 'cuda)
          (let* ((g-fwd (torch-make-cuda-graph (lambda () (no-grad (run-stack x)))))
                 (g-bwd (torch-make-cuda-graph
                          (lambda ()
                            (tensor-zero-grad! xr)
                            (for-each (lambda (p) (tensor-zero-grad! p)) all-params)
                            (let ((o (run-stack xr)))
                              (tensor-backward! (tensor-mean (* o o)))))))
                 (t-gfwd (bench-torch 4 15 (lambda () (g-fwd))))
                 (t-gbwd (bench-torch 3 12 (lambda () (g-bwd)))))
            (println (format "  LiTorch Triton+Graph : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                             (fmt3 t-gfwd) (fmt2 (/ t-efwd t-gfwd))
                             (fmt3 t-gbwd) (fmt2 (/ t-ebwd t-gbwd)))))))
      (when has-xla?
        ;; Allocate `9 * n-layers` layer weight buffers on PJRT device
        (let* ((mask-b (xla-device-put (make-causal-mask-tensor T dt)))
               (bx     (xla-device-put x))
               (w-bufs
                 (let lp ((i 0) (acc '()))
                   (if (>= i n-layers)
                       acc
                       (lp (+ i 1)
                           (append acc
                                   (list (xla-device-put (tensor-ones  (list D)     'dtype dt))
                                         (xla-device-put (* (tensor-randn (list D D)   'dtype dt) 0.02))
                                         (xla-device-put (* (tensor-randn (list D D)   'dtype dt) 0.02))
                                         (xla-device-put (* (tensor-randn (list D D)   'dtype dt) 0.02))
                                         (xla-device-put (* (tensor-randn (list D D)   'dtype dt) 0.02))
                                         (xla-device-put (tensor-ones  (list D)     'dtype dt))
                                         (xla-device-put (* (tensor-randn (list Hff D) 'dtype dt) 0.02))
                                         (xla-device-put (* (tensor-randn (list Hff D) 'dtype dt) 0.02))
                                         (xla-device-put (* (tensor-randn (list D Hff) 'dtype dt) 0.02))))))))
               (stack-fn
                 (lambda all-args
                   (let ((in-x (car all-args))
                         (in-m (cadr all-args)))
                     (let lp ((i 0) (ws (cddr all-args)) (cur in-x))
                       (if (>= i n-layers)
                           cur
                           (let ((nxt (xla-llama-block cur in-m B T D H Hd 1e-6
                                                       (list-ref ws 0) (list-ref ws 1) (list-ref ws 2)
                                                       (list-ref ws 3) (list-ref ws 4) (list-ref ws 5)
                                                       (list-ref ws 6) (list-ref ws 7) (list-ref ws 8))))
                             (lp (+ i 1) (list-tail ws 9) nxt)))))))
               (grad-argnums
                 ;; Differentiate w.r.t. `x` (0) and all layer weights (`2 .. 2 + 9*L - 1`), skipping `mask` (1)
                 (cons 0 (let lp ((k 2) (acc '()))
                           (if (>= k (+ 2 (* 9 n-layers)))
                               (reverse acc)
                               (lp (+ k 1) (cons k acc))))))
               (xla-tf-fwd (xla-jit stack-fn 'name (format "llama_~aL_fwd" n-layers)))
               (xla-tf-vag (xla-value-and-grad
                             (lambda all-args
                               (let ((out (apply stack-fn all-args)))
                                 (xla-mean (xla-mul out out))))
                             'argnums grad-argnums
                             'name (format "llama_~aL_vag" n-layers)))
               (call-args (cons bx (cons mask-b w-bufs)))
               (t-xfwd (bench-xla 4 15 (lambda () (xla-device-free! (apply xla-tf-fwd call-args)))))
               (t-xbwd (bench-xla 3 12 (lambda () (xla-device-free! (apply xla-tf-vag call-args))))))
          (xla-device-free! call-args)
          (println (format "  LiTorch OpenXLA PJRT : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                           (fmt3 t-xfwd) (fmt2 (/ t-efwd t-xfwd))
                           (fmt3 t-xbwd) (fmt2 (/ t-ebwd t-xbwd)))))))))

(run-transformer-bench 1 8 256 512 8 'float32  "FP32")
(run-transformer-bench 1 8 256 512 8 'bfloat16 "BF16")
(run-transformer-bench 6 8 256 512 8 'bfloat16 "BF16")

;; ============================================================================
;; 8. Datacenter GPU Benchmarks (NVIDIA H200 / CUDA + Multi-GPU Shardy SPMD)
;; ============================================================================
(when (eq? dev 'cuda)
  (println "\n=== 8a. Datacenter BF16 RMSNorm [65536 x 4096] ===")
  (let* ((rn (RMSNorm 4096 'device 'cuda))
         (_  (rn 'to-dtype! 'bfloat16))
         (x  (tensor-randn '(65536 4096) 'dtype 'bfloat16 'device 'cuda))
         (w  (rn.weight 'detach)))
    (nn-enable-triton! #f)
    (let ((t-efwd (bench-torch 5 25 (lambda () (no-grad (rn x))))))
      (println (format "  PyTorch Eager (cuda) : ~a ms" (fmt3 t-efwd)))
      (when *has-triton?*
        (nn-enable-triton! #t)
        (let ((t-tfwd (bench-torch 5 25 (lambda () (no-grad (rn x))))))
          (println (format "  LiTorch AOT Triton   : ~a ms (~ax)" (fmt3 t-tfwd) (fmt2 (/ t-efwd t-tfwd))))))
      (when has-xla?
        (let* ((xla-rn (xla-jit (lambda (ix iw) (xla-rms-norm ix iw 1e-6)) 'name "dc_rmsnorm_bf16"))
               (bx (xla-device-put x))
               (bw (xla-device-put w))
               (t-xfwd (bench-xla 5 25 (lambda () (xla-device-free! (xla-rn bx bw))))))
          (xla-device-free! (list bx bw))
          (println (format "  LiTorch OpenXLA PJRT : ~a ms (~ax)" (fmt3 t-xfwd) (fmt2 (/ t-efwd t-xfwd))))))))

  (println "\n=== 8b. Datacenter 9-Op Gated Subgraph [67,108,864 FP32 = 805 MB I/O] ===")
  (let* ((n 67108864)
         (x (tensor-randn (list n) 'dtype 'float32 'device 'cuda))
         (y (tensor-randn (list n) 'dtype 'float32 'device 'cuda))
         (xr (tensor-detach x))
         (yr (tensor-detach y)))
    (tensor-requires-grad! xr #t)
    (tensor-requires-grad! yr #t)
    (let ((t-efwd (bench-torch 5 20
                    (lambda ()
                      (no-grad
                        (+ (* (nn-sigmoid (+ x y)) (tanh x))
                           (* 0.5 (nn-softplus (- x y))))))))
          (t-ebwd (bench-torch 4 15
                    (lambda ()
                      (tensor-zero-grad! xr)
                      (tensor-zero-grad! yr)
                      (tensor-backward! (tensor-mean (+ (* (nn-sigmoid (+ xr yr)) (tanh xr))
                                                        (* 0.5 (nn-softplus (- xr yr))))))))))
      (println (format "  PyTorch Eager (cuda) : Fwd ~a ms | Fwd+Bwd ~a ms" (fmt3 t-efwd) (fmt3 t-ebwd)))
      (when *has-triton?*
        (let ((t-tfwd (bench-torch 5 20 (lambda () (no-grad (tri-gated9 x y)))))
              (t-tbwd (bench-torch 4 15
                        (lambda ()
                          (tensor-zero-grad! xr)
                          (tensor-zero-grad! yr)
                          (tensor-backward! (tensor-mean (tri-gated9 xr yr)))))))
          (println (format "  LiTorch AOT Triton   : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                           (fmt3 t-tfwd) (fmt2 (/ t-efwd t-tfwd))
                           (fmt3 t-tbwd) (fmt2 (/ t-ebwd t-tbwd))))))
      (when has-xla?
        (let* ((bx (xla-device-put x))
               (by (xla-device-put y))
               (t-xfwd (bench-xla 5 20 (lambda () (xla-device-free! (xla-gated9-fwd bx by)))))
               (t-xbwd (bench-xla 4 15 (lambda () (xla-device-free! (xla-gated9-vag bx by))))))
          (xla-device-free! (list bx by))
          (println (format "  LiTorch OpenXLA PJRT : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                           (fmt3 t-xfwd) (fmt2 (/ t-efwd t-xfwd))
                           (fmt3 t-xbwd) (fmt2 (/ t-ebwd t-xbwd))))))))

  (println "\n=== 8c. Datacenter Llama-3 Cross-Entropy [4096 x 128256] (BF16) ===")
  (let* ((N 4096) (V 128256)
         (logits  (tensor-randn (list N V) 'dtype 'bfloat16 'device 'cuda))
         (targets (tensor-to (tensor-randint 0 V (list N) 'device 'cuda) 'int64))
         (lr (tensor-detach logits)))
    (tensor-requires-grad! lr #t)
    (let ((t-efwd (bench-torch 3 15 (lambda () (no-grad (nn-cross-entropy logits targets)))))
          (t-ebwd (bench-torch 3 10 (lambda ()
                                      (tensor-zero-grad! lr)
                                      (tensor-backward! (nn-cross-entropy lr targets))))))
      (println (format "  PyTorch Eager (cuda) : Fwd ~a ms | Fwd+Bwd ~a ms" (fmt3 t-efwd) (fmt3 t-ebwd)))
      (when *has-triton?*
        (let ((t-tfwd (bench-torch 3 15 (lambda () (no-grad (triton-cross-entropy logits targets)))))
              (t-tbwd (bench-torch 3 10 (lambda ()
                                          (tensor-zero-grad! lr)
                                          (tensor-backward! (triton-cross-entropy lr targets))))))
          (println (format "  LiTorch AOT Triton   : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                           (fmt3 t-tfwd) (fmt2 (/ t-efwd t-tfwd))
                           (fmt3 t-tbwd) (fmt2 (/ t-ebwd t-tbwd))))))
      (when has-xla?
        (let* ((tgt-cpu (tensor-to targets 'cpu))
               (cls-ids (tensor-reshape (tensor-arange 0 V 'dtype 'int64) (list 1 V)))
               (xla-ce-fn (lambda (lg tgt cids)
                            (let* ((lgf (xla-cast lg 'float32))
                                   (m   (xla-max lgf -1 #t))
                                   (shf (xla-sub lgf m))
                                   (lse (xla-log (xla-sum (xla-exp shf) -1 #t)))
                                   (lp  (xla-sub shf lse))
                                   (sel (xla-where (xla-eq (xla-reshape tgt (list N 1)) cids) lp 0.0)))
                              (xla-neg (xla-mean (xla-sum sel -1))))))
               (xla-ce-fwd (xla-jit xla-ce-fn 'name "dc_ce_fwd"))
               (xla-ce-vag (xla-value-and-grad xla-ce-fn 'argnums '(0) 'name "dc_ce_vag"))
               (bl (xla-device-put logits))
               (bt (xla-device-put tgt-cpu))
               (bc (xla-device-put cls-ids))
               (t-xfwd (bench-xla 3 15 (lambda () (xla-device-free! (xla-ce-fwd bl bt bc)))))
               (t-xbwd (bench-xla 3 10 (lambda () (xla-device-free! (xla-ce-vag bl bt bc))))))
          (xla-device-free! (list bl bt bc))
          (println (format "  LiTorch OpenXLA PJRT : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                           (fmt3 t-xfwd) (fmt2 (/ t-efwd t-xfwd))
                           (fmt3 t-xbwd) (fmt2 (/ t-ebwd t-xbwd))))))))

  (run-transformer-bench 1 16 512 1024 16 'bfloat16 "BF16 (Datacenter D=1024)")

  ;; Single-GPU baseline for the `[8192 x 4096 -> 16384]` BF16 Megatron FFN (when running on 1 CUDA device)
  (when (and has-xla? (= (length (xla-devices)) 1))
    (println "\n=== 8d. Datacenter SwiGLU FFN [8192 x 4096, H=16384] (1x GPU BF16 Baseline) ===")
    (run-swiglu-bench 8192 4096 16384 'bfloat16 "BF16 (1x GPU)")))

;; Multi-GPU Shardy 2D SPMD (`data=2, model=2`) when >= 4 GPUs are visible!
(when (and has-xla? (>= (length (xla-devices)) 4))
  (println "\n=== 8c. Multi-GPU OpenXLA Shardy 2D SPMD (data=2 x model=2 on 4 Devices) ===")
  (let* ((B 8192) (D 4096) (Hff 16384)
         (dt 'bfloat16)
         (mesh (xla-mesh '((data 2) (model 2))))
         (ffn-fn (lambda (ix wg wu wd)
                   (let* ((g (xla-sharding-constraint (xla-silu (xla-matmul ix wg)) '("data" "model")))
                          (u (xla-sharding-constraint (xla-matmul ix wu) '("data" "model"))))
                     (xla-matmul (xla-mul g u) wd))))
         (shs '(("data" #f) (#f "model") (#f "model") ("model" #f)))
         (spmd-fwd (xla-jit ffn-fn 'mesh mesh 'in-shardings shs 'out-shardings '(("data" #f)) 'name "spmd_ffn_fwd"))
         (spmd-vag (xla-value-and-grad
                     (lambda (ix wg wu wd)
                       (let ((o (ffn-fn ix wg wu wd)))
                         (xla-mean (xla-mul o o))))
                     'mesh mesh 'in-shardings shs 'name "spmd_ffn_vag"))
         (single-fwd (xla-jit ffn-fn 'name "single_ffn_fwd"))
         (single-vag (xla-value-and-grad
                       (lambda (ix wg wu wd)
                         (let ((o (ffn-fn ix wg wu wd)))
                           (xla-mean (xla-mul o o))))
                       'name "single_ffn_vag"))
         (x  (tensor-randn (list B D)   'dtype dt))
         (wg (tensor-randn (list D Hff) 'dtype dt))
         (wu (tensor-randn (list D Hff) 'dtype dt))
         (wd (tensor-randn (list Hff D) 'dtype dt))
         ;; 1-GPU persistent buffers
         (bx1 (xla-device-put x 0)) (bwg1 (xla-device-put wg 0))
         (bwu1 (xla-device-put wu 0)) (bwd1 (xla-device-put wd 0))
         (t-1fwd (bench-xla 4 15 (lambda () (xla-device-free! (single-fwd bx1 bwg1 bwu1 bwd1)))))
         (t-1bwd (bench-xla 4 15 (lambda () (xla-device-free! (single-vag bx1 bwg1 bwu1 bwd1))))))
    (xla-device-free! (list bx1 bwg1 bwu1 bwd1))
    ;; 4-GPU Shardy persistent shard buffers
    (let* ((sx  (xla-shard-put x  mesh '("data" #f)))
           (swg (xla-shard-put wg mesh '(#f "model")))
           (swu (xla-shard-put wu mesh '(#f "model")))
           (swd (xla-shard-put wd mesh '("model" #f)))
           (t-4fwd (bench-xla 4 15 (lambda () (xla-device-free! (spmd-fwd sx swg swu swd)))))
           (t-4bwd (bench-xla 4 15 (lambda () (xla-device-free! (spmd-vag sx swg swu swd))))))
      (xla-device-free! (list sx swg swu swd))
      (println (format "  1-Device XLA [8192x4096->16384] BF16 : Fwd ~a ms | Fwd+Bwd ~a ms"
                       (fmt3 t-1fwd) (fmt3 t-1bwd)))
      (println (format "  4-Device Shardy 2x2 SPMD (data x TP) : Fwd ~a ms (~ax) | Fwd+Bwd ~a ms (~ax)"
                       (fmt3 t-4fwd) (fmt2 (/ t-1fwd t-4fwd))
                       (fmt3 t-4bwd) (fmt2 (/ t-1bwd t-4bwd)))))))

(println "\n=== Final Stats ===")
(when *has-triton?* (println "  Triton :" (triton-stats)))
(when has-xla?      (println "  XLA    :" (xla-stats)))
