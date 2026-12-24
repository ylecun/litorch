;; Automated test suite for AMP autocast, OpenMP parallel-for, VM/Model profiler, and WorkerPool collectives

(import "nnlib")
(import "profile")
(import "remote")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))

(println "=== Running test_systems.scm ===")

;; 1. Mixed-Precision AMP (`with-autocast`)
(chk "autocast disabled by default" (not (torch-autocast-enabled? 'cpu)))
(define amp-y
  (with-autocast 'cpu 'bfloat16
    (chk "autocast enabled inside block" (torch-autocast-enabled? 'cpu))
    (tensor-matmul (tensor-ones '(4 4)) (tensor-ones '(4 4)))))
(chk "autocast restored after block" (not (torch-autocast-enabled? 'cpu)))
(chk "autocast matmul produced bfloat16" (eq? (amp-y 'dtype) 'bfloat16))
(chk "autocast matmul values accurate" (< (abs (- (((amp-y 'to 'float32) 'sum) 'item) 64.0)) 1e-3))

;; 2. OpenMP `(parallel-for ...)` in `define-native`
(define-native (omp-scale-add (x tensor) (a double) (b double) -> tensor)
  "Elementwise a*x + b computed in parallel with OpenMP."
  (let* ((xf (c-inline "v_x.to(torch::kFloat32).contiguous()"))
         (n  (c-inline "v_xf.numel()"))
         (out (c-inline "torch::empty_like(v_xf)"))
         (src (c-inline "v_xf.data_ptr<float>()"))
         (dst (c-inline "v_out.data_ptr<float>()")))
    (parallel-for (i 0 n)
      (c-inline "v_dst[v_i] = (float)(v_a * v_src[v_i] + v_b)"))
    out))

(define omp-in (tensor-arange 0 1000))
(define omp-out (omp-scale-add omp-in 2.0 3.0))
(chk "OpenMP parallel-for length" (= (omp-out 'numel) 1000))
(chk "OpenMP parallel-for elem 0" (< (abs (- (tensor-item (omp-out [0])) 3.0)) 1e-5))
(chk "OpenMP parallel-for elem 999" (< (abs (- (tensor-item (omp-out [999])) 2001.0)) 1e-4))

;; 3. C++ VM Function Profiler + Model Profiler + Memory Report
(define (prof-leaf n) (* n n))
(define (prof-outer n)
  (let loop ((i 0) (s 0))
    (if (>= i n) s (loop (+ i 1) (+ s (prof-leaf i))))))

(define pr (profile-run (lambda () (prof-outer 200))))
(chk "profile-run computed exact result" (= (dict-ref pr 'result) 2646700))
(define pstats (dict-ref pr 'stats))
(chk "profile-run recorded VM functions" (pair? pstats))
(define leaf-row
  (let lp ((xs pstats))
    (cond ((null? xs) #f)
          ((string=? (dict-ref (car xs) 'name) "prof-leaf") (car xs))
          (else (lp (cdr xs))))))
(chk "VM profiler counted 200 calls to prof-leaf"
     (and leaf-row (= (dict-ref leaf-row 'calls) 200)))

(define mlp (Sequential (Linear 16 32) (ReLU) (Linear 32 4)))
(define mprof (profile-model mlp (tensor-randn '(8 16)) 1 3 #f))
(chk "profile-model params exact" (= (dict-ref mprof 'params) (+ (* 16 32) 32 (* 32 4) 4)))
(chk "profile-model FLOPs > 0" (> (dict-ref mprof 'flops) 0))
(chk "profile-model output shape (8 4)" (equal? (dict-ref mprof 'out-shape) '(8 4)))
(chk "profile-model recorded 3 layers via forward hook" (= (length (dict-ref mprof 'layers)) 3))
(chk "profile-model restores *nn-forward-hook* to #f" (not *nn-forward-hook*))

;; Recursive submodule profiling on a non-Sequential custom Module (LeNet5) + nested ResBlock2d
(let* ((ln (LeNet5))
       (lp (profile-model ln (tensor-randn '(2 1 28 28)) 1 2 #f))
       (ln-layers (dict-ref lp 'layers))
       (ln-names  (map (lambda (r) (dict-ref r 'name)) ln-layers)))
  (chk "profile-model LeNet5 captures all 5 submodules recursively" (= (length ln-layers) 5))
  (chk "profile-model LeNet5 qualified names include c1 and out"
       (and (member "c1" ln-names) (member "out" ln-names)))
  (chk "profile-model LeNet5 FLOPs > 100000" (> (dict-ref lp 'flops) 100000)))

(let* ((rb (ResBlock2d 4 8 2))
       (rp (profile-model rb (tensor-randn '(2 4 8 8)) 1 2 #f))
       (rb-layers (dict-ref rp 'layers))
       (max-depth (fold-left (lambda (a r) (max a (dict-ref r 'depth 0))) 0 rb-layers)))
  (chk "profile-model ResBlock2d captures nested shortcut submodules (depth >= 1)" (>= max-depth 1))
  (chk "profile-model ResBlock2d FLOPs > 0" (> (dict-ref rp 'flops) 0)))

;; GPU stream-synchronized profiling (runs on XPU/CUDA if available)
(when (torch-xpu-available?)
  (let* ((gmod ((LeNet5) 'to! 'xpu))
         (gx   (tensor-randn '(4 1 28 28) 'device 'xpu))
         (gp   (profile-model gmod gx 1 2 #f)))
    (chk "profile-model on XPU reports device xpu"
         (let ((ds (symbol->string (dict-ref gp 'device))))
           (and (>= (string-length ds) 3) (string=? (substring ds 0 3) "xpu"))))
    (chk "profile-model on XPU captures 5 submodules with GPU sync"
         (= (length (dict-ref gp 'layers)) 5))))

(chk "memory-report returns gc-stats" (dict? (memory-report)))

;; 4. WorkerPool Distributed Collectives (`set-all!`, `all-gather`, `all-reduce!`)
(define pool (WorkerPool 2))
((pool 'worker 0) 'set! 'g (tensor '(1.0 2.0 3.0)))
((pool 'worker 1) 'set! 'g (tensor '(5.0 6.0 7.0)))
(define avg-g (pool 'all-reduce! 'g 'mean))
(chk "all-reduce! mean correct"
     (< (((tensor-abs (- avg-g (tensor '(3.0 4.0 5.0)))) 'max) 'item) 1e-5))
(define w0-g ((pool 'worker 0) 'get 'g))
(define w1-g ((pool 'worker 1) 'get 'g))
(chk "all-reduce! synced back to both workers"
     (and (< (((tensor-abs (- w0-g (tensor '(3.0 4.0 5.0)))) 'max) 'item) 1e-5)
          (< (((tensor-abs (- w1-g (tensor '(3.0 4.0 5.0)))) 'max) 'item) 1e-5)))
(pool 'close)

(println (format "test_systems.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_systems.scm failed"))
