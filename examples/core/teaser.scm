;; examples/core/teaser.scm — Executable Live Teaser of LiTorch's Core Features
;;
;; Runs a fast (~5s) live showcase of:
;;   1. PyTorch Tensors, NumPy/PyTorch [slice] syntax, {infix} math & autograd
;;   2. Two-tier compiler: Bytecode VM vs Lush-style `define-native` C++17 speedup
;;   3. Differentiable custom C++17 kernel via `define-native-autograd`
;;   4. OOP Deep Learning (`Sequential` MLP learning XOR in ~25 ms)
;;   5. Numerical Optimization (`LBFGS` solving Rosenbrock to 1e-15)
;;   6. Differentiable Key-Value `AssociativeMemory` backed by Meta FAISS (`HNSW32`)
;;   7. (If cached) Instant pretrained Hugging Face ResNet-18 inference
;;
;; Run:
;;   ./litorch examples/core/teaser.scm

(import "nnlib")
(define *has-optim*
  (try (begin (import "optim") #t)
       (catch _ #f)))
(torch-manual-seed! 42)

(define (fmt x dec)
  (let ((p (expt 10 dec)))
    (format "~a" (/ (round (* x p)) p))))

(println "======================================================================")
(println "  LiTorch Live Feature Teaser — Lisp + Native C++17 + PyTorch + FAISS")
(println "======================================================================")

;; ----------------------------------------------------------------------------
;; 1. Tensors, [slice] Syntax, {Infix} Math & Autograd
;; ----------------------------------------------------------------------------
(println "\n[1] PyTorch Tensors + [slice] + {Infix} Math + Autograd")
(let* ((W (tensor '((1.0 -2.0) (0.5 3.0)) 'requires-grad #t))
       (x (tensor '((2.0) (-1.0))))
       (b (tensor '((0.5) (-0.5))))
       (y {W @ x + b})
       (L {(y ** 2).sum()}))
  (L 'backward!)
  (println "  {W @ x + b}   =" ((y 'reshape '(2)) '->list))
  (println "  dL/dW         =" ((W 'grad) '->list))
  (let ((M ((tensor-arange 12) 'reshape '(3 4))))
    (println "  M[0:2, ::-2]  =" ((M [0:2, ::-2]) '->list))))

;; ----------------------------------------------------------------------------
;; 2. Two-Tier Compiler: Bytecode VM vs Lush-Style `define-native` C++17
;; ----------------------------------------------------------------------------
(println "\n[2] Two-Tier Compiler: Bytecode VM vs `define-native` C++17")
(define (fib-vm n)
  (if (<= n 1) n (+ (fib-vm (- n 1)) (fib-vm (- n 2)))))

(define-native (fib-native (n int64) -> int64)
  (if (<= n 1) n (+ (fib-native (- n 1)) (fib-native (- n 2)))))

(let* ((t0 (time-ms)) (r-vm (fib-vm 30))     (dt-vm (- (time-ms) t0))
       (t1 (time-ms)) (r-c  (fib-native 30)) (dt-c  (- (time-ms) t1)))
  (println (format "  fib(30) = ~a | Bytecode VM: ~a ms | C++17 native: ~a ms (~ax speedup)"
                   r-vm (fmt dt-vm 1) (fmt dt-c 2) (fmt (/ dt-vm (max dt-c 0.01)) 1))))

;; ----------------------------------------------------------------------------
;; 3. Differentiable Custom C++17 Autograd Kernel (`define-native-autograd`)
;; ----------------------------------------------------------------------------
(println "\n[3] Differentiable C++17 Kernel (`define-native-autograd`: y = x^3)")
(define-native-autograd (teaser-cube (x tensor) -> tensor)
  (forward
    (let* ((xc  (tensor-contiguous x))
           (n   (tensor-numel xc))
           (out (tensor-empty-like xc))
           (px  (tensor-data-f32 xc))
           (po  (tensor-data-f32 out)))
      (for (i 0 n)
        (let ((v (aref px i)))
          (aset! po i (* v (* v v)))))
      out))
  (backward (grad-out)
    (let* ((xc  (tensor-contiguous x))
           (gc  (tensor-contiguous grad-out))
           (n   (tensor-numel xc))
           (gx  (tensor-empty-like xc))
           (px  (tensor-data-f32 xc))
           (pg  (tensor-data-f32 gc))
           (po  (tensor-data-f32 gx)))
      (for (i 0 n)
        (let ((v (aref px i)))
          (aset! po i (* (aref pg i) (* (float32 3.0) (* v v))))))
      gx)))

(let* ((x (tensor '(1.0 2.0 3.0) 'dtype 'float32 'requires-grad #t))
       (y (teaser-cube x))
       (s (tensor-sum y)))
  (s 'backward!)
  (println "  x       =" (x '->list))
  (println "  x^3     =" (y '->list))
  (println "  d/dx    =" ((x 'grad) '->list)))

;; ----------------------------------------------------------------------------
;; 4. OOP Deep Learning (`lib/nnlib`: Sequential MLP learning XOR)
;; ----------------------------------------------------------------------------
(println "\n[4] OOP Deep Learning (`lib/nnlib`: Sequential MLP on XOR)")
(let* ((net (Sequential (Linear 2 16) (GELU) (Linear 16 1) (Sigmoid)))
       (opt (optim-adamw (net 'parameters) 0.05))
       (X   (tensor '((0.0 0.0) (0.0 1.0) (1.0 0.0) (1.0 1.0))))
       (Y   (tensor '((0.0) (1.0) (1.0) (0.0))))
       (t0  (time-ms)))
  (for (ep 1 200)
    (opt 'zero-grad!)
    (let ((loss (nn-mse-loss (net X) Y)))
      (loss 'backward!)
      (opt 'step!)))
  (let ((dt (- (time-ms) t0))
        (preds (map (lambda (v) (fmt v 3)) (((net X) 'reshape '(4)) '->list))))
    (println (format "  Trained ~a params in ~a ms | XOR predictions: ~a"
                     (net 'num-parameters) (fmt dt 1) preds))))

;; ----------------------------------------------------------------------------
;; 5. Second-Order / Quasi-Newton Optimization (L-BFGS on 2D Rosenbrock)
;; ----------------------------------------------------------------------------
(println "\n[5] Second-Order Optimization (L-BFGS on 2D Rosenbrock)")
(define (rosenbrock x)
  (let ((x0 (x 'select 0 0)) (x1 (x 'select 0 1)))
    {(1.0 - x0)**2 + 100.0 * (x1 - x0**2)**2}))

(if *has-optim*
    (let ((res (minimize rosenbrock (tensor '(-1.2 1.0)) 'method 'lbfgs 'tol 1e-7)))
      (println (format "  x* = ~a | f(x*) = ~a | iters = ~a"
                       (map (lambda (v) (fmt v 5)) ((dict-ref res 'x) '->list))
                       (fmt (dict-ref res 'fun) 8)
                       (dict-ref res 'nit))))
    (begin
      (define-class RosenbrockEBM (EBM)
        (method (energy x y)
          (let ((y0 (y 'select -1 0)) (y1 (y 'select -1 1)))
            {(1.0 - y0)**2 + 100.0 * (y1 - y0**2)**2})))
      (let* ((ebm  (RosenbrockEBM))
             (info (ebm 'infer-info (tensor '((0.0)) 'dtype 'float64)
                        'method 'lbfgs 'steps 80 'step-size 0.2 'history 10 'tol 1e-9
                        'y-init (tensor '((-1.2 1.0)) 'dtype 'float64)))
             (ystar (((dict-ref info 'y) 'reshape '(2)) '->list)))
        (println (format "  x* = ~a | E(x*) = ~a | steps = ~a (EBM LBFGSInfer)"
                         (map (lambda (v) (fmt v 5)) ystar)
                         (fmt ((dict-ref info 'energy) 'item) 8)
                         (dict-ref info 'steps-run))))))

;; ----------------------------------------------------------------------------
;; 6. Differentiable Key-Value AssociativeMemory (`top-m` + `entmax15`)
;; ----------------------------------------------------------------------------
(println "\n[6] Differentiable Key-Value AssociativeMemory (10,000 slots, top-m + entmax15)")
(let* ((mem (AssociativeMemory 10000 32 16
              'similarity 'cosine 'normalization 'entmax15
              'temperature 0.15 'top-m 16 'faiss-factory "HNSW32"))
       (q   (tensor-requires-grad! (tensor-randn '(8 32)) #t))
       (t0  (time-ms))
       (ret (mem 'retrieve q))
       (dt  (- (time-ms) t0))
       (y   (dict-ref ret 'output))
       (loss ((* y y) 'sum))
       (be  (if (mem 'faiss-index) "FAISS HNSW32" "PyTorch topk")))
  (loss 'backward!)
  (println (format "  Retrieved [8, 16] from 10k slots via ~a+entmax15 in ~a ms | grad(q) norm = ~a"
                   be (fmt dt 2)
                   (fmt ((tensor-sqrt ((* (q 'grad) (q 'grad)) 'sum)) 'item) 4))))

;; ----------------------------------------------------------------------------
;; 7. Optional Pretrained Hugging Face Vision Checkpoint (if cached locally)
;; ----------------------------------------------------------------------------
(let ((cached (%hub-find-cached "timm/resnet18.a1_in1k" "model.safetensors")))
  (when cached
    (println "\n[7] Hugging Face Pretrained Checkpoint (native C++17 .safetensors)")
    (let* ((dev   (torch-default-device))
           (model (hf-load-pretrained 'resnet18 'device dev))
           (t0    (time-ms))
           (out   (no-grad (model (tensor-randn '(4 3 224 224) 'device dev))))
           (dt    (- (time-ms) t0)))
      (println (format "  ResNet-18 forward [4, 3, 224, 224] -> ~a on ~a in ~a ms"
                       (out 'shape) dev (fmt dt 1))))))

(println "\n======================================================================")
(println "  Next: read docs/tutorial.md or explore examples/README.md!")
(println "======================================================================")
