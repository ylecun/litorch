;; ============================================================================
;; examples/homoiconic-ai/xla_shardy_demo.scm — StableHLO / XLA / Shardy via PJRT
;; ============================================================================
;; Demonstrates driving OpenXLA (StableHLO + Shardy SPMD + XLA) directly from
;; LiTorch via the pure-C PJRT API with ZERO Python at runtime:
;;   1. Inspecting generated StableHLO + Shardy (`sdy.mesh`, `sdy.sharding`) MLIR
;;   2. Whole-program XLA-compiled MLP training loop (`define-xla-grad`)
;;   3. 4-device 2D-mesh (data=2, model=2) Megatron-style Tensor+Data Parallelism
;;      automatically partitioned by OpenXLA Shardy
;;   4. Seamless PyTorch `autograd-function` interop (`xla-autograd`)

(import "xla")

(println "=========================================================================")
(println "  LiTorch StableHLO / XLA / Shardy via Native PJRT C-API Demo")
(println "=========================================================================")

(if (not (xla-available?))
    (begin
      (println "No PJRT plugin installed yet. Run:")
      (println "  bash scripts/setup_pjrt.sh --cpu    # or --cuda / --tpu / --mps"))
    (begin

;; Use 4 virtual devices on CPU so Shardy's 2x2 SPMD partitioner runs live!
(if (file-exists? ".opt/pjrt/lib/pjrt_c_api_cpu_plugin.so")
    (xla-init! 'cpu 'devices 4)
    (xla-init!))

(println "Backend:" (xla-backend) "| Addressable devices:" (length (xla-devices)))

;; 1. Inspect generated StableHLO + Shardy MLIR for a Megatron-style MLP block
(define mesh (xla-mesh '((data 2) (model 2))))
(define (megatron-mlp-loss x y w1 w2)
  (let* ((h    (xla-sharding-constraint (xla-relu (xla-matmul x w1)) '("data" "model")))
         (pred (xla-matmul h w2)))
    (xla-mse-loss pred y)))

(println "\n--- 1. Generated StableHLO + Shardy MLIR (Forward) ---")
(display (xla-stablehlo
           (lambda (x w1 w2)
             (let ((h (xla-sharding-constraint (xla-relu (xla-matmul x w1)) '("data" "model"))))
               (xla-matmul h w2)))
           (list (cons '(16 32) 'float32) (cons '(32 64) 'float32) (cons '(64 8) 'float32))
           'mesh mesh
           'in-shardings '(("data" #f) (#f "model") ("model" #f))
           'out-shardings '(("data" #f))
           'name "megatron_fwd"))

;; 2. Whole-program XLA-compiled MLP training loop (15 SGD steps)
(println "\n--- 2. Whole-Program XLA Training Loop (define-xla-grad) ---")
(define-xla-grad (mlp-loss-and-grad x y w1 b1 w2 b2)
  (let* ((h    (nn-silu (nn-linear x w1 b1)))
         (pred (nn-linear h w2 b2)))
    (mse-loss pred y)))

(let* ((x  (tensor-randn '(64 16) 'dtype 'float32))
       (w-true (tensor-randn '(16 4) 'dtype 'float32))
       (y  (x 'matmul w-true))
       (w1 (* (tensor-randn '(32 16) 'dtype 'float32) 0.2))
       (b1 (tensor-zeros '(32) 'dtype 'float32))
       (w2 (* (tensor-randn '(4 32) 'dtype 'float32) 0.2))
       (b2 (tensor-zeros '(4) 'dtype 'float32))
       (lr 0.15))
  (let loop ((step 0))
    (when (<= step 15)
      (let* ((res   (mlp-loss-and-grad x y w1 b1 w2 b2))
             (loss  (tensor-item (car res)))
             (grads (cadr res)))
        (when (or (= step 0) (= step 5) (= step 10) (= step 15))
          (println "  step" step " | XLA loss =" loss))
        (set! w1 (- w1 (* lr (list-ref grads 2))))
        (set! b1 (- b1 (* lr (list-ref grads 3))))
        (set! w2 (- w2 (* lr (list-ref grads 4))))
        (set! b2 (- b2 (* lr (list-ref grads 5))))
        (loop (+ step 1))))))

;; 3. Live 4-device Shardy 2D Mesh (data=2, model=2) Megatron Forward + Backward
(when (>= (length (xla-devices)) 4)
  (println "\n--- 3. Live 4-Device Shardy 2x2 SPMD Megatron Forward + Backward ---")
  (let* ((shardy-vag
           (xla-value-and-grad megatron-mlp-loss
                               'mesh mesh
                               'in-shardings '(("data" #f) ("data" #f) (#f "model") ("model" #f))
                               'name "megatron_spmd_train"))
         (x  (tensor-randn '(16 32) 'dtype 'float32))
         (y  (tensor-randn '(16 8)  'dtype 'float32))
         (w1 (* (tensor-randn '(32 64) 'dtype 'float32) 0.2))
         (w2 (* (tensor-randn '(64 8)  'dtype 'float32) 0.2))
         (res (shardy-vag x y w1 w2))
         (w1r (tensor-detach w1))
         (w2r (tensor-detach w2)))
    (tensor-requires-grad! w1r #t)
    (tensor-requires-grad! w2r #t)
    (let* ((pr ((nn-relu (x 'matmul w1r)) 'matmul w2r))
           (lr (tensor-mean (* (- pr y) (- pr y)))))
      (tensor-backward! lr)
      (println "  Shardy 2x2 loss:" (tensor-item (car res)) "| err vs PyTorch:" (abs (- (tensor-item (car res)) (tensor-item lr))))
      (println "  Shardy 2x2 dW1 max err:" (tensor-item (tensor-max (tensor-abs (- (list-ref (cadr res) 2) (tensor-grad w1r))))))
      (println "  Shardy 2x2 dW2 max err:" (tensor-item (tensor-max (tensor-abs (- (list-ref (cadr res) 3) (tensor-grad w2r)))))))))

;; 4. PyTorch autograd interop (`xla-autograd`)
(println "\n--- 4. PyTorch Autograd Interop (xla-autograd) ---")
(let* ((xla-layer (xla-autograd (lambda (x w) (xla-gelu (xla-matmul x w)))))
       (x (tensor-randn '(8 16) 'dtype 'float32 'requires-grad #t))
       (w (tensor-randn '(16 12) 'dtype 'float32 'requires-grad #t))
       (out (xla-layer x w)))
  (tensor-backward! (tensor-sum (* out out)))
  (println "  xla-layer output shape:" (tensor-shape out)
           "| dW norm:" (tensor-item (tensor-sqrt (tensor-sum (* (tensor-grad w) (tensor-grad w)))))))

(println "\n--- 5. PJRT Runtime Stats ---")
(println " " (xla-stats))))
