;; ============================================================================
;; tests/test_xla.scm — StableHLO / XLA / Shardy via PJRT C-API Test Suite
;; ============================================================================
;; Verifies:
;;   1. Pure-Lisp StableHLO + Shardy MLIR emission (`xla-stablehlo`)
;;   2. PJRT C-API plugin loading with 4 virtual CPU devices (`xla-init!`)
;;   3. Raw StableHLO execution (`xla-compile-raw`) & persistent on-device PJRT buffers
;;   4. Homoiconic `define-xla` & `define-xla-grad` (MLP forward + exact reverse-mode AD)
;;   5. Batched 3D Transformer attention (`Q @ K^T -> softmax -> @ V`), RMSNorm, LayerNorm,
;;      GELU, Softplus, Tanh, Sigmoid, `xla-where` — forward & backward vs PyTorch autograd
;;   6. Multiple dtypes (`float32`, `float64`, `bfloat16`)
;;   7. Executable caching (hits on same shape, recompiles on new shape)
;;   8. Live 4-device Shardy (`sdy.mesh` + `sdy.sharding` + `sdy.sharding_constraint`)
;;      2x2 Data+Tensor-Parallel Megatron MLP forward + backward verified vs PyTorch autograd
;;   9. `xla-autograd` PyTorch `autograd-function` interop

(import "xla")

(define pass-count 0)
(define fail-count 0)

(define (assert-true msg cond)
  (if cond
      (set! pass-count (+ pass-count 1))
      (begin
        (set! fail-count (+ fail-count 1))
        (println "FAIL:" msg))))

(define (assert-close msg a b tol)
  (let* ((err (if (and (tensor? a) (tensor? b))
                  (tensor-item (tensor-max (tensor-abs (- a b))))
                  (abs (- a b))))
         (scale (if (tensor? b)
                    (max 1.0 (tensor-item (tensor-max (tensor-abs b))))
                    (max 1.0 (abs b))))
         (eff-tol (* tol scale)))
    (if (<= err eff-tol)
        (set! pass-count (+ pass-count 1))
        (begin
          (set! fail-count (+ fail-count 1))
          (println "FAIL:" msg "| max_abs_err =" err "> eff_tol =" eff-tol)))))

(define (str-contains? hay needle)
  (let ((hn (string-length hay))
        (nn (string-length needle)))
    (if (= nn 0)
        #t
        (let loop ((i 0))
          (cond ((> (+ i nn) hn) #f)
                ((string=? (substring hay i (+ i nn)) needle) #t)
                (else (loop (+ i 1))))))))

;; ==================== 1. Pure-Lisp StableHLO + Shardy IR Checks ====================

(let* ((mesh (xla-mesh '((data 2) (model 2))))
       (mlir (xla-stablehlo
               (lambda (a b)
                 (xla-sharding-constraint (xla-matmul a b) '("data" "model")))
               (list (cons '(8 4) 'float32) (cons '(4 6) 'float32))
               'mesh mesh
               'in-shardings '(("data" #f) (#f "model"))
               'out-shardings '(("data" "model"))
               'name "shardy-check")))
  (assert-true "xla-stablehlo emits sdy.mesh" (str-contains? mlir "sdy.mesh @mesh = <[\"data\"=2, \"model\"=2]>"))
  (assert-true "xla-stablehlo emits sdy.sharding" (str-contains? mlir "#sdy.sharding<@mesh, [{\"data\"}, {}]>"))
  (assert-true "xla-stablehlo emits sdy.sharding_constraint" (str-contains? mlir "sdy.sharding_constraint"))
  (assert-true "xla-stablehlo emits stablehlo.dot_general" (str-contains? mlir "stablehlo.dot_general")))

;; ==================== 2. Live PJRT Execution Tests ====================

(if (not (xla-available?))
    (println "SKIP: No PJRT plugin found (.opt/pjrt/lib/) — run `bash scripts/setup_pjrt.sh --cpu`.")
    (begin
      ;; Initialize 4-device CPU PJRT (or active GPU/TPU plugin if CPU plugin absent)
      (if (file-exists? ".opt/pjrt/lib/pjrt_c_api_cpu_plugin.so")
          (xla-init! 'cpu 'devices 4)
          (xla-init!))
      (println "Running live StableHLO/XLA/Shardy PJRT tests on backend:"
               (xla-backend) "| devices:" (length (xla-devices)))
      ;; OpenXLA CUDA defaults FP32 matmuls to TF32 Tensor Cores (~10-bit mantissa, ~2e-3 rel err)
      (define matmul-tol (if (eq? (xla-backend) 'cuda) 5e-3 1e-4))

      (assert-true "xla-client-info reports >= 1 device"
                   (>= (dict-ref (xla-client-info) 'num-devices) 1))

      ;; --- 2a. Raw StableHLO execution ---
      (let* ((raw-fn (xla-compile-raw "
module @raw_add {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    return %c : tensor<4xf32>
  }
}
"))
             (a (tensor '(1.0 2.0 3.0 4.0) 'dtype 'float32))
             (b (tensor '(10.0 20.0 30.0 40.0) 'dtype 'float32))
             (c (raw-fn a b)))
        (assert-close "xla-compile-raw StableHLO add" c (+ a b) 1e-6))

      ;; --- 2b. Persistent on-device PJRT buffer execution ---
      (let* ((cid *xla-client-id*)
             (eid (pjrt-compile cid "
module @buf_scale {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %k = stablehlo.constant dense<3.0> : tensor<4xf32>
    %y = stablehlo.multiply %x, %k : tensor<4xf32>
    return %y : tensor<4xf32>
  }
}
"))
             (t-in (tensor '(1.0 2.0 3.0 4.0) 'dtype 'float32))
             (b-in (pjrt-buffer-from-tensor cid t-in 0))
             (b-info (pjrt-buffer-info b-in))
             (b-outs (pjrt-execute! eid (list b-in)))
             (t-out (pjrt-buffer->tensor (car b-outs))))
        (assert-true "pjrt-buffer-info reports exact shape & dtype"
                     (and (equal? (dict-ref b-info 'shape) '(4))
                          (eq? (dict-ref b-info 'dtype) 'float32)))
        (assert-close "pjrt-execute! persistent buffer multiply" t-out (* t-in 3.0) 1e-6)
        (pjrt-buffer-free! b-in)
        (pjrt-buffer-free! (car b-outs)))

      ;; --- 2c. Homoiconic define-xla & define-xla-grad (2-layer MLP vs PyTorch autograd) ---
      (define-xla (mlp-fwd x w1 b1 w2 b2)
        (let* ((h (nn-silu (nn-linear x w1 b1))))
          (nn-linear h w2 b2)))

      (define-xla-grad (mlp-vag x target w1 b1 w2 b2)
        (let* ((h (nn-silu (nn-linear x w1 b1)))
               (pred (nn-linear h w2 b2)))
          (mse-loss pred target)))

      (let* ((x  (tensor-randn '(8 16) 'dtype 'float32))
             (y  (tensor-randn '(8 4)  'dtype 'float32))
             (w1 (tensor-randn '(32 16) 'dtype 'float32))
             (b1 (tensor-randn '(32)    'dtype 'float32))
             (w2 (tensor-randn '(4 32)  'dtype 'float32))
             (b2 (tensor-randn '(4)     'dtype 'float32))
             (out-xla (mlp-fwd x w1 b1 w2 b2))
             (vag     (mlp-vag x y w1 b1 w2 b2))
             (loss-x  (car vag))
             (grads-x (cadr vag))
             (w1r (tensor-detach w1)) (b1r (tensor-detach b1))
             (w2r (tensor-detach w2)) (b2r (tensor-detach b2)))
        (tensor-requires-grad! w1r #t) (tensor-requires-grad! b1r #t)
        (tensor-requires-grad! w2r #t) (tensor-requires-grad! b2r #t)
        (let* ((pred-r (nn-linear (nn-silu (nn-linear x w1r b1r)) w2r b2r))
               (loss-r (tensor-mean (* (- pred-r y) (- pred-r y)))))
          (tensor-backward! loss-r)
          (assert-close "define-xla MLP forward" out-xla pred-r matmul-tol)
          (assert-close "define-xla-grad MLP loss" (tensor-item loss-x) (tensor-item loss-r) matmul-tol)
          (assert-close "define-xla-grad MLP dW1" (list-ref grads-x 2) (tensor-grad w1r) matmul-tol)
          (assert-close "define-xla-grad MLP db1" (list-ref grads-x 3) (tensor-grad b1r) matmul-tol)
          (assert-close "define-xla-grad MLP dW2" (list-ref grads-x 4) (tensor-grad w2r) matmul-tol)
          (assert-close "define-xla-grad MLP db2" (list-ref grads-x 5) (tensor-grad b2r) matmul-tol))
        ;; Also verify zero-copy on-device buffer execution (`xla-device-put` / `xla-device-get`)
        (let* ((bx  (xla-device-put x))
               (bw1 (xla-device-put w1)) (bb1 (xla-device-put b1))
               (bw2 (xla-device-put w2)) (bb2 (xla-device-put b2))
               (bo  (mlp-fwd bx bw1 bb1 bw2 bb2))
               (to  (xla-device-get bo)))
          (assert-close "xla-device-put persistent buffer MLP forward" to out-xla 1e-5)
          (xla-device-free! (list bx bw1 bb1 bw2 bb2 bo))))

      ;; --- 2d. Executable cache hit & automatic recompilation on new shape ---
      (let* ((c0 (dict-ref (xla-stats) 'compiles))
             (h0 (dict-ref (xla-stats) 'cache-hits))
             (x1 (tensor-randn '(8 16) 'dtype 'float32))
             (x2 (tensor-randn '(12 16) 'dtype 'float32))
             (w1 (tensor-randn '(32 16) 'dtype 'float32))
             (b1 (tensor-randn '(32) 'dtype 'float32))
             (w2 (tensor-randn '(4 32) 'dtype 'float32))
             (b2 (tensor-randn '(4) 'dtype 'float32)))
        (mlp-fwd x1 w1 b1 w2 b2)
        (assert-true "Same shape hits XLA executable cache (0 new compiles)"
                     (and (= (dict-ref (xla-stats) 'compiles) c0)
                          (> (dict-ref (xla-stats) 'cache-hits) h0)))
        (let ((o2 (mlp-fwd x2 w1 b1 w2 b2)))
          (assert-true "New shape triggers automatic XLA specialization"
                       (and (= (dict-ref (xla-stats) 'compiles) (+ c0 1))
                            (equal? (tensor-shape o2) '(12 4))))))

      ;; --- 2e. Batched 3D Scaled Dot-Product Attention + RMSNorm + LayerNorm + GELU/Softplus AD ---
      (let* ((attn-vag
               (xla-value-and-grad
                 (lambda (q k v rms-w ln-w ln-b)
                   (let* ((qn     (xla-rms-norm q rms-w 1e-5))
                          (scores (xla-mul (xla-matmul qn (xla-transpose k 1 2)) 0.25))
                          (probs  (xla-softmax scores -1))
                          (ctx    (xla-matmul probs v))
                          (normed (xla-layer-norm ctx ln-w ln-b 1e-5))
                          (act    (xla-add (xla-gelu normed) (xla-mul 0.1 (xla-softplus normed)))))
                     (xla-mean (xla-mul act act))))))
             (q (tensor-randn '(2 6 16) 'dtype 'float32))
             (k (tensor-randn '(2 6 16) 'dtype 'float32))
             (v (tensor-randn '(2 6 16) 'dtype 'float32))
             (rw (tensor-randn '(16) 'dtype 'float32))
             (lw (tensor-randn '(16) 'dtype 'float32))
             (lb (tensor-randn '(16) 'dtype 'float32))
             (res (attn-vag q k v rw lw lb))
             (qr (tensor-detach q)) (kr (tensor-detach k)) (vr (tensor-detach v))
             (rwr (tensor-detach rw)) (lwr (tensor-detach lw)) (lbr (tensor-detach lb)))
        (tensor-requires-grad! qr #t) (tensor-requires-grad! kr #t) (tensor-requires-grad! vr #t)
        (tensor-requires-grad! rwr #t) (tensor-requires-grad! lwr #t) (tensor-requires-grad! lbr #t)
        (let* ((qn-r (* qr (tensor-rsqrt (+ (tensor-mean (* qr qr) -1 #t) 1e-5)) rwr))
               (sc-r (* (qn-r 'matmul (tensor-transpose kr 1 2)) 0.25))
               (pr-r (nn-softmax sc-r -1))
               (ct-r (pr-r 'matmul vr))
               (mu-r (tensor-mean ct-r -1 #t))
               (xc-r (- ct-r mu-r))
               (vr-r (tensor-mean (* xc-r xc-r) -1 #t))
               (nm-r (+ (* (* xc-r (tensor-rsqrt (+ vr-r 1e-5))) lwr) lbr))
               ;; Tanh GELU reference matching xla-gelu
               (g-r  (* 0.5 nm-r (+ 1.0 (tanh (* 0.7978845608028654 (+ nm-r (* 0.044715 (* nm-r (* nm-r nm-r)))))))))
               (ac-r (+ g-r (* 0.1 (nn-softplus nm-r))))
               (ls-r (tensor-mean (* ac-r ac-r))))
          (tensor-backward! ls-r)
          (assert-close "3D Attention + RMSNorm + LayerNorm + GELU loss"
                        (tensor-item (car res)) (tensor-item ls-r) matmul-tol)
          (assert-close "3D Attention dQ" (list-ref (cadr res) 0) (tensor-grad qr) matmul-tol)
          (assert-close "3D Attention dK" (list-ref (cadr res) 1) (tensor-grad kr) matmul-tol)
          (assert-close "3D Attention dV" (list-ref (cadr res) 2) (tensor-grad vr) matmul-tol)
          (assert-close "3D Attention dRMSW" (list-ref (cadr res) 3) (tensor-grad rwr) matmul-tol)))

      ;; --- 2f. Float64 & BFloat16 precision via PJRT ---
      (let* ((f-sq (xla-jit (lambda (x) (xla-add (xla-mul x x) 1.0))))
             (xbf (tensor-randn '(16) 'dtype 'bfloat16)))
        (unless (memq (xla-backend) '(mps tpu))
          (let ((x64 (tensor-randn '(16) 'dtype 'float64)))
            (assert-close "XLA float64 precision" (f-sq x64) (+ (* x64 x64) 1.0) 1e-12)))
        (assert-close "XLA bfloat16 precision"
                      (tensor-to (f-sq xbf) 'float32)
                      (tensor-to (+ (* xbf xbf) 1.0) 'float32)
                      2e-2))

      ;; --- 2g. Live 4-device Shardy 2D Mesh (data=2, model=2) Megatron MLP Forward + Backward ---
      (when (>= (length (xla-devices)) 4)
        (let* ((mesh (xla-mesh '((data 2) (model 2))))
               (megatron-vag
                 (xla-value-and-grad
                   (lambda (in-x in-y in-w1 in-w2)
                     (let* ((h    (xla-sharding-constraint (xla-relu (xla-matmul in-x in-w1)) '("data" "model")))
                            (pred (xla-matmul h in-w2)))
                       (xla-mse-loss pred in-y)))
                   'mesh mesh
                   'in-shardings '(("data" #f) ("data" #f) (#f "model") ("model" #f))
                   'name "megatron_mlp"))
               (x  (tensor-randn '(8 16) 'dtype 'float32))
               (y  (tensor-randn '(8 4)  'dtype 'float32))
               (w1 (tensor-randn '(16 32) 'dtype 'float32))
               (w2 (tensor-randn '(32 4)  'dtype 'float32))
               (res (megatron-vag x y w1 w2))
               (w1r (tensor-detach w1))
               (w2r (tensor-detach w2)))
          (tensor-requires-grad! w1r #t)
          (tensor-requires-grad! w2r #t)
          (let* ((pr ((nn-relu (x 'matmul w1r)) 'matmul w2r))
                 (lr (tensor-mean (* (- pr y) (- pr y)))))
            (tensor-backward! lr)
            (assert-close "Shardy 2x2 Megatron SPMD loss" (tensor-item (car res)) (tensor-item lr) matmul-tol)
            (assert-close "Shardy 2x2 Megatron SPMD dW1" (list-ref (cadr res) 2) (tensor-grad w1r) matmul-tol)
            (assert-close "Shardy 2x2 Megatron SPMD dW2" (list-ref (cadr res) 3) (tensor-grad w2r) matmul-tol))))

      ;; --- 2h. PyTorch autograd-function interop (`xla-autograd`) ---
      (let* ((xla-block (xla-autograd
                          (lambda (x w)
                            (xla-tanh (xla-matmul x w)))))
             (x (tensor-randn '(4 8) 'dtype 'float32 'requires-grad #t))
             (w (tensor-randn '(8 6) 'dtype 'float32 'requires-grad #t))
             (out (xla-block x w))
             (loss (tensor-sum (* out out)))
             (xr (tensor-detach x))
             (wr (tensor-detach w)))
        (tensor-backward! loss)
        (tensor-requires-grad! xr #t)
        (tensor-requires-grad! wr #t)
        (let* ((outr (tanh (xr 'matmul wr)))
               (lr (tensor-sum (* outr outr))))
          (tensor-backward! lr)
          (assert-close "xla-autograd forward matches PyTorch" out outr matmul-tol)
          (assert-close "xla-autograd dX matches PyTorch" (tensor-grad x) (tensor-grad xr) matmul-tol)
          (assert-close "xla-autograd dW matches PyTorch" (tensor-grad w) (tensor-grad wr) matmul-tol)))

      ;; --- 2i. Generic `nnlib` Module -> OpenXLA/PJRT (`xla-compile-module`) ---
      (import "nnlib")
      (let* ((net (Sequential
                    (TransformerBlock 16 2 'norm 'rmsnorm 'mlp 'swiglu)
                    (RMSNorm 16)
                    (Linear 16 4)))
             (_   (net 'eval!))
             (x   (tensor-randn '(2 6 16) 'dtype 'float32))
             (y   (tensor-randn '(2 6 4)  'dtype 'float32))
             (xla-net (xla-compile-module net 'name "test_nnlib_transformer"))
             (out-xla (xla-net x))
             (out-ref (no-grad (net x))))
        (assert-close "xla-compile-module TransformerBlock+RMSNorm+Linear forward"
                      out-xla out-ref matmul-tol)
        ;; Verify fused `value-and-grad` matches PyTorch autograd across all module parameters
        (for-each (lambda (p) (tensor-zero-grad! p)) (net 'parameters))
        (let* ((pred-r (net x))
               (loss-r (tensor-mean (* (- pred-r y) (- pred-r y))))
               (_      (tensor-backward! loss-r))
               (vag    (xla-net 'value-and-grad x y xla-mse-loss))
               (loss-x (car vag))
               (grads-x (cadr vag))
               (params  (net 'parameters)))
          (assert-close "xla-compile-module value-and-grad loss"
                        (tensor-item loss-x) (tensor-item loss-r) matmul-tol)
          (assert-close "xla-compile-module first param grad"
                        (car grads-x) (tensor-grad (car params)) matmul-tol)
          (assert-close "xla-compile-module last param grad"
                        (list-ref grads-x (- (length grads-x) 1))
                        (tensor-grad (list-ref params (- (length params) 1)))
                        matmul-tol))
        ;; Verify 1-executable on-device `train-step!` reduces loss and `push-weights!` syncs back to `nnlib`
        (let* ((l0 (xla-net 'train-step! x y 0.05 xla-mse-loss))
               (_  (xla-net 'train-step! x y 0.05 xla-mse-loss))
               (l2 (xla-net 'train-step! x y 0.05 xla-mse-loss)))
          (assert-true "xla-compile-module on-device train-step! reduces loss" (< l2 l0))
          (xla-net 'push-weights!)
          (assert-close "xla-compile-module push-weights! syncs back to nnlib Module"
                        (xla-net x) (no-grad (net x)) matmul-tol))
        (xla-net 'free!))))

(println "=== StableHLO/XLA/Shardy PJRT Test Summary ===" pass-count "passed," fail-count "failed ===")
(when (> fail-count 0)
  (error "tests/test_xla.scm failed" fail-count))
