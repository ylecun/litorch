;; ============================================================================
;; tests/test_autotune.scm — Hardware-Aware Model Auto-Tuner Test Suite
;; ============================================================================

(println "=== Running test_autotune.scm ===")

(import "nnlib")
(import "dl_opt")

;; Use an isolated temp cache directory so tests never pollute build/autotune_cache
(define *test-cache-dir* (format "~a/litorch_test_autotune_cache" (system-temp-dir)))
(autotune-clear-cache! *test-cache-dir*)

;; 1. Hardware introspection returns all expected keys
(define hw (autotune-hw-info))
(assert (dict? hw) "autotune-hw-info returns a dict")
(assert (dict-has? hw 'devices) "hw-info has 'devices")
(assert (dict-has? hw 'threads) "hw-info has 'threads")
(assert (dict-has? hw 'triton)  "hw-info has 'triton")
(assert (dict-has? hw 'ov-devices) "hw-info has 'ov-devices")
(assert (dict-has? hw 'xla) "hw-info has 'xla")

;; 2. Auto-tune a Sequential ConvNet (with Conv2d+BatchNorm2d+Dropout) in 'both mode
(define cnn
  (Sequential
    (Conv2d 3 16 3 1 1) (BatchNorm2d 16) (ReLU) (Dropout 0.1) (MaxPool2d 2)
    (Conv2d 16 32 3 1 1) (BatchNorm2d 32) (ReLU) (AdaptiveAvgPool2d '(1 1))
    (Flatten) (Linear 32 8)))

(define x-cnn (tensor-randn '(8 3 16 16)))
(define y-cnn (tensor-randint 0 8 '(8) 'dtype 'int64))

;; Snapshot original weights before auto-tuning to verify non-destructive tuning
(cnn 'eval!)
(define ref-before (no-grad (((cnn 'forward x-cnn) 'detach) 'clone)))

(define tuned1
  (auto-tune-model cnn x-cnn
                   'mode      'both
                   'loss-fn   (lambda (out) (nn-cross-entropy out (y-cnn 'to (out 'device))))
                   'warmup    1
                   'iters     3
                   'cache?    #t
                   'cache-dir *test-cache-dir*
                   'verbose?  #t))

(assert (not (tuned1 'cache-hit?)) "first auto-tune run is a cache miss")
(assert (is-a? (tuned1 'train-model) AutoTunedTrain) "train-model is AutoTunedTrain")
(assert (is-a? (tuned1 'infer-model) AutoTunedInfer) "infer-model is AutoTunedInfer")
(assert (dict? (tuned1 'train-plan)) "train-plan is populated")
(assert (dict? (tuned1 'infer-plan)) "infer-plan is populated")
(assert (>= (length (tuned1 'train-candidates)) 1) "at least 1 training candidate tested")
(assert (>= (length (tuned1 'infer-candidates)) 1) "at least 1 inference candidate tested")

;; Verify original weights were preserved cleanly during auto-tuning
(define infer-mod (tuned1 'infer-model))
(define out-infer (infer-mod x-cnn))
(assert-equal (out-infer 'shape) '(8 8) "AutoTunedInfer returns exact output shape")
(let ((diff (((abs (- (out-infer 'to 'cpu 'float32) ref-before)) 'max) 'item)))
  (assert (< diff 0.15) (format "AutoTunedInfer matches FP32 reference (max err ~a)" diff)))

;; 3. Verify optimized training step lowers loss and `sync-weights!` refreshes inference wrapper
(define train-mod (tuned1 'train-model))
(define opt (train-mod 'make-optimizer 'type 'adamw 'lr 5e-3))
(define l0 (train-mod 'step! opt x-cnn y-cnn (lambda (out tgt) (nn-cross-entropy out tgt)) 'grad-clip 1.0))
(define l1 l0)
(for (_ 0 5)
  (set! l1 (train-mod 'step! opt x-cnn y-cnn (lambda (out tgt) (nn-cross-entropy out tgt)))))
(assert (and (number? l0) (= l0 l0)) "training step returns finite scalar loss")
(assert (< l1 l0) (format "training steps reduced loss (~a -> ~a)" l0 l1))

;; Refresh inference wrapper from newly trained weights and verify it runs cleanly
(infer-mod 'sync-weights! (train-mod 'model))
(define out-after (infer-mod x-cnn))
(assert-equal (out-after 'shape) '(8 8) "synced AutoTunedInfer returns exact output shape")

;; 4. Verify disk cache hit on second call with identical architecture & input shape
(define tuned2
  (auto-tune-model cnn x-cnn
                   'mode      'both
                   'loss-fn   (lambda (out) (nn-cross-entropy out (y-cnn 'to (out 'device))))
                   'warmup    1
                   'iters     3
                   'cache?    #t
                   'cache-dir *test-cache-dir*
                   'verbose?  #f))
(assert (tuned2 'cache-hit?) "second auto-tune run is an instant disk cache hit")
(assert-equal (dict-ref (tuned2 'train-plan) 'name)
              (dict-ref (tuned1 'train-plan) 'name)
              "cached train plan matches")
(assert-equal (dict-ref (tuned2 'infer-plan) 'name)
              (dict-ref (tuned1 'infer-plan) 'name)
              "cached infer plan matches")

;; 5. Verify GPT / Transformer model (non-OpenVINO module) auto-tunes cleanly in 'both mode
(define mini-gpt (GPT 256 32 2 4 64 'norm 'rmsnorm 'mlp 'swiglu))
(define idx-gpt  (tensor-randint 0 256 '(2 32) 'dtype 'int64))
(define tuned-gpt
  (auto-tune-model mini-gpt idx-gpt
                   'mode      'both
                   'warmup    1
                   'iters     3
                   'cache?    #f
                   'verbose?  #f))
(assert (is-a? (tuned-gpt 'train-model) AutoTunedTrain) "GPT AutoTunedTrain built")
(assert (is-a? (tuned-gpt 'infer-model) AutoTunedInfer) "GPT AutoTunedInfer built")
(assert-equal (((tuned-gpt 'infer-model) idx-gpt) 'shape) '(2 32 256) "GPT AutoTunedInfer output shape")

;; 6. Verify OpenXLA / PJRT candidate plans (`'xla? 'auto | #t | #f`)
(define xla-mlp
  (Sequential
    (Linear 32 64) (GELU) (RMSNorm 64) (Linear 64 8)))
(define x-mlp (tensor-randn '(16 32)))
(define y-mlp (tensor-randn '(16 8)))
(xla-mlp 'eval!)
(define ref-mlp (no-grad (((xla-mlp 'forward x-mlp) 'detach) 'clone)))

;; `'xla? #f` must exclude all XLA candidates
(define tuned-no-xla
  (auto-tune-model xla-mlp x-mlp
                   'mode     'both
                   'xla?     #f
                   'warmup   1
                   'iters    2
                   'cache?   #f
                   'verbose? #f))
(assert (not (any (lambda (c) (eq? (dict-ref c 'backend) 'xla))
                  (tuned-no-xla 'train-candidates)))
        "'xla? #f excludes XLA from train candidates")
(assert (not (any (lambda (c) (eq? (dict-ref c 'backend) 'xla))
                  (tuned-no-xla 'infer-candidates)))
        "'xla? #f excludes XLA from infer candidates")

;; When PJRT / XLA is installed, verify live XLA benchmarking, caching, and wrappers
(when (dict-ref hw 'xla #f)
  (let* ((xla-mlp2 (Sequential (Linear 32 64) (GELU) (RMSNorm 64) (Linear 64 8)))
         (_ev2     (xla-mlp2 'eval!))
         (ref-mlp2 (no-grad (((xla-mlp2 'forward x-mlp) 'detach) 'clone)))
         (tuned-xla
           (auto-tune-model xla-mlp2 x-mlp
                            'mode      'both
                            'targets   y-mlp
                            'xla?      #t
                            'warmup    1
                            'iters     3
                            'cache?    #t
                            'cache-dir *test-cache-dir*
                            'verbose?  #t))
         (xla-tc (filter (lambda (c) (eq? (dict-ref c 'backend) 'xla))
                         (tuned-xla 'train-candidates)))
         (xla-ic (filter (lambda (c) (eq? (dict-ref c 'backend) 'xla))
                         (tuned-xla 'infer-candidates))))
    (assert (pair? xla-tc) "XLA training candidate present when PJRT is available")
    (assert (pair? xla-ic) "XLA inference candidate present when PJRT is available")
    (assert-equal (dict-ref (car xla-tc) 'status) 'ok "XLA train candidate passed accuracy & timing")
    (assert-equal (dict-ref (car xla-ic) 'status) 'ok "XLA infer candidate passed accuracy & timing")
    (assert (< (dict-ref (car xla-ic) 'max-err) 1e-2) "XLA infer max-err < 1e-2")

    ;; Disk cache round-trip preserves XLA backend & xla-backend fields
    (let ((tuned-xla-hit
            (auto-tune-model xla-mlp2 x-mlp
                             'mode      'both
                             'targets   y-mlp
                             'xla?      #t
                             'warmup    1
                             'iters     3
                             'cache?    #t
                             'cache-dir *test-cache-dir*
                             'verbose?  #f)))
      (assert (tuned-xla-hit 'cache-hit?) "XLA auto-tune run hits disk cache on second call"))

    ;; Directly test AutoTunedInfer with XLA plan (host Tensor + persistent PJRT buffer + sync-weights!)
    (let* ((xla-im  (AutoTunedInfer xla-mlp2 (car xla-ic) (x-mlp 'shape)))
           (out-t   (xla-im x-mlp))
           (err-t   (((abs (- (out-t 'to 'cpu 'float32) ref-mlp2)) 'max) 'item))
           (bx      (xla-device-put x-mlp))
           (bout    (xla-im bx))
           (out-b   (xla-device-get bout))
           (err-b   (((abs (- out-b ref-mlp2)) 'max) 'item)))
      (xla-device-free! bx)
      (xla-device-free! bout)
      (assert-equal (xla-im 'backend) 'xla "AutoTunedInfer reports 'xla backend")
      (assert-equal (out-t 'shape) '(16 8) "XLA AutoTunedInfer host output shape")
      (assert (< err-t 1e-3) (format "XLA AutoTunedInfer matches FP32 ref (err=~a)" err-t))
      (assert (< err-b 1e-3) (format "XLA AutoTunedInfer persistent buffer matches ref (err=~a)" err-b)))

    ;; Directly test AutoTunedTrain with XLA plan (both PyTorch AdamW autograd bridge AND fused on-device xla-step!)
    (let* ((xla-tm  (AutoTunedTrain xla-mlp2 (car xla-tc)))
           (opt-x   (xla-tm 'make-optimizer 'type 'adamw 'lr 1e-2))
           (mse-pt  (lambda (o t) (tensor-mean (** (- o t) 2))))
           (l-pt0   (xla-tm 'step! opt-x x-mlp y-mlp mse-pt))
           (l-pt1   l-pt0))
      (assert-equal (xla-tm 'backend) 'xla "AutoTunedTrain reports 'xla backend")
      (for (_ 0 4)
        (set! l-pt1 (xla-tm 'step! opt-x x-mlp y-mlp mse-pt)))
      (assert (< l-pt1 l-pt0) (format "XLA AutoTunedTrain PyTorch-opt steps reduced loss (~a -> ~a)" l-pt0 l-pt1))
      (let* ((l-x0 (xla-tm 'xla-step! x-mlp y-mlp 5e-2))
             (l-x1 l-x0))
        (for (_ 0 4)
          (set! l-x1 (xla-tm 'xla-step! x-mlp y-mlp 5e-2)))
        (assert (< l-x1 l-x0) (format "XLA AutoTunedTrain fused xla-step! reduced loss (~a -> ~a)" l-x0 l-x1))
        (xla-tm 'push-weights!)))))

(autotune-clear-cache! *test-cache-dir*)
(println "PASS: test_autotune.scm")
