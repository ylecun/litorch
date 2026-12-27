;; ============================================================================
;; examples/homoiconic-ai/autotune_model_demo.scm
;; Hardware-Aware Model Auto-Tuner Demo (MLP, ConvNet/ResNet-18 & GPT)
;; ============================================================================
;;
;; Demonstrates `(auto-tune-model ...)` from `packages/dl_opt`:
;;   1. Automatically discovers CPU, GPU (XPU/CUDA/MPS), AOT Triton, and OpenVINO
;;   2. Benchmarks safe training & inference plans with numerical verification
;;   3. Picks the fastest hardware plan per architecture (note how MLP, ResNet-18,
;;      and GPT can each pick DIFFERENT winning backends/precisions!)
;;   4. Caches winning plans in `build/autotune_cache/` for instant startup
;;   5. Demonstrates training with `AutoTunedTrain` and syncing weights to `AutoTunedInfer`
;;
;; Usage:
;;   ./litorch examples/homoiconic-ai/autotune_model_demo.scm

(import "nnlib")
(import "dl_opt")

(println "=== 1. Auto-Tuning a 4-Layer MLP (B=256, D=512 -> 1024 -> 10) ===")
(define mlp
  (Sequential
    (Linear 512 1024) (GELU)
    (Linear 1024 1024) (GELU)
    (Linear 1024 10)))
(define x-mlp (tensor-randn '(256 512)))
(define y-mlp (tensor-randint 0 10 '(256) 'dtype 'int64))

(define tuned-mlp
  (auto-tune-model mlp x-mlp
                   'mode    'both
                   'loss-fn (lambda (out) (nn-cross-entropy out (y-mlp 'to (out 'device))))
                   'warmup  2
                   'iters   6
                   'cache?  #f))

;; Run 3 optimized training steps, then sync trained weights into the inference runner:
(define tm  (tuned-mlp 'train-model))
(define im  (tuned-mlp 'infer-model))
(define opt (tm 'make-optimizer 'type 'adamw 'lr 1e-3))
(for (step 1 4)
  (let ((loss (tm 'step! opt x-mlp y-mlp (lambda (out tgt) (nn-cross-entropy out tgt)))))
    (println (format "  MLP tuned train step ~a: loss = ~a" step (/ (round (* loss 10000.0)) 10000.0)))))
(im 'sync-weights! (tm 'model))
(println (format "  MLP tuned infer output shape: ~a" ((im x-mlp) 'shape)))

(println "\n=== 2. Auto-Tuning a Sequential ConvNet (Conv2d + BatchNorm2d + Dropout) ===")
(define convnet
  (Sequential
    (Conv2d 3 32 3 1 1) (BatchNorm2d 32) (ReLU) (Dropout 0.1) (MaxPool2d 2)
    (Conv2d 32 64 3 1 1) (BatchNorm2d 64) (ReLU) (AdaptiveAvgPool2d '(1 1))
    (Flatten) (Linear 64 10)))
(define x-conv (tensor-randn '(32 3 32 32)))
(define tuned-conv (auto-tune-model convnet x-conv 'mode 'both 'warmup 2 'iters 6 'cache? #f))

(println "\n=== 3. Auto-Tuning a LLaMA-Style GPT (4L/6H/384D, RMSNorm + SwiGLU, V=4096) ===")
(define gpt (GPT 4096 128 4 6 384 'norm 'rmsnorm 'mlp 'swiglu))
(define x-gpt (tensor-randint 0 4096 '(4 128) 'dtype 'int64))
(define tuned-gpt (auto-tune-model gpt x-gpt 'mode 'both 'warmup 2 'iters 5 'cache? #f))

(println "\nDone! Re-run with `'cache? #t` (default) to load winning plans instantly from `build/autotune_cache/`.")
