;; lib/nnlib/norm.scm — Normalization Layers
;;
;; Provides: LayerNorm, RMSNorm, BatchNorm1d, BatchNorm2d, GroupNorm

(define-class LayerNorm (Module)
  "Layer Normalization over trailing dimensions `normalized-shape` (int or list of ints).
Usage: (LayerNorm dim ['eps 1e-5] ['device 'cpu])"
  (fields normalized-shape single-dim (eps 1e-5) weight bias)
  (constructor (shape . opts)
    (let* ((cfg (%nn-parse-opts opts '((eps . 1e-5) (device . cpu))))
           (ns  (if (pair? shape) shape (list shape))))
      (setq normalized-shape ns
            single-dim (if (null? (cdr ns)) (car ns) #f)
            eps    (dict-ref cfg 'eps 1e-5)
            device (dict-ref cfg 'device 'cpu))
      (self 'reset-parameters!)))
  (method (reset-parameters!)
    (setq weight (tensor-ones normalized-shape 'device device 'requires-grad #t)
          bias   (tensor-zeros normalized-shape 'device device 'requires-grad #t))
    self)
  (method (move-own-parameters! dev)
    (setq weight (%nn-leaf-tensor weight dev)
          bias   (%nn-leaf-tensor bias dev))
    self)
  (method (own-parameters) (list weight bias))
  (method (forward x)
    (if (and *nn-use-triton* single-dim (<= single-dim 8192) (%nn-gpu-tensor? x) (%nn-ensure-triton!))
        (%nn-triton-layernorm-fn x weight bias eps)
        (nn-layer-norm x normalized-shape weight bias eps)))
  (method (forward-add x residual)
    "Fused `h = x + residual; out = LayerNorm(h)` returning `(list out h)` in a single GPU pass."
    (if (and *nn-use-triton* single-dim (<= single-dim 8192) (%nn-gpu-tensor? x) (%nn-ensure-triton!))
        (%nn-triton-fused-add-layernorm-fn x residual weight bias eps)
        (let ((h (x 'add residual)))
          (list (nn-layer-norm h normalized-shape weight bias eps) h)))))

(define-class RMSNorm (Module)
  "Root Mean Square Layer Normalization (used in LLaMA / Gemma / Qwen).
Normalizes along the last dimension without mean centering: `x * rsqrt(mean(x^2) + eps) * weight`.
Usage: (RMSNorm dim ['eps 1e-6] ['device 'cpu])"
  (fields dim (eps 1e-6) weight)
  (constructor (d . opts)
    (let ((cfg (%nn-parse-opts opts '((eps . 1e-6) (device . cpu)))))
      (setq dim    d
            eps    (dict-ref cfg 'eps 1e-6)
            device (dict-ref cfg 'device 'cpu))
      (self 'reset-parameters!)))
  (method (reset-parameters!)
    (setq weight (tensor-ones (list dim) 'device device 'requires-grad #t))
    self)
  (method (move-own-parameters! dev)
    (setq weight (%nn-leaf-tensor weight dev))
    self)
  (method (own-parameters) (list weight))
  (method (forward x)
    (if (and *nn-use-triton* (%nn-gpu-tensor? x) (<= dim 8192) (%nn-ensure-triton!))
        (%nn-triton-rmsnorm-fn x weight eps)
        (let* ((ms  ((x 'pow 2.0) 'mean -1 #t))
               (inv ((ms 'add eps) 'rsqrt)))
          ((x 'mul inv) 'mul weight))))
  (method (forward-add x residual)
    "Fused `h = x + residual; out = RMSNorm(h)` returning `(list out h)` in a single GPU pass."
    (if (and *nn-use-triton* (%nn-gpu-tensor? x) (<= dim 8192) (%nn-ensure-triton!))
        (%nn-triton-fused-add-rmsnorm-fn x residual weight eps)
        (let* ((h   (x 'add residual))
               (ms  ((h 'pow 2.0) 'mean -1 #t))
               (inv ((ms 'add eps) 'rsqrt)))
          (list ((h 'mul inv) 'mul weight) h)))))

(define-class BatchNorm2d (Module)
  "2D Batch Normalization over [B, C, H, W] inputs with running statistics and affine parameters.
Automatically tracks running mean/variance in `train!` mode and uses them in `eval!` mode.
Usage: (BatchNorm2d num-features ['momentum 0.1] ['eps 1e-5] ['device 'cpu])"
  (fields num-features (momentum 0.1) (eps 1e-5)
          weight bias running-mean running-var)
  (constructor (nf . opts)
    (let ((cfg (%nn-parse-opts opts '((momentum . 0.1) (eps . 1e-5) (device . cpu)))))
      (setq num-features nf
            momentum (dict-ref cfg 'momentum 0.1)
            eps      (dict-ref cfg 'eps 1e-5)
            device   (dict-ref cfg 'device 'cpu))
      (self 'reset-parameters!)))
  (method (reset-parameters!)
    (setq weight       (tensor-ones  (list num-features) 'device device 'requires-grad #t)
          bias         (tensor-zeros (list num-features) 'device device 'requires-grad #t)
          running-mean (tensor-zeros (list num-features) 'device device)
          running-var  (tensor-ones  (list num-features) 'device device))
    self)
  (method (move-own-parameters! dev)
    (setq weight (%nn-leaf-tensor weight dev)
          bias   (%nn-leaf-tensor bias dev))
    self)
  (method (move-buffers! dev)
    (setq running-mean (running-mean 'to dev)
          running-var  (running-var 'to dev))
    self)
  (method (own-parameters) (list weight bias))
  (method (forward x)
    (nn-batch-norm x running-mean running-var weight bias training? momentum eps)))

(define-class BatchNorm1d (BatchNorm2d)
  "1D Batch Normalization over [B, C] or [B, C, L] inputs (shares implementation with BatchNorm2d).")

(define-class GroupNorm (Module)
  "Group Normalization over channel dimension (batch-size independent, great for U-Nets/diffusion).
Usage: (GroupNorm num-groups num-channels ['eps 1e-5] ['device 'cpu])"
  (fields num-groups num-channels (eps 1e-5) weight bias)
  (constructor (ng nc . opts)
    (assert (= (modulo nc ng) 0) "GroupNorm: num-channels must be divisible by num-groups")
    (let ((cfg (%nn-parse-opts opts '((eps . 1e-5) (device . cpu)))))
      (setq num-groups ng
            num-channels nc
            eps    (dict-ref cfg 'eps 1e-5)
            device (dict-ref cfg 'device 'cpu))
      (self 'reset-parameters!)))
  (method (reset-parameters!)
    (setq weight (tensor-ones  (list num-channels) 'device device 'requires-grad #t)
          bias   (tensor-zeros (list num-channels) 'device device 'requires-grad #t))
    self)
  (method (move-own-parameters! dev)
    (setq weight (%nn-leaf-tensor weight dev)
          bias   (%nn-leaf-tensor bias dev))
    self)
  (method (own-parameters) (list weight bias))
  (method (forward x)
    (nn-group-norm x num-groups weight bias eps)))
