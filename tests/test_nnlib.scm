;; Automated test suite for `lib/nnlib` standard deep learning module library

(load "lib/nnlib/nnlib.scm")

(println "=== Running test_nnlib.scm ===")
(torch-manual-seed! 123)

;; 1. Core Containers: Sequential, ModuleList, Residual, Identity, Flatten
(let* ((seq (Sequential (Linear 4 8) (ReLU) (Linear 8 2)))
       (x   (tensor-randn '(3 4)))
       (y   (seq x)))
  (assert (equal? (y 'shape) '(3 2)) "Sequential output shape")
  (assert (= (seq 'num-parameters) (+ (* 8 4) 8 (* 2 8) 2)) "Sequential param count")
  (assert (= (seq 'length) 3) "Sequential length")
  (seq 'eval!)
  (assert (not (field (seq 'ref 0) 'training?)) "eval! propagates recursively")
  (seq 'train!)
  (assert (field (seq 'ref 0) 'training?) "train! propagates recursively"))

(let* ((res (Residual (Sequential (Linear 6 6) (GELU) (Linear 6 6))))
       (x   (tensor-randn '(2 6)))
       (y   (res x)))
  (assert (equal? (y 'shape) '(2 6)) "Residual preserves shape"))

(let* ((id (Identity))
       (fl (Flatten 1))
       (x  (tensor-randn '(2 3 4 5))))
  (assert (tensor-equal? (id x) x) "Identity")
  (assert (equal? ((fl x) 'shape) '(2 60)) "Flatten"))

;; 2. Convolutions: Conv1d, Conv2d / Conv2D, Conv3d / Conv3D, ConvTranspose2d
(let* ((c1 (Conv1d 3 8 5 1 2))
       (x1 (tensor-randn '(2 3 16)))
       (y1 (c1 x1)))
  (assert (equal? (y1 'shape) '(2 8 16)) "Conv1d shape")
  ((y1 'sum) 'backward!)
  (assert (not (null? ((field c1 'weight) 'grad))) "Conv1d backward"))

(let* ((c2 (Conv2D 3 6 3 1 1))
       (x2 (tensor-randn '(2 3 12 12)))
       (y2 (c2 x2)))
  (assert (equal? (y2 'shape) '(2 6 12 12)) "Conv2D shape")
  ((y2 'sum) 'backward!)
  (assert (not (null? ((field c2 'weight) 'grad))) "Conv2D backward"))

(let* ((c3 (Conv3D 2 4 3 1 1))
       (x3 (tensor-randn '(2 2 6 8 8)))
       (y3 (c3 x3)))
  (assert (equal? (y3 'shape) '(2 4 6 8 8)) "Conv3D shape")
  ((y3 'sum) 'backward!)
  (assert (not (null? ((field c3 'weight) 'grad))) "Conv3D backward"))

(let* ((ct (ConvTranspose2d 4 2 4 2 1))
       (xt (tensor-randn '(2 4 8 8)))
       (yt (ct xt)))
  (assert (equal? (yt 'shape) '(2 2 16 16)) "ConvTranspose2d 2x upsample shape"))

;; 3. Pooling: 1D, 2D, 3D, AdaptiveAvgPool2d
(assert (equal? (((MaxPool1d 2) (tensor-randn '(2 4 10))) 'shape) '(2 4 5)) "MaxPool1d")
(assert (equal? (((AvgPool1d 2) (tensor-randn '(2 4 10))) 'shape) '(2 4 5)) "AvgPool1d")
(assert (equal? (((MaxPool2d 2) (tensor-randn '(2 4 10 10))) 'shape) '(2 4 5 5)) "MaxPool2d")
(assert (equal? (((AvgPool2d 2) (tensor-randn '(2 4 10 10))) 'shape) '(2 4 5 5)) "AvgPool2d")
(assert (equal? (((AdaptiveAvgPool2d '(1 1)) (tensor-randn '(2 4 7 9))) 'shape) '(2 4 1 1)) "AdaptiveAvgPool2d")
(assert (equal? (((MaxPool3d 2) (tensor-randn '(1 3 6 8 8))) 'shape) '(1 3 3 4 4)) "MaxPool3d")
(assert (equal? (((AvgPool3d 2) (tensor-randn '(1 3 6 8 8))) 'shape) '(1 3 3 4 4)) "AvgPool3d")

;; 4. Activations & Dropout
(let ((x (tensor-randn '(2 5))))
  (for-each (lambda (act)
              (assert (equal? ((act x) 'shape) '(2 5)) "Activation preserves shape"))
            (list (ReLU) (LeakyReLU 0.1) (GELU) (SiLU) (ELU) (Tanh) (Sigmoid)
                  (Softmax -1) (LogSoftmax -1) (Softplus))))

(let* ((dp (Dropout 0.5))
       (x  (tensor-ones '(4 8))))
  (dp 'eval!)
  (assert (tensor-equal? (dp x) x) "Dropout is identity in eval! mode"))

;; 5. Normalization: LayerNorm, RMSNorm, BatchNorm1d/2d, GroupNorm
(assert (equal? (((LayerNorm 16) (tensor-randn '(2 5 16))) 'shape) '(2 5 16)) "LayerNorm")
(assert (equal? (((RMSNorm 16) (tensor-randn '(2 5 16))) 'shape) '(2 5 16)) "RMSNorm")
(let* ((bn2 (BatchNorm2d 8))
       (x   (tensor-randn '(4 8 6 6))))
  (assert (equal? ((bn2 x) 'shape) '(4 8 6 6)) "BatchNorm2d train")
  (bn2 'eval!)
  (assert (equal? ((bn2 x) 'shape) '(4 8 6 6)) "BatchNorm2d eval"))
(assert (equal? (((BatchNorm1d 8) (tensor-randn '(4 8 10))) 'shape) '(4 8 10)) "BatchNorm1d")
(assert (equal? (((GroupNorm 4 8) (tensor-randn '(2 8 6 6))) 'shape) '(2 8 6 6)) "GroupNorm")

;; 6. Attention, MLP, SwiGLUMLP, TransformerBlock, TransformerEncoderBlock
(let* ((mha  (MultiHeadAttention 32 4))
       (csa  (CausalSelfAttention 32 4 'n-layer 2))
       (mlp  (MLP 32))
       (sg   (SwiGLUMLP 32))
       (dec  (TransformerBlock 32 4 'n-layer 2))
       (dec2 (TransformerBlock 32 4 'n-layer 2 'norm 'rmsnorm 'mlp 'swiglu))
       (enc  (TransformerEncoderBlock 32 4))
       (x    (tensor-randn '(2 10 32))))
  (assert (equal? ((mha x) 'shape) '(2 10 32)) "MultiHeadAttention self-attn")
  (assert (equal? ((mha x (tensor-randn '(2 6 32)) (tensor-randn '(2 6 32))) 'shape) '(2 10 32)) "MultiHeadAttention cross-attn")
  (assert (equal? ((csa x) 'shape) '(2 10 32)) "CausalSelfAttention")
  (assert (equal? ((mlp x) 'shape) '(2 10 32)) "MLP")
  (assert (equal? ((sg x) 'shape) '(2 10 32)) "SwiGLUMLP")
  (assert (equal? ((dec x) 'shape) '(2 10 32)) "TransformerBlock (GPT-2)")
  (assert (equal? ((dec2 x) 'shape) '(2 10 32)) "TransformerBlock (RMSNorm+SwiGLU)")
  (assert (equal? ((enc x) 'shape) '(2 10 32)) "TransformerEncoderBlock"))

;; 7. Tokenizers: CharTokenizer & WordTokenizer
(let* ((ct  (CharTokenizer "hello world!"))
       (ids (ct 'encode "hello!")))
  (assert (equal? (ct 'decode ids) "hello!") "CharTokenizer round-trip"))

(let* ((wt  (WordTokenizer "to be or not to be"))
       (ids (wt 'encode "to be unknown")))
  (assert (= (list-ref ids 2) (field wt 'unk-id)) "WordTokenizer maps unknown to <unk>")
  (assert (equal? (wt 'decode (wt 'encode "not to be")) "not to be") "WordTokenizer round-trip"))

;; 8. Standard Models: LeNet5, ResBlock2d, GPT (+ device transfer & weight save/load)
(let* ((ln  (LeNet5))
       (out (ln (tensor-randn '(2 1 28 28)))))
  (assert (= (ln 'num-parameters) 61706) "LeNet5 has 61,706 params")
  (assert (equal? (out 'shape) '(2 10)) "LeNet5 output shape"))

(let* ((rb1 (ResBlock2d 8 8 1))
       (rb2 (ResBlock2d 8 16 2))
       (x   (tensor-randn '(2 8 16 16))))
  (assert (equal? ((rb1 x) 'shape) '(2 8 16 16)) "ResBlock2d identity shortcut")
  (assert (equal? ((rb2 x) 'shape) '(2 16 8 8)) "ResBlock2d stride-2 projection shortcut"))

(let* ((dev  (torch-default-device))
       (gpt  (GPT 20 16 2 2 32 'device dev))
       (idx  (tensor-randint 0 20 '(2 10) 'dtype 'int64 'device dev))
       (tgt  (tensor-randint 0 20 '(2 10) 'dtype 'int64 'device dev))
       (opt  (optim-adamw (gpt 'parameters) 1e-3))
       (sch  (CosineLRScheduler 1e-3 1e-4 5 50)))
  (sch 'step! opt 0)
  (opt 'zero-grad!)
  (let ((loss (gpt 'loss idx tgt)))
    (loss 'backward!)
    (let ((gn (clip-grad-norm! (gpt 'parameters) 1.0)))
      (assert (> gn 0.0) "clip-grad-norm! returns positive gradient norm"))
    (opt 'step!))
  (let ((gen (gpt 'generate '(1 2 3) 5 0.8 10)))
    (assert (= (length gen) 8) "GPT.generate produces prompt + max-new-tokens"))
  ;; Verify save-weights! / load-weights! round-trip
  (let ((wdir "/tmp/litorch_test_nnlib_weights")
        (gpt2 (GPT 20 16 2 2 32 'device dev)))
    (gpt 'save-weights! wdir)
    (gpt2 'load-weights! wdir)
    (gpt 'eval!)
    (gpt2 'eval!)
    (no-grad
      (let* ((a (gpt idx))
             (b (gpt2 idx))
             (diff (((a 'sub b) 'abs) 'max)))
        (assert (< (diff 'item) 1e-6) "save-weights!/load-weights! exact round-trip")))
    (shell-exec "rm -rf /tmp/litorch_test_nnlib_weights")))

;; 9. DataLoader & Generic Trainer (Classification, Regression, and GPT Language Modeling)
(let* ((X (tensor-randn '(50 4)))
       (Y (tensor-randint 0 3 '(50) 'dtype 'int64))
       (dl (DataLoader X Y 'batch-size 16 'shuffle #t)))
  (assert (= (dl 'length) 50) "DataLoader length")
  (assert (= (dl 'num-batches) 4) "DataLoader num-batches")
  (let ((seen 0))
    (dl 'for-each-batch (lambda (bx by) (set! seen (+ seen (bx 'size 0)))))
    (assert (= seen 50) "DataLoader iterates all 50 samples")))

;; 9a. Trainer on Regression (XOR) via fit!
(let* ((xor-x (tensor '((0.0 0.0) (0.0 1.0) (1.0 0.0) (1.0 1.0))))
       (xor-y (tensor '((0.0) (1.0) (1.0) (0.0))))
       (mlp   (Sequential (Linear 2 8) (Tanh) (Linear 8 1) (Sigmoid)))
       (tr    (Trainer mlp
                       'loss-fn nn-mse-loss
                       'optimizer "Adam"
                       'lr 0.05
                       'device 'cpu
                       'log-every #f)))
  (tr 'fit! (DataLoader xor-x xor-y 'batch-size 4 'shuffle #f) 300)
  (assert (< (field tr 'last-train-loss) 0.02) "Trainer fits XOR regression cleanly"))

;; 9b. Trainer on Classification + validation + callbacks + best checkpoint + live hyperparam switches
(let* ((n 96)
       (c0 (tensor-sub (tensor-randn '(48 4)) 2.0))
       (c1 (tensor-add (tensor-randn '(48 4)) 2.0))
       (X  (tensor-cat (list c0 c1) 0))
       (Y  (tensor-cat (list (tensor-zeros '(48) 'dtype 'int64)
                             (tensor-ones  '(48) 'dtype 'int64)) 0))
       (train-dl (DataLoader X Y 'batch-size 24 'shuffle #t))
       (val-dl   (DataLoader X Y 'batch-size 48 'shuffle #f))
       (clf      (Sequential (Linear 4 16) (ReLU) (Linear 16 2)))
       (ckpt-dir "/tmp/litorch_test_trainer_ckpt")
       (ep-calls 0)
       (tr (Trainer clf
                    'loss-fn nn-cross-entropy
                    'metric-fn classification-accuracy
                    'optimizer "AdamW"
                    'lr 0.02
                    'weight-decay 1e-4
                    'device (torch-default-device)
                    'grad-clip 2.0
                    'checkpoint-dir ckpt-dir
                    'log-every #f
                    'on-epoch (lambda (_ stats) (set! ep-calls (+ ep-calls 1))))))
  (tr 'fit! train-dl 6 val-dl)
  (assert (= ep-calls 6) "on-epoch callback invoked 6 times")
  (assert (> (field tr 'best-val-metric) 95.0) "Trainer achieves >95% accuracy on separable data")
  (assert (file-exists? (string-append ckpt-dir "/model.safetensors")) "Trainer auto-saved best safetensors checkpoint")
  ;; Test live hyperparameter & optimizer switches
  (tr 'set-lr! 0.005)
  (tr 'set-weight-decay! 0.001)
  (tr 'set-optimizer! "SGD")
  (tr 'set-momentum! 0.85)
  (let ((st (tr 'train-step! (X 'narrow 0 0 16) (Y 'narrow 0 0 16))))
    (assert (number? (dict-ref st 'loss #f)) "train-step! returns stats dict"))
  ;; Verify history dict & reset!
  (assert (> (length (dict-ref (tr 'history) 'train-loss)) 0) "history tracks train-loss")
  (shell-exec "rm -rf /tmp/litorch_test_trainer_ckpt"))

;; 9c. Trainer on GPT language modeling via fit-steps! + 'model-loss + CosineLRScheduler
(let* ((dev (torch-default-device))
       (gpt (GPT 16 12 2 2 32 'device dev))
       (sch (CosineLRScheduler 5e-3 5e-4 3 12))
       (tr  (Trainer gpt
                     'loss-fn 'model-loss
                     'optimizer "AdamW"
                     'lr 5e-3
                     'device dev
                     'grad-clip 1.0
                     'scheduler sch
                     'log-every #f))
       (fixed-x (tensor-randint 0 16 '(4 12) 'dtype 'int64))
       (fixed-y (tensor-randint 0 16 '(4 12) 'dtype 'int64))
       (h (tr 'fit-steps! (lambda () (list fixed-x fixed-y)) 12)))
  (let ((losses (dict-ref h 'train-loss)))
    (assert (= (length losses) 12) "fit-steps! ran 12 steps")
    (assert (< (list-ref losses 11) (car losses)) "GPT loss decreases under Trainer fit-steps!")))

;; 10. Standard Vision & Sequence Model Zoo:
;;     ResNet18/34/50, ResNeXt50, ConvNeXt/ConvNeXtTiny, ViT/ViTTiny, MobileNetV2, VGG11, UNet, MLPMixer
(let* ((r18 (ResNet18 'num-classes 1000))
       (r50 (ResNet50 'num-classes 1000))
       (rx50 (ResNeXt50 'num-classes 1000))
       (x64 (tensor-randn '(2 3 64 64))))
  ;; Exact torchvision parameter counts for ImageNet 1000-class ResNet-18, ResNet-50, ResNeXt-50 32x4d!
  (assert (= (r18 'num-parameters) 11689512) "ResNet18 exact param count (11,689,512)")
  (assert (= (r50 'num-parameters) 25557032) "ResNet50 exact param count (25,557,032)")
  (assert (= (rx50 'num-parameters) 25028904) "ResNeXt50_32x4d exact param count (25,028,904)")
  (assert (equal? ((r18 x64) 'shape) '(2 1000)) "ResNet18 forward shape")
  (assert (equal? ((r18 'forward-features x64) 'shape) '(2 512)) "ResNet18 forward-features")
  (assert (equal? ((r50 x64) 'shape) '(2 1000)) "ResNet50 forward shape")
  (assert (equal? ((rx50 x64) 'shape) '(2 1000)) "ResNeXt50 forward shape")
  ;; Small-stem CIFAR-style ResNet + backward pass
  (let* ((r18c (ResNet18 'in-ch 3 'num-classes 10 'small-stem #t))
         (xc   (tensor-randn '(2 3 32 32)))
         (yc   (r18c xc)))
    (assert (equal? (yc 'shape) '(2 10)) "ResNet18 small-stem 32x32 shape")
    ((yc 'sum) 'backward!)
    (assert (not (null? ((car (r18c 'parameters)) 'grad))) "ResNet18 backward grad")))

;; ConvNeXt (compact + ConvNeXtTiny param count verification)
(let* ((cnx  (ConvNeXt 'in-ch 3 'num-classes 10 'depths '(1 1 2 1) 'dims '(16 32 64 128) 'stem-stride 2))
       (x    (tensor-randn '(2 3 32 32)))
       (y    (cnx x))
       (feat (cnx 'forward-features x)))
  (assert (equal? (y 'shape) '(2 10)) "ConvNeXt forward shape")
  (assert (equal? (feat 'shape) '(2 128)) "ConvNeXt forward-features")
  ((y 'sum) 'backward!)
  (assert (not (null? ((car (cnx 'parameters)) 'grad))) "ConvNeXt backward grad"))

(let* ((cnxt (ConvNeXtTiny 'num-classes 1000))
       (np   (cnxt 'num-parameters)))
  (assert (and (> np 28000000) (< np 29000000)) "ConvNeXtTiny ~28.6M params"))

;; Vision Transformer (ViT — cls & mean pooling + ViTTiny)
(let* ((vit   (ViT 'img-size 32 'patch-size 8 'in-ch 3 'num-classes 10
                   'embed-dim 64 'depth 2 'num-heads 4))
       (vit-m (ViT 'img-size 32 'patch-size 8 'in-ch 3 'num-classes 10
                   'embed-dim 64 'depth 2 'num-heads 4 'pool 'mean))
       (x     (tensor-randn '(2 3 32 32)))
       (y     (vit x)))
  (assert (equal? (y 'shape) '(2 10)) "ViT cls forward shape")
  (assert (equal? ((vit 'forward-tokens x) 'shape) '(2 17 64)) "ViT tokens [B, 16+1, 64]")
  (assert (equal? ((vit-m x) 'shape) '(2 10)) "ViT mean-pool forward shape")
  ((y 'sum) 'backward!)
  (assert (not (null? ((field vit 'cls-token) 'grad))) "ViT cls-token receives gradient")
  (assert (not (null? ((field vit 'pos-embed) 'grad))) "ViT pos-embed receives gradient"))

(let* ((vt (ViTTiny 'img-size 224 'patch-size 16 'num-classes 1000))
       (np (vt 'num-parameters)))
  (assert (and (> np 5500000) (< np 6000000)) "ViTTiny ~5.7M params"))

;; MobileNetV2, VGG11, UNet, MLPMixer
(let* ((mn (MobileNetV2 'in-ch 3 'num-classes 10 'width-mult 0.5))
       (x  (tensor-randn '(2 3 64 64)))
       (y  (mn x)))
  (assert (equal? (y 'shape) '(2 10)) "MobileNetV2 forward shape")
  ((y 'sum) 'backward!)
  (assert (not (null? ((car (mn 'parameters)) 'grad))) "MobileNetV2 backward grad"))

(let* ((vgg (VGG11 'in-ch 3 'num-classes 10 'hidden 128))
       (y   (vgg (tensor-randn '(2 3 32 32)))))
  (assert (equal? (y 'shape) '(2 10)) "VGG11 forward shape"))

(let* ((unet (UNet 'in-ch 3 'out-ch 2 'channels '(8 16 32)))
       (x    (tensor-randn '(2 3 32 32)))
       (y    (unet x)))
  (assert (equal? (y 'shape) '(2 2 32 32)) "UNet preserves spatial HxW with out-ch")
  ((y 'sum) 'backward!)
  (assert (not (null? ((car (unet 'parameters)) 'grad))) "UNet backward grad"))

(let* ((mx (MLPMixer 'img-size 32 'patch-size 8 'in-ch 3 'num-classes 10
                     'embed-dim 48 'depth 2))
       (x  (tensor-randn '(2 3 32 32)))
       (y  (mx x)))
  (assert (equal? (y 'shape) '(2 10)) "MLPMixer forward shape")
  ((y 'sum) 'backward!)
  (assert (not (null? ((car (mx 'parameters)) 'grad))) "MLPMixer backward grad"))

;; 11. Automatic Module Parameter, Buffer, and Submodule Discovery (Zero Boilerplate!)
(define-class %AutoTestBlock (Module)
  (fields scale tied-scale buf extra-params child-list child-vec last-act self-ref)
  (constructor ()
    (let ((s (tensor-ones '(4) 'requires-grad #t)))
      (setq scale        s
            tied-scale   s                                              ; tied weight (must deduplicate!)
            buf          (tensor-zeros '(4))                            ; non-grad buffer (excluded from params)
            extra-params (list (tensor-ones '(2) 'requires-grad #t))    ; list of leaf params
            child-list   (list (Linear 4 4) (Linear 4 4))               ; list of submodules
            child-vec    (vector (Linear 4 2))                          ; vector of submodules
            last-act     #f
            self-ref     self)))                                        ; cyclic self-reference (must not loop!)
  (method (forward x)
    (let* ((h1 ((car child-list) x))
           (h2 ((cadr child-list) h1))
           (h3 ((vector-ref child-vec 0) (* h2 scale))))
      (setq last-act h3) ; non-leaf tensor with requires-grad=#t (must NOT be counted as own-parameter!)
      h3)))

(let* ((m  (%AutoTestBlock))
       (x  (tensor-randn '(3 4)))
       (y  (m x))
       ;; Expected params: scale(4) + extra-params(2) + 2*Linear(4,4)(2*20=40) + Linear(4,2)(10) = 56
       (expected-np (+ 4 2 (* 2 (+ (* 4 4) 4)) (+ (* 2 4) 2))))
  (assert (equal? (y 'shape) '(3 2)) "AutoTestBlock forward shape")
  (assert (not ((field m 'last-act) 'is-leaf?)) "cached activation is non-leaf")
  (assert (= (length (m 'own-parameters)) 2) "auto own-parameters deduplicates tied weight and ignores buffers & non-leaf acts")
  (assert (= (length (m 'submodules)) 3) "auto submodules discovers list/vector child Modules and ignores self-cycle")
  (assert (= (m 'num-parameters) expected-np) "auto parameters counts exact unique parameter count")
  (m 'eval!)
  (assert (not (field (car (field m 'child-list)) 'training?)) "eval! propagates through auto-discovered submodules")
  (assert (not (field (vector-ref (field m 'child-vec) 0) 'training?)) "eval! propagates through vector submodules")
  (m 'train!)
  (assert (field (vector-ref (field m 'child-vec) 0) 'training?) "train! propagates through auto-discovered submodules")
  ;; Verify to! preserves weight tying and moves buffers without manual overrides
  (m 'to! 'cpu)
  (assert (eq? (field m 'scale) (field m 'tied-scale)) "auto move-own-parameters! preserves weight tying")
  (assert ((field m 'scale) 'is-leaf?) "moved parameter remains a leaf tensor")
  (assert (not ((field m 'buf) 'requires-grad?)) "auto move-buffers! keeps buffer non-grad"))

;; 12. Automatic Triton GPU Kernel Dispatch in `nnlib` (`RMSNorm` & `SwiGLUMLP`)
(when (nn-triton-active?)
  (let* ((dev (torch-default-device))
         (rn  (RMSNorm 128 'device dev))
         (x   (tensor-randn '(4 16 128) 'dtype 'float32 'device dev 'requires-grad #t))
         (w   (tensor-randn '(4 16 128) 'dtype 'float32 'device dev))
         ;; Run with Triton enabled
         (y-tri (rn x)))
    ((tensor-sum (* y-tri w)) 'backward!)
    (let* ((gx-tri ((x 'grad) 'clone))
           (gw-tri (((field rn 'weight) 'grad) 'clone))
           ;; Run with Triton disabled (eager PyTorch reference)
           (_      (nn-enable-triton! #f))
           (xr     (tensor-requires-grad! (x 'detach) #t))
           (_      (rn 'zero-grad!))
           (y-ref  (rn xr)))
      ((tensor-sum (* y-ref w)) 'backward!)
      (nn-enable-triton! 'auto)
      (assert (< (((tensor-abs (- y-tri y-ref)) 'max) 'item) 1e-5)
              "nnlib RMSNorm auto-Triton forward matches eager PyTorch")
      (assert (< (((tensor-abs (- gx-tri (xr 'grad))) 'max) 'item) 1e-4)
              "nnlib RMSNorm auto-Triton d/dx matches eager PyTorch")
      (assert (< (((tensor-abs (- gw-tri ((field rn 'weight) 'grad))) 'max) 'item) 1e-3)
              "nnlib RMSNorm auto-Triton d/dw matches eager PyTorch")))
  ;; Verify SwiGLUMLP forward+backward under auto-Triton vs eager
  (let* ((dev  (torch-default-device))
         (mlp  (SwiGLUMLP 64 'hidden-dim 128 'device dev))
         (x    (tensor-randn '(4 8 64) 'dtype 'float32 'device dev 'requires-grad #t))
         (w    (tensor-randn '(4 8 64) 'dtype 'float32 'device dev))
         (y-tr (mlp x)))
    ((tensor-sum (* y-tr w)) 'backward!)
    (let* ((gx-tr ((x 'grad) 'clone))
           (_     (nn-enable-triton! #f))
           (xr    (tensor-requires-grad! (x 'detach) #t))
           (_     (mlp 'zero-grad!))
           (y-rf  (mlp xr)))
      ((tensor-sum (* y-rf w)) 'backward!)
      (nn-enable-triton! 'auto)
      (assert (< (((tensor-abs (- y-tr y-rf)) 'max) 'item) 1e-4)
              "nnlib SwiGLUMLP auto-Triton forward matches eager PyTorch")
      (assert (< (((tensor-abs (- gx-tr (xr 'grad))) 'max) 'item) 1e-4)
              "nnlib SwiGLUMLP auto-Triton d/dx matches eager PyTorch"))))

;; 13. Safetensors Writer, Module state-dict (incl. BatchNorm buffers), Unified DataLoader, AMP & Grad-Accum
(let* ((st-path "/tmp/litorch_test_st_ckpt.safetensors")
       (t1 (tensor-randn '(8 4) 'dtype 'float32))
       (t2 (tensor-randn '(4)   'dtype 'bfloat16))
       (t3 (tensor-arange 0 6))
       (sd (make-dict "w" t1 "b" t2 "idx" t3))
       (md (make-dict "author" "litorch" "step" "42")))
  (assert (= (safetensors-save st-path sd md) 3) "safetensors-save wrote 3 tensors")
  (let* ((loaded (safetensors-load st-path))
         (lmeta  (safetensors-metadata st-path)))
    (assert (< (((tensor-abs (- (dict-ref loaded "w") t1)) 'max) 'item) 1e-7) "safetensors round-trip fp32")
    (assert (< (((tensor-abs (- ((dict-ref loaded "b") 'to 'float32) (t2 'to 'float32))) 'max) 'item) 1e-6) "safetensors round-trip bf16")
    (assert (equal? ((dict-ref loaded "idx") '->list) '(0 1 2 3 4 5)) "safetensors round-trip int64")
    (assert (string=? (dict-ref lmeta "author") "litorch") "safetensors metadata author round-trip")
    (assert (string=? (dict-ref lmeta "step") "42") "safetensors metadata step round-trip"))
  ;; Verify overwriting the same path invalidates header cache cleanly
  (let ((t1b (tensor-ones '(3 3) 'dtype 'float32)))
    (safetensors-save st-path (make-dict "w" t1b))
    (assert (equal? ((dict-ref (safetensors-load st-path) "w") 'shape) '(3 3))
            "safetensors overwrite invalidates cached header"))
  (remove-path! st-path))

;; Module.state-dict + single-file .safetensors preserves BatchNorm2d running-mean & running-var!
(let* ((bn-path "/tmp/litorch_test_bn_state.safetensors")
       (m1 (Sequential (Conv2d 3 4 3 1 1) (BatchNorm2d 4) (ReLU)))
       (m2 (Sequential (Conv2d 3 4 3 1 1) (BatchNorm2d 4) (ReLU)))
       (x  (tensor-randn '(4 3 8 8))))
  (m1 'train!)
  (for* (_i 0 3) (m1 (tensor-randn '(4 3 8 8))))
  (m1 'eval!)
  (m2 'eval!)
  (m1 'save-weights! bn-path)
  (m2 'load-weights! bn-path)
  (assert (< (((tensor-abs (- (no-grad (m1 x)) (no-grad (m2 x)))) 'max) 'item) 1e-6)
          "single-file .safetensors save-weights!/load-weights! preserves Conv2d + BatchNorm2d buffers")
  (remove-path! bn-path))

;; Unified DataLoader with 'num-workers > 0 (C++ PrefetchDataLoader) + Trainer AMP + Grad-Accum + Single-File Checkpoint
(let* ((dev   (torch-default-device))
       (N     96)
       (X     (tensor-randn (list N 8)))
       (Y     (tensor-to (tensor-randint 0 3 (list N)) 'int64))
       (dl    (DataLoader X Y 'batch-size 16 'shuffle #t 'num-workers 2 'prefetch 4 'device dev))
       (ckpt  "/tmp/litorch_test_trainer_single.safetensors"))
  (assert (dl 'native?) "nn.DataLoader with 'num-workers 2 upgrades transparently to C++ PrefetchDataLoader")
  (assert (= (dl 'num-batches) 6) "native DataLoader reports 6 batches")
  (let* ((net (Sequential (Linear 8 16) (ReLU) (Linear 16 3)))
         (tr  (Trainer net
                       'loss-fn nn-cross-entropy
                       'metric-fn classification-accuracy
                       'optimizer "AdamW"
                       'lr 0.01
                       'weight-decay 0.002
                       'device dev
                       'amp 'bfloat16
                       'grad-accum 2
                       'log-every #f)))
    ;; Verify grad-accum micro-stepping semantics
    (let* ((b1 (dl 'next-batch!))
           (b2 (dl 'next-batch!))
           (s1 (tr 'train-step! (car b1) (cadr b1)))
           (s2 (tr 'train-step! (car b2) (cadr b2))))
      (assert (not (dict-ref s1 'optimizer-stepped?)) "grad-accum=2: micro-step 1 does not step optimizer")
      (assert (dict-ref s2 'optimizer-stepped?) "grad-accum=2: micro-step 2 steps optimizer"))
    ;; Run 2 epochs with AMP + grad-accum + PrefetchDataLoader
    (tr 'fit! dl 2)
    (assert (= (field tr 'epoch) 2) "Trainer fit! with AMP + grad-accum + native DataLoader completed 2 epochs")
    ;; Save single-file .safetensors checkpoint and restore into a fresh Trainer
    (tr 'save-checkpoint! ckpt)
    (let* ((net2 (Sequential (Linear 8 16) (ReLU) (Linear 16 3)))
           (tr2  (Trainer net2 'device dev 'lr 0.99 'log-every #f)))
      (tr2 'load-checkpoint! ckpt)
      (assert (= (field tr2 'epoch) (field tr 'epoch)) "Trainer load-checkpoint! restores epoch")
      (assert (= (field tr2 'step)  (field tr 'step))  "Trainer load-checkpoint! restores step")
      (assert (< (abs (- (field tr2 'lr) (field tr 'lr))) 1e-7) "Trainer load-checkpoint! restores lr")
      (let ((probe (tensor-randn '(4 8) 'device dev)))
        (assert (< (((tensor-abs (- (no-grad (net probe)) (no-grad (net2 probe)))) 'max) 'item) 1e-6)
                "Trainer load-checkpoint! restores exact model weights")))
    (dl 'close!)
    (remove-path! ckpt)))

;; Direct (with-autocast ...) macro check
(let* ((dev (torch-default-device))
       (a   (tensor-randn '(8 8) 'device dev))
       (b   (tensor-randn '(8 8) 'device dev))
       (c   (with-autocast dev 'bfloat16 (tensor-matmul a b))))
  (assert (eq? (c 'dtype) 'bfloat16) "with-autocast macro executes matmul in bfloat16"))

(println "PASS: test_nnlib.scm")
