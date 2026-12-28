;; lib/nnlib/models.scm — Standard Deep Learning Architectures
;;
;; Provides:
;;   - LeNet-5        : LeNet5
;;   - ResNet/ResNeXt : ResBlock2d, Bottleneck2d, ResNet, ResNet18, ResNet34, ResNet50, ResNet101,
;;                      ResNeXt, ResNeXt50 (ResNeXt50_32x4d), ResNeXt101 (ResNeXt101_32x8d)
;;   - ConvNeXt       : LayerNorm2d, ConvNeXtBlock, ConvNeXt, ConvNeXtTiny, ConvNeXtSmall, ConvNeXtBase
;;   - Vision Transf. : ViT, ViTTiny, ViTSmall, ViTBase
;;   - MobileNetV2    : InvertedResidual, MobileNetV2
;;   - VGG            : VGG, VGG11, VGG16
;;   - U-Net          : UNetDoubleConv, UNet
;;   - MLP-Mixer      : MixerBlock, MLPMixer
;;   - Language Model : GPT (aliased as GPT2)

;; ============================================================================
;; LeNet-5 Convolutional Neural Network (LeCun et al., 1998)
;; ============================================================================

(define-class LeNet5 (Module)
  "Classic LeNet-5 Convolutional Network (LeCun et al., 1998) adapted for 28x28 images (61,706 params).
Architecture:
  C1: Conv2d(in-ch -> 6, 5x5, pad=2) -> 28x28x6
  S2: Pool2d(2x2)                    -> 14x14x6
  C3: Conv2d(6 -> 16, 5x5)           -> 10x10x16
  S4: Pool2d(2x2)                    -> 5x5x16 = 400
  F5: Linear(400 -> 120)
  F6: Linear(120 -> 84)
  Out: Linear(84 -> num-classes)
Supports live activation ('relu/'tanh/'gelu), pooling ('max/'avg), dropout, device (`to!`),
and direct OpenVINO graph export (`export-openvino`) when `lib/openvino.scm` is loaded.
Usage: (LeNet5 ['in-ch 1] ['num-classes 10] ['activation 'relu] ['pooling 'max] ['dropout 0.0] ['device 'cpu])"
  (fields c1 c3 f5 f6 out
          (activation 'relu)
          (pooling 'max)
          (dropout-p 0.0))
  (constructor opts
    (let* ((cfg  (%nn-parse-opts opts '((in-ch . 1) (num-classes . 10) (activation . relu)
                                        (pooling . max) (dropout . 0.0) (device . cpu))))
           (ic   (dict-ref cfg 'in-ch 1))
           (nc   (dict-ref cfg 'num-classes 10))
           (dev  (dict-ref cfg 'device 'cpu)))
      (setq device     dev
            activation (dict-ref cfg 'activation 'relu)
            pooling    (dict-ref cfg 'pooling 'max)
            dropout-p  (dict-ref cfg 'dropout 0.0)
            c1  (Conv2d ic 6 5 1 2 'device dev)
            c3  (Conv2d 6 16 5 1 0 'device dev)
            f5  (Linear 400 120 'device dev)
            f6  (Linear 120 84 'device dev)
            out (Linear 84 nc 'device dev))))
  (method (submodules)
    (list c1 c3 f5 f6 out))
  (method (reset!)
    "Alias for `reset-parameters!` — re-initialize all LeNet-5 layers."
    (self 'reset-parameters!))
  (method (set-activation! act)
    "Set nonlinearity symbol: 'relu, 'tanh, or 'gelu."
    (setq activation act) self)
  (method (set-pooling! p)
    "Set subsampling mode: 'max (MaxPool2d) or 'avg (classic LeNet AvgPool2d)."
    (setq pooling p) self)
  (method (set-dropout! p)
    "Set dropout probability in [0.0, 0.9] applied on F5 and F6 during training."
    (setq dropout-p p) self)
  (method (apply-act x)
    (cond ((eq? activation 'tanh) (nn-tanh x))
          ((eq? activation 'gelu) (nn-gelu x))
          (else                   (nn-relu x))))
  (method (apply-pool x)
    (if (eq? pooling 'avg)
        (nn-avg-pool2d x 2 2)
        (nn-max-pool2d x 2 2)))
  (method (forward x)
    (let* ((h1   (self 'apply-pool (self 'apply-act (c1 x))))
           (h2   (self 'apply-pool (self 'apply-act (c3 h1))))
           (flat (h2 'flatten 1))
           (h3   (self 'apply-act (f5 flat)))
           (h3d  (if (and training? (> dropout-p 0.0)) (nn-dropout h3 dropout-p #t) h3))
           (h4   (self 'apply-act (f6 h3d)))
           (h4d  (if (and training? (> dropout-p 0.0)) (nn-dropout h4 dropout-p #t) h4)))
      (out h4d)))
  (method (export-openvino batch-size)
    "Build an OpenVINO `ov::Model` graph directly from current trained LeNet-5 weights (static batch-size)."
    (let* ((ov-act (lambda (n)
                     (cond ((eq? activation 'tanh) (ov-tanh n))
                           ((eq? activation 'gelu) (ov-gelu n))
                           (else                   (ov-relu n)))))
           (ov-pool (lambda (n)
                      (if (eq? pooling 'avg)
                          (ov-avg-pool2d n 2 2)
                          (ov-max-pool2d n 2 2))))
           (x  (ov-param (list batch-size (field c1 'in-ch) 28 28) 'float32 "input"))
           (h1 (ov-pool (ov-act (ov-conv2d x (field c1 'weight) (field c1 'bias) 1 2))))
           (h2 (ov-pool (ov-act (ov-conv2d h1 (field c3 'weight) (field c3 'bias) 1 0))))
           (fl (ov-flatten h2 1))
           (h3 (ov-act (ov-linear fl (field f5 'weight) (field f5 'bias))))
           (h4 (ov-act (ov-linear h3 (field f6 'weight) (field f6 'bias))))
           (y  (ov-linear h4 (field out 'weight) (field out 'bias))))
      (ov-build-model x y "lenet5"))))

;; ============================================================================
;; ResNet & ResNeXt Family (He et al., 2016; Xie et al., 2017)
;; ============================================================================

(define-class ResBlock2d (Module)
  "ResNet-style 2D basic residual block (expansion = 1):
  Conv2d(3x3, stride) -> BatchNorm2d -> ReLU -> Conv2d(3x3) -> BatchNorm2d + skip -> ReLU.
Automatically adds a 1x1 Conv2d + BatchNorm2d projection shortcut when channels or stride differ.
Usage: (ResBlock2d in-ch out-ch [stride=1] ['device 'cpu])"
  (fields conv1 bn1 conv2 bn2 shortcut)
  (constructor (ic oc . rest)
    (let ((st 1) (opts rest))
      (when (and (pair? opts) (not (symbol? (car opts))))
        (set! st (car opts))
        (set! opts (cdr opts)))
      (let* ((cfg (%nn-parse-opts opts '((device . cpu))))
             (dev (dict-ref cfg 'device 'cpu)))
        (setq device dev
              conv1 (Conv2d ic oc 3 st 1 'bias #f 'device dev)
              bn1   (BatchNorm2d oc 'device dev)
              conv2 (Conv2d oc oc 3 1 1 'bias #f 'device dev)
              bn2   (BatchNorm2d oc 'device dev)
              shortcut (if (or (not (= ic oc)) (not (= st 1)))
                           (Sequential (Conv2d ic oc 1 st 0 'bias #f 'device dev)
                                       (BatchNorm2d oc 'device dev))
                           (Identity))))))
  (method (submodules)
    (list conv1 bn1 conv2 bn2 shortcut))
  (method (forward x)
    (let* ((h  (nn-relu (bn1 (conv1 x))))
           (h2 (bn2 (conv2 h)))
           (s  (shortcut x)))
      (nn-relu (h2 'add s)))))

(define-class Bottleneck2d (Module)
  "ResNet / ResNeXt 2D Bottleneck residual block (expansion = 4):
  Conv2d(1x1) -> BN -> ReLU -> Conv2d(3x3, stride, groups) -> BN -> ReLU -> Conv2d(1x1) -> BN + skip -> ReLU.
Inner width = int(planes * (base-width / 64)) * groups; output channels = planes * 4.
Usage: (Bottleneck2d in-ch planes [stride=1] ['groups 1] ['base-width 64] ['device 'cpu])"
  (fields conv1 bn1 conv2 bn2 conv3 bn3 shortcut)
  (constructor (ic planes . rest)
    (let ((st 1) (opts rest))
      (when (and (pair? opts) (not (symbol? (car opts))))
        (set! st (car opts))
        (set! opts (cdr opts)))
      (let* ((cfg    (%nn-parse-opts opts '((groups . 1) (base-width . 64) (device . cpu))))
             (groups (dict-ref cfg 'groups 1))
             (bw     (dict-ref cfg 'base-width 64))
             (dev    (dict-ref cfg 'device 'cpu))
             (width  (* (inexact->exact (floor (* planes (/ bw 64.0)))) groups))
             (out-ch (* planes 4)))
        (setq device dev
              conv1 (Conv2d ic width 1 1 0 'bias #f 'device dev)
              bn1   (BatchNorm2d width 'device dev)
              conv2 (Conv2d width width 3 st 1 'groups groups 'bias #f 'device dev)
              bn2   (BatchNorm2d width 'device dev)
              conv3 (Conv2d width out-ch 1 1 0 'bias #f 'device dev)
              bn3   (BatchNorm2d out-ch 'device dev)
              shortcut (if (or (not (= ic out-ch)) (not (= st 1)))
                           (Sequential (Conv2d ic out-ch 1 st 0 'bias #f 'device dev)
                                       (BatchNorm2d out-ch 'device dev))
                           (Identity))))))
  (method (submodules)
    (list conv1 bn1 conv2 bn2 conv3 bn3 shortcut))
  (method (forward x)
    (let* ((h1 (nn-relu (bn1 (conv1 x))))
           (h2 (nn-relu (bn2 (conv2 h1))))
           (h3 (bn3 (conv3 h2)))
           (s  (shortcut x)))
      (nn-relu (h3 'add s)))))

(define (%resnet-make-stage block-kind in-ch planes num-blocks stride groups base-width dev)
  (let* ((exp    (if (eq? block-kind 'bottleneck) 4 1))
         (out-ch (* planes exp))
         (mk-blk (lambda (ic st)
                   (if (eq? block-kind 'bottleneck)
                       (Bottleneck2d ic planes st 'groups groups 'base-width base-width 'device dev)
                       (ResBlock2d ic planes st 'device dev)))))
    (let loop ((i 1) (acc (list (mk-blk in-ch stride))))
      (if (>= i num-blocks)
          (list (Sequential (reverse acc)) out-ch)
          (loop (+ i 1) (cons (mk-blk out-ch 1) acc))))))

(define-class ResNet (Module)
  "Generic ResNet / ResNeXt 2D image backbone (He et al., 2016; Xie et al., 2017).
Usage:
  (ResNet block-kind layers
          ['in-ch 3] ['num-classes 1000] ['groups 1] ['base-width 64]
          ['small-stem #f] ['dropout 0.0] ['device 'cpu])
Where:
  - `block-kind` : `'basic` (ResNet-18/34, expansion=1) or `'bottleneck` (ResNet-50/101 & ResNeXt, expansion=4)
  - `layers`     : 4-element list of block counts per stage, e.g. `'(2 2 2 2)` or `'(3 4 6 3)`
  - `'small-stem #t` uses a 3x3 stride-1 stem without max-pool (ideal for 32x32 CIFAR / 64x64 images)
Methods:
  (model x)                  -> logits [B, num-classes]
  (model 'forward-features x) -> pooled feature embeddings [B, final-ch]"
  (fields stem layer1 layer2 layer3 layer4 avgpool drop fc final-ch)
  (constructor (block-kind layers . opts)
    (let* ((cfg   (%nn-parse-opts opts '((in-ch . 3) (num-classes . 1000) (groups . 1)
                                         (base-width . 64) (small-stem . #f)
                                         (dropout . 0.0) (device . cpu))))
           (ic    (dict-ref cfg 'in-ch 3))
           (nc    (dict-ref cfg 'num-classes 1000))
           (grp   (dict-ref cfg 'groups 1))
           (bw    (dict-ref cfg 'base-width 64))
           (small (dict-ref cfg 'small-stem #f))
           (dp    (dict-ref cfg 'dropout 0.0))
           (dev   (dict-ref cfg 'device 'cpu))
           (s1    (%resnet-make-stage block-kind 64       64  (list-ref layers 0) 1 grp bw dev))
           (s2    (%resnet-make-stage block-kind (cadr s1) 128 (list-ref layers 1) 2 grp bw dev))
           (s3    (%resnet-make-stage block-kind (cadr s2) 256 (list-ref layers 2) 2 grp bw dev))
           (s4    (%resnet-make-stage block-kind (cadr s3) 512 (list-ref layers 3) 2 grp bw dev)))
      (setq device dev
            stem   (if small
                       (Sequential (Conv2d ic 64 3 1 1 'bias #f 'device dev)
                                   (BatchNorm2d 64 'device dev)
                                   (ReLU))
                       (Sequential (Conv2d ic 64 7 2 3 'bias #f 'device dev)
                                   (BatchNorm2d 64 'device dev)
                                   (ReLU)
                                   (MaxPool2d 3 2 1)))
            layer1   (car s1)
            layer2   (car s2)
            layer3   (car s3)
            layer4   (car s4)
            final-ch (cadr s4)
            avgpool  (AdaptiveAvgPool2d '(1 1))
            drop     (Dropout dp)
            fc       (Linear final-ch nc 'device dev))))
  (method (submodules)
    (list stem layer1 layer2 layer3 layer4 avgpool drop fc))
  (method (forward-features x)
    "Extract global-average-pooled feature vector [B, final-ch]."
    (let* ((h (layer4 (layer3 (layer2 (layer1 (stem x)))))))
      ((avgpool h) 'flatten 1)))
  (method (forward x)
    (fc (drop (self 'forward-features x)))))

(define-class ResNet18 (ResNet)
  "ResNet-18 (He et al., 2016) — layers `(2 2 2 2)`, BasicBlock (~11.69M params for 1000 classes).
Usage: (ResNet18 ['in-ch 3] ['num-classes 1000] ['small-stem #f] ['dropout 0.0] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'basic '(2 2 2 2) opts)))

(define-class ResNet34 (ResNet)
  "ResNet-34 (He et al., 2016) — layers `(3 4 6 3)`, BasicBlock (~21.80M params for 1000 classes).
Usage: (ResNet34 ['in-ch 3] ['num-classes 1000] ['small-stem #f] ['dropout 0.0] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'basic '(3 4 6 3) opts)))

(define-class ResNet50 (ResNet)
  "ResNet-50 (He et al., 2016) — layers `(3 4 6 3)`, Bottleneck (~25.56M params for 1000 classes).
Usage: (ResNet50 ['in-ch 3] ['num-classes 1000] ['small-stem #f] ['dropout 0.0] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'bottleneck '(3 4 6 3) opts)))

(define-class ResNet101 (ResNet)
  "ResNet-101 (He et al., 2016) — layers `(3 4 23 3)`, Bottleneck (~44.55M params for 1000 classes).
Usage: (ResNet101 ['in-ch 3] ['num-classes 1000] ['small-stem #f] ['dropout 0.0] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'bottleneck '(3 4 23 3) opts)))

(define-class ResNeXt (ResNet)
  "Generic ResNeXt (Xie et al., 2017) with configurable cardinality (`groups`) and bottleneck `base-width`.
Usage: (ResNeXt layers ['groups 32] ['base-width 4] ['in-ch 3] ['num-classes 1000] ['small-stem #f] ['device 'cpu])"
  (constructor (layers . opts)
    (apply super 'init 'bottleneck layers (append '(groups 32 base-width 4) opts))))

(define-class ResNeXt50 (ResNet)
  "ResNeXt-50 32x4d (Xie et al., 2017) — layers `(3 4 6 3)`, groups=32, base-width=4 (~25.03M params).
Usage: (ResNeXt50 ['in-ch 3] ['num-classes 1000] ['small-stem #f] ['dropout 0.0] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'bottleneck '(3 4 6 3) 'groups 32 'base-width 4 opts)))

(define ResNeXt50_32x4d ResNeXt50 "Alias for `ResNeXt50` (ResNeXt-50 32x4d).")

(define-class ResNeXt101 (ResNet)
  "ResNeXt-101 32x8d (Xie et al., 2017) — layers `(3 4 23 3)`, groups=32, base-width=8 (~88.79M params).
Usage: (ResNeXt101 ['in-ch 3] ['num-classes 1000] ['small-stem #f] ['dropout 0.0] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'bottleneck '(3 4 23 3) 'groups 32 'base-width 8 opts)))

(define ResNeXt101_32x8d ResNeXt101 "Alias for `ResNeXt101` (ResNeXt-101 32x8d).")

;; ============================================================================
;; ConvNeXt Family (Liu et al., 2022 — "A ConvNet for the 2020s")
;; ============================================================================

(define-class LayerNorm2d (Module)
  "Channels-first Layer Normalization over [B, C, H, W] feature maps (used in ConvNeXt).
Usage: (LayerNorm2d num-channels ['eps 1e-6] ['device 'cpu])"
  (fields ln)
  (constructor (nc . opts)
    (let* ((cfg (%nn-parse-opts opts '((eps . 1e-6) (device . cpu))))
           (eps (dict-ref cfg 'eps 1e-6))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq device dev
            ln (LayerNorm nc 'eps eps 'device dev))))
  (method (submodules) (list ln))
  (method (forward x)
    (let* ((nhwc (x 'permute '(0 2 3 1)))
           (norm (ln nhwc)))
      (norm 'permute '(0 3 1 2)))))

(define-class ConvNeXtBlock (Module)
  "ConvNeXt residual block (Liu et al., 2022):
  DWConv2d(7x7, groups=dim) -> Permute(NHWC) -> LayerNorm -> Linear(dim -> 4*dim)
  -> GELU -> Linear(4*dim -> dim) -> LayerScale(gamma) -> Permute(NCHW) + residual.
Usage: (ConvNeXtBlock dim ['layer-scale-init 1e-6] ['device 'cpu])"
  (fields dim ls-init dwconv norm pwconv1 pwconv2 gamma)
  (constructor (d . opts)
    (let* ((cfg (%nn-parse-opts opts '((layer-scale-init . 1e-6) (device . cpu))))
           (ls  (dict-ref cfg 'layer-scale-init 1e-6))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq dim d
            ls-init ls
            device dev
            dwconv  (Conv2d d d 7 1 3 'groups d 'device dev)
            norm    (LayerNorm d 'eps 1e-6 'device dev)
            pwconv1 (Linear d (* 4 d) 'device dev)
            pwconv2 (Linear (* 4 d) d 'device dev))
      (self 'reset-gamma!)))
  (method (reset-gamma!)
    (setq gamma (if (> ls-init 0.0)
                    (%nn-leaf-tensor (tensor-mul (tensor-ones (list dim)) ls-init) device)
                    #f))
    self)
  (method (reset-parameters!)
    (super 'reset-parameters!)
    (self 'reset-gamma!)
    self)
  (method (move-own-parameters! dev)
    (when gamma (setq gamma (%nn-leaf-tensor gamma dev)))
    self)
  (method (own-parameters)
    (if gamma (list gamma) '()))
  (method (submodules)
    (list dwconv norm pwconv1 pwconv2))
  (method (forward x)
    (let* ((h  (dwconv x))
           (h1 (h 'permute '(0 2 3 1)))
           (h2 (pwconv2 (nn-gelu (pwconv1 (norm h1)))))
           (h3 (if gamma (h2 'mul gamma) h2))
           (h4 (h3 'permute '(0 3 1 2))))
      (x 'add h4))))

(define-class ConvNeXt (Module)
  "Hierarchical ConvNeXt image classifier / backbone (Liu et al., 2022).
Architecture:
  - Patchify stem: Conv2d(in-ch -> dims[0], k=stem-stride, s=stem-stride) + LayerNorm2d
  - 4 stages of ConvNeXtBlocks with 2x2 LayerNorm2d+Conv2d spatial downsamplers between stages
  - Global average pool -> LayerNorm -> Linear head
Usage:
  (ConvNeXt ['in-ch 3] ['num-classes 1000] ['depths '(3 3 9 3)] ['dims '(96 192 384 768)]
            ['stem-stride 4] ['layer-scale-init 1e-6] ['dropout 0.0] ['device 'cpu])"
  (fields downsamples stages avgpool norm head final-dim)
  (constructor opts
    (let* ((cfg    (%nn-parse-opts opts '((in-ch . 3) (num-classes . 1000)
                                          (depths . (3 3 9 3)) (dims . (96 192 384 768))
                                          (stem-stride . 4) (layer-scale-init . 1e-6)
                                          (dropout . 0.0) (device . cpu))))
           (ic     (dict-ref cfg 'in-ch 3))
           (nc     (dict-ref cfg 'num-classes 1000))
           (depths (dict-ref cfg 'depths '(3 3 9 3)))
           (dims   (dict-ref cfg 'dims '(96 192 384 768)))
           (ss     (dict-ref cfg 'stem-stride 4))
           (ls     (dict-ref cfg 'layer-scale-init 1e-6))
           (dp     (dict-ref cfg 'dropout 0.0))
           (dev    (dict-ref cfg 'device 'cpu))
           (n-st   (length depths))
           (ds-list
             (let loop ((i 0) (acc '()))
               (if (>= i n-st)
                   (reverse acc)
                   (let ((ds (if (= i 0)
                                 (Sequential (Conv2d ic (list-ref dims 0) ss ss 0 'device dev)
                                             (LayerNorm2d (list-ref dims 0) 'device dev))
                                 (Sequential (LayerNorm2d (list-ref dims (- i 1)) 'device dev)
                                             (Conv2d (list-ref dims (- i 1)) (list-ref dims i) 2 2 0 'device dev)))))
                     (loop (+ i 1) (cons ds acc))))))
           (st-list
             (let loop ((i 0) (acc '()))
               (if (>= i n-st)
                   (reverse acc)
                   (let* ((d (list-ref dims i))
                          (k (list-ref depths i))
                          (blks (let bl ((j 0) (ba '()))
                                  (if (>= j k)
                                      (reverse ba)
                                      (bl (+ j 1) (cons (ConvNeXtBlock d 'layer-scale-init ls 'device dev) ba))))))
                     (loop (+ i 1) (cons (Sequential blks) acc)))))))
      (setq device      dev
            downsamples (ModuleList ds-list)
            stages      (ModuleList st-list)
            final-dim   (list-ref dims (- n-st 1))
            avgpool     (AdaptiveAvgPool2d '(1 1))
            norm        (LayerNorm final-dim 'eps 1e-6 'device dev)
            head        (Sequential (Dropout dp) (Linear final-dim nc 'device dev)))))
  (method (submodules)
    (list downsamples stages avgpool norm head))
  (method (forward-features x)
    "Extract LayerNormed global-average-pooled features [B, final-dim]."
    (let ((n (length (field stages 'modules))))
      (let loop ((i 0) (h x))
        (if (>= i n)
            (norm ((avgpool h) 'flatten 1))
            (let* ((ds (downsamples 'ref i))
                   (st (stages 'ref i)))
              (loop (+ i 1) (st (ds h))))))))
  (method (forward x)
    (head (self 'forward-features x))))

(define-class ConvNeXtTiny (ConvNeXt)
  "ConvNeXt-Tiny (Liu et al., 2022) — depths `(3 3 9 3)`, dims `(96 192 384 768)` (~28.6M params).
Usage: (ConvNeXtTiny ['in-ch 3] ['num-classes 1000] ['stem-stride 4] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'depths '(3 3 9 3) 'dims '(96 192 384 768) opts)))

(define-class ConvNeXtSmall (ConvNeXt)
  "ConvNeXt-Small (Liu et al., 2022) — depths `(3 3 27 3)`, dims `(96 192 384 768)` (~50.2M params).
Usage: (ConvNeXtSmall ['in-ch 3] ['num-classes 1000] ['stem-stride 4] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'depths '(3 3 27 3) 'dims '(96 192 384 768) opts)))

(define-class ConvNeXtBase (ConvNeXt)
  "ConvNeXt-Base (Liu et al., 2022) — depths `(3 3 27 3)`, dims `(128 256 512 1024)` (~88.6M params).
Usage: (ConvNeXtBase ['in-ch 3] ['num-classes 1000] ['stem-stride 4] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'depths '(3 3 27 3) 'dims '(128 256 512 1024) opts)))

;; ============================================================================
;; Vision Transformer — ViT (Dosovitskiy et al., 2020)
;; ============================================================================

(define-class ViT (Module)
  "Vision Transformer (ViT — Dosovitskiy et al., 2020) for 2D image classification & feature extraction.
Architecture:
  - Non-overlapping patch embedding: Conv2d(in-ch -> embed-dim, k=patch-size, s=patch-size)
  - Learnable [CLS] token + learnable 1D positional embeddings [1, num-patches + 1, embed-dim]
  - `depth` x TransformerEncoderBlock(embed-dim, num-heads)
  - Final LayerNorm + Linear classification head (over `'cls` token or `'mean` pooled tokens)
Usage:
  (ViT ['img-size 224] ['patch-size 16] ['in-ch 3] ['num-classes 1000]
       ['embed-dim 768] ['depth 12] ['num-heads 12] ['dropout 0.0] ['pool 'cls] ['device 'cpu])
Methods:
  (vit x)                   -> logits [B, num-classes]
  (vit 'forward-features x) -> pooled embedding [B, embed-dim]
  (vit 'forward-tokens x)   -> all encoded tokens [B, num-patches + 1, embed-dim]"
  (fields img-size patch-size num-patches embed-dim pool-mode
          patch-embed cls-token pos-embed drop blocks norm head)
  (constructor opts
    (let* ((cfg (%nn-parse-opts opts '((img-size . 224) (patch-size . 16) (in-ch . 3)
                                       (num-classes . 1000) (embed-dim . 768) (depth . 12)
                                       (num-heads . 12) (dropout . 0.0) (pool . cls)
                                       (device . cpu))))
           (isz (dict-ref cfg 'img-size 224))
           (psz (dict-ref cfg 'patch-size 16))
           (ic  (dict-ref cfg 'in-ch 3))
           (nc  (dict-ref cfg 'num-classes 1000))
           (ed  (dict-ref cfg 'embed-dim 768))
           (dep (dict-ref cfg 'depth 12))
           (nh  (dict-ref cfg 'num-heads 12))
           (dp  (dict-ref cfg 'dropout 0.0))
           (pm  (dict-ref cfg 'pool 'cls))
           (dev (dict-ref cfg 'device 'cpu))
           (ih  (if (pair? isz) (car isz) isz))
           (iw  (if (pair? isz) (cadr isz) isz))
           (ph  (if (pair? psz) (car psz) psz))
           (pw  (if (pair? psz) (cadr psz) psz))
           (np  (* (quotient ih ph) (quotient iw pw))))
      (assert (and (= (modulo ih ph) 0) (= (modulo iw pw) 0))
              "ViT: img-size must be divisible by patch-size")
      (setq img-size    (list ih iw)
            patch-size  (list ph pw)
            num-patches np
            embed-dim   ed
            pool-mode   pm
            device      dev
            patch-embed (Conv2d ic ed (list ph pw) (list ph pw) 0 'device dev)
            drop        (Dropout dp)
            blocks      (ModuleList
                          (let loop ((i 0) (acc '()))
                            (if (>= i dep)
                                (reverse acc)
                                (loop (+ i 1)
                                      (cons (TransformerEncoderBlock ed nh 'n-layer dep 'dropout dp 'device dev)
                                            acc)))))
            norm        (LayerNorm ed 'device dev)
            head        (Linear ed nc 'device dev))
      (self 'reset-tokens!)))
  (method (reset-tokens!)
    (setq cls-token (%nn-leaf-tensor (tensor-mul (tensor-randn (list 1 1 embed-dim)) 0.02) device)
          pos-embed (%nn-leaf-tensor (tensor-mul (tensor-randn (list 1 (+ num-patches 1) embed-dim)) 0.02) device))
    self)
  (method (reset-parameters!)
    (super 'reset-parameters!)
    (self 'reset-tokens!)
    self)
  (method (move-own-parameters! dev)
    (setq cls-token (%nn-leaf-tensor cls-token dev)
          pos-embed (%nn-leaf-tensor pos-embed dev))
    self)
  (method (own-parameters)
    (list cls-token pos-embed))
  (method (submodules)
    (list patch-embed drop blocks norm head))
  (method (forward-tokens x)
    "Encode image batch [B, C, H, W] into normalized token sequence [B, N+1, D]."
    (let* ((B   (x 'size 0))
           (pe  (patch-embed x))                        ; [B, D, H/P, W/P]
           (seq ((pe 'flatten 2) 'transpose 1 2))       ; [B, N, D]
           (cls (cls-token 'expand (list B 1 embed-dim)))
           (tok (tensor-cat (list cls seq) 1))          ; [B, N+1, D]
           (x0  (drop (tok 'add pos-embed)))
           (x1  (fold-left (lambda (h blk) (blk h)) x0 (field blocks 'modules))))
      (norm x1)))
  (method (forward-features x)
    "Extract [B, embed-dim] representation (`'cls` token or `'mean` over patch tokens)."
    (let ((toks (self 'forward-tokens x)))
      (if (eq? pool-mode 'mean)
          ((toks 'narrow 1 1 num-patches) 'mean 1)
          (toks 'select 1 0))))
  (method (forward x)
    (head (self 'forward-features x))))

(define-class ViTTiny (ViT)
  "ViT-Tiny/16 — embed-dim=192, depth=12, heads=3 (~5.7M params for 224x224, 1000 classes).
Usage: (ViTTiny ['img-size 224] ['patch-size 16] ['in-ch 3] ['num-classes 1000] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'embed-dim 192 'depth 12 'num-heads 3 opts)))

(define-class ViTSmall (ViT)
  "ViT-Small/16 — embed-dim=384, depth=12, heads=6 (~22.0M params for 224x224, 1000 classes).
Usage: (ViTSmall ['img-size 224] ['patch-size 16] ['in-ch 3] ['num-classes 1000] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'embed-dim 384 'depth 12 'num-heads 6 opts)))

(define-class ViTBase (ViT)
  "ViT-Base/16 — embed-dim=768, depth=12, heads=12 (~86.6M params for 224x224, 1000 classes).
Usage: (ViTBase ['img-size 224] ['patch-size 16] ['in-ch 3] ['num-classes 1000] ['device 'cpu])"
  (constructor opts
    (apply super 'init 'embed-dim 768 'depth 12 'num-heads 12 opts)))

;; ============================================================================
;; MobileNetV2 (Sandler et al., 2018)
;; ============================================================================

(define-class InvertedResidual (Module)
  "MobileNetV2 Inverted Residual block with depthwise separable 3x3 convolution:
  [Conv 1x1 expand -> BN -> ReLU6] -> DWConv 3x3 -> BN -> ReLU6 -> Conv 1x1 project -> BN (+ skip if stride=1 & in=out).
Usage: (InvertedResidual in-ch out-ch stride expand-ratio ['device 'cpu])"
  (fields use-res conv)
  (constructor (ic oc st expand-ratio . opts)
    (let* ((cfg (%nn-parse-opts opts '((device . cpu))))
           (dev (dict-ref cfg 'device 'cpu))
           (hid (inexact->exact (round (* ic expand-ratio))))
           (layers '()))
      (setq device  dev
            use-res (and (= st 1) (= ic oc)))
      (when (not (= expand-ratio 1))
        (setq layers (append layers (list (Conv2d ic hid 1 1 0 'bias #f 'device dev)
                                          (BatchNorm2d hid 'device dev)
                                          (ReLU)))))
      (setq layers (append layers (list (Conv2d hid hid 3 st 1 'groups hid 'bias #f 'device dev)
                                        (BatchNorm2d hid 'device dev)
                                        (ReLU)
                                        (Conv2d hid oc 1 1 0 'bias #f 'device dev)
                                        (BatchNorm2d oc 'device dev)))
            conv (Sequential layers))))
  (method (submodules) (list conv))
  (method (forward x)
    (let ((y (conv x)))
      (if use-res (x 'add y) y))))

(define (%make-divisible v divisor)
  (let* ((nv (max divisor (* (inexact->exact (floor (/ (+ v (* 0.5 divisor)) divisor))) divisor))))
    (if (< nv (* 0.9 v)) (+ nv divisor) nv)))

(define-class MobileNetV2 (Module)
  "MobileNetV2 (Sandler et al., 2018) lightweight depthwise-separable CNN (~3.5M params at width-mult=1.0).
Usage: (MobileNetV2 ['in-ch 3] ['num-classes 1000] ['width-mult 1.0] ['dropout 0.2] ['device 'cpu])"
  (fields features avgpool classifier final-ch)
  (constructor opts
    (let* ((cfg (%nn-parse-opts opts '((in-ch . 3) (num-classes . 1000) (width-mult . 1.0)
                                       (dropout . 0.2) (device . cpu))))
           (ic  (dict-ref cfg 'in-ch 3))
           (nc  (dict-ref cfg 'num-classes 1000))
           (wm  (dict-ref cfg 'width-mult 1.0))
           (dp  (dict-ref cfg 'dropout 0.2))
           (dev (dict-ref cfg 'device 'cpu))
           (c0  (%make-divisible (* 32 wm) 8))
           (cf  (if (> wm 1.0) (%make-divisible (* 1280 wm) 8) 1280))
           ;; (expand-ratio, out-ch, repeats, stride)
           (spec '((1 16 1 1)
                   (6 24 2 2)
                   (6 32 3 2)
                   (6 64 4 2)
                   (6 96 3 1)
                   (6 160 3 2)
                   (6 320 1 1)))
           (mods (list (Conv2d ic c0 3 2 1 'bias #f 'device dev)
                       (BatchNorm2d c0 'device dev)
                       (ReLU)))
           (cur-c c0))
      (for-each
        (lambda (row)
          (let* ((t  (list-ref row 0))
                 (oc (%make-divisible (* (list-ref row 1) wm) 8))
                 (n  (list-ref row 2))
                 (s  (list-ref row 3)))
            (for* (i 0 n)
              (let ((st (if (= i 0) s 1)))
                (set! mods (append mods (list (InvertedResidual cur-c oc st t 'device dev))))
                (set! cur-c oc)))))
        spec)
      (set! mods (append mods (list (Conv2d cur-c cf 1 1 0 'bias #f 'device dev)
                                    (BatchNorm2d cf 'device dev)
                                    (ReLU))))
      (setq device     dev
            final-ch   cf
            features   (Sequential mods)
            avgpool    (AdaptiveAvgPool2d '(1 1))
            classifier (Sequential (Dropout dp) (Linear cf nc 'device dev)))))
  (method (submodules) (list features avgpool classifier))
  (method (forward-features x)
    ((avgpool (features x)) 'flatten 1))
  (method (forward x)
    (classifier (self 'forward-features x))))

;; ============================================================================
;; VGG Family with BatchNorm (Simonyan & Zisserman, 2014)
;; ============================================================================

(define-class VGG (Module)
  "VGG-style deep 3x3 convolutional network with BatchNorm and AdaptiveAvgPool2d.
`spec` is a list of channel integers and `'M` (MaxPool2d 2x2) markers.
Usage: (VGG spec ['in-ch 3] ['num-classes 1000] ['hidden 512] ['batch-norm #t] ['dropout 0.5] ['device 'cpu])"
  (fields features avgpool classifier)
  (constructor (spec . opts)
    (let* ((cfg (%nn-parse-opts opts '((in-ch . 3) (num-classes . 1000) (hidden . 512)
                                       (batch-norm . #t) (dropout . 0.5) (device . cpu))))
           (ic  (dict-ref cfg 'in-ch 3))
           (nc  (dict-ref cfg 'num-classes 1000))
           (hid (dict-ref cfg 'hidden 512))
           (bn? (dict-ref cfg 'batch-norm #t))
           (dp  (dict-ref cfg 'dropout 0.5))
           (dev (dict-ref cfg 'device 'cpu))
           (cur ic)
           (mods '()))
      (for-each
        (lambda (entry)
          (if (eq? entry 'M)
              (set! mods (append mods (list (MaxPool2d 2 2))))
              (begin
                (set! mods (append mods (list (Conv2d cur entry 3 1 1 'bias (not bn?) 'device dev))))
                (when bn? (set! mods (append mods (list (BatchNorm2d entry 'device dev)))))
                (set! mods (append mods (list (ReLU))))
                (set! cur entry))))
        spec)
      (setq device     dev
            features   (Sequential mods)
            avgpool    (AdaptiveAvgPool2d '(1 1))
            classifier (Sequential (Linear cur hid 'device dev)
                                   (ReLU)
                                   (Dropout dp)
                                   (Linear hid nc 'device dev)))))
  (method (submodules) (list features avgpool classifier))
  (method (forward-features x)
    ((avgpool (features x)) 'flatten 1))
  (method (forward x)
    (classifier (self 'forward-features x))))

(define-class VGG11 (VGG)
  "VGG-11 (with BatchNorm) — 8 conv layers across 5 resolution stages.
Usage: (VGG11 ['in-ch 3] ['num-classes 1000] ['hidden 512] ['batch-norm #t] ['dropout 0.5] ['device 'cpu])"
  (constructor opts
    (apply super 'init '(64 M 128 M 256 256 M 512 512 M 512 512 M) opts)))

(define-class VGG16 (VGG)
  "VGG-16 (with BatchNorm) — 13 conv layers across 5 resolution stages.
Usage: (VGG16 ['in-ch 3] ['num-classes 1000] ['hidden 512] ['batch-norm #t] ['dropout 0.5] ['device 'cpu])"
  (constructor opts
    (apply super 'init '(64 64 M 128 128 M 256 256 256 M 512 512 512 M 512 512 512 M) opts)))

;; ============================================================================
;; U-Net Encoder-Decoder with Skip Connections (Ronneberger et al., 2015)
;; ============================================================================

(define-class UNetDoubleConv (Module)
  "U-Net double 3x3 convolution block: Conv2d -> Norm -> ReLU -> Conv2d -> Norm -> ReLU.
Usage: (UNetDoubleConv in-ch out-ch ['device 'cpu])"
  (fields net)
  (constructor (ic oc . opts)
    (let* ((cfg (%nn-parse-opts opts '((device . cpu))))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq device dev
            net (Sequential (Conv2d ic oc 3 1 1 'bias #f 'device dev)
                            (BatchNorm2d oc 'device dev)
                            (ReLU)
                            (Conv2d oc oc 3 1 1 'bias #f 'device dev)
                            (BatchNorm2d oc 'device dev)
                            (ReLU)))))
  (method (submodules) (list net))
  (method (forward x) (net x)))

(define-class UNet (Module)
  "Classic U-Net 2D Encoder-Decoder with skip connections (Ronneberger et al., 2015) for
semantic segmentation, image-to-image translation, and diffusion denoising.
Input height & width should be divisible by 2^(length channels) (default 16 for 4 levels).
Usage:
  (UNet ['in-ch 3] ['out-ch 1] ['channels '(64 128 256 512)] ['device 'cpu])"
  (fields downs pools bottleneck ups decs out-conv)
  (constructor opts
    (let* ((cfg  (%nn-parse-opts opts '((in-ch . 3) (out-ch . 1)
                                        (channels . (64 128 256 512)) (device . cpu))))
           (ic   (dict-ref cfg 'in-ch 3))
           (oc   (dict-ref cfg 'out-ch 1))
           (chs  (dict-ref cfg 'channels '(64 128 256 512)))
           (dev  (dict-ref cfg 'device 'cpu))
           (d-mods '()) (p-mods '()) (u-mods '()) (dec-mods '())
           (prev ic))
      (for-each
        (lambda (c)
          (set! d-mods (append d-mods (list (UNetDoubleConv prev c 'device dev))))
          (set! p-mods (append p-mods (list (MaxPool2d 2 2))))
          (set! prev c))
        chs)
      (let* ((bot-c (* prev 2))
             (rev-chs (reverse chs))
             (up-in bot-c))
        (for-each
          (lambda (c)
            (set! u-mods   (append u-mods   (list (ConvTranspose2d up-in c 2 2 0 'device dev))))
            (set! dec-mods (append dec-mods (list (UNetDoubleConv (* c 2) c 'device dev))))
            (set! up-in c))
          rev-chs)
        (setq device     dev
              downs      (ModuleList d-mods)
              pools      (ModuleList p-mods)
              bottleneck (UNetDoubleConv prev bot-c 'device dev)
              ups        (ModuleList u-mods)
              decs       (ModuleList dec-mods)
              out-conv   (Conv2d (car chs) oc 1 1 0 'device dev)))))
  (method (submodules)
    (list downs pools bottleneck ups decs out-conv))
  (method (forward x)
    (let* ((n (downs 'length))
           (enc-out
             (let loop ((i 0) (h x) (skips '()))
               (if (>= i n)
                   (list h skips)
                   (let* ((d ((downs 'ref i) h))
                          (p ((pools 'ref i) d)))
                     (loop (+ i 1) p (cons d skips))))))
           (h0    (bottleneck (car enc-out)))
           (skips (cadr enc-out))
           (dec-out
             (let loop ((i 0) (h h0) (sk skips))
               (if (>= i n)
                   h
                   (let* ((up  ((ups 'ref i) h))
                          (cat (tensor-cat (list (car sk) up) 1))
                          (nh  ((decs 'ref i) cat)))
                     (loop (+ i 1) nh (cdr sk)))))))
      (out-conv dec-out))))

;; ============================================================================
;; MLP-Mixer (Tolstikhin et al., 2021)
;; ============================================================================

(define-class MixerBlock (Module)
  "MLP-Mixer block (Tolstikhin et al., 2021): token-mixing MLP across patches + channel-mixing MLP.
Input shape: [B, num-patches, dim].
Usage: (MixerBlock num-patches dim ['tokens-mlp-dim #f] ['channels-mlp-dim #f] ['dropout 0.0] ['device 'cpu])"
  (fields norm1 token-mlp norm2 channel-mlp)
  (constructor (np dim . opts)
    (let* ((cfg (%nn-parse-opts opts '((tokens-mlp-dim . #f) (channels-mlp-dim . #f)
                                       (dropout . 0.0) (device . cpu))))
           (td  (or (dict-ref cfg 'tokens-mlp-dim #f) (max 32 (quotient dim 2))))
           (cd  (or (dict-ref cfg 'channels-mlp-dim #f) (* dim 4)))
           (dp  (dict-ref cfg 'dropout 0.0))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq device dev
            norm1 (LayerNorm dim 'device dev)
            token-mlp (Sequential (Linear np td 'device dev) (GELU) (Dropout dp)
                                  (Linear td np 'device dev) (Dropout dp))
            norm2 (LayerNorm dim 'device dev)
            channel-mlp (Sequential (Linear dim cd 'device dev) (GELU) (Dropout dp)
                                    (Linear cd dim 'device dev) (Dropout dp)))))
  (method (submodules) (list norm1 token-mlp norm2 channel-mlp))
  (method (forward x)
    (let* ((t1 ((norm1 x) 'transpose 1 2))
           (t2 ((token-mlp t1) 'transpose 1 2))
           (x1 (x 'add t2)))
      (x1 'add (channel-mlp (norm2 x1))))))

(define-class MLPMixer (Module)
  "All-MLP Vision architecture (Tolstikhin et al., 2021) using alternating token- & channel-mixing MLPs.
Usage:
  (MLPMixer ['img-size 224] ['patch-size 16] ['in-ch 3] ['num-classes 1000]
            ['embed-dim 512] ['depth 8] ['tokens-mlp-dim 256] ['channels-mlp-dim 2048]
            ['dropout 0.0] ['device 'cpu])"
  (fields patch-embed blocks norm head)
  (constructor opts
    (let* ((cfg (%nn-parse-opts opts '((img-size . 224) (patch-size . 16) (in-ch . 3)
                                       (num-classes . 1000) (embed-dim . 512) (depth . 8)
                                       (tokens-mlp-dim . #f) (channels-mlp-dim . #f)
                                       (dropout . 0.0) (device . cpu))))
           (isz (dict-ref cfg 'img-size 224))
           (psz (dict-ref cfg 'patch-size 16))
           (ic  (dict-ref cfg 'in-ch 3))
           (nc  (dict-ref cfg 'num-classes 1000))
           (ed  (dict-ref cfg 'embed-dim 512))
           (dep (dict-ref cfg 'depth 8))
           (td  (dict-ref cfg 'tokens-mlp-dim #f))
           (cd  (dict-ref cfg 'channels-mlp-dim #f))
           (dp  (dict-ref cfg 'dropout 0.0))
           (dev (dict-ref cfg 'device 'cpu))
           (ih  (if (pair? isz) (car isz) isz))
           (iw  (if (pair? isz) (cadr isz) isz))
           (ph  (if (pair? psz) (car psz) psz))
           (pw  (if (pair? psz) (cadr psz) psz))
           (np  (* (quotient ih ph) (quotient iw pw))))
      (assert (and (= (modulo ih ph) 0) (= (modulo iw pw) 0))
              "MLPMixer: img-size must be divisible by patch-size")
      (setq device      dev
            patch-embed (Conv2d ic ed (list ph pw) (list ph pw) 0 'device dev)
            blocks      (ModuleList
                          (let loop ((i 0) (acc '()))
                            (if (>= i dep)
                                (reverse acc)
                                (loop (+ i 1)
                                      (cons (MixerBlock np ed 'tokens-mlp-dim td 'channels-mlp-dim cd
                                                        'dropout dp 'device dev)
                                            acc)))))
            norm        (LayerNorm ed 'device dev)
            head        (Linear ed nc 'device dev))))
  (method (submodules) (list patch-embed blocks norm head))
  (method (forward-features x)
    (let* ((pe  (((patch-embed x) 'flatten 2) 'transpose 1 2))
           (h   (fold-left (lambda (acc blk) (blk acc)) pe (field blocks 'modules))))
      ((norm h) 'mean 1)))
  (method (forward x)
    (head (self 'forward-features x))))

;; ============================================================================
;; GPT / GPT-2 Causal Transformer Language Model
;; ============================================================================

(define-class GPT (Module)
  "GPT-2 style Decoder-Only Causal Transformer Language Model with weight-tied LM head.
Supports both GPT-2 (LayerNorm + GELU) and modern LLaMA-style (RMSNorm + SwiGLU) blocks.
Usage:
  (GPT vocab-size block-size n-layer n-head n-embd
       ['dropout 0.0] ['norm 'layernorm] ['mlp 'gelu] ['device 'cpu])
Methods:
  (gpt idx)                                       -> logits [B, T, vocab-size]
  (gpt 'loss idx targets)                         -> scalar cross-entropy loss
  (gpt 'generate prompt-ids max-tokens temp topk) -> list of generated token IDs"
  (fields vocab-size block-size n-layer n-head n-embd
          wte wpe drop blocks ln-f pos-ids rmsnorm?)
  (constructor (vocab ctx-len layers heads embd . opts)
    (let* ((cfg    (%nn-parse-opts opts '((dropout . 0.0) (norm . layernorm) (mlp . gelu) (device . cpu))))
           (dp     (dict-ref cfg 'dropout 0.0))
           (nk     (dict-ref cfg 'norm 'layernorm))
           (mk     (dict-ref cfg 'mlp 'gelu))
           (dev    (dict-ref cfg 'device 'cpu))
           (is-rms (eq? nk 'rmsnorm)))
      (setq vocab-size vocab
            block-size ctx-len
            n-layer    layers
            n-head     heads
            n-embd     embd
            device     dev
            rmsnorm?   is-rms
            wte    (Embedding vocab embd 'init-std 0.02 'device dev)
            wpe    (Embedding ctx-len embd 'init-std 0.02 'device dev)
            drop   (Dropout dp)
            blocks (ModuleList
                     (let loop ((i 0) (acc '()))
                       (if (>= i layers)
                           (reverse acc)
                           (loop (+ i 1)
                                 (cons (TransformerBlock embd heads 'n-layer layers 'dropout dp
                                                         'norm nk 'mlp mk 'device dev)
                                       acc)))))
            ln-f   (if is-rms
                       (RMSNorm embd 'device dev)
                       (LayerNorm embd 'device dev))
            pos-ids (tensor-arange ctx-len 'dtype 'int64 'device dev))))

  (method (submodules)
    (list wte wpe drop blocks ln-f))

  (method (move-buffers! dev)
    (setq pos-ids (pos-ids 'to dev))
    self)

  (method (forward-features idx)
    "Compute final normalized hidden states [B, T, n-embd] prior to the LM head."
    (let* ((T     (idx 'size 1))
           (x-in  (if (and *nn-use-triton* (%nn-gpu-tensor? idx) (<= n-embd 8192) (%nn-ensure-triton!))
                      (%nn-triton-tok-pos-embed-fn idx (field wte 'weight) (field wpe 'weight))
                      (let ((tok-emb (wte idx))
                            (pos-emb (wpe (pos-ids 'narrow 0 0 T))))
                        (tok-emb 'add pos-emb))))
           (x-raw (drop x-in))
           (x0    (let ((d (x-raw 'device)))
                    (if (and (torch-autocast-enabled? d)
                             (not (eq? (x-raw 'dtype) (torch-autocast-dtype d))))
                        (x-raw 'to (torch-autocast-dtype d))
                        x-raw)))
           (mods  (field blocks 'modules)))
      (if (pair? mods)
          ;; Thread (delta, residual) across all blocks so every residual add is
          ;; fused into the next RMSNorm / LayerNorm (`forward-add`)!
          (let loop ((bs mods) (delta #f) (res x0))
            (if (null? bs)
                (car (ln-f 'forward-add delta res))
                (let ((st ((car bs) 'forward-stream delta res)))
                  (loop (cdr bs) (car st) (cadr st)))))
          (ln-f x0))))

  (method (forward idx)
    "Compute next-token logits [B, T, vocab-size] for token ID tensor `idx` [B, T]."
    (let ((xf (self 'forward-features idx))
          (w  (field wte 'weight)))
      (if (and *nn-use-fp8* (%nn-gpu-tensor? xf) (%nn-ensure-triton!))
          (%nn-triton-fp8-linear-fn xf w #f)
          (nn-linear xf w))))

  (method (loss idx targets)
    "Compute mean cross-entropy language modeling loss over [B, T] token targets.
On GPU with Triton enabled, dispatches to chunked `triton-linear-cross-entropy` so the
full `[B*T, vocab-size]` logits tensor is never materialized in HBM!"
    (if (and *nn-use-triton* (%nn-gpu-tensor? idx) (%nn-ensure-triton!))
        (%nn-triton-linear-ce-fn (self 'forward-features idx) (field wte 'weight) targets)
        (let* ((logits (self 'forward idx))
               (B (logits 'size 0))
               (T (logits 'size 1))
               (V (logits 'size 2)))
          (nn-cross-entropy (logits 'reshape (list (* B T) V))
                            (targets 'reshape (list (* B T)))))))

  (method (generate prompt-ids max-new-tokens . rest)
    "Autoregressively sample `max-new-tokens` IDs from `prompt-ids` with optional `[temperature=0.8] [top-k=20]`."
    (let ((temperature (if (>= (length rest) 1) (car rest) 0.8))
          (top-k       (if (>= (length rest) 2) (cadr rest) 20))
          (was-tr      training?))
      (self 'eval!)
      (let ((result
             (no-grad
               (let ((k (min top-k vocab-size))
                     (seq (tensor (list prompt-ids) 'dtype 'int64 'device device)))
                 (let loop ((step 0) (cur seq))
                   (if (>= step max-new-tokens)
                       ((cur 'squeeze 0) '->list)
                       (let* ((T (cur 'size 1))
                              (ctx (if (> T block-size)
                                       (cur 'narrow 1 (- T block-size) block-size)
                                       cur))
                              (logits (self 'forward ctx))
                              (last-logits (((logits 'select 1 (- (ctx 'size 1) 1)) 'squeeze 0) 'div temperature))
                              (next-id
                               (if (<= temperature 1e-4)
                                   ((last-logits 'argmax) 'item)
                                   (let* ((tk   (last-logits 'topk k))
                                          (vals (car tk))
                                          (idxs (cadr tk))
                                          (u    ((tensor-rand (list k) 'device device) 'clamp 1e-6 (- 1.0 1e-6)))
                                          (gumbel ((((u 'log) 'neg) 'log) 'neg))
                                          (pick ((vals 'add gumbel) 'argmax)))
                                     ((idxs 'ref (pick 'item)) 'item))))
                              (next-t (tensor (list (list next-id)) 'dtype 'int64 'device device)))
                         (loop (+ step 1) (tensor-cat (list cur next-t) 1)))))))))
        (when was-tr (self 'train!))
        result))))

(define GPT2 GPT "Alias for `GPT` (GPT-2 causal Transformer language model).")
