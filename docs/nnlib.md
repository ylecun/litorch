# `lib/nnlib` — Standard Deep Learning Module Library

**`lib/nnlib`** is LiTorch's PyTorch-style OOP neural network library. Load the entire library with a single line:

```scheme
(load "lib/nnlib/nnlib.scm")
```

All classes include inline docstrings so you can inspect any module live in the REPL (e.g. `(help Module)`, `(help Conv3d)`, `(help GPT)`, `(help Sequential)`).

---

## 1. Directory Layout

| File | Classes & Functions |
|---|---|
| [lib/nnlib/nnlib.scm](file:///home/yann/Projects/litorch/lib/nnlib/nnlib.scm) | Umbrella loader importing all submodules in order |
| [lib/nnlib/core.scm](file:///home/yann/Projects/litorch/lib/nnlib/core.scm) | `Module`, `Sequential`, `ModuleList`, `Residual`, `Identity`, `Flatten` |
| [lib/nnlib/layers.scm](file:///home/yann/Projects/litorch/lib/nnlib/layers.scm) | `Linear`, `Conv1d`, `Conv2d` (`Conv2D`), `Conv3d` (`Conv3D`), `ConvTranspose2d`, `Embedding`, `Dropout` |
| [lib/nnlib/activations.scm](file:///home/yann/Projects/litorch/lib/nnlib/activations.scm) | `ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `ELU`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Softplus` |
| [lib/nnlib/pooling.scm](file:///home/yann/Projects/litorch/lib/nnlib/pooling.scm) | `MaxPool1d`, `AvgPool1d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `MaxPool3d`, `AvgPool3d` |
| [lib/nnlib/norm.scm](file:///home/yann/Projects/litorch/lib/nnlib/norm.scm) | `LayerNorm`, `RMSNorm`, `BatchNorm1d`, `BatchNorm2d`, `GroupNorm` |
| [lib/nnlib/attention.scm](file:///home/yann/Projects/litorch/lib/nnlib/attention.scm) | `MultiHeadAttention`, `CausalSelfAttention`, `MLP`, `SwiGLUMLP`, `TransformerBlock`, `TransformerEncoderBlock` |
| [lib/nnlib/tokenizer.scm](file:///home/yann/Projects/litorch/lib/nnlib/tokenizer.scm) | `Tokenizer`, `CharTokenizer`, `WordTokenizer` |
| [lib/nnlib/models.scm](file:///home/yann/Projects/litorch/lib/nnlib/models.scm) | `LeNet5`, `ResBlock2d`, `Bottleneck2d`, `ResNet` (`ResNet18`/`34`/`50`/`101`), `ResNeXt` (`ResNeXt50`/`101`), `LayerNorm2d`, `ConvNeXtBlock`, `ConvNeXt` (`ConvNeXtTiny`/`Small`/`Base`), `ViT` (`ViTTiny`/`Small`/`Base`), `InvertedResidual`, `MobileNetV2`, `VGG` (`VGG11`/`16`), `UNetDoubleConv`, `UNet`, `MixerBlock`, `MLPMixer`, `GPT` (`GPT2`) |
| [lib/nnlib/train.scm](file:///home/yann/Projects/litorch/lib/nnlib/train.scm) | `DataLoader`, `Trainer`, `CosineLRScheduler`, `clip-grad-norm!`, `classification-accuracy`, `classification-error`, `evaluate-classifier` |
| [lib/nnlib/data_mnist.scm](file:///home/yann/Projects/litorch/lib/nnlib/data_mnist.scm) | Native C++17 MNIST downloader & IDX loader (`load-idx-images`, `load-idx-labels`, `load-mnist-dataset`) |

---

## 2. The `Module` Protocol & Containers

Every layer and model inherits from `Module` and supports:
- **Callable forward pass**: `(mod x ...)` invokes `(mod 'forward x ...)`.
- **Recursive parameter discovery**: `(mod 'parameters)` and `(mod 'num-parameters)`.
- **Recursive train/eval mode**: `(mod 'train!)` and `(mod 'eval!)` (automatically controls `Dropout` and `BatchNorm` running statistics).
- **Recursive device migration**: `(mod 'to! 'xpu)` / `(mod 'to! 'cuda)` / `(mod 'to! 'cpu)` moves all leaf parameters and buffers (e.g. `BatchNorm` running stats, `GPT` positional IDs).
- **Gradients & reset**: `(mod 'zero-grad!)`, `(mod 'reset-parameters!)`.
- **Weight serialization**: `(mod 'save-weights! "ckpt_dir")` and `(mod 'load-weights! "ckpt_dir")`.

### Composing Models with `Sequential`, `ModuleList`, and `Residual`

```scheme
(load "lib/nnlib/nnlib.scm")

;; A compact 3D ConvNet for volumetric/video tensors [B, C, D, H, W]
(define net3d
  (Sequential
    (Conv3D 3 16 3 1 1)
    (GroupNorm 4 16)
    (SiLU)
    (MaxPool3d 2)
    (Conv3D 16 32 3 1 1)
    (SiLU)
    (Flatten 1)))

(net3d 'to! (torch-default-device))
```

```scheme
;; Custom composite Module (override `submodules` so parameters, to!, train!, eval! work automatically)
(define-class MiniResNet (Module)
  (fields stem b1 b2 head)
  (constructor (num-classes)
    (setq stem (Sequential (Conv2d 3 16 3 1 1 'bias #f) (BatchNorm2d 16) (ReLU))
          b1   (ResBlock2d 16 16 1)
          b2   (ResBlock2d 16 32 2)
          head (Sequential (AdaptiveAvgPool2d '(1 1)) (Flatten 1) (Linear 32 num-classes))))
  (method (submodules) (list stem b1 b2 head))
  (method (forward x)  (head (b2 (b1 (stem x))))))
```

---

## 3. Transformers, Tokenizers & Standard Models

### Vision Model Zoo (`lib/nnlib/models.scm`)
All vision backbones support `'in-ch`, `'num-classes`, `'device`, `'forward-features` (for transfer learning / JEPA / EBM), `to!`, `train!`/`eval!`, and `save-weights!`/`load-weights!`:

```scheme
(import "nnlib")

;; ResNet & ResNeXt (exact ImageNet parameter counts; pass 'small-stem #t for 32x32 CIFAR)
(define r18   (ResNet18 'num-classes 1000))                       ; 11,689,512 params
(define r50   (ResNet50 'num-classes 1000))                       ; 25,557,032 params
(define rx50  (ResNeXt50 'num-classes 1000))                      ; 25,028,904 params (32x4d)
(define r18c  (ResNet18 'num-classes 10 'small-stem #t))          ; 32x32 CIFAR-10 stem

;; ConvNeXt (7x7 depthwise conv + NHWC LayerNorm + LayerScale)
(define cnx   (ConvNeXtTiny 'num-classes 1000))                   ; ~28.6M params
(define cnx-s (ConvNeXt 'depths '(2 2 4 2) 'dims '(32 64 128 256) 'stem-stride 2 'num-classes 10))

;; Vision Transformer (ViT — [CLS] or 'pool 'mean)
(define vit   (ViTTiny 'img-size 224 'patch-size 16 'num-classes 1000))
(define vit-c (ViT 'img-size 32 'patch-size 4 'embed-dim 192 'depth 6 'num-heads 6 'num-classes 10))

;; MobileNetV2, VGG, U-Net, MLP-Mixer
(define mn    (MobileNetV2 'num-classes 1000 'width-mult 1.0))
(define vgg16 (VGG16 'num-classes 1000))
(define unet  (UNet 'in-ch 3 'out-ch 1 'channels '(32 64 128 256)))
(define mixer (MLPMixer 'img-size 224 'patch-size 16 'num-classes 1000))
```

### GPT-2 & LLaMA-Style Causal Transformers
`GPT` (aliased as `GPT2`) supports both classic GPT-2 (`LayerNorm` + `GELU`) and modern LLaMA/Gemma-style (`RMSNorm` + `SwiGLU`) blocks:

```scheme
(define tok (CharTokenizer corpus))

;; Classic GPT-2
(define gpt2 (GPT (field tok 'vocab-size) 64 4 4 128 'dropout 0.1 'device (torch-default-device)))

;; Modern RMSNorm + SwiGLU GPT variant
(define llama-mini (GPT (field tok 'vocab-size) 64 4 4 128
                        'norm 'rmsnorm 'mlp 'swiglu 'device (torch-default-device)))

;; Training step with Cosine LR schedule & gradient clipping
(define opt   (optim-adamw (gpt2 'parameters) 3e-3 0.9 0.95 1e-8 0.01))
(define sched (CosineLRScheduler 3e-3 3e-4 25 500))

(sched 'step! opt step)
(opt 'zero-grad!)
(let ((loss (gpt2 'loss bx by)))
  (loss 'backward!)
  (clip-grad-norm! (gpt2 'parameters) 1.0)
  (opt 'step!))

;; Autoregressive Top-K + temperature sampling
(tok 'decode (gpt2 'generate (tok 'encode "To be, ") 120 0.75 15))
```

### LeNet-5 & OpenVINO Export
```scheme
(define lenet (LeNet5 'activation 'relu 'pooling 'max 'device (torch-default-device)))
;; Optional: export live weights directly to OpenVINO (NPU / Arc GPU / CPU)
(load "lib/openvino.scm")
(when (openvino-available?)
  (define ov-net (OVModel (lenet 'export-openvino 1) (ov-best-device))))
```

---

## 4. Generic `Trainer` & `DataLoader`

`Trainer` provides a reusable, hardware-aware training engine for any `Module` (classification, regression, or language modeling) with live hyperparameter controls, LR scheduling, gradient clipping, validation, callbacks, and automatic best-checkpoint saving:

### Epoch-Based Training (`fit!` + `DataLoader`)
```scheme
(define train-dl (DataLoader train-x train-y 'batch-size 64 'shuffle #t))
(define val-dl   (DataLoader test-x  test-y  'batch-size 256 'shuffle #f))

(define trainer
  (Trainer (LeNet5)
    'loss-fn        nn-cross-entropy
    'metric-fn      classification-accuracy
    'optimizer      "AdamW"
    'lr             1e-3
    'weight-decay   1e-4
    'device         (torch-default-device)
    'grad-clip      1.0
    'checkpoint-dir "checkpoints/lenet_best"
    'on-epoch       (lambda (tr stats) (println "Best acc:" (field tr 'best-val-metric)))))

(trainer 'fit! train-dl 5 val-dl)

;; Adjust hyperparameters or device live at any time:
(trainer 'set-lr! 3e-4)
(trainer 'set-optimizer! "SGD")
(trainer 'set-momentum! 0.9)
```

### Step-Based Training (`fit-steps!`, e.g. for `GPT`)
```scheme
(define trainer
  (Trainer gpt
    'loss-fn    'model-loss               ; invokes (gpt 'loss bx by)
    'optimizer  "AdamW"
    'lr         5e-3
    'betas      '(0.9 0.95)
    'grad-clip  1.0
    'scheduler  (CosineLRScheduler 5e-3 5e-4 25 550)
    'log-every  50))

(trainer 'fit-steps! sample-batch 550)
```

For GUI timers or interactive REPL loops, call `(trainer 'train-step! bx by)` one mini-batch at a time.

---

## 5. Modular Energy-Based Models (`lib/nnlib/ebm.scm`)

Inspired by LeCun et al. (2006), *A Tutorial on Energy-Based Learning*, `lib/nnlib/ebm.scm` separates **energy computation**, **inference**, and **training losses** into small, composable `Module` hierarchies:

### 5a. `EBM` (`< Module`) — Pure Trainable/Stateless Cost Contract
An `EBM` is simply a scalar cost module computing `(ebm x ... y)` / `(ebm 'energy x ... y)` → `[B]` (or `[]`):
- **Primitive Cost EBMs:** `MSECost`, `L1Cost`, `CosineCost`, `CrossEntropyCost`, `FunctionalEBM`
- **Trainable & Composite EBMs:**
  - `RegressorEBM` (`FeedforwardEBM`): `(cost (net x) y)`
  - `JointEmbeddingEBM`: `(cost (net-x x) (net-y y))`
  - `SiameseEBM`: shared encoder `(cost (encoder x) (encoder y))`
  - `MLPEBM`: `(net (concat x ... y))`
  - `BilinearEBM`: $-\langle W x + b, y \rangle$
  - `SumEBM`: additive / weighted sum $\sum_i w_i E_i(x, y)$
- **Latent-Variable EBMs (also `< EBM`, so they nest inside any outer `Inferencer`!):**
  - `MinEBM(inner-ebm, z-infer)` → $F(x, y) = \min_z E(x, y, z)$
  - `FreeEnergyEBM(inner-ebm, z-cands, ['beta 1.0])` → $F_\beta(x, y) = -\frac{1}{\beta}\log\sum_z e^{-\beta E(x, y, z)}$

### 5b. Inference Containers (`Inferencer < Module`)
Each inference mode holds an `EBM` member (`ebm`, tracked in `submodules`) and exposes `(inf x)` / `(inf 'infer x)` / `(inf 'infer-info x)` / `(inf 'infer-multi obs-list)`:
- **`GDInfer`**: gradient descent, momentum, box/custom projection, trajectory logging, and differentiable unrolled inference (`'create-graph? #t`)
- **`AdamInfer`**: adaptive Adam optimization over $y$ for stiff landscapes
- **`LangevinInfer`**: Stochastic Gradient Langevin Dynamics (SGLD) MCMC sampler
- **`DiscreteInfer`**: exact $\arg\min$, `'energies`, `'gibbs-probs`, and `'free-energy` over finite candidate set $\mathcal{Y}$
- **`CEMInfer`**: derivative-free Cross-Entropy Method (works with non-differentiable energies)

### 5c. Training Loss Modules (`EBMLoss < Module`)
Wrap any `EBM` (plus optional negative-sampling `Inferencer`) and plug directly into `(Trainer loss-mod 'loss-fn 'model-loss ...)`:
- `DirectEnergyLoss`, `PerceptronLoss`, `HingeLoss` (`MarginLoss`), `LogLoss`, `ContrastiveLoss`, `GibbsNLLLoss`, `ContrastiveDivergenceLoss`
- Functional primitives: `ebm-energy-loss`, `ebm-perceptron-loss`, `ebm-hinge-loss` (`ebm-margin-loss`), `ebm-log-loss`, `ebm-contrastive-loss`, `ebm-nll-loss`, `ebm-cd-loss`.

```scheme
(define ebm     (JointEmbeddingEBM (Sequential (Linear 2 16) (ReLU) (Linear 16 8))
                                   (Embedding 3 8)
                                   (MSECost)))
(define disc    (DiscreteInfer ebm '(0 1 2) 'beta 1.0))
(define nll     (GibbsNLLLoss disc))
(define trainer (Trainer nll 'loss-fn 'model-loss 'optimizer "Adam" 'lr 0.03))
```

---

## 6. Examples Powered by `lib/nnlib`
- [examples/neural/oop_nn.scm](file:///home/yann/Projects/litorch/examples/neural/oop_nn.scm) — `Sequential` MLP learning XOR.
- [examples/neural/lenet_mnist.scm](file:///home/yann/Projects/litorch/examples/neural/lenet_mnist.scm) — Minimalist terminal `LeNet5` + `DataLoader` + `Trainer` printing per-epoch train/test loss and error rates.
- [examples/neural/lenet_mnist_gui.scm](file:///home/yann/Projects/litorch/examples/neural/lenet_mnist_gui.scm) — Full interactive Qt 6 hyperparameter dashboard for `LeNet5` on MNIST with Intel Arc `xpu` switching and OpenVINO inference.
- [examples/neural/gpt2_text.scm](file:///home/yann/Projects/litorch/examples/neural/gpt2_text.scm) — `CharTokenizer` + `GPT` + `CosineLRScheduler` + `Trainer` trained on Shakespeare text.
- [examples/neural/ebm_demo.scm](file:///home/yann/Projects/litorch/examples/neural/ebm_demo.scm) — Multi-modal continuous `EBM` (unit circle), discrete `JointEmbeddingEBM` (Gibbs NLL), and `LatentEBM`.
- [examples/neural/ctp_jepa_demo.scm](file:///home/yann/Projects/litorch/examples/neural/ctp_jepa_demo.scm) — Self-supervised `CTPJEPA` (EMA + `CausalTransformerPredictor` + VICReg + linear probe) and `ActionConditionedCTPJepa` latent-space MPC / CEM planning.
- [examples/neural/associative_memory_demo.scm](file:///home/yann/Projects/litorch/examples/neural/associative_memory_demo.scm) — Differentiable `AssociativeMemory` with configurable similarities/normalizations, autograd training, and 50k-slot FAISS top-$m$ retrieval benchmark.
- [examples/neural/imagenet_train.scm](file:///home/yann/Projects/litorch/examples/neural/imagenet_train.scm) — Streaming ImageNet-1k Parquet trainer & evaluator (`ResNet18/34/50`, `ResNeXt50`, `ConvNeXtTiny`, `ViTTiny`, `MobileNetV2`, `VGG11`) with automatic Intel Arc `xpu` acceleration and Top-1/Top-5 metrics.
- [examples/neural/imagenet_retrieval_demo.scm](file:///home/yann/Projects/litorch/examples/neural/imagenet_retrieval_demo.scm) — ImageNet-1k `ResNet18` visual embedding extraction, FAISS `Flat`/`HNSW32` retrieval, differentiable `AssociativeMemory` metric learning, and visual contact-sheet PNG output.

---

## 7. Differentiable Key-Value Associative Memory (`lib/nnlib/memory.scm`)

`AssociativeMemory` (alias `KeyValueMemory`, subclass of `Module`) computes:

$$y = \sum_{i \in \mathcal{S}(q)} a_i \, v_i, \qquad a_i = \mathcal{N}\!\left(\frac{s(q, k_i)}{\tau}\right)$$

- **Constructors**:
  - `(AssociativeMemory num-slots key-dim value-dim [opts...])` — parametric trainable memory slots
  - `(AssociativeMemory 'from-tensors keys values [opts...])` — initialize from existing `[N, Dk]` / `[N, Dv]` tensors
- **Configurable similarity (`'similarity`)**: `'scaled-dot` (default), `'dot`, `'cosine`, `'neg-l2` (`'l2`/`'euclidean`), `'neg-l2-sq`, `'rbf` (`'gaussian`, with `'sigma`), `'neg-l1` (`'l1`/`'manhattan`), or any custom Scheme function `(lambda (q k) -> scores)`.
- **Configurable normalization (`'normalization`)**: `'softmax` (default), `'sparsemax`, `'entmax15`, `'l1` (`'relu-l1`/`'sum`), `'abs-l1`, `'l2`, `'sigmoid`, `'sigmoid-l1`, `'hardmax` (STE 1-hot), `'none`, or any custom function `(lambda (scores) -> weights)`.
- **Large-scale top-$m$ FAISS retrieval**: pass `'top-m m` (plus `'faiss-factory "HNSW32"`, `"IVF128,Flat"`, `"Flat"`, etc., `'faiss-nprobe`, `'faiss-ef-search`, `'sync-every`). Candidate indices are found via Meta FAISS, then gathered from the live PyTorch `keys` and `values` tensors via `nn-embedding` and re-scored in PyTorch so exact autograd flows through queries, retrieved keys, retrieved values, and optional learnable temperature (`'learnable-temp #t`).
- **Dynamic memory & inspection**: `(mem 'retrieve q)` (returns `dict('output, 'weights, 'scores, 'indices)`), `(mem 'energy q)` (Modern Hopfield energy), `(mem 'set-memory! K V)`, `(mem 'append! K V)` (incremental FAISS add), `(mem 'write! idx K V)`, `(mem 'clear!)`, `(mem 'rebuild-index!)`, plus stateless external queries `(mem q ext-keys ext-values)`.

```scheme
(import "nnlib")

(define mem (AssociativeMemory 50000 64 32
              'similarity 'cosine
              'normalization 'entmax15
              'temperature 0.2
              'learnable-temp #t
              'top-m 32
              'faiss-factory "HNSW32"
              'sync-every 20))

(define y (mem (tensor-randn '(16 64)))) ; [16, 32], fully differentiable!
```

---

## Causal Temporal JEPA (`lib/nnlib/jepa.scm`)

A **CTP-JEPA** places a strictly causal auto-regressive predictor in the latent space of a temporal encoder, trained with non-contrastive embedding-space prediction energy and anti-collapse regularization (EMA target encoder, VICReg, or SIGReg):

```text
Module
├── JEPAEncoder                     ([B, T, ...] -> [B, T, D])
│   ├── MLPEncoder                  (vector sequences)
│   ├── Conv2DEncoder               (video / image sequences)
│   └── PatchViTEncoder             (patchified ViT video encoder)
├── CausalPredictor                 (causal P(s_{<=t}, [a], [z]) -> s_hat_{t+1} + rollout)
│   ├── CausalTransformerPredictor  (Pre-LN GPT-2 / RMSNorm / SwiGLU causal Transformer)
│   ├── CausalGRUPredictor          (recurrent GRU predictor with O(1) step-state)
│   └── CausalConvPredictor         (dilated causal 1D ConvNet)
├── EBM
│   └── CTPJEPA                     (EMA/shared target, 1-step & k-step AR loss, VICReg/SIGReg)
│       ├── ActionConditionedCTPJepa (world model + gradient MPC `plan` & `plan-cem`)
│       └── LatentCTPJepa           (stochastic / multimodal futures with latent `z*` inference)
└── HierarchicalCTPJepa             (multi-timescale H-JEPA with temporal striding)
```

- **Losses & Utilities**: `jepa-prediction-loss` (`'l2`, `'l1`, `'smooth-l1`, `'cosine`), `vicreg-variance-loss`, `vicreg-covariance-loss`, `vicreg-loss`, `sigreg-loss`, `ema-copy!`, `ema-update!`, `cosine-ema-momentum`.
- **Key `CTPJEPA` methods**: `encode`, `encode-target`, `predict`, `rollout`, `energy`, `loss`, `loss-dict`, `update-target!`, `train-step!`.


---

## 8. Hugging Face Pretrained Checkpoints & Safetensors (`lib/nnlib/hub.scm`)

`lib/nnlib/hub.scm` includes a zero-dependency **native C++17 `.safetensors` reader** (`safetensors-keys`, `safetensors-load`, `safetensors-load-tensor`), a Hugging Face Hub downloader (`hf-download`), and exact weight mappers for LiTorch's built-in vision models (`hf-load-resnet!`, `hf-load-convnext!`, `hf-load-vit!`, and one-line `hf-load-pretrained`):

```scheme
(import "nnlib")

;; Download & load pretrained ImageNet-1k checkpoints onto Intel Arc XPU (or CPU)
(define rn  (hf-load-pretrained 'resnet18      'device 'xpu)) ; timm/resnet18.a1_in1k (~72% Top-1)
(define cnx (hf-load-pretrained 'convnext-tiny 'device 'xpu)) ; timm/convnext_tiny.fb_in22k_ft_in1k (~82% Top-1)
(define vit (hf-load-pretrained 'vit-tiny      'device 'xpu)) ; timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k (~78% Top-1)

;; Transfer learning: keep pretrained backbone, fresh 10-class classifier head
(define ft  (hf-load-pretrained 'resnet18 'num-classes 10 'device 'xpu 'eval? #f))

;; Re-normalize ImageNet-normalized inputs for ViT augreg ([-1, 1] mean=0.5, std=0.5)
(define logits (vit (hf-renormalize-from-imagenet x 'vit-tiny)))
```

Supported presets (`(hf-list-pretrained)`): `'resnet18`, `'resnet34`, `'resnet50`, `'resnet101`, `'resnext50`, `'resnext101`, `'convnext-tiny`, `'convnext-small`, `'convnext-base`, `'vit-tiny`, `'vit-small`, `'vit-base`.
