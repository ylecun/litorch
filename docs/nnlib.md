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
| [lib/nnlib/models.scm](file:///home/yann/Projects/litorch/lib/nnlib/models.scm) | `LeNet5`, `ResBlock2d`, `GPT` (`GPT2`) |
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

## 5. Energy-Based Models (`lib/nnlib/ebm.scm`)

Inspired by LeCun et al. (2006), *A Tutorial on Energy-Based Learning*, `lib/nnlib/ebm.scm` provides a generic `EBM` class hierarchy (all inheriting from `Module` and compatible with `Trainer`'s `'loss-fn 'model-loss`):

### Classes
- **`EBM`**: Generic Energy-Based Model mapping observed input(s) `x` (or `x1, ..., xk`, or none for unconditional $F(y)$) and candidate `y` to a scalar energy $F(x, y)$ (shape `[B]` or `[]`).
  - **Direct wrapping**: `(EBM energy-net-or-fn 'steps 50 'step-size 0.1 'y-shape '(2))`
  - **Subclassing**: subclass `EBM`, override `(energy x y)` (or `(energy x1 x2 ... y)`) and `(submodules)`.
  - **Inference** (`y* = argmin_y F(x, y)`):
    - `(ebm 'infer x ...)` / `(ebm 'infer-info x ...)` / `(ebm 'infer-multi obs-list ...)`
    - Continuous gradient-based minimization (`'mode 'gd`): supports momentum, Langevin noise (`'noise-std`), gradient clipping (`'grad-clip`), box clamping (`'y-min`/`'y-max`), custom projection (`'project-y`), early stopping (`'tol`), trajectory logging (`'return-trajectory #t`), and differentiable unrolled inference (`'create-graph? #t`). Uses `enable-grad` internally so inference works cleanly even inside `(no-grad ...)` evaluation blocks.
    - Discrete candidate-set minimization (`'mode 'discrete` / `'candidates`): evaluates `(ebm 'energies-over-candidates x cands)`, `(ebm 'gibbs-probs x cands [beta])`, and `(ebm 'free-energy x cands [beta])`.
    - Custom/analytic inference (`'mode 'custom` + `'infer-fn` or subclass override).
  - **Training loss**: `(ebm 'loss x y)` supports `'loss-type`: `'cd`, `'hinge`/`'margin`, `'log`, `'contrastive`, `'nll`, `'perceptron`, `'energy`, or a custom `(lambda (e-pos e-neg) -> loss)`.
- **`LatentEBM`** (subclass of `EBM`): Energy $E(x, y, z)$ with latent variable $z$. Provides `(infer-latent x y)`, free energy $F(x, y) = \min_z E(x, y, z)$ (or soft log-sum-exp free energy when `'z-beta` is set), and simultaneous joint inference `(infer-joint x ...)`.
- **`JointEmbeddingEBM`** (subclass of `EBM`): Siamese / JEPA-style architecture $F(x, y) = D(\text{predictor}(g_x(x)), g_y(y))$ supporting `'l2`, `'l1`, `'cosine`, `'dot`, or custom distance functions.

### Canonical Energy Loss Functionals
`ebm-energy-loss`, `ebm-perceptron-loss`, `ebm-hinge-loss` (`ebm-margin-loss`), `ebm-log-loss`, `ebm-contrastive-loss`, `ebm-nll-loss`, `ebm-cd-loss`.

---

## 6. Examples Powered by `lib/nnlib`
- [examples/oop_nn.scm](file:///home/yann/Projects/litorch/examples/oop_nn.scm) — `Sequential` MLP learning XOR.
- [examples/lenet_mnist.scm](file:///home/yann/Projects/litorch/examples/lenet_mnist.scm) — Minimalist terminal `LeNet5` + `DataLoader` + `Trainer` printing per-epoch train/test loss and error rates.
- [examples/lenet_mnist_gui.scm](file:///home/yann/Projects/litorch/examples/lenet_mnist_gui.scm) — Full interactive Qt 6 hyperparameter dashboard for `LeNet5` on MNIST with Intel Arc `xpu` switching and OpenVINO inference.
- [examples/gpt2_text.scm](file:///home/yann/Projects/litorch/examples/gpt2_text.scm) — `CharTokenizer` + `GPT` + `CosineLRScheduler` + `Trainer` trained on Shakespeare text.
- [examples/ebm_demo.scm](file:///home/yann/Projects/litorch/examples/ebm_demo.scm) — Multi-modal continuous `EBM` (unit circle), discrete `JointEmbeddingEBM` (Gibbs NLL), and `LatentEBM`.
