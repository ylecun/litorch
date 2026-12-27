# LiTorch: A 3-Minute Teaser for Python & PyTorch Developers

> *New to Lisp/Scheme or automatic differentiation? Start with the **[Friendly Guided Tour](teaser_general.md)** first.*

**Love PyTorch's tensor engine, but tired of hitting Python's ceiling?**

Every PyTorch researcher eventually runs into the same walls: slow Python loops and the GIL, `pybind11`/`CMake` boilerplate just to write one fast custom kernel, opaque `torch.compile` graph breaks, GUIs that freeze your REPL, and `Ctrl-C` killing a 20-minute training run instead of letting you inspect and fix it live.

**LiTorch** eliminates those walls while keeping the full power of **PyTorch (`libtorch`)** underneath. Inspired by [Lush](https://lush.sourceforge.net/) (*Lisp Universal Shell*), it pairs a fast bytecode-compiled Scheme & OOP runtime with an on-the-fly **C++17 compiler**, **homoiconic metaprogramming**, **deterministic O(1) memory management**, and a **non-blocking live REPL & IDE**—running natively on CPU, **Intel Arc XPU**, **NVIDIA CUDA**, **Apple Silicon MPS**, and **OpenVINO NPU**.

Run the live 5-second tour right now:

```bash
./litorch examples/core/teaser.scm
```

---

## At a Glance: Python + PyTorch vs. LiTorch

| What You Care About | Python + PyTorch | LiTorch |
|---|---|---|
| **Tensor & Autograd Engine** | `libtorch` (CPU / CUDA / XPU / MPS) | **Same `libtorch`**, zero Python wrapper overhead, deterministic O(1) tensor deallocation |
| **Syntax & Ergonomics** | `x[1:4, ::-1]`, `W @ x + b`, `import nnlib as nn` | **All of it built in**: `(M [1:4, ::-1])`, `{W @ x + b}`, `(import "nnlib" as 'nn)`, `nn.Linear`, `x.shape` |
| **Custom C++17 / Autograd Kernels** | Separate `.cpp` + `setup.py` + `pybind11` + build step | **Inline in the same `.scm` file**: `define-native`, `c-inline`, `define-native-autograd` (`g++/clang++ -O3 -march=native`, content-hashed cache) |
| **Loops, Data & CPU Speed** | Slow CPython loops + GIL | Bytecode VM (faster than CPython) + ~65–75× C++17 native tier + zero-GIL C++17 `PrefetchDataLoader` |
| **Compiler Passes & Shape Checks** | Brittle `ast` / `torch.fx` tracing & graph breaks | **Homoiconic (code = lists)**: algebraic fusion (`dl_opt`), **Z3 static shape proofs** (`shape_verify`), zero-tape source-to-source AD (`ad_compile`) |
| **Live GUIs & Hot-Patching** | `plt.show()` blocks the REPL; restart to reload classes | **Non-blocking REPL + Qt 6 IDE**: GUIs, 3D scenes, MuJoCo, and audio stay live; redefine methods on running instances |
| **Debugging Mid-Run** | `Ctrl-C` aborts with `KeyboardInterrupt`; limited `pdb` | **`Ctrl-C` / `(break)` pauses in place** with the full REPL in that lexical frame—mutate locals, plot tensors, hot-patch, `:c` to resume |
| **Interoperability** | Existing PyTorch models & Hugging Face weights | **100% local bidirectional `torch->litorch` / `litorch->torch` translators** + native C++17 Hugging Face `.safetensors` loader |

---

## 1. Familiar PyTorch Ergonomics — Zero Friction

You don't have to give up readable math, NumPy slicing, or Python-style module namespaces to get Lisp's superpowers:

```scheme
(import "nnlib" as 'nn)

(define W (tensor '((1.0 -2.0) (0.5 3.0)) 'requires-grad #t))
(define x (tensor '((2.0) (-1.0))))
(define b (tensor '((0.5) (-0.5))))

;; Curly-brace {infix} expands at compile time to pure PyTorch ops:
(define y    {W @ x + b})
(define loss {(y ** 2).sum()})
(loss.backward!)

(println "y =" y "  dL/dW =" W.grad)

;; Full PyTorch / NumPy bracket slicing:
(define M ((tensor-arange 24) 'reshape '(6 4)))
(M [1:4, 1:3])      ; 3x2 submatrix
(M [::-1, -1])      ; last column, reversed

;; PyTorch-style OOP modules & one-line Hugging Face .safetensors checkpoints:
(define net (nn.Sequential (nn.Linear 4 16) (nn.GELU) (nn.Linear 16 2)))
(define convnext (nn.hf-load-pretrained 'convnext-tiny 'device (torch-default-device)))
```

Already have PyTorch code? Translate it locally (offline, no LLM needed) in either direction—or evaluate a PyTorch snippet directly in the REPL:

```scheme
(import "translate")
(println (torch->litorch "class Net(nn.Module):\n  def __init__(self): super().__init__(); self.fc = nn.Linear(8, 2)\n  def forward(self, x): return F.relu(self.fc(x))"))
```

---

## 2. Escape the Two-Language Problem: VM + Inline C++17 Autograd

In Python, prototyping happens in one language and performance kernels happen in another. In LiTorch, **both live in the same file**:

- **Tier 1 (Automatic Bytecode VM)**: Every `lambda`, `define`, and method compiles automatically to a direct-threaded stack VM (already faster than CPython 3.13 on pure loops & recursion), backed by a **deterministic O(1) reference-counted GC** (tensors release VRAM/RAM the instant they go out of scope).
- **Tier 2 (Lush-Style Native C++17)**: Tag a function with `define-native` or `define-native-autograd` (or drop raw ATen C++ inside `(c-inline "...")`). LiTorch transpiles it to C++17, compiles with `-O3 -march=native` (+ OpenMP), and caches the `.so` by content hash:

```scheme
;; Compiled once via g++/clang++ -O3 -march=native (~75x faster than Python):
(define-native (fib-native (n int64) -> int64)
  (if (<= n 1) n (+ (fib-native (- n 1)) (fib-native (- n 2)))))

;; Or embed raw inline C++17 directly inside the same file (Scheme `n` -> `v_n`, `a` -> `v_a`):
(define-native (fib-cpp (n int64) -> int64)
  (let (((a int64) 0))
    (c-inline "
      int64_t b = 1;
      for (int64_t i = 0; i < v_n; ++i) {
        int64_t tmp = v_a + b;
        v_a = b;
        b = tmp;
      }")
    a))

;; Custom differentiable PyTorch torch::autograd::Function — zero setup.py / pybind11!
(define-native-autograd (fast-cube (x tensor) -> tensor)
  "Compute y = x^3 with a fused C++17 forward and backward pass."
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
```

---

## 3. Batteries-Included Deep Learning Library (`lib/nnlib`)

[`lib/nnlib`](nnlib.md) gives you a complete PyTorch-style OOP deep learning stack—with automatic field-based parameter, buffer, and submodule discovery, callable modules, and zero Python overhead:

- **Layers, Norms & Attention**: `Sequential`, `ModuleList`, `Residual`, `Linear`, `Conv1d`/`Conv2d`/`Conv3d`, `ConvTranspose2d`, `Embedding`, `Dropout`, `LayerNorm`, `RMSNorm`, `BatchNorm1d`/`2d`, `GroupNorm`, `MultiHeadAttention`, `CausalSelfAttention`, `SwiGLUMLP`, and `TransformerBlock` (with automatic Triton GPU dispatch for `RMSNorm` and `SwiGLUMLP`).
- **Built-in Model Zoo & Pretrained Hub**: `LeNet5`, `ResNet18/34/50/101`, `ResNeXt`, `ConvNeXt`, `ViT`, `MobileNetV2`, `VGG`, `UNet`, `MLPMixer`, and `GPT`—plus a native C++17 `.safetensors` reader/writer and one-line Hugging Face downloads (`nn.hf-load-pretrained`).
- **Unified `Trainer` & Multi-Threaded `DataLoader`**: Hardware-aware `fit!` / `fit-steps!` loops with AMP mixed precision (`'amp`), gradient accumulation (`'grad-accum`), `CosineLRScheduler`, gradient clipping, zero-GIL C++17 `DataLoader` (`'num-workers`), single-file `.safetensors` checkpoints, and live mid-run hyperparameter updates (`set-lr!`, `set-optimizer!`).
- **Energy-Based Models, Memory, JEPA, Diffusion & Implicit Layers**: First-class modular `EBM`s & `Inferencer`s (`GDInfer`, `AdamInfer`, `LangevinInfer`, `ConstrainedInfer`) and differentiable `AssociativeMemory` inside `lib/nnlib`, complemented by bundled packages for **JEPA world models** ([`packages/jepa`](jepa.md)), **Diffusion & Flow Matching** ([`packages/diffusion`](diffusion.md)), and **$O(1)$-memory Implicit Fixed-Point Dynamics** ([`packages/fixedpoint`](fixedpoint.md)).

```scheme
(import "nnlib" as 'nn)

;; Define a custom PyTorch-style Module (parameters, to!, train!, eval! are discovered automatically)
(define-class MiniResNet (nn.Module)
  (fields stem b1 b2 head)
  (constructor (num-classes)
    (setq stem (nn.Sequential (nn.Conv2d 3 16 3 1 1 'bias #f) (nn.BatchNorm2d 16) (nn.ReLU))
          b1   (nn.ResBlock2d 16 16 1)
          b2   (nn.ResBlock2d 16 32 2)
          head (nn.Sequential (nn.AdaptiveAvgPool2d '(1 1)) (nn.Flatten 1) (nn.Linear 32 num-classes))))
  (method (forward x) (head (b2 (b1 (stem x))))))

;; Train on CPU / Intel Arc XPU / NVIDIA CUDA / Apple MPS with AMP & gradient clipping:
(define trainer
  (nn.Trainer (MiniResNet 10)
    'loss-fn   nn.cross-entropy
    'metric-fn nn.classification-accuracy
    'optimizer "AdamW"  'lr 1e-3  'grad-clip 1.0
    'device    (torch-default-device)))
(trainer 'fit! train-dl 5 val-dl)

;; Or load pretrained Hugging Face .safetensors weights in one line:
(define backbone (nn.hf-load-pretrained 'convnext-tiny 'device (torch-default-device)))
```

See the full **[`lib/nnlib` Reference](nnlib.md)** (and the bundled guides for [JEPA](jepa.md), [Diffusion & Flow Matching](diffusion.md), and [Implicit Fixed-Point Dynamics](fixedpoint.md)).

---

## 4. Homoiconicity (Code = Data): Macros & a Self-Hosted DL Compiler

In Python, code is text; building a compiler pass means fighting `ast`, bytecode hooks, or `torch.compile` graph breaks. In LiTorch, **code is ordinary S-expression lists**, so compile-time macros and compiler passes are first-class user libraries.

LiTorch's own `{infix}` math, `[slice]` syntax, algebraic `match`, and `dwim` are all written as Lisp macros—and the bundled **Homoiconic Deep Learning Compiler Suite** ([docs/dl_compiler.md](dl_compiler.md)) and **Zero-Python AOT Triton GPU Kernels** ([docs/triton.md](triton.md)) give you four superpowers in pure LiTorch:

```scheme
(import "dl_opt")        ; Algebraic rewrites, DP MatMul, CSE, C++17 / Triton kernel fusion
(import "shape_verify")  ; Microsoft Z3 static symbolic tensor shape verifier
(import "ad_compile")    ; Source-to-source Reverse (VJP) & Forward (JVP) -> OpenMP C++17
(import "triton")        ; Zero-Python AOT Triton GPU kernels (Apple Metal/MPS, Intel XPU SPIR-V & NVIDIA CUDA)

;; 1. Automatically fuse elementwise ops into 1 C++17 or Triton GPU autograd kernel:
(define-optimized (fused-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 y)))

;; 2. Prove a CNN is shape-safe for ALL B > 0 and H, W >= 4 BEFORE allocating a tensor—
;;    or run Z3 backwards to synthesize a valid input shape for LeNet!
(verify-model-shapes my-cnn '(B 3 H W) '((>= H 4) (>= W 4)))
(solve-valid-input-shape lenet '(B 3 H W) '((= B 4) (= H W) (<= H 64)))

;; 3. Compile an expression's exact Reverse-Mode VJP to a zero-tape native C++17 kernel:
(define-native-vjp (rosen-vg (x double) (y double))
  (let* ((a (- 1.0 x)) (b (- y (* x x))))
    (+ (* a a) (* 100.0 (* b b)))))

;; 4. Zero-Python AOT Triton GPU kernels: 1-line inline fusion & ready-made fused GPU ops:
(define y (triton-map (lambda (u bias s) (+ (* s (nn-silu u)) bias)) x bias 0.5))
(define h (triton-rmsnorm x weight 1e-6))   ; fused fwd + backward on MPS/XPU/CUDA (auto-used by nn.RMSNorm)
```

With [**`packages/triton`**](triton.md), kernels written in LiTorch's homoiconic S-expression DSL (or fused automatically via `triton-map`, `triton-fuse`, or `define-optimized`) compile Ahead-of-Time once into cached Apple Metal shaders (`.metal` on Apple Silicon MPS, with zero Python even on cache misses), SPIR-V (Intel Arc XPU), or CUBIN/PTX (NVIDIA CUDA) binaries and launch straight onto PyTorch's active GPU stream with **zero Python at runtime**—while `lib/nnlib` layers like `RMSNorm` and `SwiGLUMLP` dispatch to fused Triton kernels automatically on GPU. See **[Zero-Python AOT Triton GPU Kernels (`docs/triton.md`)](triton.md)** for full details and benchmarks.

More broadly, having **homoiconicity (mastery over discrete program structure)** and **PyTorch autograd (mastery over continuous parameters)** operate on the exact same representation enables differentiable program synthesis (mutating executable S-expressions while fitting continuous weights via gradient descent), hybrid symbolic–numeric AD and implicit-differentiation macros, counterexample-guided verification-in-the-loop training with Z3/Lean, self-modifying architectures, macro-compiled probabilistic programming, and closed-loop code/proof world models — see **[Why Homoiconicity + Autograd? Superpowers Unlocked](homoiconicity_autograd.md)** for runnable examples.

---

## 5. True Live Interactivity: Qt 6 GUIs, Matplotlib-Style Plotting, Non-Blocking REPL & Debugger

LiTorch ships with a native **Qt 6 OOP GUI toolkit** ([`packages/gui`](gui.md)) and a **Matplotlib-style 2D/3D scientific plotting library** ([`packages/plot`](plot.md)) whose windows **never block your REPL**:

- **Qt 6 GUI & Matplotlib-style plotting (`packages/gui`, `packages/plot`)**: Build interactive dashboards (`Window`, `VBox`/`HBox`/`Grid`, `Slider`, `Button`, 60 FPS `Timer`, direct PyTorch tensor `Canvas`) or call familiar `pyplot` / `Figure`/`Axes` plotting APIs (`plot`, `scatter`, `hist`, `imshow`, `heatmap`, `contourf`, `quiver`, 3D surfaces, PNG & pure-vector SVG export) right from your scripts or REPL:
  ```scheme
  (import "plot" as 'plt)
  (define fig-ax (plt.subplots 1 1))
  (define ax (cadr fig-ax))
  (ax 'plot (tensor-linspace 0 6.28 200) (sin (tensor-linspace 0 6.28 200)) 'label "sin(x)")
  (ax 'legend)
  (plt.show)   ; opens an interactive Qt 6 plot window while your REPL stays live!
  ```

  ![LiTorch Matplotlib-Style Plotting Gallery](assets/tutorial-plot-gallery.png)
  *`examples/gui-plotting/plot_gallery_demo.scm`: multi-panel 2D/3D scientific figures rendered natively with `packages/plot` (interactive Qt 6 viewer, PNG, and vector SVG).*
- **Live GUI multiplexing**: Load a Qt 6 neural network training dashboard, an interactive diffusion/attractor studio, or a live tensor visualizer—and keep typing in the REPL while it runs:
  ```scheme
  litorch> (load "examples/deep-learning/lenet_mnist_gui.scm")
  litorch> (dash 'set-lr! 0.0005)              ; tweak training live from the REPL!
  ```

  ![LeNet-5 MNIST Live Training & Hyperparameter Dashboard](assets/teaser-lenet-mnist-gui.png)
  *`examples/deep-learning/lenet_mnist_gui.scm`: live Train/Test curves, test predictions, learned Conv1 5×5 filters, an interactive mouse digit drawing pad, and live hyperparameter controls—all staying responsive while you keep typing in the REPL.*
- **Hot-patch running objects**: Redefine a method with `(define-method (MyModel forward x) ...)` and every existing instance immediately picks up the new behavior—without restarting or losing trained weights.
- **LiTorch is its own debugger**: Hit **`Ctrl-C`** during a training loop or drop `(break)` anywhere. Instead of crashing with `KeyboardInterrupt`, LiTorch pauses **inside that exact lexical frame** (`break[1]>`), giving you the entire language to inspect `:locals` / `:bt`, plot activations, mutate variables (`(setq lr 1e-4)`), hot-patch a buggy method, and type `:c` to resume seamlessly.
- **Self-hosted Qt 6 IDE**: Run `./scripts/litorch-ide` for a split-pane editor with **Emacs / Standard / Vim** modes, live paren matching, integrated REPL, Inspector, and PyTorch/NL Translator.

---

## 6. Research Batteries Included — All Bridged to PyTorch

Beyond core PyTorch layers (`lib/nnlib`: `ResNet`, `ConvNeXt`, `ViT`, `GPT`, modular `EBM`s, `Trainer` with AMP & `.safetensors` checkpoints), the core repository bundles an integrated suite of differentiable, symbolic, and systems packages—and connects cleanly to a broader ecosystem via `./lipip`:

- **World Models, Generative Models & Differentiable Memory** ([`packages/jepa`](jepa.md), [`packages/diffusion`](diffusion.md), [`packages/fixedpoint`](fixedpoint.md), `lib/nnlib`): Principled JEPA hierarchy (`XPJEPA`, `CTPJEPA`, `HierarchicalJEPA`), unified EBM-based Diffusion / Score Matching / Flow Matching / Consistency models, $O(1)$-memory implicit fixed-point layers (Almeida–Pineda–LeCun RBP, DEQ, monDEQ, Amos OptNet), and differentiable key-value `AssociativeMemory` (exact PyTorch out of the box, with optional FAISS ANN acceleration once `faiss` is installed):
  ```scheme
  (import "nnlib")
  (define mem (AssociativeMemory 4096 64 32
                'similarity 'cosine 'normalization 'entmax15
                'learnable-temp #t 'top-m 32 'use-faiss #f))
  (define y (mem (tensor-randn '(16 64))))
  ```
- **Symbolic Algebra, Z3 SMT, Tracing & Translators** ([`packages/sym`](advanced_libraries.md), [`packages/z3`](advanced_libraries.md), [`packages/trace`](tracing.md), [`packages/dwim`](translators.md), [`packages/translate`](translators.md)): Symbolic calculus → fused C++17 autograd kernels, Microsoft Z3 SMT theorem proving & static tensor shape verification, zero-overhead C++ VM execution tracing for Code World Models, compile-time `dwim` synthesis, and 100% local offline PyTorch ↔ LiTorch AST translators.
- **Audio & Video Interfaces** ([`lib/audio.scm`](audio.md), [`lib/video.scm`](video.md)):
  - **Video & Live Camera (`lib/video.scm`)**: Low-latency V4L2 (Linux) and AVFoundation (macOS) live webcam capture (`Camera`) plus native FFmpeg `VideoReader` / `VideoWriter` decoding `.mp4`/`.mkv`/`.webm`/`rtsp://` streams directly into PyTorch `[H, W, 3]` or `[T, 3, H, W]` tensors (CPU, XPU, CUDA, MPS) and encoding tensors back to H.264 video.
  - **Audio & Speech DSP (`lib/audio.scm`)**: Dependency-free binary WAV I/O (`audio-load`/`audio-save!`), playback, FIR/IIR RBJ biquad filters, STFT/ISTFT, Mel/MFCC spectrograms, differentiable Time-Domain Constant-Q Transform (`audio-cqt`), Cepstrum, Levinson-Durbin LPC & formants, YIN pitch tracking, TD-PSOLA, and Phase Vocoder pitch shifting.
  ```scheme
  (import "video") (import "audio")
  (define cam   (Camera "/dev/video0"))
  (define frame (cam.grab 'layout 'chw 'dtype 'float32 'device (torch-default-device)))  ; [3, H, W] Tensor on GPU!
  (define wav   (car (audio-load "speech.wav")))
  (define mel   (audio-mel-spectrogram wav 16000 1024 256 80))
  ```
- **Image Processing, Hardware Acceleration & POSIX/OS Shell** ([`lib/image.scm`](image.md), [`lib/openvino.scm`](accelerators.md), [`packages/os`](os.md), [`lib/remote.scm`](remote.md)): Tensor image processing (Canny, Harris, morphology, 2D FFT, SSIM), Intel OpenVINO NPU/GPU inference (`ov-export-module`), native C++17 POSIX & Lisp shell utilities (`Path`, safe `argv` `Process`/`run`, `sh-pipe`, sockets/HTTP, JSON/CSV/TOML), and `RemoteLiTorch` / `WorkerPool` binary-tensor RPC.
- **Remote Interactive Sessions & Cluster Monitor** ([`packages/remote_session`](remote_session.md)): Launch and control a remote LiTorch GPU session on an SSH workstation, Slurm HPC cluster, or TCP server directly from your **local Live REPL**, streaming live Qt 6 metric curves, 2D tensor/simulation frames, and interactive parameter sliders back to your laptop:
  ```scheme
  (import "remote_session" as 'rs)
  (define s (rs.connect 'host "user@gpu-box.lab.org" 'workdir "~/litorch" 'gpu 0))
  (s 'eval '(define x (tensor-randn '(4 4))))
  (define x-local (s 'get 'x))   ; zero-boilerplate binary PyTorch tensor transfer
  ```
- **Sibling Repositories with a Wide Variety of Packages (`./lipip`)**: Keep the core install lean while installing specialized domain suites on demand with LiTorch's built-in package manager **`./lipip`** (see [docs/packages.md](packages.md) and the full [Installable Package Catalog](package_catalog.md)):
  ```bash
  ./lipip list                                  # browse bundled & sibling packages
  ./lipip install optim faiss --sys-deps        # install individual packages (+ OS deps)
  ./lipip install gh:ylecun/litorch-modelzoo    # install an entire sibling repository bundle
  ```
  - **[`ylecun/litorch-math`](https://github.com/ylecun/litorch-math)** (13 packages): `nummath` (ODE/SDE/Neural ODE, quadrature, splines, special functions, wavelets, Kalman, Sinkhorn OT), `optim` (Strong-Wolfe CG, BFGS, L-BFGS, Newton-CG), `pde` (Spectral/FFT, Multigrid, FVM Euler, FEM, PINNs), `sat` (CDCL SAT/MaxSAT), `combopt` (MILP, QUBO/Ising, GW SDP), `graph`, `nevergrad`, `symreg` (GP + SINDy + EQL), `prob` (differentiable PPL: MAP/SVI/HMC), `gofai`, `lean` (Lean 4 tactic bridge), `proof_world_model`, and `faiss` (Meta FAISS vector search).
  - **[`ylecun/litorch-modelzoo`](https://github.com/ylecun/litorch-modelzoo)** (7 packages): `modelzoo` (unified hub/catalog), `llm` (Qwen3/MoE, Llama 3, Mistral, Gemma 2/3, Phi-3/4, DeepSeek-V3 MLA, Muse Glimmer, Nemotron-H/3, Mamba S6), `vision` (DINOv2/v3, CLIP/SigLIP, SAM, Depth Anything V2, V-JEPA 2), `vlm`, `speech`, `genmodels` (DiT, FLUX/SD3 MMDiT, VideoDiT), and `detection` (DETR, YOLOv8/11, Mask2Former).
  - **[`ylecun/litorch-cad`](https://github.com/ylecun/litorch-cad)** (3 packages): `gl3d` (Qt 6 + OpenGL 3.3 Core 3D viewer), `opencsg` (OpenCSG 1.8.2 solid modeling), and `cgal` (CGAL 6.x exact B-Rep CAD).
  - **[`ylecun/litorch-sim`](https://github.com/ylecun/litorch-sim)** (4 packages): `mujoco` (Google DeepMind MuJoCo robotics), `raylib` (raylib 5.5 2D/3D engine & arcade games), `control` (CEM, MPPI, Shooting MPC, iLQR), and `rl` (Bandits, Tabular RL, DQN, PPO, DDPG, TD3, SAC, MCTS).

---

## Where to Go Next

| Goal | Read This |
|---|---|
| **Learn LiTorch step by step from Python & PyTorch** | **[Complete LiTorch Tutorial (Python & PyTorch → LiTorch)](tutorial.md)** |
| **Build & explore the full manual** | **[Documentation Index & Build Guide](README.md)** |
| **Browse all 54 core & sibling packages** | **[Installable Package Catalog](package_catalog.md)** (`./lipip`) |
| **Launch the self-hosted IDE** | **[LiTorch IDE Guide](ide.md)** (`./scripts/litorch-ide`) |
| **Port existing PyTorch code** | **[PyTorch ↔ LiTorch Translators & DWIM](translators.md)** |
| **See homoiconic fusion, Z3 shapes, zero-tape AD & Triton GPU kernels** | **[Homoiconic DL Compiler Suite](dl_compiler.md)** · **[Zero-Python AOT Triton GPU Kernels](triton.md)** |
| **Optimize training & inference (MLP, ConvNet, Transformer, GPT)** | **[Performance & Optimization Guide](optimization_guide.md)** (Intel, Apple Silicon, NVIDIA & AMD playbooks) |
| **Run 36 core ready-to-use demos** | **[Examples Catalog](../examples/README.md)** |
