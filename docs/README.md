<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/litorch-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/litorch-logo-light.png">
    <img alt="LiTorch" src="assets/litorch-logo-light.png" width="180">
  </picture>
</p>

# LiTorch Documentation

**LiTorch** is a C++17 Scheme/OOP interpreter and two-tier compiler combining lexical scoping, an object/class system with dot-notation, a direct-threaded bytecode VM, a Lush-style C++17 transpiler (`define-native` & `define-native-autograd`), a C/C++ FFI, a first-class PyTorch (`libtorch`) `Tensor` backend, an interactive Qt 6 GUI toolkit & self-hosted IDE, built-in online documentation (`help`/`doc`/`apropos`), and a deterministic O(1) reference-counting garbage collector.

---

## Start Here

- **[Friendly Guided Tour (No Lisp or Autograd Needed)](teaser_general.md)** — Gentle walkthrough of Lisp syntax in 60 seconds, tensors, automatic differentiation from scratch, objects/packages, inline C++17 speed, and live interactivity.
- **[3-Minute Teaser for Python & PyTorch Developers](teaser.md)** — Core design pillars, side-by-side comparison with Python + PyTorch, and 5-second live tour (`./litorch examples/core/teaser.scm`).
- **[Complete LiTorch Tutorial (Python & PyTorch → LiTorch)](tutorial.md)** — Illustrated step-by-step guide for Python & PyTorch users with zero Scheme background: Part I covers REPL/IDE/Emacs, S-expressions, atoms/quotes, help, imports, prefix & `{infix}` math, lexical variables, bytecode VM vs Python speed, collections, tensors, loops, OOP & autograd, I/O, Python ↔ LiTorch table, transpiler, DWIM, homoiconicity/macros, live debugging (`(break)`/`Ctrl-C`), errors, live GUIs & plotting, `define-native`/`c-inline` speedups, and FFI; Parts II–III cover `lib/nnlib`, Hugging Face `.safetensors`, `define-native-autograd`, EBMs, Diffusion/Flow Matching, Fixed-Point RBP/DEQ, JEPA, FAISS, 3D, and modular audio.
- **[Why Homoiconicity + Autograd? Superpowers Unlocked](homoiconicity_autograd.md)** — Dedicated guide with runnable examples: model-as-IR AST rewriting, differentiable program synthesis, hybrid symbolic–numeric AD & zero-tape kernels, Z3 CEGIS verification-in-the-loop training, self-modifying graphs, probabilistic programming, and closed-loop execution tracing.
- **[Homoiconic Deep Learning Compiler Suite (`packages/dl_opt`, `packages/shape_verify`, `packages/ad_compile`)](dl_compiler.md)** — Algebraic graph fusion, Z3 static symbolic shape verification & backwards shape synthesis, and source-to-source OpenMP C++17 AD.
- **[Performance & Optimization Guide (Training, Inference & Hardware Playbooks)](optimization_guide.md)** — One-call hardware auto-tuning (`auto-tune-model` benchmarking PyTorch, AMP `bfloat16`/Hopper `FP8`, AOT Triton, CUDA Graphs, **OpenXLA/PJRT**, and OpenVINO), whole-graph `xla-compile-module`, measured benchmarks for MLP, ResNet-18, TransformerBlock, and GPT, `dl_opt`/`ad_compile`, OpenMP `parallel-for`, and `PrefetchDataLoader`, with dedicated playbooks for Intel, Apple Silicon, NVIDIA, and AMD hardware.
- **[Benchmarks: NVIDIA H200, Apple Silicon M5 & Intel Arc (`docs/benchmarks.md`)](benchmarks.md)** — Consolidated benchmarks comparing LiTorch AOT Triton (`.cubin` / `.metal` / `.spv`), OpenXLA / PJRT (`cuda` / 4×H200 Shardy NVLink / `mps`), CUDA Graphs (`auto-tune-model`), PyTorch Eager, and Python `torch.compile`.
- **[Examples Catalog (`examples/README.md`)](../examples/README.md)** — 35+ runnable demos organized by domain.
- **[Installable Package Catalog (`docs/package_catalog.md`)](package_catalog.md)** — Complete reference of all 55 built-in, bundled, and `./lipip`-installable packages (including all 4 official sibling repositories) with descriptions, aliases, system dependencies, and install commands.

---

## Part A — Core Language, Runtime & Standard Library (`lib/`)

Core runtime subsystems and standard libraries shipping directly in `lib/`.

### Core Language, Compiler & Runtime
1. **[Language & Standard Library Reference](language.md)** — Syntax, reader, data types, Scheme lexical binding, all special forms, macros, `{infix}` math (`lib/infix.scm`), pretty-printer (`lib/pretty.scm`), online documentation (`lib/docs.scm`), tail-call optimization, and standard builtins/prelude (`lib/prelude.scm`).
2. **[Object / Class System](oop.md)** — `define-class`, `define-method`, dot-notation (`obj.method`), single inheritance, constructors, `super`, direct field scope & `setq`, callable objects, and introspection.
3. **[Python-Style Module & Package System (`lib/pkg.scm` & `./lipip`)](packages.md)** — Isolated module namespaces (`(import "nnlib" as 'nn)`, `nn.Linear`, `from-import`, `export`, `module-dir`, `reload-module!`), core `lib/` vs. bundled `packages/`, and the `lipip` package manager.
4. **[Bytecode Compiler, Stack VM & Lush-Style C++17 Transpiler (`lib/compiler.scm`)](compiler.md)** — Automatic bytecode compilation, direct-threaded VM, `disassemble`, `define-native`, `define-native-module`, `define-native-autograd`, `c-inline`, zero-copy SIMD PyTorch tensor kernels, `c-source`, caching, and benchmarks.
5. **[C & C++ Foreign Function Interface (FFI)](ffi.md)** — Dynamic `dlopen`/`libffi` calls, variadic C functions, raw memory, Lisp-to-C callbacks, zero-copy tensor pointers, and native C++ extensions (`include/litorch_ffi.hpp`).
6. **[Reference-Counted Garbage Collector & Internals](gc.md)** — Tagged `Val` layout, immediate O(1) reclamation, iterative free worklist, Bacon-Rajan cycle collection, profiling, and C++ architecture.
7. **[Pattern Matching & Deep Learning Systems (`lib/match.scm`, `lib/data.scm`, `lib/profile.scm`)](systems.md)** — Algebraic `match` (including tensor shape/dtype patterns), zero-GIL multi-threaded C++17 `PrefetchDataLoader`, mixed-precision `with-autocast`, OpenMP `parallel-for`, `WorkerPool` collectives, and VM/model/memory profiling.

### Standard Libraries (`lib/`)
8. **[PyTorch Tensor & Deep Learning Reference](tensors.md)** — Tensor creation, OOP method dispatch, `[slice]` indexing, shape ops, math, linear algebra, FFT, `nn` functional layers/losses, autograd, optimizers, and serialization.
9. **[`lib/nnlib` Neural Network Module Library](nnlib.md)** — Composable OOP deep learning modules (`Module`, `Sequential`, `ModuleList`, `Residual`, `Linear`, `Conv1d`/`Conv2D`/`Conv3D`, `LayerNorm`, `RMSNorm`, `BatchNorm`, `GroupNorm`, `MultiHeadAttention`, `CausalSelfAttention`, `SwiGLUMLP`, `TransformerBlock`, `LeNet5`, `ResNet`, `ConvNeXt`, `ViT`, `GPT`/`GPT2`, `EBM`, `CTPJEPA`, `AssociativeMemory`, Hugging Face `.safetensors` Hub, `Trainer`).
10. **[Hardware Acceleration & OpenVINO (`lib/openvino.scm`)](accelerators.md)** — `torch-config`, `oneDNN`/`MKL`, switchable Intel Arc GPU (`USE_XPU=1`) builds, Apple Silicon **MPS**, CUDA, and the optional OpenVINO C++ extension (`make openvino`) for NPU/GPU/CPU inference.
11. **[Tensor Image Processing Library (`lib/image.scm`)](image.md)** — PyTorch-tensor-backed image I/O, color spaces, tone/histograms/Otsu/equalization, differentiable warping (`rotate`, `affine`, `warp-perspective`), convolution, bilateral/median denoising, Sobel/Canny/Harris, morphology, 2D FFT filtering, and SSIM/PSNR metrics.
12. **[Live Camera (V4L2 / AVFoundation) & FFmpeg Video I/O (`lib/video.scm`)](video.md)** — Low-latency Linux V4L2 and macOS AVFoundation camera capture (`Camera`, hardware controls) plus native FFmpeg video file/stream decoding & encoding (`VideoReader`, `VideoWriter`) directly to/from PyTorch Tensors (`[H, W, 3]` / `[T, 3, H, W]`).
13. **[Audio & Speech DSP Library (`lib/audio.scm`)](audio.md)** — Binary WAV I/O, FIR/IIR/RBJ biquads, STFT/ISTFT, Mel/MFCC, Time-Domain Constant-Q Transform (`nn-conv1d`), Real/Power/Complex Cepstrum, Levinson-Durbin LPC & formants, YIN pitch tracking, TD-PSOLA, Phase Vocoder, pitch shifting, and effects.
14. **[Remote Interpreters & Parallel RPC (`lib/remote.scm`)](remote.md)** — Lush-style `RemoteLiTorch` and `WorkerPool` over local pipes, SSH, and TCP (`--worker`, `--serve`) with bit-exact binary PyTorch `Tensor` serialization, async RPC, and collective ops (`all-reduce`, `broadcast`).

---

## Part B — Bundled Core Packages (`packages/`, managed via `./lipip`)

Self-contained core packages organized under `packages/` with `package.scm` manifests and registered in [`packages/registry.scm`](../packages/registry.scm). Every bundled package is immediately importable (`(import "<name>")` or `(import "<name>" as 'alias)`) and manageable via `./lipip`.

### Deep Learning
15. **[Energy-Based Models Tutorial (`lib/nnlib/ebm.scm`)](ebm.md)** — Complete EBM tutorial with architecture diagrams and runnable examples: `Cost`/`Constraints`, `RegressorEBM`, `JointEmbeddingEBM`, `SiameseEBM`, `MLPEBM`, `SumEBM`, latent-variable `MinEBM`/`FreeEnergyEBM`, all 7 `EBMLoss` objectives, and polymorphic/constrained `Inferencer` containers (`LBFGSInfer`, `GDInfer`, `LangevinInfer`, `DiscreteInfer`, `CEMInfer`, `ConstrainedInfer`).
16. **[JEPA, CTP-JEPA & Hierarchical JEPA (`packages/jepa`)](jepa.md)** — Complete Joint-Embedding Predictive Architecture library: Standard `JEPA`, `MaskedJEPA` (I-JEPA), `CTPJEPA`, `ActionConditionedJEPA` with GD-MPC & exp-weighted CEM planning, Multi-Timescale `HierarchicalJEPA` with top-down subgoal conditioning & coarse-to-fine planning, **SVReg**, **Slow-SVReg** & **`GatedResidualPredictor`** (arXiv:2611.35007), VICReg, SIGReg, Barlow Twins, and Content–Geometry diagnostics.
17. **[Diffusion, Score-Based, Flow Matching, Consistency & DAE (`packages/diffusion`)](diffusion.md)** — Unified `VectorFieldEBM < EBM` generative modeling library bridging scalar EBMs (`EnergyGradientEBM`, `DenoisingScoreMatchingLoss`, `SlicedScoreMatchingLoss`) with direct vector-field models: `DenoisingAutoencoder` (Tweedie score & manifold energy), `ScoreModel` (NCSN + Annealed Langevin), `DDPM`/`DDIM` (cosine/linear/quadratic/sigmoid, `eps`/`x0`/`v`-prediction, CFG, `DDIMInfer`), `EDMDiffusion` (Karras preconditioning + Heun ODE/churn), `FlowMatching` (Rectified Flow, OT-CFM, Trig/VP, Euler/Midpoint/Heun/RK4, Reflow, continuous `log-prob`), `ConsistencyModel` (1-step & multistep), `EMAWeights`, `TimeCondMLP`, and `TimeCondUNet2d`.
18. **[Implicit Fixed-Point Dynamics, RBP, DEQ & OptNet (`packages/fixedpoint`)](fixedpoint.md)** — Constant $O(1)$-memory implicit differentiation for general non-conservative dynamical systems (Almeida 1987, Pineda 1987, LeCun 1988, Bai et al. 2019 DEQ, Winston & Kolter 2020 monDEQ, Amos OptNet) via native `autograd-function`: Picard/Anderson/Broyden/RK4-ODE forward solvers, matrix-free RBP/Anderson/GMRES/BiCGSTAB/Exact/JFB/Phantom adjoints, `AlmeidaPinedaRNN`, `DEQLayer`, `MonotoneDEQ`, `AttractorMemory`, differentiable box/simplex/QP `ImplicitOptLayer`, `EnergyFixedPoint` bilevel EBM bridge, and Jacobian/spectral-radius stability diagnostics.

### Homoiconic DL Compiler, Symbolic AI, Reasoning & World Models
18. **[Homoiconic Deep Learning Compiler Suite (`packages/dl_opt`, `packages/shape_verify`, `packages/ad_compile`)](dl_compiler.md)** — Algebraic/numerical DL graph rewrites, optimal DP MatMul parenthesization, CSE, automatic C++17 autograd kernel fusion (`define-optimized`), `Conv2d+BatchNorm2d` folding, Z3 static symbolic shape verification & backwards shape synthesis (`verify-model-shapes`, `solve-valid-input-shape`), and source-to-source Reverse/Forward AD compiled to zero-tape OpenMP C++17 kernels (`define-native-vjp`, `define-native-jvp`).
19. **[Zero-Python AOT Triton GPU Kernels (`packages/triton`)](triton.md)** — Homoiconic S-expression Triton DSL (`define-triton`), inline `@triton.jit` Python (`define-triton-py`), custom autograd GPU ops (`define-triton-autograd`), and automatic forward + analytical backward GPU kernel fusion (`define-triton-fused`) compiled AOT to Apple Metal (`.metal` on Apple Silicon MPS), SPIR-V (Intel Arc XPU), or CUBIN/PTX (NVIDIA CUDA) and launched directly on PyTorch's GPU stream with zero Python at runtime.
20. **[StableHLO / XLA / Shardy via PJRT (`packages/xla`)](xla.md)** — Zero-Python OpenXLA compiler & native PJRT C-API runtime (`build/liblitorch_pjrt.so`) supporting CPU, NVIDIA CUDA, **Google Cloud TPU** (`libtpu.so`), AMD ROCm, and Apple MPS: whole-module `xla-compile-module` with persistent on-device `PJRT_Buffer`s, JAX-style `xla-jit`, fused forward+backward `xla-value-and-grad`, homoiconic `define-xla`/`define-xla-grad`, automatic multi-device Shardy SPMD (`xla-mesh`, `xla-sharding-constraint`), `auto-tune-model` integration, and PyTorch `xla-autograd` interop.
21. **[Symbolic Codegen & Z3 SMT (`packages/sym`, `packages/z3`)](advanced_libraries.md)** — Symbolic algebra & differentiation → fused C++17/GPU autograd kernels (`packages/sym`) and Microsoft Z3 SMT solver dynamic FFI bridge (`packages/z3`).
22. **[Execution Tracing for Code World Models (`packages/trace`)](tracing.md)** — Zero-overhead C++ VM execution tracer (`trace-run`) recording `(state_t, instruction, state_t1, delta)` JSONL/S-expr trajectories with call stacks, locals, OOP fields, and PyTorch tensor summaries.
23. **[DWIM Code Synthesis & Bidirectional PyTorch ↔ LiTorch Translators (`packages/dwim`, `packages/translate`, `packages/py_compat`)](translators.md)** — Compile-time natural-language code synthesis via Antigravity (`dwim`/`define-dwim`, `agy login` setup, custom backends), plus 100% local offline PyTorch ↔ LiTorch AST transpilers (`scripts/torch2litorch.py`, `scripts/litorch2torch`), `torch.fx` + `.safetensors` exporter, and in-REPL `(torch->litorch ...)` / `(litorch->torch ...)` / `(eval-pytorch ...)`.

### IDE, GUI & Plotting
22. **[Matplotlib-Style Plotting Package (`packages/plot`)](plot.md)** — Familiar `pyplot` & OOP `Figure`/`Axes` API (`(import "plot" as 'plt)`) with line/scatter/bar/hist/errorbar/boxplot/pie/imshow/heatmap/contour/contourf/quiver/3D surface, log scales, subplots, legends, colorbars, themes, Qt 6 viewer, and PNG/pure-SVG export.
23. **[LiTorch IDE (`packages/ide`)](ide.md)** — Self-hosted split-pane Qt 6 IDE written in LiTorch with Lisp syntax highlighting, live paren matching, **Emacs / Standard / Vim** editing modes, live stdout-capturing REPL, font/theme/color Preferences panel, Object Inspector, and PyTorch/NL Translator window (`./scripts/litorch-ide`).
24. **[Qt 6 OOP GUI Toolkit & Live REPL (`packages/gui`)](gui.md)** — Non-blocking REPL + GUI event multiplexing, widget/layout classes, `CodeEditor`/`Splitter`, 2D vector & PyTorch `Tensor` `Canvas`, `Image`/`Sprite`, `PlotCanvas`, `Timer`, keyboard/mouse input, and game/visualizer examples.

### System
25. **[System, POSIX & Lisp Shell Library (`packages/os`)](os.md)** — Native C++17 POSIX & OS extension (`build/liblitorch_os.so`) with low-level FDs/pipes/`poll`/`flock`/signals/system stats, Pythonic `Path` OOP class, `walk`/`glob`/`rglob`/tempfiles, safe `argv` `Process`/`run` & real kernel `sh-pipe` pipelines, Lisp versions of common shell commands (`ls`, `ll`, `cd`, `pwd`, `pushd`/`popd`, `tree`, `find`, `grep`, `sed`, `tr`, `cut`, `wc`, `head`, `tail`, `sort-lines`, `uniq`, `diff-lines`, `ps`, `pgrep`, `df`, `du`, `free-mem`, `tar`/`gzip`/`zip`) with composable `|>` pipelines, TCP/UDP sockets & HTTP/HTTPS client, time/dates, regex, SHA-256/MD5/CRC-32/Base64, and JSON/CSV/INI/TOML config I/O.
26. **[Remote Interactive Sessions & Cluster Monitor (`packages/remote_session`)](remote_session.md)** — Launch and control remote SSH, Slurm HPC GPU, TCP, or local subprocess LiTorch sessions from a local Live REPL with real-time local Qt 6 interactive graphics, live metric curves, streamed 2D PyTorch tensor/simulation frames, live remote parameter sliders, file transfer, and remote sub-REPL.

---

## Part C — Official Sibling Repositories (`./lipip install <pkg>`)

Specialized domain packages and their docs/examples live in four official sibling repositories registered in [`packages/registry.scm`](../packages/registry.scm) — see the **[Installable Package Catalog](package_catalog.md)** for full descriptions and install commands:

- **[`ylecun/litorch-math`](https://github.com/ylecun/litorch-math)** — `nummath`, `optim`, `pde`, `symreg`, `nevergrad`, `graph`, `sat`, `combopt`, `faiss`, `gofai`, `prob`, `lean`, `proof_world_model`
- **[`ylecun/litorch-modelzoo`](https://github.com/ylecun/litorch-modelzoo)** — `modelzoo` (hub/catalog), `llm` (Qwen3/MoE, Llama 3, Mistral, Gemma 2/3, Phi-3/4, DeepSeek-V3 MLA, Muse Glimmer, Nemotron-H/3, Mamba S6), `vision` (DINOv2/v3, CLIP/SigLIP, SAM, Depth Anything V2, V-JEPA 2), `vlm`, `speech`, `genmodels`, `detection`
- **[`ylecun/litorch-cad`](https://github.com/ylecun/litorch-cad)** — `gl3d` (Qt 6 + OpenGL 3.3 Core), `opencsg` (OpenCSG 1.8.2), `cgal` (CGAL 6.x exact B-Rep CAD)
- **[`ylecun/litorch-sim`](https://github.com/ylecun/litorch-sim)** — `mujoco` (MuJoCo robotics), `raylib` (raylib 5.5 2D/3D engine), `control` (CEM/MPPI/iLQR/MPC), `rl` (Bandits, DQN/PPO/TD3/SAC, MCTS)

---

## Building LiTorch

### Prerequisites
- C++17 compiler (`g++`, `clang++`, or MSVC 2022 on Windows)
- `libtorch` (PyTorch C++ distribution, C++11 ABI on Linux / MSVC Release on Windows)
- `libffi` (`ffi.h`, `libffi.so` / `libffi.dylib` / `libffi` via `vcpkg` on Windows)
- GNU `readline` on Linux/macOS (`readline/readline.h`; Windows uses a built-in non-blocking Win32 console REPL)
- Qt 6 (`Qt6Core`, `Qt6Gui`, `Qt6Widgets`) for the optional GUI & IDE extension (`liblitorch_qt.so` / `litorch_qt.dll`)

### Building on Linux

```bash
# Default build: litorch, libtorch ext, OS/POSIX, data loader, Qt 6 GUI (if Qt6 present)
make -j$(nproc)

# Override prefix if libtorch/libffi/readline/Qt6 live elsewhere
make -j$(nproc) TORCH_PREFIX=/path/to/prefix

# Switchable Intel Arc GPU (XPU) or pure CPU-only build
make -j$(nproc) USE_XPU=1
make -j$(nproc) USE_XPU=0

# Optional core native SDK extensions (each has a helper script in scripts/ where needed)
make gui        # Qt 6 GUI & IDE extension (liblitorch_qt.so)
make triton     # AOT Triton GPU kernel launcher (liblitorch_triton.so)
make pjrt       # StableHLO / XLA / Shardy PJRT C-API runtime (liblitorch_pjrt.so)
make openvino   # Intel OpenVINO NPU/GPU/CPU inference (scripts/setup_intel_accel.sh)
make video      # V4L2 camera + FFmpeg video I/O (scripts/setup_ffmpeg.sh)

# Domain native packages (FAISS, MuJoCo, raylib, gl3d, OpenCSG, CGAL) install via lipip:
./lipip install faiss --sys-deps

# Run automated core test suites (43 suites total; skips optional native SDKs if not built)
make test

# Clean build artifacts
make clean
```

### Building on macOS (Apple Silicon & Intel)

LiTorch supports macOS natively (Apple Clang + Homebrew + PyTorch `libtorch`, including Apple Silicon **MPS** GPU acceleration, Qt 6 GUI/IDE, CoreAudio/CoreMIDI music, and AVFoundation camera + FFmpeg video):

```bash
# 1. Install Xcode Command Line Tools (if not already installed)
xcode-select --install

# 2. Automated setup & build (installs Homebrew deps + PyTorch if needed)
bash scripts/setup_macos.sh

# --- Or build manually ---
brew install libffi readline qt@6 ffmpeg pkg-config
pip install torch
make -j$(sysctl -n hw.ncpu)
```

> **macOS notes:**
> - `Makefile` automatically detects `Darwin`, switches to `clang++`, resolves Homebrew GNU `readline` (required over macOS `libedit`), `libffi`, `qt@6`, `ffmpeg`, and `TORCH_PREFIX` from `python3 -c 'import torch; ...'`.
> - `packages/music` automatically detects `(os-platform)` = `'macos` and loads the CoreAudio/CoreMIDI backend (`build/liblitorch_music_macos.so`).
> - `lib/video.scm` automatically detects `(os-platform)` = `'macos` and loads the AVFoundation camera + FFmpeg backend (`build/liblitorch_video_macos.so`).
> - Apple Silicon GPUs can be checked via `(torch-mps-available?)` / `(torch-devices)` and targeted with `(t 'to 'mps)` — and `packages/triton` (`build/liblitorch_triton.so`) builds automatically on macOS, compiling Triton S-expression & fused autograd kernels directly to native Metal compute shaders on PyTorch's `MPSStream` with zero Python needed (see [Hardware Acceleration Guide](accelerators.md#5-apple-silicon-gpu-mps-on-macos) and [Triton GPU Kernels](triton.md)).

### Building on Windows

LiTorch can be installed on Windows in two ways: **WSL2** (recommended — full Linux feature parity including all optional SDKs, Qt 6 GUIs via WSLg, and NVIDIA CUDA) or **Native Windows (MSVC + CMake)**.

#### Option A: WSL2 (Recommended — Easiest & Full Feature Set)

On Windows 10/11, WSL2 runs Ubuntu natively with **WSLg** (Qt 6 windows & audio open directly on the Windows desktop) and **NVIDIA CUDA GPU passthrough**:

```powershell
# 1. In PowerShell (Administrator), install Ubuntu on WSL2 (reboot if prompted):
wsl --install -d Ubuntu-24.04
```

Then inside the Ubuntu (WSL2) terminal:

```bash
# 2. Install system build & optional GUI/audio/video dependencies
sudo apt update
sudo apt install -y build-essential git g++ libffi-dev libreadline-dev \
    qt6-base-dev libgl-dev libasound2-dev libjpeg-dev \
    libavformat-dev libavcodec-dev libavutil-dev libswscale-dev python3-venv

# 3. Clone LiTorch and install LibTorch via PyTorch wheel
git clone https://github.com/ylecun/litorch.git
cd litorch
python3 -m venv .venv && source .venv/bin/activate
pip install torch   # or use PyTorch's CUDA index URL for NVIDIA GPUs

# 4. Build and verify
TORCH_PREFIX=$(python3 -c "import torch, os; print(os.path.dirname(torch.__file__))")
make -j$(nproc) TORCH_PREFIX="$TORCH_PREFIX" SYS_PREFIX=/usr USE_XPU=0
./litorch tests/test_scheme.scm
./litorch tests/test_tensor.scm
```

#### Option B: Native Windows (MSVC 2022 + CMake)

Native Windows builds use `CMakeLists.txt` with **Visual Studio 2022 (MSVC)** (required by official Windows `libtorch` binaries), `vcpkg` for `libffi`, and Python's `torch` wheel (or a standalone LibTorch zip):

```powershell
# 1. Prerequisites:
#    - Visual Studio 2022 (with "Desktop development with C++")
#    - CMake 3.20+ and Git
#    - vcpkg: https://github.com/microsoft/vcpkg
vcpkg install libffi:x64-windows

# 2. Install PyTorch (provides Windows MSVC LibTorch headers + .lib + .dll)
#    Or download LibTorch directly from https://pytorch.org/get-started/locally/
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch
# On Windows PyPI's default wheel can be CPU-only. For CUDA install a CUDA wheel
# from PyTorch's index instead, e.g. (tested with an RTX 3090):
pip install "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple

# 3. Configure & build from "x64 Native Tools Command Prompt for VS 2022" (or PowerShell)
$TORCH_PREFIX = python -c "import torch, os; print(os.path.dirname(torch.__file__))"
cmake -B build-win -G "Visual Studio 17 2022" -A x64 `
    -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT\scripts\buildsystems\vcpkg.cmake" `
    -DTORCH_PREFIX="$TORCH_PREFIX"
cmake --build build-win --config Release -j

# 4. Run LiTorch & tests (LibTorch DLLs are copied next to litorch.exe automatically)
.\build-win\Release\litorch.exe -e "(println (torch-devices))"   # prints (cpu cuda) on a CUDA build
.\build-win\Release\litorch.exe tests\test_scheme.scm
.\build-win\Release\litorch.exe tests\test_tensor.scm
.\build-win\Release\litorch.exe
```

> **Native Windows notes:**
> - **Built-in Win32 REPL**: Pumps Qt 6 events every 10 ms while waiting for keystrokes (with Up/Down history stored in `%USERPROFILE%\.litorch_history` and `Ctrl-C` break-REPL support) — no GNU Readline needed.
> - **CUDA on native Windows**: CMake links the pip wheel's `torch_cuda` libraries directly (no `.cu` compilation or CUDA Visual Studio toolset required), and LiTorch preloads `torch_cuda.dll` on startup. Use a clean Python venv: an old Miniconda base may carry an older app-local `msvcp140.dll` that shadows the runtime required by current PyTorch wheels.
> - **Native Audio & MIDI (`packages/music`)**: Automatically detects `(os-platform)` = `'windows` and loads the built-in WinMM backend (`litorch_music_win32.dll`, zero external dependencies).
> - **Optional Qt 6 GUI / IDE & FFmpeg Video**: Pass `-DCMAKE_PREFIX_PATH="C:/Qt/6.x.x/msvc2022_64"` (or install `qtbase`/`ffmpeg` via `vcpkg`) and CMake automatically builds `litorch_qt.dll`, `litorch_gl3d.dll`, and `litorch_video_win32.dll`.
> - **Inline C++17 (`define-native` / `define-native-autograd`)**: Run from a Visual Studio *x64 Native Tools* prompt so `cl.exe` is on `PATH`; `lib/compiler.scm` automatically emits `LITORCH_EXPORT` DLLs and links against `litorch_core.lib` / `litorch_torch.lib`.
> - **Remote RPC (`lib/remote.scm`)**: Uses Winsock2 (TCP) and Win32 `CreateProcessA` pipes (`RemoteLiTorch`, `WorkerPool`).
> - Note: `packages/os` low-level POSIX FDs/signals (`liblitorch_os.so`) are Unix-only; use WSL2 if you need `packages/os` or Linux-only SDKs.

A portable `CMakeLists.txt` is also provided for CMake-based builds on Linux and macOS (`cmake -B build-cmake && cmake --build build-cmake -j`).

---

## Command-Line Interface & Interactive REPL

```text
Usage: ./litorch [options] [file.scm [args...]]
Options:
  -e <expr>       Evaluate Scheme expression(s) and exit
  --no-prelude    Skip loading lib/prelude.scm
  --worker        Run as a binary RPC child worker (used by RemoteLiTorch)
  --serve [port]  Start a binary RPC TCP server
  -h, --help      Show help message
```

### Passing Arguments to Scripts
Arguments after `file.scm` are bound to the global list `*args*` as strings:
```bash
./litorch examples/deep-learning/lenet_mnist_gui.scm --run
```

### Interactive Emacs-Style REPL
Running `./litorch` on a TTY launches an interactive multiline REPL backed by **GNU Readline**:
- **Emacs editing**: `C-a` / `C-e` (start/end of line), `M-b` / `M-f` (word left/right), `C-k` / `C-y` (kill/yank), `C-r` (reverse history search), `Up`/`Down` history navigation.
- **Persistent history**: saved automatically to `~/.litorch_history`.
- **Tab completion**: completes all special forms and every symbol currently defined in the global environment (including dynamically loaded FFI/GUI functions and user `define`s).
- **Multiline balancing**: automatically continues with `.......> ` until all `(...)`, `[...]`, `{...}`, strings, and `#| ... |#` comments are closed.
- **REPL meta-commands & Interactive Debugger**:
  - `:help` / `:h` / `(help)` — open online help; `:h <symbol>` / `:help <symbol>` — shorthand for `(help <symbol>)` (also supports `:h Class method` and `:h "query"`)
  - `:p <obj>` / `(pretty obj)` — pretty-print any object (shows indented source code & metadata for functions, macros, classes, modules; fields for instances; stats & values for tensors)
  - **Extensible Lisp `:cmd` macros**: any `:`-prefixed macro or procedure defined in Lisp (e.g. `(define-macro (:time expr) ...)`) can be invoked at `litorch>` or `break[N]>` without outer parentheses (`:time (fibo 30)`)
  - `(help symb)` / `(help Class method)` / `(apropos "keyword")` — inspect inline docs from `.scm` files and built-ins
  - `(break [msg ...])` or **`Ctrl-C`** during execution — pause execution and enter an interactive `break[N]>` REPL inside the exact current lexical context (with `:locals`, `:bt`, `:up`/`:down`/`:frame`, live `set!`/`setq` write-back, `:c`/`(continue [val])`, and `:abort`)
  - `:gc` — print current `(gc-stats)`
  - `:quit` or `:q` or `Ctrl-D` — exit cleanly
- **Loading files & importing modules at runtime**:
  ```scheme
  litorch> (import "nnlib" as 'nn)
  litorch> (load "examples/deep-learning/mlp_xor.scm")
  ```
- **Live GUI multiplexing**: when `packages/gui` is imported, Readline polls `stdin` while pumping Qt 6 events every 10 ms—so GUI windows remain fully interactive while you continue typing in the REPL.

### Running Inside Emacs
To use LiTorch as an inferior Scheme process in Emacs (`M-x run-scheme`):
```elisp
(setq scheme-program-name "/path/to/litorch/litorch")
```

---

## Local Caches & Disk Storage

LiTorch uses local disk caches so downloaded model weights, compiled C++17 kernels, and synthesized DWIM code do not have to be fetched or rebuilt on every run:

| Cache | Default Location | Used By | Notes / Cleanup |
|---|---|---|---|
| **Hugging Face Hub (primary)** | `~/.cache/huggingface/hub/` | `hf-download`, `hf-load-pretrained`, `llm-load` | Standard HF cache (`models--<org>--<repo>/snapshots/*/`), shared with Python `huggingface_hub` / `hf` CLI; checked first |
| **Hugging Face Hub (fallback)** | `~/.cache/litorch/hub/<org>/<repo>/` | `hf-download`, `llm-load` | Used when the `hf` CLI is unavailable and `curl` downloads weights directly; safe to remove with `rm -rf ~/.cache/litorch/hub` |
| **Native C++17 Compiler Cache** | `build/native_cache/` *(fallback: `~/.litorch/native_cache/`)* | `define-native`, `define-native-autograd`, `c-inline`, `packages/llm` | Content-hashed `.cpp` and `.so` artifacts; override via `LITORCH_NATIVE_CACHE` or `*native-cache-dir*`; cleared by `make clean` |
| **Triton AOT GPU Kernel Cache** | `build/triton_cache/` | `packages/triton` (`define-triton`, `define-triton-py`, `define-triton-fused`) | Content-hashed Metal (`.metal`) / SPIR-V (`.spv`) / CUBIN (`.cubin`) shaders & binaries + `.json` launch metadata for zero-Python runtime execution; override via `LITORCH_TRITON_CACHE` or `*triton-cache-dir*`; clear via `(triton-clear-cache!)` or `make clean` |
| **DWIM Synthesis Cache** | `.litorch_dwim_cache/` | `packages/dwim` (`dwim`, `define-dwim`) | Content-hashed synthesized Scheme ASTs; override via `*dwim-cache-dir*` (`#f` disables); clear via `(dwim-clear-cache!)` |
| **Locally-Installed Packages** | `local/` *(or `~/.litorch/` with `--user`)* | `./lipip`, `install-package` | Gitignored `local/packages/`, `local/examples/<pkg>/`, `local/docs/`, `local/installed.scm`; list demos via `./lipip examples` |
| **REPL History** | `~/.litorch_history` | Interactive GNU Readline REPL (`./litorch`) | Persistent command history across sessions |

---

## Repository Layout

### C++17 Runtime & Native Extensions (`src/`, `include/`)

| Path | Description |
|---|---|
| `src/gc.{hpp,cpp}` | Intrusive reference-counting GC + Bacon-Rajan cycle collector |
| `src/value.{hpp,cpp}` | Tagged `Val` and all `HeapObject` subclasses (`Cons`, `Env`, `Closure`, `Proto`, `VmClosure`, `Box`, `Class`, `Instance`, `Super`, `Module`, etc.) |
| `src/reader.{hpp,cpp}` | S-expression lexer/parser (`[...]`, `{...}`, dot-notation) and REPL parenthesis balancer |
| `src/eval.{hpp,cpp}` | Scheme lexical evaluator with trampoline TCO, macros, OOP dispatch, online `(help)`/`(doc)`, and REPL event hook |
| `src/vm.{hpp,cpp}` | Bytecode compiler, direct-threaded stack VM, fused local superinstructions, named-`let` jump loops, profiler hooks, and `disassemble` |
| `src/trace.{hpp,cpp}` | Zero-overhead C++ VM execution tracer producing CWM JSONL/S-expr state trajectories |
| `src/debug.{hpp,cpp}` | Interactive `(break)` / `Ctrl-C` lexical debugger (`:locals`, `:bt`, `:up`/`:down`, `:c`) |
| `src/builtins.{hpp,cpp}` | Core Scheme primitives, OOP builtins, GC introspection, `set-doc!`/`apropos`, `disassemble`, `os-platform`, and OS/hash helpers |
| `src/ffi.{hpp,cpp}` | Dynamic C FFI (`dlopen`/`libffi`, callbacks) and C++ extension loader |
| `src/tensor.{hpp,cpp}` | `TensorObj`, `OptimizerObj`, AMP autocast, and full `libtorch` backend interface (CPU/XPU/CUDA/MPS) |
| `src/remote.{hpp,cpp}` | Binary RPC wire protocol, local/SSH/TCP transports, `--worker` & `--serve` modes |
| `src/dataloader_ext.cpp` | Zero-GIL multi-threaded C++17 `PrefetchDataLoader` extension |
| `src/os_ext.cpp` | Zero-dependency C++17 POSIX, filesystem, subprocess/pipeline, socket, time, regex & crypto extension (`liblitorch_os.so`) |
| `src/gui_qt.cpp` | Qt 6 GUI & IDE extension (`liblitorch_qt.so`) |
| `src/triton_ext.cpp`, `src/triton_mps.mm` | Zero-Python AOT Triton GPU kernel launcher (`liblitorch_triton.so`: Apple Metal/MPS, SPIR-V & CUBIN/PTX) |
| `src/pjrt_ext.cpp` | Zero-Python OpenXLA PJRT C-API extension (`liblitorch_pjrt.so`: StableHLO + Shardy on CPU, CUDA, Google TPU, ROCm & MPS) |
| `src/video_ext.cpp`, `src/video_macos.mm` | V4L2 (Linux) / AVFoundation (macOS) camera capture & FFmpeg video I/O extensions |
| `src/openvino_ext.cpp` | Optional OpenVINO C++17 inference extension (`liblitorch_ov.so`) for NPU/GPU/CPU |
| `src/main.cpp`, `src/platform.hpp` | CLI driver (`--worker`, `--serve`), platform detection, and GNU Readline REPL |
| `include/litorch_ffi_core.hpp`, `include/litorch_ffi.hpp` | Single-header C++ FFI (lightweight pure-C++ and full `torch::Tensor` headers) |

### Core Libraries (`lib/`), Bundled Packages (`packages/`), Scripts, Examples & Tests

| Path | Description |
|---|---|
| `lib/prelude.scm`, `lib/docs.scm`, `lib/pkg.scm` | Standard prelude, built-in online `(help)` registry, and Python-style module & `lipip` package manager |
| `lib/compiler.scm`, `lib/match.scm`, `lib/infix.scm`, `lib/pretty.scm` | Lush-style C++17 transpiler, algebraic pattern matching, `{infix}` math, and `:p` pretty-printer |
| `lib/nnlib/` | Standard OOP deep learning library (layers, Vision, GPT, EBMs, CTP-JEPA, `AssociativeMemory`, HF Hub, `Trainer`) |
| `lib/data.scm`, `lib/profile.scm`, `lib/remote.scm` | C++ `PrefetchDataLoader`, VM/model profiler, and `RemoteLiTorch`/`WorkerPool` binary Tensor RPC |
| `lib/image.scm`, `lib/audio.scm`, `lib/video.scm`, `lib/openvino.scm` | Tensor image processing, audio/speech DSP, camera & FFmpeg video I/O, and OpenVINO NPU/GPU wrapper |
| `packages/` + `packages/registry.scm` | 19 core bundled packages (`jepa`, `diffusion`, `fixedpoint`, `dl_opt`, `shape_verify`, `ad_compile`, `triton`, `sym`, `z3`, `trace`, `dwim`, `translate`, `py_compat`, `gui`, `plot`, `ide`, `os`, `remote_session`, `vecmath`) + registry index for 27 packages across 4 official sibling repos (see [`package_catalog.md`](package_catalog.md)) |
| `scripts/` + `./lipip` | Package CLI (`lipip`), IDE launcher (`litorch-ide`), PyTorch ↔ LiTorch translators (`torch2litorch.py`, `fx2litorch.py`, `litorch2torch`), Triton AOT & `@triton.jit` compilers (`triton_aot_compile.py`, `triton_py_to_sexpr.py`), and core SDK setup helpers (`setup_ffmpeg.sh`, `setup_intel_accel.sh`, `setup_macos.sh`, `setup_z3.sh`) |
| `examples/` | 36 core runnable demos organized by documentation section (`core/`, `deep-learning/`, `homoiconic-ai/`, `gui-plotting/`, `vision/`, `system/`) plus domain demos in the 4 sibling repos (see [`examples/README.md`](../examples/README.md)) |
| `tests/` | 43 automated core test suites (`test_*.scm`) covering language, OOP, packages, GC, FFI, tensors, compiler, Triton, DL optimizer, Z3 shape verifier, AD compiler, JEPA, diffusion, fixed-point dynamics, tracing, translators, GUI/IDE/plot, OS, video, audio, OpenVINO, and remote RPC |
