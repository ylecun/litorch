<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/litorch-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/litorch-logo-light.png">
    <img alt="LiTorch" src="docs/assets/litorch-logo-light.png" width="220">
  </picture>
</p>

<h1 align="center">LiTorch</h1>

**Lisp malleability, Lush-style inline C++17 speed, and full PyTorch (`libtorch`) GPU/autograd power — in one interactive, homoiconic environment.**

LiTorch is a C++17 Scheme/OOP interpreter and multi-tier compiler built natively on PyTorch (`libtorch`) for **Linux** (CPU, Intel Arc `xpu`, NVIDIA `cuda`, Google TPU via PJRT, OpenVINO `NPU`), **macOS** (Apple Silicon `mps` & Intel), and **Windows** (WSL2 or native MSVC + CMake). It lets Python & PyTorch developers keep familiar tensor ergonomics (`{W @ x + b}`, `(M [1:4, ::-1])`, `(import "nnlib" as 'nn)`, Hugging Face `.safetensors`, local PyTorch ↔ LiTorch translators) while unlocking compile-time macros, inline differentiable C++17 kernels, zero-Python **AOT Triton** & **OpenXLA / StableHLO / Shardy** GPU/TPU compilers, automatic hardware tuning (`auto-tune-model`), deterministic O(1) tensor deallocation, and a non-blocking live REPL & Qt 6 IDE.

> **New to LiTorch?** Start with the **[Friendly Guided Tour (No Lisp or Autograd Needed)](docs/teaser_general.md)**, the **[3-Minute Teaser for Python & PyTorch Developers](docs/teaser.md)** (or run `./litorch examples/core/teaser.scm`), and the **[Complete LiTorch Tutorial](docs/tutorial.md)**.

---

## Authors

LiTorch was produced by Yann LeCun with the help of Antigravity with Gemini Neon High.

---

## Architecture at a Glance

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  Interactive Surfaces:  GNU Readline REPL  │  Qt 6 IDE  │  CLI / Scripts     │
├──────────────────────────────────────────────────────────────────────────────┤
│  Language Frontend:  Scheme + Dot-OOP + Macros + {Infix} + [Slice] + Match   │
│                      Python-style Modules (import ... as) & ./lipip packages │
├──────────────────────────────────────┬───────────────────────────────────────┤
│  Tier 1 — Direct-Threaded Stack VM   │  Tier 2 — Lush-Style C++17 Compiler   │
│  Auto-compiled bytecode, fused ops,  │  define-native, c-inline, OpenMP,     │
│  tail-call optimization, live break  │  define-native-autograd (cached .so)  │
├──────────────────────────────────────┴───────────────────────────────────────┤
│  Runtime Core:  libtorch (CPU/XPU/CUDA/MPS)  │  Deterministic O(1) RC + GC   │
│                 OpenXLA/PJRT & AOT Triton    │  C/C++ FFI & VM Tracer        │
├────────────────────────────────┬─────────────┴───────────────────────────────┤
│  Core Libraries (lib/)         │  20 Core Packages + 4 Sibling Repos (lipip) │
│  nnlib, optim, image, audio,   │  Core: triton, xla, dl_opt, shape_verify,   │
│  video, data, openvino,        │  ad_compile, sym, z3, jepa, diffusion,      │
│  profile, remote, match, pkg   │  fixedpoint, gui, plot, ide, remote_session,│
│                                │  translate, trace, dwim, os (+ 4 repos)     │
└────────────────────────────────┴─────────────────────────────────────────────┘
```

## Key Highlights

- **Scheme + Dot-Notation OOP + Pythonic Ergonomics**: Lexical closures, proper TCO, compile-time `define-macro`, algebraic `match`, `{W @ x + b}` infix math, `[1:4, ::-1]` tensor slicing, isolated `(import "nnlib" as 'nn)` namespaces, `./lipip` package manager (supporting multi-package Git `#subdir` repos, out-of-tree C++ extensions, and `--sys-deps` OS library resolution), protected core globals, and inline docstrings inspected live with `(help)`, `:h <sym>`, `(doc)`, `(apropos)`, and `:p`.
- **Two-Tier Compiler**: Automatic direct-threaded bytecode VM (outperforming CPython 3.13 on pure recursion/loops, with checked `int64` overflow promotion) + Lush-style inline C++17/C++20 transpiler (`define-native`, `c-inline`, `define-native-autograd`) compiled directly via `exec-argv` with `-O3 -march=native` and content-hashed caching (~65–75× faster than Python).
- **First-Class PyTorch (`libtorch`) & Deterministic GC**: Functional (`tensor-*`, `nn-*`, `linalg-*`, `fft-*`) and OOP (`(t.matmul b)`, `(loss.backward!)`) tensor APIs, `lib/nnlib` (`Module` with automatic field-based parameter, buffer, and submodule discovery, ResNet/ConvNeXt/ViT/GPT, EBMs, CTP-JEPA, `AssociativeMemory`, native `.safetensors` Hugging Face Hub), and O(1) reference-counted memory reclamation with Bacon-Rajan cycle collection.
- **Zero-Python GPU/TPU Compilers & Hardware Auto-Tuning (`packages/triton`, `packages/xla`, `packages/dl_opt`)**:
  - **AOT Triton (`packages/triton`)**: Homoiconic S-expression GPU DSL + fused forward/backward ops compiled AOT to Apple Metal (`.metal`), Intel Arc SPIR-V (`.spv`), or NVIDIA CUBIN/PTX with zero Python at runtime.
  - **OpenXLA / StableHLO / Shardy via PJRT (`packages/xla`)**: Whole-program & whole-module (`xla-compile-module`) compilation with persistent on-device `PJRT_Buffer` memory, source-to-source reverse-mode AD (`xla-value-and-grad`), and multi-GPU / Google TPU Shardy SPMD (`xla-mesh`, 3.4× on 4×H200 NVLink).
  - **One-Call Hardware Auto-Tuner (`auto-tune-model`)**: Automatically benchmarks PyTorch (FP32 / AMP `bfloat16` / live `BF16` / Hopper `FP8`), AOT Triton, CUDA Graphs, OpenXLA / PJRT (`xla-<backend>-fp32`/`bf16`), and OpenVINO behind an accuracy gate, caches winning plans to disk, and returns drop-in training & inference wrappers.
  - Plus algebraic graph fusion (`dl_opt`), Z3 static symbolic tensor shape proofs (`shape_verify`), zero-tape CPU/GPU Reverse/Forward AD (`ad_compile`), and CWM VM tracing (`trace`).
- **Modular Sibling-Repo Ecosystem via `lipip`**: Standard Qt 6 `gui`, `plot`, `ide`, and `remote_session` ship in core `packages/`, while specialized domain suites install cleanly via `./lipip install <pkg>` — [`litorch-cad`](https://github.com/ylecun/litorch-cad) (`gl3d`, `opencsg`, `cgal`), [`litorch-sim`](https://github.com/ylecun/litorch-sim) (`mujoco`, `raylib`, `control`, `rl`), [`litorch-math`](https://github.com/ylecun/litorch-math) (`nummath`, `optim`, `pde`, `sat`, `combopt`, `graph`, `nevergrad`, `symreg`, `prob`, `gofai`, `lean`, `proof_world_model`, `faiss`), and [`litorch-modelzoo`](https://github.com/ylecun/litorch-modelzoo) (`modelzoo`, `llm`, `vision`, `vlm`, `speech`, `genmodels`, `detection`).
- **Bidirectional PyTorch Translators & DWIM**: 100% local offline PyTorch ↔ LiTorch AST & `torch.fx` translators (`packages/translate`, `scripts/torch2litorch.py`, `scripts/litorch2torch`), plus compile-time natural-language synthesis (`packages/dwim`).

---

## Quick Start Matrix

| Platform / Goal | Command |
|---|---|
| **Linux (auto-detect Python PyTorch, ABI, C++20, CUDA/XPU)** | `make -j$(nproc)` |
| **Linux (Intel Arc XPU)** | `./scripts/setup_intel_accel.sh --xpu` or `make -j$(nproc) USE_XPU=1` |
| **Linux (NVIDIA CUDA)** | `make -j$(nproc) USE_CUDA=1` (auto-linked when `libtorch_cuda.so` is present) |
| **Linux (OpenVINO NPU/GPU)** | `./scripts/setup_intel_accel.sh --openvino` or `make openvino` |
| **OpenXLA / Shardy PJRT (CPU/CUDA/TPU)** | `bash scripts/setup_pjrt.sh --cpu` (or `--cuda` / `--tpu`) && `make pjrt` |
| **macOS (Apple Silicon MPS / Intel)** | `bash scripts/setup_macos.sh` |
| **Windows (WSL2 — recommended)** | Ubuntu 24.04 in WSL2 + `make -j$(nproc)` (see [Windows Guide](docs/README.md#building-on-windows)) |
| **Windows (Native MSVC + CMake)** | `cmake -B build-win -G "Visual Studio 17 2022" -A x64 ... && cmake --build build-win --config Release` |
| **Custom `libtorch` path** | `make -j$(nproc) TORCH_PREFIX=/path/to/libtorch` |
| **Run portable CPU CI suite (28 suites)** | `make test-ci` (or `make test-core` without LibTorch) |
| **Run full core test suite (37 suites)** | `make test` |
| **Launch interactive REPL** | `./litorch` (try `(help)` or `(help 'nnlib)`) |
| **Install optional packages (`lipip`)** | `./lipip list` · `./lipip install nummath` · `./lipip install gui --sys-deps` |
| **Run 5-second live showcase** | `./litorch examples/core/teaser.scm` |

Evaluate any expression directly from the shell:

```bash
./litorch -e "(tensor-matmul (tensor '((1.0 2.0) (3.0 4.0))) (tensor-eye 2))"
```

---

## Documentation

Complete manual and build guide: **[docs/README.md](docs/README.md)**.

### Start Here
- **[Friendly Guided Tour (No Lisp or Autograd Needed)](docs/teaser_general.md)** — Gentle introduction to Lisp syntax, tensors, automatic differentiation, objects, native C++ speed, and live interactivity
- **[3-Minute Teaser for Python & PyTorch Developers](docs/teaser.md)** — Side-by-side comparison with Python + PyTorch and live showcase (`./litorch examples/core/teaser.scm`)
- **[Complete LiTorch Tutorial (Python & PyTorch → LiTorch)](docs/tutorial.md)** — Hands-on illustrated guide from REPL/IDE/Emacs and Scheme fundamentals to autograd, transpiler, DWIM, macros, live debugging, inline C++17, FFI, and modern AI packages
- **[Why Homoiconicity + Autograd? Superpowers Unlocked](docs/homoiconicity_autograd.md)** — Runnable examples of AST rewriting, differentiable program synthesis, Z3 CEGIS training, hybrid symbolic–numeric AD, and self-modifying graphs
- **[Homoiconic Deep Learning Compiler Suite](docs/dl_compiler.md)** — Algebraic graph fusion (`dl_opt`), Z3 static shape proofs (`shape_verify`), and zero-tape OpenMP AD (`ad_compile`)
- **[Performance & Optimization Guide](docs/optimization_guide.md)** — One-call hardware auto-tuning (`auto-tune-model` across PyTorch, AMP `bfloat16`/Hopper `FP8`, AOT Triton, CUDA Graphs, **OpenXLA/PJRT**, and OpenVINO), whole-graph compilation (`xla-compile-module`), training & inference tutorials, architecture benchmarks (MLP, ResNet-18, Transformer, GPT), and hardware playbooks for Intel, Apple Silicon, NVIDIA, and AMD
- **[Benchmarks: NVIDIA H200, Apple Silicon M5 & Intel Arc](docs/benchmarks.md)** — Consolidated kernel, whole-model, and multi-GPU Shardy benchmarks comparing LiTorch AOT Triton, OpenXLA/PJRT, CUDA Graphs, PyTorch Eager, and `torch.compile`
- **[Overview, Building (Linux, macOS & Windows) & CLI/REPL Guide](docs/README.md)** — Prerequisites, build flags, WSL2/MSVC setup, REPL shortcuts, debugger, and repository map
- **[Examples Catalog](examples/README.md)** — 35+ runnable demos organized by domain
- **[Installable Package Catalog](docs/package_catalog.md)** — Complete directory of all 55 built-in, bundled, and `./lipip`-installable packages with descriptions & install commands

### Core Language, Runtime & Standard Library (`lib/`)

Built-in language runtime and lean core libraries shipping in `lib/`:

- **Language, Compiler & Runtime**
  - [Language, Online Help & Standard Library Reference](docs/language.md) (`lib/prelude.scm`, `lib/infix.scm`, `lib/pretty.scm`, `lib/docs.scm`)
  - [Object / Class System Guide](docs/oop.md) — `define-class`, dot-notation, `super`, `setq`, callable objects
  - [Python-Style Module & Package System (`lib/pkg.scm` & `./lipip`)](docs/packages.md) — Isolated namespaces, `lib/` vs. `packages/`
  - [Bytecode Compiler, Stack VM & Lush-Style C++17 Transpiler (`lib/compiler.scm`)](docs/compiler.md)
  - [C & C++ Foreign Function Interface (FFI) Guide](docs/ffi.md) ([include/litorch_ffi.hpp](include/litorch_ffi.hpp))
  - [Reference-Counted GC & Internals](docs/gc.md)
  - [Pattern Matching & Deep Learning Systems (`lib/match.scm`, `lib/data.scm`, `lib/profile.scm`, AMP & OpenMP)](docs/systems.md)
- **Deep Learning, Vision, Audio & Distributed Standard Libraries**
  - [PyTorch Tensor & Deep Learning Reference](docs/tensors.md)
  - [`lib/nnlib` Neural Network Module Library](docs/nnlib.md) — `Module`, CNNs, Transformers, Vision models, EBMs, CTP-JEPA, `AssociativeMemory`, HF Hub
  - [Hardware Acceleration & OpenVINO (`lib/openvino.scm`)](docs/accelerators.md) — CPU/oneDNN, Intel Arc XPU, NVIDIA CUDA, Apple MPS, OpenVINO NPU
  - [Tensor Image Processing (`lib/image.scm`)](docs/image.md)
  - [Live Camera (V4L2 / AVFoundation) & FFmpeg Video I/O (`lib/video.scm`)](docs/video.md)
  - [Audio & Speech DSP (`lib/audio.scm`)](docs/audio.md) — WAV, STFT/Mel/MFCC, Time-Domain CQT, LPC, Cepstrum, YIN, TD-PSOLA
  - [Remote Interpreters & Parallel RPC (`lib/remote.scm`)](docs/remote.md) — `RemoteLiTorch` & `WorkerPool` over local pipes, SSH, and TCP

### Bundled Core Packages (`packages/`, managed via `./lipip`)

Self-contained core packages bundled in `packages/` (immediately importable with `(import "<name>")` and listed in [`packages/registry.scm`](packages/registry.scm)):

- **Deep Learning**
  - [JEPA, CTP-JEPA & Hierarchical JEPA (`packages/jepa`)](docs/jepa.md) — Standard `JEPA`, `MaskedJEPA` (I-JEPA), `CTPJEPA`, `ActionConditionedJEPA` (GD-MPC & exp-weighted CEM), Multi-Timescale `HierarchicalJEPA` (top-down conditioning & coarse-to-fine planning), **SVReg**, **Slow-SVReg** & **`GatedResidualPredictor`** (arXiv:2611.35007), VICReg, SIGReg & Content–Geometry diagnostics
  - [Diffusion, Score-Based, Flow Matching, Consistency & DAE (`packages/diffusion`)](docs/diffusion.md) — Unified `VectorFieldEBM < EBM` hierarchy bridging scalar EBMs (`EnergyGradientEBM`, DSM & Sliced Score Matching) with direct vector-field models: `DenoisingAutoencoder` (Tweedie score & manifold energy), `ScoreModel` (NCSN + Annealed Langevin), `DDPM`/`DDIM` (`eps`/`x0`/`v`-pred + CFG), `EDMDiffusion` (Karras Heun), `FlowMatching` (Rectified Flow, OT-CFM, Trig/VP, Reflow & continuous `log-prob`), `ConsistencyModel` (1-step & multistep), `EMAWeights`, `TimeCondMLP` & `TimeCondUNet2d`
  - [Implicit Fixed-Point Dynamics, RBP, DEQ & OptNet (`packages/fixedpoint`)](docs/fixedpoint.md) — Constant $O(1)$-memory implicit differentiation (Almeida 1987, Pineda 1987, LeCun 1988, Bai et al. 2019, Amos OptNet) without BPTT or energy/vector-field constraints: Picard/Anderson/Broyden/ODE solvers, matrix-free RBP/Anderson/GMRES/BiCGSTAB/Exact/JFB/Phantom adjoints, `AlmeidaPinedaRNN`, `DEQLayer`, `MonotoneDEQ`, non-conservative `AttractorMemory`, differentiable box/simplex/QP `ImplicitOptLayer` & `EnergyFixedPoint` bilevel EBM bridge
- **Homoiconic DL Compiler, Symbolic AI, Reasoning & World Models**
  - [Homoiconic Deep Learning Compiler Suite (`packages/dl_opt`, `packages/shape_verify`, `packages/ad_compile`)](docs/dl_compiler.md) — Graph fusion, Z3 static shape proofs & zero-tape OpenMP AD
  - [Zero-Python AOT Triton GPU Kernels (`packages/triton`)](docs/triton.md) — Homoiconic S-expression Triton DSL, Apple Silicon Metal (MPS), SPIR-V (Intel Arc XPU) & CUBIN/PTX (CUDA) AOT launcher, autograd & auto-fused forward+backward GPU ops
  - [StableHLO / XLA / Shardy via PJRT (`packages/xla`)](docs/xla.md) — Zero-Python OpenXLA compiler & PJRT C-API runtime (CPU, NVIDIA CUDA, **Google TPU**, ROCm, MPS) with `xla-compile-module`, persistent on-device `PJRT_Buffer`s, `xla-jit`, `xla-value-and-grad`, Shardy SPMD & `auto-tune-model` / PyTorch autograd interop
  - [Symbolic Codegen & Z3 SMT (`packages/sym`, `packages/z3`)](docs/advanced_libraries.md) — Symbolic algebra, differentiation, fused C++17/GPU autograd kernels & Microsoft Z3 SMT FFI bridge
  - [Execution Tracing for Code World Models (`packages/trace`)](docs/tracing.md) — C++ VM state-transition JSONL traces
  - [DWIM Code Synthesis & Bidirectional PyTorch ↔ LiTorch Translators (`packages/dwim`, `packages/translate`, `packages/py_compat`)](docs/translators.md)
- **IDE, GUI & Plotting**
  - [Matplotlib-Style Plotting Package (`packages/plot`)](docs/plot.md) — Familiar `pyplot` & OOP `Figure`/`Axes` API (2D/3D charts, contours, heatmaps, themes, Qt 6 viewer & PNG/SVG export)
  - [LiTorch IDE (`packages/ide`)](docs/ide.md) — Self-hosted Qt 6 Editor (Emacs/Standard/Vim), live REPL, Inspector & Translator (`./scripts/litorch-ide`)
  - [Qt 6 OOP GUI Toolkit & Live REPL (`packages/gui`)](docs/gui.md)
- **System**
  - [System, POSIX & Lisp Shell Library (`packages/os`)](docs/os.md) — Native C++17 POSIX interface (`build/liblitorch_os.so`: FDs, pipes, `poll`, `flock`, `stat`, signals, users/groups, CPU/RAM/disk/process stats), Pythonic `Path` OOP class, recursive `**` globbing & `shutil`/tempfiles, safe `argv` `Process`/`run` & real kernel `sh-pipe` pipelines, Lisp versions of common shell commands (`ls`, `ll`, `cd`, `pwd`, `find`, `grep`, `sed`, `tr`, `cut`, `wc`, `head`, `tail`, `sort-lines`, `uniq`, `diff-lines`, `tree`, `ps`, `df`, `du`, `free-mem`, `tar`/`gzip`/`zip`, `|>`), TCP/UDP sockets & HTTP client, time/dates, regex, SHA-256/MD5/CRC-32/Base64 & JSON/CSV/INI/TOML I/O
  - [Remote Interactive Sessions & Cluster Monitor (`packages/remote_session`)](docs/remote_session.md) — Launch & control remote SSH / Slurm GPU cluster / TCP LiTorch sessions from a local Live REPL with local interactive Qt 6 metric plots, tensor frame streaming & live parameter sliders

### Official Sibling Repositories (install via `./lipip install <pkg>`)

Specialized domain packages live in 4 official sibling repositories registered in [`packages/registry.scm`](packages/registry.scm) — see the **[Installable Package Catalog](docs/package_catalog.md)** for full descriptions and install commands (or run `./lipip list`):

- **[`ylecun/litorch-math`](https://github.com/ylecun/litorch-math)** — `nummath`, `optim`, `pde`, `symreg`, `nevergrad`, `graph`, `sat`, `combopt`, `faiss`, `gofai`, `prob`, `lean`, `proof_world_model` (e.g. `./lipip install nummath`, `./lipip install optim`)
- **[`ylecun/litorch-modelzoo`](https://github.com/ylecun/litorch-modelzoo)** — `modelzoo` (unified hub/catalog), `llm` (Qwen3/MoE, Llama 3, Mistral, Gemma 2/3, Phi-3/4, DeepSeek-V3 MLA, Muse Glimmer, Nemotron-H/3, Mamba S6), `vision` (DINOv2/v3, CLIP/SigLIP, SAM, Depth Anything V2, V-JEPA 2), `vlm` (LLaVA, Qwen2.5-VL, PaliGemma, InternVL, Muse Glimmer), `speech` (Whisper, Wav2Vec2/HuBERT, EnCodec/DAC), `genmodels` (AutoencoderKL, DiT, FLUX/SD3 MMDiT, VideoDiT), `detection` (DETR, YOLOv8/11, Mask2Former) (e.g. `./lipip install gh:ylecun/litorch-modelzoo`)
- **[`ylecun/litorch-cad`](https://github.com/ylecun/litorch-cad)** — `gl3d` (Qt 6 + OpenGL 3.3 Core), `opencsg` (OpenCSG 1.8.2 solid modeling), `cgal` (CGAL 6.x exact B-Rep CAD) (e.g. `./lipip install cgal --sys-deps`)
- **[`ylecun/litorch-sim`](https://github.com/ylecun/litorch-sim)** — `mujoco` (Google DeepMind MuJoCo robotics), `raylib` (raylib 5.5 2D/3D engine), `control` (CEM/MPPI/iLQR/MPC), `rl` (Bandits, DQN, PPO, TD3, SAC, MCTS) & arcade game demos

---

## Selected Examples

Browse all 36 core runnable examples in **[examples/README.md](examples/README.md)** (and domain examples in the sibling repositories above):

```bash
# Core Language & Compiler
./litorch examples/core/teaser.scm                                  # 5-second live feature tour
./litorch examples/core/bench_fib.scm                               # Bytecode VM vs define-native C++17 benchmark
./litorch examples/core/optimization_bench.scm                      # MLP, ResNet-18, Transformer & GPT optimization benchmarks
./litorch examples/core/ffi_demo.scm                                # C libffi callbacks + C++ Tensor extension

# Deep Learning (nnlib, EBM, JEPA, Diffusion, Fixed-Point)
./litorch examples/deep-learning/lenet_mnist_gui.scm --run          # LeNet-5 CNN + live Qt 6 hyperparameter dashboard
./litorch examples/deep-learning/jepa_world_model_demo.scm          # JEPA Hierarchy & Slow-SVReg showcase
./litorch examples/deep-learning/diffusion_demo.scm                 # Unified EBM, DAE, DDPM/DDIM, EDM, OT-CFM & Consistency demo
./litorch examples/deep-learning/diffusion_gui_demo.scm             # Interactive Qt 6 Drawing Pad & Live Diffusion/Flow Studio
./litorch examples/deep-learning/fixedpoint_gui_demo.scm            # Interactive Qt 6 Fixed-Point Attractor & RBP/DEQ Studio
./litorch examples/deep-learning/gpt2_text.scm                      # Mini GPT-2 causal Transformer trained on text

# Homoiconic DL Compiler & Execution Tracing
./litorch examples/homoiconic-ai/autotune_model_demo.scm            # Hardware-aware auto-tune-model (PyTorch / Triton / XLA / OpenVINO)
./litorch examples/homoiconic-ai/homoiconic_dl_compiler_demo.scm    # Graph Fusion + Z3 Shape Proofs + Zero-Tape AD
./litorch examples/homoiconic-ai/triton_gpu_demo.scm                # Zero-Python AOT Triton Metal/SPIR-V/CUBIN GPU kernels & fusion benchmark
./litorch examples/homoiconic-ai/xla_shardy_demo.scm                # StableHLO / XLA / Shardy 2x2 SPMD & TPU/GPU PJRT demo
./litorch examples/homoiconic-ai/xla_gpu_bench.scm                  # PyTorch Eager vs AOT Triton vs OpenXLA/PJRT & 4xH200 Shardy benchmark
./litorch examples/homoiconic-ai/cwm_trace_demo.scm                 # C++ VM execution traces for Code World Models

# GUI, Plotting, Vision & System
./litorch examples/gui-plotting/plot_interactive_demo.scm           # Interactive Matplotlib-style Qt 6 Plot Studio
./litorch examples/gui-plotting/gui_tensor_demo.scm                 # Live animated PyTorch Tensor visualizer in Qt 6
./litorch examples/vision/image_demo.scm                            # Tensor image processing studio
./litorch examples/system/os_shell_demo.scm                         # POSIX & Lisp shell pipelines
./litorch examples/system/remote_session_demo.scm                   # Remote GPU training + live local Qt 6 monitor
```

Or load any GUI example interactively inside `./litorch` without blocking the prompt:

```scheme
litorch> (load "examples/gui-plotting/gui_tensor_demo.scm")
```
