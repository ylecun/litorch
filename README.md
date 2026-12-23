# LiTorch

**Lisp malleability, Lush-style inline C++17 speed, and full PyTorch (`libtorch`) GPU/autograd power — in one interactive, homoiconic environment.**

LiTorch is a C++17 Scheme/OOP interpreter and two-tier compiler built natively on PyTorch (`libtorch`) for **Linux** (CPU, Intel Arc `xpu`, NVIDIA `cuda`, OpenVINO `NPU`), **macOS** (Apple Silicon `mps` & Intel), and **Windows** (WSL2 or native MSVC + CMake). It lets Python & PyTorch developers keep familiar tensor ergonomics (`{W @ x + b}`, `(M [1:4, ::-1])`, `(import "nnlib" as 'nn)`, Hugging Face `.safetensors`, local PyTorch ↔ LiTorch translators) while unlocking compile-time macros, inline differentiable C++17 kernels, deterministic O(1) tensor deallocation, a self-hosted homoiconic DL compiler, and a non-blocking live REPL & Qt 6 IDE.

> **New to LiTorch?** Start with the **[Friendly Guided Tour (No Lisp or Autograd Needed)](docs/teaser_general.md)**, the **[3-Minute Teaser for Python & PyTorch Developers](docs/teaser.md)** (or run `./litorch examples/core/teaser.scm`), and the **[Complete LiTorch Tutorial](docs/tutorial.md)**.

---

## Architecture at a Glance

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  Interactive Surfaces:  GNU Readline REPL  │  Qt 6 IDE (litorch-ide)  │ CLI  │
├──────────────────────────────────────────────────────────────────────────────┤
│  Language Frontend:  Scheme + Dot-OOP + Macros + {Infix} + [Slice] + Match   │
│                      Python-style Modules (import ... as) & ./lipip packages │
├──────────────────────────────────────┬───────────────────────────────────────┤
│  Tier 1 — Direct-Threaded Stack VM   │  Tier 2 — Lush-Style C++17 Compiler   │
│  Auto-compiled bytecode, fused ops,  │  define-native, c-inline, OpenMP,     │
│  tail-call optimization, live break  │  define-native-autograd (cached .so)  │
├──────────────────────────────────────┴───────────────────────────────────────┤
│  Runtime Core:  libtorch (CPU/XPU/CUDA/MPS)  │  Deterministic O(1) RC + GC   │
│                 C/C++ FFI (libffi + headers) │  C++ VM Execution Tracer      │
├──────────────────────────────────────────────────────────────────────────────┤
│  Core Libraries (lib/)         │  14 Core Packages + 5 Sibling Repos (lipip) │
│  nnlib, optim, image, audio,   │  Core: dl_opt, shape_verify, ad_compile,    │
│  video, data, openvino,        │  sym, z3, jepa, diffusion, fixedpoint,      │
│  profile, remote, match, pkg   │  translate, trace, dwim, os (+ litorch-ide, │
│                                │  -cad, -music, -sim, -math via ./lipip)     │
└────────────────────────────────┴─────────────────────────────────────────────┘
```

## Key Highlights

- **Scheme + Dot-Notation OOP + Pythonic Ergonomics**: Lexical closures, proper TCO, compile-time `define-macro`, algebraic `match`, `{W @ x + b}` infix math, `[1:4, ::-1]` tensor slicing, isolated `(import "nnlib" as 'nn)` namespaces, `./lipip` package manager (supporting multi-package Git `#subdir` repos, out-of-tree C++ extensions, and `--sys-deps` OS library resolution), and inline docstrings inspected live with `(help)`, `(doc)`, `(apropos)`, and `:p`.
- **Two-Tier Compiler**: Automatic direct-threaded bytecode VM (outperforming CPython 3.13 on pure recursion/loops, with checked `int64` overflow promotion) + Lush-style inline C++17/C++20 transpiler (`define-native`, `c-inline`, `define-native-autograd`) compiled directly via `exec-argv` with `-O3 -march=native` and content-hashed caching (~65–75× faster than Python).
- **First-Class PyTorch (`libtorch`) & Deterministic GC**: Functional (`tensor-*`, `nn-*`, `linalg-*`, `fft-*`) and OOP (`(t.matmul b)`, `(loss.backward!)`) tensor APIs, `lib/nnlib` (`Module` with automatic field-based parameter, buffer, and submodule discovery, ResNet/ConvNeXt/ViT/GPT, EBMs, CTP-JEPA, `AssociativeMemory`, native `.safetensors` Hugging Face Hub), and O(1) reference-counted memory reclamation with Bacon-Rajan cycle collection.
- **Homoiconic DL Compiler & Neuro-Symbolic Suite**: Algebraic graph optimizer & multi-backend GPU fused kernel codegen (`nvcc` CUDA, Apple Metal/MPS, Intel XPU/SYCL with zero-copy strided broadcasting, mixed precision, and CPU OpenMP fallback in `packages/dl_opt` & `packages/sym`), Microsoft Z3 static symbolic tensor shape verifier (`packages/shape_verify`), zero-tape CPU/GPU source-to-source Reverse/Forward AD (`packages/ad_compile`), and CWM VM tracing (`packages/trace`).
- **Modular Sibling-Repo Ecosystem via `lipip`**: Install domain suites on demand without bloating the core build — [`litorch-ide`](https://github.com/ylecun/litorch-ide) (`gui`, `plot`, `ide`, `remote_session`), [`litorch-cad`](https://github.com/ylecun/litorch-cad) (`gl3d`, `opencsg`, `cgal`), [`litorch-music`](https://github.com/ylecun/litorch-music) (`music`, `modular`, `analog_synth`, `eurorack_gui`, `neural_synth`, `jazz_*`), [`litorch-sim`](https://github.com/ylecun/litorch-sim) (`mujoco`, `raylib`, `control`, `rl`), and [`litorch-math`](https://github.com/ylecun/litorch-math) (`nummath`, `pde`, `sat`, `combopt`, `graph`, `nevergrad`, `symreg`, `prob`, `gofai`, `lean`, `proof_world_model`, `faiss`, `llm`).
- **Bidirectional PyTorch Translators & DWIM**: 100% local offline PyTorch ↔ LiTorch AST & `torch.fx` translators (`packages/translate`, `scripts/torch2litorch.py`, `scripts/litorch2torch`), plus compile-time natural-language synthesis (`packages/dwim`).

---

## Quick Start Matrix

| Platform / Goal | Command |
|---|---|
| **Linux (auto-detect Python PyTorch, ABI, C++20, CUDA/XPU)** | `make -j$(nproc)` |
| **Linux (Intel Arc XPU)** | `./scripts/setup_intel_accel.sh --xpu` or `make -j$(nproc) USE_XPU=1` |
| **Linux (NVIDIA CUDA)** | `make -j$(nproc) USE_CUDA=1` (auto-linked when `libtorch_cuda.so` is present) |
| **Linux (OpenVINO NPU/GPU)** | `./scripts/setup_intel_accel.sh --openvino` or `make openvino` |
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
- **[Overview, Building (Linux, macOS & Windows) & CLI/REPL Guide](docs/README.md)** — Prerequisites, build flags, WSL2/MSVC setup, REPL shortcuts, debugger, and repository map
- **[Examples Catalog](examples/README.md)** — 35+ runnable demos organized by domain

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

### Bundled Packages (`packages/`, managed via `./lipip`)

Self-contained optional domain packages in `packages/` (immediately importable with `(import "<name>")` and listed in [`packages/registry.scm`](packages/registry.scm)):

- **Deep Learning**
  - [JEPA, CTP-JEPA & Hierarchical JEPA (`packages/jepa`)](docs/jepa.md) — Standard `JEPA`, `MaskedJEPA` (I-JEPA), `CTPJEPA`, `ActionConditionedJEPA` (GD-MPC & exp-weighted CEM), Multi-Timescale `HierarchicalJEPA` (top-down conditioning & coarse-to-fine planning), **SVReg**, **Slow-SVReg** & **`GatedResidualPredictor`** (arXiv:2611.35007), VICReg, SIGReg & Content–Geometry diagnostics
  - [Diffusion, Score-Based, Flow Matching, Consistency & DAE (`packages/diffusion`)](docs/diffusion.md) — Unified `VectorFieldEBM < EBM` hierarchy bridging scalar EBMs (`EnergyGradientEBM`, DSM & Sliced Score Matching) with direct vector-field models: `DenoisingAutoencoder` (Tweedie score & manifold energy), `ScoreModel` (NCSN + Annealed Langevin), `DDPM`/`DDIM` (`eps`/`x0`/`v`-pred + CFG), `EDMDiffusion` (Karras Heun), `FlowMatching` (Rectified Flow, OT-CFM, Trig/VP, Reflow & continuous `log-prob`), `ConsistencyModel` (1-step & multistep), `EMAWeights`, `TimeCondMLP` & `TimeCondUNet2d`
  - [Implicit Fixed-Point Dynamics, RBP, DEQ & OptNet (`packages/fixedpoint`)](docs/fixedpoint.md) — Constant $O(1)$-memory implicit differentiation (Almeida 1987, Pineda 1987, LeCun 1988, Bai et al. 2019, Amos OptNet) without BPTT or energy/vector-field constraints: Picard/Anderson/Broyden/ODE solvers, matrix-free RBP/Anderson/GMRES/BiCGSTAB/Exact/JFB/Phantom adjoints, `AlmeidaPinedaRNN`, `DEQLayer`, `MonotoneDEQ`, non-conservative `AttractorMemory`, differentiable box/simplex/QP `ImplicitOptLayer` & `EnergyFixedPoint` bilevel EBM bridge
  - [Native Hugging Face Open-Weights LLM Runtime (`packages/llm`)](docs/llm.md) — Qwen3, Llama 3, Ministral 3 / Mistral: RoPE, GQA, KV-cache, sharded `.safetensors`, C++17 BPE tokenizer & streaming generation
  - [Reinforcement Learning Suite (`packages/rl`)](docs/rl.md) — Gymnasium-style envs, Replay/PER/GAE buffers, Value/Policy Iteration, Bandits (UCB1/Thompson), Tabular RL (Q-Learning, SARSA, Double-Q, TD($\lambda$), Dyna-Q), Deep Discrete RL (Double/Dueling DQN, REINFORCE, A2C, PPO), Continuous Control (DDPG, TD3, SAC) & MCTS
- **Homoiconic DL Compiler, Symbolic AI, Reasoning & World Models**
  - [Homoiconic Deep Learning Compiler Suite (`packages/dl_opt`, `packages/shape_verify`, `packages/ad_compile`)](docs/dl_compiler.md) — Graph fusion, Z3 static shape proofs & zero-tape OpenMP AD
  - [Symbolic Codegen, Control/MPC, PPL & Z3 SMT (`packages/sym`, `packages/control`, `packages/prob`, `packages/z3`)](docs/advanced_libraries.md)
  - [Lean 4 Bridge & Proof World Model (`packages/lean`, `packages/proof_world_model`)](docs/lean.md) — Persistent tactic server & JEPA proof search
  - [Execution Tracing for Code World Models (`packages/trace`)](docs/tracing.md) — C++ VM state-transition JSONL traces
  - [DWIM Code Synthesis & Bidirectional PyTorch ↔ LiTorch Translators (`packages/dwim`, `packages/translate`, `packages/py_compat`)](docs/translators.md)
- **Applied Mathematics & PDEs**
  - [Applied Mathematics & Numerical Methods (`packages/nummath`)](docs/nummath.md) — ODEs/Neural ODEs, quadrature, roots, splines, special functions, matrix functions, iterative linalg, wavelets/DCT, stats/Kalman, Sinkhorn OT, PDEs, LP/QP/ADMM
  - [Numerical Optimization Submodule (`packages/nummath/optim.scm`)](docs/optim.md) — Strong-Wolfe CG, BFGS, L-BFGS, Newton-CG, Nelder-Mead
  - [Multi-Paradigm PDE Solving Suite (`packages/pde`)](docs/pde.md) — Spectral/Multigrid elliptic, ADI heat, MUSCL-TVD FVM & HLL Compressible Euler, Navier-Stokes, Split-Step Schrödinger, 1D/2D P1 FEM & eigenmodes, PINNs & Inverse PDEs
  - [Symbolic Regression Suite (`packages/symreg`)](docs/symreg.md) — Homoiconic PySR-style Evolutionary GP + PyTorch Autograd constant optimization, SINDy sparse equation & ODE discovery (STLSQ), Differentiable Equation Learner (EQL), Pareto frontier & LaTeX/PyTorch export
  - [Zeroth-Order Optimization Suite (`packages/nevergrad`)](docs/nevergrad.md) — Facebook Nevergrad-inspired gradient-free ask-and-tell optimization (`CMA`, `DiagonalCMA`, `TwoPointsDE`, `PSO`, `SPSA`, `TBPSA`, `BayesOpt`, `NGOpt` wizard, mixed `Instrumentation`, constrained & parallel search)
- **Algorithms**
  - [Graph Theory & Algorithms (`packages/graph`)](docs/graph.md) — NetworkX-style `Graph`/`DiGraph`, BFS/DFS, Tarjan SCC/bridges/articulation points, Dijkstra/A\*/Bellman-Ford/Floyd-Warshall, Kruskal/Prim MST, Edmonds–Karp max-flow/min-cut, bipartite matching, DSATUR coloring, Bron–Kerbosch cliques, PageRank, Brandes betweenness, spectral clustering & PyTorch/GNN bridges
  - [CDCL SAT, MaxSAT & Constraint Encoding Suite (`packages/sat`)](docs/sat.md) — 2-watched literals, 1-UIP conflict learning w/ minimization, VSIDS heap, phase saving, Luby restarts, incremental `push!`/`pop!`, assumptions & UNSAT cores, Tseitin S-expr compiler, Sinz cardinality & BDD Pseudo-Boolean constraints, DIMACS CNF/WCNF I/O, WalkSAT/ProbSAT/PyTorch batched MaxSAT, Core-Guided WPM1 MaxSAT, N-Queens, Sudoku & Graph Coloring
  - [Combinatorial Optimization Suite (`packages/combopt`)](docs/combopt.md) — Two-Phase Simplex LP & Branch-and-Cut MILP (`MILPModel`), QUBO/Ising PyTorch Parallel SA, Parallel Tempering, Tabu, Autograd Relaxation & Goemans–Williamson SDP Max-Cut, Hungarian `O(n^3)`, Knapsack, Bin Packing, TSP (Held-Karp/B&B/2-Opt/Or-Opt/ILS/SA/ACO), CVRP, Knuth Algorithm X Exact Cover, Set Cover, Max-Clique/MVC/MIS/Coloring, Job-Shop/Makespan Scheduling & SA/Tabu/GA/LNS metaheuristics
  - [Meta FAISS Vector Similarity Search & Clustering (`packages/faiss`)](docs/faiss.md)
  - [GOFAI Symbolic & Neuro-Symbolic Inference Engine (`packages/gofai`)](docs/gofai.md) — Unification, Prolog, MYCIN, differentiable soft-logic, CSP, STRIPS, Frames
- **IDE, GUI & Plotting**
  - [Matplotlib-Style Plotting Package (`packages/plot`)](docs/plot.md) — Familiar `pyplot` & OOP `Figure`/`Axes` API (2D/3D charts, contours, heatmaps, themes, Qt 6 viewer & PNG/SVG export)
  - [LiTorch IDE (`packages/ide`)](docs/ide.md) — Self-hosted Qt 6 Editor (Emacs/Standard/Vim), live REPL, Inspector & Translator (`./scripts/litorch-ide`)
  - [Qt 6 OOP GUI Toolkit & Live REPL (`packages/gui`)](docs/gui.md)
- **3D Graphics & CAD**
  - [3D Graphics — Qt 6 + OpenGL 3.3 Core (`packages/gl3d`)](docs/gl3d.md)
  - [OpenCSG Programmatic 3D Solid Modeling (`packages/opencsg`)](docs/opencsg.md)
  - [CGAL Exact Computational Geometry & B-Rep CAD (`packages/cgal`)](docs/cgal.md)
- **Simulation, Robotics, and Game Engines**
  - [MuJoCo Physics & Robotics Interface (`packages/mujoco`)](docs/mujoco.md)
  - [raylib 5.5 Game Engine & PyTorch Tensor Bridge (`packages/raylib`)](docs/raylib.md)
- **Real-Time Music, Synthesizers & Neural Music**
  - [Real-Time Music Systems Interface (`packages/music`)](docs/music.md) — PipeWire/ALSA (Linux) & CoreAudio/CoreMIDI (macOS)
  - [Differentiable Eurorack Modular Synthesizer (`packages/modular`, `packages/eurorack_gui`, `packages/analog_synth`)](docs/modular.md)
  - [Neural Music Systems (`packages/neural_synth`, `packages/jazz_composer`, `packages/jazz_chords`)](docs/neural_music.md)
- **System**
  - [System, POSIX & Lisp Shell Library (`packages/os`)](docs/os.md) — Native C++17 POSIX interface (`build/liblitorch_os.so`: FDs, pipes, `poll`, `flock`, `stat`, signals, users/groups, CPU/RAM/disk/process stats), Pythonic `Path` OOP class, recursive `**` globbing & `shutil`/tempfiles, safe `argv` `Process`/`run` & real kernel `sh-pipe` pipelines, Lisp versions of common shell commands (`ls`, `ll`, `cd`, `pwd`, `find`, `grep`, `sed`, `tr`, `cut`, `wc`, `head`, `tail`, `sort-lines`, `uniq`, `diff-lines`, `tree`, `ps`, `df`, `du`, `free-mem`, `tar`/`gzip`/`zip`, `|>`), TCP/UDP sockets & HTTP client, time/dates, regex, SHA-256/MD5/CRC-32/Base64 & JSON/CSV/INI/TOML I/O
  - [Remote Interactive Sessions & Cluster Monitor (`packages/remote_session`)](docs/remote_session.md) — Launch & control remote SSH / Slurm GPU cluster / TCP LiTorch sessions from a local Live REPL with local interactive Qt 6 metric plots, tensor frame streaming & live parameter sliders

---

## Selected Examples

Browse all 65+ runnable examples in **[examples/README.md](examples/README.md)** (organized by the same sections as above):

```bash
# Core Language & Compiler
./litorch examples/core/teaser.scm                                  # 5-second live feature tour
./litorch examples/core/bench_fib.scm                               # Bytecode VM vs define-native C++17 benchmark

# Deep Learning (nnlib, JEPA, Diffusion, LLM, RL)
./litorch examples/deep-learning/lenet_mnist_gui.scm --run          # LeNet-5 CNN + live Qt 6 hyperparameter dashboard
./litorch examples/deep-learning/jepa_world_model_demo.scm          # JEPA Hierarchy & Slow-SVReg showcase
./litorch examples/deep-learning/diffusion_demo.scm                 # Unified EBM, DAE, DDPM/DDIM, EDM, OT-CFM & Consistency demo
./litorch examples/deep-learning/diffusion_gui_demo.scm             # Interactive Qt 6 Drawing Pad & Live Diffusion/Flow Studio
./litorch examples/deep-learning/fixedpoint_gui_demo.scm            # Interactive Qt 6 Fixed-Point Attractor & RBP/DEQ Studio
./litorch examples/deep-learning/llm_chatbot_demo.scm               # Local streaming Qwen3-0.6B chatbot
./litorch examples/deep-learning/rl_gui_demo.scm                    # Interactive Qt 6 Reinforcement Learning Studio

# Homoiconic DL Compiler, Reasoning & Tracing
./litorch examples/homoiconic-ai/homoiconic_dl_compiler_demo.scm    # Graph Fusion + Z3 Shape Proofs + Zero-Tape AD
./litorch examples/homoiconic-ai/proof_world_model_demo.scm         # Lean 4 Kernel + JEPA Proof World Model
./litorch examples/homoiconic-ai/cwm_trace_demo.scm                 # C++ VM execution traces for Code World Models

# Applied Mathematics & PDEs
./litorch examples/applied-math/nummath_demo.scm                    # Special functions, RK45, Riccati & Sinkhorn OT
./litorch examples/applied-math/pde_gui_demo.scm                    # Interactive Qt 6 Multi-Paradigm PDE Studio
./litorch examples/applied-math/optim_gui_demo.scm                  # Interactive Qt 6 Optimizer Race (CG/BFGS/L-BFGS)
./litorch examples/applied-math/symreg_demo.scm                     # Symbolic regression (SINDy, GP+Autograd, EQL)

# Algorithms (Graph, SAT, CombOpt, FAISS, GOFAI)
./litorch examples/algorithms/graph_demo.scm                        # Spectral communities, PageRank, MST & coloring
./litorch examples/algorithms/sat_demo.scm                          # CDCL SAT, MaxSAT & constraint encodings
./litorch examples/algorithms/combopt_demo.scm                      # MILP, QUBO/Ising SA, Max-Cut, TSP & scheduling
./litorch examples/algorithms/gofai_demo.scm                        # Prolog, MYCIN, Soft-Logic, CSP, STRIPS & Frames

# GUI/Plotting, 3D/CAD, Robotics/Games, Music & System
./litorch examples/gui-plotting/plot_interactive_demo.scm           # Interactive Matplotlib-style Qt 6 Plot Studio
./litorch examples/3d-cad/cgal_demo.scm                             # CGAL 6.x Exact B-Rep CAD Studio
./litorch examples/simulation-games/mujoco_demo.scm                 # MuJoCo 3D Robotics & PyTorch DARE-LQR Studio
./litorch examples/simulation-games/lunar_lander.scm                # Lunar Lander arcade game (with PD Autopilot)
./litorch examples/music-audio/eurorack_studio.scm                  # Interactive 26-Module Differentiable Eurorack Studio
./litorch examples/system/remote_session_demo.scm                   # Remote GPU training + live local Qt 6 monitor
```

Or load any GUI example interactively inside `./litorch` without blocking the prompt:

```scheme
litorch> (load "examples/simulation-games/lunar_lander.scm")
litorch> (game.set-autopilot! #t)
```
