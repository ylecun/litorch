# LiTorch Installable Package Catalog

This page lists every package registered in [`packages/registry.scm`](../packages/registry.scm) and manageable via **`./lipip`** (or `(install-package "<name>")` inside the LiTorch REPL).

Packages are organized into three tiers:
1. **[Installable Packages from Official Sibling Repositories](#1-installable-packages-from-official-sibling-repositories-28-packages)** — 28 specialized domain packages across 4 GitHub repositories (`litorch-math`, `litorch-cad`, `litorch-sim`, `litorch-music`), installed cleanly into `local/` via `./lipip install <pkg>`.
2. **[Core Bundled Packages (`packages/`)](#2-core-bundled-packages-packages-19-packages)** — 19 core packages included with LiTorch (immediately importable with `(import "<name>")`, with optional native builds via `./lipip`).
3. **[Built-in Standard Libraries (`lib/`)](#3-built-in-standard-libraries-lib-8-libraries)** — 8 core standard libraries shipping in `lib/` (some with optional native extensions).

---

## Quick `lipip` Commands

```bash
./lipip list                                  # List installed, bundled & remote packages
./lipip search <query>                        # Search registry by keyword
./lipip show <pkg>                            # Show metadata, dependencies, examples & docs
./lipip install <pkg>                         # Install into local/ (packages + examples + docs)
./lipip install <pkg> --sys-deps              # Also install required OS libraries (apt/brew/dnf/conda)
./lipip install <pkg> --user                  # Install into user-global ~/.litorch/
./lipip install gh:ylecun/litorch-math        # Install an entire sibling repository bundle
./lipip examples [pkg]                        # List runnable examples installed under local/examples/
./lipip sysdeps <pkg>                         # Check missing native OS library dependencies
./lipip remove <pkg>                          # Uninstall a package
```

Inside the LiTorch REPL:

```scheme
(list-packages)
(search-packages "optimization")
(package-info "nummath")
(install-package "nummath")
(import "nummath" as 'nm)
```

For full details on writing, publishing, and managing packages, see [Module & Package System (`docs/packages.md`)](packages.md).

---

## 1. Installable Packages from Official Sibling Repositories (28 Packages)

Each package below installs cleanly into `local/` with its bundled examples and documentation. You can install individual packages (`./lipip install <pkg>`) or an entire repository bundle (`./lipip install gh:ylecun/<repo>`).

### 1.1 Mathematics, Algorithms, Symbolic AI & LLMs — [`ylecun/litorch-math`](https://github.com/ylecun/litorch-math)

Install all 13 packages at once: `./lipip install gh:ylecun/litorch-math`

| Package | Alias | Install Command | Native / System Deps | Description |
| :--- | :---: | :--- | :--- | :--- |
| **`nummath`** | `nm` | `./lipip install nummath` | Pure LiTorch | Applied mathematics & numerical methods: ODEs (RK45/BDF/Verlet/Neural ODEs), adaptive quadrature, root finding, splines, special functions, matrix functions (`expm`/`logm`/`sqrtm`/CARE/DARE), iterative linear algebra (CG/GMRES/Lanczos/rSVD), wavelets/DCT, Kalman/EKF/UKF, Sinkhorn OT, LP/QP/ADMM, and strong-Wolfe CG/BFGS/L-BFGS/Newton-CG optimization (`nummath.optim`). |
| **`pde`** | `pde` | `./lipip install pde` | Pure LiTorch | Multi-paradigm PDE solving suite: Spectral/FFT & Geometric Multigrid elliptic solvers, Peaceman-Rachford 2D ADI heat, MUSCL-TVD Finite Volumes & HLL 1D Compressible Euler (Sod shock tube), Gray-Scott & Cahn-Hilliard, 2D incompressible Navier-Stokes, split-step quantum Schrödinger, 1D/2D triangular P1 FEM & eigenmodes, and Physics-Informed Neural Networks (PINNs). |
| **`sat`** | `sat` | `./lipip install sat` | Pure LiTorch | Industrial-style CDCL SAT, MaxSAT & constraint encoding suite: 2-watched literals, 1-UIP conflict learning with minimization, VSIDS heap, phase saving, Luby restarts, incremental `push!`/`pop!`, assumptions & UNSAT cores, Tseitin S-expression compiler, Sinz cardinality & BDD Pseudo-Boolean constraints, DIMACS CNF/WCNF I/O, WalkSAT/ProbSAT/PyTorch batched MaxSAT, and Core-Guided WPM1 MaxSAT. |
| **`combopt`** | `co` | `./lipip install combopt` | Pure LiTorch | Combinatorial optimization suite: Two-Phase Simplex LP & Branch-and-Cut MILP (`MILPModel`), QUBO/Ising PyTorch Parallel Simulated Annealing, Parallel Tempering, Tabu Search, Goemans-Williamson SDP Max-Cut, $O(n^3)$ Hungarian assignment, Knapsack, Bin Packing, TSP, CVRP, Knuth's Algorithm X Exact Cover, Set Cover, Max-Clique/MVC/MIS/Coloring, Job-Shop Scheduling, and SA/Tabu/GA/LNS metaheuristics. |
| **`graph`** | `gr` | `./lipip install graph` | Pure LiTorch | NetworkX-style graph theory & algorithms library: `Graph`/`DiGraph`, BFS/DFS, Tarjan SCC/bridges/articulation points, topological sort, Dijkstra/A\*/Bellman-Ford/Floyd-Warshall, Kruskal/Prim MST, Edmonds-Karp max-flow/min-cut, bipartite matching, DSATUR coloring, Bron-Kerbosch cliques, Hierholzer Eulerian paths, PageRank, HITS, Brandes betweenness, spectral clustering, modularity, and PyTorch/GNN tensor bridges. |
| **`nevergrad`** | `ng` | `./lipip install nevergrad` | Pure LiTorch | Meta Nevergrad-inspired zeroth-order (gradient-free) optimization suite: ask-and-tell API, mixed continuous/log/discrete/categorical `Instrumentation`, 15 solvers (CMA-ES, DiagonalCMA, (1+1)-ES, DE/TwoPointsDE, PSO, SPSA, TBPSA, Nelder-Mead, Powell, Halton/LHS QMC, GP Bayesian Optimization, NGOpt wizard), constrained & parallel search, and BBOB benchmarks. |
| **`symreg`** | `sr` | `./lipip install symreg` | Pure LiTorch | Homoiconic symbolic regression suite: PySR-style Evolutionary Genetic Programming + PyTorch Autograd constant optimization, SINDy sparse equation & ODE discovery (STLSQ), Differentiable Equation Learner (`EQLRegressor`), algebraic simplifier, symbolic differentiation, Pareto frontier, and LaTeX/PyTorch export. |
| **`prob`** | `prob` | `./lipip install prob` | Pure LiTorch | Differentiable probabilistic programming language (PPL): 9 probability distributions with exact log-probs and reparameterized sampling, MAP estimation, Stochastic Variational Inference (SVI), Hamiltonian Monte Carlo (HMC), and Importance Sampling. |
| **`gofai`** | `gofai` | `./lipip install gofai` | Pure LiTorch | Classical symbolic & neuro-symbolic AI inference engine: Robinson unification with occurs-check, Prolog backward chaining with proof trees, MYCIN forward chaining with certainty factors, differentiable PyTorch soft-logic, AC-3/MRV CSP solver, STRIPS A\* planner, and Minsky Frames. |
| **`lean`** | `lean` | `./lipip install lean` | Lean 4 (`build/lean_tactic_server`) | Persistent Lean 4.x tactic JSON-RPC server bridge providing $O(1)$ branching proof states and direct tactic execution from LiTorch. |
| **`proof_world_model`** | `pwm` | `./lipip install proof_world_model` | Uses `lean` + `jepa` | JEPA Action-Conditioned Proof World Model, Code World Model (CWM) proof-trace recording, and Best-First Lean 4 proof search. |
| **`faiss`** | `faiss` | `./lipip install faiss --sys-deps` | `libfaiss` (`build/liblitorch_faiss.so`) | Native C++17 Meta FAISS vector similarity search (`Flat`, `IVF`, `SQ8`, `PQ`, `HNSW`), K-Means clustering, GPU/CPU retrieval, and integration with `AssociativeMemory`. |
| **`llm`** | `llm` | `./lipip install llm` | Pure LiTorch + C++17 native cache | Native Hugging Face open-weights LLM runtime (Qwen3, Qwen2.5, Llama 3, Mistral, Ministral 3, SmolLM2): RoPE, GQA, QK-RMSNorm, SwiGLU, incremental KV-cache, sharded `.safetensors` loader/saver, zero-dependency C++17 BPE tokenizer, and streaming chat generation. |

---

### 1.2 3D Graphics & Parametric / B-Rep CAD — [`ylecun/litorch-cad`](https://github.com/ylecun/litorch-cad)

Install all 3 packages at once: `./lipip install gh:ylecun/litorch-cad --sys-deps`

| Package | Alias | Install Command | Native / System Deps | Description |
| :--- | :---: | :--- | :--- | :--- |
| **`gl3d`** | `gl` | `./lipip install gl3d --sys-deps` | Qt 6 OpenGL, OpenGL (`build/liblitorch_gl3d.so`) | Hardware-accelerated Qt 6 + OpenGL 3.3 Core 3D Scene viewer (`Scene3D`) with mouse Orbit/Pan/Zoom, Blinn-Phong & custom GLSL 3.30 shaders, procedural meshes, live PyTorch tensor heightfields, Wavefront `.obj` loading, `mat4-*` transforms, and `->tensor`/`save!` capture. |
| **`opencsg`** | `csg` | `./lipip install opencsg --sys-deps` | Qt 6 OpenGL, OpenGL (`build/liblitorch_opencsg.so`) | OpenCSG 1.8.2 interactive parametric 3D solid modeling with OpenSCAD-style primitives, linear/rotational extrusions, polar/linear arrays, arbitrarily nested DNF booleans (`csg-union`/`difference`/`intersection`), interactive `CSGViewer`, vectorized PyTorch ray-casting, and binary STL export. |
| **`cgal`** | `cgal` | `./lipip install cgal --sys-deps` | CGAL 6.x, Eigen, GMP, MPFR (`build/liblitorch_cgal.so`) | Exact computational geometry & B-Rep solid modeling (`CGALMesh`): exact corefinement & Nef polyhedron booleans, 3D convex hull, exact 3D Minkowski sum, plane clipping, isotropic remeshing, simplification, smoothing, hole filling, exact volume/centroid/inertia, AABB-tree SDF/raycast into PyTorch tensors, 2D polygon offsetting, and STL/OBJ/OFF/PLY I/O. |

---

### 1.3 Physics Simulation, Robotics, Games, Control & RL — [`ylecun/litorch-sim`](https://github.com/ylecun/litorch-sim)

Install all 4 packages at once: `./lipip install gh:ylecun/litorch-sim`

| Package | Alias | Install Command | Native / System Deps | Description |
| :--- | :---: | :--- | :--- | :--- |
| **`mujoco`** | `mj` | `./lipip install mujoco` | MuJoCo C++ SDK (`build/liblitorch_mujoco.so`) | Native C++17 Google DeepMind MuJoCo physics & robotics simulation (`MjModel`, `MjSim`, `MjViewer`) bridged to PyTorch tensors for states, controls, Jacobians, mass matrices, contacts, finite-difference LQR linearization, deterministic snapshots, and 3D OpenGL rendering. |
| **`raylib`** | `rl` | `./lipip install raylib` | raylib 5.5 (`build/liblitorch_raylib.so`) | Native C++17 raylib 5.5 game engine & 2D/3D hardware renderer with GLSL shaders, procedural meshes/heightfields, audio, input, and zero-copy RenderTexture ↔ PyTorch Tensor bridges (includes Lunar Lander, Spacewar, Air Taxi & Truck Backer-Upper demos). |
| **`control`** | `ctrl` | `./lipip install control` | Pure LiTorch | Trajectory optimization & Model Predictive Control (MPC): Cross-Entropy Method (CEM), Model Predictive Path Integral (MPPI), differentiable Shooting MPC, and iterative LQR (iLQR). |
| **`rl`** | `rl` | `./lipip install rl` | Pure LiTorch | Complete Reinforcement Learning suite: Gymnasium-style environments, Replay/PER/GAE buffers, Value & Policy Iteration, Bandits (ε-greedy, UCB1, Thompson), Tabular RL (Q-Learning, SARSA, Double-Q, TD(λ), Dyna-Q), Deep Discrete RL (Double/Dueling DQN, REINFORCE, A2C, PPO), Continuous Control (DDPG, TD3, SAC w/ auto-alpha), and MCTS. |

---

### 1.4 Real-Time Music, Synthesizers & Neural Audio — [`ylecun/litorch-music`](https://github.com/ylecun/litorch-music)

Install all 8 packages at once: `./lipip install gh:ylecun/litorch-music --sys-deps`

| Package | Alias | Install Command | Native / System Deps | Description |
| :--- | :---: | :--- | :--- | :--- |
| **`music`** | `mus` | `./lipip install music --sys-deps` | ALSA on Linux / CoreAudio on macOS (`build/liblitorch_music.so`) | Low-latency real-time PipeWire/ALSA (Linux) & CoreAudio/CoreMIDI (macOS) PCM audio streaming (`AudioOut`/`AudioIn`), MIDI I/O (`MidiPort`/`MidiOut`/`MidiIn`), music theory helpers, and real-time `PolySynth`. |
| **`midi_tracker`** | `trk` | `./lipip install midi_tracker` | Uses `music` / `gui` | Full MIDI Tracker library and app: pattern editor, sub-tick FX sequencer, Standard MIDI File (`.mid`) import/export, and multi-timbral synthesizer playback. |
| **`analog_synth`** | `synth` | `./lipip install analog_synth` | Uses `music` | Polyphonic Minimoog / EMS VCS3-inspired analog synthesizer with ladder filter, ADSR envelopes, LFOs, MIDI control, and real-time audio output. |
| **`modular`** | `mod` | `./lipip install modular` | Pure LiTorch + C++17 native cache | Composable, end-to-end differentiable Eurorack modular synthesizer (`Rack` patchbay & 24+ audio/CV modules) powered by custom C++17 `define-native-autograd` BPTT kernels for gradient-based sound matching. |
| **`eurorack_gui`** | `euro` | `./lipip install eurorack_gui` | Uses `modular` + `gui` | Interactive Eurorack Studio Qt 6 GUI featuring a live module rack, VCS3/MatrixBrute bipolar pin-matrix patchbay, and real-time autograd sound matching. |
| **`neural_synth`** | `nsynth` | `./lipip install neural_synth` | Pure LiTorch | Differentiable causal À Trous ConvNet neural audio synthesizer (`NeuralSynth`, `TimbreBank`, `NeuralSynthStreamer`) supporting DDSP features and MIDI-driven synthesis. |
| **`jazz_composer`** | `jazz` | `./lipip install jazz_composer` | Pure LiTorch | Bebop & Hardbop 3-track piano-roll jazz composer (`JazzPianoRollPredictor`) conditioned on chord chroma & metrical features, plus dataset extraction and `neural_synth` rendering. |
| **`jazz_chords`** | `jchords` | `./lipip install jazz_chords` | Pure LiTorch | Jazz chord progression modeling, voicings, accompaniment, and corpus Transformer (`JazzChordsDataset`, `JazzChordPredictor`) with $O(1)$ 12-key transposition. |

---

## 2. Core Bundled Packages (`packages/`, 19 Packages)

These packages ship directly inside the core LiTorch repository under `packages/`. They are immediately importable via `(import "<name>" as '<alias>)` (and native backends like `gui`, `os`, `triton`, or `z3` can also be built/configured via `./lipip install <pkg> --sys-deps` or `make`).

| Category | Package | Alias | Native / System Deps | Docs | Description |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Deep Learning** | **`jepa`** | `jepa` | Pure LiTorch | [jepa.md](jepa.md) | Principled JEPA class hierarchy: multi-modal 5D `State`, typed `Cost` & safety constraints (Augmented Lagrangian), EBM Inferencers, `XPJEPA` (Siamese/EMA), `CTPJEPA` (SVReg, Slow-SVReg & `GatedResidualStatePredictor`), `HierarchicalJEPA`, and Content-Geometry diagnostics. |
| **Deep Learning** | **`diffusion`** | `diff` | Pure LiTorch | [diffusion.md](diffusion.md) | Unified EBM-based Diffusion, Score-Based, Flow Matching, Consistency & Denoising Autoencoder library (`VectorFieldEBM < EBM`): `EnergyGradientEBM`, DSM & Sliced Score Matching, `DenoisingAutoencoder`, `ScoreModel` (NCSN), `DDPM`/`DDIM` + CFG, `EDMDiffusion`, `FlowMatching` (OT-CFM/Reflow/`log-prob`), `ConsistencyModel`, `EMAWeights`, `TimeCondMLP` & `TimeCondUNet2d`. |
| **Deep Learning** | **`fixedpoint`** | `fp` | Pure LiTorch | [fixedpoint.md](fixedpoint.md) | Implicit fixed-point dynamical systems & $O(1)$-memory Recurrent Backpropagation (Almeida 1987, Pineda 1987, LeCun 1988, DEQ, monDEQ, Amos OptNet): Picard/Anderson/Broyden/RK4-ODE solvers, matrix-free RBP/Anderson/GMRES/BiCGSTAB/Exact/JFB/Phantom adjoints, `AlmeidaPinedaRNN`, `DEQLayer`, `MonotoneDEQ`, `AttractorMemory`, `ImplicitOptLayer` & `EnergyFixedPoint`. |
| **Compiler & GPU** | **`dl_opt`** | `dlopt` | Pure LiTorch | [dl_compiler.md](dl_compiler.md) | Homoiconic deep learning graph optimizer: algebraic/numerical rewrites, optimal DP MatMul parenthesization, CSE, automatic C++17 autograd kernel fusion (`define-optimized`), and `Conv2d+BatchNorm2d` folding. |
| **Compiler & GPU** | **`shape_verify`** | `sver` | Uses `z3` | [dl_compiler.md](dl_compiler.md) | Z3-powered static symbolic tensor shape verifier, counterexample synthesizer (`verify-model-shapes`), and backwards input shape solver (`solve-valid-input-shape`). |
| **Compiler & GPU** | **`ad_compile`** | `ad` | C++17 compiler | [dl_compiler.md](dl_compiler.md) | Source-to-source Reverse (VJP) & Forward (JVP) Automatic Differentiation compiled to zero-tape OpenMP C++17 kernels (`define-native-vjp`, `define-native-jvp`). |
| **Compiler & GPU** | **`triton`** | `triton` | `build/liblitorch_triton.so` | [triton.md](triton.md) | Zero-Python-at-runtime AOT Triton GPU kernels: homoiconic S-expression Triton DSL, SPIR-V (Intel Arc XPU) & CUBIN/PTX (NVIDIA CUDA) launcher, autograd, and auto-fused forward+backward GPU ops. |
| **Compiler & GPU** | **`sym`** | `sym` | Pure LiTorch | [advanced_libraries.md](advanced_libraries.md) | Symbolic algebra, exact differentiation, Taylor expansion, LaTeX rendering, and fused C++17 autograd kernel codegen. |
| **Compiler & GPU** | **`z3`** | `z3` | Z3 SDK (`scripts/setup_z3.sh`) | [advanced_libraries.md](advanced_libraries.md) | Microsoft Z3 SMT solver dynamic FFI bridge with Lisp S-expression SMT-LIB2 interface and theorem proving. |
| **World Models & AI** | **`trace`** | `trc` | Built-in C++ VM hook | [tracing.md](tracing.md) | Zero-overhead C++ VM execution tracer (`trace-run`) recording Code World Model (CWM) `(state_t, instruction, state_t1, delta)` JSONL/S-expression trajectories. |
| **World Models & AI** | **`dwim`** | `dwim` | Optional LLM CLI | [translators.md](translators.md) | DWIM ("Do What I Mean") compile-time natural-language code synthesis macro (`dwim`, `define-dwim`, `dwim-expand`) with lexical context awareness and disk caching. |
| **Translation** | **`translate`** | `tr` | Python 3 (for AST parser) | [translators.md](translators.md) | 100% local offline bidirectional PyTorch ↔ LiTorch AST translators (`torch->litorch`, `litorch->torch`, `eval-pytorch`, `translate-file`). |
| **Translation** | **`py_compat`** | `pyc` | Pure LiTorch | [translators.md](translators.md) | Lightweight runtime compatibility helpers used by code generated by the PyTorch → LiTorch translator. |
| **GUI & IDE** | **`gui`** | `gui` | Qt 6 Widgets (`build/liblitorch_qt.so`) | [gui.md](gui.md) | Qt 6 OOP GUI toolkit with non-blocking Live REPL event multiplexing, widgets, layouts, 2D vector & PyTorch Tensor `Canvas`, `Image`/`Sprite`, `PlotCanvas`, and `Timer`. |
| **GUI & IDE** | **`plot`** | `plt` | Uses `gui` (SVG needs none) | [plot.md](plot.md) | Matplotlib-style 2D/3D scientific plotting package (`pyplot` & OOP `Figure`/`Axes`: line, scatter, bar, hist, imshow, heatmap, contour/contourf, quiver, 3D surface, equal aspect, interactive Qt 6 controls & PNG/SVG export). |
| **GUI & IDE** | **`ide`** | `ide` | Uses `gui` | [ide.md](ide.md) | Self-hosted LiTorch Qt 6 split-pane IDE with Lisp syntax highlighting, paren matching, Emacs/Standard/Vim modes, live REPL, Preferences, Object Inspector, and Translator (`./scripts/litorch-ide`). |
| **System** | **`os`** | `os` | `build/liblitorch_os.so` | [os.md](os.md) | Native C++17 POSIX & OS interaction library with `Path` OOP class, safe argv `Process`/`run` & kernel `sh-pipe` pipelines, Lisp shell commands (`ls`, `find`, `grep`, `sed`, `tar`, `|>`), sockets/HTTP, regex, hashing, and JSON/CSV/INI/TOML I/O. |
| **System** | **`remote_session`** | `rs` | Uses `gui` + `plot` | [remote_session.md](remote_session.md) | Launch and monitor remote SSH, Slurm HPC GPU, or TCP LiTorch sessions from a local Live REPL with real-time Qt 6 metric plots, tensor frame streaming, and parameter sliders. |
| **Example** | **`vecmath`** | `vm` | Pure LiTorch | [packages.md](packages.md) | Minimal reference example of an installable LiTorch package: clean unprefixed 2D/3D vector and geometry helpers. |

---

## 3. Built-in Standard Libraries (`lib/`, 8 Libraries)

Always available in every LiTorch installation via `(import "<name>")`. Optional native extensions (`video`, `data`, `openvino`) can be built via `make <target>` or `./lipip install <name> --sys-deps`.

| Library | Alias | Optional Native Extension | Docs | Description |
| :--- | :---: | :--- | :--- | :--- |
| **`nnlib`** | `nn` | — | [nnlib.md](nnlib.md) | PyTorch `nn.Module`-style layers (`Linear`, `Conv1d/2d/3d`, Norms, Attention, Transformers), Vision Zoo (`ResNet`, `ConvNeXt`, `ViT`, `UNet`, `GPT`), modular EBMs & Inferencers, `AssociativeMemory`, Hugging Face `.safetensors` Hub, and `Trainer`. |
| **`image`** | `img` | — | [image.md](image.md) | Tensor-backed image processing: I/O, color spaces, histograms/Otsu, differentiable geometric warping, Sobel/Canny/Harris, morphology, 2D FFT filtering, and SSIM/PSNR metrics. |
| **`audio`** | `aud` | — | [audio.md](audio.md) | Audio & speech DSP: binary WAV I/O, FIR/IIR biquads, STFT/ISTFT, Mel/MFCC, Time-Domain CQT, Cepstrum, Levinson-Durbin LPC & formants, YIN pitch tracking, TD-PSOLA, and Phase Vocoder. |
| **`video`** | `vid` | FFmpeg + libjpeg (`build/liblitorch_video.so`, `make video`) | [video.md](video.md) | Low-latency V4L2 (Linux) & AVFoundation (macOS) live camera capture (`Camera`) and FFmpeg video decoding/encoding (`VideoReader`, `VideoWriter`) directly to/from PyTorch Tensors. |
| **`data`** | `data` | `build/liblitorch_data.so` (`make data`) | [systems.md](systems.md) | Zero-GIL multi-threaded C++17 `PrefetchDataLoader` for high-throughput PyTorch tensor batching. |
| **`openvino`** | `ov` | OpenVINO C++ Runtime (`build/liblitorch_ov.so`, `make openvino`) | [accelerators.md](accelerators.md) | Intel OpenVINO NPU/GPU/CPU inference runtime and direct `nnlib` model graph export. |
| **`profile`** | `prof` | — | [systems.md](systems.md) | C++ VM call profiler and `nnlib` per-layer latency, FLOPs, and parameter profiler. |
| **`remote`** | `rem` | — | [remote.md](remote.md) | Lush-style remote LiTorch interpreters (`RemoteLiTorch`) and `WorkerPool` parallel collectives with binary PyTorch Tensor RPC over pipes, SSH, and TCP. |

---

← Previous: [Module & Package System (`lipip`)](packages.md) · [Documentation Index](README.md) · Next: [Examples Catalog](../examples/README.md) →
