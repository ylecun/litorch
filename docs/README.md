# LiTorch Documentation

**LiTorch** is a C++17 Scheme/OOP interpreter and two-tier compiler combining lexical scoping, an object/class system with dot-notation, a direct-threaded bytecode VM, a Lush-style C++17 transpiler (`define-native` & `define-native-autograd`), a C/C++ FFI, a first-class PyTorch (`libtorch`) `Tensor` backend, an interactive Qt 6 GUI toolkit & self-hosted IDE, built-in online documentation (`help`/`doc`/`apropos`), and a deterministic O(1) reference-counting garbage collector.

---

## Start Here

- **[Friendly Guided Tour (No Lisp or Autograd Needed)](teaser_general.md)** — Gentle walkthrough of Lisp syntax in 60 seconds, tensors, automatic differentiation from scratch, objects/packages, inline C++17 speed, and live interactivity.
- **[3-Minute Teaser for Python & PyTorch Developers](teaser.md)** — Core design pillars, side-by-side comparison with Python + PyTorch, and 5-second live tour (`./litorch examples/core/teaser.scm`).
- **[Complete LiTorch Tutorial (Python & PyTorch → LiTorch)](tutorial.md)** — Illustrated step-by-step guide for Python & PyTorch users with zero Scheme background: Part I covers REPL/IDE/Emacs, S-expressions, atoms/quotes, help, imports, prefix & `{infix}` math, lexical variables, bytecode VM vs Python speed, collections, tensors, loops, OOP & autograd, I/O, Python ↔ LiTorch table, transpiler, DWIM, homoiconicity/macros, live debugging (`(break)`/`Ctrl-C`), errors, live GUIs & plotting, `define-native`/`c-inline` speedups, and FFI; Parts II–III cover `lib/nnlib`, Hugging Face `.safetensors`, `define-native-autograd`, EBMs, Diffusion/Flow Matching, Fixed-Point RBP/DEQ, JEPA, FAISS, 3D, and modular audio.
- **[Why Homoiconicity + Autograd? Superpowers Unlocked](homoiconicity_autograd.md)** — Dedicated guide with runnable examples: model-as-IR AST rewriting, differentiable program synthesis, hybrid symbolic–numeric AD & zero-tape kernels, Z3 CEGIS verification-in-the-loop training, self-modifying graphs, probabilistic programming, and closed-loop execution tracing.
- **[Homoiconic Deep Learning Compiler Suite (`packages/dl_opt`, `packages/shape_verify`, `packages/ad_compile`)](dl_compiler.md)** — Algebraic graph fusion, Z3 static symbolic shape verification & backwards shape synthesis, and source-to-source OpenMP C++17 AD.
- **[Examples Catalog (`examples/README.md`)](../examples/README.md)** — 35+ runnable demos organized by domain.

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

## Part B — Bundled Packages (`packages/`, managed via `./lipip`)

Self-contained optional packages organized under `packages/` with `package.scm` manifests and registered in [`packages/registry.scm`](../packages/registry.scm). Every bundled package is immediately importable (`(import "<name>")` or `(import "<name>" as 'alias)`) and manageable via `./lipip`.

### Deep Learning
15. **[JEPA, CTP-JEPA & Hierarchical JEPA (`packages/jepa`)](jepa.md)** — Complete Joint-Embedding Predictive Architecture library: Standard `JEPA`, `MaskedJEPA` (I-JEPA), `CTPJEPA`, `ActionConditionedJEPA` with GD-MPC & exp-weighted CEM planning, Multi-Timescale `HierarchicalJEPA` with top-down subgoal conditioning & coarse-to-fine planning, **SVReg**, **Slow-SVReg** & **`GatedResidualPredictor`** (arXiv:2611.35007), VICReg, SIGReg, Barlow Twins, and Content–Geometry diagnostics.
16. **[Diffusion, Score-Based, Flow Matching, Consistency & DAE (`packages/diffusion`)](diffusion.md)** — Unified `VectorFieldEBM < EBM` generative modeling library bridging scalar EBMs (`EnergyGradientEBM`, `DenoisingScoreMatchingLoss`, `SlicedScoreMatchingLoss`) with direct vector-field models: `DenoisingAutoencoder` (Tweedie score & manifold energy), `ScoreModel` (NCSN + Annealed Langevin), `DDPM`/`DDIM` (cosine/linear/quadratic/sigmoid, `eps`/`x0`/`v`-prediction, CFG, `DDIMInfer`), `EDMDiffusion` (Karras preconditioning + Heun ODE/churn), `FlowMatching` (Rectified Flow, OT-CFM, Trig/VP, Euler/Midpoint/Heun/RK4, Reflow, continuous `log-prob`), `ConsistencyModel` (1-step & multistep), `EMAWeights`, `TimeCondMLP`, and `TimeCondUNet2d`.
17. **[Implicit Fixed-Point Dynamics, RBP, DEQ & OptNet (`packages/fixedpoint`)](fixedpoint.md)** — Constant $O(1)$-memory implicit differentiation for general non-conservative dynamical systems (Almeida 1987, Pineda 1987, LeCun 1988, Bai et al. 2019 DEQ, Winston & Kolter 2020 monDEQ, Amos OptNet) via native `autograd-function`: Picard/Anderson/Broyden/RK4-ODE forward solvers, matrix-free RBP/Anderson/GMRES/BiCGSTAB/Exact/JFB/Phantom adjoints, `AlmeidaPinedaRNN`, `DEQLayer`, `MonotoneDEQ`, `AttractorMemory`, differentiable box/simplex/QP `ImplicitOptLayer`, `EnergyFixedPoint` bilevel EBM bridge, and Jacobian/spectral-radius stability diagnostics.
18. **[Native Hugging Face Open-Weights LLM Runtime (`packages/llm`)](llm.md)** — Run Qwen3, Qwen2.5, Llama 3, Mistral, Ministral 3, and SmolLM2 natively in LiTorch with RoPE, GQA, QK-RMSNorm, SwiGLU, KV-cache, sharded `.safetensors` loader/saver, C++17 BPE tokenizer, and streaming chat generation.
19. **[Reinforcement Learning Suite (`packages/rl`)](rl.md)** — Gymnasium-style classic/tabular/continuous environments, Replay/PER/GAE buffers, Value & Policy Iteration, Bandits (`eps-greedy`, `UCB1`, `Thompson`), Tabular RL (`Q-Learning`, `SARSA`, `Expected SARSA`, `Double-Q`, `Monte Carlo`, `TD(lambda)`, `Dyna-Q`), Deep Discrete RL (`Double/Dueling DQN`, `REINFORCE`, `A2C`, `PPO`), Continuous Control (`DDPG`, `TD3`, `SAC` w/ auto-alpha), and `MCTS`.

### Homoiconic DL Compiler, Symbolic AI, Reasoning & World Models
20. **[Homoiconic Deep Learning Compiler Suite (`packages/dl_opt`, `packages/shape_verify`, `packages/ad_compile`)](dl_compiler.md)** — Algebraic/numerical DL graph rewrites, optimal DP MatMul parenthesization, CSE, automatic C++17 autograd kernel fusion (`define-optimized`), `Conv2d+BatchNorm2d` folding, Z3 static symbolic shape verification & backwards shape synthesis (`verify-model-shapes`, `solve-valid-input-shape`), and source-to-source Reverse/Forward AD compiled to zero-tape OpenMP C++17 kernels (`define-native-vjp`, `define-native-jvp`).
21. **[Symbolic Codegen, Control/MPC, PPL & Z3 SMT (`packages/sym`, `packages/control`, `packages/prob`, `packages/z3`)](advanced_libraries.md)** — Symbolic algebra & differentiation → fused C++17 autograd kernels (`packages/sym`), CEM/MPPI/iLQR/Shooting MPC (`packages/control`), differentiable PPL with SVI & HMC (`packages/prob`), and Microsoft Z3 SMT solver dynamic FFI bridge (`packages/z3`).
22. **[Lean 4 Bridge & Proof World Model (`packages/lean`, `packages/proof_world_model`)](lean.md)** — Persistent Lean 4.x tactic JSON-RPC server (`build/lean_tactic_server`), O(1) branching proof states, CWM-style JSONL proof-trace recording, Best-First proof search, and JEPA Action-Conditioned `ProofWorldModel`.
23. **[Execution Tracing for Code World Models (`packages/trace`)](tracing.md)** — Zero-overhead C++ VM execution tracer (`trace-run`) recording `(state_t, instruction, state_t1, delta)` JSONL/S-expr trajectories with call stacks, locals, OOP fields, and PyTorch tensor summaries.
24. **[DWIM Code Synthesis & Bidirectional PyTorch ↔ LiTorch Translators (`packages/dwim`, `packages/translate`, `packages/py_compat`)](translators.md)** — Compile-time natural-language code synthesis via Antigravity (`dwim`/`define-dwim`, `agy login` setup, custom backends), plus 100% local offline PyTorch ↔ LiTorch AST transpilers (`scripts/torch2litorch.py`, `scripts/litorch2torch`), `torch.fx` + `.safetensors` exporter, and in-REPL `(torch->litorch ...)` / `(litorch->torch ...)` / `(eval-pytorch ...)`.

### Applied Mathematics & PDEs
25. **[Applied Mathematics & Numerical Methods (`packages/nummath`)](nummath.md)** — Special functions & orthogonal polynomials, adaptive Gauss-Kronrod & Tanh-Sinh quadrature, Brent/Broyden/LM curve-fit & polynomial roots, RK45/BDF/Verlet/Adjoint Neural ODEs, Cubic/PCHIP/RBF/Chebfun splines, `expm`/`logm`/`sqrtm`/CARE/DARE & matrix-free CG/GMRES/Lanczos/rSVD, DCT/DST/Wavelets/Radon, exact stats & Kalman/EKF/UKF/RTS, differentiable Sinkhorn OT/Soft-DTW/Hungarian/Delaunay, FFT Poisson/Heat/Wave PDEs, Simplex LP/NNLS/QP/ADMM/Nelder-Mead/DE, and [Numerical Optimization (`packages/nummath/optim.scm`)](optim.md) (Strong-Wolfe CG, BFGS, L-BFGS, Newton-CG).
26. **[Multi-Paradigm PDE Solving Suite (`packages/pde`)](pde.md)** — Spectral/FFT & Geometric Multigrid elliptic solvers, Peaceman-Rachford 2D ADI heat, MUSCL-TVD Finite Volumes & HLL 1D Compressible Euler (Sod Shock Tube), Gray-Scott & FFT Cahn-Hilliard, 2D Incompressible Navier-Stokes (vorticity-streamfunction & Chorin projection), Unitary Split-Step Quantum Schrödinger, 1D/2D Unstructured Triangular P1 FEM & drumhead eigenmodes, and higher-order autograd PINNs & Inverse PDEs.
27. **[Symbolic Regression Suite (`packages/symreg`)](symreg.md)** — Homoiconic PySR-style Evolutionary GP + PyTorch Autograd constant optimization, SINDy sparse equation & ODE discovery (`sindy-discover-ode`), Differentiable Equation Learner (`EQLRegressor`), algebraic simplifier, symbolic differentiation, Pareto frontier & LaTeX/PyTorch export.
28. **[Zeroth-Order Optimization Suite (`packages/nevergrad`)](nevergrad.md)** — Facebook Nevergrad-inspired gradient-free optimization: ask-and-tell API, mixed continuous/log/bounded/discrete/categorical `Instrumentation`, 15 solvers (`CMA`, `DiagonalCMA`, `OnePlusOne`, `DE`/`TwoPointsDE`, `PSO`, `SPSA`, `TBPSA`, `NelderMead`, `Powell`, `HaltonSearch`, `LHSSearch`, `BayesOpt`, `NGOpt` wizard), constrained & parallel `WorkerPool` search, and BBOB benchmarks.

### Algorithms
29. **[Graph Theory & Algorithms (`packages/graph`)](graph.md)** — NetworkX-style `Graph`/`DiGraph`, PyTorch adjacency/Laplacian/GCN bridges, BFS/DFS, Tarjan SCC/bridges/articulation points, Kahn topological sort, Dijkstra/A\*/Bellman-Ford/Floyd-Warshall, Kruskal/Prim MST, Edmonds–Karp max-flow/min-cut, bipartite matching, DSATUR coloring, Bron–Kerbosch cliques, Hierholzer Eulerian paths, PageRank, HITS, Brandes betweenness, spectral clustering, modularity, and `packages/plot` layouts.
30. **[CDCL SAT, MaxSAT & Constraint Encoding Suite (`packages/sat`)](sat.md)** — Industrial-style CDCL SAT solver (2-watched literals, 1-UIP clause learning w/ minimization, VSIDS binary max-heap, phase saving, Luby restarts, incremental `push!`/`pop!`, assumptions & UNSAT cores, AllSAT), symbolic `SatModel` with Tseitin S-expr compiler, Sinz cardinality & BDD Pseudo-Boolean constraints, DIMACS CNF/WCNF I/O, WalkSAT/ProbSAT/PyTorch parallel MaxSAT, Core-Guided WPM1 Weighted Partial MaxSAT, and N-Queens/Sudoku/Graph-Coloring/Latin-Square encodings.
31. **[Combinatorial Optimization Suite (`packages/combopt`)](combopt.md)** — Two-Phase Simplex LP & Branch-and-Cut MILP (`MILPModel`), QUBO/Ising PyTorch Parallel Simulated Annealing, Parallel Tempering, Tabu Search, Differentiable Relaxation & Goemans–Williamson SDP Max-Cut, `O(n^3)` Hungarian assignment, 0/1/bounded/unbounded Knapsack, Bin Packing (FFD/BFD/Exact), TSP (Held-Karp, B&B, 2-Opt/Or-Opt/ILS, SA, ACO), CVRP, Knuth's Algorithm X Exact Cover, Weighted Set Cover, Max-Clique, Min-Vertex-Cover, Max-Independent-Set, SAT-backed Min-Graph-Coloring, Job-Shop/Makespan Scheduling (SA & exact SAT), and pluggable SA/Tabu/GA/LNS metaheuristics.
32. **[Meta FAISS Vector Similarity Search & Clustering (`packages/faiss`)](faiss.md)** — Native C++17 FAISS indexes (`Flat`, `IVF`, `SQ8`, `PQ`, `HNSW`), K-Means clustering, GPU/CPU search, and integration with `AssociativeMemory`.
33. **[GOFAI Symbolic & Neuro-Symbolic Inference Engine (`packages/gofai`)](gofai.md)** — Robinson unification with occurs-check, Prolog backward chaining with proof trees, MYCIN forward chaining & differentiable PyTorch soft-logic, AC-3/MRV CSP solver, STRIPS A\* planner, and Minsky Frames.

### IDE, GUI & Plotting
34. **[Matplotlib-Style Plotting Package (`packages/plot`)](plot.md)** — Familiar `pyplot` & OOP `Figure`/`Axes` API (`(import "plot" as 'plt)`) with line/scatter/bar/hist/errorbar/boxplot/pie/imshow/heatmap/contour/contourf/quiver/3D surface, log scales, subplots, legends, colorbars, themes, Qt 6 viewer, and PNG/pure-SVG export.
35. **[LiTorch IDE (`packages/ide`)](ide.md)** — Self-hosted split-pane Qt 6 IDE written in LiTorch with Lisp syntax highlighting, live paren matching, **Emacs / Standard / Vim** editing modes, live stdout-capturing REPL, font/theme/color Preferences panel, Object Inspector, and PyTorch/NL Translator window (`./scripts/litorch-ide`).
36. **[Qt 6 OOP GUI Toolkit & Live REPL (`packages/gui`)](gui.md)** — Non-blocking REPL + GUI event multiplexing, widget/layout classes, `CodeEditor`/`Splitter`, 2D vector & PyTorch `Tensor` `Canvas`, `Image`/`Sprite`, `PlotCanvas`, `Timer`, keyboard/mouse input, and game/visualizer examples.

### 3D Graphics & CAD
37. **[3D Graphics Library — Qt 6 + OpenGL 3.3 Core (`packages/gl3d`)](gl3d.md)** — Hardware-accelerated `Scene3D` widget (`QOpenGLWidget`) with mouse Orbit/Pan/Zoom, Blinn-Phong & custom GLSL 3.30 shaders, vectorized procedural meshes, live PyTorch tensor heightfields, Wavefront `.obj` loading, `mat4-*` transforms, and `->tensor`/`save!` capture.
38. **[OpenCSG Programmatic 3D Solid Modeling (`packages/opencsg`)](opencsg.md)** — Native C++17 OpenCSG 1.8.2 + Qt 6 CAD engine with OpenSCAD-style primitives, linear/rotational extrusions, polar/linear arrays, arbitrarily nested DNF booleans (`csg-union`/`csg-difference`/`csg-intersection`), interactive `CSGViewer`, vectorized PyTorch CSG ray-casting, and watertight Surface-Nets binary STL export.
39. **[CGAL Exact Computational Geometry & B-Rep Solid Modeling (`packages/cgal`)](cgal.md)** — Native C++17 CGAL 6.x exact B-Rep geometry kernel (`CGALMesh`, `PMP` corefinement + `Nef_polyhedron_3` booleans, 3D convex hull, exact 3D Minkowski sum, plane clipping, isotropic remeshing, simplification, smoothing, subdivision, hole filling, exact volume/centroid/inertia, AABB-tree SDF/raycast into PyTorch tensors, 2D polygon offsetting, STL/OBJ/OFF/PLY I/O, and `csg->cgal` bridge).

### Simulation, Robotics, and Game Engines
40. **[MuJoCo Physics & Robotics Interface (`packages/mujoco`)](mujoco.md)** — Native C++17 Google DeepMind MuJoCo interface (`MjModel`, `MjSim`, `MjViewer`) with PyTorch Tensor state/controls/Jacobians/mass matrix/contacts, finite-difference LQR linearization (`transition-fd`), deterministic snapshots, and Qt 6 + OpenGL 3D visualization.
41. **[raylib 5.5 Game Engine & PyTorch Tensor Bridge (`packages/raylib`)](raylib.md)** — Native C++17 raylib 5.5 hardware 2D/3D rendering, GLSL shaders, procedural meshes/heightfields, audio, input, and zero-copy RenderTexture ↔ PyTorch Tensor bridges.

### Real-Time Music, Synthesizers & Neural Music
42. **[Real-Time Music Systems Interface (`packages/music`)](music.md)** — Low-latency PipeWire/ALSA (Linux) & CoreAudio/CoreMIDI (macOS) PCM audio streaming (`AudioOut`/`AudioIn`), MIDI (`MidiPort`/`MidiOut`/`MidiIn`), music theory helpers, and real-time `PolySynth`.
43. **[Differentiable Eurorack Modular Synthesizer (`packages/modular`, `packages/eurorack_gui`, `packages/analog_synth`)](modular.md)** — Composable, end-to-end differentiable Eurorack `Rack` patchbay & 26 audio/CV modules powered by custom C++17 `define-native-autograd` BPTT kernels, plus the VCS3/MatrixBrute pin-matrix studio GUI and polyphonic analog synth.
44. **[Neural Music Systems (`packages/neural_synth`, `packages/jazz_composer`, `packages/jazz_chords`)](neural_music.md)** — Causal À Trous ConvNet Neural Synthesizer (`NeuralSynth`), Bebop/Hardbop Piano-Roll Jazz Composer (`JazzPianoRollPredictor`) + Meta Hybrid Demucs extractor, and the 2,614-song Jazz Chord Progressions Corpus & Transformer (`JazzChordsDataset`, `JazzChordPredictor`).

### System
45. **[System, POSIX & Lisp Shell Library (`packages/os`)](os.md)** — Native C++17 POSIX & OS extension (`build/liblitorch_os.so`) with low-level FDs/pipes/`poll`/`flock`/signals/system stats, Pythonic `Path` OOP class, `walk`/`glob`/`rglob`/tempfiles, safe `argv` `Process`/`run` & real kernel `sh-pipe` pipelines, Lisp versions of common shell commands (`ls`, `ll`, `cd`, `pwd`, `pushd`/`popd`, `tree`, `find`, `grep`, `sed`, `tr`, `cut`, `wc`, `head`, `tail`, `sort-lines`, `uniq`, `diff-lines`, `ps`, `pgrep`, `df`, `du`, `free-mem`, `tar`/`gzip`/`zip`) with composable `|>` pipelines, TCP/UDP sockets & HTTP/HTTPS client, time/dates, regex, SHA-256/MD5/CRC-32/Base64, and JSON/CSV/INI/TOML config I/O.
46. **[Remote Interactive Sessions & Cluster Monitor (`packages/remote_session`)](remote_session.md)** — Launch and control remote SSH, Slurm HPC GPU, TCP, or local subprocess LiTorch sessions from a local Live REPL with real-time local Qt 6 interactive graphics, live metric curves, streamed 2D PyTorch tensor/simulation frames, live remote parameter sliders, file transfer, and remote sub-REPL.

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
# Default build: litorch, sample C++ FFI ext, Qt 6 GUI/GL3D, music, data loader
make -j$(nproc)

# Override prefix if libtorch/libffi/readline/Qt6 live elsewhere
make -j$(nproc) TORCH_PREFIX=/path/to/prefix

# Switchable Intel Arc GPU (XPU) or pure CPU-only build
make -j$(nproc) USE_XPU=1
make -j$(nproc) USE_XPU=0

# Optional native SDK extensions (each has a helper script in scripts/)
make openvino   # Intel OpenVINO NPU/GPU/CPU inference (scripts/setup_intel_accel.sh)
make video      # V4L2 camera + FFmpeg video I/O (scripts/setup_ffmpeg.sh)
make faiss      # Meta FAISS vector search (scripts/setup_faiss.sh)
make mujoco     # Google DeepMind MuJoCo robotics (scripts/setup_mujoco.sh)
make raylib     # raylib 5.5 game engine (scripts/setup_raylib.sh)
make opencsg    # OpenCSG 1.8.2 solid modeling (scripts/setup_opencsg.sh)
make cgal       # CGAL 6.x exact B-Rep CAD (scripts/setup_cgal.sh)

# Run automated test suites (55 suites total; skips optional native SDKs if not built)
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
> - Apple Silicon GPUs can be checked via `(torch-mps-available?)` / `(torch-devices)` and targeted with `(t 'to 'mps)` (see [Hardware Acceleration Guide](accelerators.md#5-apple-silicon-gpu-mps-on-macos)).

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

# 3. Configure & build from "x64 Native Tools Command Prompt for VS 2022" (or PowerShell)
$TORCH_PREFIX = python -c "import torch, os; print(os.path.dirname(torch.__file__))"
cmake -B build-win -G "Visual Studio 17 2022" -A x64 `
    -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT\scripts\buildsystems\vcpkg.cmake" `
    -DTORCH_PREFIX="$TORCH_PREFIX"
cmake --build build-win --config Release -j

# 4. Run LiTorch & tests (LibTorch DLLs are copied next to litorch.exe automatically)
.\build-win\Release\litorch.exe tests\test_scheme.scm
.\build-win\Release\litorch.exe tests\test_tensor.scm
.\build-win\Release\litorch.exe
```

> **Native Windows notes:**
> - **Built-in Win32 REPL**: Pumps Qt 6 events every 10 ms while waiting for keystrokes (with Up/Down history stored in `%USERPROFILE%\.litorch_history` and `Ctrl-C` break-REPL support) — no GNU Readline needed.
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
./litorch examples/simulation-games/lunar_lander.scm --run
```

### Interactive Emacs-Style REPL
Running `./litorch` on a TTY launches an interactive multiline REPL backed by **GNU Readline**:
- **Emacs editing**: `C-a` / `C-e` (start/end of line), `M-b` / `M-f` (word left/right), `C-k` / `C-y` (kill/yank), `C-r` (reverse history search), `Up`/`Down` history navigation.
- **Persistent history**: saved automatically to `~/.litorch_history`.
- **Tab completion**: completes all special forms and every symbol currently defined in the global environment (including dynamically loaded FFI/GUI functions and user `define`s).
- **Multiline balancing**: automatically continues with `.......> ` until all `(...)`, `[...]`, `{...}`, strings, and `#| ... |#` comments are closed.
- **REPL meta-commands & Interactive Debugger**:
  - `:help` or `:h` or `(help)` — open online help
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
| **DWIM Synthesis Cache** | `.litorch_dwim_cache/` | `packages/dwim` (`dwim`, `define-dwim`) | Content-hashed synthesized Scheme ASTs; override via `*dwim-cache-dir*` (`#f` disables); clear via `(dwim-clear-cache!)` |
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
| `src/gui_qt.cpp`, `src/gl3d_qt.cpp` | Qt 6 GUI & OpenGL 3.3 Core 3D rendering extensions (`liblitorch_qt.so`, `liblitorch_gl3d.so`) |
| `src/opencsg_ext.cpp`, `src/cgal_ext.cpp` | OpenCSG 1.8.2 & CGAL 6.x B-Rep solid modeling extensions |
| `src/raylib_ext.cpp`, `src/mujoco_ext.cpp`, `src/faiss_ext.cpp` | Optional raylib 5.5, MuJoCo robotics, and Meta FAISS extensions |
| `src/music_linux.cpp`, `src/music_macos.cpp` | Real-time PipeWire/ALSA (Linux) and CoreAudio/CoreMIDI (macOS) audio & MIDI extensions |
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
| `lib/optim.scm`, `lib/data.scm`, `lib/profile.scm`, `lib/remote.scm` | Second-order optimizers, C++ `PrefetchDataLoader`, VM/model profiler, and `RemoteLiTorch`/`WorkerPool` RPC |
| `lib/image.scm`, `lib/audio.scm`, `lib/video.scm`, `lib/openvino.scm` | Tensor image processing, audio/speech DSP, camera & FFmpeg video I/O, and OpenVINO NPU/GPU wrapper |
| `packages/` + `packages/registry.scm` | 30 self-contained bundled packages (`gui`, `ide`, `gl3d`, `opencsg`, `cgal`, `raylib`, `mujoco`, `faiss`, `music`, `analog_synth`, `modular`, `eurorack_gui`, `neural_synth`, `jazz_composer`, `jazz_chords`, `control`, `sym`, `prob`, `z3`, `gofai`, `lean`, `proof_world_model`, `dl_opt`, `shape_verify`, `ad_compile`, `dwim`, `translate`, `py_compat`, `trace`, `vecmath`) |
| `scripts/` + `./lipip` | Package CLI (`lipip`), IDE launcher (`litorch-ide`), PyTorch ↔ LiTorch translators (`torch2litorch.py`, `fx2litorch.py`, `litorch2torch`), Lean 4 tactic server, dataset extractors, and SDK setup helpers (`setup_*.sh`) |
| `examples/` | 65+ demos organized by front-page documentation section (`core/`, `deep-learning/`, `homoiconic-ai/`, `applied-math/`, `algorithms/`, `gui-plotting/`, `vision/`, `3d-cad/`, `simulation-games/`, `music-audio/`, `system/`) (see [`examples/README.md`](../examples/README.md)) |
| `tests/` | 53 automated test suites (`test_*.scm`) covering language, OOP, packages, GC, FFI, tensors, compiler, DL optimizer, Z3 shape verifier, AD compiler, GOFAI, Lean 4, tracing, translators, GUI/IDE, 3D/CAD, robotics, video, and audio/music |
