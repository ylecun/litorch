# LiTorch Installable Package Catalog

This page lists every package registered in [`packages/registry.scm`](../packages/registry.scm) and manageable via **`./lipip`** (or `(install-package "<name>")` inside the LiTorch REPL).

Packages are organized into three tiers:
1. **[Installable Packages from Official Sibling Repositories](#1-installable-packages-from-official-sibling-repositories-35-packages)** — 35 specialized domain packages across 5 GitHub repositories (`litorch-math`, `litorch-cad`, `litorch-sim`, `litorch-music`, `litorch-modelzoo`), installed cleanly into `local/` via `./lipip install <pkg>`.
2. **[Core Bundled Packages (`packages/`)](#2-core-bundled-packages-packages-19-packages)** — 19 core packages included with LiTorch (immediately importable with `(import "<name>")`, with optional native builds via `./lipip`).
3. **[Built-in Standard Libraries (`lib/`)](#3-built-in-standard-libraries-lib-8-libraries)** — 8 core standard libraries shipping in `lib/` (some with optional native extensions).

---

## Quick `lipip` Commands

```bash
./lipip list                                  # List installed, bundled & remote packages
./lipip search <query>                        # Search registry by keyword
./lipip show <pkg>                            # Show metadata, dependencies, examples & docs
./lipip install <pkg>                         # Install into local/ (packages + examples + docs)
./lipip install <pkg> --sys-deps              # Also install required OS libraries (apt/brew/dnf/pacman/vcpkg)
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

## 1. Installable Packages from Official Sibling Repositories (35 Packages)

Click any package name to open its full `README.md`. You can install individual packages (`./lipip install <pkg>`) or an entire repository bundle (`./lipip install gh:ylecun/<repo>`).

### 1.1 Mathematics, Optimization, Algorithms & Symbolic AI — [`ylecun/litorch-math`](https://github.com/ylecun/litorch-math)

Install all 13 packages at once: `./lipip install gh:ylecun/litorch-math`

| Package | Install | Description |
| :--- | :--- | :--- |
| [**`nummath`**](https://github.com/ylecun/litorch-math/blob/main/packages/nummath/README.md) | `./lipip install nummath` | Applied mathematics & numerical methods (alias `nm`): ODEs (RK45/BDF/Verlet/Neural ODEs), adaptive quadrature, root finding, splines, special functions, matrix functions (`expm`/`logm`/`sqrtm`/CARE/DARE), iterative linear algebra (CG/GMRES/Lanczos/rSVD), wavelets/DCT, Kalman/EKF/UKF, Sinkhorn OT, and LP/QP/ADMM. |
| [**`optim`**](https://github.com/ylecun/litorch-math/blob/main/packages/optim/README.md) | `./lipip install optim` | Numerical & scientific optimization built on PyTorch autograd (alias `opt`): Strong-Wolfe & Armijo line searches, Nonlinear & Linear Conjugate Gradient (PR+, FR, HS, DY, HZ), BFGS, L-BFGS, Hessian-Free Newton-CG (Pearlmutter HVPs), Barzilai-Borwein, Gradient Descent, Nelder-Mead, and functional `minimize`. |
| [**`pde`**](https://github.com/ylecun/litorch-math/blob/main/packages/pde/README.md) | `./lipip install pde` | Multi-paradigm PDE solving suite (alias `pde`): Spectral/FFT & Geometric Multigrid elliptic solvers, Peaceman-Rachford 2D ADI heat, MUSCL-TVD Finite Volumes & HLL 1D Compressible Euler (Sod shock tube), Gray-Scott & Cahn-Hilliard, 2D incompressible Navier-Stokes, split-step quantum Schrödinger, 1D/2D triangular P1 FEM & eigenmodes, and Physics-Informed Neural Networks (PINNs). |
| [**`sat`**](https://github.com/ylecun/litorch-math/blob/main/packages/sat/README.md) | `./lipip install sat` | Industrial-style CDCL SAT, MaxSAT & constraint encoding suite (alias `sat`): 2-watched literals, 1-UIP conflict learning with minimization, VSIDS heap, phase saving, Luby restarts, incremental `push!`/`pop!`, assumptions & UNSAT cores, Tseitin S-expression compiler, Sinz cardinality & BDD Pseudo-Boolean constraints, DIMACS CNF/WCNF I/O, WalkSAT/ProbSAT/PyTorch batched MaxSAT, and Core-Guided WPM1 MaxSAT. |
| [**`combopt`**](https://github.com/ylecun/litorch-math/blob/main/packages/combopt/README.md) | `./lipip install combopt` | Combinatorial optimization suite (alias `co`): Two-Phase Simplex LP & Branch-and-Cut MILP (`MILPModel`), QUBO/Ising PyTorch Parallel Simulated Annealing, Parallel Tempering, Tabu Search, Goemans-Williamson SDP Max-Cut, $O(n^3)$ Hungarian assignment, Knapsack, Bin Packing, TSP, CVRP, Knuth's Algorithm X Exact Cover, Set Cover, Max-Clique/MVC/MIS/Coloring, Job-Shop Scheduling, and SA/Tabu/GA/LNS metaheuristics. |
| [**`graph`**](https://github.com/ylecun/litorch-math/blob/main/packages/graph/README.md) | `./lipip install graph` | NetworkX-style graph theory & algorithms library (alias `gr`): `Graph`/`DiGraph`, BFS/DFS, Tarjan SCC/bridges/articulation points, topological sort, Dijkstra/A\*/Bellman-Ford/Floyd-Warshall, Kruskal/Prim MST, Edmonds-Karp max-flow/min-cut, bipartite matching, DSATUR coloring, Bron-Kerbosch cliques, Hierholzer Eulerian paths, PageRank, HITS, Brandes betweenness, spectral clustering, modularity, and PyTorch/GNN tensor bridges. |
| [**`nevergrad`**](https://github.com/ylecun/litorch-math/blob/main/packages/nevergrad/README.md) | `./lipip install nevergrad` | Meta Nevergrad-inspired zeroth-order (gradient-free) optimization suite (alias `ng`): ask-and-tell API, mixed continuous/log/discrete/categorical `Instrumentation`, 15 solvers (CMA-ES, DiagonalCMA, (1+1)-ES, DE/TwoPointsDE, PSO, SPSA, TBPSA, Nelder-Mead, Powell, Halton/LHS QMC, GP Bayesian Optimization, NGOpt wizard), constrained & parallel search, and BBOB benchmarks. |
| [**`symreg`**](https://github.com/ylecun/litorch-math/blob/main/packages/symreg/README.md) | `./lipip install symreg` | Homoiconic symbolic regression suite (alias `sr`): PySR-style Evolutionary Genetic Programming + PyTorch Autograd constant optimization, SINDy sparse equation & ODE discovery (STLSQ), Differentiable Equation Learner (`EQLRegressor`), algebraic simplifier, symbolic differentiation, Pareto frontier, and LaTeX/PyTorch export. |
| [**`prob`**](https://github.com/ylecun/litorch-math/blob/main/packages/prob/README.md) | `./lipip install prob` | Differentiable probabilistic programming language (alias `prob`): 9 probability distributions with exact log-probs and reparameterized sampling, MAP estimation, Stochastic Variational Inference (SVI), Hamiltonian Monte Carlo (HMC), and Importance Sampling. |
| [**`gofai`**](https://github.com/ylecun/litorch-math/blob/main/packages/gofai/README.md) | `./lipip install gofai` | Classical symbolic & neuro-symbolic AI inference engine (alias `gofai`): Robinson unification with occurs-check, Prolog backward chaining with proof trees, MYCIN forward chaining with certainty factors, differentiable PyTorch soft-logic, AC-3/MRV CSP solver, STRIPS A\* planner, and Minsky Frames. |
| [**`lean`**](https://github.com/ylecun/litorch-math/blob/main/packages/lean/README.md) | `./lipip install lean` | Persistent Lean 4.x tactic JSON-RPC server bridge providing $O(1)$ branching proof states and direct tactic execution from LiTorch (alias `lean`). *Native: Lean 4 (`build/lean_tactic_server`).* |
| [**`proof_world_model`**](https://github.com/ylecun/litorch-math/blob/main/packages/proof_world_model/README.md) | `./lipip install proof_world_model` | JEPA Action-Conditioned Proof World Model, Code World Model (CWM) proof-trace recording, and Best-First Lean 4 proof search (alias `pwm`). *Deps: `lean`, `jepa`.* |
| [**`faiss`**](https://github.com/ylecun/litorch-math/blob/main/packages/faiss/README.md) | `./lipip install faiss --sys-deps` | Native C++17 Meta FAISS vector similarity search (`Flat`, `IVF`, `SQ8`, `PQ`, `HNSW`), K-Means clustering, GPU/CPU retrieval, and integration with `AssociativeMemory` (alias `faiss`). *Native: `libfaiss` (`build/liblitorch_faiss.so`).* |

---

### 1.2 3D Graphics & Parametric / B-Rep CAD — [`ylecun/litorch-cad`](https://github.com/ylecun/litorch-cad)

Install all 3 packages at once: `./lipip install gh:ylecun/litorch-cad --sys-deps`

| Package | Install | Description |
| :--- | :--- | :--- |
| [**`gl3d`**](https://github.com/ylecun/litorch-cad/blob/main/packages/gl3d/README.md) | `./lipip install gl3d --sys-deps` | Hardware-accelerated Qt 6 + OpenGL 3.3 Core 3D Scene viewer (`Scene3D`, alias `gl`) with mouse Orbit/Pan/Zoom, Blinn-Phong & custom GLSL 3.30 shaders, procedural meshes, live PyTorch tensor heightfields, Wavefront `.obj` loading, `mat4-*` transforms, and `->tensor`/`save!` capture. *Native: Qt 6 OpenGL, OpenGL (`build/liblitorch_gl3d.so`).* |
| [**`opencsg`**](https://github.com/ylecun/litorch-cad/blob/main/packages/opencsg/README.md) | `./lipip install opencsg --sys-deps` | OpenCSG 1.8.2 interactive parametric 3D solid modeling (alias `csg`) with OpenSCAD-style primitives, linear/rotational extrusions, polar/linear arrays, arbitrarily nested DNF booleans (`csg-union`/`difference`/`intersection`), interactive `CSGViewer`, vectorized PyTorch ray-casting, and binary STL export. *Native: Qt 6 OpenGL, OpenGL (`build/liblitorch_opencsg.so`).* |
| [**`cgal`**](https://github.com/ylecun/litorch-cad/blob/main/packages/cgal/README.md) | `./lipip install cgal --sys-deps` | Exact computational geometry & B-Rep solid modeling (`CGALMesh`, alias `cgal`): exact corefinement & Nef polyhedron booleans, 3D convex hull, exact 3D Minkowski sum, plane clipping, isotropic remeshing, simplification, smoothing, hole filling, exact volume/centroid/inertia, AABB-tree SDF/raycast into PyTorch tensors, 2D polygon offsetting, and STL/OBJ/OFF/PLY I/O. *Native: CGAL 6.x, Eigen, GMP, MPFR (`build/liblitorch_cgal.so`).* |

---

### 1.3 Physics Simulation, Robotics, Games, Control & RL — [`ylecun/litorch-sim`](https://github.com/ylecun/litorch-sim)

Install all 4 packages at once: `./lipip install gh:ylecun/litorch-sim`

| Package | Install | Description |
| :--- | :--- | :--- |
| [**`mujoco`**](https://github.com/ylecun/litorch-sim/blob/main/packages/mujoco/README.md) | `./lipip install mujoco` | Native C++17 Google DeepMind MuJoCo physics & robotics simulation (`MjModel`, `MjSim`, `MjViewer`, alias `mj`) bridged to PyTorch tensors for states, controls, Jacobians, mass matrices, contacts, finite-difference LQR linearization, deterministic snapshots, and 3D OpenGL rendering. *Native: MuJoCo C++ SDK (`build/liblitorch_mujoco.so`).* |
| [**`raylib`**](https://github.com/ylecun/litorch-sim/blob/main/packages/raylib/README.md) | `./lipip install raylib` | Native C++17 raylib 5.5 game engine & 2D/3D hardware renderer (alias `rl`) with GLSL shaders, procedural meshes/heightfields, audio, input, and zero-copy RenderTexture ↔ PyTorch Tensor bridges (includes Lunar Lander, Spacewar, Air Taxi & Truck Backer-Upper demos). *Native: raylib 5.5 (`build/liblitorch_raylib.so`).* |
| [**`control`**](https://github.com/ylecun/litorch-sim/blob/main/packages/control/README.md) | `./lipip install control` | Trajectory optimization & Model Predictive Control (MPC, alias `ctrl`): Cross-Entropy Method (CEM), Model Predictive Path Integral (MPPI), differentiable Shooting MPC, and iterative LQR (iLQR). |
| [**`rl`**](https://github.com/ylecun/litorch-sim/blob/main/packages/rl/README.md) | `./lipip install rl` | Complete Reinforcement Learning suite (alias `rl`): Gymnasium-style environments, Replay/PER/GAE buffers, Value & Policy Iteration, Bandits (ε-greedy, UCB1, Thompson), Tabular RL (Q-Learning, SARSA, Double-Q, TD(λ), Dyna-Q), Deep Discrete RL (Double/Dueling DQN, REINFORCE, A2C, PPO), Continuous Control (DDPG, TD3, SAC w/ auto-alpha), and MCTS. |

---

### 1.4 Real-Time Music, Synthesizers & Neural Audio — [`ylecun/litorch-music`](https://github.com/ylecun/litorch-music)

Install all 8 packages at once: `./lipip install gh:ylecun/litorch-music --sys-deps`

| Package | Install | Description |
| :--- | :--- | :--- |
| [**`music`**](https://github.com/ylecun/litorch-music/blob/main/packages/music/README.md) | `./lipip install music --sys-deps` | Low-latency real-time PipeWire/ALSA (Linux) & CoreAudio/CoreMIDI (macOS) PCM audio streaming (`AudioOut`/`AudioIn`), MIDI I/O (`MidiPort`/`MidiOut`/`MidiIn`), music theory helpers, and real-time `PolySynth` (alias `mus`). *Native: ALSA / CoreAudio (`build/liblitorch_music.so`).* |
| [**`midi_tracker`**](https://github.com/ylecun/litorch-music/blob/main/packages/midi_tracker/README.md) | `./lipip install midi_tracker` | Full MIDI Tracker library and app (alias `trk`): pattern editor, sub-tick FX sequencer, Standard MIDI File (`.mid`) import/export, and multi-timbral synthesizer playback. *Optional: `music`, `gui`.* |
| [**`analog_synth`**](https://github.com/ylecun/litorch-music/blob/main/packages/analog_synth/README.md) | `./lipip install analog_synth` | Polyphonic Minimoog / EMS VCS3-inspired analog synthesizer (alias `synth`) with ladder filter, ADSR envelopes, LFOs, 5×5 pin modulation matrix, spring reverb, MIDI control, and real-time audio output. *Deps: `music`.* |
| [**`modular`**](https://github.com/ylecun/litorch-music/blob/main/packages/modular/README.md) | `./lipip install modular` | Composable, end-to-end differentiable Eurorack modular synthesizer (`Rack` patchbay & 24+ audio/CV modules, alias `mod`) powered by custom C++17 `define-native-autograd` BPTT kernels for gradient-based sound matching. |
| [**`eurorack_gui`**](https://github.com/ylecun/litorch-music/blob/main/packages/eurorack_gui/README.md) | `./lipip install eurorack_gui` | Interactive Eurorack Studio Qt 6 GUI (alias `euro`) featuring a live module rack, VCS3/MatrixBrute bipolar pin-matrix patchbay, CRT oscilloscope, and real-time autograd sound matching. *Deps: `modular`, `gui`.* |
| [**`neural_synth`**](https://github.com/ylecun/litorch-music/blob/main/packages/neural_synth/README.md) | `./lipip install neural_synth` | Differentiable causal À Trous ConvNet neural audio synthesizer (`NeuralSynth`, `TimbreBank`, `NeuralSynthStreamer`, alias `nsynth`) supporting DDSP pitch/phase/timbre/onset features and MIDI-driven synthesis. |
| [**`jazz_composer`**](https://github.com/ylecun/litorch-music/blob/main/packages/jazz_composer/README.md) | `./lipip install jazz_composer` | Bebop & Hardbop 3-track piano-roll jazz composer (`JazzPianoRollPredictor`, alias `jazz`) conditioned on chord chroma & metrical features, plus Demucs/MIDI dataset extraction and `neural_synth` rendering. |
| [**`jazz_chords`**](https://github.com/ylecun/litorch-music/blob/main/packages/jazz_chords/README.md) | `./lipip install jazz_chords` | Jazz chord progression modeling, voicings, accompaniment, and corpus Transformer (`JazzChordsDataset`, `JazzChordPredictor`, alias `jchords`) over 2,614 standards with $O(1)$ 12-key transposition. |

---

### 1.5 Pretrained Model Zoo & Open-Weights Foundation Models — [`ylecun/litorch-modelzoo`](https://github.com/ylecun/litorch-modelzoo)

Install all 7 packages at once: `./lipip install gh:ylecun/litorch-modelzoo`

| Package | Install | Description |
| :--- | :--- | :--- |
| [**`modelzoo`**](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/modelzoo/README.md) | `./lipip install modelzoo` | Unified Model Zoo hub & catalog (alias `zoo`): `zoo-list`/`zoo-search`/`zoo-info`/`zoo-load` cross-modality dispatcher, zero-dependency C++17 JSON parser & Hugging Face BPE tokenizer, sharded `.safetensors` hub I/O, precision-safe lazy layers, and 1D/2D/3D RoPE. |
| [**`llm`**](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/llm/README.md) | `./lipip install llm` | Native Hugging Face open-weights LLM, Sparse MoE & Hybrid SSM runtime (alias `llm`): Qwen3 / Qwen3-MoE, Qwen2/2.5, Llama 3, Mistral / Ministral 3, SmolLM2, Gemma 2/3, Phi-3/4, DeepSeek-V3 MLA + MoE, GPT-OSS, Meta Muse Glimmer (3:1 SWA/NoPE + output-gated attn), NVIDIA Nemotron-H & Nemotron-3 (hybrid Mamba-2 + Relu2-MLP/MoE + GQA), and Mamba S6. *Deps: `modelzoo`.* |
| [**`vision`**](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/vision/README.md) | `./lipip install vision` | Pretrained Vision Foundation Models (alias `vis`): DINOv2 (registers + bicubic PE interpolation), DINOv3 (2D RoPE + SwiGLU), CLIP & SigLIP/SigLIP-2 (MAP attention pooling & zero-shot), SAM / SAM-2 (promptable Two-Way Transformer segmentation), Depth Anything V2 (DPT neck), and V-JEPA 2 (3D tubelet + 3D RoPE video encoder & masked predictor). *Deps: `modelzoo`.* |
| [**`vlm`**](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/vlm/README.md) | `./lipip install vlm` | Multimodal Vision-Language Models with KV-cached generation (alias `vlm`): LLaVA, Qwen2/2.5-VL (2D-RoPE ViT + 2×2 spatial patch merger), PaliGemma (SigLIP + Gemma), InternVL (2×2 pixel-unshuffle + MLP projector), and Meta Muse Glimmer (Perception ViT + GELU adapter + 3:1 SWA/NoPE). *Deps: `modelzoo`, `llm`, `vision`.* |
| [**`speech`**](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/speech/README.md) | `./lipip install speech` | Audio & Speech Foundation Models (alias `speech`): Whisper encoder-decoder ASR (incremental encoder/decoder KV-cache + HF save/load), Wav2Vec 2.0 / HuBERT (7-layer waveform CNN + Transformer + CTC greedy decode), and EnCodec / DAC (SEANet + Residual Vector Quantizer neural codec). *Deps: `modelzoo`.* |
| [**`genmodels`**](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/genmodels/README.md) | `./lipip install genmodels` | Generative Image & Video Models (alias `gen`): AutoencoderKL VAE (SD/SDXL 4-ch & FLUX 16-ch), DiT (AdaLN-Zero + CFG Rectified Flow sampler), FLUX / SD3 MMDiT (dual-stream joint attention + single-stream 2D-RoPE), and VideoDiT (3D patchify + 3D RoPE). *Deps: `modelzoo`.* |
| [**`detection`**](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/detection/README.md) | `./lipip install detection` | Object Detection & Universal Segmentation (alias `det`): DETR (2D sinusoidal PE + Transformer + differentiable GIoU), YOLOv8 / YOLO11 (C2f + SPPF + PANet + anchor-free DFL head + NMS), and Mask2Former (FPN Pixel Decoder + masked-attention Transformer). *Deps: `modelzoo`.* |

---

## 2. Core Bundled Packages (`packages/`, 19 Packages)

These packages ship directly inside the core LiTorch repository under `packages/`. They are immediately importable via `(import "<name>" as '<alias>)` (and native backends like `gui`, `os`, `triton`, or `z3` can also be built/configured via `./lipip install <pkg> --sys-deps` or `make`).

| Package | Category | Description |
| :--- | :--- | :--- |
| [**`jepa`**](jepa.md) | Deep Learning | Principled JEPA class hierarchy (alias `jepa`): multi-modal 5D `State`, typed `Cost` & safety constraints (Augmented Lagrangian), EBM Inferencers, `XPJEPA` (Siamese/EMA), `CTPJEPA` (SVReg, Slow-SVReg & `GatedResidualStatePredictor`), `HierarchicalJEPA`, and Content-Geometry diagnostics. |
| [**`diffusion`**](diffusion.md) | Deep Learning | Unified EBM-based Diffusion, Score-Based, Flow Matching, Consistency & Denoising Autoencoder library (`VectorFieldEBM < EBM`, alias `diff`): `EnergyGradientEBM`, DSM & Sliced Score Matching, `DenoisingAutoencoder`, `ScoreModel` (NCSN), `DDPM`/`DDIM` + CFG, `EDMDiffusion`, `FlowMatching` (OT-CFM/Reflow/`log-prob`), `ConsistencyModel`, `EMAWeights`, `TimeCondMLP` & `TimeCondUNet2d`. |
| [**`fixedpoint`**](fixedpoint.md) | Deep Learning | Implicit fixed-point dynamical systems & $O(1)$-memory Recurrent Backpropagation (Almeida 1987, Pineda 1987, LeCun 1988, DEQ, monDEQ, Amos OptNet; alias `fp`): Picard/Anderson/Broyden/RK4-ODE solvers, matrix-free RBP/Anderson/GMRES/BiCGSTAB/Exact/JFB/Phantom adjoints, `AlmeidaPinedaRNN`, `DEQLayer`, `MonotoneDEQ`, `AttractorMemory`, `ImplicitOptLayer` & `EnergyFixedPoint`. |
| [**`dl_opt`**](dl_compiler.md) | Compiler & GPU | Homoiconic deep learning graph optimizer (alias `dlopt`): algebraic/numerical rewrites, optimal DP MatMul parenthesization, CSE, automatic C++17 autograd kernel fusion (`define-optimized`), and `Conv2d+BatchNorm2d` folding. |
| [**`shape_verify`**](dl_compiler.md) | Compiler & GPU | Z3-powered static symbolic tensor shape verifier (alias `sver`), counterexample synthesizer (`verify-model-shapes`), and backwards input shape solver (`solve-valid-input-shape`). *Deps: `z3`.* |
| [**`ad_compile`**](dl_compiler.md) | Compiler & GPU | Source-to-source Reverse (VJP) & Forward (JVP) Automatic Differentiation compiled to zero-tape OpenMP C++17 kernels (`define-native-vjp`, `define-native-jvp`; alias `ad`). |
| [**`triton`**](triton.md) | Compiler & GPU | Zero-Python-at-runtime AOT Triton GPU kernels (alias `triton`): homoiconic S-expression Triton DSL, SPIR-V (Intel Arc XPU) & CUBIN/PTX (NVIDIA CUDA) launcher, autograd, and auto-fused forward+backward GPU ops. *Native: `build/liblitorch_triton.so`.* |
| [**`sym`**](advanced_libraries.md) | Compiler & GPU | Symbolic algebra, exact differentiation, Taylor expansion, LaTeX rendering, and fused C++17 autograd kernel codegen (alias `sym`). |
| [**`z3`**](advanced_libraries.md) | Compiler & GPU | Microsoft Z3 SMT solver dynamic FFI bridge with Lisp S-expression SMT-LIB2 interface and theorem proving (alias `z3`). *Native: Z3 SDK (`scripts/setup_z3.sh`).* |
| [**`trace`**](tracing.md) | World Models & AI | Zero-overhead C++ VM execution tracer (`trace-run`, alias `trc`) recording Code World Model (CWM) `(state_t, instruction, state_t1, delta)` JSONL/S-expression trajectories. |
| [**`dwim`**](translators.md) | World Models & AI | DWIM ("Do What I Mean") compile-time natural-language code synthesis macro (`dwim`, `define-dwim`, `dwim-expand`; alias `dwim`) with lexical context awareness and disk caching. |
| [**`translate`**](translators.md) | Translation | 100% local offline bidirectional PyTorch ↔ LiTorch AST translators (`torch->litorch`, `litorch->torch`, `eval-pytorch`, `translate-file`; alias `tr`). *Deps: Python 3 AST parser.* |
| [**`py_compat`**](translators.md) | Translation | Lightweight runtime compatibility helpers used by code generated by the PyTorch → LiTorch translator (alias `pyc`). |
| [**`gui`**](gui.md) | GUI & IDE | Qt 6 OOP GUI toolkit (alias `gui`) with non-blocking Live REPL event multiplexing, widgets, layouts, 2D vector & PyTorch Tensor `Canvas`, `Image`/`Sprite`, `PlotCanvas`, and `Timer`. *Native: Qt 6 Widgets (`build/liblitorch_qt.so`).* |
| [**`plot`**](plot.md) | GUI & IDE | Matplotlib-style 2D/3D scientific plotting package (`pyplot` & OOP `Figure`/`Axes`, alias `plt`): line, scatter, bar, hist, imshow, heatmap, contour/contourf, quiver, 3D surface, equal aspect, interactive Qt 6 controls & PNG/SVG export. *Deps: `gui` (SVG needs none).* |
| [**`ide`**](ide.md) | GUI & IDE | Self-hosted LiTorch Qt 6 split-pane IDE (alias `ide`) with Lisp syntax highlighting, paren matching, Emacs/Standard/Vim modes, live REPL, Preferences, Object Inspector, and Translator (`./scripts/litorch-ide`). *Deps: `gui`.* |
| [**`os`**](os.md) | System | Native C++17 POSIX & OS interaction library (alias `os`) with `Path` OOP class, safe argv `Process`/`run` & kernel `sh-pipe` pipelines, Lisp shell commands (`ls`, `find`, `grep`, `sed`, `tar`, `|>`), sockets/HTTP, regex, hashing, and JSON/CSV/INI/TOML I/O. *Native: `build/liblitorch_os.so`.* |
| [**`remote_session`**](remote_session.md) | System | Launch and monitor remote SSH, Slurm HPC GPU, or TCP LiTorch sessions from a local Live REPL (alias `rs`) with real-time Qt 6 metric plots, tensor frame streaming, and parameter sliders. *Deps: `gui`, `plot`.* |
| [**`vecmath`**](../packages/vecmath/README.md) | Example | Minimal reference example of an installable LiTorch package (alias `vm`): clean unprefixed 2D/3D vector and geometry helpers (`dot`, `norm`, `normalize`, `cross`, `lerp`, `Vec3`). |

---

## 3. Built-in Standard Libraries (`lib/`, 8 Libraries)

Always available in every LiTorch installation via `(import "<name>")`. Optional native extensions (`video`, `data`, `openvino`) can be built via `make <target>` or `./lipip install <name> --sys-deps`.

| Library | Description |
| :--- | :--- |
| [**`nnlib`**](nnlib.md) | PyTorch `nn.Module`-style layers (`Linear`, `Conv1d/2d/3d`, Norms, Attention, Transformers), Vision Zoo (`ResNet`, `ConvNeXt`, `ViT`, `UNet`, `GPT`), modular EBMs & Inferencers, `AssociativeMemory`, Hugging Face `.safetensors` Hub, and `Trainer` (alias `nn`). |
| [**`image`**](image.md) | Tensor-backed image processing (alias `img`): I/O, color spaces, histograms/Otsu, differentiable geometric warping, Sobel/Canny/Harris, morphology, 2D FFT filtering, and SSIM/PSNR metrics. |
| [**`audio`**](audio.md) | Audio & speech DSP (alias `aud`): binary WAV I/O, FIR/IIR biquads, STFT/ISTFT, Mel/MFCC, Time-Domain CQT, Cepstrum, Levinson-Durbin LPC & formants, YIN pitch tracking, TD-PSOLA, and Phase Vocoder. |
| [**`video`**](video.md) | Low-latency V4L2 (Linux) & AVFoundation (macOS) live camera capture (`Camera`) and FFmpeg video decoding/encoding (`VideoReader`, `VideoWriter`) directly to/from PyTorch Tensors (alias `vid`). *Optional native: FFmpeg + libjpeg (`build/liblitorch_video.so`, `make video`).* |
| [**`data`**](systems.md) | Zero-GIL multi-threaded C++17 `PrefetchDataLoader` for high-throughput PyTorch tensor batching (alias `data`). *Optional native: `build/liblitorch_data.so` (`make data`).* |
| [**`openvino`**](accelerators.md) | Intel OpenVINO NPU/GPU/CPU inference runtime and direct `nnlib` model graph export (alias `ov`). *Optional native: OpenVINO C++ Runtime (`build/liblitorch_ov.so`, `make openvino`).* |
| [**`profile`**](systems.md) | C++ VM call profiler and `nnlib` per-layer latency, FLOPs, and parameter profiler (alias `prof`). |
| [**`remote`**](remote.md) | Lush-style remote LiTorch interpreters (`RemoteLiTorch`) and `WorkerPool` parallel collectives with binary PyTorch Tensor RPC over pipes, SSH, and TCP (alias `rem`). |

---

← Previous: [Module & Package System (`lipip`)](packages.md) · [Documentation Index](README.md) · Next: [Examples Catalog](../examples/README.md) →
