# LiTorch Examples

Run any example from the repository root with `./litorch <path>`.

The `examples/` directory mirrors the sections on the [main documentation front page](../README.md):

- [`core/`](core/) — Core language, native C++17 compiler benchmarks, and C/C++ FFI
- [`deep-learning/`](deep-learning/) — `lib/nnlib` neural nets, Vision, EBMs, Diffusion/Flow Matching, Implicit Fixed-Point Dynamics (RBP/DEQ/OptNet), and JEPA world models
- [`homoiconic-ai/`](homoiconic-ai/) — Homoiconic DL compiler (`dl_opt`/`shape_verify`/`ad_compile`) and CWM VM tracing
- [`vision/`](vision/) — Tensor image processing (`lib/image.scm`) and live camera/FFmpeg video (`lib/video.scm`)
- [`system/`](system/) — POSIX/Lisp shell (`packages/os`) and binary Tensor RPC (`lib/remote.scm`)

Domain examples live in their respective sibling repositories (install packages via `./lipip install <pkg>`):
- [`ylecun/litorch-math`](https://github.com/ylecun/litorch-math/tree/main/examples) — Applied math (`nummath`), PDEs, symbolic regression, Nevergrad, graphs, SAT/MaxSAT, combinatorial optimization, FAISS, GOFAI, Lean 4 Proof World Models, and LLMs
- [`ylecun/litorch-ide`](https://github.com/ylecun/litorch-ide/tree/main/examples) — Qt 6 OOP GUI widgets, Matplotlib-style scientific plotting (`plot`), IDE, and `remote_session`
- [`ylecun/litorch-cad`](https://github.com/ylecun/litorch-cad/tree/main/examples) — OpenGL 3.3 Core 3D (`gl3d`), OpenCSG parametric CAD, and CGAL exact B-Rep solid modeling
- [`ylecun/litorch-sim`](https://github.com/ylecun/litorch-sim/tree/main/examples) — MuJoCo robotics, neural control, Reinforcement Learning, raylib 5.5, and sprite-based arcade games (with `examples/assets/`)
- [`ylecun/litorch-music`](https://github.com/ylecun/litorch-music/tree/main/examples) — Real-time MIDI/tracker, vintage analog & physical modeling synths, differentiable Eurorack, and neural jazz

---

## Core Language, Compiler & FFI (`examples/core/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`teaser.scm`](core/teaser.scm) | Live 5-second feature showcase (Tensors, `[slice]`, `{infix}`, `define-native`, `define-native-autograd`, MLP, L-BFGS, FAISS, HF) | `./litorch examples/core/teaser.scm` |
| [`bench_fib.scm`](core/bench_fib.scm) | LiTorch VM vs `define-native` C++ compiler benchmark (compare with [`bench_fib.py`](core/bench_fib.py)) | `./litorch examples/core/bench_fib.scm` |
| [`ffi_demo.scm`](core/ffi_demo.scm) | C FFI (`libm`, `libc` `qsort` callback) + C++ Tensor extension ([`cpp_ext_sample.cpp`](core/cpp_ext_sample.cpp)) | `./litorch examples/core/ffi_demo.scm` |

## Deep Learning (`examples/deep-learning/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`mlp_xor.scm`](deep-learning/mlp_xor.scm) | Minimal 2-layer PyTorch MLP learning XOR | `./litorch examples/deep-learning/mlp_xor.scm` |
| [`oop_nn.scm`](deep-learning/oop_nn.scm) | PyTorch `nn.Module`-style OOP `Sequential` MLP (`(import "nnlib" as 'nn)`) | `./litorch examples/deep-learning/oop_nn.scm` |
| [`lenet_mnist.scm`](deep-learning/lenet_mnist.scm) | Minimalist LeNet-5 CNN on MNIST (terminal loss & error rates) | `./litorch examples/deep-learning/lenet_mnist.scm` |
| [`lenet_mnist_gui.scm`](deep-learning/lenet_mnist_gui.scm) | LeNet-5 on MNIST with interactive Qt 6 hyperparameter dashboard & XPU/OpenVINO support | `./litorch examples/deep-learning/lenet_mnist_gui.scm --run` |
| [`gpt2_text.scm`](deep-learning/gpt2_text.scm) | Mini GPT-2 causal Transformer trained on text | `./litorch examples/deep-learning/gpt2_text.scm` |
| [`ebm_demo.scm`](deep-learning/ebm_demo.scm) | Modular Energy-Based Models (`EBM`, `RegressorEBM`, `JointEmbeddingEBM`, `LatentEBM`) + live energy plot | `./litorch examples/deep-learning/ebm_demo.scm` |
| [`diffusion_demo.scm`](deep-learning/diffusion_demo.scm) | Unified EBM & vector-field generative models (`packages/diffusion`: Scalar EBM + DSM, DAE Tweedie score & walk-jump, DDPM/DDIM + CFG, EDM Heun, OT-CFM Flow Matching + `log-prob`, 1-step Consistency Model) | `./litorch examples/deep-learning/diffusion_demo.scm` |
| [`diffusion_gui_demo.scm`](deep-learning/diffusion_gui_demo.scm) | Interactive Qt 6 Drawing Pad, Live Training & Vector-Field Studio (`packages/diffusion` + `packages/plot` + `packages/gui`: draw custom 2D manifolds or spray/erase samples, pick presets, click **Restart Training** to watch all 6 energy/vector fields evolve live — Scalar EBM $-\nabla E$, DAE Tweedie score, DDPM/EDM score fields, Flow Matching velocity & `log p(x)`, 1-step Consistency jump — plus live time slider) | `./litorch examples/deep-learning/diffusion_gui_demo.scm` |
| [`fixedpoint_demo.scm`](deep-learning/fixedpoint_demo.scm) | Implicit Fixed-Point Dynamics & $O(1)$-memory RBP showcase (`packages/fixedpoint`: exact RBP/Anderson/GMRES/BiCGSTAB vs 80-step BPTT, `AlmeidaPinedaRNN`, `MonotoneDEQ`, non-conservative `AttractorMemory`, Amos Simplex QP `ImplicitOptLayer`, `EnergyFixedPoint` bilevel EBM bridge) | `./litorch examples/deep-learning/fixedpoint_demo.scm` |
| [`fixedpoint_gui_demo.scm`](deep-learning/fixedpoint_gui_demo.scm) | Interactive Qt 6 Fixed-Point Attractor & Basins-of-Attraction Studio (`packages/fixedpoint` + `packages/plot` + `packages/gui`: click to place/remove attractors, pick adjoint solver, restart training & watch non-conservative phase portrait and basins evolve live!) | `./litorch examples/deep-learning/fixedpoint_gui_demo.scm` |
| [`ctp_jepa_demo.scm`](deep-learning/ctp_jepa_demo.scm) | Causal Temporal JEPA (`CTPJEPA`) & Action-Conditioned MPC world-model planning | `./litorch examples/deep-learning/ctp_jepa_demo.scm` |
| [`jepa_world_model_demo.scm`](deep-learning/jepa_world_model_demo.scm) | JEPA Hierarchy & Slow-SVReg visual showcase (`packages/jepa`: collapse vs SVReg/Slow-SVReg, latent maps & planning) | `./litorch examples/deep-learning/jepa_world_model_demo.scm` |
| [`video_hjepa_4x4x4_demo.scm`](deep-learning/video_hjepa_4x4x4_demo.scm) | 4-stage `4x4x4` spatiotemporal Video `HierarchicalJEPA` (`256x256@16Hz` -> `64x64@4Hz` -> `16x16@1Hz` -> `4x4@1/4Hz` -> `1x1@1/16Hz`, 32s–64s clips, 3-layer conv encoders, 3–6 layer causal conv predictors, separate stage training with 1–16 AR steps & SVReg) | `./litorch examples/deep-learning/video_hjepa_4x4x4_demo.scm --smoke-test` |
| [`ego_exo_world_model_demo.scm`](deep-learning/ego_exo_world_model_demo.scm) | Ego/Exo Factorized World Model training, held-out rollout, zero-shot ego gain shift adaptation & pushing benchmark (`EgoExoStatePredictor`) | `./litorch examples/deep-learning/ego_exo_world_model_demo.scm` |
| [`sparse_ae_mnist.scm`](deep-learning/sparse_ae_mnist.scm) | ConvNet / MLP Sparse Auto-Encoder on MNIST with `SparseStdRegularizer` (L1 + per-component std hinge, arXiv:2601.05230), linear probe & 4-panel visual | `./litorch examples/deep-learning/sparse_ae_mnist.scm` |
| [`drsae_imagenet.scm`](deep-learning/drsae_imagenet.scm) | Convolutional Discriminative Recurrent Sparse Auto-Encoder (`ConvDrSAE`, Rolfe & LeCun arXiv:1301.3775) + `SparseStdRegularizer` on ImageNet-1k with RGB filter-bank & reconstruction plots | `./litorch examples/deep-learning/drsae_imagenet.scm --smoke-test` |
| [`associative_memory_demo.scm`](deep-learning/associative_memory_demo.scm) | Differentiable Key-Value Associative Memory (configurable similarity/normalization + 50k FAISS top-m) | `./litorch examples/deep-learning/associative_memory_demo.scm` |
| [`imagenet_train.scm`](deep-learning/imagenet_train.scm) | ImageNet-1k streaming Parquet trainer/evaluator (`ResNet18/50`, `ConvNeXtTiny`, `ViTTiny`, `MobileNetV2`, `VGG11`) on XPU/CPU | `./litorch examples/deep-learning/imagenet_train.scm --smoke-test` |
| [`imagenet_retrieval_demo.scm`](deep-learning/imagenet_retrieval_demo.scm) | ImageNet-1k FAISS visual search + Differentiable `AssociativeMemory` metric learning + contact sheet PNG | `./litorch examples/deep-learning/imagenet_retrieval_demo.scm` |
| [`camera_convnext_demo.scm`](deep-learning/camera_convnext_demo.scm) | Real-time V4L2/AVFoundation camera or FFmpeg video classifier with pre-trained Hugging Face `ConvNeXt-Tiny` on XPU/MPS/CPU + live Top-5 bars | `./litorch examples/deep-learning/camera_convnext_demo.scm /dev/video1 --format MJPG --width 1280 --height 720` |
| [`llm_generate_demo.scm`](deep-learning/llm_generate_demo.scm) | Native Hugging Face open-weights LLM inference (`packages/llm`: offline mini Qwen3 or full Qwen3/Llama-3/Mistral checkpoints) | `./litorch examples/deep-learning/llm_generate_demo.scm` |
| [`llm_chatbot_demo.scm`](deep-learning/llm_chatbot_demo.scm) | Interactive local multi-turn streaming Qwen3-0.6B chatbot (`packages/llm` + Qt 6 / terminal) | `./litorch examples/deep-learning/llm_chatbot_demo.scm` |
| [`rl_demo.scm`](deep-learning/rl_demo.scm) | Reinforcement Learning benchmark (`packages/rl`: Tabular, DQN, A2C, PPO, SAC across 4 environments + `packages/plot` curves) | `./litorch examples/deep-learning/rl_demo.scm` |
| [`rl_gui_demo.scm`](deep-learning/rl_gui_demo.scm) | Interactive Qt 6 Reinforcement Learning Studio (`packages/rl`: watch agents learn and control environments live) | `./litorch examples/deep-learning/rl_gui_demo.scm` |

## Homoiconic DL Compiler, Symbolic AI, Reasoning & World Models (`examples/homoiconic-ai/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`homoiconic_dl_compiler_demo.scm`](homoiconic-ai/homoiconic_dl_compiler_demo.scm) | Homoiconic DL Compiler Suite (`packages/dl_opt`, `shape_verify`, `ad_compile`): algebraic graph optimizer + C++17 fusion, Z3 static shape proofs, and zero-tape OpenMP AD | `./litorch examples/homoiconic-ai/homoiconic_dl_compiler_demo.scm` |
| [`proof_world_model_demo.scm`](homoiconic-ai/proof_world_model_demo.scm) | Live Lean 4 tactic kernel + CWM proof trace collection + JEPA Action-Conditioned `ProofWorldModel` & Best-First proof search (`packages/lean`, `packages/proof_world_model`) | `./litorch examples/homoiconic-ai/proof_world_model_demo.scm` |
| [`cwm_trace_demo.scm`](homoiconic-ai/cwm_trace_demo.scm) | C++ VM execution tracer (`packages/trace`) generating `(state_t, instruction, state_t1, delta)` JSONL Code World Model trajectories | `./litorch examples/homoiconic-ai/cwm_trace_demo.scm` |

## Applied Mathematics & PDEs (`examples/applied-math/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`nummath_demo.scm`](applied-math/nummath_demo.scm) | Applied math & numerical methods showcase (`packages/nummath`: special functions, Tanh-Sinh quadrature, RK45 with event detection, `expm`, CARE/DARE Riccati, 2D spectral Poisson PDE, differentiable Sinkhorn OT) | `./litorch examples/applied-math/nummath_demo.scm` |
| [`optim_demo.scm`](applied-math/optim_demo.scm) | Numerical optimization benchmark (`packages/nummath/optim.scm`: Polak-Ribière/Fletcher-Reeves CG, BFGS, L-BFGS, Newton-CG, Nelder-Mead) | `./litorch examples/applied-math/optim_demo.scm` |
| [`optim_gui_demo.scm`](applied-math/optim_gui_demo.scm) | Interactive Qt 6 Optimization Trajectory Studio (`packages/nummath/optim.scm` — click landscape to race optimizers live) | `./litorch examples/applied-math/optim_gui_demo.scm` |
| [`pde_demo.scm`](applied-math/pde_demo.scm) | Multi-paradigm PDE solving suite (`packages/pde`: Geometric Multigrid Poisson, 1D Euler Sod shock tube HLL+MUSCL-TVD, 2D pseudo-spectral Navier-Stokes Taylor-Green vortex, 2D Delaunay P1 FEM drumhead eigenmodes, split-step Fourier quantum Schrödinger equation) | `./litorch examples/applied-math/pde_demo.scm` |
| [`pde_gui_demo.scm`](applied-math/pde_gui_demo.scm) | Interactive Qt 6 PDE Simulation Studio (`packages/pde`: 7 live PDE paradigms — 2D wave tank, Gray-Scott morphogenesis, Navier-Stokes, Cahn-Hilliard, Sod shock tube, quantum tunneling, FEM drumhead) | `./litorch examples/applied-math/pde_gui_demo.scm` |
| [`symreg_demo.scm`](applied-math/symreg_demo.scm) | Symbolic regression discovery showcase (`packages/symreg`: SINDy physics & Lorenz ODE discovery, Hybrid GP+Autograd Pareto frontier, differentiable `EQLRegressor` with `packages/plot` visuals) | `./litorch examples/applied-math/symreg_demo.scm` |
| [`nevergrad_demo.scm`](applied-math/nevergrad_demo.scm) | Zeroth-order black-box optimization benchmark (`packages/nevergrad`: CMA, DiagonalCMA, TwoPointsDE, PSO, BayesOpt, NGOpt across 4 regimes) | `./litorch examples/applied-math/nevergrad_demo.scm` |

## Algorithms (`examples/algorithms/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`graph_demo.scm`](algorithms/graph_demo.scm) | 4-panel visual graph theory & spectral showcase (`packages/graph` + `packages/plot`: Karate Club spectral communities, PageRank/betweenness, Kruskal MST + Dijkstra, Petersen DSATUR coloring) | `./litorch examples/algorithms/graph_demo.scm` |
| [`sat_demo.scm`](algorithms/sat_demo.scm) | CDCL SAT, Core-Guided WPM1 MaxSAT, Pseudo-Boolean constraints, N-Queens, Sudoku & Graph Coloring showcase (`packages/sat`) | `./litorch examples/algorithms/sat_demo.scm` |
| [`combopt_demo.scm`](algorithms/combopt_demo.scm) | Combinatorial optimization showcase (`packages/combopt`: MILP, QUBO/Ising Parallel SA, Max-Cut SDP, TSP, Knapsack, Exact Cover & Job-Shop Scheduling) | `./litorch examples/algorithms/combopt_demo.scm` |
| [`faiss_demo.scm`](algorithms/faiss_demo.scm) | Meta FAISS vector search (`packages/faiss`: `Flat`, `IVF`, `SQ8`, `PQ`, `HNSW`), K-Means & PyTorch neural retrieval | `./litorch examples/algorithms/faiss_demo.scm` |
| [`gofai_demo.scm`](algorithms/gofai_demo.scm) | All 6 GOFAI & neuro-symbolic engines (`packages/gofai`: Prolog + proof trees, MYCIN certainty factors, differentiable soft-logic, AC-3/MRV CSP, STRIPS A\* planning, Minsky Frames) | `./litorch examples/algorithms/gofai_demo.scm` |

## IDE, GUI & Plotting (`examples/gui-plotting/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`qt_widgets_demo.scm`](gui-plotting/qt_widgets_demo.scm) | Qt 6 widgets, timed drawings, sliders, text boxes & callbacks showcase (`packages/gui`) | `./litorch examples/gui-plotting/qt_widgets_demo.scm` |
| [`gui_tensor_demo.scm`](gui-plotting/gui_tensor_demo.scm) | Live animated PyTorch Tensor visualizer in Qt 6 (`packages/gui`) | `./litorch examples/gui-plotting/gui_tensor_demo.scm` |
| [`plot_gallery_demo.scm`](gui-plotting/plot_gallery_demo.scm) | Matplotlib-style 2×3 multi-panel scientific gallery + dark-theme DL training figure (`packages/plot`, PNG/SVG export) | `./litorch examples/gui-plotting/plot_gallery_demo.scm` |
| [`plot_interactive_demo.scm`](gui-plotting/plot_interactive_demo.scm) | Interactive Qt 6 Plot Studio (`packages/plot`: live theme/colormap/zoom/3D camera inspector & custom `(plt.interact ...)` controls) | `./litorch examples/gui-plotting/plot_interactive_demo.scm` |

## Vision & Video (`examples/vision/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`image_demo.scm`](vision/image_demo.scm) | Tensor image processing studio (`lib/image.scm`: filters, Canny, Harris, morphology, FFT, SSIM, Qt 6) | `./litorch examples/vision/image_demo.scm` |
| [`video_camera_demo.scm`](vision/video_camera_demo.scm) | Live V4L2/AVFoundation Camera & FFmpeg PyTorch Vision Studio (`lib/video.scm`: Sobel edges, motion detector, thermal map & MP4 recording) | `./litorch examples/vision/video_camera_demo.scm` |

## 3D Graphics & CAD (`examples/3d-cad/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`gl3d_demo.scm`](3d-cad/gl3d_demo.scm) | Interactive 3D Studio (`packages/gl3d`: Qt 6 + OpenGL 3.3 Core, live PyTorch wave surface) | `./litorch examples/3d-cad/gl3d_demo.scm` |
| [`opencsg_demo.scm`](3d-cad/opencsg_demo.scm) | Interactive OpenCSG 1.8.2 Parametric 3D CAD Studio (`packages/opencsg`: 4 parametric solids + binary STL export) | `./litorch examples/3d-cad/opencsg_demo.scm` |
| [`cgal_demo.scm`](3d-cad/cgal_demo.scm) | Interactive CGAL 6.x Exact B-Rep CAD Studio (`packages/cgal`: exact booleans, Minkowski sum, Convex Hull, Cutaway Clip, Remesh/Simplify/Subdivide, STL/OBJ) | `./litorch examples/3d-cad/cgal_demo.scm` |

## Simulation, Robotics & Game Engines (`examples/simulation-games/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`mujoco_demo.scm`](simulation-games/mujoco_demo.scm) | Interactive MuJoCo 3D Robotics & PyTorch DARE-LQR Control Studio (`packages/mujoco`: Cart-Pole / Humanoid) | `./litorch examples/simulation-games/mujoco_demo.scm` |
| [`truck_backer_upper.scm`](simulation-games/truck_backer_upper.scm) | Widrow-Nguyen (1989) Truck Backer-Upper (2-stage Neural Emulator + curriculum BPTT + live Qt 6 yard) | `./litorch examples/simulation-games/truck_backer_upper.scm` |
| [`raylib_demo.scm`](simulation-games/raylib_demo.scm) | raylib 5.5 3D Tensor terrain, live GPU plasma, GLSL shader & Vision FBO (`packages/raylib`) | `./litorch examples/simulation-games/raylib_demo.scm` |
| [`lunar_lander.scm`](simulation-games/lunar_lander.scm) | Sprite-based Lunar Lander arcade game with PD Autopilot | `./litorch examples/simulation-games/lunar_lander.scm` |
| [`air_taxi.scm`](simulation-games/air_taxi.scm) | Sprite-based Air Taxi neon skyline passenger cab game | `./litorch examples/simulation-games/air_taxi.scm` |
| [`spacewar.scm`](simulation-games/spacewar.scm) | Sprite-based Orbital Spacewar! around Jupiter (1P vs AI / 2P) | `./litorch examples/simulation-games/spacewar.scm` |

## Audio DSP, Real-Time Music, Synthesizers & Neural Music (`examples/music-audio/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`audio_demo.scm`](music-audio/audio_demo.scm) | Audio & speech DSP studio (`lib/audio.scm`: Time-Domain CQT, LPC, Cepstrum, TD-PSOLA, pitch shifting) | `./litorch examples/music-audio/audio_demo.scm` |
| [`music_synth_demo.scm`](music-audio/music_synth_demo.scm) | Live Audio (PipeWire/ALSA or CoreAudio) & MIDI polyphonic synthesizer (`packages/music`) | `./litorch examples/music-audio/music_synth_demo.scm` |
| [`midi_tracker_app.scm`](music-audio/midi_tracker_app.scm) | Full-featured Renoise/MilkyTracker-style MIDI Tracker Qt 6 application (`packages/midi_tracker` + `packages/music`) | `./litorch examples/music-audio/midi_tracker_app.scm` |
| [`poly_analog_synth.scm`](music-audio/poly_analog_synth.scm) | "PolyPutney D" 8-voice Minimoog / EMS VCS3 analog synth (`packages/analog_synth`, Qt 6 + MIDI I/O) | `./litorch examples/music-audio/poly_analog_synth.scm` |
| [`minimoog_model_d.scm`](music-audio/minimoog_model_d.scm) | Interactive 1970 Minimoog Model D monophonic analog synthesizer emulator (`packages/modular`) | `./litorch examples/music-audio/minimoog_model_d.scm` |
| [`vcs3_synthi_aks.scm`](music-audio/vcs3_synthi_aks.scm) | Interactive 1969 EMS VCS3 (Putney) / Synthi AKS pin-matrix synthesizer emulator (`packages/modular`) | `./litorch examples/music-audio/vcs3_synthi_aks.scm` |
| [`physical_instruments.scm`](music-audio/physical_instruments.scm) | Differentiable physical modeling synthesizer for Woodwinds, Brass, and Strings (`packages/modular`) | `./litorch examples/music-audio/physical_instruments.scm` |
| [`modular_demo.scm`](music-audio/modular_demo.scm) | Differentiable Eurorack modular synth & PyTorch inverse-synthesis demo (`packages/modular`) | `./litorch examples/music-audio/modular_demo.scm` |
| [`modular_matrix_gui.scm`](music-audio/modular_matrix_gui.scm) | "MatrixRack" VCS3 / Arturia MatrixBrute bipolar pin-matrix GUI for Eurorack synth (`packages/modular`) | `./litorch examples/music-audio/modular_matrix_gui.scm` |
| [`eurorack_studio.scm`](music-audio/eurorack_studio.scm) | Interactive Eurorack Studio: mount/remove/reorder ALL 26 `packages/modular` classes with custom faceplates + dynamic CV/Audio matrix (`packages/eurorack_gui`) | `./litorch examples/music-audio/eurorack_studio.scm` |
| [`neural_synth_demo.scm`](music-audio/neural_synth_demo.scm) | Differentiable neural audio synthesizer (`packages/neural_synth`: Causal À Trous ConvNet + MIDI) | `./litorch examples/music-audio/neural_synth_demo.scm` |
| [`jazz_composer_demo.scm`](music-audio/jazz_composer_demo.scm) | End-to-end Bebop/Hardbop jazz composer + neural synth (`packages/jazz_composer`) | `./litorch examples/music-audio/jazz_composer_demo.scm` |
| [`jazz_chords_demo.scm`](music-audio/jazz_chords_demo.scm) | Causal Transformer (`JazzChordPredictor`) trained on 2,614 jazz standards with 12-key augmentation & progression generation (`packages/jazz_chords`) | `./litorch examples/music-audio/jazz_chords_demo.scm --steps 250` |

## System & Distributed Computing (`examples/system/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`os_shell_demo.scm`](system/os_shell_demo.scm) | System, POSIX & Lisp shell utilities showcase (`packages/os`) | `./litorch examples/system/os_shell_demo.scm` |
| [`remote_demo.scm`](system/remote_demo.scm) | `RemoteLiTorch` binary Tensor RPC & 4-worker data-parallel gradients (`lib/remote.scm`) | `./litorch examples/system/remote_demo.scm` |
| [`remote_session_demo.scm`](system/remote_session_demo.scm) | Remote GPU training + live local Qt 6 monitor (`packages/remote_session`: local worker, SSH, Slurm, or TCP) | `./litorch examples/system/remote_session_demo.scm` |
