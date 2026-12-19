# LiTorch Examples

Run any example from the repository root with `./litorch <path>`.

The `examples/` directory mirrors LiTorch's architecture:
- **Core & Standard Library (`lib/`)** demos live in [`core/`](core/), [`neural/`](neural/), [`control/`](control/), [`image/`](image/), [`video/`](video/), [`audio/`](audio/), [`remote/`](remote/), and [`games/`](games/) (sharing sprites in [`assets/`](assets/)).
- **Bundled Package (`packages/<name>/`)** demos live in the matching **`examples/<name>/`** subfolder (`nummath/`, `pde/`, `symreg/`, `faiss/`, `gofai/`, `dl_opt/`, `proof_world_model/`, `trace/`, `gui/`, `plot/`, `gl3d/`, `opencsg/`, `cgal/`, `raylib/`, `mujoco/`, `music/`, `analog_synth/`, `modular/`, `eurorack_gui/`, `neural_synth/`, `jazz_composer/`, `jazz_chords/`).

---

## Part A — Core Language & Standard Library (`lib/`)

### Core Language, Compiler & FFI (`examples/core/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`teaser.scm`](core/teaser.scm) | Live 5-second feature showcase (Tensors, `[slice]`, `{infix}`, `define-native`, `define-native-autograd`, MLP, L-BFGS, FAISS, HF) | `./litorch examples/core/teaser.scm` |
| [`bench_fib.scm`](core/bench_fib.scm) | LiTorch VM vs `define-native` C++ compiler benchmark (compare with [`bench_fib.py`](core/bench_fib.py)) | `./litorch examples/core/bench_fib.scm` |
| [`ffi_demo.scm`](core/ffi_demo.scm) | C FFI (`libm`, `libc` `qsort` callback) + C++ Tensor extension ([`cpp_ext_sample.cpp`](core/cpp_ext_sample.cpp)) | `./litorch examples/core/ffi_demo.scm` |

### Neural Networks, EBMs, World Models & Vision (`examples/neural/`, `lib/nnlib`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`mlp_xor.scm`](neural/mlp_xor.scm) | Minimal 2-layer PyTorch MLP learning XOR | `./litorch examples/neural/mlp_xor.scm` |
| [`oop_nn.scm`](neural/oop_nn.scm) | PyTorch `nn.Module`-style OOP `Sequential` MLP | `./litorch examples/neural/oop_nn.scm` |
| [`lenet_mnist.scm`](neural/lenet_mnist.scm) | Minimalist LeNet-5 CNN on MNIST (terminal loss & error rates) | `./litorch examples/neural/lenet_mnist.scm` |
| [`lenet_mnist_gui.scm`](neural/lenet_mnist_gui.scm) | LeNet-5 on MNIST with interactive Qt 6 hyperparameter dashboard & XPU/OpenVINO support | `./litorch examples/neural/lenet_mnist_gui.scm --run` |
| [`gpt2_text.scm`](neural/gpt2_text.scm) | Mini GPT-2 causal Transformer trained on text | `./litorch examples/neural/gpt2_text.scm` |
| [`ebm_demo.scm`](neural/ebm_demo.scm) | Modular Energy-Based Models (`EBM`, `RegressorEBM`, `JointEmbeddingEBM`, `LatentEBM`) + live energy plot | `./litorch examples/neural/ebm_demo.scm` |
| [`ctp_jepa_demo.scm`](neural/ctp_jepa_demo.scm) | Causal Temporal JEPA (`CTPJEPA`) & Action-Conditioned MPC world-model planning | `./litorch examples/neural/ctp_jepa_demo.scm` |
| [`associative_memory_demo.scm`](neural/associative_memory_demo.scm) | Differentiable Key-Value Associative Memory (configurable similarity/normalization + 50k FAISS top-m) | `./litorch examples/neural/associative_memory_demo.scm` |
| [`imagenet_train.scm`](neural/imagenet_train.scm) | ImageNet-1k streaming Parquet trainer/evaluator (`ResNet18/50`, `ConvNeXtTiny`, `ViTTiny`, `MobileNetV2`, `VGG11`) on XPU/CPU | `./litorch examples/neural/imagenet_train.scm --smoke-test` |
| [`imagenet_retrieval_demo.scm`](neural/imagenet_retrieval_demo.scm) | ImageNet-1k FAISS visual search + Differentiable `AssociativeMemory` metric learning + contact sheet PNG | `./litorch examples/neural/imagenet_retrieval_demo.scm` |
| [`camera_convnext_demo.scm`](neural/camera_convnext_demo.scm) | Real-time V4L2/AVFoundation camera or FFmpeg video classifier with pre-trained Hugging Face `ConvNeXt-Tiny` on XPU/MPS/CPU + live Top-5 bars | `./litorch examples/neural/camera_convnext_demo.scm /dev/video1 --format MJPG --width 1280 --height 720` |

### Neural Control (`examples/control/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`truck_backer_upper.scm`](control/truck_backer_upper.scm) | Widrow-Nguyen (1989) Truck Backer-Upper (2-stage Neural Emulator + curriculum BPTT + live Qt 6 yard) | `./litorch examples/control/truck_backer_upper.scm` |

### Image, Video, Audio DSP & Remote RPC (`lib/image`, `lib/video`, `lib/audio`, `lib/remote`)

| Folder / File | Description | Command |
| :--- | :--- | :--- |
| [`image/image_demo.scm`](image/image_demo.scm) | Tensor image processing studio (`lib/image.scm`: filters, Canny, Harris, morphology, FFT, SSIM, Qt 6) | `./litorch examples/image/image_demo.scm` |
| [`video/video_camera_demo.scm`](video/video_camera_demo.scm) | Live V4L2/AVFoundation Camera & FFmpeg PyTorch Vision Studio (`lib/video.scm`: Sobel edges, motion detector, thermal map & MP4 recording) | `./litorch examples/video/video_camera_demo.scm` |
| [`audio/audio_demo.scm`](audio/audio_demo.scm) | Audio & speech DSP studio (`lib/audio.scm`: Time-Domain CQT, LPC, Cepstrum, TD-PSOLA, pitch shifting) | `./litorch examples/audio/audio_demo.scm` |
| [`remote/remote_demo.scm`](remote/remote_demo.scm) | `RemoteLiTorch` binary Tensor RPC & 4-worker data-parallel gradients (`lib/remote.scm`) | `./litorch examples/remote/remote_demo.scm` |
| [`remote/remote_session_demo.scm`](remote/remote_session_demo.scm) | Remote GPU neural net training + local interactive Qt 6 cluster monitor (`packages/remote_session`: live loss/acc plots, streamed 2D decision boundary, live LR/WD sliders, SSH/Slurm ready) | `./litorch examples/remote/remote_session_demo.scm` |

### Arcade Games (`examples/games/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`lunar_lander.scm`](games/lunar_lander.scm) | Sprite-based Lunar Lander arcade game with PD Autopilot | `./litorch examples/games/lunar_lander.scm` |
| [`air_taxi.scm`](games/air_taxi.scm) | Sprite-based Air Taxi neon skyline passenger cab game | `./litorch examples/games/air_taxi.scm` |
| [`spacewar.scm`](games/spacewar.scm) | Sprite-based Orbital Spacewar! around Jupiter (1P vs AI / 2P) | `./litorch examples/games/spacewar.scm` |

---

## Part B — Bundled Packages (`examples/<package>/` mirroring `packages/<package>/`)

### Applied Mathematics, PDEs & Symbolic Regression (`nummath/`, `pde/`, `symreg/`)

| Package / File | Description | Command |
| :--- | :--- | :--- |
| [`nummath/nummath_demo.scm`](nummath/nummath_demo.scm) | Applied math & numerical methods showcase (`packages/nummath`: special functions, Tanh-Sinh quadrature, RK45 with event detection, `expm`, CARE/DARE Riccati, 2D spectral Poisson PDE, differentiable Sinkhorn OT) | `./litorch examples/nummath/nummath_demo.scm` |
| [`nummath/optim_demo.scm`](nummath/optim_demo.scm) | Numerical optimization benchmark (`packages/nummath/optim.scm`: Polak-Ribière/Fletcher-Reeves CG, BFGS, L-BFGS, Newton-CG, Nelder-Mead) | `./litorch examples/nummath/optim_demo.scm` |
| [`nummath/optim_gui_demo.scm`](nummath/optim_gui_demo.scm) | Interactive Qt 6 Optimization Trajectory Studio (`packages/nummath/optim.scm` — click landscape to race optimizers live) | `./litorch examples/nummath/optim_gui_demo.scm` |
| [`pde/pde_demo.scm`](pde/pde_demo.scm) | Multi-paradigm PDE solving suite (`packages/pde`: Geometric Multigrid Poisson, 1D Euler Sod shock tube HLL+MUSCL-TVD, 2D pseudo-spectral Navier-Stokes Taylor-Green vortex, 2D Delaunay P1 FEM drumhead eigenmodes, split-step Fourier quantum Schrödinger equation) | `./litorch examples/pde/pde_demo.scm` |
| [`pde/pde_gui_demo.scm`](pde/pde_gui_demo.scm) | Interactive Qt 6 PDE Simulation Studio (`packages/pde`: 7 live PDE paradigms — 2D wave tank, Gray-Scott morphogenesis, Navier-Stokes, Cahn-Hilliard, Sod shock tube, quantum tunneling, FEM drumhead) | `./litorch examples/pde/pde_gui_demo.scm` |
| [`symreg/symreg_demo.scm`](symreg/symreg_demo.scm) | Symbolic regression discovery showcase (`packages/symreg`: SINDy physics & Lorenz ODE discovery, Hybrid GP+Autograd Pareto frontier, differentiable `EQLRegressor` with `packages/plot` visuals) | `./litorch examples/symreg/symreg_demo.scm` |
| [`algorithms/nevergrad_demo.scm`](algorithms/nevergrad_demo.scm) | Zeroth-order optimization benchmark (`packages/nevergrad`: CMA-ES, DiagonalCMA, TwoPointsDE, PSO, SPSA, Powell, GP BayesOpt & `NGOpt` wizard on Ellipsoid, Ackley, 2D contour & mixed HPO with `packages/plot` visuals) | `./litorch examples/algorithms/nevergrad_demo.scm` |
| [`algorithms/graph_demo.scm`](algorithms/graph_demo.scm) | Graph theory & spectral algorithms showcase (`packages/graph`: Karate Club spectral communities & PageRank, CLRS Kruskal MST, Petersen DSATUR coloring with `packages/plot` visuals) | `./litorch examples/algorithms/graph_demo.scm` |
| [`algorithms/rl_demo.scm`](algorithms/rl_demo.scm) | Reinforcement Learning benchmark showcase (`packages/rl`: Bandits regret, CliffWalking Q-Learning/SARSA/Dyna-Q, CartPole-v1 DQN/PPO/A2C, Pendulum-v1 SAC/TD3/DDPG with `packages/plot` learning curves) | `./litorch examples/algorithms/rl_demo.scm` |
| [`algorithms/rl_gui_demo.scm`](algorithms/rl_gui_demo.scm) | Interactive Qt 6 RL Studio: live animated CartPole (PPO & Double Dueling DQN w/ Q-bars), Pendulum (SAC w/ torque arc & auto-alpha), and CliffWalking (Dyna-Q w/ live V(s) heatmap & policy arrows) + live learning curves | `./litorch examples/algorithms/rl_gui_demo.scm` |

### Homoiconic DL Compiler, Symbolic AI, Reasoning, Tracing & Vector Search (`dl_opt/`, `gofai/`, `proof_world_model/`, `trace/`, `faiss/`)

| Package / File | Description | Command |
| :--- | :--- | :--- |
| [`dl_opt/homoiconic_dl_compiler_demo.scm`](dl_opt/homoiconic_dl_compiler_demo.scm) | Homoiconic DL Compiler Suite (`packages/dl_opt`, `shape_verify`, `ad_compile`): algebraic graph optimizer + C++17 fusion, Z3 static shape proofs, and zero-tape OpenMP AD | `./litorch examples/dl_opt/homoiconic_dl_compiler_demo.scm` |
| [`gofai/gofai_demo.scm`](gofai/gofai_demo.scm) | All 6 GOFAI & neuro-symbolic engines (`packages/gofai`: Prolog + proof trees, MYCIN certainty factors, differentiable soft-logic, AC-3/MRV CSP, STRIPS A\* planning, Minsky Frames) | `./litorch examples/gofai/gofai_demo.scm` |
| [`proof_world_model/proof_world_model_demo.scm`](proof_world_model/proof_world_model_demo.scm) | Live Lean 4 tactic kernel + CWM proof trace collection + JEPA Action-Conditioned `ProofWorldModel` & Best-First proof search (`packages/lean`, `packages/proof_world_model`) | `./litorch examples/proof_world_model/proof_world_model_demo.scm` |
| [`trace/cwm_trace_demo.scm`](trace/cwm_trace_demo.scm) | C++ VM execution tracer (`packages/trace`) generating `(state_t, instruction, state_t1, delta)` JSONL Code World Model trajectories | `./litorch examples/trace/cwm_trace_demo.scm` |
| [`faiss/faiss_demo.scm`](faiss/faiss_demo.scm) | Meta FAISS vector search (`packages/faiss`: `Flat`, `IVF`, `SQ8`, `PQ`, `HNSW`), K-Means & PyTorch neural retrieval | `./litorch examples/faiss/faiss_demo.scm` |

### GUI & Scientific Plotting (`gui/`, `plot/`)

| Package / File | Description | Command |
| :--- | :--- | :--- |
| [`gui/qt_widgets_demo.scm`](gui/qt_widgets_demo.scm) | Qt 6 widgets, timed drawings, sliders, text boxes & callbacks showcase (`packages/gui`) | `./litorch examples/gui/qt_widgets_demo.scm` |
| [`gui/gui_tensor_demo.scm`](gui/gui_tensor_demo.scm) | Live animated PyTorch Tensor visualizer in Qt 6 (`packages/gui`) | `./litorch examples/gui/gui_tensor_demo.scm --run` |
| [`plot/plot_gallery_demo.scm`](plot/plot_gallery_demo.scm) | Matplotlib-style 2×3 multi-panel scientific gallery + dark-theme DL training figure (`packages/plot`, PNG/SVG export) | `./litorch examples/plot/plot_gallery_demo.scm` |
| [`plot/plot_interactive_demo.scm`](plot/plot_interactive_demo.scm) | Interactive Qt 6 Plot Studio (`packages/plot`: live theme/colormap/zoom/3D camera inspector & custom `(plt.interact ...)` controls) | `./litorch examples/plot/plot_interactive_demo.scm` |

### 3D Graphics & CAD (`gl3d/`, `opencsg/`, `cgal/`)

| Package / File | Description | Command |
| :--- | :--- | :--- |
| [`gl3d/gl3d_demo.scm`](gl3d/gl3d_demo.scm) | Interactive 3D Studio (`packages/gl3d`: Qt 6 + OpenGL 3.3 Core, live PyTorch wave surface) | `./litorch examples/gl3d/gl3d_demo.scm` |
| [`opencsg/opencsg_demo.scm`](opencsg/opencsg_demo.scm) | Interactive OpenCSG 1.8.2 Parametric 3D CAD Studio (`packages/opencsg`: 4 parametric solids + binary STL export) | `./litorch examples/opencsg/opencsg_demo.scm` |
| [`cgal/cgal_demo.scm`](cgal/cgal_demo.scm) | Interactive CGAL 6.x Exact B-Rep CAD Studio (`packages/cgal`: exact booleans, Minkowski sum, Convex Hull, Cutaway Clip, Remesh/Simplify/Subdivide, STL/OBJ) | `./litorch examples/cgal/cgal_demo.scm` |

### Simulation, Robotics & Game Engines (`mujoco/`, `raylib/`)

| Package / File | Description | Command |
| :--- | :--- | :--- |
| [`mujoco/mujoco_demo.scm`](mujoco/mujoco_demo.scm) | Interactive MuJoCo 3D Robotics & PyTorch DARE-LQR Control Studio (`packages/mujoco`: Cart-Pole / Humanoid) | `./litorch examples/mujoco/mujoco_demo.scm` |
| [`raylib/raylib_demo.scm`](raylib/raylib_demo.scm) | raylib 5.5 3D Tensor terrain, live GPU plasma, GLSL shader & Vision FBO (`packages/raylib`) | `./litorch examples/raylib/raylib_demo.scm` |

### Real-Time Music, Synthesizers & Neural Music (`music/`, `analog_synth/`, `modular/`, `eurorack_gui/`, `neural_synth/`, `jazz_composer/`, `jazz_chords/`)

| Package / File | Description | Command |
| :--- | :--- | :--- |
| [`music/music_synth_demo.scm`](music/music_synth_demo.scm) | Live Audio (PipeWire/ALSA or CoreAudio) & MIDI polyphonic synthesizer (`packages/music`) | `./litorch examples/music/music_synth_demo.scm` |
| [`analog_synth/poly_analog_synth.scm`](analog_synth/poly_analog_synth.scm) | "PolyPutney D" 8-voice Minimoog / EMS VCS3 analog synth (`packages/analog_synth`, Qt 6 + MIDI I/O) | `./litorch examples/analog_synth/poly_analog_synth.scm` |
| [`modular/modular_demo.scm`](modular/modular_demo.scm) | Differentiable Eurorack modular synth & PyTorch inverse-synthesis demo (`packages/modular`) | `./litorch examples/modular/modular_demo.scm` |
| [`modular/modular_matrix_gui.scm`](modular/modular_matrix_gui.scm) | "MatrixRack" VCS3 / Arturia MatrixBrute bipolar pin-matrix GUI for Eurorack synth (`packages/modular`) | `./litorch examples/modular/modular_matrix_gui.scm` |
| [`eurorack_gui/eurorack_studio.scm`](eurorack_gui/eurorack_studio.scm) | Interactive Eurorack Studio: mount/remove/reorder ALL 26 `packages/modular` classes with custom faceplates + dynamic CV/Audio matrix (`packages/eurorack_gui`) | `./litorch examples/eurorack_gui/eurorack_studio.scm` |
| [`neural_synth/neural_synth_demo.scm`](neural_synth/neural_synth_demo.scm) | Differentiable neural audio synthesizer (`packages/neural_synth`: Causal À Trous ConvNet + MIDI) | `./litorch examples/neural_synth/neural_synth_demo.scm` |
| [`jazz_composer/jazz_composer_demo.scm`](jazz_composer/jazz_composer_demo.scm) | End-to-end Bebop/Hardbop jazz composer + neural synth (`packages/jazz_composer`) | `./litorch examples/jazz_composer/jazz_composer_demo.scm` |
| [`jazz_chords/jazz_chords_demo.scm`](jazz_chords/jazz_chords_demo.scm) | Causal Transformer (`JazzChordPredictor`) trained on 2,614 jazz standards with 12-key augmentation & progression generation (`packages/jazz_chords`) | `./litorch examples/jazz_chords/jazz_chords_demo.scm --steps 250` |
