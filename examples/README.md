# LiTorch Examples

Run any example from the repository root with `./litorch <path>`.

## Directory Overview

- [`core/`](core/) — Core language, native C++ compiler benchmarks, FFI/extensions, VM tracing, and distributed RPC
- [`neural/`](neural/) — Simple & deep neural networks, CNNs, Transformers, EBMs, JEPA world models, homoiconic DL compiler, and Lean 4 Proof World Models
- [`control/`](control/) — Robotics simulation (MuJoCo) and neural/optimal control
- [`algorithms/`](algorithms/) — Applied mathematics & numerical optimization (`nummath`: ODEs, quadrature, PDEs, Sinkhorn OT, CG/BFGS/L-BFGS/Newton-CG), FAISS vector search, and GOFAI symbolic/neuro-symbolic AI
- [`graphics/`](graphics/) — Qt 6 widgets, 2D tensor visualization, OpenGL 3D, OpenCSG/CGAL CAD, raylib 5.5, image processing, and live camera/video
- [`audio/`](audio/) — Audio & speech DSP, PipeWire/ALSA/CoreAudio MIDI synths, differentiable Eurorack modular, neural synths, and jazz chord/piano-roll models
- [`games/`](games/) — Interactive sprite-based arcade games (using shared sprites in [`assets/`](assets/))

---

## Core Language, FFI, Tracing & Distributed RPC (`examples/core/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`teaser.scm`](core/teaser.scm) | Live 5-second feature showcase (Tensors, `[slice]`, `{infix}`, `define-native`, `define-native-autograd`, MLP, L-BFGS, FAISS, HF) | `./litorch examples/core/teaser.scm` |
| [`bench_fib.scm`](core/bench_fib.scm) | LiTorch VM vs `define-native` C++ compiler benchmark (compare with [`bench_fib.py`](core/bench_fib.py)) | `./litorch examples/core/bench_fib.scm` |
| [`ffi_demo.scm`](core/ffi_demo.scm) | C FFI (`libm`, `libc` `qsort` callback) + C++ Tensor extension ([`cpp_ext_sample.cpp`](core/cpp_ext_sample.cpp)) | `./litorch examples/core/ffi_demo.scm` |
| [`cwm_trace_demo.scm`](core/cwm_trace_demo.scm) | C++ VM execution tracer (`packages/trace`) generating `(state_t, instruction, state_t1, delta)` JSONL Code World Model trajectories | `./litorch examples/core/cwm_trace_demo.scm` |
| [`remote_demo.scm`](core/remote_demo.scm) | `RemoteLiTorch` binary Tensor RPC & 4-worker data-parallel gradients | `./litorch examples/core/remote_demo.scm` |

## Neural Networks, World Models & Homoiconic Compiler (`examples/neural/`)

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
| [`homoiconic_dl_compiler_demo.scm`](neural/homoiconic_dl_compiler_demo.scm) | Homoiconic DL Compiler Suite: algebraic graph optimizer + C++17 fusion (`dl_opt`), Z3 static shape proofs (`shape_verify`), and zero-tape OpenMP AD (`ad_compile`) | `./litorch examples/neural/homoiconic_dl_compiler_demo.scm` |
| [`proof_world_model_demo.scm`](neural/proof_world_model_demo.scm) | Live Lean 4 tactic kernel + CWM proof trace collection + JEPA Action-Conditioned `ProofWorldModel` & Best-First proof search | `./litorch examples/neural/proof_world_model_demo.scm` |
| [`imagenet_train.scm`](neural/imagenet_train.scm) | ImageNet-1k streaming Parquet trainer/evaluator (`ResNet18/50`, `ConvNeXtTiny`, `ViTTiny`, `MobileNetV2`, `VGG11`) on XPU/CPU | `./litorch examples/neural/imagenet_train.scm --smoke-test` |
| [`imagenet_retrieval_demo.scm`](neural/imagenet_retrieval_demo.scm) | ImageNet-1k FAISS visual search + Differentiable `AssociativeMemory` metric learning + contact sheet PNG | `./litorch examples/neural/imagenet_retrieval_demo.scm` |
| [`camera_convnext_demo.scm`](neural/camera_convnext_demo.scm) | Real-time V4L2/AVFoundation camera or FFmpeg video classifier with pre-trained Hugging Face `ConvNeXt-Tiny` on XPU/MPS/CPU + live Top-5 bars | `./litorch examples/neural/camera_convnext_demo.scm /dev/video1 --format MJPG --width 1280 --height 720` |

## Control & Robotics (`examples/control/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`mujoco_demo.scm`](control/mujoco_demo.scm) | Interactive MuJoCo 3D Robotics & PyTorch DARE-LQR Control Studio (Cart-Pole / Humanoid) | `./litorch examples/control/mujoco_demo.scm` |
| [`truck_backer_upper.scm`](control/truck_backer_upper.scm) | Widrow-Nguyen (1989) Truck Backer-Upper (2-stage Neural Emulator + curriculum BPTT + live Qt 6 yard) | `./litorch examples/control/truck_backer_upper.scm` |

## Applied Mathematics & Numerical Optimization (`nummath`, `examples/algorithms/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`nummath_demo.scm`](algorithms/nummath_demo.scm) | Applied math & numerical methods showcase (`packages/nummath`: special functions, Tanh-Sinh quadrature, RK45 with event detection, `expm`, CARE/DARE Riccati, 2D spectral Poisson PDE, differentiable Sinkhorn OT) | `./litorch examples/algorithms/nummath_demo.scm` |
| [`optim_demo.scm`](algorithms/optim_demo.scm) | Numerical optimization benchmark (`packages/nummath/optim.scm`: Polak-Ribière/Fletcher-Reeves CG, BFGS, L-BFGS, Newton-CG, Nelder-Mead) | `./litorch examples/algorithms/optim_demo.scm` |
| [`optim_gui_demo.scm`](algorithms/optim_gui_demo.scm) | Interactive Qt 6 Optimization Trajectory Studio (`packages/nummath/optim.scm` — click landscape to race optimizers live) | `./litorch examples/algorithms/optim_gui_demo.scm` |

## Vector Search & Symbolic AI (`examples/algorithms/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`faiss_demo.scm`](algorithms/faiss_demo.scm) | Meta FAISS vector search (`Flat`, `IVF`, `SQ8`, `PQ`, `HNSW`), K-Means & PyTorch neural retrieval | `./litorch examples/algorithms/faiss_demo.scm` |
| [`gofai_demo.scm`](algorithms/gofai_demo.scm) | All 6 GOFAI & neuro-symbolic engines: Prolog + proof trees, MYCIN certainty factors, differentiable soft-logic, AC-3/MRV CSP, STRIPS A\* planning, and Minsky Frames | `./litorch examples/algorithms/gofai_demo.scm` |

## Graphics, GUI, 3D, CAD & Vision (`examples/graphics/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`qt_widgets_demo.scm`](graphics/qt_widgets_demo.scm) | Qt 6 widgets, timed drawings, sliders, text boxes & callbacks showcase | `./litorch examples/graphics/qt_widgets_demo.scm` |
| [`gui_tensor_demo.scm`](graphics/gui_tensor_demo.scm) | Live animated PyTorch Tensor visualizer (Qt 6) | `./litorch examples/graphics/gui_tensor_demo.scm --run` |
| [`gl3d_demo.scm`](graphics/gl3d_demo.scm) | Interactive 3D Studio (Qt 6 + OpenGL 3.3 Core, live PyTorch wave surface) | `./litorch examples/graphics/gl3d_demo.scm` |
| [`opencsg_demo.scm`](graphics/opencsg_demo.scm) | Interactive OpenCSG 1.8.2 Parametric 3D CAD Studio (4 parametric solids + binary STL export) | `./litorch examples/graphics/opencsg_demo.scm` |
| [`cgal_demo.scm`](graphics/cgal_demo.scm) | Interactive CGAL 6.x Exact B-Rep CAD Studio (Exact booleans, Minkowski sum, Convex Hull, Cutaway Clip, Remesh/Simplify/Subdivide, STL/OBJ) | `./litorch examples/graphics/cgal_demo.scm` |
| [`raylib_demo.scm`](graphics/raylib_demo.scm) | raylib 5.5 3D Tensor terrain, live GPU plasma, GLSL shader & Vision FBO | `./litorch examples/graphics/raylib_demo.scm` |
| [`image_demo.scm`](graphics/image_demo.scm) | Tensor image processing studio (filters, Canny, Harris, morphology, FFT, SSIM, Qt 6) | `./litorch examples/graphics/image_demo.scm` |
| [`video_camera_demo.scm`](graphics/video_camera_demo.scm) | Live V4L2/AVFoundation Camera & FFmpeg PyTorch Vision Studio (real-time Sobel edges, motion detector, thermal map & MP4 recording) | `./litorch examples/graphics/video_camera_demo.scm` |

## Audio DSP, Synthesizers & Music (`examples/audio/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`audio_demo.scm`](audio/audio_demo.scm) | Audio & speech DSP studio (Time-Domain CQT, LPC, Cepstrum, TD-PSOLA, pitch shifting) | `./litorch examples/audio/audio_demo.scm` |
| [`music_synth_demo.scm`](audio/music_synth_demo.scm) | Live Audio (PipeWire/ALSA or CoreAudio) & MIDI polyphonic synthesizer | `./litorch examples/audio/music_synth_demo.scm` |
| [`poly_analog_synth.scm`](audio/poly_analog_synth.scm) | "PolyPutney D" 8-voice Minimoog / EMS VCS3 analog synth (Qt 6 + MIDI I/O) | `./litorch examples/audio/poly_analog_synth.scm` |
| [`modular_demo.scm`](audio/modular_demo.scm) | Differentiable Eurorack modular synth & PyTorch inverse-synthesis demo | `./litorch examples/audio/modular_demo.scm` |
| [`modular_matrix_gui.scm`](audio/modular_matrix_gui.scm) | "MatrixRack" VCS3 / Arturia MatrixBrute bipolar pin-matrix GUI for Eurorack synth | `./litorch examples/audio/modular_matrix_gui.scm` |
| [`eurorack_studio.scm`](audio/eurorack_studio.scm) | Interactive Eurorack Studio: mount/remove/reorder ALL 26 `packages/modular` classes with custom faceplates + dynamic CV/Audio connection matrix | `./litorch examples/audio/eurorack_studio.scm` |
| [`neural_synth_demo.scm`](audio/neural_synth_demo.scm) | Differentiable neural audio synthesizer (Causal À Trous ConvNet + MIDI) | `./litorch examples/audio/neural_synth_demo.scm` |
| [`jazz_composer_demo.scm`](audio/jazz_composer_demo.scm) | End-to-end Bebop/Hardbop jazz composer + neural synth | `./litorch examples/audio/jazz_composer_demo.scm` |
| [`jazz_chords_demo.scm`](audio/jazz_chords_demo.scm) | Causal Transformer (`JazzChordPredictor`) trained on 2,614 jazz standards with 12-key augmentation & autoregressive progression generation | `./litorch examples/audio/jazz_chords_demo.scm --steps 250` |

## Arcade Games (`examples/games/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`lunar_lander.scm`](games/lunar_lander.scm) | Sprite-based Lunar Lander arcade game with PD Autopilot | `./litorch examples/games/lunar_lander.scm` |
| [`air_taxi.scm`](games/air_taxi.scm) | Sprite-based Air Taxi neon skyline passenger cab game | `./litorch examples/games/air_taxi.scm` |
| [`spacewar.scm`](games/spacewar.scm) | Sprite-based Orbital Spacewar! around Jupiter (1P vs AI / 2P) | `./litorch examples/games/spacewar.scm` |
