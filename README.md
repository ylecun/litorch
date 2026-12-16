# LiTorch

A C++17 Lisp interpreter and compiler featuring:
- **Scheme-style lexical binding** (`lambda`, closures, `define`, `set!`, `setq`, `let`, named `let`, `let*`, `letrec`, `define-macro`, quasiquote, `try`/`catch`, and proper tail-call optimization)
- **Two-tier Compiler (Bytecode VM + Lush-style C++17 Transpiler)**:
  - **Tier 1 — Automatic Bytecode Compiler & Direct-Threaded Stack VM**: all `lambda`, `define`, and OOP methods automatically compile to bytecode with lexical slot addressing, fused local superinstructions, tail-only named-`let` jump loops, and `(disassemble fn)` inspection (outperforming CPython 3.13 on pure recursion and loops)
  - **Tier 2 — Lush-Style Native C++17 Transpiler (`define-native`)**: compile typed Lisp functions, mutually recursive modules (`define-native-module`), inline C++ blocks (`c-inline`), and zero-copy SIMD PyTorch `tensor` kernels directly via `g++ -O3 -march=native` with content-hashed caching (~65× faster than the VM, ~75× faster than Python)
- **Object / Class system** (`define-class`, `define-method`, single inheritance, constructors, per-instance field defaults, multi-level `super`, implicit `self` field scope with `setq`, callable objects via `call`, and runtime introspection)
- **Online Documentation & Inline Docstrings**: attach docstrings directly in `.scm` files on `define`, `lambda`, `define-macro`, `define-class`, `define-method`, and `define-native`, and inspect them live with `(help symb)`, `(help Class method)`, `(doc symb)`, and `(apropos "keyword")`
- **Simple C/C++ Foreign Function Interface (FFI)**:
  - Dynamic C calls via `dlopen` + `libffi` (`ffi-open`, `ffi-fn`, `ffi-fn-variadic`, raw refcounted pointers, and Scheme-closure C callbacks via `ffi-callback`)
  - Single-header C++ native extension API ([include/litorch_ffi.hpp](include/litorch_ffi.hpp)) with automatic type marshaling including `torch::Tensor`
- **First-class `Tensor` class backed by PyTorch (`libtorch`)** supporting both functional (`tensor-*`, `linalg-*`, `fft-*`, `nn-*`, `optim-*`) and object-oriented message-passing (`(t 'matmul b)`, `(t 'backward!)`, `(send t 'reshape '(3 2))`) styles
- **Qt 6 OOP GUI Toolkit** ([lib/gui.scm](lib/gui.scm) + `build/liblitorch_qt.so`) with an **Emacs-style GNU Readline REPL** (persistent history + Tab completion) and **non-blocking GUI event multiplexing**, so windows stay live and interactive while you keep typing in the REPL
- **Remote Interpreters & Parallel RPC** ([lib/remote.scm](lib/remote.scm)): Lush-style `RemoteLiTorch` and `WorkerPool` over local child processes, SSH, or TCP (`--worker`, `--serve`) with bit-exact binary PyTorch `Tensor` transfer and async RPC
- **DWIM ("Do What I Mean") Code Synthesis** ([lib/dwim.scm](lib/dwim.scm)): `(dwim "...")` and `(define-dwim ...)` call Antigravity (`agy`) at define/compile time to synthesize and cache native-VM-compiled LiTorch Scheme functions from plain English descriptions
- **Reference-count-based garbage collector** with immediate deterministic O(1) destruction for non-cyclic objects (including PyTorch tensors), an iterative free worklist, and a Bacon-Rajan cycle collector for cyclic closures, instances, and circular lists

## Documentation

Complete documentation is available in **[docs/](docs/README.md)**:
- **[3-Minute Teaser & Showcase](docs/teaser.md)** (or run `./litorch examples/core/teaser.scm`)
- **[Extensive 16-Chapter Tutorial (Python → PyTorch → LiTorch)](docs/tutorial.md)**
- [Overview, Building & CLI/REPL Guide](docs/README.md)
- [Language, Online Help & Standard Library Reference](docs/language.md)
- [Python-Style Module & Package System (`lib/pkg.scm` & `lipip`)](docs/packages.md)
- [Object / Class System Guide](docs/oop.md)
- [Bytecode Compiler, Stack VM & Lush-Style C Transpiler](docs/compiler.md)
- [PyTorch Tensor & Deep Learning Reference](docs/tensors.md)
- [`lib/nnlib` Neural Network Module Library](docs/nnlib.md)
- [Numerical Optimization Library — CG, BFGS, L-BFGS, Newton-CG (`lib/optim.scm`)](docs/optim.md)
- [Meta FAISS Vector Similarity Search & Clustering (`lib/faiss.scm`)](docs/faiss.md)
- [Hardware Acceleration Guide (CPU / Intel Arc XPU / OpenVINO NPU)](docs/accelerators.md)
- [C & C++ Foreign Function Interface (FFI) Guide](docs/ffi.md)
- [Qt 6 OOP GUI Toolkit & Live REPL Guide](docs/gui.md)
- [3D Graphics Library — Qt 6 + OpenGL 3.3 Core (`lib/gl3d.scm`)](docs/gl3d.md)
- [OpenCSG Programmatic 3D Solid Modeling (`lib/opencsg.scm`)](docs/opencsg.md)
- [CGAL Exact Computational Geometry & 3D Solid Modeling (`lib/cgal.scm`)](docs/cgal.md)
- [raylib 5.5 Game Engine & PyTorch Tensor Bridge (`lib/raylib.scm`)](docs/raylib.md)
- [MuJoCo Physics & Robotics Interface (`lib/mujoco.scm`)](docs/mujoco.md)
- [Tensor Image Processing Library (`lib/image.scm`)](docs/image.md)
- [V4L2 Live Camera & FFmpeg Video I/O (`lib/video.scm`)](docs/video.md)
- [Audio & Speech DSP Library (`lib/audio.scm`)](docs/audio.md)
- [Linux Music Systems Interface — Real-Time Audio & MIDI (`lib/music.scm`)](docs/music.md)
- [Differentiable Eurorack Modular Synthesizer (`lib/modular.scm`)](docs/modular.md)
- [Remote Interpreters & Parallel RPC (`lib/remote.scm`)](docs/remote.md)
- [Reference-Counted GC & Internals](docs/gc.md)

## Quick Start

```bash
# Build litorch, sample C++ FFI extension, and Qt 6 GUI extension
make -j$(nproc)
# (Override prefix if needed: make -j$(nproc) TORCH_PREFIX=/path/to/prefix)

# Run all 8 test suites (Scheme, OOP, Help, RefCount GC, C/C++ FFI, PyTorch Tensor, Native C++ Transpiler, Qt 6 GUI)
make test

# Launch interactive Emacs-style Readline REPL (try (help) or (help compiler))
./litorch

# Evaluate an expression directly
./litorch -e "(tensor-matmul (tensor '((1.0 2.0) (3.0 4.0))) (tensor-eye 2))"
```

## Examples

Examples are organized by topic under [`examples/`](examples/README.md):

```bash
# Core Language, FFI, Compiler & Distributed RPC (examples/core/)
./litorch examples/core/teaser.scm                       # Live 5-second feature teaser (Tensors, C++17, MLP, L-BFGS, FAISS, HF)
./litorch examples/core/bench_fib.scm                    # VM vs define-native C++ benchmark (see bench_fib.py)
./litorch examples/core/ffi_demo.scm                     # libm/libc qsort callback + C++ Tensor extension
./litorch examples/core/remote_demo.scm                  # RemoteLiTorch binary Tensor RPC & 4-worker gradients

# Neural Networks, EBMs & World Models (examples/neural/)
./litorch examples/neural/mlp_xor.scm                    # 2-layer PyTorch MLP learning XOR
./litorch examples/neural/oop_nn.scm                     # PyTorch nn.Module-style OOP Sequential MLP
./litorch examples/neural/lenet_mnist.scm                # Minimalist LeNet-5 on MNIST (terminal loss & error rates)
./litorch examples/neural/lenet_mnist_gui.scm --run      # LeNet-5 CNN on MNIST with live Qt 6 hyperparameter dashboard
./litorch examples/neural/gpt2_text.scm                  # Mini GPT-2 causal Transformer trained on text
./litorch examples/neural/ebm_demo.scm                   # Energy-Based Models (continuous, JointEmbedding, LatentEBM)
./litorch examples/neural/ctp_jepa_demo.scm              # Causal Temporal JEPA (CTP-JEPA) & Action-Conditioned MPC
./litorch examples/neural/associative_memory_demo.scm    # Differentiable Key-Value Associative Memory (FAISS top-m)
./litorch examples/neural/imagenet_train.scm             # ImageNet-1k ResNet/ConvNeXt/ViT streaming Parquet trainer (XPU/CPU)
./litorch examples/neural/imagenet_retrieval_demo.scm    # ImageNet-1k FAISS visual search & AssociativeMemory metric learning
./litorch examples/neural/camera_convnext_demo.scm       # Real-time V4L2 camera / video classifier with ConvNeXt-Tiny (XPU/CPU)

# Control & Robotics (examples/control/)
./litorch examples/control/mujoco_demo.scm               # MuJoCo 3D Robotics & PyTorch DARE-LQR Control Studio
./litorch examples/control/truck_backer_upper.scm        # Widrow-Nguyen (1989) Truck Backer-Upper (Emulator + BPTT)

# Numerical Optimization & Vector Search (examples/algorithms/)
./litorch examples/algorithms/optim_demo.scm             # Optimization benchmark (CG, BFGS, L-BFGS, Newton-CG)
./litorch examples/algorithms/optim_gui_demo.scm         # Interactive Qt 6 Optimization Trajectory Studio
./litorch examples/algorithms/faiss_demo.scm             # Meta FAISS vector search (Flat, IVF, SQ8, PQ, HNSW) & K-Means

# Graphics, GUI, 3D & Image Processing (examples/graphics/)
./litorch examples/graphics/qt_widgets_demo.scm          # Qt 6 widgets, timed drawings, sliders & callbacks showcase
./litorch examples/graphics/gui_tensor_demo.scm --run    # Live animated PyTorch Tensor visualizer (Qt 6)
./litorch examples/graphics/gl3d_demo.scm                # Interactive 3D Studio (Qt 6 + OpenGL 3.3 Core)
./litorch examples/graphics/opencsg_demo.scm             # Interactive OpenCSG Parametric 3D CAD Studio & STL Exporter
./litorch examples/graphics/cgal_demo.scm                # Interactive CGAL 6.x Exact B-Rep CAD Studio (Minkowski, Hull, Clip, STL/OBJ)
./litorch examples/graphics/raylib_demo.scm              # raylib 5.5 3D Tensor terrain, live GPU plasma & GLSL shader
./litorch examples/graphics/image_demo.scm               # Tensor image processing studio (filters, Canny, Harris, FFT)
./litorch examples/graphics/video_camera_demo.scm        # Live V4L2 Camera & FFmpeg PyTorch Vision Studio (Sobel, Motion, MP4 Rec)

# Audio DSP, Synthesizers & Music (examples/audio/)
./litorch examples/audio/audio_demo.scm                  # Audio & speech DSP studio (CQT, LPC, Cepstrum, TD-PSOLA)
./litorch examples/audio/music_synth_demo.scm            # Live Linux Audio (PipeWire/ALSA) & MIDI polyphonic synth
./litorch examples/audio/poly_analog_synth.scm           # "PolyPutney D" 8-voice Minimoog / EMS VCS3 analog synth
./litorch examples/audio/modular_demo.scm                # Differentiable Eurorack modular synth & inverse synthesis
./litorch examples/audio/modular_matrix_gui.scm          # "MatrixRack" VCS3 / Arturia MatrixBrute Pin Matrix GUI
./litorch examples/audio/eurorack_studio.scm             # Interactive Eurorack Studio (All 26 Module Panels + Dynamic Matrix)
./litorch examples/audio/neural_synth_demo.scm           # Differentiable neural audio synthesizer (DDSP + MIDI)
./litorch examples/audio/jazz_composer_demo.scm          # End-to-end Bebop/Hardbop jazz composer + neural synth

# Arcade Games (examples/games/)
./litorch examples/games/lunar_lander.scm                # Sprite-based Lunar Lander arcade game (with PD Autopilot)
./litorch examples/games/air_taxi.scm                    # Sprite-based Air Taxi neon skyline passenger cab game
./litorch examples/games/spacewar.scm                    # Sprite-based Orbital Spacewar! around Jupiter (1P vs AI / 2P)
```

Or load any GUI example interactively inside `./litorch` without blocking the prompt:
```scheme
litorch> (load "examples/games/lunar_lander.scm")
litorch> (game 'set-autopilot! #t)
```
