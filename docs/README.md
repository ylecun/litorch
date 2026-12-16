# LiTorch Documentation

**LiTorch** is a C++17 Lisp interpreter and compiler combining Scheme-style lexical scoping, an object/class system, a **two-tier compiler** (an automatic bytecode compiler + direct-threaded stack VM, and a Lush-style C++17 transpiler `define-native`), a simple C/C++ Foreign Function Interface (FFI), a first-class PyTorch (`libtorch`) `Tensor` backend, an interactive Qt 6 GUI toolkit, built-in online documentation (`help`/`doc`/`apropos`), and a deterministic reference-counting garbage collector.

## Start Here

- **[3-Minute Teaser & Showcase](teaser.md)** — Quick tour of LiTorch's superpowers (or run `./litorch examples/core/teaser.scm`).
- **[Extensive 16-Chapter Tutorial (Python → PyTorch → LiTorch)](tutorial.md)** — Part I: LiTorch for Python programmers; Part II: LiTorch for PyTorch users (tensors, autograd, `lib/nnlib`, Hugging Face checkpoints, `define-native`/`c-inline`, and homoiconic/live-debugging superpowers); Part III: EBMs, CTP-JEPA, FAISS Associative Memory, GUIs, 3D, and modular audio.

## Manual Chapters

1. **[Language & Standard Library Reference](language.md)** — Syntax, reader, data types, Scheme lexical binding, all special forms, macros, online documentation (`help`, `doc`, `apropos`, `.scm` docstrings), tail-call optimization, and standard builtins/prelude.
2. **[Python-Style Module & Package System (`lib/pkg.scm` & `lipip`)](packages.md)** — Isolated module namespaces (`(import "nnlib" as 'nn)`, `nn.linear`, `from-import`, `export`, `module-dir`, `reload-module!`) and `pip`-like package manager (`install-package`, `uninstall-package`, `./lipip`).
3. **[Object / Class System](oop.md)** — `define-class`, `define-method`, inheritance, constructors, `super`, direct field scope & `setq`, callable objects, and introspection.
3. **[Bytecode Compiler, Stack VM & Lush-Style C Transpiler](compiler.md)** — Automatic bytecode compilation, direct-threaded VM, `disassemble`, `define-native`, `define-native-module`, `c-inline`, zero-copy SIMD PyTorch tensor kernels, `c-source`, caching, and benchmarks.
4. **[PyTorch Tensor & Deep Learning Reference](tensors.md)** — Tensor creation, OOP method dispatch, indexing, shape ops, math, linear algebra, FFT, `nn` functional layers/losses, autograd, optimizers, and serialization.
5. **[`lib/nnlib` Neural Network Module Library](nnlib.md)** — Standard composable OOP deep learning modules (`Module`, `Sequential`, `ModuleList`, `Residual`, `Linear`, `Conv1d`/`Conv2D`/`Conv3D`, `LayerNorm`, `RMSNorm`, `BatchNorm`, `GroupNorm`, `MultiHeadAttention`, `CausalSelfAttention`, `MLP`, `SwiGLUMLP`, `TransformerBlock`, `CharTokenizer`/`WordTokenizer`, `LeNet5`, `ResBlock2d`, `GPT`/`GPT2`, `CosineLRScheduler`).
6. **[Hardware Acceleration Guide (CPU / Intel Arc XPU / OpenVINO NPU)](accelerators.md)** — `torch-config`, `oneDNN`/`MKL` verification, switchable Intel Arc GPU (`USE_XPU=1`) builds, and the optional OpenVINO C++ extension (`make openvino`) for NPU/GPU/CPU inference.
7. **[C & C++ Foreign Function Interface (FFI)](ffi.md)** — Dynamic `dlopen`/`libffi` calls, variadic C functions, raw memory, Lisp-to-C callbacks, zero-copy tensor pointers, native C++ extensions (`include/litorch_ffi.hpp`), and `define-native` overview.
8. **[Qt 6 OOP GUI Toolkit & Live REPL](gui.md)** — Non-blocking REPL + GUI event multiplexing, widget/layout classes, 2D vector & PyTorch `Tensor` `Canvas`, `Image`/`Sprite`, `PlotCanvas`, `Timer`, keyboard/mouse input, and game/visualizer examples.
9. **[3D Graphics Library — Qt 6 + OpenGL 3.3 Core (`lib/gl3d.scm`)](gl3d.md)** — Hardware-accelerated `Scene3D` widget (`QOpenGLWidget`) with mouse Orbit/Pan/Zoom, Blinn-Phong & custom GLSL 3.30 shaders, vectorized procedural meshes, live PyTorch tensor heightfields, Wavefront `.obj` loading, `mat4-*` transforms, and `->tensor`/`save!` capture.
10. **[OpenCSG Programmatic 3D Solid Modeling (`lib/opencsg.scm`)](opencsg.md)** — Native C++17 OpenCSG 1.8.2 + Qt 6 CAD engine with OpenSCAD-style primitives, linear/rotational extrusions, polar/linear arrays, arbitrarily nested DNF booleans (`csg-union`/`csg-difference`/`csg-intersection`), interactive `CSGViewer`, vectorized PyTorch CSG ray-casting, and watertight Surface-Nets binary STL export.
11. **[CGAL Exact Computational Geometry & 3D Solid Modeling (`lib/cgal.scm`)](cgal.md)** — Native C++17 CGAL 6.x exact B-Rep geometry kernel (`CGALMesh`, `PMP` corefinement + `Nef_polyhedron_3` booleans, 3D convex hull, exact 3D Minkowski sum, plane clipping, isotropic remeshing, simplification, smoothing, subdivision, hole filling, exact volume/centroid/inertia, AABB-tree SDF/raycast into PyTorch tensors, 2D polygon offsetting, STL/OBJ/OFF/PLY I/O, and `csg->cgal` bridge).
12. **[MuJoCo Physics & Robotics Interface (`lib/mujoco.scm`)](mujoco.md)** — Native C++17 Google DeepMind MuJoCo interface (`MjModel`, `MjSim`, `MjViewer`) with PyTorch Tensor state/controls/Jacobians/mass matrix/contacts, finite-difference LQR linearization (`transition-fd`), deterministic snapshots, and Qt 6 + OpenGL 3D visualization.
13. **[Tensor Image Processing Library (`lib/image.scm`)](image.md)** — PyTorch-tensor-backed image I/O, color spaces, tone/histograms/Otsu/equalization, differentiable warping (`rotate`, `affine`, `warp-perspective`), convolution, bilateral/median denoising, Sobel/Canny/Harris, morphology, 2D FFT filtering, and SSIM/PSNR metrics.
14. **[V4L2 Live Camera & FFmpeg Video I/O (`lib/video.scm`)](video.md)** — Low-latency Linux V4L2 camera capture (`Camera`, NV12/YUYV/UYVY/MJPG/RGB24, hardware controls) and native FFmpeg video file/stream decoding & encoding (`VideoReader`, `VideoWriter`) directly to/from PyTorch Tensors (`[H, W, 3]` / `[T, 3, H, W]`).
12. **[Audio & Speech DSP Library (`lib/audio.scm`)](audio.md)** — Binary WAV I/O, FIR/IIR/RBJ biquads, STFT/ISTFT, Mel/MFCC, Time-Domain Constant-Q Transform (`nn-conv1d`), Real/Power/Complex Cepstrum, Levinson-Durbin LPC & formants, YIN pitch tracking, TD-PSOLA, Phase Vocoder, pitch shifting, and effects.
13. **[Linux Music Systems Interface (`lib/music.scm`)](music.md)** — Low-latency PipeWire/ALSA PCM audio streaming (`AudioOut`/`AudioIn`), ALSA Sequencer MIDI (`MidiPort`/`MidiOut`/`MidiIn`, patchable in `qpwgraph`/`aconnect`), music theory helpers, and real-time `PolySynth`.
14. **[Differentiable Eurorack Modular Synthesizer (`lib/modular.scm`)](modular.md)** — Composable, end-to-end differentiable Eurorack `Rack` patchbay & 24 audio/CV modules (`VCO`, `SuperSaw`, `NoiseGen`, `KarplusStrong`, `RingMod`, `Wavefolder`, `SVF`, `LadderFilter`, `ADSR`, `SlewLimiter`, `Quantizer`, `SampleAndHold`, `Clock`, `StepSequencer`, `MidiToCV`, `DelayFX`, `ChorusFX`, `ReverbFX`) powered by custom C++17 `define-native-autograd` BPTT kernels.
15. **[Neural Music Systems (`lib/neural_synth.scm` & `lib/jazz_composer.scm`)](neural_music.md)** — Causal À Trous ConvNet Neural Synthesizer (pitch/phase sin-cos waves, timbre embeddings, breath/expression, power-of-two onset PE) + Bebop/Hardbop Piano-Roll Jazz Composer (`JazzPianoRollPredictor`) with Meta Hybrid Demucs + CQT/YIN & MIDI extractor (`scripts/extract_jazz_pianoroll.py`).
16. **[Remote Interpreters & Parallel RPC (`lib/remote.scm`)](remote.md)** — Lush-style `RemoteLiTorch` and `WorkerPool` over local pipes, SSH, and TCP (`--worker`, `--serve`) with bit-exact binary PyTorch `Tensor` serialization and async RPC.
17. **[Reference-Counted Garbage Collector & Internals](gc.md)** — Tagged `Val` layout, immediate O(1) reclamation, iterative free worklist, Bacon-Rajan cycle collection, profiling, and C++ architecture.

---

## Building LiTorch

### Prerequisites
- C++17 compiler (`g++` or `clang++`)
- `libtorch` (PyTorch C++ distribution, C++11 ABI)
- `libffi` (`ffi.h`, `libffi.so`)
- GNU `readline` (`readline/readline.h`, `libreadline.so`)
- Qt 6 (`Qt6Core`, `Qt6Gui`, `Qt6Widgets`) for the optional `build/liblitorch_qt.so` GUI extension

### Make Targets

```bash
# Build litorch, sample C++ FFI extension, and Qt 6 GUI extension
make -j$(nproc)

# Override prefix if libtorch/libffi/readline/Qt6 live elsewhere
make -j$(nproc) TORCH_PREFIX=/path/to/prefix

# Build only the sample C++ FFI extension or Qt 6 GUI extension
make ext
make gui

# Build optional OpenVINO extension (for Intel NPU / Arc GPU / CPU inference)
make openvino

# Build with switchable Intel Arc GPU (XPU) or force CPU-only
make -j$(nproc) USE_XPU=1
make -j$(nproc) USE_XPU=0

# Run all automated test suites (8 core suites + optional OpenVINO suite if built)
make test

# Clean build artifacts
make clean
```

A portable `CMakeLists.txt` is also provided for CMake-based builds.

---

## Command-Line Interface & Interactive REPL

```text
Usage: ./litorch [options] [file.scm [args...]]
Options:
  -e <expr>       Evaluate Scheme expression(s) and exit
  --no-prelude    Skip loading lib/prelude.scm
  -h, --help      Show help message
```

### Passing Arguments to Scripts
Arguments after `file.scm` are bound to the global list `*args*` as strings:
```bash
./litorch examples/games/lunar_lander.scm --run
```

### Interactive Emacs-Style REPL
Running `./litorch` on a TTY launches an interactive multiline REPL backed by **GNU Readline**:
- **Emacs editing**: `C-a` / `C-e` (start/end of line), `M-b` / `M-f` (word left/right), `C-k` / `C-y` (kill/yank), `C-r` (reverse history search), `Up`/`Down` history navigation.
- **Persistent history**: saved automatically to `~/.litorch_history`.
- **Tab completion**: completes all special forms and every symbol currently defined in the global environment (including dynamically loaded FFI/GUI functions and user `define`s).
- **Multiline balancing**: automatically continues with `.......> ` until all `(...)`, `[...]`, strings, and `#| ... |#` comments are closed.
- **REPL meta-commands & Interactive Debugger**:
  - `:help` or `:h` or `(help)` — open online help
  - `:p <obj>` / `(pretty obj)` — pretty-print any object (shows indented source code & metadata for functions, macros, classes; fields for instances; stats & values for tensors)
  - **Extensible Lisp `:cmd` macros**: any `:`-prefixed macro or procedure defined in Lisp (e.g. `(define-macro (:time expr) ...)`) can be invoked at `litorch>` or `break[N]>` without outer parentheses (`:time (fibo 30)`)
  - `(help symb)` / `(help Class method)` / `(apropos "keyword")` — inspect inline docs from `.scm` files and built-ins
  - `(break [msg ...])` or **`Ctrl-C`** during execution — pause execution and enter an interactive `break[N]>` REPL inside the exact current lexical context (with `:locals`, `:bt`, `:up`/`:down`/`:frame`, live `set!`/`setq` write-back, `:c`/`(continue [val])`, and `:abort`)
  - `:gc` — print current `(gc-stats)`
  - `:quit` or `:q` or `Ctrl-D` — exit cleanly
- **Loading files at runtime**:
  ```scheme
  litorch> (load "examples/neural/mlp_xor.scm")
  ```
- **Live GUI multiplexing**: when `lib/gui.scm` is loaded, Readline polls `stdin` while pumping Qt 6 events every 10 ms—so GUI windows remain fully interactive while you continue typing in the REPL.

### Running Inside Emacs
To use LiTorch as an inferior Scheme process in Emacs (`M-x run-scheme`):
```elisp
(setq scheme-program-name "/home/yann/Projects/litorch/litorch")
```

---

## Repository Layout

| Path | Description |
|---|---|
| `src/gc.{hpp,cpp}` | Intrusive reference-counting GC + Bacon-Rajan cycle collector |
| `src/value.{hpp,cpp}` | Tagged `Val` and all `HeapObject` subclasses (`Cons`, `Env`, `Closure`, `Proto`, `VmClosure`, `Box`, `Class`, `Instance`, `Super`, etc.) |
| `src/reader.{hpp,cpp}` | S-expression lexer/parser and REPL parenthesis balancer |
| `src/eval.{hpp,cpp}` | Scheme lexical evaluator with trampoline TCO, macros, OOP dispatch, online `(help)`/`(doc)`, and REPL event hook |
| `src/vm.{hpp,cpp}` | Bytecode compiler, direct-threaded stack VM, fused local superinstructions, named-`let` jump loops, and `disassemble` |
| `src/builtins.{hpp,cpp}` | Core Scheme primitives, OOP builtins, GC introspection, `set-doc!`/`apropos`, `disassemble`, and OS/hash helpers |
| `src/ffi.{hpp,cpp}` | Dynamic C FFI (`dlopen`/`libffi`, callbacks) and C++ extension loader |
| `src/tensor.{hpp,cpp}` | `TensorObj`, `OptimizerObj`, and full `libtorch` backend interface |
| `src/remote.{hpp,cpp}` | Binary RPC wire protocol, local/SSH/TCP transports, `--worker` & `--serve` modes |
| `src/gui_qt.cpp` | Qt 6 C++ GUI extension (`build/liblitorch_qt.so`) |
| `src/gl3d_qt.cpp` | Qt 6 OpenGL 3.3 Core 3D rendering extension (`build/liblitorch_gl3d.so`) |
| `src/openvino_ext.cpp` | Optional OpenVINO C++17 inference extension (`build/liblitorch_ov.so`) for NPU/GPU/CPU |
| `src/main.cpp` | CLI driver (`--worker`, `--serve`), and GNU Readline interactive REPL |
| `include/litorch_ffi_core.hpp` | Lightweight zero-torch C++ FFI header used by pure-C++ `define-native` modules |
| `include/litorch_ffi.hpp` | Full single-header C++ FFI (including `torch::Tensor`) for native `.so` extensions |
| `lib/prelude.scm` | Standard Scheme prelude (`load` search path, `libload`/`import`, `cadr`, `iota`, `zip`, `no-grad`, assertions) |
| `lib/docs.scm` | Built-in online documentation registry powering `(help)` and `(apropos)` |
| `lib/compiler.scm` | Lush-style C++17 transpiler (`define-native`, `define-native-module`, `c-inline`, `c-source`) |
| `lib/dwim.scm` | Antigravity-powered `dwim` / `define-dwim` natural-language code synthesis with disk cache |
| `lib/pretty.scm` | Universal pretty-printer (`pretty`, `pprint`, `pretty-string`, `pretty-code`, `:p`) |
| `lib/infix.scm` | Infix math & PyTorch macro (`infix`, `infix-expand`, `{...}` curly-brace reader sugar) |
| `lib/gui.scm` | Scheme OOP GUI class library (`Window`, `VBox`, `Canvas`, `Image`/`Sprite`, `PlotCanvas`, `Timer`, ...) |
| `lib/gl3d.scm` | Hardware-accelerated Qt 6 + OpenGL 3.3 Core 3D library (`Scene3D`, procedural meshes, `mesh-surface`, `.obj`, `mat4-*`) |
| `lib/image.scm` | Comprehensive PyTorch-tensor image processing library (color, filters, edges, warping, morphology, FFT, SSIM) |
| `lib/audio.scm` | Audio & speech DSP library (WAV I/O, FIR/IIR/biquads, STFT, Time-Domain CQT, Cepstrum, LPC, YIN, TD-PSOLA, pitch shift) |
| `lib/music.scm` | Linux real-time audio & MIDI interface (`AudioOut`, `AudioIn`, `MidiPort`/`MidiOut`/`MidiIn`, `PolySynth`, scales/chords) |
| `lib/remote.scm` | Lush-style remote interpreter & parallel worker pool (`RemoteLiTorch`, `WorkerPool`) |
| `lib/nnlib/` | Standard deep learning module library (`Module`, `Sequential`, `Conv1d/2D/3D`, `TransformerBlock`, `GPT`, `LeNet5`, ...) |
| `lib/openvino.scm` | Optional Scheme OOP wrapper (`OVModel`, `ov-info`, `ov-best-device`) for OpenVINO NPU/GPU/CPU |
| `scripts/setup_intel_accel.sh` | Optional helper script to install/build PyTorch XPU and OpenVINO C++ SDK |
| `examples/` | Categorized demos: `core/`, `neural/`, `control/`, `algorithms/`, `graphics/`, `audio/`, `games/`, and shared sprite `assets/` (see [`examples/README.md`](../examples/README.md)) |
| `tests/` | `test_scheme.scm`, `test_oop.scm`, `test_help.scm`, `test_gc.scm`, `test_ffi.scm`, `test_tensor.scm`, `test_infix.scm`, `test_nnlib.scm`, `test_ebm.scm`, `test_native.scm`, `test_break.scm`, `test_dwim.scm`, `test_pretty.scm`, `test_remote.scm`, `test_gui.scm`, `test_image.scm`, `test_audio.scm`, `test_openvino.scm` |
