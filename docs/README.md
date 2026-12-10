# LiTorch Documentation

**LiTorch** is a C++17 Lisp interpreter and compiler combining Scheme-style lexical scoping, an object/class system, a **two-tier compiler** (an automatic bytecode compiler + direct-threaded stack VM, and a Lush-style C++17 transpiler `define-native`), a simple C/C++ Foreign Function Interface (FFI), a first-class PyTorch (`libtorch`) `Tensor` backend, an interactive Qt 6 GUI toolkit, built-in online documentation (`help`/`doc`/`apropos`), and a deterministic reference-counting garbage collector.

## Manual Chapters

1. **[Language & Standard Library Reference](language.md)** — Syntax, reader, data types, Scheme lexical binding, all special forms, macros, online documentation (`help`, `doc`, `apropos`, `.scm` docstrings), tail-call optimization, and standard builtins/prelude.
2. **[Object / Class System](oop.md)** — `define-class`, `define-method`, inheritance, constructors, `super`, direct field scope & `setq`, callable objects, and introspection.
3. **[Bytecode Compiler, Stack VM & Lush-Style C Transpiler](compiler.md)** — Automatic bytecode compilation, direct-threaded VM, `disassemble`, `define-native`, `define-native-module`, `c-inline`, zero-copy SIMD PyTorch tensor kernels, `c-source`, caching, and benchmarks.
4. **[PyTorch Tensor & Deep Learning Reference](tensors.md)** — Tensor creation, OOP method dispatch, indexing, shape ops, math, linear algebra, FFT, `nn` functional layers/losses, autograd, optimizers, and serialization.
5. **[`lib/nnlib` Neural Network Module Library](nnlib.md)** — Standard composable OOP deep learning modules (`Module`, `Sequential`, `ModuleList`, `Residual`, `Linear`, `Conv1d`/`Conv2D`/`Conv3D`, `LayerNorm`, `RMSNorm`, `BatchNorm`, `GroupNorm`, `MultiHeadAttention`, `CausalSelfAttention`, `MLP`, `SwiGLUMLP`, `TransformerBlock`, `CharTokenizer`/`WordTokenizer`, `LeNet5`, `ResBlock2d`, `GPT`/`GPT2`, `CosineLRScheduler`).
6. **[Hardware Acceleration Guide (CPU / Intel Arc XPU / OpenVINO NPU)](accelerators.md)** — `torch-config`, `oneDNN`/`MKL` verification, switchable Intel Arc GPU (`USE_XPU=1`) builds, and the optional OpenVINO C++ extension (`make openvino`) for NPU/GPU/CPU inference.
7. **[C & C++ Foreign Function Interface (FFI)](ffi.md)** — Dynamic `dlopen`/`libffi` calls, variadic C functions, raw memory, Lisp-to-C callbacks, zero-copy tensor pointers, native C++ extensions (`include/litorch_ffi.hpp`), and `define-native` overview.
8. **[Qt 6 OOP GUI Toolkit & Live REPL](gui.md)** — Non-blocking REPL + GUI event multiplexing, widget/layout classes, 2D vector & PyTorch `Tensor` `Canvas`, `PlotCanvas`, `Timer`, keyboard/mouse input, and game/visualizer examples.
9. **[Remote Interpreters & Parallel RPC (`lib/remote.scm`)](remote.md)** — Lush-style `RemoteLiTorch` and `WorkerPool` over local pipes, SSH, and TCP (`--worker`, `--serve`) with bit-exact binary PyTorch `Tensor` serialization and async RPC.
10. **[Reference-Counted Garbage Collector & Internals](gc.md)** — Tagged `Val` layout, immediate O(1) reclamation, iterative free worklist, Bacon-Rajan cycle collection, profiling, and C++ architecture.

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
./litorch examples/lunar_lander.scm --run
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
  litorch> (load "examples/mlp_xor.scm")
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
| `src/openvino_ext.cpp` | Optional OpenVINO C++17 inference extension (`build/liblitorch_ov.so`) for NPU/GPU/CPU |
| `src/main.cpp` | CLI driver (`--worker`, `--serve`), and GNU Readline interactive REPL |
| `include/litorch_ffi_core.hpp` | Lightweight zero-torch C++ FFI header used by pure-C++ `define-native` modules |
| `include/litorch_ffi.hpp` | Full single-header C++ FFI (including `torch::Tensor`) for native `.so` extensions |
| `lib/prelude.scm` | Standard Scheme prelude (`load` search path, `libload`/`import`, `cadr`, `iota`, `zip`, `no-grad`, assertions) |
| `lib/docs.scm` | Built-in online documentation registry powering `(help)` and `(apropos)` |
| `lib/compiler.scm` | Lush-style C++17 transpiler (`define-native`, `define-native-module`, `c-inline`, `c-source`) |
| `lib/dwim.scm` | Antigravity-powered `dwim` / `define-dwim` natural-language code synthesis with disk cache |
| `lib/pretty.scm` | Universal pretty-printer (`pretty`, `pprint`, `pretty-string`, `pretty-code`, `:p`) |
| `lib/gui.scm` | Scheme OOP GUI class library (`Window`, `VBox`, `Canvas`, `PlotCanvas`, `Timer`, ...) |
| `lib/remote.scm` | Lush-style remote interpreter & parallel worker pool (`RemoteLiTorch`, `WorkerPool`) |
| `lib/nnlib/` | Standard deep learning module library (`Module`, `Sequential`, `Conv1d/2D/3D`, `TransformerBlock`, `GPT`, `LeNet5`, ...) |
| `lib/openvino.scm` | Optional Scheme OOP wrapper (`OVModel`, `ov-info`, `ov-best-device`) for OpenVINO NPU/GPU/CPU |
| `scripts/setup_intel_accel.sh` | Optional helper script to install/build PyTorch XPU and OpenVINO C++ SDK |
| `examples/` | `mlp_xor.scm`, `oop_nn.scm`, `lenet_mnist.scm`, `lenet_mnist_gui.scm`, `gpt2_text.scm`, `ebm_demo.scm`, `remote_demo.scm`, `ffi_demo.scm`, `cpp_ext_sample.cpp`, `gui_tensor_demo.scm`, `lunar_lander.scm`, `bench_fib.scm`, `bench_fib.py` |
| `tests/` | `test_scheme.scm`, `test_oop.scm`, `test_help.scm`, `test_gc.scm`, `test_ffi.scm`, `test_tensor.scm`, `test_nnlib.scm`, `test_ebm.scm`, `test_native.scm`, `test_gui.scm`, `test_remote.scm`, `test_openvino.scm` |
