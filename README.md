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
- [Overview, Building & CLI/REPL Guide](docs/README.md)
- [Language, Online Help & Standard Library Reference](docs/language.md)
- [Object / Class System Guide](docs/oop.md)
- [Bytecode Compiler, Stack VM & Lush-Style C Transpiler](docs/compiler.md)
- [PyTorch Tensor & Deep Learning Reference](docs/tensors.md)
- [`lib/nnlib` Neural Network Module Library](docs/nnlib.md)
- [Hardware Acceleration Guide (CPU / Intel Arc XPU / OpenVINO NPU)](docs/accelerators.md)
- [C & C++ Foreign Function Interface (FFI) Guide](docs/ffi.md)
- [Qt 6 OOP GUI Toolkit & Live REPL Guide](docs/gui.md)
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

```bash
./litorch examples/mlp_xor.scm                  # 2-layer PyTorch MLP learning XOR
./litorch examples/oop_nn.scm                   # PyTorch nn.Module-style OOP Sequential MLP
./litorch examples/lenet_mnist.scm              # Minimalist LeNet-5 on MNIST (terminal loss & error rates)
./litorch examples/gpt2_text.scm                # Mini GPT-2 causal Transformer trained on text
./litorch examples/ebm_demo.scm                 # Energy-Based Models (continuous EBM, JointEmbeddingEBM, LatentEBM)
./litorch examples/remote_demo.scm              # RemoteLiTorch binary Tensor RPC & 4-worker data-parallel gradients
./litorch examples/ffi_demo.scm                 # libm/libc qsort callback + C++ Tensor extension
./litorch examples/bench_fib.scm                # Benchmark: LiTorch VM vs define-native C++ (compare with bench_fib.py)
./litorch examples/gui_tensor_demo.scm --run    # Live animated PyTorch Tensor visualizer (Qt 6)
./litorch examples/lenet_mnist_gui.scm --run    # LeNet-5 CNN on MNIST with live Qt 6 hyperparameter dashboard
./litorch examples/lunar_lander.scm --run       # Playable Lunar Lander arcade game (with Autopilot)
```

Or load any GUI example interactively inside `./litorch` without blocking the prompt:
```scheme
litorch> (load "examples/lunar_lander.scm")
litorch> (game 'set-autopilot! #t)
```
