# LiTorch: A 3-Minute Teaser for Python & PyTorch Developers

> *New to Lisp/Scheme or automatic differentiation? Start with the **[Friendly Guided Tour](teaser_general.md)** first.*

**Love PyTorch's tensor engine, but tired of hitting Python's ceiling?**

Every PyTorch researcher eventually runs into the same walls: slow Python loops and the GIL, `pybind11`/`CMake` boilerplate just to write one fast custom kernel, opaque `torch.compile` graph breaks, GUIs that freeze your REPL, and `Ctrl-C` killing a 20-minute training run instead of letting you inspect and fix it live.

**LiTorch** eliminates those walls while keeping the full power of **PyTorch (`libtorch`)** underneath. Inspired by [Lush](https://lush.sourceforge.net/) (*Lisp Universal Shell*), it pairs a fast bytecode-compiled Scheme & OOP runtime with an on-the-fly **C++17 compiler**, **homoiconic metaprogramming**, **deterministic O(1) memory management**, and a **non-blocking live REPL & IDE**—running natively on CPU, **Intel Arc XPU**, **NVIDIA CUDA**, **Apple Silicon MPS**, and **OpenVINO NPU**.

Run the live 5-second tour right now:

```bash
./litorch examples/core/teaser.scm
```

---

## At a Glance: Python + PyTorch vs. LiTorch

| What You Care About | Python + PyTorch | LiTorch |
|---|---|---|
| **Tensor & Autograd Engine** | `libtorch` (CPU / CUDA / XPU / MPS) | **Same `libtorch`**, zero Python wrapper overhead, deterministic O(1) tensor deallocation |
| **Syntax & Ergonomics** | `x[1:4, ::-1]`, `W @ x + b`, `import nnlib as nn` | **All of it built in**: `(M [1:4, ::-1])`, `{W @ x + b}`, `(import "nnlib" as 'nn)`, `nn.Linear`, `x.shape` |
| **Custom C++17 / Autograd Kernels** | Separate `.cpp` + `setup.py` + `pybind11` + build step | **Inline in the same `.scm` file**: `define-native`, `c-inline`, `define-native-autograd` (`g++/clang++ -O3 -march=native`, content-hashed cache) |
| **Loops, Data & CPU Speed** | Slow CPython loops + GIL | Bytecode VM (faster than CPython) + ~65–75× C++17 native tier + zero-GIL C++17 `PrefetchDataLoader` |
| **Compiler Passes & Shape Checks** | Brittle `ast` / `torch.fx` tracing & graph breaks | **Homoiconic (code = lists)**: algebraic fusion (`dl_opt`), **Z3 static shape proofs** (`shape_verify`), zero-tape source-to-source AD (`ad_compile`) |
| **Live GUIs & Hot-Patching** | `plt.show()` blocks the REPL; restart to reload classes | **Non-blocking REPL + Qt 6 IDE**: GUIs, 3D scenes, MuJoCo, and audio stay live; redefine methods on running instances |
| **Debugging Mid-Run** | `Ctrl-C` aborts with `KeyboardInterrupt`; limited `pdb` | **`Ctrl-C` / `(break)` pauses in place** with the full REPL in that lexical frame—mutate locals, plot tensors, hot-patch, `:c` to resume |
| **Interoperability** | Existing PyTorch models & Hugging Face weights | **100% local bidirectional `torch->litorch` / `litorch->torch` translators** + native C++17 Hugging Face `.safetensors` loader |

---

## 1. Familiar PyTorch Ergonomics — Zero Friction

You don't have to give up readable math, NumPy slicing, or Python-style module namespaces to get Lisp's superpowers:

```scheme
(import "nnlib" as 'nn)

(define W (tensor '((1.0 -2.0) (0.5 3.0)) 'requires-grad #t))
(define x (tensor '((2.0) (-1.0))))
(define b (tensor '((0.5) (-0.5))))

;; Curly-brace {infix} expands at compile time to pure PyTorch ops:
(define y    {W @ x + b})
(define loss {(y ** 2).sum()})
(loss.backward!)

(println "y =" y "  dL/dW =" W.grad)

;; Full PyTorch / NumPy bracket slicing:
(define M ((tensor-arange 24) 'reshape '(6 4)))
(M [1:4, 1:3])      ; 3x2 submatrix
(M [::-1, -1])      ; last column, reversed

;; PyTorch-style OOP modules & one-line Hugging Face .safetensors checkpoints:
(define net (nn.Sequential (nn.Linear 4 16) (nn.GELU) (nn.Linear 16 2)))
(define convnext (nn.hf-load-pretrained 'convnext-tiny 'device (torch-default-device)))
```

Already have PyTorch code? Translate it locally (offline, no LLM needed) in either direction—or evaluate a PyTorch snippet directly in the REPL:

```scheme
(import "translate")
(println (torch->litorch "class Net(nn.Module):\n  def __init__(self): super().__init__(); self.fc = nn.Linear(8, 2)\n  def forward(self, x): return F.relu(self.fc(x))"))
```

---

## 2. Escape the Two-Language Problem: VM + Inline C++17 Autograd

In Python, prototyping happens in one language and performance kernels happen in another. In LiTorch, **both live in the same file**:

- **Tier 1 (Automatic Bytecode VM)**: Every `lambda`, `define`, and method compiles automatically to a direct-threaded stack VM (already faster than CPython 3.13 on pure loops & recursion), backed by a **deterministic O(1) reference-counted GC** (tensors release VRAM/RAM the instant they go out of scope).
- **Tier 2 (Lush-Style Native C++17)**: Tag a function with `define-native` or `define-native-autograd` (or drop raw ATen C++ inside `(c-inline "...")`). LiTorch transpiles it to C++17, compiles with `-O3 -march=native` (+ OpenMP), and caches the `.so` by content hash:

```scheme
;; Compiled once via g++/clang++ -O3 -march=native (~75x faster than Python):
(define-native (fib-native (n int64) -> int64)
  (if (<= n 1) n (+ (fib-native (- n 1)) (fib-native (- n 2)))))

;; Custom differentiable PyTorch torch::autograd::Function — zero setup.py / pybind11!
(define-native-autograd (fast-cube (x tensor) -> tensor)
  "Compute y = x^3 with a fused C++17 forward and backward pass."
  (forward
    (let* ((xc  (tensor-contiguous x))
           (n   (tensor-numel xc))
           (out (tensor-empty-like xc))
           (px  (tensor-data-f32 xc))
           (po  (tensor-data-f32 out)))
      (for (i 0 n)
        (let ((v (aref px i)))
          (aset! po i (* v (* v v)))))
      out))
  (backward (grad-out)
    (let* ((xc  (tensor-contiguous x))
           (gc  (tensor-contiguous grad-out))
           (n   (tensor-numel xc))
           (gx  (tensor-empty-like xc))
           (px  (tensor-data-f32 xc))
           (pg  (tensor-data-f32 gc))
           (po  (tensor-data-f32 gx)))
      (for (i 0 n)
        (let ((v (aref px i)))
          (aset! po i (* (aref pg i) (* (float32 3.0) (* v v))))))
      gx)))
```

---

## 3. Homoiconicity (Code = Data): Macros & a Self-Hosted DL Compiler

In Python, code is text; building a compiler pass means fighting `ast`, bytecode hooks, or `torch.compile` graph breaks. In LiTorch, **code is ordinary S-expression lists**, so compile-time macros and compiler passes are first-class user libraries.

LiTorch's own `{infix}` math, `[slice]` syntax, algebraic `match`, and `dwim` are all written as Lisp macros—and the bundled **Homoiconic Deep Learning Compiler Suite** ([docs/dl_compiler.md](dl_compiler.md)) gives you three superpowers in pure LiTorch:

```scheme
(import "dl_opt")        ; Algebraic rewrites, DP MatMul, CSE, C++17 kernel fusion
(import "shape_verify")  ; Microsoft Z3 static symbolic tensor shape verifier
(import "ad_compile")    ; Source-to-source Reverse (VJP) & Forward (JVP) -> OpenMP C++17

;; 1. Automatically fuse elementwise ops into 1 C++17 autograd kernel (forward + backward):
(define-optimized (fused-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 y)))

;; 2. Prove a CNN is shape-safe for ALL B > 0 and H, W >= 4 BEFORE allocating a tensor—
;;    or run Z3 backwards to synthesize a valid input shape for LeNet!
(verify-model-shapes my-cnn '(B 3 H W) '((>= H 4) (>= W 4)))
(solve-valid-input-shape lenet '(B 3 H W) '((= B 4) (= H W) (<= H 64)))

;; 3. Compile an expression's exact Reverse-Mode VJP to a zero-tape native C++17 kernel:
(define-native-vjp (rosen-vg (x double) (y double))
  (let* ((a (- 1.0 x)) (b (- y (* x x))))
    (+ (* a a) (* 100.0 (* b b)))))
```

More broadly, having **homoiconicity (mastery over discrete program structure)** and **PyTorch autograd (mastery over continuous parameters)** operate on the exact same representation enables differentiable program synthesis (mutating executable S-expressions while fitting continuous weights via gradient descent), hybrid symbolic–numeric AD and implicit-differentiation macros, counterexample-guided verification-in-the-loop training with Z3/Lean, self-modifying architectures, macro-compiled probabilistic programming, and closed-loop code/proof world models — see **[Why Homoiconicity + Autograd? Superpowers Unlocked](homoiconicity_autograd.md)** for runnable examples.

---

## 4. True Live Interactivity: Non-Blocking REPL, IDE & Self-Hosted Debugger

In LiTorch, **GUIs, 3D scenes, physics simulations, and audio synths never block your REPL**:

- **Live GUI multiplexing**: Load a Qt 6 training dashboard, an OpenGL 3D heightfield, a MuJoCo robot, or an interactive Eurorack modular synth—and keep typing in the REPL while it runs:
  ```scheme
  litorch> (load "examples/simulation-games/lunar_lander.scm")
  litorch> (game.set-autopilot! #t)          ; flip autopilot live!
  ```
- **Hot-patch running objects**: Redefine a method with `(define-method (MyModel forward x) ...)` and every existing instance immediately picks up the new behavior—without restarting or losing trained weights.
- **LiTorch is its own debugger**: Hit **`Ctrl-C`** during a training loop or drop `(break)` anywhere. Instead of crashing with `KeyboardInterrupt`, LiTorch pauses **inside that exact lexical frame** (`break[1]>`), giving you the entire language to inspect `:locals` / `:bt`, plot activations, mutate variables (`(setq lr 1e-4)`), hot-patch a buggy method, and type `:c` to resume seamlessly.
- **Self-hosted Qt 6 IDE**: Run `./scripts/litorch-ide` for a split-pane editor with **Emacs / Standard / Vim** modes, live paren matching, integrated REPL, Inspector, and PyTorch/NL Translator.

---

## 5. Research Batteries Included — All Bridged to PyTorch

Beyond core deep learning (`nnlib`: `ResNet`, `ConvNeXt`, `ViT`, `GPT`, modular `EBM`s, `CTPJEPA` world models), LiTorch ships with an integrated suite of differentiable, scientific, and systems packages (manageable via `./lipip`):

- **Differentiable Key-Value `AssociativeMemory` × Meta FAISS** *(requires `./lipip install faiss --sys-deps` for FAISS ANN; falls back to pure PyTorch when `'use-faiss #f`)*:
  ```scheme
  (import "nnlib")
  (import "faiss")   ; from litorch-math: ./lipip install faiss --sys-deps
  (define mem (AssociativeMemory 50000 64 32
                'similarity 'cosine 'normalization 'entmax15
                'learnable-temp #t 'top-m 32 'faiss-factory "HNSW32"))
  ;; FAISS finds top-32 candidates; PyTorch gathers & re-scores them with exact autograd!
  (define y (mem (tensor-randn '(16 64))))
  ```
- **Second-Order & Quasi-Newton Optimization (`optim`, install via `./lipip install optim`)**: Strong-Wolfe CG, BFGS, L-BFGS, and matrix-free Newton-CG on arbitrary PyTorch autograd objectives or entire `Module`s:
  ```scheme
  (import "optim")   ; from litorch-math: ./lipip install optim
  (define (rosenbrock x)
    (let ((x0 (x 'select 0 0)) (x1 (x 'select 0 1)))
      {(1.0 - x0)**2 + 100.0 * (x1 - x0**2)**2}))
  (minimize rosenbrock (tensor '(-1.2 1.0)) 'method 'lbfgs 'tol 1e-7)
  ```
- **Symbolic, Probabilistic, Control & Neuro-Symbolic**: Symbolic differentiation → fused C++17 autograd kernels (`sym`), differentiable PPL with SVI & HMC (`prob`), CEM/MPPI/iLQR trajectory optimization (`control`), Microsoft Z3 SMT (`z3`), Prolog/MYCIN/CSP/STRIPS GOFAI (`gofai`), persistent Lean 4 tactic server & JEPA Proof World Models (`lean`, `proof_world_model`), and C++ VM execution tracing for Code World Models (`trace`).
- **Graphics, CAD, Robotics, Vision & Differentiable Audio**: Qt 6 GUI (`gui`), OpenGL 3.3 (`gl3d`), OpenCSG & CGAL 6.x exact B-Rep CAD (`opencsg`, `cgal`), raylib 5.5 (`raylib`), MuJoCo physics (`mujoco`), live camera & FFmpeg video (`video`), image & speech DSP (`image`, `audio`), real-time PipeWire/ALSA & CoreAudio MIDI (`music`), differentiable 26-module Eurorack synthesizer (`modular`, `eurorack_gui`), neural jazz synths (`neural_synth`, `jazz_composer`, `jazz_chords`), and binary-tensor distributed RPC (`remote`).

---

## Where to Go Next

| Goal | Read This |
|---|---|
| **Learn LiTorch step by step from Python & PyTorch** | **[Complete LiTorch Tutorial (Python & PyTorch → LiTorch)](tutorial.md)** |
| **Build & explore the full manual** | **[Documentation Index & Build Guide](README.md)** |
| **Launch the self-hosted IDE** | **[LiTorch IDE Guide](ide.md)** (`./scripts/litorch-ide`) |
| **Port existing PyTorch code** | **[PyTorch ↔ LiTorch Translators & DWIM](translators.md)** |
| **See homoiconic fusion, Z3 shapes & zero-tape AD** | **[Homoiconic DL Compiler Suite](dl_compiler.md)** |
| **Run 35+ ready-to-use demos** | **[Examples Catalog](../examples/README.md)** |
