# LiTorch: A 3-Minute Teaser

**What if you had the interactive malleability of Lisp, the native C++17 speed of Lush, and the full GPU/autograd power of PyTorch — in one single, hackable environment?**

That is **LiTorch**. Inspired by [Lush](https://lush.sourceforge.net/) (Lisp Universal Shell), LiTorch pairs a fast bytecode-compiled Scheme & OOP system with native `libtorch` (CPU, Intel Arc `xpu`, CUDA, OpenVINO NPU), an on-the-fly C++17 compiler (`define-native` & `define-native-autograd`), Meta FAISS, Hugging Face `.safetensors` checkpoints, Qt 6 GUIs, OpenGL 3D, raylib, MuJoCo robotics, real-time PipeWire/ALSA MIDI synthesis, and distributed Tensor RPC.

Run the live 5-second tour yourself:

```bash
./litorch examples/core/teaser.scm
```

---

## 1. PyTorch Tensors with `[slice]` Syntax, `{Infix}` Math & Autograd

Write Lisp when you want macros, closures, and clean composition — and reach for PyTorch/NumPy `[...]` slicing and `{...}` mathematical infix notation whenever formulas read better that way:

```scheme
(define W (tensor '((1.0 -2.0) (0.5 3.0)) 'requires-grad #t))
(define x (tensor '((2.0) (-1.0))))
(define b (tensor '((0.5) (-0.5))))

;; Curly-brace infix expands at compile time to pure PyTorch ops!
(define y    {W @ x + b})
(define loss {(y ** 2).sum()})
(loss 'backward!)

(println "y =" y "  dL/dW =" (W 'grad))

;; Full PyTorch / NumPy bracket slicing:
(define M ((tensor-arange 24) 'reshape '(6 4)))
(M [1:4, 1:3])      ; 3x2 submatrix
(M [::-1, -1])      ; last column, reversed
```

---

## 2. Two-Tier Speed: Bytecode VM + Lush-Style C++17 (`define-native`)

Every `lambda`, `define`, and method automatically compiles to a direct-threaded stack VM (already faster than CPython 3.13 on pure loops & recursion). When you want **bare-metal C++17 `-O3 -march=native`** — or even a **differentiable custom PyTorch autograd kernel** — write it directly inline in Lisp:

```scheme
;; Compiled once via g++ -O3 -march=native and cached by content hash (~75x faster than Python!)
(define-native (fib-native (n int64) -> int64)
  (if (<= n 1) n (+ (fib-native (- n 1)) (fib-native (- n 2)))))

;; Custom differentiable C++17 torch::autograd::Function kernel!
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

## 3. Clean OOP Deep Learning + One-Line Hugging Face Checkpoints

`lib/nnlib` gives you `Module`, `Sequential`, `Conv1d/2d/3d`, `TransformerBlock`, `GPT`, `LeNet5`, `ResNet18/50`, `ResNeXt`, `ConvNeXt`, `ViT`, `UNet`, `MobileNetV2`, modular Energy-Based Models (`EBM`), and `CTPJEPA` world models — plus a **zero-dependency native C++17 `.safetensors` loader** for Hugging Face Hub:

```scheme
(import "nnlib")

;; Download & load pretrained ImageNet-1k checkpoints directly onto Intel Arc XPU (or CPU)
(define convnext (hf-load-pretrained 'convnext-tiny 'device 'xpu)) ; ~81.6% Top-1 on ImageNet-1k!
(define vit      (hf-load-pretrained 'vit-tiny      'device 'xpu)) ; ~77.7% Top-1 on ImageNet-1k!

;; Or build a custom PyTorch-style Module in 6 lines:
(define-class ResidualMLP (Module)
  (fields fc1 fc2)
  (constructor (dim)
    (setq fc1 (Linear dim dim) fc2 (Linear dim dim)))
  (method (submodules) (list fc1 fc2))
  (method (forward x) (+ x (fc2 (nn-gelu (fc1 x))))))
```

---

## 4. Differentiable Key-Value Associative Memory × Meta FAISS

Combine PyTorch autograd with Meta's **FAISS** (`Flat`, `IVF`, `PQ`, `SQ8`, `HNSW`) for large-scale differentiable memory $y = \sum_{i \in \text{top-}m(q)} a_i v_i$ with configurable similarities (`'cosine`, `'neg-l2-sq`, `'rbf`, custom lambdas) and normalizations (`'softmax`, `'sparsemax`, `'entmax15`, `'l1`, `'hardmax`):

```scheme
(import "nnlib")

(define mem (AssociativeMemory 50000 64 32
              'similarity 'cosine
              'normalization 'entmax15
              'learnable-temp #t
              'top-m 32
              'faiss-factory "HNSW32"))

;; FAISS finds top-32 candidates; PyTorch gathers & re-scores them with exact autograd!
(define y (mem (tensor-randn '(16 64)))) ; [16, 32], gradients flow to q, keys, values & temp
```

---

## 5. Second-Order & Quasi-Newton Numerical Optimization

Optimize arbitrary PyTorch autograd objectives — or even entire `Module`s — with Strong-Wolfe line search, Polak-Ribière / Fletcher-Reeves / Hager-Zhang Conjugate Gradient, BFGS, L-BFGS, and matrix-free Newton-CG:

```scheme
(import "optim")

(define (rosenbrock x)
  (let ((x0 (x 'select 0 0)) (x1 (x 'select 0 1)))
    {(1.0 - x0)**2 + 100.0 * (x1 - x0**2)**2}))

(define res (minimize rosenbrock (tensor '(-1.2 1.0)) 'method 'lbfgs 'tol 1e-7))
(println "x* =" (dict-ref res 'x) "in" (dict-ref res 'nit) "iters")
```

---

## 6. Live Non-Blocking REPL for GUIs, 3D Graphics, Robotics & Music

In LiTorch, **GUI windows never block your REPL**. Open a Qt 6 training dashboard, a 3D OpenGL surface, a MuJoCo robot, an arcade game, or a differentiable Eurorack modular synth — and live-code its parameters while it runs:

```scheme
litorch> (load "examples/games/lunar_lander.scm")
litorch> (game 'set-autopilot! #t)          ; flip autopilot live from the REPL!

litorch> (load "examples/audio/modular_matrix_gui.scm")
;; Patch oscillators & ladder filters on a VCS3/MatrixBrute pin matrix,
;; then hit Autograd Match to backpropagate through the synth to match any target sound!
```

---

## 7. Built for Interactive Exploration

- **Emacs-style GNU Readline REPL** with Tab completion and flashing matching parentheses
- **Online Help**: `(help AssociativeMemory)`, `(help "conv")`, `(apropos "faiss")`, `(disassemble fn)`
- **Universal Pretty-Printer**: `:p my-function` inspects source, fields, methods, and docstrings
- **Live Debugger**: hit `Ctrl-C` or drop `(break)` anywhere to inspect and mutate local variables mid-execution, then `:c` to continue
- **Remote Tensor RPC**: spawn worker interpreters over local pipes, SSH, or TCP with `RemoteLiTorch` & `WorkerPool`
- **DWIM Synthesis**: `(define (fibo n) (dwim "iterative nth Fibonacci number"))`

---

## 8. Things Easy in LiTorch That Are Hard in Python + PyTorch

1. **Homoiconicity (Code Is Data) & True Compile-Time Macros**:
   Because LiTorch code *is* ordinary Lisp lists, you can invent new syntax, neural architecture DSLs, and zero-overhead compile-time code transforms in a few lines—no brittle Python `ast` hacks or string `eval`:
   ```scheme
   ;; A 12-line macro creates a declarative neural-net DSL expanded at compile time:
   (define-mlp Classifier (784 256 128 10) GELU)
   ```
   LiTorch's own `{W @ x + b}` infix math, `[2:6, ::-1]` slicing, Lush `for`/`while`, `:p` inspector, and `(dwim "...")` are all built this way.
2. **Interspersing Scheme and Inline C++17 in the Same File (Zero Build Boilerplate)**:
   Instead of leaving Python for `setup.py` + `pybind11` + `CMake` + `torch.utils.cpp_extension` (or fighting `torch.compile` graph breaks), you mix high-level Scheme with `define-native`, raw `(c-inline "...")` calling `libtorch` ATen C++, and differentiable `define-native-autograd` kernels right inside the same `.scm` file—compiled via `g++ -O3 -march=native` and cached automatically.
3. **True Live Interactivity & Hot-Patching**:
   Qt 6 GUIs, 3D OpenGL scenes, MuJoCo robots, and real-time audio synths **never block the REPL**. You can tweak learning rates `(opt.set-lr! 1e-4)`, flip a game autopilot `(game.set-autopilot! #t)`, or attach/redefine methods with `(define-method (Classifier predict x) ...)` **live on already-running instances** without restarting or losing trained weights.
4. **LiTorch Is Its Own Debugger**:
   In Python, `Ctrl-C` aborts your stack with `KeyboardInterrupt`, and `pdb` is a separate mini-language. In LiTorch, hitting `Ctrl-C` or reaching `(break)` suspends execution **in place** and gives you the **full LiTorch REPL inside that exact lexical frame**—inspect tensors, plot activations, mutate local variables (`(setq lr 1e-4)`), hot-patch a buggy method, and type `:c` to resume right where you left off.

---

**Ready to dive in?** Head to the **[Extensive Tutorial (Python → PyTorch → LiTorch)](tutorial.md)** — starting with *LiTorch for Python Programmers* and *LiTorch for PyTorch Users*, including a full chapter on LiTorch's homoiconic, inline-C++, and live-debugging superpowers.
