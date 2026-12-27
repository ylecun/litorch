# Welcome to LiTorch: A Friendly Guided Tour

**New to Lisp, Scheme, or automatic differentiation ("autograd")? Start here.**

**LiTorch** is a single interactive programming environment where you can explore ideas at a live prompt, run fast numerical math and AI, compile performance-critical code straight into native C++17 machine code, and build live GUIs, 3D scenes, CAD models, robots, games, and music synthesizers—without ever leaving one language or restarting your program.

*(Already comfortable with Python and PyTorch? You can also jump straight to the [3-Minute Teaser for Python & PyTorch Developers](teaser.md).)*

---

## 1. Reading Lisp in 60 Seconds

Lisp looks unusual at first glance because of its parentheses, yet it actually has **less syntax to learn than almost any other language**. There is just one main rule:

> **Every expression is `(action input1 input2 ...)` — the verb comes first.**

| Familiar Style | LiTorch (Lisp / Scheme) | Result |
|---|---|---|
| `1 + 2 + 3` | `(+ 1 2 3)` | `6` |
| `2 * (3 + 4)` | `(* 2 (+ 3 4))` | `14` |
| `x = 10` | `(define x 10)` | binds `x` to `10` |
| `def square(n): return n * n` | `(define (square n) (* n n))` | defines `square` |
| `if x > 5: "big" else "small"` | `(if (> x 5) "big" "small")` | `"big"` |
| `[1, 2, 3]` (data list) | `'(1 2 3)` | list of 3 numbers |

And whenever a math formula reads more naturally in traditional notation, just wrap it in **curly braces `{...}`**—LiTorch translates it automatically:

```scheme
(define a 3.0)
(define b 4.0)
(define hypot (sqrt {a**2 + b**2}))   ; => 5.0

;; Familiar loops work too:
(define total 0)
(for (i 1 10)
  (setq total (+ total i)))           ; total => 55
```

Why do programmers love Lisp's uniform `(action ...)` notation? Because there is no tangled grammar of special operator rules to memorize—and as you'll see in Section 6, it lets the language inspect, transform, and optimize its own code cleanly.

---

## 2. Tensors: Creation, Types, Operations & Slicing

At the heart of LiTorch is the **Tensor** (powered natively by PyTorch's C++ `libtorch` engine). If you haven't worked with tensors before, think of them simply as **fast rectangular grids of numbers** that your CPU or GPU can process in parallel instead of looping over one number at a time:

- **0D tensor (scalar)**: a single number, e.g. `3.14` — shape `()`
- **1D tensor (vector)**: a row of numbers, e.g. an audio waveform — shape `(N)`
- **2D tensor (matrix)**: a table of rows and columns, e.g. a grayscale image — shape `(H W)`
- **3D / 4D tensor**: stacks of grids, e.g. a color image `(C H W)` or a batch of images `(B C H W)`

### 2.1 Creating & Inspecting Tensors

```scheme
;; From nested Lisp lists:
(define v (tensor '(1.0 2.0 3.0)))
(define M (tensor '((1.0 2.0 3.0)
                    (4.0 5.0 6.0))))

;; Inspect a tensor's metadata using familiar dot-notation:
M.shape    ; => (2 3)      (2 rows, 3 columns)
M.ndim     ; => 2          (number of dimensions / axes)
M.numel    ; => 6          (total number of elements)
M.dtype    ; => float32    (element data type)
M.device   ; => cpu        (where the memory lives)

;; Common constructors:
(tensor-zeros '(2 3))          ; 2x3 matrix of 0.0
(tensor-ones  '(2 3))          ; 2x3 matrix of 1.0
(tensor-eye 3)                 ; 3x3 identity matrix
(tensor-arange 0 10 2)         ; 1D tensor: (0 2 4 6 8)
(tensor-linspace 0.0 1.0 5)    ; 5 evenly spaced floats: (0.0 0.25 0.5 0.75 1.0)
(tensor-randn '(2 3))          ; 2x3 standard normal random numbers
```

*(Note: `(M.sum 1)` and Scheme message-passing `(M 'sum 1)` are equivalent—use whichever reads cleaner to you.)*

### 2.2 Tensor Data Types (`dtype`) & Devices

Every element in a tensor shares the same numeric type (`dtype`), which controls memory footprint and precision:

| `dtype` | Meaning | Typical Use |
|---|---|---|
| `'float32` | 32-bit floating point *(default for floats)* | Neural networks, graphics, audio, GPU compute |
| `'float64` | 64-bit double precision | High-precision scientific & numerical math |
| `'float16` / `'bfloat16` | 16-bit half / brain float | Fast, memory-efficient mixed-precision deep learning |
| `'int64` / `'int32` | 64-bit / 32-bit signed integers | Class labels, token IDs, array indices |
| `'uint8` | Unsigned bytes (`0..255`) | Raw RGB images and video frames |
| `'bool` | `#t` / `#f` booleans | Comparisons and boolean masks |

Pass `'dtype` or `'device` when creating a tensor, or convert any existing tensor with `.to`:

```scheme
(define ints (tensor '(1 2 3 4) 'dtype 'int64))
(define flts (ints.to 'float32))        ; cast int64 -> float32
(define mask (flts.gt 2.0))             ; boolean tensor: (#f #f #t #t)

;; Move seamlessly between CPU and GPU ('cuda, 'xpu, or Apple Silicon 'mps):
(define dev (torch-default-device))     ; picks best available GPU, or 'cpu
(define on-dev (flts.to dev))
```

### 2.3 Tensor Operations

Operations run across the entire tensor at once—you can write them in Lisp prefix style or inside `{...}` infix math:

```scheme
(define A (tensor '((1.0 2.0) (3.0 4.0))))
(define B (tensor '((5.0 6.0) (7.0 8.0))))

;; Elementwise arithmetic (also supports broadcasting across compatible shapes):
{A + B}                 ; ((6.0 8.0) (10.0 12.0))
{A * B}                 ; ((5.0 12.0) (21.0 32.0))  — elementwise product
{A * 2.0 + 1.0}         ; scales and shifts every element

;; Matrix multiplication (`@` or `matmul`):
{A @ B}                 ; ((19.0 22.0) (43.0 50.0))

;; Reductions (whole tensor, or along a specific axis: 0 = down rows, 1 = across cols):
((A.mean) 'item)        ; => 2.5   (extract a single scalar back to a Lisp number)
((A.sum 1) '->list)     ; => (3.0 7.0)  (sum each row)

;; Reshaping, transposing & combining tensors:
(A.t)                   ; transpose: ((1.0 3.0) (2.0 4.0))
(A.reshape '(4))        ; flatten to 1D shape (4)
(tensor-cat   (list A B) 0)   ; stack vertically along axis 0 -> shape (4 2)
(tensor-stack (list A B) 0)   ; add a new leading axis        -> shape (2 2 2)
```

### 2.4 Tensor Slicing & Indexing (`[...]`)

You can extract individual elements, rows, columns, sub-blocks, or strided views using compact **`[start:stop:step]`** bracket syntax—one comma-separated selector per axis (0-based indexing, `stop` is exclusive, negative indices count from the end):

```scheme
;; Build a 3x4 grid:
;;   row 0:  0   1   2   3
;;   row 1:  4   5   6   7
;;   row 2:  8   9  10  11
(define G ((tensor-arange 12) 'reshape '(3 4)))

(G [1, 2])          ; single element (row 1, col 2)       -> 6
(G [0, :])          ; entire row 0                        -> (0 1 2 3)
(G [:, -1])         ; last column of every row            -> (3 7 11)
(G [0:2, 1:3])      ; 2x2 sub-block (rows 0..1, cols 1..2)-> ((1 2) (5 6))
(G [:, ::2])        ; every 2nd column                    -> ((0 2) (4 6) (8 10))
(G [::-1, :])       ; flip rows top-to-bottom             -> ((8 9 10 11) (4 5 6 7) (0 1 2 3))
```

| Slice Pattern | Meaning |
|---|---|
| `i` | Single index (`-1` = last element, `-2` = second-to-last) |
| `:` | All elements along this axis |
| `a:b` | Elements from `a` up to (not including) `b` |
| `::k` | Every `k`-th element (`::-1` reverses the axis) |

*(For the complete list of hundreds of tensor, linear algebra, FFT, and neural-network ops, see the [PyTorch Tensor Reference](tensors.md).)*

---

## 3. What Is Automatic Differentiation ("Autograd")?

Suppose you have a mathematical formula—or a whole physics simulation, neural network, or audio synthesizer—controlled by some adjustable **knobs** (parameters), and a **score** (`loss`) that measures how far the result is from what you want.

To improve the knobs automatically, you need to know:

> *"If I nudge knob `x` slightly upward, does `loss` go up or down, and how steeply?"*

In calculus, that sensitivity is called the **derivative** (or **gradient** when there are many knobs). Computing gradients by hand is tedious and error-prone. **Automatic differentiation ("autograd")** lets LiTorch compute **exact** gradients for you automatically:

1. Mark any knob tensor with `'requires-grad #t`.
2. Compute your result using ordinary LiTorch math.
3. Call `(loss.backward!)` — LiTorch walks backward through every step you performed and stores the exact gradient in `x.grad`.

### Concrete Example: Finding the Bottom of a 2D Valley

Let's minimize a tilted 2D elliptical bowl:

$$f(x, y) = (x - 3)^2 + 3(y + 1)^2 + 1.5(x - 3)(y + 1) + 1$$

Its lowest point is clearly at $(x, y) = (3, -1)$, where $f(3, -1) = 1$. Starting from a bad guess $(-1.5, 1.8)$, watch autograd compute both partial derivatives $(\partial f/\partial x, \partial f/\partial y)$ and guide `(x, y)` down the valley to the bottom:

```scheme
(define x (tensor -1.5 'requires-grad #t))
(define y (tensor  1.8 'requires-grad #t))
(define step-size 0.14)

(for (iter 0 25)
  ;; 1. Compute how high we are on the 2D valley surface
  (define dx (- x 3.0))
  (define dy (+ y 1.0))
  (define loss {dx**2 + 3.0 * dy**2 + 1.5 * dx * dy + 1.0})

  (when (or (= iter 0) (= iter 1) (= iter 5) (= iter 12) (= iter 24))
    (println (format "step ~a: (x, y) = (~a, ~a), loss = ~a"
                     iter
                     (/ (round (* (x.item) 10000.0)) 10000.0)
                     (/ (round (* (y.item) 10000.0)) 10000.0)
                     (/ (round (* (loss.item) 10000.0)) 10000.0))))

  ;; 2. Ask LiTorch for the exact gradient (d(loss)/dx, d(loss)/dy) automatically!
  (loss.backward!)

  ;; 3. Take a small step downhill (without recording this update step)
  (no-grad
    (x.sub! (* step-size x.grad))
    (y.sub! (* step-size y.grad))
    (x.grad.zero!)
    (y.grad.zero!)))
```

Output:
```text
step 0: (x, y) = (-1.5, 1.8), loss = 25.87
step 1: (x, y) = (-0.828, 0.393), loss = 13.4763
step 5: (x, y) = (1.4953, -0.4984), loss = 2.8867
step 12: (x, y) = (2.711, -0.9037), loss = 1.0696
step 24: (x, y) = (2.9829, -0.9943), loss = 1.0002
```

![2D Valley Loss Landscape and Gradient-Descent Trajectory](assets/teaser-valley-2d.png)

*Generated with LiTorch's built-in `packages/plot` — see the full optimization & plotting script in [examples/core/valley_2d_demo.scm](../examples/core/valley_2d_demo.scm).*

Notice how on the first steps gradient descent drops steeply across the narrow walls of the tilted valley (perpendicular to the level curves) and then curves smoothly along the valley floor straight into `(3, -1)`. Now imagine replacing `(x, y)` with **millions of weights** inside an image classifier, a language model, a robot controller, or an audio synthesizer—the exact same 3-step idea (`forward` → `backward!` → nudge downhill) trains all of them!

---

## 4. Clean Objects, Modules & Packages

As programs grow, LiTorch organizes code with **classes** (with familiar dot-notation) and **isolated modules**:

```scheme
;; Define a class with fields, constructor, and methods
(define-class Particle ()
  (fields (x 0.0) (vx 0.0))
  (constructor (x0 vx0)
    (setq x x0 vx vx0))
  (method (step! dt)
    (setq x (+ x (* vx dt)))
    x))

(define p (Particle 0.0 2.5))
(p.step! 0.1)    ; => 0.25
(p.step! 0.1)    ; => 0.50
```

Libraries come in three clean tiers:
- **Standard Library (`lib/`)**: built-in core tools—neural networks (`nnlib`), image/video/audio processing, C++ data loading, OpenVINO, profiling, and distributed RPC.
- **Core Bundled Packages (`packages/`)**: 19 core packages included with LiTorch (Qt 6 GUIs, plotting, IDE, [Triton GPU kernels](triton.md), homoiconic DL compiler, JEPA, diffusion, fixed-point dynamics, symbolic algebra, Z3 SMT, PyTorch translators, POSIX/OS shell).
- **Installable Sibling Suites (`./lipip install <pkg>`)**: 27 domain packages across 4 official sibling repositories (applied math & optimization, CAD, robotics & RL, and pretrained model zoo)—all imported cleanly without name collisions:

```scheme
(import "nnlib" as 'nn)
(define net (nn.Sequential (nn.Linear 2 16) (nn.GELU) (nn.Linear 16 1)))
```

---

## 5. Easy Prototyping *and* Native C++ Speed in the Same File

In many ecosystems, you write prototypes in an easy interactive language—and then hit a wall when a loop runs too slowly and has to be rewritten in C or C++.

LiTorch solves this with **two built-in speed tiers**:
1. **Automatic Bytecode VM**: Every function you write compiles automatically to fast bytecode, with immediate deterministic memory cleanup (no sudden garbage-collection pauses).
2. **Inline Native C++17 (`define-native`)**: When a function needs bare-metal speed, add type annotations and change `define` to `define-native`. LiTorch translates it to C++17, compiles it with `-O3 -march=native` in the background, and caches the result:

```scheme
;; Runs on the fast bytecode VM:
(define (fib n)
  (if (<= n 1) n (+ (fib (- n 1)) (fib (- n 2)))))

;; Same algorithm, compiled to native C++17 machine code (~75x faster than Python!):
(define-native (fib-fast (n int64) -> int64)
  (if (<= n 1) n (+ (fib-fast (- n 1)) (fib-fast (- n 2)))))

;; Or embed raw inline C++17 directly inside the same file (Scheme `n` -> `v_n`, `a` -> `v_a`):
(define-native (fib-cpp (n int64) -> int64)
  (let (((a int64) 0))
    (c-inline "
      int64_t b = 1;
      for (int64_t i = 0; i < v_n; ++i) {
        int64_t tmp = v_a + b;
        v_a = b;
        b = tmp;
      }")
    a))
```

You can even write custom differentiable operations (`define-native-autograd`) or embed raw C++ (`c-inline`) right inside the same `.scm` file.

---

## 6. Why "Code Is Data" Is a Superpower

Remember how every Lisp expression is just a nested list like `(+ (* 2 x) 1)`? Because programs and data share the **exact same representation** (a property called *homoiconicity*), LiTorch can easily write programs that inspect, simplify, verify, or generate other programs:

- **Custom syntax via macros**: LiTorch's `{a + b * c}` infix math, `[0:2, 1:3]` tensor slicing, and algebraic `match` pattern matching are all implemented cleanly inside the language itself.
- **Symbolic math & automatic code optimization**: Give LiTorch a math formula and `packages/sym` can differentiate it symbolically, print it as LaTeX, or compile it into a fused C++17 kernel.
- **Automatic Triton GPU kernel fusion**: Because tensor expressions are plain S-expressions, [`packages/triton`](triton.md) can inspect your expression, derive its exact backward pass, compile it Ahead-of-Time into a cached Apple Metal shader (Apple Silicon MPS), SPIR-V (Intel Arc XPU), or CUBIN/PTX (NVIDIA CUDA) GPU kernel (`triton-map`, `triton-fuse`, `define-triton-fused`), and launch it directly on PyTorch's GPU stream with **zero Python at runtime**.
- **Catching shape bugs before running**: `packages/shape_verify` uses the Microsoft Z3 solver to mathematically *prove* that every layer in a neural network matches in dimensions—before allocating a single tensor.

*(Dive deeper with runnable examples in **[Why Homoiconicity + Autograd? Superpowers Unlocked](homoiconicity_autograd.md)**, the **[Homoiconic DL Compiler Suite](dl_compiler.md)**, and **[Zero-Python AOT Triton GPU Kernels](triton.md)**.)*

---

## 7. Live Interactivity: Never Restart to Experiment or Debug

LiTorch is built around **live exploration**:

- **Interactive REPL & Self-Hosted IDE**: Run `./litorch` for a terminal REPL with Tab completion and built-in `(help)` / `:p` inspection, or launch the self-hosted graphical IDE with `./scripts/litorch-ide` (with **Standard, Emacs, and Vim** keybindings).
- **Non-blocking windows**: Opening a 2D plot, a live neural network training dashboard, a 3D OpenGL scene, a CAD solid, or a MuJoCo robot **never freezes your prompt**—you can modify objects, redefine methods, and tweak parameters live while they run:
  ```scheme
  litorch> (load "examples/deep-learning/lenet_mnist_gui.scm")
  litorch> (dash 'set-lr! 0.0005)      ; change hyperparameters live during training!
  ```

  ![LeNet-5 MNIST Live Training & Hyperparameter Dashboard](assets/teaser-lenet-mnist-gui.png)
  *`examples/deep-learning/lenet_mnist_gui.scm`: live Train/Test loss & accuracy curves, 10 test predictions, learned Conv1 5×5 filters, an interactive mouse digit drawing pad, and live hyperparameter controls—all staying responsive while you keep typing in the REPL.*
- **Pause-in-place debugging**: Press **`Ctrl-C`** during any computation (or drop `(break)` in your code) to freeze execution *right where it is*. You get the full LiTorch prompt inside that exact moment—inspect variables (`:locals`), check the call stack (`:bt`), change a value, fix a function, and type `:c` to keep running without losing your work.

---

## 8. Try It Right Now (5-Second Demos)

Run any of these from the repository root:

```bash
# 5-second tour of tensors, C++17 compilation, neural nets, optimization & FAISS
./litorch examples/core/teaser.scm

# Launch the self-hosted graphical IDE (editor + live REPL + inspector)
./scripts/litorch-ide

# Interactive core demos:
./litorch examples/deep-learning/lenet_mnist_gui.scm --run    # Live neural network training dashboard
./litorch examples/deep-learning/diffusion_gui_demo.scm       # Interactive drawing pad + Diffusion/Flow models
./litorch examples/gui-plotting/plot_interactive_demo.scm     # Interactive Qt 6 scientific plotting studio
./litorch examples/vision/image_demo.scm                      # Tensor image processing showcase

# Install optional domain suites via ./lipip (see docs/package_catalog.md):
./lipip install raylib                                        # then: ./litorch local/examples/raylib/lunar_lander.scm
./lipip install gl3d cgal --sys-deps                          # then: ./litorch local/examples/cgal/cgal_demo.scm
```

---

## Where to Go Next

| If You Want To... | Read This |
|---|---|
| **Compare LiTorch side-by-side with Python & PyTorch** | **[3-Minute Teaser for Python & PyTorch Developers](teaser.md)** |
| **Learn LiTorch step by step from the ground up** | **[Complete LiTorch Tutorial](tutorial.md)** |
| **Explore homoiconicity + autograd superpowers (with examples)** | **[Why Homoiconicity + Autograd?](homoiconicity_autograd.md)** |
| **See graph fusion, Z3 shape proofs & zero-tape AD** | **[Homoiconic DL Compiler Suite](dl_compiler.md)** |
| **Optimize training & inference across Intel, Apple, NVIDIA & AMD** | **[Performance & Optimization Guide](optimization_guide.md)** |
| **Look up all language forms & syntax** | **[Language & Standard Library Reference](language.md)** |
| **Browse every standard library & package** | **[Documentation Index & Build Guide](README.md)** |
| **Explore 35+ runnable demos** | **[Examples Catalog](../examples/README.md)** |
