# The Complete LiTorch Tutorial (From Python & PyTorch to LiTorch)

Welcome to **LiTorch** — an interactive Scheme/OOP environment and two-tier compiler (Bytecode VM + Lush-style C++17 transpiler) built directly on **PyTorch (`libtorch`)**, **Qt 6**, **OpenGL 3.3**, **Meta FAISS**, **raylib 5.5**, **MuJoCo**, and real-time **Audio/MIDI**.

**This tutorial assumes you know Python and PyTorch, and assumes ZERO prior Lisp or Scheme experience.** Every concept is introduced from first principles with runnable code snippets, side-by-side Python equivalents, real benchmark numbers, and live screenshots.

- **Part I — LiTorch Fundamentals (From Zero to Productive)**: starting the REPL, IDE & Emacs, S-expressions, atoms/quotes/booleans, help, loading/importing, prefix & `{infix}` math, lexical variables, bytecode-compiled functions & variadic args, collections, tensors, control flow, classes & autograd, I/O, Python ↔ LiTorch correspondence table, transpiler, DWIM, homoiconicity & macros, live debugging (`(break)` / `Ctrl-C`), errors, live GUIs & plotting, native C++17 (`define-native` / `c-inline`) with speedup numbers, and C/C++ FFI.
- **Part II — Deep Learning with PyTorch in LiTorch**: `lib/nnlib` (`torch.nn` in LiTorch), Vision Model Zoo & Hugging Face `.safetensors` checkpoints, and custom differentiable C++17 kernels (`define-native-autograd`).
- **Part III — Modern AI & Interactive Scientific Systems**: Energy-Based Models, Diffusion & Flow Matching, Implicit Fixed-Point Dynamics (Almeida–Pineda–LeCun RBP / DEQ / OptNet), JEPA World Models, Open-Weights LLMs, Optimization & FAISS, 3D/CAD/MuJoCo, and Differentiable Modular Audio.

> **Want a 3-minute whirlwind overview first?** Read [docs/teaser.md](teaser.md) or run `./litorch examples/core/teaser.scm`.

---

## Table of Contents

### Part I — LiTorch Fundamentals for Python & PyTorch Developers
1. [Starting LiTorch: Command-Line REPL, LiTorch IDE & Emacs](#1-starting-litorch-command-line-repl-litorch-ide--emacs)
2. [What Is a REPL? Everything Is an S-Expression Returning a Value](#2-what-is-a-repl-everything-is-an-s-expression-returning-a-value)
3. [Basic Atoms, Scheme Syntax, Booleans, Symbols & Quote (`'`)](#3-basic-atoms-scheme-syntax-booleans-symbols--quote-)
4. [Getting Help & Online Documentation](#4-getting-help--online-documentation)
5. [Loading Scheme Files & Importing Libraries](#5-loading-scheme-files--importing-libraries)
6. [Arithmetic: Prefix `(* 2 (+ 3 4))` & Curly-Brace Infix `{2 * (3 + 4)}`](#6-arithmetic-prefix--2--3-4--curly-brace-infix-2--3--4)
7. [Variables: Global, Local, Mutation & Lexical Binding](#7-variables-global-local-mutation--lexical-binding)
8. [Defining Functions, Automatic Bytecode Compilation & Variadic Arguments](#8-defining-functions-automatic-bytecode-compilation--variadic-arguments)
9. [Data Structures: Lists, Vectors, Dictionaries & Strings](#9-data-structures-lists-vectors-dictionaries--strings)
10. [Creating Tensors, Basic Operations & Tensor Arithmetic](#10-creating-tensors-basic-operations--tensor-arithmetic)
11. [Control Structures: Conditionals, Pattern Matching & Loops](#11-control-structures-conditionals-pattern-matching--loops)
12. [Defining Classes & Methods (`define-class` & Dot Notation)](#12-defining-classes--methods-define-class--dot-notation)
13. [Autograd: Every Expression & Function Is Differentiable!](#13-autograd-every-expression--function-is-differentiable)
14. [Basic I/O: Console, Files, Tensors & CLI Arguments](#14-basic-io-console-files-tensors--cli-arguments)
15. [Python / PyTorch ↔ LiTorch Correspondence Table](#15-python--pytorch--litorch-correspondence-table)
16. [Converting Python / PyTorch to LiTorch with the Transpiler](#16-converting-python--pytorch-to-litorch-with-the-transpiler)
17. [DWIM ("Do What I Mean") Natural-Language Synthesis](#17-dwim-do-what-i-mean-natural-language-synthesis)
18. [Homoiconicity (Code Is Data) & Macros (`define-macro`)](#18-homoiconicity-code-is-data--macros-define-macro)
19. [LiTorch Is Its Own Debugger: Breakpoints (`(break)`) & `Ctrl-C`](#19-litorch-is-its-own-debugger-breakpoints-break--ctrl-c)
20. [Errors & Exceptions (`try` / `catch` / `error`)](#20-errors--exceptions-try--catch--error)
21. [Basic Graphics, Scientific Plotting & Interactive Live GUIs](#21-basic-graphics-scientific-plotting--interactive-live-guis)
22. [Native Compiled Functions (`define-native`) & Inline C/C++17 (`c-inline`)](#22-native-compiled-functions-define-native--inline-cc17-c-inline)
23. [Foreign Function Interface (FFI)](#23-foreign-function-interface-ffi)

### Part II — Deep Learning with PyTorch in LiTorch
24. [The Neural Network Library (`lib/nnlib` — `torch.nn` in LiTorch)](#24-the-neural-network-library-libnnlib--torchnn-in-litorch)
25. [Vision Model Zoo, ImageNet-1k & Hugging Face `.safetensors`](#25-vision-model-zoo-imagenet-1k--hugging-face-safetensors)
26. [Custom Differentiable C++17 Kernels (`define-native-autograd`)](#26-custom-differentiable-c17-kernels-define-native-autograd)

### Part III — Modern AI & Interactive Scientific Systems
27. [Energy-Based Models, Diffusion/Flow Matching, Fixed-Point RBP/DEQ & JEPA](#27-energy-based-models-diffusionflow-matching-fixed-point-rbpdeq--jepa)
28. [Numerical Optimization, Meta FAISS & Differentiable Associative Memory](#28-numerical-optimization-meta-faiss--differentiable-associative-memory)
29. [Remote Interpreters, Parallel RPC & Interactive GPU Cluster Sessions](#29-remote-interpreters-parallel-rpc--interactive-gpu-cluster-sessions)
30. [Audio, Speech DSP, Video & Image Processing (`lib/`)](#30-audio-speech-dsp-video--image-processing-lib)
31. [A Tour of Core Bundled Packages (`packages/`)](#31-a-tour-of-core-bundled-packages-packages)
32. [A Tour of Official Sibling Repository Packages (`./lipip`)](#32-a-tour-of-official-sibling-repository-packages-lipip)

---

# Part I — LiTorch Fundamentals for Python & PyTorch Developers

## 1. Starting LiTorch: Command-Line REPL, LiTorch IDE & Emacs

### 1.1 Building & Starting from the Command Line

Build LiTorch once from the repository root, then launch the interactive interpreter:

```bash
make -j$(nproc)                               # builds ./litorch + Qt 6 GUI + core extensions
./litorch                                     # launch the interactive REPL
```

You can also run a script file, evaluate a one-liner, or pass command-line arguments (bound to `*args*`):

```bash
./litorch examples/core/teaser.scm            # execute a .scm file
./litorch -e "(println (+ 2 3) (* 4 5))"      # evaluate an expression and exit
./litorch my_train.scm --epochs 10 --lr 0.001 # CLI args available in `*args*`
```

### 1.2 Command-Line Editing & Auto-Completion

When run in a terminal, `./litorch` uses **GNU Readline**, giving you a full interactive shell experience:

- **Tab Auto-Completion**: Press `Tab` at any time to complete special forms, built-ins, `define`d variables, loaded library functions, class names, and FFI bindings (for example, typing `tensor-r` + `Tab` lists `tensor-rand`, `tensor-randint`, `tensor-randn`, `tensor-relu`, `tensor-reshape`, ...).
- **Emacs-Style Line Editing**:
  - `Ctrl-A` / `Ctrl-E` — jump to start / end of line
  - `Alt-B` / `Alt-F` — move backward / forward by word
  - `Ctrl-K` / `Ctrl-Y` — cut to end of line / paste (yank)
  - `Up` / `Down` — step through persistent history (saved automatically in `~/.litorch_history`)
  - `Ctrl-R` — interactive reverse history search
- **Automatic Multiline Balancing & Paren Flashing**: If you press `Enter` while parentheses `(...)`, brackets `[...]`, braces `{...}`, or strings `"..."` are still open, LiTorch continues with `.......> ` until balanced. Typing `)` briefly flashes its matching `(`.
- **REPL Meta-Commands**: `:help` / `:h` (online help), `:h <symbol>` (shorthand for `(help <symbol>)`), `:p <obj>` (pretty-print source, fields, or tensor stats), `:gc` (memory stats), `:quit` / `Ctrl-D` (exit).

### 1.3 Using the Self-Hosted LiTorch IDE

LiTorch ships with its own graphical split-pane IDE written in LiTorch + Qt 6 (`packages/ide`). Launch it from the shell or directly from inside a running REPL:

```bash
./scripts/litorch-ide                                        # default Emacs mode
./scripts/litorch-ide examples/deep-learning/mlp_xor.scm     # open a specific file
./scripts/litorch-ide --standard                             # Standard (VS Code / Ctrl-C/V) shortcuts
./scripts/litorch-ide --vim                                  # Vim modal editing
```

Or launch it live from an existing REPL:

```scheme
litorch> (import "ide")
litorch> (litorch-ide)
```

![LiTorch IDE — Split-pane Lisp code editor with syntax highlighting, live paren matching, Emacs/Standard/Vim modes, and integrated interactive REPL](assets/litorch-ide-screenshot-01.png)

Inside the IDE you get One-Dark/Dracula/Light themes (`Prefs...`), live matching/mismatched parenthesis highlighting, S-expression evaluation (`C-x C-e` or `Shift+Enter` for the expression under the cursor; `F5` or `C-c C-l` to run the entire buffer), an integrated stdout-capturing REPL on the right, and a built-in **Translate...** window for converting Python/PyTorch or plain English into LiTorch code (see [Section 16](#16-converting-python--pytorch-to-litorch-with-the-transpiler) and [docs/ide.md](ide.md)).

### 1.4 Running LiTorch from Inside Emacs

If you already live in GNU Emacs, LiTorch works out of the box as an inferior Scheme process via Emacs's built-in `cmuscheme` mode! Add this line to your `~/.emacs` or `~/.emacs.d/init.el`:

```elisp
;; Use LiTorch as your inferior Scheme interpreter in Emacs
(setq scheme-program-name "/path/to/litorch/litorch")
```

Then open any `.scm` file in Emacs and press **`M-x run-scheme`**! Standard Emacs Scheme chords work immediately:

| Emacs Chord | Action |
| :--- | :--- |
| `M-x run-scheme` | Launch an interactive `*scheme*` LiTorch REPL buffer |
| `C-x C-e` | Send the S-expression before point to the running LiTorch process |
| `C-c C-r` | Send the highlighted region to LiTorch |
| `C-c C-l` | Load the current `.scm` file into LiTorch |
| `C-c C-z` | Switch cursor back and forth between editor and `*scheme*` REPL |

Because LiTorch multiplexes Qt 6 events while waiting for stdin, even interactive plots and GUI windows launched from Emacs `*scheme*` stay live and responsive!

---

## 2. What Is a REPL? Everything Is an S-Expression Returning a Value

**REPL** stands for **Read → Eval → Print → Loop** (just like `ipython` or a Jupyter cell, except lighter and always live):
1. **Read**: LiTorch parses the expression you type.
2. **Eval**: LiTorch compiles and evaluates it.
3. **Print**: LiTorch prints the resulting value.
4. **Loop**: LiTorch prompts `litorch>` for your next expression.

```scheme
litorch> (+ 1 2 3 4)
10
litorch> (* (+ 10 5) (- 8 2))
90
litorch> (string-append "Hello, " "LiTorch!")
"Hello, LiTorch!"
```

### The Single Rule of Lisp: Everything Is an S-Expression

In Python, there is a sharp divide between **statements** (`if`, `for`, `def`, `x = 1`, `return` — which do *not* produce values) and **expressions** (`a + b`, `f(x)` — which *do*).

In Scheme/LiTorch, **there are no statements — everything is a parenthesized S-expression `(operator arg1 arg2 ...)` and every expression returns a value**:

```scheme
;; `if` returns a value directly (no separate ternary syntax needed!):
(define label (if (> 0.87 0.5) "cat" "dog"))    ; => "cat"

;; `let*` evaluates a block of local bindings and returns its last expression:
(define area
  (let* ((w 4.0)
         (h 3.0))
    (* w h)))                                   ; => 12.0

;; Functions need no `return` keyword — the last expression IS the return value:
(define (relu x)
  (if (> x 0.0) x 0.0))

(relu -3.5)                                     ; => 0.0
(relu  2.5)                                     ; => 2.5
```

Once you internalize *"put the function or keyword first inside `(...)`, and the last form is the return value"*, you already understand 90% of Scheme syntax!

---

## 3. Basic Atoms, Scheme Syntax, Booleans, Symbols & Quote (`'`)

An **atom** is an indivisible literal value (not a list):

```scheme
42                  ; exact 64-bit integer (`int64`)
3.14159             ; 64-bit IEEE float (`double`)
"hello world"       ; string
#\A                 ; character literal (like 'A' in C)
#t                  ; boolean True
#f                  ; boolean False
'float32            ; symbol (interned identifier — fast O(1) pointer equality!)
'()                 ; the empty list (also written nil)
; this is a single-line comment (like `#` in Python)
#| this is a block comment
   spanning multiple lines |#
```

### Three Essential Gotchas for Python Programmers

1. **Only `#f` is falsy!**
   In Python, `0`, `0.0`, `""`, `[]`, and `{}` are falsy. In Scheme, **every value except `#f` is truthy** — including `0`, `""`, and `'()`!
   ```scheme
   (if 0   "truthy!" "falsy!")    ; => "truthy!"  (0 is NOT false in Scheme!)
   (if '() "truthy!" "falsy!")    ; => "truthy!"
   (if #f  "truthy!" "falsy!")    ; => "falsy!"

   ;; Always write explicit tests:
   (= n 0)                        ; test zero
   (null? xs)                     ; test empty list
   (= (string-length s) 0)        ; test empty string
   ```
2. **Naming Conventions (`kebab-case`, `?`, `!`)**:
   - Hyphens `-` are legal inside names (so write `batch-size`, not `batch_size`, and put spaces around subtraction: `(- a b)`).
   - Predicates returning `#t`/`#f` end with **`?`**: `(number? x)`, `(tensor? t)`, `(file-exists? p)`.
   - Functions that mutate state in place end with **`!`**: `(set! x 5)`, `(loss.backward!)`, `(opt.step!)`.
3. **Symbols & Quote (`'`): Separating Data from Code**:
   Because `(1 2 3)` means *"call `1` as a function with arguments `2` and `3`"*, putting a single quote **`'`** in front means *"do NOT evaluate this — treat it as literal data"*:
   ```scheme
   '(1 2 3)            ; literal list of 3 integers (shorthand for `(quote (1 2 3))`)
   'xpu                ; symbol `xpu` (used for device names, dtypes, keyword keys)
   '(32 3 224 224)     ; tensor shape list passed to `(tensor-randn '(32 3 224 224))`

   ;; Watch out! Quote stops evaluation of variables inside:
   (let ((a 10) (b 20))
     (println '(a b))          ; => (a b)    (literal symbols!)
     (println (list a b)))     ; => (10 20)  (evaluated values!)
   ```

---

## 4. Getting Help & Online Documentation

LiTorch has a rich interactive documentation system built directly into the REPL — you rarely need to leave your terminal:

```scheme
litorch> (help)                     ; overview of all stdlib (`lib/`) & package (`packages/`) topics
litorch> (help tensor)              ; tensor creation, slicing, ops, autograd & device guide
litorch> (help nnlib)               ; neural network library reference
litorch> (help diffusion)           ; diffusion & flow matching package overview
litorch> (help fixedpoint)          ; implicit fixed-point RBP/DEQ/OptNet overview
litorch> (help Linear)              ; class docstring, fields & methods (after importing nnlib)
litorch> (help Window set-layout!)  ; docstring & signature of a specific class method
litorch> (apropos "norm")           ; search all symbols & docstrings matching "norm"
litorch> (doc map)                  ; return docstring as a string
litorch> :h                         ; quick REPL shorthand for (help)
litorch> :h map                     ; quick REPL shorthand for (help map)
litorch> :h Linear forward          ; shorthand for (help Linear forward)
litorch> :h "norm"                  ; shorthand for (help "norm") / apropos search
litorch> :p my-function             ; pretty-print source code, metadata & docstring
litorch> (list-packages)            ; list all bundled & installed packages
litorch> (package-info "plot")      ; show package version, path, alias & description
```

Any function, variable, class, or method you write can carry its own docstring — and `(help your-name)` or `:h your-name` immediately displays it!

---

## 5. Loading Scheme Files & Importing Libraries

LiTorch separates **re-evaluating a script** (`load`) from **importing a library/package** (`import`):

| Form | Behavior | Python Equivalent |
| :--- | :--- | :--- |
| `(load "my_file.scm")` | **Always** reads & evaluates file in current environment | `exec(open("my_file.py").read())` |
| `(import "nnlib")` | Loads once (cached) & exports bindings into current scope | `from nnlib import *` |
| `(import "nnlib" as 'nn)` | Loads into an **isolated module namespace** (`nn.Linear`, `nn.Sequential`) | `import nnlib as nn` |
| `(from-import "plot" subplots show)` | Imports specific symbols only | `from plot import subplots, show` |
| `(reload-module! "my_mod")` | Re-evaluates a cached module after editing | `importlib.reload(my_mod)` |

### Core Standard Libraries (`lib/`) vs Bundled Packages (`packages/`)

Both `lib/` (core runtime libraries like `"nnlib"`, `"image"`, `"audio"`, `"video"`, `"remote"`) and `packages/` (domain suites like `"plot"`, `"gui"`, `"diffusion"`, `"fixedpoint"`, `"jepa"`, `"llm"`, `"rl"`, `"nummath"`, `"graph"`, `"os"`) are immediately importable without specifying paths or `.scm`:

```scheme
;; Python-style aliased imports (recommended — keeps global namespace clean!):
(import "nnlib" as 'nn)
(import "plot"  as 'plt)
(import "diffusion" as 'diff)

(define layer (nn.Linear 16 8))
(module-dir 'nn)                   ; inspect all exported symbols in module `nn`

;; Adding your own project folder to `*load-path*`:
(add-load-path! "./my_project")
(import "my_utils" as 'u)          ; loads ./my_project/my_utils.scm
(resolve-load-path "nnlib")        ; => "lib/nnlib/nnlib.scm"
```

---

## 6. Arithmetic: Prefix `(* 2 (+ 3 4))` & Curly-Brace Infix `{2 * (3 + 4)}`

### Prefix Arithmetic (Standard Scheme)

In Scheme, arithmetic operators are ordinary functions placed first inside parentheses. Many operators accept **any number of arguments**, and there is never any ambiguity about operator precedence:

```scheme
(+ 1 2 3 4)                        ; => 10
(* 2 (+ 3 4))                      ; => 14
(- 10 3)                           ; => 7
(- 5)                              ; => -5  (unary negation)
(/ 7.0 2.0)                        ; => 3.5
(quotient 7 2)                     ; => 3   (integer division, like Python `7 // 2`)
(modulo 7 3)                       ; => 1   (remainder, like Python `7 % 3`)
(expt 2 10)                        ; => 1024 (power, like Python `2 ** 10`)
(sqrt 2.0)                         ; => 1.4142135623730951
(sin 1.5707963)                    ; => 1.0
(exp 1.0)                          ; => 2.718281828459045
(log 2.718281828459045)            ; => 1.0
(min 4 1 9 2)                      ; => 1
(max 4 1 9 2)                      ; => 9
```

### Curly-Brace Infix Math `{...}` (Python-Style Precedence!)

Whenever you prefer conventional mathematical formulas — especially for linear algebra and physics — wrap the expression in curly braces **`{...}`** (`lib/infix.scm`). LiTorch expands `{...}` at **compile time** into standard prefix calls with full Python precedence (`**`, unary `-`, `@`, `* / // %`, `+ -`, comparisons):

```scheme
{2 * (3 + 4)}                      ; => 14   (expands to `(* 2 (+ 3 4))`)
{3**2 + 4**2}                      ; => 25   (expands to `(+ (** 3 2) (** 4 2))`)
{sqrt(3.0**2 + 4.0**2)}            ; => 5.0

;; Works seamlessly with PyTorch tensors too!
(let* ((W (tensor-randn '(3 4)))
       (x (tensor-randn '(4 1)))
       (b (tensor-randn '(3 1))))
  {W @ x + b})                     ; expands to `(+ (@ W x) b)`
```

You can freely mix prefix Scheme and `{...}` infix in the same function — `{...}` is just a compile-time macro with zero runtime overhead!

---

## 7. Variables: Global, Local, Mutation & Lexical Binding

In Python, `x = 10` both *creates* and *reassigns* variables. In Scheme, creation and mutation are distinct, preventing accidental global leaks:

```scheme
;; 1. Global / top-level definition
(define lr 0.001)
(define batch-size 32)

;; 2. Mutating an existing variable (`set!` updates one; `setq` updates one or more pairs)
(set! lr 0.0005)
(setq lr 0.001 batch-size 64)

;; 3. Local variables:
;;    `let`  evaluates all initializers in parallel (independent of each other)
;;    `let*` evaluates initializers sequentially (just like Python statements — use `let*` by default!)
(let* ((width  10)
       (height 20)
       (area   (* width height)))
  (println "Area =" area)
  area)                            ; => 200  (`width`, `height`, `area` stay local!)
```

### Lexical Binding & Closures

LiTorch is strictly **lexically scoped**: every function remembers the exact local variables in scope where it was *defined* (even after the enclosing function has returned!). Unlike Python, you never need a `nonlocal` keyword to mutate a captured variable:

```scheme
(define (make-counter start step)
  "Return a closure that increments an encapsulated counter by `step` on each call."
  (let ((count start))
    (lambda ()
      (let ((cur count))
        (setq count (+ count step))
        cur))))

(define c1 (make-counter 0 1))
(define c2 (make-counter 100 10))
(list (c1) (c1) (c1))              ; => (0 1 2)
(list (c2) (c2))                   ; => (100 110)   (c1 and c2 have independent state!)
```

---

## 8. Defining Functions, Automatic Bytecode Compilation & Variadic Arguments

### Defining Functions & Lambdas

```scheme
;; Named function with optional docstring
(define (lerp a b t)
  "Linearly interpolate between a and b at fraction t in [0, 1]."
  (+ a (* (- b a) t)))

(lerp 10.0 20.0 0.25)              ; => 12.5

;; Anonymous function (`lambda`)
(map (lambda (x) (* x x)) '(1 2 3 4 5))   ; => (1 4 9 16 25)
```

### Automatic Bytecode Compilation, Native C++17 & Inline C++ (`fib` Example)

Every `define`, `lambda`, and class method in LiTorch is **automatically compiled to a direct-threaded C++17 bytecode VM** (`src/vm.cpp`) with proper **tail-call optimization** (O(1) stack space for tail recursion!). You can inspect the compiled bytecode of any function anytime with `(disassemble lerp)`.

When you need bare-metal C++ speed, you never have to leave your `.scm` file—LiTorch lets you write the **same function** in three seamless tiers (see [Section 22](#22-native-compiled-functions-define-native--inline-cc17-c-inline) for full details):

```scheme
;; 1. Regular Scheme (automatically compiled to the Bytecode VM):
(define (fib-rec n)
  (if (< n 2)
      n
      (+ (fib-rec (- n 1)) (fib-rec (- n 2)))))

(define (fib-iter n)
  (let loop ((i n) (a 0) (b 1))
    (if (= i 0) a (loop (- i 1) b (+ a b)))))

;; 2. Typed Scheme compiled to native C++17 (`define-native`, via g++ -O3 -march=native):
(define-native (fib-rec-native (n int64) -> int64)
  (if (< n 2)
      n
      (+ (fib-rec-native (- n 1)) (fib-rec-native (- n 2)))))

(define-native (fib-iter-native (n int64) -> int64)
  (let (((a int64) 0) ((b int64) 1))
    (for (i 0 n)
      (let ((tmp (+ a b)))
        (setq a b b tmp)))
    a))

;; 3. Raw inline C++17 embedded directly inside Scheme (`define-native` + `c-inline`):
;;    (Scheme parameters/locals `n`, `a` are exposed in C++ as `v_n`, `v_a`.)
(define-native (fib-rec-cpp (n int64) -> int64)
  (c-inline
    "([](int64_t x) {
       struct S {
         static int64_t f(int64_t k) { return k < 2 ? k : f(k - 1) + f(k - 2); }
       };
       return S::f(x);
     })(v_n)"))

(define-native (fib-iter-cpp (n int64) -> int64)
  (let (((a int64) 0))
    (c-inline "
      int64_t b = 1;
      for (int64_t i = 0; i < v_n; ++i) {
        int64_t tmp = v_a + b;
        v_a = b;
        b = tmp;
      }")
    a))

(list (fib-rec 30) (fib-rec-native 30) (fib-rec-cpp 30))     ; => (832040 832040 832040)
(list (fib-iter 80) (fib-iter-native 80) (fib-iter-cpp 80))  ; => (23416728348467685 23416728348467685 23416728348467685)
```

On pure scalar loops and recursion, **LiTorch's Bytecode VM runs within ~0.9–1.0× of CPython 3.13**, while both **`define-native`** (transpiled Scheme) and **`c-inline`** (hand-written inline C++17) compile to equivalent `-O3 -march=native` machine code and run **45×–76× faster than Python 3.13**:

> **Benchmark hardware & toolchain:** Intel Core Ultra 7 268V (8 cores, x86_64 Linux 7.0), `g++ 15.2.0` (`-O3 -march=native`), Python 3.13.2. Median of 5 runs from [examples/core/bench_fib.scm](../examples/core/bench_fib.scm) vs [examples/core/bench_fib.py](../examples/core/bench_fib.py) (warm `.so` cache).

| Benchmark | Python 3.13.2 | LiTorch Bytecode VM | LiTorch `define-native` (C++17) | LiTorch `c-inline` (Raw C++17) |
| :--- | :---: | :---: | :---: | :---: |
| `fib-rec(30)` (naive recursion, 2.7M calls) | 51.7 ms | 57.6 ms (~0.90×) | **0.68 ms (76× faster)** | **0.76 ms (68× faster)** |
| `fib-iter(80) × 10,000` (800k loop iters) | 11.5 ms | 11.8 ms (~0.97×) | **0.24 ms (48× faster)** | **0.26 ms (45× faster)** |

### Variadic & Optional Arguments

Use a dotted rest parameter `(args . rest)` (just like Python's `*rest`) to accept arbitrary extra arguments, and `(apply fn arg-list)` to unpack a list into arguments (like Python's `fn(*args)`):

```scheme
;; Zero or more arguments:
(define (sum-all . nums)
  (fold-left + 0 nums))

(sum-all 1 2 3 4 5)                ; => 15
(apply sum-all '(10 20 30))        ; => 60

;; Required arguments + optional rest arguments:
(define (greet name . rest)
  (let ((punct (if (null? rest) "!" (car rest))))
    (string-append "Hello, " name punct)))

(greet "Alice")                    ; => "Hello, Alice!"
(greet "Alice" "?")                ; => "Hello, Alice?"

;; Keyword-option convention used across LiTorch libraries (alternating `'key val` pairs):
;; e.g. `(tensor-randn '(4 4) 'dtype 'float64 'requires-grad #t)`
```

---

## 9. Data Structures: Lists, Vectors, Dictionaries & Strings

Python uses `list` for almost everything. Scheme separates **linked lists** (immutable-style recursive chains, great for `map`/`filter`/`fold` and code) from **vectors** (O(1) mutable arrays, closest to Python `list`) and **dictionaries** (O(1) hash maps, like Python `dict`):

```scheme
;; ---- 1. Linked Lists ----
(define xs '(10 20 30 40))
(length xs)                                      ; => 4
(car xs)                                         ; => 10         (first element; alias `first`)
(cdr xs)                                         ; => (20 30 40) (tail; alias `rest`)
(cadr xs)                                        ; => 20         (second element)
(list-ref xs 2)                                  ; => 30         (0-based index)
(cons 5 xs)                                      ; => (5 10 20 30 40)
(append xs '(50 60))                             ; => (10 20 30 40 50 60)
(reverse xs)                                     ; => (40 30 20 10)
(range 5)                                        ; => (0 1 2 3 4)
(map (lambda (x) (* x 2)) xs)                    ; => (20 40 60 80)
(filter (lambda (x) (> x 20)) xs)                ; => (30 40)
(fold-left + 0 xs)                               ; => 100 (aliases: `foldl`, `reduce`)

;; ---- 2. Mutable O(1) Vectors (closest to Python mutable `list`) ----
(define v (vector 10 20 30))
(vector-length v)                                ; => 3
(vector-ref v 1)                                 ; => 20
(vector-set! v 1 99)                             ; mutate in place!
(vector->list v)                                 ; => (10 99 30)
(list->vector '(1 2 3))                          ; => #(1 2 3)

;; ---- 3. Hash Dictionaries (like Python `dict`) ----
(define cfg (make-dict 'model "resnet18" 'lr 0.001))
(dict-ref cfg 'lr)                               ; => 0.001
(dict-ref cfg 'momentum 0.9)                     ; => 0.9 (default if key missing)
(dict-set! cfg 'epochs 20)
cfg.lr                                           ; => 0.001 (dot-notation shorthand!)
(set! cfg.lr 0.0005)                             ; mutate key with dot notation!
(dict-has? cfg 'model)                           ; => #t
(dict-keys cfg)                                  ; => (epochs lr model)
(dict-delete! cfg 'epochs)

;; ---- 4. Strings ----
(define s "Hello, LiTorch!")
(string-length s)                                ; => 15
(string-ref s 0)                                 ; => #\H
(substring s 7 14)                               ; => "LiTorch"  (like Python `s[7:14]`)
(string-append "Py" "Torch")                     ; => "PyTorch"
(string-join '("a" "b" "c") ", ")                ; => "a, b, c"
(string=? "abc" "abc")                           ; => #t
(number->string 42)                              ; => "42"
(string->number "3.14")                          ; => 3.14
(symbol->string 'float32)                        ; => "float32"
(format "Epoch ~a/~a | loss=~a" 3 10 0.042)      ; => "Epoch 3/10 | loss=0.042"
```

---

## 10. Creating Tensors, Basic Operations & Tensor Arithmetic

PyTorch (`libtorch`) tensors are **first-class built-in values** in LiTorch — no import needed! You can call methods using Python-style dot notation (`t.shape`, `(t.reshape '(2 3))`) or classic Lisp message-passing (`(t 'shape)`, `(t 'reshape '(2 3))`).

```scheme
;; ---- Creating Tensors ----
(define a (tensor '((1.0 2.0 3.0) (4.0 5.0 6.0)) 'dtype 'float32))
(define z (tensor-zeros '(3 4)))
(define r (tensor-randn '(3 4) 'dtype 'float32))
(define l (tensor-linspace 0.0 1.0 5))           ; => [0.0, 0.25, 0.5, 0.75, 1.0]
(define I (tensor-eye 3))

;; ---- Inspecting Properties ----
a.shape                                          ; => (2 3)
a.dtype                                          ; => float32
a.device                                         ; => cpu
a.ndim                                           ; => 2
a.T.shape                                        ; => (3 2)

;; ---- Tensor Arithmetic & Broadcasting ----
;; Standard +, -, *, /, @ (matmul), ** work directly on tensors & scalars!
(define bias (tensor '(10.0 20.0 30.0)))
(+ a bias)                                       ; => ((11.0 22.0 33.0) (14.0 25.0 36.0))
(* a 2.0)                                        ; scale every element by 2.0
(@ a a.T)                                        ; matrix multiply (2x3) @ (3x2) -> (2x2)
{a @ a.T + 0.1 * (tensor-eye 2)}                 ; same with `{...}` infix!

;; ---- Reductions, Reshaping & Slicing ----
((a.sum) 'item)                                  ; => 21.0
(a.sum 1)                                        ; => [6.0, 15.0]  (along dim 1)
(a.mean 0 #t)                                    ; => [[2.5, 3.5, 4.5]] (keepdim = #t)
((tensor-cat (list a a) 0) 'shape)               ; => (4 3)
((tensor-stack (list a a) 0) 'shape)             ; => (2 2 3)

;; PyTorch/NumPy `[...]` bracket slicing:
(define M ((tensor-arange 24) 'reshape '(6 4)))
(M [1:4, :])                                     ; rows 1..3, all cols -> shape (3 4)
(M [::-1, -1])                                   ; last column reversed
(M [0, 3])                                       ; element at row 0, col 3

;; Moving to GPU / Accelerator (CUDA, Intel Arc XPU, Apple MPS, or CPU):
(define dev (cond ((torch-cuda-available?) 'cuda)
                  ((torch-xpu-available?)  'xpu)
                  ((torch-mps-available?)  'mps)
                  (else                    'cpu)))
(define a-dev (a.to dev))
```

---

## 11. Control Structures: Conditionals, Pattern Matching & Loops

### Conditionals (`if`, `when`, `unless`, `cond`, `case`, `match`)

```scheme
;; Single condition with two branches: (if test then-expr else-expr)
(define (sign x)
  (if (< x 0) -1 1))

;; Multi-statement one-branch conditionals (`when` / `unless` have an implicit `begin`):
(when (> lr 0.0)
  (println "Decaying LR from" lr)
  (set! lr (* lr 0.9)))

(unless (= batch-size 0)
  (println "Batch size OK"))

;; Multi-branch `if / elif / else` -> `cond`:
(define (grade score)
  (cond
    ((>= score 90) "A")
    ((>= score 80) "B")
    ((>= score 70) "C")
    (else          "F")))

;; Switch on constants -> `case`:
(define (dtype-bytes dt)
  (case dt
    ((float32 int32)    4)
    ((float64 int64)    8)
    ((float16 bfloat16) 2)
    (else               1)))

;; Short-circuit boolean operators (like Python `and` / `or` / `not`):
(and (> 5 2) (< 5 10))             ; => #t
(or #f "default")                  ; => "default"
(not #f)                           ; => #t

;; Algebraic pattern matching (`lib/match.scm` — even matches tensor shapes!):
(import "match")
(define (describe-val v)
  (match v
    ((tensor (b c h w)) (format "4D image batch ~ax~ax~ax~a" b c h w))
    ((list a b)         (format "pair (~a, ~a)" a b))
    (_                  (format "other: ~a" v))))
```

### Loops (`for`, `for*`, `while`, and Named `let`)

LiTorch gives you Python/Lush-familiar imperative loops **and** Scheme's O(1)-stack tail-recursive loops:

```scheme
;; 1. `for` — INCLUSIVE end: (for (i start end [step]) body...)
(define total 0)
(for (i 1 10)                      ; i = 1, 2, ..., 10
  (setq total (+ total i)))
total                              ; => 55

;; 2. `for*` — HALF-OPEN end (just like Python `for i in range(0, 5):`)
(for* (i 0 5)                      ; i = 0, 1, 2, 3, 4
  (display i) (display " "))
(newline)                          ; prints: 0 1 2 3 4

;; 3. `while` loop
(let ((x 1))
  (while (< x 1000)
    (setq x (* x 2)))
  x)                               ; => 1024

;; 4. Tail-recursive named `let` (compiled to an O(1)-stack jump loop!)
(let loop ((i 1) (acc 0))
  (if (> i 100)
      acc
      (loop (+ i 1) (+ acc i))))   ; => 5050
```

---

## 12. Defining Classes & Methods (`define-class` & Dot Notation)

LiTorch's OOP system maps 1-to-1 to Python classes, with single inheritance, `super`, callable instances (`call` ≈ `__call__`), and Python-like dot notation (`obj.field`, `(obj.method ...)`):

```scheme
(define-class Vec2 ()
  "A 2D Euclidean vector."
  (fields (x 0.0) (y 0.0))                 ; fields with optional defaults

  ;; Inside constructors & methods, `self` and all fields are directly in scope!
  (constructor (x0 y0)
    (setq x x0 y y0))

  (method (norm)
    (sqrt (+ (* x x) (* y y))))

  (method (scale k)
    (Vec2 (* x k) (* y k)))

  (method (call k)                         ; makes instances callable, like `__call__`!
    (self.scale k)))

(define v (Vec2 3.0 4.0))
(println (v.norm) ((v 2.0) 'norm))         ; => 5.0 10.0
(println v.x v.y)                          ; => 3.0 4.0
(set! v.x 6.0)                             ; mutate field directly

;; Inheritance with `super`:
(define-class LabeledVec2 (Vec2)
  (fields label)
  (constructor (lbl x0 y0)
    (super.init x0 y0)
    (setq label lbl))
  (method (describe)
    (format "~a = (~a, ~a) |len|=~a" label x y (self.norm))))

(define lv (LabeledVec2 "vel" 3.0 4.0))
(lv.describe)                              ; => "vel = (3.0, 4.0) |len|=5.0"
(is-a? lv Vec2)                            ; => #t (like Python `isinstance`)

;; You can also attach or redefine methods live on an existing class (hot-patching!):
(define-method (Vec2 dot other)
  (+ (* x other.x) (* y other.y)))
(v.dot (Vec2 1.0 2.0))                     ; => 14.0
```

---

## 13. Autograd: Every Expression & Function Is Differentiable!

Because PyTorch's reverse-mode automatic differentiation engine is built directly into LiTorch's tensor type, **any** Scheme expression, control-flow branch, loop, recursive function, or class method that operates on tensors with `'requires-grad #t` automatically builds a differentiable computation graph:

```scheme
;; 1. Differentiate a plain math expression: d/dx (x^3 + 2x) at x = 3 is 3*9 + 2 = 29
(define x (tensor '(3.0) 'requires-grad #t))
(define y {x**3 + 2.0 * x})
(y.backward!)
(println "dy/dx =" (x.grad.item))          ; => 29.0

;; 2. Differentiate through ANY Scheme function (even with loops & branches!):
(define (poly-eval coeffs x)
  "Horner's rule polynomial evaluation — 100% differentiable!"
  (fold-left (lambda (acc c) (+ (* acc x) c)) (tensor '(0.0)) coeffs))

(define x2 (tensor '(2.0) 'requires-grad #t))
(define p  (poly-eval '(1.0 3.0 5.0) x2))  ; x^2 + 3x + 5 -> derivative 2x + 3 = 7 at x=2
(p.backward!)
(println "dp/dx =" (x2.grad.item))         ; => 7.0

;; 3. Higher-order derivatives via `autograd-grad` (`create-graph? = #t`):
(define x3 (tensor '(2.0) 'requires-grad #t))
(define f  {x3**4})                        ; f(x) = x^4, f'(x) = 4x^3, f''(x) = 12x^2 = 48
(define df  (car (autograd-grad (list f)  (list x3) '() #t #t)))
(define d2f (car (autograd-grad (list df) (list x3))))
(println "f'(2) =" (df.item) "  f''(2) =" (d2f.item))  ; => 32.0  48.0

;; 4. End-to-end differentiable class + AdamW optimization loop:
(define-class Affine1D ()
  (fields w b)
  (constructor ()
    (setq w (tensor '(0.0) 'requires-grad #t)
          b (tensor '(0.0) 'requires-grad #t)))
  (method (parameters) (list w b))
  (method (call x) {w * x + b}))

(define X      (tensor-linspace -2.0 2.0 50))
(define Y-true (+ (* 2.5 X) -1.0 (* 0.05 (tensor-randn '(50)))))
(define model  (Affine1D))
(define opt    (optim-adamw (model.parameters) 0.1))

(for (epoch 1 100)
  (opt.zero-grad!)
  (let ((loss (nn-mse-loss (model X) Y-true)))
    (loss.backward!)
    (opt.step!)))

(no-grad
  (println (format "Learned w=~a (true 2.5), b=~a (true -1.0)"
                   (model.w.item) (model.b.item))))
```

> **Tip:** Just like PyTorch, wrap inference or manual parameter updates in `(no-grad ...)` so no graph is constructed, call `(opt.zero-grad!)` before `(loss.backward!)`, and use `(autograd-function fwd bwd)` whenever you want a custom backward rule in Scheme.

---

## 14. Basic I/O: Console, Files, Tensors & CLI Arguments

```scheme
;; ---- Console Output ----
(println "Epoch" 1 "loss =" 0.042)         ; space-separated + newline (like Python `print`)
(display "no newline ")                    ; human-readable without newline
(write "with quotes")                      ; repr with quotes: "with quotes"
(newline)

;; ---- Text File I/O ----
(write-file "/tmp/hello.txt" "line 1\nline 2\n")
(file-exists? "/tmp/hello.txt")            ; => #t
(define txt (read-file "/tmp/hello.txt"))

;; ---- Native Binary Tensor I/O ----
(tensor-save (tensor '((1.0 2.0) (3.0 4.0))) "/tmp/mat.pt")
(define m (tensor-load "/tmp/mat.pt"))

;; ---- Directories, Environment & CLI Arguments ----
(mkdir-p "/tmp/my_run/checkpoints")
(getenv "HOME")                            ; => "/home/yourname"
(when (member "--cpu" *args*)              ; `*args*` holds CLI arguments
  (println "CPU mode requested"))

;; ---- Full POSIX, Path, JSON/CSV & Lisp Shell Pipelines (`packages/os`) ----
(import "os" as 'os)
(println "CWD:" (os.pwd) "Files:" (os.ls "examples/core"))
```

---

## 15. Python / PyTorch ↔ LiTorch Correspondence Table

Bookmark this table as your instant cheat sheet when moving between Python/PyTorch and LiTorch:

| Concept | Python / PyTorch | LiTorch |
| :--- | :--- | :--- |
| **Core Syntax** | | |
| Comment | `# comment` | `; comment` or `#| block |#` |
| Booleans | `True`, `False` | `#t`, `#f` *(only `#f` is falsy!)* |
| Variable / Mutate | `x = 1; x = 2` | `(define x 1)` / `(set! x 2)` / `(setq a 1 b 2)` |
| Local block | `a = 3; b = a * 2` | `(let* ((a 3) (b (* a 2))) ...)` |
| Function | `def f(x, y): return x + y` | `(define (f x y) (+ x y))` |
| Lambda | `lambda x: x * x` | `(lambda (x) (* x x))` |
| Variadic args | `def f(a, *rest): ...` | `(define (f a . rest) ...)` |
| Unpack call | `f(*args)` | `(apply f args)` |
| Arithmetic | `2 * (3 + 4)` | `(* 2 (+ 3 4))` or `{2 * (3 + 4)}` |
| Conditional | `a if c else b` | `(if c a b)` |
| `if / elif / else` | `if ... elif ... else` | `(cond (c1 e1) (c2 e2) (else e3))` |
| Loop `0..n-1` | `for i in range(n): ...` | `(for* (i 0 n) ...)` *(or `(for (i 0 (- n 1)) ...)`)* |
| `while` loop | `while cond: ...` | `(while cond ...)` |
| Exceptions | `try: ... except Exception as e:` | `(try ... (catch e ...))` |
| Print / Format | `print(f"x={x}")` | `(println (format "x=~a" x))` |
| Import | `import nnlib as nn` | `(import "nnlib" as 'nn)` |
| **Collections & OOP** | | |
| List literal | `[1, 2, 3]` | `'(1 2 3)` or `(list 1 2 3)` |
| Mutable O(1) array | `[1, 2, 3]` | `(vector 1 2 3)` (`vector-ref` / `vector-set!`) |
| Dictionary | `{"a": 1}` | `(make-dict 'a 1)` (`d.a` / `dict-ref` / `dict-set!`) |
| Class / Inheritance | `class Sub(Base): ...` | `(define-class Sub (Base) ...)` |
| Method / Field | `obj.foo(x)`, `obj.x` | `(obj.foo x)` / `(obj 'foo x)`, `obj.x` |
| `isinstance` | `isinstance(obj, Cls)` | `(is-a? obj Cls)` |
| **PyTorch Tensors & DL** | | |
| Create tensor | `torch.tensor([[1., 2.]])` | `(tensor '((1.0 2.0)))` |
| Random / Zeros | `torch.randn(4, 8)` / `zeros(3, 3)` | `(tensor-randn '(4 8))` / `(tensor-zeros '(3 3))` |
| Properties | `x.shape`, `x.dtype`, `x.device` | `x.shape`, `x.dtype`, `x.device` |
| Move device | `x.to("cuda")` / `x.to("xpu")` | `(x.to 'cuda)` / `(x.to 'xpu)` |
| Slicing | `x[1:4, ::-1]`, `x[..., -1]` | `(x [1:4, ::-1])`, `(x [..., -1])` |
| Matmul + bias | `W @ x + b` | `{W @ x + b}` or `(+ (@ W x) b)` |
| Autograd flag | `requires_grad=True` | `'requires-grad #t` |
| Backward / Grad | `loss.backward()`, `w.grad` | `(loss.backward!)`, `w.grad` |
| Disable grad | `with torch.no_grad(): ...` | `(no-grad ...)` |
| Optimizer | `torch.optim.AdamW(p, lr=1e-3)` | `(optim-adamw p 1e-3)` |
| Step / Zero grad | `opt.zero_grad(); opt.step()` | `(opt.zero-grad!) (opt.step!)` |
| `nn.Module` | `class Net(nn.Module): ...` | `(define-class Net (Module) ... (method (submodules) ...))` |
| Breakpoint | `breakpoint()` (`pdb`) | `(break)` or `Ctrl-C` (full live REPL in local scope!) |

---

## 16. Converting Python / PyTorch to LiTorch with the Transpiler

Already have PyTorch models or scripts in Python? LiTorch includes **100% local, offline AST transpilers** (`packages/translate` & `scripts/torch2litorch.py` / `scripts/litorch2torch`) that translate Python/PyTorch code directly into idiomatic LiTorch (and back!) — no internet or LLM required!

### 16.1 From the Command Line

```bash
# Convert any Python/PyTorch script to LiTorch Scheme:
python3 scripts/torch2litorch.py my_model.py -o my_model.scm

# Export a live torch.nn.Module + weights via torch.fx + .safetensors:
python3 scripts/fx2litorch.py --module my_pkg:MyNet --shape 1,3,224,224 -o my_net.scm

# Translate LiTorch back to Python/PyTorch:
./scripts/litorch2torch my_model.scm -o my_model_out.py
```

### 16.2 Live Inside the REPL (`(import "translate")`)

```scheme
(import "translate")

;; Convert Python/PyTorch source into LiTorch S-expressions:
(println (torch->litorch "
import torch
import torch.nn as nn

class ResidualMLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(x)))
"))

;; Or translate AND evaluate Python/PyTorch immediately in the running LiTorch session:
(eval-pytorch "x = torch.linspace(0, 3.14159, 5)\ny = torch.sin(x)")
```

### 16.3 Inside the LiTorch IDE (`Translate...`)

Click **Translate...** in the LiTorch IDE toolbar to paste Python/PyTorch (or C/C++, Julia, MATLAB, or plain English!) on the left, inspect the highlighted LiTorch translation on the right, and click **Insert & Eval**:

![LiTorch IDE Translator — Offline PyTorch to LiTorch AST translation side-by-side](assets/litorch-ide-translator-01.png)

![LiTorch IDE Translator — Source selector supporting offline Python/PyTorch AST and LLM/DWIM modes](assets/litorch-ide-translator-02.png)

See [docs/translators.md](translators.md) for full details.

---

## 17. DWIM ("Do What I Mean") Natural-Language Synthesis

LiTorch's `packages/dwim` package provides a **compile-time macro** `(dwim "...")` that turns plain-English instructions directly into real, VM-compiled LiTorch code!

Because `dwim` runs as a homoiconic macro, it automatically inspects your **enclosing function name, parameter names, and local variables** (`%compile-context`), synthesizes idiomatic Scheme code, caches the resulting AST on disk (`.litorch_dwim_cache/` so subsequent runs are instantaneous and 0-cost), and compiles it into your function:

```scheme
(import "dwim")

;; Describe the body in plain English — DWIM sees `n` and synthesizes an iterative loop!
(define (fibo n)
  (dwim "return the n-th Fibonacci number using an iterative loop"))

;; Or combine with any installed LiTorch package:
(define (f x) (* x x))
(dwim "using the `plot` package, plot function `f` on [-5, 5]")

;; Inspect the generated Scheme code without executing it:
(dwim-expand "sort a list of numbers in descending order")
```

See [docs/translators.md](translators.md) for configuring the backend (`agy login`, local Ollama, or custom providers) and caching options (`(dwim-clear-cache!)`).

---

## 18. Homoiconicity (Code Is Data) & Macros (`define-macro`)

In Python, syntax is fixed by the parser — you cannot invent new control-flow keywords or declarative model-building blocks without fragile AST hacks.

In Lisp/Scheme, **code IS a nested list** (*homoiconicity*): the expression `(+ 1 (* 2 3))` has the exact same representation as the data list `'(+ 1 (* 2 3))`. A **macro** (`define-macro`) is simply a Scheme function that runs at **compile time**, takes *unevaluated* code lists as arguments, and returns a new code list for LiTorch to compile!

Use **quasiquote** (backtick `` ` ``) as a code template, **unquote** (`,expr`) to splice a single computed value, and **unquote-splicing** (`,@list-expr`) to splice a list of forms:

```scheme
;; Example 1: Build your own `my-unless` control structure in 3 lines!
(define-macro (my-unless cond-expr . body)
  `(if (not ,cond-expr)
       (begin ,@body)
       #f))

(my-unless (= 2 3)
  (println "2 is not 3!"))

;; Example 2: A compile-time neural-architecture DSL macro!
(import "nnlib")

(define-macro (define-mlp name dims . opts)
  (let* ((act (if (null? opts) 'GELU (car opts)))
         (layers
           (let loop ((ds dims) (acc '()))
             (if (or (null? ds) (null? (cdr ds)))
                 (reverse acc)
                 (let ((lin   `(Linear ,(car ds) ,(cadr ds)))
                       (last? (null? (cddr ds))))
                   (loop (cdr ds)
                         (if last? (cons lin acc) (cons (list act) (cons lin acc)))))))))
    `(define-class ,name (Module)
       (fields net)
       (constructor () (setq net (Sequential ,@layers)))
       (method (submodules) (list net))
       (method (forward x) (net x)))))

;; One declarative line expands into a complete PyTorch Module class at compile time!
(define-mlp Classifier (784 256 128 10) GELU)
(define clf (Classifier))
(println "Params:" (clf.num-parameters) "Out:" ((clf (tensor-randn '(4 784))) 'shape))
```

In fact, much of LiTorch itself is built on macros: `{W @ x + b}` (`lib/infix.scm`), `[1:4, ::-1]` slicing, `for`/`for*`/`while`, `no-grad`, `dwim`, and even the **Homoiconic Deep Learning Compiler Suite** (`packages/dl_opt`, `packages/shape_verify`, `packages/ad_compile`) which algebraically optimizes, Z3-verifies, and fuses neural nets by transforming their S-expressions directly! See [docs/homoiconicity_autograd.md](homoiconicity_autograd.md).

---

## 19. LiTorch Is Its Own Debugger: Breakpoints (`(break)`) & `Ctrl-C`

In Python, pressing `Ctrl-C` during a training run throws `KeyboardInterrupt`, unwinding and **destroying** your call stack and local variables; even `pdb` gives you a restricted prompt separate from the full REPL.

In LiTorch, **the language itself is its own debugger**:
- Drop `(break)` (or `(break "message")`) anywhere in your code — e.g. conditionally when a loss spikes or turns NaN!
- Or press **`Ctrl-C`** at any moment during a long loop!

Execution pauses **in place** without losing a single local variable or tensor, and drops you into a full **`break[1]>` REPL inside the exact lexical frame where execution paused**:

```scheme
(define (train-debug n)
  (let ((acc 0) (lr 0.01))
    (for (step 1 n)
      (setq acc (+ acc step))
      (when (= step 5)
        (break "paused at step 5")))      ; opens a live break[1]> REPL right here!
    (list acc lr)))
```

Inside `break[1]>` you have the **entire LiTorch language** plus debugger commands:

```scheme
break[1]> step                ; => 5       (inspect any local variable or tensor!)
break[1]> acc                 ; => 15
break[1]> :locals             ; list all local variables in the current frame
break[1]> :bt                 ; print the full Scheme call stack backtrace
break[1]> :up                 ; move up to inspect the caller's lexical frame (`:down` moves back)
break[1]> (setq lr 0.001)     ; mutate live local variables mid-run!
break[1]> :c                  ; continue execution right where it paused! (or `(continue val)`)
break[1]> :abort              ; abort back to top-level `litorch>`
```

You can even redefine a buggy method with `(define-method ...)` while paused at `break[1]>`, then type `:c` to resume training without losing your weights!

---

## 20. Errors & Exceptions (`try` / `catch` / `error`)

Raise an error with `(error "message" [detail ...])` and recover from any runtime, PyTorch, or file-I/O error with `(try body... (catch err handler...))` (the direct equivalent of Python's `try / except Exception as err:`):

```scheme
(define (safe-div a b)
  (if (= b 0)
      (error "safe-div: division by zero" a)
      (/ a b)))

(try
  (safe-div 10 0)
  (catch err
    (println "Caught error:" err)
    0.0))                          ; => 0.0 (handler's last expression is returned)

;; Handy for optional files or shape checks:
(define config-text
  (try (read-file "config.scm")
       (catch _ "()")))
```

---

## 21. Basic Graphics, Scientific Plotting & Interactive Live GUIs

Unlike Python (where `app.exec()` or `plt.show()` freezes your prompt), **LiTorch multiplexes Qt 6 GUI events concurrently with the live REPL** — windows stay animated and clickable while you keep evaluating expressions!

### 21.1 Interactive Qt 6 GUI & 2D Canvas (`packages/gui`)

```scheme
(import "gui" as 'gui)

(define win (gui.Window "Live LiTorch GUI — Sine Wave Explorer" 520 380))
(define cv  (gui.Canvas 496 260))
(define lbl (gui.Label "Frequency: 3.0 Hz"))
(define sld (gui.Slider 10 80 30))            ; range 10..80 (1.0..8.0 Hz), initial 30
(define btn (gui.Button "Reset"))

(define (draw-wave! freq)
  (cv 'clear "#0f172a")
  (cv 'draw-line 0 130 496 130 "#334155" 1.0)
  (let ((pts (let loop ((i 0) (acc '()))
               (if (> i 496) (reverse acc)
                   (let ((y (- 130.0 (* 95.0 (sin (* (/ i 496.0) 6.283185 freq))))))
                     (loop (+ i 2) (cons (list i y) acc)))))))
    (cv 'draw-polyline pts "#38bdf8" 2.5))
  (cv 'draw-text 12 22 (format "y(t) = sin(2*pi*~a*t)  — REPL stays live!" freq) "#e2e8f0" 11.0)
  (cv 'update!))

(sld 'on-change (lambda (v)
                  (let ((f (/ v 10.0)))
                    (lbl 'set-text! (format "Frequency: ~a Hz" f))
                    (draw-wave! f))))
(btn 'on-click  (lambda () (sld 'set-value! 30)))

(define lay (gui.VBox cv lbl (gui.HBox sld btn)))
(lay 'set-spacing! 8) (lay 'set-margins! 12)
(win 'set-layout! lay)
(draw-wave! 3.0)
(win 'show)
;; In the interactive REPL, your prompt returns immediately — try `(sld 'set-value! 65)`!
;; In a standalone script, end with: `((gui.Application) 'run)`
```

![Live non-blocking Qt 6 GUI Canvas + Slider + Button created in LiTorch](assets/tutorial-gui-demo.png)

### 21.2 Matplotlib-Style Scientific Plotting (`packages/plot`)

If you know `matplotlib.pyplot`, `packages/plot` (`(import "plot" as 'plt)`) uses the exact same API (`subplots`, `plot`, `scatter`, `hist`, `contourf`, `quiver`, `heatmap`, `plot-surface`, `colorbar`, `set-aspect! 'equal`, `savefig` to PNG or pure vector SVG, and interactive Qt 6 viewer with live zoom/pan/sliders):

```scheme
(import "plot" as 'plt)

(define x (tensor-linspace 0.0 6.283 160))
(plt.use-style 'seaborn)
(plt.figure 'figsize '(8 4.8))
(plt.plot x (sin x) "b-"  'lw 2.4 'label "sin(x)")
(plt.plot x (cos x) "r--" 'lw 2.0 'label "cos(x)")
(plt.title "Trigonometric Curves in LiTorch")
(plt.xlabel "x (radians)")
(plt.ylabel "y")
(plt.legend 'loc 'upper-right)
(plt.savefig "waves.png")          ; or "waves.svg" (pure vector SVG!)
(plt.show)                         ; interactive Qt 6 viewer
```

Run `./litorch examples/gui-plotting/plot_gallery_demo.scm` to see the full 2×3 gallery:

![LiTorch Matplotlib-style 2x3 Scientific Plotting Gallery](assets/tutorial-plot-gallery.png)

---

## 22. Native Compiled Functions (`define-native`) & Inline C/C++17 (`c-inline`)

In Python + PyTorch, dropping to C++ for a tight loop, custom data parser, or DSP filter means leaving Python for `setup.py`, `pybind11`, and `CMake`.

In LiTorch (inspired by **Lush**), **Scheme and bare-metal C++17 live side by side in the same `.scm` file — even inside the same function**:
- Annotate argument & return types with **`define-native`** (`int64`, `int32`, `float64`/`double`, `float32`/`float`, `bool`, `void`, `string`, `pointer`, `f32*`, `f64*`, `i64*`, `tensor`).
- LiTorch transpiles the function to C++17, compiles it with `g++ -O3 -march=native -shared`, caches the `.so` by content hash in `build/native_cache/`, and loads it automatically into your live session.
- Inspect the generated C++17 anytime with `(c-source my-fn)`.

### 22.1 Typed Native Functions & Zero-Copy Tensor Loops

```scheme
;; 1. Pure numeric loop compiled to native C++17:
(define-native (sum-squares (n int64) -> int64)
  "Compute sum_{i=0}^{n-1} i^2 in compiled C++17."
  (let (((acc int64) 0))
    (for (i 0 n)
      (setq acc (+ acc (* i i))))
    acc))

(sum-squares 1000000)
(c-source sum-squares)             ; view the generated C++17 source!

;; 2. Zero-copy raw float* loop directly over PyTorch Tensors:
(define-native (native-saxpy! (a float32) (x tensor) (y tensor) -> void)
  "In-place y[i] += a * x[i] on contiguous float32 PyTorch tensors."
  (let ((px (tensor-data-f32 x))
        (py (tensor-data-f32 y))
        (n  (tensor-numel x)))
    (for (i 0 n)
      (aset! py i (+ (aref py i) (* a (aref px i)))))))

(define u (tensor '(1.0 2.0 3.0 4.0) 'dtype 'float32))
(define v (tensor '(10.0 20.0 30.0 40.0) 'dtype 'float32))
(native-saxpy! 2.0 u v)            ; v is now (12.0 24.0 36.0 48.0)
```

### 22.2 Interspersing Raw C/C++17 Code Inside Scheme Functions (`c-inline`)

Drop raw C++17 — calling `libtorch` ATen C++, STL containers, POSIX syscalls, or CPU intrinsics — right inside `define-native` using `(c-inline "...")`. Every Scheme parameter `foo-bar` is automatically bound as C++ variable `v_foo_bar`:

```scheme
;; GCC bit-count intrinsic in one line:
(define-native (popcount64 (x int64) -> int64)
  (c-inline "__builtin_popcountll(static_cast<unsigned long long>(v_x))"))

(popcount64 255)                   ; => 8

;; Direct libtorch ATen C++17 inside a Scheme function:
(define-native (cpp-l2-norm-rows (mat tensor) -> tensor)
  "Normalize each row of a 2D float32 tensor using direct libtorch C++17."
  (c-inline
    "[&]() -> torch::Tensor {
       auto m = v_mat.contiguous().to(torch::kFloat32);
       auto norms = m.norm(2, /*dim=*/-1, /*keepdim=*/true).clamp_min(1e-8);
       return m / norms;
     }()"))

(cpp-l2-norm-rows (tensor '((3.0 4.0) (0.0 5.0))))  ; => ((0.6 0.8) (0.0 1.0))
```

### 22.3 Measured Speedup Numbers

Running `./litorch examples/core/bench_fib.scm` alongside `python3 examples/core/bench_fib.py` (median of 5 runs on **Intel Core Ultra 7 268V**, 8 cores, x86_64 Linux 7.0, `g++ 15.2.0 -O3 -march=native`, Python 3.13.2, warm `.so` cache):

| Benchmark | Python 3.13.2 | LiTorch Bytecode VM | LiTorch `define-native` (C++17) | LiTorch `c-inline` (Raw C++17) | Speedup vs Python (`define-native` / `c-inline`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fib-rec(30)` (2.7M recursive calls) | 51.7 ms | 57.6 ms | **0.68 ms** | **0.76 ms** | **76× / 68×** |
| `fib-iter(80) × 10,000` (800k iters) | 11.5 ms | 11.8 ms | **0.24 ms** | **0.26 ms** | **48× / 45×** |

Real-world parts of LiTorch itself — including the MNIST loader ([data_mnist.scm](../lib/nnlib/data_mnist.scm)), streaming ImageNet-1k Parquet reader ([data_imagenet.scm](../lib/nnlib/data_imagenet.scm)), and zero-dependency Hugging Face `.safetensors` loader ([hub.scm](../lib/nnlib/hub.scm)) — are written directly in `.scm` files with `define-native` + `c-inline`. See [docs/compiler.md](compiler.md).

---

## 23. Foreign Function Interface (FFI)

Call any C shared library (`.so` / `.dylib`) dynamically at runtime via `libffi` — including passing **Scheme closures as C function-pointer callbacks**, passing **zero-copy PyTorch tensor pointers** to C, and loading C++ `torch::Tensor` extensions (see [examples/core/ffi_demo.scm](../examples/core/ffi_demo.scm) and [docs/ffi.md](ffi.md)):

```scheme
;; 1. Bind C functions from libm (signature: `(ffi-fn lib "name" ret-type '(arg-types...))`)
(define libm    (ffi-open "libm.so.6"))
(define c-hypot (ffi-fn libm "hypot" 'double '(double double)))
(c-hypot 3.0 4.0)                              ; => 5.0

;; 2. Pass a Scheme closure as a C callback to libc `qsort`!
(define libc    (ffi-open "libc.so.6"))
(define c-qsort (ffi-fn libc "qsort" 'void '(pointer size_t size_t pointer)))
(define buf     (ffi-alloc (* 4 (ffi-sizeof 'int32))))
(for* (i 0 4) (ffi-poke! buf 'int32 (list-ref '(42 7 99 -3) i) (* i 4)))

(define cmp-cb
  (ffi-callback 'int32 '(pointer pointer)
    (lambda (pa pb)
      (let ((a (ffi-peek pa 'int32)) (b (ffi-peek pb 'int32)))
        (cond ((< a b) -1) ((> a b) 1) (else 0))))))

(c-qsort buf 4 4 cmp-cb)
(map (lambda (i) (ffi-peek buf 'int32 (* i 4))) '(0 1 2 3))  ; => (-3 7 42 99)

;; 3. Zero-copy PyTorch Tensor data pointer -> C function, OR native C++ Tensor extension:
(ffi-load-extension "build/libcpp_ext_sample.so")
(cpp-l2-normalize (tensor '(3.0 4.0)))         ; => (0.6 0.8)
```

---

# Part II — Deep Learning with PyTorch in LiTorch

## 24. The Neural Network Library (`lib/nnlib` — `torch.nn` in LiTorch)

Import the neural network library with `(import "nnlib")` (or `(import "nnlib" as 'nn)`). Every layer inherits from `Module` and is directly callable just like `torch.nn.Module`.

### `torch.nn` → `lib/nnlib` Quick Reference

| PyTorch (`torch.nn` / `F`) | LiTorch (`lib/nnlib`) |
| :--- | :--- |
| `nn.Module` | `Module` |
| `nn.Sequential(l1, l2, ...)` | `(Sequential l1 l2 ...)` |
| `nn.ModuleList([...])` | `(ModuleList l1 l2 ...)` |
| `nn.Linear(in_f, out_f, bias=True)` | `(Linear in-f out-f ['bias #t] ['device dev])` |
| `nn.Conv2d(ic, oc, k, stride=1, padding=0)` | `(Conv2d ic oc k [stride] [padding] ['groups 1] ['bias #t])` |
| `nn.Conv1d` / `nn.Conv3d` / `nn.ConvTranspose2d` | `Conv1d`, `Conv3d`, `ConvTranspose2d` |
| `nn.BatchNorm2d(c)` / `nn.LayerNorm(d)` / `nn.RMSNorm(d)` | `(BatchNorm2d c)`, `(LayerNorm d)`, `(RMSNorm d)`, `(GroupNorm g c)` |
| `nn.ReLU()` / `nn.GELU()` / `nn.SiLU()` / `nn.Dropout(p)` | `(ReLU)`, `(GELU)`, `(SiLU)`, `(Dropout p)`, `(Flatten)` |
| `nn.MaxPool2d(k)` / `nn.AdaptiveAvgPool2d((1, 1))` | `(MaxPool2d k)`, `(AvgPool2d k)`, `(AdaptiveAvgPool2d '(1 1))` |
| `nn.Embedding(vocab, dim)` | `(Embedding vocab dim)` |
| `nn.MultiheadAttention(d, h)` | `(MultiHeadAttention d h)`, `(CausalSelfAttention d h)` |
| `nn.TransformerEncoderLayer` | `(TransformerEncoderBlock d h)`, `(TransformerBlock d h)` |
| `F.cross_entropy(logits, y)` / `F.mse_loss(p, y)` | `(nn-cross-entropy logits y)` / `(nn-mse-loss p y)` |
| `model.parameters()` / `model.to(dev)` | `(model.parameters)` / `(model.to! dev)` |
| `model.train()` / `model.eval()` | `(model.train!)` / `(model.eval!)` |
| `torch.save(model.state_dict(), dir)` | `(model.save-weights! dir)` / `(model.load-weights! dir)` |

### Writing a Custom `Module`: PyTorch Python vs LiTorch

The **only** extra line compared to Python PyTorch is declaring `(method (submodules) ...)` so `(net.parameters)`, `(net.to! dev)`, `(net.train!)`, `(net.eval!)`, and `(net.save-weights! dir)` automatically recurse through all child modules:

**PyTorch (Python):**
```python
class SmallCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        self.classifier = nn.Linear(32, num_classes)
    def forward(self, x):
        return self.classifier(self.features(x))
```

**LiTorch:**
```scheme
(import "nnlib" as 'nn)

(define-class SmallCNN (nn.Module)
  (fields features classifier)
  (constructor (num-classes)
    (setq features
          (nn.Sequential
            (nn.Conv2d 1 16 3 1 1) (nn.BatchNorm2d 16) (nn.ReLU) (nn.MaxPool2d 2)
            (nn.Conv2d 16 32 3 1 1) (nn.BatchNorm2d 32) (nn.ReLU) (nn.AdaptiveAvgPool2d '(1 1))
            (nn.Flatten))
          classifier (nn.Linear 32 num-classes)))
  (method (submodules) (list features classifier))
  (method (forward x)  (classifier (features x))))

(define dev (if (torch-xpu-available?) 'xpu 'cpu))
(define net (SmallCNN 10))
(net.to! dev)
(println "Params:" (net.num-parameters) "Head shape:" net.classifier.weight.shape)

(define X       (tensor-randn '(64 1 28 28)))
(define Y       (tensor-randint 0 10 '(64) 'dtype 'int64))
(define loader  (nn.DataLoader X Y 'batch-size 16 'shuffle #t 'device dev))
(define trainer (nn.Trainer net 'optimizer "AdamW" 'lr 0.003))
(trainer.fit! loader 3)

(net.eval!)
(net.save-weights! "/tmp/small_cnn_ckpt")
```

```bash
./litorch examples/deep-learning/mlp_xor.scm                # 2-layer PyTorch MLP on XOR
./litorch examples/deep-learning/lenet_mnist.scm            # Minimalist LeNet-5 on MNIST
./litorch examples/deep-learning/lenet_mnist_gui.scm --run  # Interactive Qt 6 MNIST dashboard + XPU/OpenVINO
./litorch examples/deep-learning/gpt2_text.scm              # Mini GPT-2 causal Transformer on text
```

---

## 25. Vision Model Zoo, ImageNet-1k & Hugging Face `.safetensors`

`lib/nnlib/models.scm` includes `ResNet18/34/50/101`, `ResNeXt50/101`, `ConvNeXtTiny/Small/Base`, `ViTTiny/Small/Base`, `MobileNetV2`, `VGG11/16`, `UNet`, and `MLPMixer`. `lib/nnlib/hub.scm` ships a zero-dependency C++17 `.safetensors` reader (`safetensors-load`) and pretrained ImageNet-1k loaders (`(hf-list-pretrained)`):

```scheme
(import "nnlib")

(define dev (if (torch-xpu-available?) 'xpu 'cpu))
(define cnx (hf-load-pretrained 'convnext-tiny 'device dev)) ; ~81.6% ImageNet-1k Top-1
(define vit (hf-load-pretrained 'vit-tiny      'device dev)) ; ~77.7% ImageNet-1k Top-1

;; Transfer learning: keep pretrained backbone, swap head to 10 classes
(define ft  (hf-load-pretrained 'resnet18 'num-classes 10 'device dev 'eval? #f))
```

```bash
./litorch examples/deep-learning/imagenet_train.scm --model convnext-tiny --pretrained --eval-only --max-val 500
./litorch examples/deep-learning/imagenet_retrieval_demo.scm --model resnet18 --num-classes 20 --max-samples 500
```

---

## 26. Custom Differentiable C++17 Kernels (`define-native-autograd`)

Write both a fused C++17 **forward** AND **backward** pass in one self-contained Scheme form — registered directly as a native `torch::autograd::Function` with zero interpreter callbacks during backpropagation:

```scheme
(define-native-autograd (fast-swish (x tensor) (beta float64) -> tensor)
  "Custom C++17 SiLU/Swish kernel: y = x * sigmoid(beta * x), fully differentiable."
  (save x)
  (forward
    (let* ((xc  (tensor-contiguous x))
           (n   (tensor-numel xc))
           (out (tensor-empty-like xc))
           (px  (tensor-data-f32 xc))
           (po  (tensor-data-f32 out)))
      (for (i 0 n)
        (let* ((v (aref px i))
               (s (/ (float32 1.0) (+ (float32 1.0) (exp (- (* (float32 beta) v)))))))
          (aset! po i (* v s))))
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
        (let* ((v  (aref px i))
               (bv (* (float32 beta) v))
               (s  (/ (float32 1.0) (+ (float32 1.0) (exp (- bv)))))
               (ds (* s (+ (float32 1.0) (* bv (- (float32 1.0) s))))))
          (aset! po i (* (aref pg i) ds))))
      gx)))

(let* ((x (tensor '(-1.0 0.0 2.0) 'dtype 'float32 'requires-grad #t))
       (y (fast-swish x 1.0)))
  ((y.sum) 'backward!)
  (println "y =" y "  grad =" x.grad))
```

---

# Part III — Modern AI & Interactive Scientific Systems

## 27. Energy-Based Models, Diffusion/Flow Matching, Fixed-Point RBP/DEQ & JEPA

LiTorch provides a unified suite of energy-based, vector-field, implicit dynamical, and world-model architectures:

1. **Scalar Energy-Based Models (`lib/nnlib/ebm.scm`)**: Modular `EBM`, `Inferencer` (`GDInfer`, `AdamInfer`, `LangevinInfer`, `DiscreteInfer`, `CEMInfer`), and `EBMLoss` (`ContrastiveDivergenceLoss`, `GibbsNLLLoss`, `HingeLoss`).
2. **Diffusion, Flow Matching, Consistency & DAE (`packages/diffusion`)**: Unifies scalar EBMs (`EnergyGradientEBM`, `DenoisingScoreMatchingLoss`, `SlicedScoreMatchingLoss`) with direct vector-field models (`DenoisingAutoencoder`, `ScoreModel`, `DDPM`/`DDIM`, `EDMDiffusion`, `FlowMatching` OT-CFM/Reflow/`log-prob`, `ConsistencyModel`). See [docs/diffusion.md](diffusion.md).

![Interactive Diffusion, Flow Matching & EBM Vector-Field Studio with Drawing Pad](assets/tutorial-diffusion-studio.png)

3. **Implicit Fixed-Point Dynamics & $O(1)$-Memory RBP (`packages/fixedpoint`)**: Trains general non-conservative dynamical systems solely through their fixed points $z^* = f_\theta(z^*, x)$ without BPTT (`AlmeidaPinedaRNN`, `DEQLayer`, `MonotoneDEQ`, `AttractorMemory`, Brandon Amos `ImplicitOptLayer`, `EnergyFixedPoint`). See [docs/fixedpoint.md](fixedpoint.md).

![Interactive Fixed-Point Attractor & Basins-of-Attraction Studio](assets/tutorial-fixedpoint-studio.png)

4. **JEPA World Models (`packages/jepa`)**, **Open-Weights Foundation Models (`litorch-modelzoo`)**, and **Reinforcement Learning (`litorch-sim`)**:

```bash
# Core bundled demos:
./litorch examples/deep-learning/ebm_demo.scm              # Live Qt 6 EBM energy landscape
./litorch examples/deep-learning/diffusion_gui_demo.scm    # Interactive Drawing Pad + 6 Diffusion/Flow models
./litorch examples/deep-learning/fixedpoint_gui_demo.scm   # Interactive Non-Conservative Attractor Studio
./litorch examples/deep-learning/jepa_world_model_demo.scm # JEPA Hierarchy & Slow-SVReg showcase

# After installing sibling packages (`./lipip install llm rl`):
./litorch local/examples/llm/llm_chatbot_demo.scm          # Local streaming Qwen3-0.6B chatbot
./litorch local/examples/rl/rl_gui_demo.scm                # Interactive Qt 6 Reinforcement Learning Studio
```

---

## 28. Numerical Optimization, Meta FAISS & Differentiable Associative Memory

### Second-Order & Quasi-Newton Optimization (`optim`, from `litorch-math`)

Install via `./lipip install optim`. Provides Strong-Wolfe & Armijo line searches, `linear-cg`, 5 nonlinear CG variants, `BFGS`, `LBFGS`, matrix-free `NewtonCG` (Pearlmutter HVP), and `NelderMead`:

```scheme
(import "optim")

(define (himmelblau x)
  (let ((a (x 'select 0 0)) (b (x 'select 0 1)))
    {(a**2 + b - 11.0)**2 + (a + b**2 - 7.0)**2}))

(minimize himmelblau (tensor '(0.0 0.0)) 'method 'lbfgs 'tol 1e-7)
```

### Meta FAISS & Differentiable Key-Value `AssociativeMemory`

Install FAISS via `./lipip install faiss --sys-deps` (or pass `'use-faiss #f` for pure PyTorch exact retrieval):

```scheme
(import "nnlib")
(import "faiss")

(define mem (AssociativeMemory 50000 64 32
              'similarity 'cosine 'normalization 'entmax15
              'temperature 0.2 'learnable-temp #t 'top-m 32
              'faiss-factory "HNSW32" 'sync-every 20))

(define q   (tensor-requires-grad! (tensor-randn '(8 64)) #t))
(define ret (mem 'retrieve q))     ; dict('output, 'weights, 'scores, 'indices)
(((dict-ref ret 'output) 'sum) 'backward!)
```

```bash
./litorch examples/deep-learning/associative_memory_demo.scm   # 50k-entry differentiable memory
# After `./lipip install optim faiss --sys-deps`:
./litorch local/examples/optim/optim_gui_demo.scm              # Click landscape to race optimizers live
./litorch local/examples/faiss/faiss_demo.scm                  # Meta FAISS Flat/IVF/PQ/HNSW + K-Means
```

---

## 29. Remote Interpreters, Parallel RPC & Interactive GPU Cluster Sessions

In Python + PyTorch, scaling out to multiple processes or steering a remote GPU server usually means juggling `multiprocessing`, `torch.distributed`, `pickle`, `ssh` tunnels, Jupyter kernels, and TensorBoard/Weights & Biases.

LiTorch ships a **two-layer native remote stack** (inspired by Lush's `remote-lush`) built on a fast C++ binary wire protocol (`src/remote.cpp`) that transfers **every Lisp value and PyTorch `Tensor` with bit-exact fidelity**—even tensors spliced directly inside quasiquoted expressions—with zero GIL contention:

- **`lib/remote.scm`** — Low-level `RemoteLiTorch` handles, non-blocking `RemoteFuture`/`await`, and `WorkerPool` parallel map + tensor collectives (`all-gather`, `all-reduce!`).
- **`packages/remote_session`** — High-level interactive GPU workstation & **Slurm HPC** session controller with a **non-blocking local Qt 6 monitor** (live metric curves, streamed 2D tensor/simulation frames, live hyperparameter sliders, and a remote sub-REPL).

### 29.1 Single Remote Interpreters & Transports (`lib/remote.scm`)

`RemoteLiTorch` supports three transports out of the box—**local POSIX pipe subprocesses** (`--worker`), **SSH remote hosts** (`ssh -T`), and **persistent TCP servers** (`./litorch --serve 9999`):

```scheme
(import "remote")

;; Transport 1: Local isolated child process (`litorch --worker`)
(define r (RemoteLiTorch))

;; Transport 2: Remote GPU server over SSH (no TTY; clean binary pipe)
;; (define r (RemoteLiTorch 'host "user@gpu-box.lab.org"
;;                          'cmd  "/home/user/litorch/litorch"))

;; Transport 3: Connect to a running `./litorch --serve 9999` TCP daemon
;; (define r (RemoteLiTorch 'connect "192.168.1.10" 9999))

;; Evaluate expressions or splice PyTorch Tensors directly into quasiquoted code!
(r 'eval '(+ 1 2 3))                       ; => 6
(define A (tensor '((1.0 2.0) (3.0 4.0))))
(define B (tensor '((5.0 6.0) (7.0 8.0))))
(r 'eval `(tensor-matmul ,A ,B))           ; => 2x2 Tensor ((19 22) (43 50))

;; Push/pull remote globals, import libraries, and call remote functions
(r 'set! 'weights (tensor-randn '(64 64)))
(r 'exec '(define (scale-w k) (* weights k)))
(define scaled (r 'call 'scale-w 0.5))     ; binary Tensor transfer back to local

;; Non-blocking futures (`async-eval`, `async-call`, `await`)
(define f1 (async-eval r '(+ 10 20)))
(define f2 (async-call r 'scale-w 2.0))
(define vals (await (list f1 f2)))         ; resolves both in order!

;; Remote exceptions propagate cleanly and keep the worker alive
(try (r 'eval '(/ 1 0))
  (catch err (println "Caught remote error:" err)))

(r 'ping)                                  ; round-trip RPC latency in ms
(r 'close)
```

> **Clean stdout isolation:** In `--worker` mode, LiTorch duplicates `stdout` to a private binary RPC descriptor and redirects `stdout → stderr` before booting the interpreter, so remote `(println ...)` logs never corrupt the binary protocol.

### 29.2 Parallel Worker Pools & Tensor Collectives (`WorkerPool`)

`WorkerPool` orchestrates multiple local processes, SSH cluster nodes, or mixed handles in parallel with dynamic work-stealing (`pmap` / `pmap-async`) and PyTorch tensor collectives (`set-all!`, `all-gather`, `all-reduce!`):

```scheme
(import "remote")

;; 4 local worker processes (or `(WorkerPool 'hosts '("gpu1" "gpu2" "gpu3" "gpu4"))`)
(define pool (WorkerPool 4))

;; Define a function on every worker in parallel
(pool 'broadcast '(define (square-t t) (* t t)))

;; Dynamic work-stealing parallel map over PyTorch Tensors (exact input order preserved)
(define inputs  (map (lambda (i) (tensor-full '(4) (* 1.0 (+ i 1)))) '(0 1 2 3 4 5)))
(define squares (pool 'pmap 'square-t inputs))

;; Collective data-parallel gradient averaging across all workers:
(pool 'broadcast '(begin
                    (define grad #f)
                    (define (set-grad! v) (setq grad (tensor-full '(4) v)))))
(pool 'scatter-call 'set-grad! '((1.0) (2.0) (3.0) (4.0)))
(define mean-grad (pool 'all-reduce! 'grad 'mean))   ; => [2.5, 2.5, 2.5, 2.5] on all workers!

(pool 'close)
```

### 29.3 Interactive Remote GPU / Slurm Sessions & Local Qt 6 Monitor (`packages/remote_session`)

When training models or running simulations on a remote GPU workstation or **Slurm HPC cluster**, `packages/remote_session` lets you launch and steer the remote job interactively from your **local Live REPL** while viewing live metrics, streamed 2D PyTorch tensors/heatmaps, and interactive hyperparameter sliders in a **local Qt 6 dashboard**:

```scheme
(import "remote_session" as 'rs)

;; Connect to a remote SSH GPU workstation:
;; (define s (rs.connect 'host "user@gpu-box.lab.org"
;;                       'workdir "~/Projects/litorch" 'cmd "./litorch"
;;                       'gpu 0 'jump "user@bastion.lab.org"))
;;
;; Or launch directly on a Slurm HPC GPU node (`srun --unbuffered` over SSH):
;; (define s (rs.connect 'host "user@login.cluster.edu"
;;                       'slurm '((partition . "gpu") (gres . "gpu:1")
;;                                (cpus . 8) (mem . "32G") (time . "04:00:00"))
;;                       'workdir "/scratch/user/litorch" 'cmd "./litorch"))
;;
;; Or prototype locally with the exact same RPC protocol:
(define s (rs.connect 'local))

;; Install a remote training job using built-in telemetry primitives
;; (`session-param`, `session-log!`, `session-frame!`, `session-print!`):
(s 'define-job!
  '(begin
     (import "nnlib")
     (define dev (torch-default-device))
     (define net (Sequential (Linear 2 48) (Tanh) (Linear 48 1)))
     (net 'to! dev)
     (define opt (optim-adam (net 'parameters) 0.02)))
  '(lambda (step)
     (opt 'set-lr! (session-param 'lr 0.02))
     ;; ... forward / backward / step on remote GPU ...
     (session-log! 'loss loss-val 'accuracy acc-val)
     (when (= (modulo step 4) 0)
       (session-frame! prob-grid 'decision_boundary))))

;; Open the non-blocking local Qt 6 monitor + live parameter sliders:
(define mon (s 'monitor 'title "Remote GPU Training" 'cmap 'coolwarm))
(mon 'add-param-slider! 'lr "Learning Rate" 0.0005 0.08 0.02 'log? #t)
(s 'start! 'steps-per-tick 4 'interval-ms 30)

;; While training streams live in the background, your local REPL stays 100% live:
(s 'status)                          ; device, state, step, steps/s, RTT ms
(s 'set-param! 'lr 0.005)            ; tune hyperparameter live on the remote GPU
(define W (s 'pull 'net))            ; fetch remote objects/tensors to local CPU
(s 'load-local-file! "eval_hook.scm"); run a local script on remote (no scp!)
(s 'repl)                            ; drop into interactive `remote[xpu]>` sub-REPL (:q to exit)
```

![LiTorch Remote GPU Training Monitor](assets/tutorial-remote-session.png)

Try both runnable demos locally (or pass `--host user@gpu-box` to run on an actual remote GPU machine):

```bash
./litorch examples/system/remote_demo.scm          # Binary Tensor throughput & 4-worker data-parallel training
./litorch examples/system/remote_session_demo.scm  # Remote Spiral MLP training + live local Qt 6 monitor
```

See [docs/remote.md](remote.md) and [docs/remote_session.md](remote_session.md) for the complete reference.

---

## 30. Audio, Speech DSP, Video & Image Processing (`lib/`)

Three built-in standard libraries in `lib/` give you PyTorch-native vision, audio/speech DSP, and live camera/video pipelines—all operating directly on PyTorch `Tensor`s on CPU, XPU, CUDA, or MPS.

### 30.1 Tensor Image Processing (`lib/image.scm`)

Every function in `lib/image.scm` works uniformly on **2D `[H, W]`**, **3D `[C, H, W]`**, and **4D mini-batch `[N, C, H, W]`** tensors (`float32` in `[0, 1]`), preserves rank and device, and stays differentiable through autograd wherever mathematically defined:

- **I/O & Display**: `img-load` (PNG/JPG/BMP/GIF/WebP), `img-save!`, `img-show` (non-blocking Qt 6 viewer, auto-tiles 4D batches), `img-make-grid`
- **Color & Tone**: RGB ↔ Gray / HSV / YUV / CIE Lab, `img-brightness`, `img-contrast`, `img-gamma`, `img-equalize`, `img-otsu-threshold`
- **Differentiable Spatial Warping**: `img-resize`, `img-crop`, `img-pad`, `img-rotate`, `img-affine`, `img-warp-perspective`
- **Filtering, Edges, Morphology & FFT**: `img-gaussian-blur`, `img-median-blur`, `img-bilateral-filter`, `img-sobel`, `img-canny`, `img-harris-corners`, `img-dilate`/`img-erode`/`img-open`/`img-close`, `img-fft2`/`img-fft-lowpass`, and quality metrics (`img-psnr`, `img-ssim`)

```scheme
(import "image")

;; Differentiable tensor image pipeline (works on CPU or GPU):
(define img   (tensor-rand '(3 128 128)))
(define gray  (img-rgb->gray img))
(define blur  (img-gaussian-blur gray 1.5))
(define edges (img-canny blur 0.08 0.20))
(define rot   (img-rotate img 15.0))
(println "PSNR vs blurred:" (img-psnr gray blur) "dB  SSIM:" (img-ssim gray blur))
```

Run the interactive demo: `./litorch examples/vision/image_demo.scm` · Reference: [docs/image.md](image.md)

### 30.2 Audio & Speech DSP (`lib/audio.scm`)

`lib/audio.scm` pairs vectorized PyTorch tensor transforms (`nn-conv1d`, `tensor-unfold`, `fft-rfft`/`irfft`) with compiled native C++17 kernels (`define-native-module`) for sequential recurrences:

- **I/O, Synthesis & Utilities**: dependency-free binary WAV `audio-load` / `audio-save!`, `audio-play`, `audio-resample`, `audio-sine`, `audio-chirp`, `audio-sawtooth`, `audio-pink-noise`, `audio-adsr`
- **Digital Filters**: native C++ Direct Form II IIR (`audio-lfilter`, zero-phase `audio-filtfilt`), windowed-sinc FIR (`audio-fir-lowpass`/`highpass`/`bandpass`), full RBJ biquad suite (`audio-lowpass`, `audio-highpass`, `audio-bandpass`, `audio-notch`, `audio-peaking-eq`, `audio-freqz`)
- **Time-Frequency Transforms**: `audio-stft` / `audio-istft`, `audio-mel-spectrogram`, `audio-mfcc`, and a differentiable **Time-Domain Constant-Q Transform** (`audio-cqt-time` / `audio-icqt-time`)
- **Speech Analysis & Modification**: real/power/complex Cepstrum (`audio-cepstral-envelope`, `audio-cepstral-pitch`), Levinson-Durbin **LPC & formants** (`audio-lpc`, `audio-lpc-formants`, `audio-lpc-synthesize`), **YIN pitch tracking** (`audio-yin-pitch`, `audio-pitch-track`), **TD-PSOLA** (`audio-psola`), and **Phase Vocoder** time-stretching / pitch-shifting (`audio-time-stretch`, `audio-pitch-shift`)

```scheme
(import "audio")

;; Synthesize a 440 Hz tone, lowpass filter, compute Mel spectrogram & estimate pitch via YIN:
(define sr  16000)
(define sig (+ (audio-sine 440.0 0.5 sr 0.6) (audio-sine 1760.0 0.5 sr 0.2)))
(define lp  (audio-lowpass sig sr 800.0))
(define mel (audio-mel-spectrogram lp sr 512 128 64))
(define f0  (car (audio-yin-pitch (lp [1024:2048]) sr)))
(println "Mel shape:" (mel 'shape) "  Estimated F0:" f0 "Hz")  ; => (64 63), ~440.1 Hz
```

Run the interactive demos: `./litorch examples/audio/audio_demo.scm` (DSP analyzer) and `./litorch examples/audio/audio_capture_gui_demo.scm` (live mic capture + playback studio) · Reference: [docs/audio.md](audio.md)

### 30.3 Live Camera Capture & FFmpeg Video I/O (`lib/video.scm`)

`lib/video.scm` automatically selects **Linux V4L2** (low-latency DMA `mmap` ring-buffer with a dedicated background thread) or **macOS AVFoundation** for live cameras, and wraps **FFmpeg** (`libavformat`/`libavcodec`/`libswscale`) for video files and RTSP streams—delivering frames directly as PyTorch `Tensor`s (`[H, W, 3]` `uint8` or `[3, H, W]` `float32` on `cpu`/`xpu`/`cuda`/`mps`):

```scheme
(import "video")

;; Live webcam directly into a GPU tensor for neural-network inference:
;; (define cam (Camera "/dev/video0"))
;; (define x   (cam.grab 'layout 'chw 'dtype 'float32 'device (torch-default-device)))
;; (cam.close!)

;; Decode & encode video files / RTSP streams via FFmpeg:
;; (define vr    (VideoReader "clip.mp4" 'width 224 'height 224))
;; (define batch (vr.read-batch 16 'layout 'chw 'dtype 'float32))  ; [16, 3, 224, 224]
;; (vr.close!)
```

Build the optional native backend with `bash scripts/setup_ffmpeg.sh && make video`, then run `./litorch examples/vision/video_camera_demo.scm` · Reference: [docs/video.md](video.md)

---

## 31. A Tour of Core Bundled Packages (`packages/`)

In addition to the 8 built-in standard libraries in `lib/` (`nnlib`, `image`, `audio`, `video`, `data`, `openvino`, `profile`, `remote`), LiTorch ships **19 core bundled packages** directly inside `packages/`. Every bundled package is immediately importable via `(import "<name>" as '<alias>)` (a few optional native backends such as `gui`, `os`, `triton`, and `z3` build with `make <target>` or `./lipip install <pkg> --sys-deps`):

| Category | Bundled Packages (`packages/`) | Highlights | Docs |
| :--- | :--- | :--- | :--- |
| **Deep Learning (3)** | `jepa`, `diffusion`, `fixedpoint` | Multi-modal 5D `State` JEPA/XP-JEPA/CTP-JEPA; unified EBM Diffusion/Score/Flow Matching/Consistency/DAE; $O(1)$-memory implicit fixed-point RBP/DEQ/monDEQ/OptNet | [jepa.md](jepa.md), [diffusion.md](diffusion.md), [fixedpoint.md](fixedpoint.md) |
| **Compilers, GPU & Symbolic (6)** | `dl_opt`, `shape_verify`, `ad_compile`, `triton`, `sym`, `z3` | Homoiconic DL graph rewrites/DP MatMul/fusion; Z3 static symbolic tensor shape proofs; source-to-source VJP/JVP → OpenMP C++17; zero-Python AOT Triton GPU kernels (Apple Metal/MPS, XPU SPIR-V & CUDA CUBIN); symbolic algebra/calculus → fused C++17; Microsoft Z3 SMT solver FFI | [dl_compiler.md](dl_compiler.md), [triton.md](triton.md), [advanced_libraries.md](advanced_libraries.md) |
| **AI & Translation (4)** | `trace`, `dwim`, `translate`, `py_compat` | Zero-overhead C++ VM execution tracer for Code World Models (CWM); compile-time natural-language `dwim` synthesis; offline bidirectional PyTorch ↔ LiTorch AST translators & runtime shims | [tracing.md](tracing.md), [translators.md](translators.md) |
| **GUI, Plotting & IDE (3)** | `gui`, `plot`, `ide` | Qt 6 OOP GUI toolkit with live non-blocking REPL multiplexing; Matplotlib-style 2D/3D `plot` (`pyplot` & OOP `Figure`/`Axes`, PNG/SVG); self-hosted Qt 6 LiTorch IDE (`./scripts/litorch-ide`) | [gui.md](gui.md), [plot.md](plot.md), [ide.md](ide.md) |
| **System & Example (3)** | `os`, `remote_session`, `vecmath` | Native C++17 POSIX & Lisp shell (`Path`, safe `Process`/`sh-pipe`, `ls`/`grep`/`tar`, sockets/HTTP, regex, SHA-256, JSON/CSV/TOML); remote SSH/Slurm Qt 6 cluster monitor; reference package template | [os.md](os.md), [remote_session.md](remote_session.md), [packages.md](packages.md) |

```scheme
;; Quick taste: symbolic differentiation (`sym`) + POSIX/Lisp shell (`os`):
(import "sym")
(sym-simplify (sym-diff '(+ (* 3 (expt x 2)) (sin x)) 'x))   ; => (+ (* 6 x) (cos x))

(import "os" as 'os)
(os.path-basename (os.pwd))                                 ; current directory name
```

Try the bundled showcase demos:
```bash
./litorch examples/homoiconic-ai/homoiconic_dl_compiler_demo.scm  # dl_opt + shape_verify + ad_compile
./litorch examples/homoiconic-ai/triton_gpu_demo.scm              # AOT Triton GPU kernels (MPS / XPU / CUDA)
./litorch examples/system/os_shell_demo.scm                       # Native POSIX & Lisp shell pipelines
```

---

## 32. A Tour of Official Sibling Repository Packages (`./lipip`)

To keep the core repository fast and lean, **27 specialized domain packages** live in **4 official GitHub sibling repositories** and install cleanly into `local/` (including packages, runnable examples under `local/examples/`, and docs) with a single `./lipip` command (or `(install-package "<pkg>")` inside the REPL):

```bash
./lipip list                              # Browse all bundled & sibling packages
./lipip search <keyword>                  # Search the registry by keyword
./lipip install <pkg> [--sys-deps]        # Install one package (+ optional OS deps & native build)
./lipip install gh:ylecun/<repo>          # Install an entire sibling repository bundle
./lipip examples [pkg]                    # List runnable demos installed under local/examples/
```

### 32.1 Mathematics, Optimization, Algorithms & Symbolic AI — [`ylecun/litorch-math`](https://github.com/ylecun/litorch-math) (13 Packages)

Install all 13 at once with `./lipip install gh:ylecun/litorch-math` (or individually via `./lipip install <pkg>`):

- **Applied Math & Scientific Computing**: [`nummath`](https://github.com/ylecun/litorch-math/blob/main/packages/nummath/README.md) (ODEs/RK45/BDF/Neural ODEs, quadrature, splines, CARE/DARE, GMRES/Lanczos/rSVD, Kalman/EKF/UKF, Sinkhorn OT, LP/QP/ADMM), [`optim`](https://github.com/ylecun/litorch-math/blob/main/packages/optim/README.md) (Strong-Wolfe, Nonlinear CG, BFGS, L-BFGS, Pearlmutter Newton-CG, Nelder-Mead), [`pde`](https://github.com/ylecun/litorch-math/blob/main/packages/pde/README.md) (Spectral/Multigrid, ADI, MUSCL-TVD Euler, Navier-Stokes, Schrödinger, 2D P1 FEM, PINNs)
- **Discrete & Zeroth-Order Algorithms**: [`sat`](https://github.com/ylecun/litorch-math/blob/main/packages/sat/README.md) (CDCL SAT, 1-UIP, UNSAT cores, WPM1 MaxSAT, Tseitin/PB compiler), [`combopt`](https://github.com/ylecun/litorch-math/blob/main/packages/combopt/README.md) (Simplex LP, Branch-and-Cut MILP, QUBO/Ising SA & Parallel Tempering, TSP/CVRP, Hungarian, Knuth Algorithm X), [`graph`](https://github.com/ylecun/litorch-math/blob/main/packages/graph/README.md) (NetworkX-style `Graph`/`DiGraph`, shortest paths, MST, max-flow, PageRank, spectral clustering, GNN tensor bridges), [`nevergrad`](https://github.com/ylecun/litorch-math/blob/main/packages/nevergrad/README.md) (15 gradient-free solvers: CMA-ES, DE, PSO, SPSA, GP-BO, NGOpt)
- **Probabilistic, Symbolic, Vector Search & Theorem Proving**: [`symreg`](https://github.com/ylecun/litorch-math/blob/main/packages/symreg/README.md) (PySR-style GP + autograd, SINDy, EQL), [`prob`](https://github.com/ylecun/litorch-math/blob/main/packages/prob/README.md) (differentiable PPL: 9 distributions, MAP, SVI, HMC), [`gofai`](https://github.com/ylecun/litorch-math/blob/main/packages/gofai/README.md) (Prolog, MYCIN, differentiable soft-logic, AC-3 CSP, STRIPS A\*, Frames), [`lean`](https://github.com/ylecun/litorch-math/blob/main/packages/lean/README.md) & [`proof_world_model`](https://github.com/ylecun/litorch-math/blob/main/packages/proof_world_model/README.md) (persistent Lean 4 tactic server + JEPA proof search), [`faiss`](https://github.com/ylecun/litorch-math/blob/main/packages/faiss/README.md) (native Meta FAISS Flat/IVF/PQ/HNSW + K-Means)

### 32.2 Pretrained Model Zoo & Open-Weights Foundation Models — [`ylecun/litorch-modelzoo`](https://github.com/ylecun/litorch-modelzoo) (7 Packages)

Install all 7 at once with `./lipip install gh:ylecun/litorch-modelzoo`:

- [`modelzoo`](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/modelzoo/README.md) — unified `zoo-list`/`zoo-search`/`zoo-load` hub, native C++17 BPE tokenizer, sharded `.safetensors` I/O, and 1D/2D/3D RoPE
- [`llm`](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/llm/README.md) — native open-weights LLM, Sparse MoE & Hybrid SSM runtime (Qwen3/Qwen3-MoE, Llama 3, Mistral/Ministral 3, Gemma 2/3, Phi-3/4, DeepSeek-V3, GPT-OSS, Meta Muse Glimmer, NVIDIA Nemotron-H/3, Mamba S6)
- [`vision`](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/vision/README.md) — DINOv2, DINOv3, CLIP, SigLIP/SigLIP-2, SAM/SAM-2, Depth Anything V2, and V-JEPA 2
- [`vlm`](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/vlm/README.md) — LLaVA, Qwen2/2.5-VL, PaliGemma, InternVL, and Meta Muse Glimmer multimodal VLMs
- [`speech`](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/speech/README.md) — Whisper ASR, Wav2Vec 2.0 / HuBERT, and EnCodec / DAC neural audio codecs
- [`genmodels`](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/genmodels/README.md) — AutoencoderKL VAE, DiT, FLUX/SD3 MMDiT, and VideoDiT
- [`detection`](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/detection/README.md) — DETR, YOLOv8/YOLO11, and Mask2Former

### 32.3 3D Graphics & Parametric / Exact B-Rep CAD — [`ylecun/litorch-cad`](https://github.com/ylecun/litorch-cad) (3 Packages)

Install all 3 at once with `./lipip install gh:ylecun/litorch-cad --sys-deps`:

- [`gl3d`](https://github.com/ylecun/litorch-cad/blob/main/packages/gl3d/README.md) — hardware-accelerated Qt 6 + OpenGL 3.3 Core 3D `Scene3D` viewer, Blinn-Phong & custom GLSL shaders, live PyTorch tensor heightfields, `.obj` loading, and `->tensor` capture
- [`opencsg`](https://github.com/ylecun/litorch-cad/blob/main/packages/opencsg/README.md) — OpenCSG 1.8.2 interactive parametric 3D solid modeling (OpenSCAD-style primitives, extrusions, DNF booleans, `CSGViewer`, STL export)
- [`cgal`](https://github.com/ylecun/litorch-cad/blob/main/packages/cgal/README.md) — CGAL 6.x exact B-Rep solid modeling (`CGALMesh`: exact booleans, 3D convex hull, Minkowski sum, remeshing, exact volume/inertia, AABB-tree SDF/raycast into PyTorch tensors)

### 32.4 Physics Simulation, Robotics, Games, Control & RL — [`ylecun/litorch-sim`](https://github.com/ylecun/litorch-sim) (4 Packages)

Install all 4 at once with `./lipip install gh:ylecun/litorch-sim`:

- [`mujoco`](https://github.com/ylecun/litorch-sim/blob/main/packages/mujoco/README.md) — native Google DeepMind MuJoCo physics & robotics (`MjModel`, `MjSim`, `MjViewer`) bridged to PyTorch tensors for Jacobians, mass matrices, contacts, LQR linearization, and 3D OpenGL rendering
- [`raylib`](https://github.com/ylecun/litorch-sim/blob/main/packages/raylib/README.md) — native raylib 5.5 2D/3D game engine with zero-copy RenderTexture ↔ PyTorch Tensor bridges (Lunar Lander, Spacewar, Air Taxi, Truck Backer-Upper)
- [`control`](https://github.com/ylecun/litorch-sim/blob/main/packages/control/README.md) — trajectory optimization & MPC (`CEMPlanner`, `MPPIPlanner`, differentiable `ShootingMPC`, `ILQRPlanner`)
- [`rl`](https://github.com/ylecun/litorch-sim/blob/main/packages/rl/README.md) — Gymnasium-style environments, DP/Bandits/Tabular RL, Double/Dueling DQN, REINFORCE, A2C, PPO, DDPG, TD3, SAC, and MCTS

```bash
# Example: install and run sibling-repo demos directly from local/examples/
./lipip install gl3d cgal --sys-deps && ./litorch local/examples/cgal/cgal_demo.scm
./lipip install mujoco               && ./litorch local/examples/mujoco/mujoco_demo.scm
./lipip install raylib               && ./litorch local/examples/raylib/lunar_lander.scm
./lipip install pde                  && ./litorch local/examples/pde/pde_gui_demo.scm
./lipip install llm                  && ./litorch local/examples/llm/llm_generate_demo.scm
```

See the full searchable catalog with per-package README links in [docs/package_catalog.md](package_catalog.md).

---

## Where to Go Next

- Run the 5-second live feature showcase: `./litorch examples/core/teaser.scm`
- Read the non-Python-centric introductory tour: [docs/teaser_general.md](teaser_general.md)
- Read the end-to-end **[Performance & Optimization Guide](optimization_guide.md)** (training & inference playbooks, benchmarks for MLP/ConvNet/Transformer/GPT, and Intel/Apple Silicon/NVIDIA/AMD tuning)
- Browse all 65+ runnable demos: [examples/README.md](../examples/README.md)
- Explore the full manual index (`lib/` & `packages/`): [docs/README.md](README.md)
