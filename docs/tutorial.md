# The Complete LiTorch Tutorial (From Python to LiTorch)

Welcome to **LiTorch** — an interactive Lisp environment and two-tier compiler (Bytecode VM + Lush-style C++17 transpiler) built directly on **PyTorch (`libtorch`)**, **Meta FAISS**, **Qt 6**, **OpenGL 3.3**, **raylib 5.5**, **MuJoCo**, and **Linux Audio/MIDI**.

**No prior Lisp or Scheme experience is required.** The tutorial is organized into three progressive parts:
- **Part I — LiTorch for Python Programmers**: syntax, REPL & debugging, variables, control flow, strings, file I/O, loading/importing `.scm` files, and OOP (including Python-like dot notation).
- **Part II — LiTorch for PyTorch Users**: the tensor library, autograd & optimizers, `lib/nnlib` (`torch.nn` in LiTorch), Vision/Hugging Face checkpoints, and native C++17 / `define-native-autograd` kernels.
- **Part III — Advanced AI, Scientific Computing & Interactive Systems**: EBMs, CTP-JEPA, numerical optimization, Meta FAISS & `AssociativeMemory`, Qt 6 GUIs, 3D graphics, MuJoCo robotics, and differentiable modular audio.

> **Want a 3-minute whirlwind overview first?** Read [docs/teaser.md](teaser.md) or run `./litorch examples/core/teaser.scm`.

---

## Table of Contents

### Part I — LiTorch for Python Programmers
1. [Thinking in Lisp: A 5-Minute Bridge from Python](#1-thinking-in-lisp-a-5-minute-bridge-from-python)
2. [Your First REPL Session, Help & Debugging](#2-your-first-repl-session-help--debugging)
3. [Variables, Expressions, Control Flow & Functions](#3-variables-expressions-control-flow--functions)
4. [Lists, Vectors, Dictionaries, String Processing & File I/O](#4-lists-vectors-dictionaries-string-processing--file-io)
5. [Loading `.scm` Files & Importing Libraries](#5-loading-scm-files--importing-libraries)
6. [Object-Oriented Programming (`define-class`) & Dot Notation](#6-object-oriented-programming-define-class--dot-notation)

### Part II — LiTorch for PyTorch Users
7. [The Tensor Library: Creation, `[slice]`, `{Infix}`, Linear Algebra & Devices](#7-the-tensor-library-creation-slice-infix-linear-algebra--devices)
8. [Automatic Differentiation (Autograd) & Optimizers](#8-automatic-differentiation-autograd--optimizers)
9. [The Neural Network Library (`lib/nnlib` — `torch.nn` in LiTorch)](#9-the-neural-network-library-libnnlib--torchnn-in-litorch)
10. [Vision Model Zoo, ImageNet-1k & Hugging Face Checkpoints](#10-vision-model-zoo-imagenet-1k--hugging-face-checkpoints)
11. [Native Compiled Functions (`define-native`), Inline C++ (`c-inline`) & Custom Autograd Kernels](#11-native-compiled-functions-define-native-inline-c-c-inline--custom-autograd-kernels)
12. [Beyond PyTorch: Homoiconicity, Inline C++, Live Interactivity & Self-Debugging](#12-beyond-pytorch-homoiconicity-inline-c-live-interactivity--self-debugging)

### Part III — Advanced AI, Scientific Computing & Interactive Systems
13. [Energy-Based Models (EBM) & World Models (CTP-JEPA)](#13-energy-based-models-ebm--world-models-ctp-jepa)
14. [Numerical Optimization, Meta FAISS & Differentiable Associative Memory](#14-numerical-optimization-meta-faiss--differentiable-associative-memory)
15. [Live Non-Blocking Qt 6 GUIs, Image Processing, 3D Graphics, Games & MuJoCo](#15-live-non-blocking-qt-6-guis-image-processing-3d-graphics-games--mujoco)
16. [Audio DSP, Real-Time MIDI, Modular Synthesis, FFI, RPC & DWIM](#16-audio-dsp-real-time-midi-modular-synthesis-ffi-rpc--dwim)

---

# Part I — LiTorch for Python Programmers

## 1. Thinking in Lisp: A 5-Minute Bridge from Python

If you have never used a Lisp/Scheme language before, the parentheses look unfamiliar for about ten minutes — and then everything clicks, because **the entire language follows one single rule**:

> **Every expression is a parenthesized list: `(function arg1 arg2 ...)`**

In Python, function calls put the function name *outside* the parentheses (`f(x, y)`), while operators go *between* operands (`a + b * c`). In Lisp, **everything** — math operators, `if`, loops, function calls, even class definitions — moves the operator to the first position inside the parentheses:

| Concept | Python | LiTorch (Scheme) |
| :--- | :--- | :--- |
| Function call | `f(x, y)` | `(f x y)` |
| Arithmetic | `(1 + 2) * (3 + 4)` | `(* (+ 1 2) (+ 3 4))` *(or `{(1 + 2) * (3 + 4)}`!)* |
| Variable | `x = 42` | `(define x 42)` |
| Reassign variable | `x = x + 1` | `(set! x (+ x 1))` or `(setq x (+ x 1))` |
| Local variables | `a = 3; b = a * 2` | `(let* ((a 3) (b (* a 2))) ...)` |
| Function | `def sq(x): return x * x` | `(define (sq x) (* x x))` |
| Lambda | `lambda x: x + 1` | `(lambda (x) (+ x 1))` |
| Conditional | `a if cond else b` | `(if cond a b)` |
| Booleans | `True`, `False` | `#t`, `#f` |
| Printing | `print("x =", x)` | `(println "x =" x)` |
| List literal | `[1, 2, 3]` | `'(1 2 3)` or `(list 1 2 3)` |
| Method call | `obj.method(a, b)` | `(obj.method a b)` *(or `(obj 'method a b)`)* |
| Field / property | `obj.x`, `t.shape` | `obj.x`, `t.shape` *(or `(field obj 'x)`, `(t 'shape)`)* |
| Import library | `import nnlib` | `(import "nnlib")` |
| Comments | `# comment` | `; comment` (or `;; comment`) |

### Three Quick Things Python Programmers Notice Right Away

1. **Identifiers can contain hyphens, `?`, and `!`**:
   - Instead of `snake_case`, Scheme uses `kebab-case`: `tensor-zeros`, `string-length`, `num-classes`.
   - Predicates (functions returning `#t`/`#f`) end with `?`: `(file-exists? path)`, `(null? lst)`, `(tensor? x)`.
   - Functions that **mutate** state in place end with `!`: `(set! x 5)`, `(opt 'step!)`, `(loss 'backward!)`, `(vector-set! v 0 99)`.
2. **Only `#f` is falsy!**
   - Unlike Python (where `0`, `""`, and `[]` are falsy), in Scheme **every value except `#f` is truthy** — including `0`, `""`, and the empty list `'()`!
   - Always test explicitly: `(= n 0)`, `(null? lst)`, `(= (string-length s) 0)`.
3. **Every expression returns a value** — there is no `return` keyword; the last expression in a function or `let` body is automatically its return value!
4. **Want Python-style math?** LiTorch also supports `{...}` curly-brace infix notation (`{W @ x + b}`) and PyTorch `[...]` bracket slicing (`(M [1:4, ::-1])`)!

---

## 2. Your First REPL Session, Help & Debugging

### Building & Launching LiTorch

```bash
make -j$(nproc)             # builds ./litorch + Qt 6 GUI + sample C++ FFI extension
./litorch                   # launches the interactive REPL
```

You can also run a script file or evaluate a quick one-liner from the shell:

```bash
./litorch examples/core/teaser.scm            # run a .scm file
./litorch -e "(println (+ 2 3) (* 4 5))"      # evaluate a one-liner
./litorch my_script.scm --epochs 5 --lr 0.01  # pass CLI arguments (accessible via `*args*`)
```

### Interactive REPL Basics

The REPL uses GNU Readline (Emacs keybindings like `Ctrl-A`/`Ctrl-E`/`Ctrl-R`, persistent arrow-key history, `Tab` completion, and **automatic matching-parenthesis flashing** — when you type `)`, the matching `(` briefly flashes!).

Try typing these expressions at the `litorch>` prompt:

```scheme
litorch> (+ 1 2 3 4)
10
litorch> (* (+ 10 5) (- 8 2))
90
litorch> (define pi 3.14159265)
litorch> (* pi 2.0)
6.2831853
litorch> (define (circle-area r)
           "Compute the area of a circle of radius r."
           (* pi r r))
litorch> (circle-area 5.0)
78.53981625
```

Notice multi-line editing works automatically: if you press Enter with unclosed parentheses, the REPL keeps reading until all parentheses balance. Press `Ctrl-D` (or type `(exit)`) to quit.

### Built-In Help, Pretty-Printing & Live Debugging

You don't need to leave the REPL to look up APIs or inspect objects:

```scheme
litorch> (help)                     ; list all documentation topics
litorch> (help circle-area)         ; prints your docstring!
litorch> (help tensor)              ; tensor documentation overview
litorch> (help Linear)              ; class docstring, fields & methods
litorch> (apropos "norm")           ; search all symbols matching "norm"
litorch> :p circle-area             ; pretty-print source, metadata & docstring
```

**Interactive Breakpoints (`Ctrl-C` and `(break)`):**
Just like Python's `pdb.set_trace()`, drop `(break)` anywhere in your code — or press **`Ctrl-C`** during any running loop — to pause execution and get a live REPL **inside the current local scope**:

```scheme
(define (debug-demo n)
  (let ((acc 0))
    (for (i 1 n)
      (setq acc (+ acc i))
      (when (= i 5)
        (break "paused at i=5")))  ; inspect `i` and `acc` live!
    acc))
```

Inside the break prompt: type any variable name (`i`, `acc`) to inspect it, mutate it with `(setq acc 100)`, type `:c` to continue, or `:a` to abort back to the top level.

---

## 3. Variables, Expressions, Control Flow & Functions

### Global vs Local Variables (`define`, `let`, `let*`, `set!`, `setq`)

In Python, `x = 10` both creates and reassigns variables. In LiTorch, creation and mutation are explicit:

```scheme
;; 1. Top-level / global binding (like module-level `lr = 0.001` in Python)
(define lr 0.001)
(define batch-size 32)

;; 2. Mutating an existing variable (`set!` updates one; `setq` updates one or more pairs)
(set! lr 0.0005)
(setq lr 0.001 batch-size 64)

;; 3. Local variables: `let` (parallel bindings) and `let*` (sequential, like Python!)
;; Tip for Python programmers: default to `let*` whenever a later binding uses an earlier one.
(let* ((width  10)
       (height 20)
       (area   (* width height)))
  (println "Area =" area)
  area) ; => 200  (`width`, `height`, `area` do not leak outside the `let*`)
```

### Quotes (`'`): Data vs Code

In Python, `[1, 2, 3]` is a list and `f(1, 2, 3)` is a call. In Lisp, `(1 2 3)` would try to *call* `1` as a function! Putting a single quote **`'`** in front tells LiTorch: *"don't evaluate this — treat it as literal data."*

```scheme
'(1 2 3)          ; literal list of 3 integers (like Python [1, 2, 3])
'float32          ; a symbol (like a lightweight interned string / enum in Python)
'xpu              ; symbol used for device names, keyword options, method names
'(2 3 4)          ; shape tuple passed to `(tensor-randn '(2 3 4))`

;; Note: `'foo` is shorthand for `(quote foo)`.
;; If a list contains variables that need evaluating, use `(list a b c)` instead of `'(a b c)`:
(let ((a 2) (b 3))
  (list a b (+ a b))) ; => (2 3 5)
```

### Conditionals (`if`, `when`, `unless`, `cond`, `case`)

```scheme
;; Ternary / single-branch if-else: (if condition then-expr else-expr)
(define (abs-val x)
  (if (< x 0) (- x) x))

;; Multi-statement body needs `(begin ...)` inside `if`, OR use `when` / `unless`:
(when (> lr 0.0)
  (println "Using positive LR:" lr)
  (set! lr (* lr 0.9)))

(unless (= batch-size 0)
  (println "Batch size is valid"))

;; Multi-branch `if / elif / else` -> `cond`:
(define (classify-score s)
  (cond
    ((>= s 90) "A")
    ((>= s 80) "B")
    ((>= s 70) "C")
    (else      "F")))

;; Switch on symbols/numbers -> `case`:
(define (dtype-bytes dt)
  (case dt
    ((float32 int32) 4)
    ((float64 int64) 8)
    ((float16 bfloat16) 2)
    (else 1)))

;; Boolean logic (short-circuiting, just like Python `and` / `or` / `not`):
(and (> 5 2) (< 5 10))  ; => #t
(or #f "fallback")      ; => "fallback"
(not #f)                ; => #t
```

### Loops: Lush-Style `for` & `while` (and Named `let`)

LiTorch includes imperative Lush-style `for` and `while` loops that feel immediately natural coming from Python:

```scheme
;; `(for (var start end [step]) body...)` — NOTE: `end` is INCLUSIVE!
;; Python: for i in range(0, 5): print(i)   ->  LiTorch: (for (i 0 4) (println i))
(define sum 0)
(for (i 1 10)
  (setq sum (+ sum i)))
sum ; => 55

;; Custom step (e.g. countdown by -2)
(for (k 10 0 -2)
  (display k) (display " "))
(newline) ; prints: 10 8 6 4 2 0

;; `while` loop
(let ((x 1))
  (while (< x 1000)
    (setq x (* x 2)))
  x) ; => 1024

;; Idiomatic functional loop: tail-recursive named `let` (compiled to an O(1)-stack jump loop!)
(let loop ((i 1) (acc 0))
  (if (> i 100)
      acc
      (loop (+ i 1) (+ acc i)))) ; => 5050
```

### Functions, Variadic Arguments, Closures & Exceptions

```scheme
;; Standard function with optional docstring
(define (lerp a b t)
  "Linearly interpolate between a and b at fraction t in [0, 1]."
  (+ a (* (- b a) t)))

;; Variadic / optional arguments using dot notation (like Python `*rest`):
(define (greet name . rest)
  (let ((punctuation (if (null? rest) "!" (car rest))))
    (string-append "Hello, " name punctuation)))

(greet "Alice")      ; => "Hello, Alice!"
(greet "Alice" "?")  ; => "Hello, Alice?"

;; Keyword-style options convention used throughout LiTorch (alternating 'key val):
;; e.g. (tensor-randn '(4 4) 'dtype 'float64 'requires-grad #t)

;; Closures (functions capturing enclosing variables):
(define (make-counter start)
  (let ((n start))
    (lambda ()
      (setq n (+ n 1))
      n)))
(define c (make-counter 0))
(c) ; => 1
(c) ; => 2

;; Error handling (like Python `try / except Exception as err:`):
(try
  (/ 1 0)
  (catch err
    (println "Recovered from error:" err)
    0))
```

---

## 4. Lists, Vectors, Dictionaries, String Processing & File I/O

### Lists vs Mutable Vectors vs Dictionaries

Python's `list` is an O(1)-indexed dynamic array. In Scheme, **linked lists** (`'(1 2 3)`) are great for recursion, functional pipelines (`map`/`filter`/`fold-left`), and code; **vectors** (`(vector 1 2 3)`) are O(1) mutable arrays; **dicts** (`(make-dict)`) are hash tables like Python `dict`.

```scheme
;; ---- Linked Lists ----
(define xs '(10 20 30 40))
(length xs)                                      ; => 4
(car xs)                                         ; => 10  (alias: `first`)
(cdr xs)                                         ; => (20 30 40) (alias: `rest`)
(cadr xs)                                        ; => 20  (alias: `second`)
(list-ref xs 2)                                  ; => 30  (0-based indexing)
(cons 5 xs)                                      ; => (5 10 20 30 40) (prepend)
(append xs '(50 60))                             ; => (10 20 30 40 50 60)
(reverse xs)                                     ; => (40 30 20 10)
(iota 5)                                         ; => (0 1 2 3 4) (like Python list(range(5)))

;; Functional pipelines (like Python list comprehensions):
(map (lambda (x) (* x x)) '(1 2 3 4 5))          ; => (1 4 9 16 25)
(filter (lambda (x) (> x 20)) xs)                ; => (30 40)
(fold-left + 0 xs)                               ; => 100
(for-each (lambda (x) (println "item:" x)) xs)   ; side-effect iteration

;; ---- Mutable O(1) Vectors (closest to Python mutable `list`) ----
(define v (vector 10 20 30))
(vector-length v)                                ; => 3
(vector-ref v 1)                                 ; => 20
(vector-set! v 1 99)                             ; mutates in place!
(vector->list v)                                 ; => (10 99 30)
(list->vector '(1 2 3))                          ; => #(1 2 3)

;; ---- Hash Dictionaries (like Python `dict`) ----
(define cfg (make-dict))
(dict-set! cfg 'model "resnet18")
(dict-set! cfg 'lr 0.001)
(dict-ref cfg 'lr)                               ; => 0.001
(dict-ref cfg 'momentum 0.9)                     ; => 0.9 (default if key missing!)
(dict-has? cfg 'model)                           ; => #t
(dict-keys cfg)                                  ; => (lr model)
(dict-delete! cfg 'lr)
```

### String Processing

LiTorch provides a clean set of string manipulation, formatting, and parsing primitives:

```scheme
(define s "Hello, LiTorch!")

;; Length, character access & slicing
(string-length s)                      ; => 15
(string-ref s 0)                       ; => #\H   (character literal)
(substring s 7 14)                     ; => "LiTorch" (start inclusive, end exclusive — like s[7:14]!)

;; Concatenation & joining
(string-append "Hello" " " "World")    ; => "Hello World"
(string-join '("red" "green" "blue") ", ") ; => "red, green, blue"

;; Comparison
(string=? "abc" "abc")                 ; => #t
(string<? "apple" "banana")            ; => #t

;; Conversions (like Python `str()`, `int()`, `float()`)
(number->string 42)                    ; => "42"
(string->number "3.14159")             ; => 3.14159
(symbol->string 'resnet18)             ; => "resnet18"
(string->symbol "resnet18")            ; => resnet18

;; Formatting (like Python f-strings / `.format()`):
;;   ~a = human-readable (display), ~s = quoted repr, ~% = newline, ~~ = literal ~
(format "Epoch ~a/~a | loss = ~a~%" 3 10 0.0421)
;; => "Epoch 3/10 | loss = 0.0421\n"

;; Parsing Lisp expressions from strings (like Python `ast.literal_eval`):
(read-string "(10 20 30)")             ; => (10 20 30)

;; Example: splitting a string by a delimiter character (e.g. CSV or lines)
(define (string-split s delim)
  "Split string `s` on single character `delim` into a list of substrings."
  (let ((n (string-length s)))
    (let loop ((i 0) (start 0) (acc '()))
      (cond
        ((>= i n) (reverse (cons (substring s start n) acc)))
        ((eq? (string-ref s i) delim)
         (loop (+ i 1) (+ i 1) (cons (substring s start i) acc)))
        (else (loop (+ i 1) start acc))))))

(string-split "cat,dog,bird" #\,)      ; => ("cat" "dog" "bird")
```

### Console, File & System I/O

```scheme
;; ---- Console Output ----
(println "Epoch" 1 "loss:" 0.123)      ; space-separated + newline (like Python `print(...)`)
(display "no newline ")                ; prints human-readable value without newline
(write "quoted string")                ; prints repr with quotes: "quoted string"
(newline)                              ; prints '\n'

;; ---- Text File I/O ----
(write-file "/tmp/hello.txt" "line 1\nline 2\n")
(file-exists? "/tmp/hello.txt")        ; => #t
(define contents (read-file "/tmp/hello.txt"))
(string-split contents #\newline)      ; => ("line 1" "line 2" "")

;; ---- Binary Tensor I/O (native PyTorch serialization) ----
(tensor-save (tensor '((1.0 2.0) (3.0 4.0))) "/tmp/mat.pt")
(define loaded-mat (tensor-load "/tmp/mat.pt"))

;; ---- Directories, Environment & Shell ----
(mkdir-p "/tmp/my_run/checkpoints")
(getenv "HOME")                        ; => "/home/yourname"
(define res (shell-exec "uname -s"))   ; => (list exit-code stdout-string)
(println "Exit:" (car res) "Out:" (cadr res))

;; ---- Command-Line Arguments ----
;; When running `./litorch script.scm --epochs 10 --cpu`, `*args*` holds the CLI args list!
(when (member "--cpu" *args*)
  (println "CPU mode requested"))
```

---

## 5. Loading `.scm` Files & Importing Libraries

LiTorch gives you two ways to load code — directly analogous to interactive reloading vs Python's `import`:

| Form | Behavior | When to Use |
| :--- | :--- | :--- |
| `(load "file.scm")` | **Always** loads & re-evaluates the file | Editing your own script iteratively in the REPL |
| `(import "name")` *(alias: `libload`)* | Loads the file **once** (cached in `*loaded-files*`) | Importing libraries (`"nnlib"`, `"optim"`, `"faiss"`, `"gui"`, ...) |

### Search Path (`*load-path*`)

Both `load` and `import` search in this order (and automatically append `.scm` if omitted):
1. Current working directory (`.`)
2. Directory of the `.scm` file currently being loaded (so relative helper files just work!)
3. Every directory in `*load-path*` — which by default includes `lib/` and all its subdirectories (`lib/nnlib/`, etc.)

```scheme
;; Importing built-in libraries (no need to write "lib/..." or ".scm"):
(import "nnlib")       ; loads lib/nnlib/nnlib.scm once
(import "optim")       ; loads lib/optim.scm once
(import "faiss")       ; loads packages/faiss once
(import "gui")         ; loads packages/gui once
(import "image")       ; loads lib/image.scm once
(import "audio")       ; loads lib/audio.scm once

;; Adding your own project directory to the search path:
(add-load-path! "./my_modules")        ; alias: `(addpath "./my_modules")`
(import "my_utils")                    ; finds ./my_modules/my_utils.scm

;; Inspecting where a file resolves:
(resolve-load-path "nnlib")            ; => "lib/nnlib/nnlib.scm"
```

### Multi-File Project Example

Suppose you create two files:

```scheme
;; math_utils.scm
(define (clamp x lo hi)
  "Clamp number x to [lo, hi]."
  (max lo (min hi x)))
```

```scheme
;; main.scm
(import "math_utils")          ; found in the same folder as main.scm!
(println (clamp 15 0 10))      ; => 10
```

Run `./litorch main.scm` (or `(load "main.scm")` inside the REPL!).

---

## 6. Object-Oriented Programming (`define-class`) & Dot Notation

If you know Python classes, LiTorch's OOP system is effortless. Here is the exact side-by-side translation:

**Python:**
```python
class Vec2:
    def __init__(self, x=0.0, y=0.0):
        self.x = x
        self.y = y
    def norm(self):
        return (self.x**2 + self.y**2) ** 0.5
    def scale(self, k):
        return Vec2(self.x * k, self.y * k)
    def __call__(self, k):
        return self.scale(k)

v = Vec2(3.0, 4.0)
print(v.norm(), v(2.0).norm())
```

**LiTorch:**
```scheme
(define-class Vec2 ()
  "A 2D Euclidean vector."
  ;; Fields with optional per-instance default values
  (fields (x 0.0) (y 0.0))

  ;; Inside constructors & methods, `self` and all declared fields are directly in scope!
  ;; Read `x` directly; mutate it with `(setq x ...)`!
  (constructor (x0 y0)
    "Create a Vec2 at (x0, y0)."
    (setq x x0 y y0))

  (method (norm)
    "Return Euclidean length."
    (sqrt (+ (* x x) (* y y))))

  (method (scale k)
    "Return a new Vec2 scaled by k."
    (Vec2 (* x k) (* y k)))

  ;; Defining `call` is like Python's `__call__`!
  (method (call k)
    (self 'scale k)))

(define v (Vec2 3.0 4.0))       ; `(new Vec2 3.0 4.0)` also works
(println (v.norm) ((v 2.0) 'norm))   ; => 5.0 10.0  (dot syntax `(v.norm)` or `(v 'norm)`!)
(println v.x v.y)                    ; => 3.0 4.0   (direct field access!)
(set! v.x 6.0)                       ; mutate field directly (like `v.x = 6.0`)
(map v.scale '(2.0 3.0))             ; bound method in value position!
```

### Inheritance, `super`, and Field Access

```scheme
(define-class LabeledVec2 (Vec2)      ; single inheritance from Vec2
  (fields label)

  (constructor (lbl x0 y0)
    (super.init x0 y0)                ; call parent constructor (`(super 'init x0 y0)` also works)
    (setq label lbl))

  (method (describe)
    (format "~a = (~a, ~a) |len|=~a" label x y (self.norm))))

(define lv (LabeledVec2 "velocity" 3.0 4.0))
(lv.describe)                         ; => "velocity = (3.0, 4.0) |len|=5.0"
(is-a? lv Vec2)                       ; => #t  (like Python `isinstance(lv, Vec2)`)
lv.x                                  ; => 3.0 (or `(field lv 'x)`)
(set! lv.x 6.0)                       ; mutate field (or `(set-field! lv 'x 6.0)`)
```

> **Dot notation works everywhere!** You can also chain across fields, modules, tensors, and dicts:
> - `(model.fc x)` invokes a callable `Linear` stored in field `fc`
> - `model.fc.weight.shape` / `(model.fc.weight.to 'xpu)` chains field reads and tensor calls
> - `t.shape`, `t.grad`, `t.dtype`, `t.T`, `(loss.backward!)`, `(opt.step!)`
> - `cfg.lr` and `(set! cfg.lr 0.01)` read/write keys on `make-dict` dictionaries
> - Quoted symbols like `'foo.bar`, dotted pairs `(a . b)`, floats `3.14`, and slice ellipses `...` are unaffected.

---

# Part II — LiTorch for PyTorch Users

If you already know PyTorch in Python, you already know 95% of LiTorch's deep learning stack: LiTorch links directly against **`libtorch`** (PyTorch's C++ core), exposes the same tensor semantics, autograd engine, optimizers, and `nn.Module` patterns, and lets you use Python-familiar dot notation (`x.shape`, `x.grad`, `(loss.backward!)`, `(opt.step!)`), `[...]` bracket slicing, and `{...}` infix math.

---

## 7. The Tensor Library: Creation, `[slice]`, `{Infix}`, Linear Algebra & Devices

### PyTorch Python → LiTorch Tensor Quick Reference

| PyTorch (Python) | LiTorch (Dot / Sugar) | LiTorch (Classic Message / Functional) |
| :--- | :--- | :--- |
| `torch.tensor([[1., 2.], [3., 4.]])` | `(tensor '((1.0 2.0) (3.0 4.0)))` | same |
| `torch.randn(4, 8)` | `(tensor-randn '(4 8))` | same |
| `torch.zeros(3, 3, dtype=torch.int64)` | `(tensor-zeros '(3 3) 'dtype 'int64)` | same |
| `torch.ones_like(x)` / `torch.eye(4)` | `(tensor-ones-like x)` / `(tensor-eye 4)` | same |
| `torch.arange(0, 10)` / `linspace(0, 1, 5)` | `(tensor-arange 0 10)` / `(tensor-linspace 0.0 1.0 5)` | same |
| `x.shape`, `x.dtype`, `x.device`, `x.ndim` | `x.shape`, `x.dtype`, `x.device`, `x.ndim` | `(x 'shape)`, `(x 'dtype)`, ... |
| `x.to("xpu")`, `x.to(torch.float64)` | `(x.to 'xpu)`, `(x.to 'float64)` | `(x 'to 'xpu)`, `(x 'to 'float64)` |
| `x.reshape(2, -1)` / `x.T` / `x.permute(0,2,1)` | `(x.reshape '(2 -1))` / `x.T` / `(x.permute '(0 2 1))` | `(x 'reshape '(2 -1))`, `(x 't)` |
| `torch.cat([a, b], dim=0)` / `torch.stack(...)` | `(tensor-cat (list a b) 0)` / `(tensor-stack (list a b) 0)` | same |
| `x[1:4, ::-1]` / `x[..., -1]` | `(x [1:4, ::-1])` / `(x [..., -1])` | `(x 'slice ...)` |
| `W @ x + b` | `{W @ x + b}` | `(+ (@ W x) b)` |
| `x.sum(dim=1, keepdim=True)` | `(x.sum 1 #t)` | `(x 'sum 1 #t)` / `(tensor-sum x 1 #t)` |
| `x.topk(5, dim=-1)` | `(tensor-topk x 5 -1 #t)` → `(list vals idxs)` | `(x 'topk 5 -1 #t)` |
| `x.item()` / `x.tolist()` | `(x.item)` / `(x.->list)` | `(x 'item)` / `(x '->list)` |
| `torch.save(x, p)` / `torch.load(p)` | `(tensor-save x p)` / `(tensor-load p)` | same |

### Creating, Inspecting & Manipulating Tensors

```scheme
(define a (tensor '((1.0 2.0 3.0) (4.0 5.0 6.0)) 'dtype 'float32))
a.shape                    ; => (2 3)
a.dtype                    ; => float32
a.ndim                     ; => 2
a.T.shape                  ; => (3 2)  (2D transpose!)
((a.sum) 'item)            ; => 21.0
(a.sum 1)                  ; => [6.0, 15.0]  (sum along dim 1)
(a.mean 0 #t)              ; => [[2.5, 3.5, 4.5]]  (keepdim = #t)

;; Broadcasting arithmetic works directly with +, -, *, /, @, **
(define row-bias (tensor '(10.0 20.0 30.0)))
(+ a row-bias)             ; => ((11.0 22.0 33.0) (14.0 25.0 36.0))

;; Reshaping, squeezing, stacking & concatenating
(define b (tensor-randn '(2 3)))
((tensor-cat (list a b) 0) 'shape)         ; => (4 3)
((tensor-stack (list a b) 0) 'shape)       ; => (2 2 3)
(((a.unsqueeze 0) 'permute '(0 2 1)) 'shape) ; => (1 3 2)

;; Linear algebra & FFT (`linalg-*`, `fft-*`)
(define A (tensor '((4.0 1.0) (1.0 3.0))))
(define rhs (tensor '((1.0) (2.0))))
(linalg-solve A rhs)       ; solve A x = rhs
(linalg-svd A)             ; => (list U S Vh)
(linalg-eigh A)            ; => (list eigenvalues eigenvectors)

;; Hardware accelerator selection (Intel Arc XPU, CUDA, or CPU)
(define dev (cond ((torch-cuda-available?) 'cuda)
                  ((torch-xpu-available?)  'xpu)
                  (else                    'cpu)))
(define a-dev (a.to dev))
```

### PyTorch / NumPy `[...]` Bracket Slicing

```scheme
(define M ((tensor-arange 24) 'reshape '(6 4)))

(M [2:5, :])               ; rows 2..4, all columns -> shape (3 4)
(M [1:4, 1:3])             ; 3x2 submatrix
(M [:, 0:4:2])             ; every other column
(M [::-1, -1])             ; last column, reversed
(M [0, 3])                 ; scalar element at row 0, col 3

;; Ellipsis slicing on N-D tensors:
(define T (tensor-randn '(2 3 4 5)))
((T [..., -1]) 'shape)     ; => (2 3 4)
```

### `{...}` Curly-Brace Infix Math

Any expression inside `{...}` expands at compile time into prefix LiTorch ops with Python operator precedence (`**`, unary `-`, `@`, `* / // %`, `+ -`, comparisons, method/property access `x.grad`):

```scheme
(let* ((W (tensor-randn '(3 4)))
       (x (tensor-randn '(4 1)))
       (b (tensor-randn '(3 1))))
  {W @ x + b})                           ; expands to (+ (@ W x) b)

(let ((theta (tensor-linspace 0.0 3.14159 5)))
  {tensor-sin(theta)**2 + tensor-cos(theta)**2})  ; => [1, 1, 1, 1, 1]
```

---

## 8. Automatic Differentiation (Autograd) & Optimizers

Autograd in LiTorch is PyTorch's native C++ reverse-mode AD engine:

| PyTorch (Python) | LiTorch |
| :--- | :--- |
| `torch.tensor([3.0], requires_grad=True)` | `(tensor '(3.0) 'requires-grad #t)` |
| `loss.backward()` | `(loss.backward!)` *(or `(loss 'backward!)`)* |
| `w.grad` | `w.grad` *(or `(w 'grad)`)* |
| `w.grad.zero_()` | `(w.zero-grad!)` |
| `x.detach()` / `x.clone()` | `(x.detach)` / `(x.clone)` |
| `with torch.no_grad(): ...` | `(no-grad ...)` |
| `torch.optim.SGD(params, lr=0.01, momentum=0.9)` | `(optim-sgd params 0.01 0.9)` |
| `torch.optim.Adam(params, lr=1e-3)` | `(optim-adam params 1e-3)` |
| `torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)` | `(optim-adamw params 1e-3 0.9 0.999 1e-8 1e-2)` |
| `opt.zero_grad(); loss.backward(); opt.step()` | `(opt.zero-grad!) (loss.backward!) (opt.step!)` |
| `torch.nn.utils.clip_grad_norm_(params, 1.0)` | `(clip-grad-norm! params 1.0)` |

### Scalar & Vector Autograd Example

```scheme
;; Scalar derivative: d/dx (x^3 + 2x) at x = 3 is 3*9 + 2 = 29
(define x (tensor '(3.0) 'requires-grad #t))
(define y {x**3 + 2.0 * x})
(y.backward!)
(println "dy/dx =" (x.grad.item))       ; => 29.0
```

### Side-by-Side Training Loop: PyTorch Python vs LiTorch

**PyTorch (Python):**
```python
import torch
import torch.nn.functional as F

X      = torch.linspace(-2.0, 2.0, 50)
Y_true = 2.5 * X - 1.0 + 0.05 * torch.randn(50)

w   = torch.zeros(1, requires_grad=True)
b   = torch.zeros(1, requires_grad=True)
opt = torch.optim.AdamW([w, b], lr=0.1)

for epoch in range(100):
    opt.zero_grad()
    pred = w * X + b
    loss = F.mse_loss(pred, Y_true)
    loss.backward()
    opt.step()

print(f"Learned: w={w.item()} (true 2.5), b={b.item()} (true -1.0)")
```

**LiTorch:**
```scheme
(define X      (tensor-linspace -2.0 2.0 50))
(define Y-true (+ (* 2.5 X) -1.0 (* 0.05 (tensor-randn '(50)))))

(define w   (tensor '(0.0) 'requires-grad #t))
(define b   (tensor '(0.0) 'requires-grad #t))
(define opt (optim-adamw (list w b) 0.1))

(for (epoch 1 100)
  (opt.zero-grad!)
  (let* ((pred {w * X + b})
         (loss (nn-mse-loss pred Y-true)))
    (loss.backward!)
    (opt.step!)))

(println (format "Learned: w=~a (true 2.5), b=~a (true -1.0)" (w.item) (b.item)))
```

> **Key autograd habits (identical to PyTorch):**
> - Wrap evaluation and manual in-place updates inside `(no-grad ...)` so no graph is built.
> - Call `(opt.zero-grad!)` before `(loss.backward!)` (gradients accumulate by default).
> - Live LR changes without losing Adam momentum state: `(opt.set-lr! 0.0005)` or use `CosineLRScheduler`.

---

## 9. The Neural Network Library (`lib/nnlib` — `torch.nn` in LiTorch)

Load the full neural network library once with `(import "nnlib")`. Every layer inherits from `Module` and is callable directly like `nn.Module` in PyTorch.

### `torch.nn` → `lib/nnlib` Cheat Sheet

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

There is only **one** difference to remember compared to PyTorch Python: instead of Python's `__setattr__` magic auto-detecting child modules, a LiTorch `Module` explicitly returns its child modules from `(method (submodules) ...)` (and any raw leaf parameters it owns directly from `(method (own-parameters) ...)`). Once you declare `(submodules)`, everything — `(net.parameters)`, `(net.num-parameters)`, `(net.to! 'xpu)`, `(net.train!)`, `(net.eval!)`, `(net.zero-grad!)`, `(net.save-weights! dir)`, and `(net.load-weights! dir)` — works recursively automatically!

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
(import "nnlib")

(define-class SmallCNN (Module)
  (fields features classifier)
  (constructor (num-classes)
    (setq features
          (Sequential
            (Conv2d 1 16 3 1 1) (BatchNorm2d 16) (ReLU) (MaxPool2d 2)
            (Conv2d 16 32 3 1 1) (BatchNorm2d 32) (ReLU) (AdaptiveAvgPool2d '(1 1))
            (Flatten))
          classifier (Linear 32 num-classes)))
  ;; Declare child modules so parameters / to! / train! / eval! / save-weights! recurse automatically:
  (method (submodules) (list features classifier))
  (method (forward x)  (classifier (features x))))

(define dev (if (torch-xpu-available?) 'xpu 'cpu))
(define net (SmallCNN 10))
(net.to! dev)
(println "Params:" (net.num-parameters))
(println "Classifier weight shape:" net.classifier.weight.shape)

;; Training with DataLoader + Trainer (or your own explicit loop!)
(define X (tensor-randn '(64 1 28 28)))
(define Y (tensor-randint 0 10 '(64) 'dtype 'int64))
(define loader  (DataLoader X Y 'batch-size 16 'shuffle #t 'device dev))
(define trainer (Trainer net 'optimizer "AdamW" 'lr 0.003))
(trainer.fit! loader 3)

;; Switch to eval mode & checkpoint weights
(net.eval!)
(net.save-weights! "/tmp/small_cnn_ckpt")
```

### Included Deep Learning Examples

```bash
./litorch examples/deep-learning/mlp_xor.scm                # 2-layer PyTorch MLP on XOR
./litorch examples/deep-learning/lenet_mnist.scm            # Minimalist LeNet-5 on MNIST (terminal)
./litorch examples/deep-learning/lenet_mnist_gui.scm --run  # Interactive Qt 6 MNIST dashboard + XPU/OpenVINO
./litorch examples/deep-learning/gpt2_text.scm              # Mini GPT-2 causal Transformer trained on text
```

---

## 10. Vision Model Zoo, ImageNet-1k & Hugging Face Checkpoints

### Standard Vision Architectures (`lib/nnlib/models.scm`)

All built-in architectures match torchvision / `timm` parameter counts and expose both `(model x)` (logits) and `(model.forward-features x)` (pooled embeddings):
- `ResNet18`, `ResNet34`, `ResNet50`, `ResNet101`, `ResNeXt50`, `ResNeXt101`
- `ConvNeXtTiny`, `ConvNeXtSmall`, `ConvNeXtBase`
- `ViTTiny`, `ViTSmall`, `ViTBase`
- `MobileNetV2`, `VGG11`, `VGG16`, `UNet`, `MLPMixer`

### Loading Pretrained Hugging Face Checkpoints (Native `.safetensors`)

`lib/nnlib/hub.scm` ships a zero-dependency C++17 `.safetensors` reader (`safetensors-load`, `safetensors-keys`) and exact weight mappers for 12 pretrained ImageNet-1k checkpoints (`(hf-list-pretrained)`):

```scheme
(import "nnlib")

(define dev (if (torch-xpu-available?) 'xpu 'cpu))

;; Download & load pretrained checkpoints directly onto Intel Arc XPU (or CPU):
(define cnx (hf-load-pretrained 'convnext-tiny 'device dev)) ; ~81.6% ImageNet-1k Top-1
(define vit (hf-load-pretrained 'vit-tiny      'device dev)) ; ~77.7% ImageNet-1k Top-1

;; Transfer learning: keep pretrained backbone weights, replace head with a fresh 10-class Linear!
(define ft  (hf-load-pretrained 'resnet18 'num-classes 10 'device dev 'eval? #f))
```

### Streaming ImageNet-1k Parquet Shards (`lib/nnlib/data_imagenet.scm`)

```scheme
(import "nnlib")
(load "lib/nnlib/data_imagenet.scm")

(define val-loader
  (ImageNetLoader 'root "~/Data/imagenet-1k" 'split 'val
                  'batch-size 32 'image-size 224 'max-samples 256 'device 'xpu))

(define model (hf-load-pretrained 'convnext-tiny 'device 'xpu))
(no-grad
  (val-loader.for-each
    (lambda (x y)
      (let* ((pred (cadr (tensor-topk (model x) 1 -1 #t)))
             (p0   (((pred.select 0 0) 'select 0 0) 'item))
             (y0   ((y.select 0 0) 'item)))
        (println (format "True: ~a | Pred: ~a"
                         (imagenet-class-name y0) (imagenet-class-name p0)))))))
```

```bash
./litorch examples/deep-learning/imagenet_train.scm --model convnext-tiny --pretrained --eval-only --max-val 500
./litorch examples/deep-learning/imagenet_retrieval_demo.scm --model resnet18 --num-classes 20 --max-samples 500
```

---

## 11. Native Compiled Functions (`define-native`), Inline C++ (`c-inline`) & Custom Autograd Kernels

One of LiTorch's unique advantages over Python+PyTorch (inherited from **Lush**) is its **two-tier compiler** — no `setup.py`, no `pybind11`, no `torch.utils.cpp_extension` boilerplate:
- **Tier 1 (Automatic)**: Every `define`, `lambda`, and method compiles to a fast direct-threaded bytecode VM (already faster than CPython 3.13 on pure loops & recursion). Inspect bytecode anytime with `(disassemble fn)`.
- **Tier 2 (`define-native`)**: Annotate argument and return types, and LiTorch transpiles your function directly to **C++17**, compiles it with `g++ -O3 -march=native -shared`, caches the `.so` in `build/native_cache/` by content hash, and loads it seamlessly into the running session (~65–110× faster than the VM!).

### 11.1 Compiling Typed Lisp Functions to C++17 (`define-native`)

Supported native types: `int64`, `int32`, `float64`/`double`, `float32`/`float`, `bool`, `void`, `string`, `pointer`, `f32*`, `f64*`, `i64*`, `tensor`.

```scheme
(define-native (sum-squares (n int64) -> int64)
  "Compute sum_{i=0}^{n-1} i^2 in compiled C++17."
  (let ((acc (int64 0)))
    (for (i 0 n)
      (setq acc (+ acc (* i i))))
    acc))

(sum-squares 1000000)
(c-source sum-squares)   ; inspect the exact C++17 code LiTorch generated!
```

### 11.2 Zero-Copy Native PyTorch Tensor Loops

Access raw `float*` / `double*` / `int64_t*` pointers of contiguous `torch::Tensor`s directly via `tensor-data-f32`, `aref`, and `aset!`:

```scheme
(define-native (native-saxpy! (a float32) (x tensor) (y tensor) -> void)
  "In-place y[i] += a * x[i] on contiguous float32 PyTorch tensors."
  (let ((px (tensor-data-f32 x))
        (py (tensor-data-f32 y))
        (n  (tensor-numel x)))
    (for (i 0 n)
      (aset! py i (+ (aref py i) (* a (aref px i)))))))

(define u (tensor '(1.0 2.0 3.0 4.0) 'dtype 'float32))
(define v (tensor '(10.0 20.0 30.0 40.0) 'dtype 'float32))
(native-saxpy! 2.0 u v)
v ; => (12.0 24.0 36.0 48.0)
```

### 11.3 Embedding Raw Inline C++17 (`c-inline`)

Need direct access to `libtorch` ATen C++ APIs, STL containers, POSIX syscalls, or compiler intrinsics? Drop raw C++17 right inside `define-native` using `(c-inline "...")` — Lisp parameter `x` is automatically bound as C++ variable `v_x` (with hyphens turned into underscores):

```scheme
;; Example 1: GCC bit-count intrinsic
(define-native (popcount64 (x int64) -> int64)
  "Count set bits in a 64-bit integer using __builtin_popcountll."
  (c-inline "__builtin_popcountll(static_cast<unsigned long long>(v_x))"))

(popcount64 255) ; => 8

;; Example 2: Inline C++17 directly calling libtorch ATen C++ APIs!
(define-native (cpp-l2-norm-rows (mat tensor) -> tensor)
  "Normalize each row of a 2D float32 tensor in inline C++17."
  (c-inline
    "[&]() -> torch::Tensor {
       auto m = v_mat.contiguous().to(torch::kFloat32);
       auto norms = m.norm(2, /*dim=*/-1, /*keepdim=*/true).clamp_min(1e-8);
       return m / norms;
     }()"))

(cpp-l2-norm-rows (tensor '((3.0 4.0) (0.0 5.0))))
;; => ((0.6 0.8) (0.0 1.0))
```

> **Real-world examples in this repo:** `lib/nnlib/data_mnist.scm`, `lib/nnlib/data_imagenet.scm`, and `lib/nnlib/hub.scm` (our zero-dependency `.safetensors` reader!) are all written using `define-native` + `c-inline`.

### 11.4 Differentiable Custom C++17 Kernels (`define-native-autograd`)

Write a fused C++17 forward AND backward pass that hooks directly into PyTorch's `torch::autograd::Function` engine — with zero Python/Scheme overhead during backprop:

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

See [examples/core/bench_fib.scm](../examples/core/bench_fib.scm) and [docs/compiler.md](compiler.md) for full details and benchmarks.

---

## 12. Beyond PyTorch: Homoiconicity, Inline C++, Live Interactivity & Self-Debugging

At first glance, LiTorch looks like a Lisp skin over `libtorch`. In practice, four properties of Lisp + Lush make entire workflows effortless in LiTorch that are clumsy, brittle, or impossible in Python + PyTorch:

### 12.1 Homoiconicity (Code Is Data): Build Your Own Neural DSLs

Python's syntax is fixed: you cannot introduce new binding forms, declarative architecture blocks, or compile-time code generators without fragile `ast` transforms, metaclasses, or string `eval`.

Because Scheme is **homoiconic** — every expression is just a nested Lisp list — a 12-line `define-macro` can transform high-level specifications into compiled classes or loops at **compile time** with zero runtime cost:

```scheme
(import "nnlib")

;; Define a declarative neural-architecture DSL macro at compile time!
(define-macro (define-mlp name dims . opts)
  (let* ((act (if (null? opts) 'GELU (car opts)))
         (layers
           (let loop ((ds dims) (acc '()))
             (if (or (null? ds) (null? (cdr ds)))
                 (reverse acc)
                 (let ((lin `(Linear ,(car ds) ,(cadr ds)))
                       (last? (null? (cddr ds))))
                   (loop (cdr ds)
                         (if last?
                             (cons lin acc)
                             (cons (list act) (cons lin acc)))))))))
    `(define-class ,name (Module)
       (fields net)
       (constructor () (setq net (Sequential ,@layers)))
       (method (submodules) (list net))
       (method (forward x) (net x)))))

;; One declarative line expands into a full Module subclass:
(define-mlp Classifier (784 256 128 10) GELU)
(define model (Classifier))
(println "Params:" (model.num-parameters) "Out:" ((model (tensor-randn '(4 784))) 'shape))
```

In fact, much of LiTorch itself is built on homoiconicity:
- **`{W @ x + b}`** (`lib/infix.scm`) and **`[2:6, ::-1]`** slicing are Lisp macros expanding into standard prefix calls.
- **`for` and `while`** are plain macros in `lib/prelude.scm`.
- **Colon reader macros** (`define-colon-macro`) let you define REPL shorthand like `:p obj`.
- **`(dwim "...")`** (`packages/dwim`) is a compile-time macro that inspects the enclosing function signature and local variables (`%compile-context`) and emits real VM-compiled code directly in place.

### 12.2 Interspersing Scheme and Bare-Metal C++17 in the Same File

In Python + PyTorch, dropping below Python when a loop, custom data parser, DSP filter, or non-standard backward pass is slow means leaving Python entirely for `setup.py`, `pybind11`, `CMake`, and `torch.utils.cpp_extension` (or wrestling with `torch.compile` graph breaks).

In LiTorch, **Scheme and C++17 live side by side in the same `.scm` file** — even inside the same function:
- Use **`define-native`** for typed numeric/tensor loops compiled with `g++ -O3 -march=native` (~65–110× faster than the VM) and cached automatically by content hash.
- Use **`c-inline`** to embed raw C++17 calling `libtorch` ATen C++, POSIX I/O, or SIMD intrinsics directly.
- Use **`define-native-autograd`** to write both the fused C++17 forward and backward passes in one self-contained Lisp form, registered directly as a native `torch::autograd::Function` with zero interpreter callbacks during backprop.
- Inspect the exact generated C++ anytime with `(c-source my-fn)`.

This is not a toy escape hatch—LiTorch's own MNIST loader ([data_mnist.scm](../lib/nnlib/data_mnist.scm)), streaming ImageNet-1k Parquet reader ([data_imagenet.scm](../lib/nnlib/data_imagenet.scm)), zero-dependency Hugging Face `.safetensors` reader ([hub.scm](../lib/nnlib/hub.scm)), and differentiable Eurorack BPTT synthesizer filters ([modular_dsp.scm](../packages/modular/modular_dsp.scm)) are all written directly in `.scm` files this way.

### 12.3 Live Non-Blocking Interactivity & Hot-Patching Running Objects

In Python, starting a Qt GUI (`app.exec()`), an interactive plot, or a real-time simulation blocks the interpreter prompt—and editing a class file (`importlib.reload`) creates a *new* class object, leaving existing instances stuck on the old methods.

In LiTorch:
1. **GUIs, 3D viewports, MuJoCo physics, and real-time audio never block the REPL.** You can keep typing expressions while training dashboards, 3D scenes, or synthesizers run live.
2. **Methods can be added or redefined live on already-instantiated objects** with `define-method`—without restarting or losing trained weights:
   ```scheme
   ;; Attach a new helper method to `Classifier` AFTER `model` was already trained!
   (define-method (Classifier predict-class x)
     (cadr (tensor-topk (self x) 1 -1 #t)))

   (model.predict-class (tensor-randn '(4 784))) ; works immediately on existing `model`!
   ```
3. **Deterministic Reference-Counted GC**: Non-cyclic objects—including multi-gigabyte GPU/CPU tensors—are freed **immediately** when leaving scope (`(gc-stats)`), avoiding sudden OOM spikes from delayed generational garbage collection.

### 12.4 LiTorch Is Its Own Debugger (`Ctrl-C` & `(break)`)

In Python, pressing `Ctrl-C` during a long training run throws `KeyboardInterrupt`, unwinding and **destroying** your stack frames and local variables; even `pdb` drops you into a restricted command prompt separate from your normal REPL.

In LiTorch, **the language itself is its own debugger**:
- Hit **`Ctrl-C`** at any moment—or place `(break)` conditionally inside a training loop (e.g. `(when (nan? loss-val) (break "NaN detected"))`)—and execution pauses **in place**, opening a full LiTorch REPL **inside the exact lexical scope of the paused frame**:
  ```scheme
  ;; Inside the break prompt (`break[1]>`) you have the ENTIRE LiTorch language:
  break[1]> loss                        ; inspect any local tensor or scalar
  break[1]> x.shape                     ; check shapes, grads, stats
  break[1]> (opt.set-lr! 0.0001)        ; lower the learning rate mid-run!
  break[1]> (setq grad-clip 1.0)        ; mutate local variables directly!
  break[1]> (define-method (MyNet forward x) ...) ; even hot-patch a buggy method!
  break[1]> :c                          ; resume execution right where it paused!
  ```
- Inspect any function's bytecode with `(disassemble fn)`, generated C++ with `(c-source fn)`, docstrings with `(help sym)`, and object internals with `:p obj` — all without ever leaving the running session.

---

# Part III — Advanced AI, Scientific Computing & Interactive Systems

## 13. Energy-Based Models (EBM) & World Models (CTP-JEPA)

### Modular Energy-Based Models (`lib/nnlib/ebm.scm`)

An `EBM` is a trainable scalar cost module $F(x, y) \to \mathbb{R}$, cleanly separated from its inference container (`Inferencer`) and training loss (`EBMLoss`):

```scheme
(import "nnlib")

(define enc-x (Sequential (Linear 2 32) (GELU) (Linear 32 8)))
(define enc-y (Embedding 4 8))
(define ebm   (JointEmbeddingEBM enc-x enc-y (MSECost)))

;; Wrap the EBM in an Inferencer (GDInfer, AdamInfer, LangevinInfer, DiscreteInfer, CEMInfer)
(define infer    (DiscreteInfer ebm '(0 1 2 3) 'beta 1.0))
(define loss-mod (GibbsNLLLoss infer))
(define trainer  (Trainer loss-mod 'loss-fn 'model-loss 'optimizer "Adam" 'lr 0.02))
```

```bash
./litorch examples/deep-learning/ebm_demo.scm         # live Qt 6 energy landscape during training
./litorch examples/deep-learning/ctp_jepa_demo.scm    # Causal Temporal JEPA & action-conditioned MPC
```

---

## 14. Numerical Optimization, Meta FAISS & Differentiable Associative Memory

### Second-Order & Quasi-Newton Optimization (`lib/optim.scm`)

Strong-Wolfe & Armijo line searches, `linear-cg`, 5 nonlinear CG variants (`PolakRibiereCG`, `FletcherReevesCG`, `HestenesStiefelCG`, `DaiYuanCG`, `HagerZhangCG`), `BFGS`, `LBFGS`, matrix-free `NewtonCG` (Pearlmutter HVP), `BarzilaiBorwein`, and `NelderMead`:

```scheme
(import "optim")

(define (himmelblau x)
  (let ((a (x 'select 0 0)) (b (x 'select 0 1)))
    {(a**2 + b - 11.0)**2 + (a + b**2 - 7.0)**2}))

(minimize himmelblau (tensor '(0.0 0.0)) 'method 'pr-cg 'tol 1e-7)
(minimize himmelblau (tensor '(0.0 0.0)) 'method 'lbfgs 'tol 1e-7)
```

```bash
./litorch examples/applied-math/optim_demo.scm
./litorch examples/applied-math/optim_gui_demo.scm  # click anywhere to race optimizers live!
```

### Meta FAISS & Differentiable Key-Value `AssociativeMemory`

```scheme
(import "nnlib")

;; y = SUM_{i in top-m(q)} a_i v_i, with FAISS top-m search + exact PyTorch autograd!
(define mem (AssociativeMemory 50000 64 32
              'similarity 'cosine
              'normalization 'entmax15
              'temperature 0.2
              'learnable-temp #t
              'top-m 32
              'faiss-factory "HNSW32"
              'sync-every 20))

(define q   (tensor-requires-grad! (tensor-randn '(8 64)) #t))
(define ret (mem 'retrieve q)) ; dict('output, 'weights, 'scores, 'indices)
(((dict-ref ret 'output) 'sum) 'backward!)
```

```bash
./litorch examples/algorithms/faiss_demo.scm
./litorch examples/deep-learning/associative_memory_demo.scm
```

---

## 15. Live Non-Blocking Qt 6 GUIs, Image Processing, 3D Graphics, Games & MuJoCo

In LiTorch, **Qt 6 windows run concurrently with the REPL** — you can edit widgets, inspect variables, or change model parameters live while windows animate:

```scheme
(import "gui")

(define win    (Window "Live LiTorch" 420 220))
(define layout (VBox))
(define lbl    (Label "Slider value: 50"))
(define sld    (Slider 'horizontal 0 100 50))
(define btn    (Button "Reset"))

(sld 'on-change! (lambda (v) (lbl 'set-text! (format "Slider value: ~a" v))))
(btn 'on-click!  (lambda ()  (sld 'set-value! 50)))

(layout 'add! lbl) (layout 'add! sld) (layout 'add! btn)
(win 'set-layout! layout)
(win 'show!)
;; Your REPL prompt stays live — try `(sld 'set-value! 88)`!
```

```bash
./litorch examples/gui-plotting/qt_widgets_demo.scm     # Qt 6 widgets, sliders & timed painting
./litorch examples/vision/image_demo.scm          # Tensor image processing (Canny, Harris, FFT, SSIM)
./litorch examples/3d-cad/gl3d_demo.scm           # Qt 6 + OpenGL 3.3 Core 3D studio
./litorch examples/simulation-games/raylib_demo.scm         # raylib 5.5 60 FPS 3D Tensor terrain & GLSL shaders
./litorch examples/simulation-games/mujoco_demo.scm          # MuJoCo 3D robotics + PyTorch DARE-LQR
./litorch examples/simulation-games/truck_backer_upper.scm   # Widrow-Nguyen (1989) Truck Backer-Upper (BPTT)
./litorch examples/simulation-games/lunar_lander.scm           # Lunar Lander arcade game (with PD Autopilot)
./litorch examples/simulation-games/air_taxi.scm               # Neon skyline Air Taxi game
./litorch examples/simulation-games/spacewar.scm               # Orbital Spacewar! around Jupiter
```

---

## 16. Audio DSP, Real-Time MIDI, Modular Synthesis, FFI, RPC & DWIM

### Audio DSP, Real-Time MIDI & Differentiable Modular Synths

```bash
./litorch examples/music-audio/audio_demo.scm             # Time-Domain CQT, LPC, Cepstrum, TD-PSOLA
./litorch examples/music-audio/music_synth_demo.scm       # PipeWire/ALSA audio & MIDI polyphonic synth
./litorch examples/music-audio/poly_analog_synth.scm      # "PolyPutney D" 8-voice Minimoog/VCS3 synth
./litorch examples/music-audio/modular_demo.scm           # Differentiable Eurorack inverse synthesis
./litorch examples/music-audio/modular_matrix_gui.scm     # VCS3 / MatrixBrute pin-matrix GUI + Autograd Match
./litorch examples/music-audio/jazz_composer_demo.scm     # Bebop/Hardbop jazz composer + neural synth
```

### C/C++ FFI, Distributed Tensor RPC & DWIM

```scheme
;; Dynamic C FFI (`libm`, `libc` callbacks, C++ Tensor extensions — see examples/core/ffi_demo.scm)
(define libm  (ffi-open "libm.so.6"))
(define hypot (ffi-fn libm "hypot" '(double double) 'double))
(hypot 3.0 4.0) ; => 5.0

;; Lush-style Remote Interpreters & Parallel Binary Tensor RPC (`lib/remote.scm`)
(import "remote")
(define pool (WorkerPool 4))
(pool 'eval-all '(define (square-t t) (* t t)))
(define res (pool 'map (lambda (i) `(square-t ,(tensor-full '(4) (* 1.0 (+ i 1)))))))
(pool 'close!)

;; DWIM ("Do What I Mean") code synthesis (`packages/dwim`)
(define (fibo n)
  (dwim "return the n-th Fibonacci number using an iterative loop"))
```

---

## Where to Go Next

- Run the live showcase: `./litorch examples/core/teaser.scm`
- Browse all 35+ categorized demos: [examples/README.md](../examples/README.md)
- Read detailed reference manuals for each subsystem: [docs/README.md](README.md)
