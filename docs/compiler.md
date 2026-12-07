# Compilers & Performance Guide

LiTorch has a **two-tier compilation architecture** on top of its core Scheme evaluator:

1. **Bytecode Compiler & Direct-Threaded Stack VM** ([src/vm.hpp](file:///home/yann/Projects/litorch/src/vm.hpp), [src/vm.cpp](file:///home/yann/Projects/litorch/src/vm.cpp)) — runs automatically on every `define`, `lambda`, `let`, OOP `method`, and `constructor`, giving ~25–50× faster execution than tree-walking and outperforming CPython 3.13 on pure Lisp while keeping 100% dynamic Scheme semantics.
2. **Lush-Style C/C++ Transpiler** ([lib/compiler.scm](file:///home/yann/Projects/litorch/lib/compiler.scm)) — compiles typed Lisp functions and zero-copy PyTorch tensor kernels directly into C++17 shared libraries with `g++ -O3 -march=native`, delivering native C/SIMD speeds (~45–75× faster than Python 3.13) with instant content-hashed `.so` caching.

---

## 1. Benchmark Comparison (`examples/bench_fib.scm` vs `examples/bench_fib.py`)

| Benchmark | Result | Original Tree-Walker | Python 3.13.2 | LiTorch Bytecode VM | LiTorch `define-native` |
|---|---|---:|---:|---:|---:|
| `fib-rec(30)` (~2.69M calls) | `832040` | ~1213 ms | ~50.0 ms | **~42–45 ms** | **~0.62–0.69 ms** |
| `fib-iter(80)` × 10,000 (~800K iters) | `23416728348467685` | ~476 ms | ~11.0 ms | **~8.6–9.9 ms** | **~0.22–0.26 ms** |

---

## 2. Tier 1 — Bytecode Compiler & Stack VM

### Automatic Compilation
Every function (`(define (f ...) ...)`), `lambda`, OOP `constructor`/`method`/`define-method`, and top-level `let` is automatically compiled into a `ProtoObj` + `VmClosureObj` unless its body contains dynamic meta-programming forms (`define-class`, `define-macro`, `eval`, `load`, `help`, `doc`), in which case it transparently uses the AST evaluator.

### Key Optimizations
- **32-bit Fixed-Width Bytecode & Computed Goto**: Each instruction packs `(op:8, a:8, b:16)`. Under GCC/Clang, hot opcodes dispatch directly via `goto *kDispatch[op]` so each opcode gets its own branch-predictor slot.
- **Pre-Allocated Value & Call-Frame Stacks**: Non-escaping calls reuse a contiguous `Val` stack and pre-allocated `CallFrame` array—zero heap allocations per call.
- **Lexical Slots & Selective Boxing (`BoxObj`)**: Local variables live directly in stack slots. Only variables that are *both* captured by an inner closure *and* mutated (or bound by `letrec`) allocate a GC-traced `BoxObj`.
- **Tail-Call Optimization & Direct Named-`let` Loops**:
  - `OP_TAIL_CALL` reuses the active VM frame in O(1) stack and heap space.
  - Tail-only named-`let` loops (such as `(let loop ((i n) (a 0) (b 1)) ...)`) compile directly to `OP_SET_LOCAL_POP` + `OP_JUMP` with zero closures and zero call frames.
- **Inline Global Slot Caching**: `OP_GET_GLOBAL` caches the node-stable `Val*` slot pointer from `EnvObj::bindings_` on first call, turning subsequent global lookups into a single pointer dereference.
- **Fused Local Superinstructions**: Unshadowed primitives compile to fused instructions (`ADD_LOCAL_IMM`, `SUB_LOCAL_IMM`, `LT_LOCAL_IMM`, `EQ_LOCAL_IMM`, `ADD_LOCAL_LOCAL`, `ADD2`, `SUB2`, `MUL2`, `DIV2`, `CAR1`, `CDR1`, `CONS2`, etc.). `EnvObj::prim_epoch()` tracks if a user ever redefines `+`, `-`, `<`, etc. at runtime and automatically falls back to dynamic dispatch.
- **Deterministic Reference-Count Cleanup**: At the exit of every non-tail `let`/`let*`/`letrec` block, the compiler emits `OP_CLEAR_LOCALS` so heap objects (including large PyTorch `Tensor`s) are freed immediately on scope exit.

### Inspecting Bytecode (`disassemble`)
Use `(disassemble proc)` in the REPL to inspect any compiled function:

```scheme
litorch> (define (fib-rec n) (if (< n 2) n (+ (fib-rec (- n 1)) (fib-rec (- n 2)))))
litorch> (disassemble fib-rec)
Disassembly of (fib-rec n) (params=1, locals=1, upvals=0):
  0000  LT_LOCAL_IMM       local[0], 2
  0001  JUMP_IF_FALSE      -> 4
  0002  GET_LOCAL          0
  0003  RETURN
  0004  GET_GLOBAL         fib-rec
  0005  SUB_LOCAL_IMM      local[0], 1
  0006  CALL               1
  0007  GET_GLOBAL         fib-rec
  0008  SUB_LOCAL_IMM      local[0], 2
  0009  CALL               1
  0010  ADD2
  0011  RETURN
```

---

## 3. Tier 2 — Lush-Style C/C++ Transpiler (`define-native`)

Inspired by Lush's `dhc-make`, [lib/compiler.scm](file:///home/yann/Projects/litorch/lib/compiler.scm) is loaded automatically at startup and transpiles typed Lisp directly into C++17 shared libraries, compiling with `g++ -O3 -march=native -shared` and hot-loading via `ffi-load-extension`.

### Defining Single Native Functions (`define-native`)
```scheme
(define-native (fib-native (n int64) -> int64)
  "Native C-compiled recursive Fibonacci."
  (if (< n 2)
      n
      (+ (fib-native (- n 1)) (fib-native (- n 2)))))
```
- Leading docstrings are automatically attached via `set-doc!` so `(help fib-native)` and `(doc fib-native)` work just like normal Scheme functions.
- Generated `.cpp` and `.so` artifacts are cached by 64-bit FNV-1a content hash in `build/native_cache/` (`*native-cache-dir*`). Re-running unchanged definitions loads from cache in **< 1 ms**.
- **Fast scalar compiles**: Functions that do not reference `tensor` include the lightweight [include/litorch_ffi_core.hpp](file:///home/yann/Projects/litorch/include/litorch_ffi_core.hpp) (no `<torch/torch.h>`), compiling in ~0.1 s even on a cold cache. Functions using `tensor` automatically include [include/litorch_ffi.hpp](file:///home/yann/Projects/litorch/include/litorch_ffi.hpp) and link `libtorch`.

### Mutually Recursive Modules (`define-native-module`)
Compile multiple functions (including mutually recursive ones or shared helpers that GCC can inline) into one `.so`:

```scheme
(define-native-module
  ((nat-even? (n int64) -> bool)
   "Return #t if non-negative n is even."
   (if (= n 0) #t (nat-odd? (- n 1))))
  ((nat-odd? (n int64) -> bool)
   "Return #t if non-negative n is odd."
   (if (= n 0) #f (nat-even? (- n 1)))))
```

### Supported Native Types

| LiTorch Type | Aliases | C++ Type |
|---|---|---|
| `int64` | `long` | `int64_t` |
| `int32` | `int` | `int32_t` |
| `float64` | `double` | `double` |
| `float32` | `float` | `float` |
| `bool` | — | `bool` |
| `void` | — | `void` |
| `string` | — | `std::string` |
| `pointer` | `ptr` | `void*` |
| `f32*`, `f64*`, `i64*`, `i32*` | — | `float*`, `double*`, `int64_t*`, `int32_t*` |
| `tensor` | — | `torch::Tensor` |

### Supported Native Forms & Operations
- **Control flow**: `if`, `cond` (with `else`), `when`, `unless`, `begin`, `return`, `while`, `for` (`(for (i start end [step]) body...)`).
- **Locals & mutation**:
  - `(let ((x init) ((acc int64) 0)) body...)` / `(let* ...)` — unannotated bindings use C++ `auto`; annotated `((var type) init)` emits an explicit C++ type.
  - `(set! x expr)` and multi-pair `(setq a e1 b e2 ...)`.
- **Casts**: `(int64 x)`, `(int32 x)`, `(float64 x)`/`(double x)`, `(float32 x)`/`(float x)`, `(bool x)`.
- **Arithmetic, comparisons, logic, bitwise**: `+`, `-`, `*`, `/`, `modulo`/`remainder`/`%`, `=`, `!=`, `<`, `<=`, `>`, `>=`, `and`, `or`, `not`, `bit-and`, `bit-or`, `bit-xor`, `bit-shl`, `bit-shr`.
- **Math library (`<cmath>`)**: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `exp`, `log`, `log2`, `log10`, `sqrt`, `abs`, `fabs`, `floor`, `ceil`, `round`, `pow`/`expt`, `min`, `max`, `hypot`, `fmod`.
- **Lush-style inline C++ escape hatch (`c-inline`)**:
  ```scheme
  (define-native (popcount64 (x int64) -> int64)
    "Count set bits using GCC __builtin_popcountll."
    (c-inline "__builtin_popcountll(static_cast<unsigned long long>(v_x))"))
  ```
  *(Note: Lisp parameter/local `x` maps to C++ variable `v_x`.)*

### Writing Zero-Copy SIMD PyTorch Tensor Kernels
Use `tensor-data-f32`, `tensor-data-f64`, `tensor-data-i64`, `tensor-data-i32`, `tensor-numel`, `tensor-size`, `tensor-zeros-f32`, `tensor-zeros-f64`, `aref`, and `aset!` to write custom C++/AVX2 kernels directly in Lisp:

```scheme
;; In-place SAXPY kernel: y[i] += a * x[i]
(define-native (native-saxpy! (a float32) (x tensor) (y tensor) -> void)
  "Compute y[i] += a * x[i] in-place on contiguous float32 PyTorch tensors."
  (let ((px (tensor-data-f32 x))
        (py (tensor-data-f32 y))
        (n  (tensor-numel x)))
    (for (i 0 n)
      (aset! py i (+ (aref py i) (* a (aref px i)))))))

;; Allocating and returning a new PyTorch Tensor
(define-native (native-relu-add (a tensor) (b tensor) -> tensor)
  "Elementwise max(0, a + b) returning a new float32 PyTorch tensor."
  (let* ((n (tensor-numel a))
         (out (tensor-zeros-f32 n))
         (pa (tensor-data-f32 a))
         (pb (tensor-data-f32 b))
         (po (tensor-data-f32 out)))
    (for (i 0 n)
      (let ((s (+ (aref pa i) (aref pb i))))
        (aset! po i (if (> s (float32 0.0)) s (float32 0.0)))))
    out))
```

### Inspecting Generated C++ & Configuration
- `(c-source fn-name)` — prints the exact generated C++17 source code for `fn-name`.
- `(c-source-string 'fn-name)` — returns the generated C++17 source as a string (or `#f`).
- `*native-cache-dir*` — directory storing cached `.cpp` and `.so` artifacts (default `"build/native_cache"`).
- `*native-verbose*` — set `(setq *native-verbose* #t)` to log each cold compilation.
