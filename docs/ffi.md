# C & C++ Foreign Function Interface (FFI) Guide

LiTorch provides two complementary FFI layers:
1. **Dynamic C FFI (`dlopen` + `libffi`)** — bind and call C shared libraries, variadic functions, raw buffers, and pass Scheme closures as C function-pointer callbacks with zero C boilerplate.
2. **Native C++ Extension API (`include/litorch_ffi.hpp`)** — write C++17 extensions (with automatic marshaling for C++ types and `torch::Tensor`) in a few lines and load them dynamically via `(ffi-load-extension "path.so")`.

---

## 1. Dynamic C FFI (`dlopen` + `libffi`)

### Opening Libraries & Binding Functions
```scheme
(define libm (ffi-open "libm.so.6"))
(define c-hypot (ffi-fn libm "hypot" 'double '(double double)))
(c-hypot 3.0 4.0) ; => 5.0

;; Variadic C functions (e.g., snprintf): extra argument types are inferred automatically
(define libc (ffi-open "libc.so.6"))
(define c-snprintf (ffi-fn-variadic libc "snprintf" 'int32 '(pointer size_t string)))
(define buf (ffi-alloc 64))
(c-snprintf buf 64 "val=%lld pi=%.2f" 42 3.14)
(ffi-string buf) ; => "val=42 pi=3.14"
```

### Supported FFI Type Symbols
| Type Symbol | Aliases | C Type | Size |
|---|---|---|---|
| `'void` | — | `void` (return only) | 0 |
| `'bool` | — | `bool` / `uint8_t` | 1 |
| `'int8` | `'i8`, `'char`, `'schar` | `int8_t` | 1 |
| `'uint8` | `'u8`, `'uchar`, `'byte` | `uint8_t` | 1 |
| `'int16` | `'i16`, `'short` | `int16_t` | 2 |
| `'uint16` | `'u16`, `'ushort` | `uint16_t` | 2 |
| `'int32` | `'i32`, `'int` | `int32_t` | 4 |
| `'uint32` | `'u32`, `'uint` | `uint32_t` | 4 |
| `'int64` | `'i64`, `'long`, `'ssize_t` | `int64_t` | 8 |
| `'uint64` | `'u64`, `'ulong`, `'size_t` | `uint64_t` | 8 |
| `'float` | `'float32`, `'f32` | `float` | 4 |
| `'double` | `'float64`, `'f64` | `double` | 8 |
| `'string` | `'cstr`, `'char*` | `const char*` | 8 |
| `'pointer` | `'ptr`, `'void*` | `void*` | 8 |

### Memory, Pointers & Deterministic Refcounted Cleanup
Buffers returned by `ffi-alloc` and `ffi-c-string` attach a `std::free` finalizer to their `PointerObj`—so they are **automatically freed deterministically** the instant their reference count reaches `0` (or earlier via `(ffi-free ptr)`):

| Function | Description |
|---|---|
| `(ffi-open [path])` | `dlopen` shared library (`""`/`#f`/omitted opens the current process) |
| `(ffi-sym lib name)` | Resolve symbol address as `PointerObj` (`dlsym`) |
| `(ffi-fn lib name ret-type arg-types)` | Bind fixed-arity C function |
| `(ffi-fn-variadic lib name ret-type fixed-arg-types)` | Bind variadic C function |
| `(ffi-sizeof type)` | Byte size of FFI type |
| `(ffi-alloc bytes)` | Zero-initialized heap buffer (`calloc`) with automatic refcounted `free` |
| `(ffi-free ptr)` | Explicitly release/free buffer early and null out `ptr` |
| `(ffi-null)` / `(ffi-null? ptr)` | Null pointer constructor and predicate |
| `(ffi-ptr-add ptr byte-offset)` | Borrowed pointer shifted by `byte-offset` bytes |
| `(ffi-peek ptr type [byte-offset])` | Read typed value from memory |
| `(ffi-poke! ptr type val [byte-offset])` | Write typed value to memory |
| `(ffi-string ptr)` | Read null-terminated C string into a Scheme string |
| `(ffi-c-string str)` | Allocate null-terminated mutable C string copy |

---

## 2. Lisp-to-C Callbacks (`ffi-callback`)

`(ffi-callback ret-type arg-types proc)` uses `libffi` closures (`ffi_closure_alloc`) to wrap any Scheme procedure—including lexical closures—as a native C function pointer. Callbacks can be passed directly anywhere a `'pointer` argument is expected (or converted via `(ffi-callback-ptr cb)`):

```scheme
(define libc (ffi-open "libc.so.6"))
(define c-qsort (ffi-fn libc "qsort" 'void '(pointer size_t size_t pointer)))

(define cmp
  (ffi-callback 'int32 '(pointer pointer)
    (lambda (pa pb)
      (let ((a (ffi-peek pa 'int32))
            (b (ffi-peek pb 'int32)))
        (cond ((< a b) -1) ((> a b) 1) (else 0))))))

(c-qsort buf n (ffi-sizeof 'int32) cmp)
```

---

## 3. Zero-Copy PyTorch Tensor ↔ C Interop

Every contiguous `Tensor` exposes its raw memory via `(t 'data-ptr)` / `(tensor-data-ptr t)`, letting C functions operate directly on tensor storage with zero copies:

```scheme
(define ext (ffi-open "build/libcpp_ext_sample.so"))
(define c-scale (ffi-fn ext "c_scale_float32_inplace" 'void '(pointer int64 float)))

(define t (tensor '(1.0 2.0 3.0 4.0) 'dtype 'float32))
(c-scale (t 'data-ptr) (t 'numel) 10.0)
(t '->list) ; => (10.0 20.0 30.0 40.0)
```

---

## 4. Writing Native C++ Extensions (`include/litorch_ffi.hpp`)

Because `litorch` links with `-rdynamic`, native C++ shared libraries loaded via `(ffi-load-extension "path.so")` resolve `litorch::*` and `torch::*` symbols directly.

Include [include/litorch_ffi.hpp](file:///home/yann/Projects/litorch/include/litorch_ffi.hpp) and export `extern "C" void litorch_init(litorch::EnvObj* env)`:

```cpp
#include "litorch_ffi.hpp"
#include <cmath>

extern "C" void litorch_init(litorch::EnvObj* env) {
    // Automatic marshaling for bool, int, int64_t, float, double, std::string, void*, torch::Tensor, Val
    litorch::ffi::register_fn(env, "cpp-distance", [](double x1, double y1, double x2, double y2) {
        return std::hypot(x2 - x1, y2 - y1);
    });

    // Direct torch::Tensor interop — PyTorch autograd flows right through!
    litorch::ffi::register_fn(env, "cpp-affine-relu",
        [](const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& b) {
            return torch::relu(torch::matmul(x, w) + b);
        });

    // Variadic raw builtin when you need arbitrary argument counts or EnvObj* access:
    litorch::ffi::register_raw(env, "cpp-raw-fn", [](const std::vector<litorch::Val>& args, litorch::EnvObj* e) {
        return litorch::Val::make_int(static_cast<int64_t>(args.size()));
    });
}
```

Compile as a shared library (see [examples/core/cpp_ext_sample.cpp](file:///home/yann/Projects/litorch/examples/core/cpp_ext_sample.cpp) and [Makefile](file:///home/yann/Projects/litorch/Makefile)):
```bash
g++ -std=c++17 -O2 -fPIC -shared -Isrc -Iinclude \
    -isystem $TORCH_PREFIX/include -isystem $TORCH_PREFIX/include/torch/csrc/api/include \
    my_ext.cpp -L$TORCH_PREFIX/lib -Wl,-rpath,$TORCH_PREFIX/lib \
    -ltorch -ltorch_cpu -lc10 -o libmy_ext.so
```

Load from Scheme (always registers bindings into the root global environment):
```scheme
(ffi-load-extension "./libmy_ext.so")
(cpp-distance 0 0 3 4) ; => 5.0
```

---

## 5. Lush-Style C/C++ Transpiler (`define-native`, `lib/compiler.scm`)

Loaded automatically at startup, `define-native` transpiles typed Lisp functions (and custom zero-copy PyTorch tensor kernels) directly to C++17, compiles them with `g++ -O3 -march=native -shared` into a content-hashed cache (`build/native_cache/`), and hot-loads them into the live REPL.

- **Lightweight header split**: Scalar/pointer functions include [include/litorch_ffi_core.hpp](file:///home/yann/Projects/litorch/include/litorch_ffi_core.hpp) (no `<torch/torch.h>`, compiling in ~0.1 s); functions referencing `tensor` automatically include [include/litorch_ffi.hpp](file:///home/yann/Projects/litorch/include/litorch_ffi.hpp) and link `libtorch`. Subsequent runs load from cache in < 1 ms.
- **Supported types**: `int64`, `int32`/`int`, `float64`/`double`, `float32`/`float`, `bool`, `void`, `string`, `pointer`, `f32*`, `f64*`, `i64*`, `i32*`, `tensor`.
- **Supported forms**: `if`, `cond`, `when`, `unless`, `begin`, `let`, `let*` (with optional typed locals `((acc int64) 0)`), `set!`, `setq`, `while`, `for` (`(for (i start end [step]) ...)`), `return`, `aref`, `aset!`, `tensor-data-f32`/`f64`/`i64`/`i32`, `tensor-numel`, `tensor-size`, `tensor-zeros-f32`/`f64`, standard math (`sin`, `cos`, `exp`, `log`, `sqrt`, `pow`, `min`, `max`, ...), and `(c-inline "raw C++")` (Lush's inline C/C++ escape hatch — Scheme variables `foo-bar` are exposed as `v_foo_bar`; see the full [Inline C/C++ guide in docs/compiler.md](compiler.md#inline-cc-escape-hatch-c-inline)).
- **Mutually recursive modules**: `(define-native-module ((f ...) ...) ((g ...) ...))` compiles multiple functions into one `.so` with forward prototypes.
- **Inspect generated code**: `(c-source fn-name)` prints the generated C++17 source, and `(help fn-name)` displays the attached docstring.

```scheme
(define-native (native-saxpy! (a float32) (x tensor) (y tensor) -> void)
  "Compute y[i] += a * x[i] in-place at native C++/SIMD speed."
  (let ((px (tensor-data-f32 x))
        (py (tensor-data-f32 y))
        (n  (tensor-numel x)))
    (for (i 0 n)
      (aset! py i (+ (aref py i) (* a (aref px i)))))))
```
