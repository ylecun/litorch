# PyTorch Tensor Class & Deep Learning Reference

LiTorch provides a first-class `Tensor` class backed directly by PyTorch's C++ library (`libtorch`, [src/tensor.hpp](../src/tensor.hpp), [src/tensor.cpp](../src/tensor.cpp)). All `c10::Error` exceptions from PyTorch are converted cleanly into catchable `LispError`s (`(try ... (catch err ...))`).

---

## 1. Functional vs Object-Oriented Method Dispatch

Every `Tensor` supports **both** functional calls (`(tensor-matmul a b)`) **and** object-oriented method calls directly on the tensor (`(a 'matmul b)` or `(send a 'matmul b)`):

```scheme
(define a (tensor '((1.0 2.0) (3.0 4.0)) 'requires-grad #t))
(define b (a 'matmul (a 't)))     ; equivalent to (tensor-matmul a (tensor-t a))
(define s (b 'sum))
(s 'backward!)
(a 'grad)                          ; => #<tensor shape=(2 2) dtype=float32 ...>
(a 'methods)                       ; list all available method symbols on Tensor
```

Optimizers also support both styles: `(opt 'step!)` / `(optim-step! opt)`, `(opt 'zero-grad!)` / `(optim-zero-grad! opt)`, and `(opt 'params)`.

---

## 2. Dtypes, Devices, Type Conversion & Creation Options

Creation functions accept optional `'key value` pairs:
- **`'dtype`**: specify element type explicitly via symbol or string:

  | PyTorch Dtype | Accepted Names / Aliases |
  |---|---|
  | `float32` | `'float32`, `'float`, `'f32` |
  | `float64` | `'float64`, `'double`, `'f64` |
  | `float16` | `'float16`, `'half`, `'f16` |
  | `bfloat16` | `'bfloat16`, `'bf16` |
  | `int8` / `uint8` | `'int8`, `'i8` / `'uint8`, `'u8`, `'byte` |
  | `int16` / `int32` / `int64` | `'int16`, `'i16`, `'short` / `'int32`, `'i32`, `'int` / `'int64`, `'i64`, `'long` |
  | `bool` | `'bool` |
  | `complex64` / `complex128` | `'complex64`, `'c64` / `'complex128`, `'c128` |

  When `'dtype` is omitted from `(tensor data)`, LiTorch infers: all booleans → `bool`, all integers → `int64`, any float → `float32`.
- **`'device`**: `'cpu`, `'xpu`, `'xpu:0`, `'cuda`, `'cuda:0`, etc.
- **`'requires-grad`**: `#t` or `#f`.

### Literal Initialization & Type / Device Conversion Examples
```scheme
;; Specify dtype / device / requires-grad at literal initialization
(define a (tensor '((1 2) (3 4)) 'dtype 'float32))
(define b (tensor '((1 2) (3 4)) 'dtype 'float64 'requires-grad #t))
(define c (tensor '(0 128 255)   'dtype 'uint8))
(define m (tensor '(#t #f #t)    'dtype 'bool))

;; Cast dtype and/or move device on an existing tensor (functional or OOP method)
(tensor-to a 'float64)            ; or (a 'to 'float64)
(tensor-to a 'int32)              ; or (a 'to 'int32)
(tensor-to a 'xpu 'float16)       ; or (a 'to 'xpu 'float16)
(tensor-to a 'cpu)                ; or (a 'to 'cpu)

;; Convert between Tensor and Scheme values
(tensor->list a)                  ; or (a '->list)  -> ((1.0 2.0) (3.0 4.0))
(tensor-item (a [0, 1]))          ; or ((a [0, 1]) 'item) -> 2.0
```

### Creation Functions
| Function | Description |
|---|---|
| `(tensor data [opts...])` | Build tensor from nested lists, vectors, scalars, or another tensor (infers `bool` / `int64` / `float32` automatically) |
| `(tensor-zeros shape [opts...])` | All-zero tensor (default `float32`) |
| `(tensor-ones shape [opts...])` | All-one tensor |
| `(tensor-empty shape [opts...])` | Uninitialized tensor |
| `(tensor-full shape val [opts...])` | Filled with scalar `val` |
| `(tensor-eye n [m] [opts...])` | Identity matrix |
| `(tensor-arange [start] end [step] [opts...])` | Evenly spaced range |
| `(tensor-linspace start end steps [opts...])` | Linearly spaced 1D tensor |
| `(tensor-logspace start end steps [opts...])` | Logarithmically spaced 1D tensor (base 10) |
| `(tensor-rand shape [opts...])` | Uniform random `[0, 1)` |
| `(tensor-randn shape [opts...])` | Standard normal `N(0, 1)` |
| `(tensor-randint low high shape [opts...])` | Random integers in `[low, high)` |
| `(tensor-randperm n [opts...])` | Random permutation of `0..n-1` |
| `(tensor-zeros-like t)`, `(tensor-ones-like t)`, `(tensor-full-like t v)`, `(tensor-rand-like t)`, `(tensor-randn-like t)` | Same shape/dtype/device as `t` |
| `(tensor-from-ptr ptr shape dtype)` | Copy raw C/FFI memory buffer into a `Tensor` |
| `(torch-manual-seed! seed)` | Seed PyTorch RNG |

---

## 3. Metadata, Conversion & Indexing

Methods listed in parentheses can be called directly as `(t 'method ...)`.

- **Inspection**: `tensor-shape` (`shape`), `tensor-size` (`size` — optional `dim`), `tensor-ndim` (`ndim`), `tensor-numel` (`numel`), `tensor-dtype` (`dtype`), `tensor-device` (`device`), `tensor-strides` (`strides`), `tensor-contiguous?` (`contiguous?`), `tensor-requires-grad?` (`requires-grad?`)
- **Conversion & Raw Memory**: `tensor-item` (`item`), `tensor->list` (`->list`), `tensor-clone` (`clone`), `tensor-detach` (`detach`), `tensor-contiguous` (`contiguous`), `tensor-to` (`to` — `(t 'to 'float64)` or `(t 'to 'cuda 'float32)`), `tensor-data-ptr` (`data-ptr` — zero-copy `void*` pointer for C/C++ FFI)
- **Indexing & Slicing**:
  - **PyTorch / NumPy `[...]` bracket syntax**:
    - `(t [2:6, :])`, `(t [1:5, 2:8])`, `(t [:, 0:10:2])`, `(t [:4])`, `(t [5:])` — range slices (also supports space-separated `(t [2:6 :])`)
    - `(t [0, 3])`, `(t [-1, -1])` — integer & negative indexing
    - `(t [::-1])`, `(t [6:1:-2])` — negative-step / reverse slices
    - `(t [..., -1])`, `(t [:, None, :])` — ellipsis (`...`) and axis insertion (`None` / `none`)
    - `(t [i:(+ j 1), k])` — dynamic variables and arbitrary Scheme expressions inside slices
    - `(t [(t 'gt 0.5)])`, `(t [idx, :])` — boolean mask and integer index-tensor indexing
    - `(t [1:3, 1:3] 0.0)` / `(t [0, :2] rhs)` — in-place scalar or tensor slice assignment
  - `(tensor-ref t i1 [i2 ...])` / `(t 'ref i1 ...)` — multi-dimensional indexing
  - `(tensor-set! t i1 [i2 ...] val)` / `(t 'set! i1 ... val)` — mutate element or slice
  - `(tensor-slice t dim start end [step])` / `(t 'slice ...)` (`#f`/`'()` for open bounds)
  - `(tensor-select t dim idx)` (`select`), `(tensor-narrow t dim start len)` (`narrow`)
  - `(tensor-index-select t dim idx-tensor)` (`index-select`), `(tensor-gather t dim idx-tensor)` (`gather`)
  - `(tensor-masked-select t mask)` (`masked-select`), `(tensor-masked-fill t mask val)` (`masked-fill`)
  - `(tensor-where cond x y)`, `(tensor-nonzero t)` (`nonzero`)

---

## 4. Shape Manipulation

`tensor-reshape` (`reshape`), `tensor-view` (`view`), `tensor-transpose` (`transpose` — `dim0 dim1`), `tensor-t` (`t` — 2D transpose), `tensor-permute` (`permute`), `tensor-squeeze` (`squeeze`), `tensor-unsqueeze` (`unsqueeze`), `tensor-flatten` (`flatten` — `[start] [end]`), `tensor-expand` (`expand`), `tensor-repeat` (`repeat`), `tensor-cat` (`(tensor-cat list-of-t [dim])`), `tensor-stack` (`(tensor-stack list-of-t [dim])`), `tensor-split` (`split`), `tensor-chunk` (`chunk`), `tensor-flip` (`flip`), `tensor-roll` (`roll`).

---

## 5. Overloaded Operators, Elementwise Math, In-Place Ops & Comparisons

### PyTorch-Semantics Overloaded Operators
Standard Lisp/Python operators work directly on `Tensor`s (and mixed `Tensor` / scalar operands in either order) using **exact PyTorch semantics** — broadcasting, PyTorch dtype promotion (e.g. `int64 + int -> int64`, `int64 + float -> float32`, `float32 + float -> float32`, `int64 / int64 -> float32`), device preservation (CPU/XPU/CUDA), and full autograd support:

- **Arithmetic**: `+`, `-` (unary negate & n-ary sub), `*` (elementwise), `/` (unary reciprocal & true division), `@` (matrix multiplication, variadic `(@ A B C)`), `//` (PyTorch floor division), `%` / `modulo` (PyTorch remainder, sign of divisor), `quotient` (truncated division), `remainder` (C/Scheme `fmod`, sign of dividend), `**` / `expt` (power), `abs`, `min` / `max` (unary global reduction; n-ary elementwise `minimum`/`maximum` with broadcasting, e.g. `(max x 0.0)` for ReLU).
- **Unary & Binary Math**: `sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan` (1-arg `atan` or 2-arg `atan2`), `sinh`, `cosh`, `tanh`, `floor`, `ceiling`, `round`, `trunc`.
- **Comparisons** (return a `bool` `Tensor` when any operand is a tensor; support variadic chaining via `logical_and`, e.g. `(< 0 x 1)`):
  `=`, `!=`, `<`, `<=`, `>`, `>=`. (Use `(equal? a b)` / `(tensor-equal? a b)` for a single `#t`/`#f` exact tensor equality check.)
- **Bitwise & Boolean Mask Operators**: `&`, `|`, `^`, `~`, `<<`, `>>` (work on both integer tensors and `bool` mask tensors, e.g. `(t [(& (> t 0) (< t 10))])`, `(t [(~ (= t 0))])`).

```scheme
(define x (tensor '(1.0 2.0 3.0) 'requires-grad #t))
(define y (tensor-sum (+ (* 2.0 (** x 2)) (* 3.0 x) 1.0)))
(y 'backward!)
(x 'grad)                       ;; => tensor([7., 11., 15.])

(define z (@ W x))              ;; matrix multiplication
(define pos (x [(& (> x 1) (< x 3))]))  ;; boolean mask indexing

;; Or write the same expressions in infix notation (via {...} or (infix "...")):
(define loss {(2.0*x**2 + 3.0*x + 1.0).sum()})
(define y    {W @ x + b})
(define pos  {x[(x > 1) & (x < 3)]})
```

### Explicit Functional & OOP Tensor Math
- **Binary Arithmetic** (second arg may be a tensor or scalar):
  `tensor-add` (`add`), `tensor-sub` (`sub`), `tensor-mul` (`mul`), `tensor-div` (`div`), `tensor-floor-div` (`floor-div`), `tensor-remainder` (`remainder`), `tensor-pow` (`pow`), `tensor-clamp` (`clamp` — `min max`), `tensor-atan2`, `tensor-maximum`, `tensor-minimum`.
- **In-Place Operations** (mutate receiver and return it):
  `tensor-add!` (`add!`), `tensor-sub!` (`sub!`), `tensor-mul!` (`mul!`), `tensor-div!` (`div!`), `tensor-zero!` (`zero!`), `tensor-fill!` (`fill!`), `tensor-copy!` (`copy!`).
- **Unary Math** (all available as both `tensor-<op>` and `(t '<op>)`):
  `neg`, `abs`, `reciprocal`, `exp`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sqrt`, `rsqrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `sigmoid`, `floor`, `ceil`, `round`, `trunc`, `sign`, `erf`, `lgamma`, `isnan`, `isinf`, `logical-not`.
- **Comparisons & Logic**:
  `tensor-eq` (`eq`), `tensor-ne` (`ne`), `tensor-lt` (`lt`), `tensor-le` (`le`), `tensor-gt` (`gt`), `tensor-ge` (`ge`), `tensor-allclose?` (`allclose?` — `[rtol] [atol]`), `tensor-equal?` (`equal?`), `tensor-logical-and`, `tensor-logical-or`.

---

## 6. Reductions, Sorting & Linear Algebra

### Reductions & Sorting
All accept `(t [dim] [keepdim])` unless noted:
- `tensor-sum` (`sum`), `tensor-mean` (`mean`), `tensor-prod` (`prod`), `tensor-std` (`std`), `tensor-var` (`var`), `tensor-all` (`all`), `tensor-any` (`any`), `tensor-argmin` (`argmin`), `tensor-argmax` (`argmax`)
- `tensor-min` (`min`), `tensor-max` (`max`) — returns `(values indices)` list when `dim` is given
- `tensor-cumsum` (`cumsum` — `dim`), `tensor-cumprod` (`cumprod` — `dim`), `tensor-norm` (`norm` — `[p] [dim] [keepdim]`)
- `tensor-topk` (`topk` — `k [dim] [largest?]`), `tensor-sort` (`sort` — `[dim] [descending?]`), `tensor-argsort` (`argsort`), `tensor-unique` (`unique`)

### BLAS & `torch::linalg`
- `tensor-matmul` (`matmul`), `tensor-mm` (`mm`), `tensor-bmm` (`bmm`), `tensor-mv` (`mv`), `tensor-dot` (`dot`), `tensor-outer`, `tensor-einsum` (`(tensor-einsum "ij,jk->ik" A B)`), `tensor-kron`
- `tensor-trace` (`trace`), `tensor-diag` (`diag`), `tensor-tril` (`tril`), `tensor-triu` (`triu`)
- `linalg-inv`, `linalg-pinv`, `linalg-det`, `linalg-slogdet` (returns `(sign logabsdet)`), `linalg-solve`, `linalg-lstsq` (returns `(sol residuals rank singular-values)`), `linalg-cholesky`, `linalg-qr` (returns `(Q R)`), `linalg-svd` (returns `(U S Vh)`), `linalg-eigh` (returns `(eigenvalues eigenvectors)`), `linalg-matrix-rank`, `linalg-norm`.

### FFT (`torch::fft`)
`fft-fft`, `fft-ifft`, `fft-rfft`, `fft-irfft`, `fft-fft2`, `fft-ifft2`.

---

## 7. Neural Networks (`torch::nn::functional`)

- **Activations**: `nn-relu` (`relu`), `nn-leaky-relu` (`leaky-relu`), `nn-gelu` (`gelu`), `nn-silu` (`silu`), `nn-elu` (`elu`), `nn-sigmoid`, `nn-tanh`, `nn-softmax` (`softmax` — `dim`), `nn-log-softmax` (`log-softmax` — `dim`), `nn-softplus` (`softplus`).
- **Layers & Building Blocks**:
  - `(nn-linear input weight [bias])`
  - `(nn-conv1d input weight [bias] [stride] [padding])`
  - `(nn-conv2d input weight [bias] [stride] [padding] [dilation] [groups])`
  - `(nn-conv3d input weight [bias] [stride] [padding] [dilation] [groups])`
  - `(nn-conv-transpose2d input weight [bias] [stride] [padding] [output-padding])`
  - `(nn-max-pool1d input kernel-size [stride] [padding])`
  - `(nn-avg-pool1d input kernel-size [stride] [padding])`
  - `(nn-max-pool2d input kernel-size [stride] [padding])`
  - `(nn-avg-pool2d input kernel-size [stride] [padding])`
  - `(nn-adaptive-avg-pool2d input output-size)`
  - `(nn-max-pool3d input kernel-size [stride] [padding])`
  - `(nn-avg-pool3d input kernel-size [stride] [padding])`
  - `(nn-layer-norm input normalized-shape [weight] [bias] [eps])`
  - `(nn-batch-norm input running-mean running-var [weight] [bias] [training?] [momentum] [eps])`
  - `(nn-group-norm input num-groups [weight] [bias] [eps])`
  - `(nn-dropout input [p] [training?])`
  - `(nn-embedding indices weight)`
  - `(nn-scaled-dot-product-attention q k v [attn-mask] [is-causal?])`
  - `(nn-pad input pad-list [value])`
- **Losses**:
  `nn-mse-loss`, `nn-l1-loss`, `nn-smooth-l1-loss`, `nn-cross-entropy`, `nn-nll-loss`, `nn-bce-loss`, `nn-bce-with-logits-loss`, `nn-kl-div-loss`, `nn-cosine-similarity`.

---

## 8. Autograd, Optimizers, Serialization & Runtime

### Autograd
- `(tensor-requires-grad! t bool)` / `(t 'requires-grad! bool)`
- `(tensor-backward! t [grad] [retain-graph?])` / `(t 'backward! ...)`
- `(tensor-grad t)` / `(t 'grad)` — returns gradient tensor or `'()`
- `(tensor-zero-grad! t)` / `(t 'zero-grad!)`, `(tensor-retain-grad! t)` / `(t 'retain-grad!)`, `(tensor-grad-fn? t)` / `(t 'grad-fn?)`
- `(with-no-grad thunk)` and prelude macro `(no-grad body...)` — wraps execution in `torch::NoGradGuard`
- `(autograd-grad outputs inputs [grad-outputs] [retain-graph?] [create-graph?])` — supports higher-order derivatives:
  ```scheme
  ;; f(x) = x^3 + 2x => f'(3) = 29, f''(3) = 18
  (define x (tensor 3.0 'dtype 'float64 'requires-grad #t))
  (define y (tensor-add (tensor-pow x 3.0) (tensor-mul x 2.0)))
  (define dy (car (autograd-grad y x #f #t #t)))
  (define d2y (car (autograd-grad dy x)))
  ```
- **Custom Differentiable Functions** (PyTorch `torch.autograd.Function`):
  - `(autograd-function forward-fn backward-fn)` — returns a differentiable procedure backed by `torch::autograd::Function` where `forward-fn` receives `(ctx arg1 ...)` and `backward-fn` receives `(ctx grad-out1 ...)`. Works with Scheme closures and `define-native` kernels; supports multi-input, mixed tensor/scalar args, and multi-output.
  - `(autograd-save! ctx t1 t2 ...)` / `(autograd-saved ctx)` — save/retrieve tensors via PyTorch's `save_for_backward` (with in-place version checking); store any other Lisp values directly on `ctx` with `(dict-set! ctx 'key val)` / `(dict-ref ctx 'key)`.
  - `(define-native-autograd ...)` — compile both forward and backward directly into a zero-overhead C++ `torch::autograd::Function` (see [docs/compiler.md](compiler.md)).

### Optimizers
- `(optim-sgd params-list lr [momentum] [weight-decay])`
- `(optim-adam params-list lr [beta1] [beta2] [eps] [weight-decay])`
- `(optim-adamw params-list lr [beta1] [beta2] [eps] [weight-decay])`
- `(optim-step! opt)` / `(opt 'step!)`, `(optim-zero-grad! opt)` / `(opt 'zero-grad!)`, `(opt 'params)`, `(opt 'kind)`
- Live hyperparameter updates (preserving momentum / Adam moment buffers):
  - `(optim-lr opt)` / `(opt 'lr)`
  - `(optim-set-lr! opt lr)` / `(opt 'set-lr! lr)`
  - `(optim-set-weight-decay! opt wd)` / `(opt 'set-weight-decay! wd)`
  - `(optim-set-momentum! opt m)` / `(opt 'set-momentum! m)` (SGD)

### Serialization & Runtime Info
- `(tensor-save t path)` / `(tensor-load path)`
- `(torch-version)`, `(torch-config)` (full MKL/oneDNN/OpenMP/XPU/CUDA build info)
- `(torch-devices)`, `(torch-default-device)` (`'cuda` → `'xpu` → `'cpu`)
- `(torch-cuda-available?)`, `(torch-cuda-device-count)`, `(torch-cuda-synchronize!)`
- `(torch-xpu-available?)`, `(torch-xpu-device-count)`, `(torch-xpu-synchronize! [dev-idx])` (Intel Arc GPU / XPU)
- `(torch-mkldnn-available?)`, `(torch-openmp-available?)`
- `(torch-num-threads)`, `(torch-set-num-threads! n)`

<!-- doc-nav -->
---

← Previous: [Pattern Matching & DL Systems](systems.md) · [Documentation Index](README.md) · Next: [nnlib Deep Learning](nnlib.md) →
