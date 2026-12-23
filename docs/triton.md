# Zero-Python AOT Triton GPU Kernels (`packages/triton`)

`packages/triton` brings **OpenAI Triton** GPU kernel programming and **automatic homoiconic forward + backward GPU kernel fusion** to LiTorch — with **zero Python at runtime**.

On a cache miss, LiTorch invokes Triton's compiler **once** (`scripts/triton_aot_compile.py`) to compile the kernel Ahead-of-Time (AOT) into a native GPU binary:
- **Intel Arc XPU (`USE_XPU=1`)**: SPIR-V (`.spv`) loaded via Level Zero (`libze_loader.so.1`) + SYCL directly onto PyTorch's active XPU queue (`c10::xpu::getCurrentXPUStream().queue()`).
- **NVIDIA CUDA (`USE_CUDA=1`)**: CUBIN/PTX loaded via the CUDA Driver API (`libcuda.so.1`) directly onto PyTorch's active CUDA stream (`c10::cuda::getCurrentCUDAStream().stream()`).

The compiled binary and JSON launch metadata are cached by content hash in `build/triton_cache/`. Every subsequent call — including in brand-new `./litorch` processes — loads the `.spv`/`.cubin` natively through `build/liblitorch_triton.so` with **no Python interpreter involved**.

```
(define-triton ...) / (define-triton-fused ...)
         │
         ▼  [cache miss only — once per unique (source, signature, constexprs)]
scripts/triton_aot_compile.py  ──►  build/triton_cache/<hash>.spv + .json
         │
         ▼  [every runtime call — ZERO Python]
build/liblitorch_triton.so  ──►  PyTorch active SYCL / CUDA stream
```

---

## 1. Setup & Building

`build/liblitorch_triton.so` is an **on-demand native extension** — it is never linked into the core `./litorch` binary (preserving LiTorch's ~10 MiB startup footprint) and is loaded only when you run `(import "triton")`.

### Intel Arc GPU (XPU)
1. Install the Intel PyTorch XPU runtime (`.opt/torch-xpu`) if you haven't already:
   ```bash
   ./scripts/setup_intel_accel.sh --xpu
   ```
2. Install the matching `pytorch-triton-xpu` wheel into `.opt/torch-xpu` (for `torch==2.7.1+xpu`, use `pytorch-triton-xpu==3.3.1`):
   ```bash
   .opt/torch-xpu/bin/python -m pip install --no-deps --index-url https://download.pytorch.org/whl/xpu pytorch-triton-xpu==3.3.1
   .opt/torch-xpu/bin/python -m pip install typing-extensions filelock sympy networkx jinja2 fsspec setuptools packaging numpy
   # If system libze_loader.so symlink is absent (only libze_loader.so.1 is installed):
   ln -sf /usr/lib/x86_64-linux-gnu/libze_loader.so.1 .opt/torch-xpu/lib/libze_loader.so
   ```
3. Build `liblitorch_torch.so` and `liblitorch_triton.so`:
   ```bash
   make -j$(nproc) USE_XPU=1 torch triton
   ```

### NVIDIA CUDA
```bash
pip install triton
make -j$(nproc) USE_CUDA=1 torch triton
```

### Environment Variables
| Variable | Purpose |
|---|---|
| `LITORCH_TRITON_CACHE` | Override AOT cache directory (default: `build/triton_cache`) |
| `LITORCH_TRITON_PYTHON` | Override Python binary used on AOT cache misses (default: `.opt/torch-xpu/bin/python` if present, else `python3`) |

---

## 2. Four Ways to Write Triton GPU Kernels in LiTorch

### 2.1 Homoiconic S-Expression Triton DSL (`define-triton`)

Write GPU kernels in clean Lisp S-expressions with full lexical `let*`, `if`/`when`, `for`, `tl-*` intrinsics, and automatic dtype specialization (`ptr` infers `*fp32`, `*bf16`, `*fp16`, `*fp64`, `*i32`, `*i64` from the live tensor arguments):

```scheme
(import "triton")

(define-triton (vec-add (x-ptr ptr) (y-ptr ptr) (out-ptr ptr) (n i32)
                        (BLOCK constexpr 256))
  (let* ((pid  (tl-program-id 0))
         (offs (+ (* pid BLOCK) (tl-arange 0 BLOCK)))
         (mask (< offs n))
         (x    (tl-load (+ x-ptr offs) 'mask mask))
         (y    (tl-load (+ y-ptr offs) 'mask mask)))
    (tl-store (+ out-ptr offs) (+ x y) 'mask mask)))

(define dev (triton-backend)) ; 'xpu or 'cuda
(define n 100003)
(define x   (tensor-randn (list n) 'dtype 'float32 'device dev))
(define y   (tensor-randn (list n) 'dtype 'float32 'device dev))
(define out (tensor-empty (list n) 'dtype 'float32 'device dev))

;; Launch with 1D/2D/3D grid (int or list) and optional constexpr overrides:
(vec-add (triton-cdiv n 256) x y out n)
(vec-add (triton-cdiv n 512) x y out n 'BLOCK 512 'num-warps 4)
(triton-sync!)
```

#### Fused RMSNorm in the S-Expression DSL
```scheme
(define-triton (rmsnorm-row (out-ptr ptr) (in-ptr ptr) (w-ptr ptr)
                            (row-stride i32) (n-cols i32) (eps fp32)
                            (BLOCK constexpr 1024))
  (let* ((row     (tl-program-id 0))
         (offs    (tl-arange 0 BLOCK))
         (mask    (< offs n-cols))
         (base    (* row row-stride))
         (x       (tl-cast (tl-load (+ in-ptr base offs) 'mask mask 'other 0.0) tl-float32))
         (w       (tl-cast (tl-load (+ w-ptr offs) 'mask mask 'other 0.0) tl-float32))
         (mean-sq (/ (tl-sum (* x x) 'axis 0) n-cols))
         (y       (* x (tl-rsqrt (+ mean-sq eps)) w)))
    (tl-store (+ out-ptr base offs) y 'mask mask)))
```

Supported DSL constructs:
- **Control flow & bindings**: `let`, `let*`, `define`, `set!`, `begin`, `if`, `when`, `unless`, `for` (`(for (k 0 K STEP) ...)`), `while`
- **Operators**: `+`, `-`, `*`, `/`, `//`/`quotient`, `%`/`modulo`, `**`/`expt`, `<`, `<=`, `>`, `>=`, `=`, `!=`, `&`/`bit-and`, `|`/`bit-or`, `^`/`bit-xor`, `<<`, `>>`, `~`/`bit-not`
- **Slicing & attributes**: `(slice a 'all 'newaxis)` → `a[:, None]`, `(attr x field)` → `x.field`, `(tuple a b)`
- **Triton intrinsics**: Any `tl-foo-bar` maps to `tl.foo_bar` (e.g. `tl-program-id`, `tl-arange`, `tl-load`, `tl-store`, `tl-sum`, `tl-max`, `tl-exp`, `tl-rsqrt`, `tl-dot`, `tl-where`, `tl-atomic-add`), with `'kw val` keyword arguments (`'mask mask 'other 0.0 'axis 0`).
- **Portable math**: `tl-tanh`, `tl-softplus`, `tl-gelu`, `tl-silu`, `tl-relu` emit numerically stable implementations that work identically on Intel Arc XPU (SPIR-V) and NVIDIA CUDA.
- **Inspection**: `(triton-source vec-add)` returns the exact generated `@triton.jit` Python source string.

---

### 2.2 Raw Inline `@triton.jit` Python (`define-triton-py`)

Paste any existing Triton kernel verbatim and have LiTorch AOT-compile, cache, and launch it natively with zero Python at runtime:

```scheme
(define-triton-py softmax-row
  ((out-ptr ptr) (in-ptr ptr) (row-stride i32) (n-cols i32) (BLOCK constexpr 256))
  "import triton
import triton.language as tl

@triton.jit
def softmax_row(out_ptr, in_ptr, row_stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_offs = tl.arange(0, BLOCK)
    mask = col_offs < n_cols
    x = tl.load(in_ptr + row * row_stride + col_offs, mask=mask, other=-float('inf')).to(tl.float32)
    x_max = tl.max(x, axis=0)
    num = tl.exp(x - x_max)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * row_stride + col_offs, (num / den).to(out_ptr.dtype.element_ty), mask=mask)
")

(softmax-row rows out inp cols cols)
```

---

### 2.3 Differentiable Custom GPU Ops (`define-triton-autograd`)

Connect custom forward and backward Triton kernels directly into PyTorch's native autograd engine via `autograd-function`:

```scheme
(define-triton-autograd my-custom-gpu-op
  (lambda (ctx x)
    (autograd-save! ctx x)
    ;; launch forward Triton kernel -> return output tensor
    ...)
  (lambda (ctx grad-out)
    (let ((x (car (autograd-saved ctx))))
      ;; launch backward Triton kernel -> return grad tensor (or list of grads)
      ...)))
```

---

### 2.4 Automatic Homoiconic Forward + Backward GPU Fusion (`define-triton-fused`)

Because LiTorch code is homoiconic S-expressions, `define-triton-fused` inspects any plain LiTorch elementwise math expression, builds an SSA tape, performs **source-to-source reverse-mode automatic differentiation**, and synthesizes **both** a fused forward Triton kernel and a fused register-recomputing analytical backward Triton kernel — wrapped automatically in PyTorch `autograd-function`:

```scheme
(define-triton-fused (fused-swiglu-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x))
     (* 0.5 (nn-softplus (- x y)))))

(define x (tensor-randn '(1048576) 'dtype 'float32 'device (triton-backend) 'requires-grad #t))
(define y (tensor-randn '(1048576) 'dtype 'float32 'device (triton-backend) 'requires-grad #t))
(define out (fused-swiglu-gate x y))  ; 1 fused SPIR-V/CUBIN launch (no intermediate DRAM!)
(tensor-backward! (tensor-sum out))   ; 1 fused backward SPIR-V/CUBIN launch!
```

- Supports `+`, `-`, `*`, `/`, `expt`/`pow`, `exp`, `log`, `sqrt`, `abs`, `sin`, `cos`, `tanh`, `nn-sigmoid`, `nn-relu`, `nn-silu`, `nn-gelu`, `nn-softplus`, `square`, `clamp`, `maximum`, `minimum`, and `let`/`let*` common subexpressions.
- Automatically handles `float32`, `bfloat16`, `float16`, and `float64` (computing in fp32 registers and casting back on store).
- Automatically falls back to eager LiTorch execution if called with CPU tensors or mismatched broadcast shapes.
- Inspect the generated forward and backward Triton source via `(triton-source fused-swiglu-gate)` or `(triton-fused-source 'f '(x y) '(+ (tanh x) y))`.

---

## 3. Verified Live Benchmark (Intel Arc 140V XPU)

Measured on Intel Core Ultra 200V (**Intel Arc Graphics 140V**, 64 EUs, Lunar Lake) with `./litorch examples/homoiconic-ai/triton_gpu_demo.scm` (4,194,304 `float32` elements, 40 iterations after warmup):

| Implementation | Latency (ms/iter) | Speedup | Python at Runtime |
|---|---:|---:|---|
| Eager PyTorch XPU (`fused-swiglu-gate`, 9 kernel launches) | 3.61 ms | 1.0× | None |
| **`define-triton-fused` AOT SPIR-V (1 fused kernel launch)** | **0.50 ms** | **7.17×** | **Zero** |

---

## 4. API & Cache Management

| Symbol | Description |
|---|---|
| `(triton-backend)` | Active GPU backend symbol: `'xpu`, `'cuda`, or `'none` |
| `(triton-available?)` | `#t` if an XPU or CUDA GPU is available |
| `(triton-cdiv n d)` | Ceiling integer division `(n + d - 1) // d` for launch grids |
| `(triton-sync!)` | Synchronize active XPU/CUDA stream |
| `(triton-source fn)` | Return generated `@triton.jit` Python source for a defined kernel or fused op |
| `(triton-fused-source name params expr)` | Return `(list fwd-py bwd-py)` source strings for a fused expression |
| `(triton-stats)` | Return dict with `'backend`, `'cache-dir`, `'compiles`, `'disk-hits`, `'mem-hits` |
| `(triton-clear-cache!)` | Clear both in-memory kernel handles and `build/triton_cache/` on disk |

Run the full test suite and benchmark demo:
```bash
./litorch tests/test_triton.scm
./litorch examples/homoiconic-ai/triton_gpu_demo.scm
```
