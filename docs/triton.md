# Zero-Python AOT Triton GPU Kernels (`packages/triton`)

`packages/triton` brings **OpenAI Triton** GPU kernel programming and **automatic homoiconic forward + backward GPU kernel fusion** to LiTorch — with **zero Python at runtime**.

On a cache miss, LiTorch compiles the kernel Ahead-of-Time (AOT) into a native GPU binary/shader:
- **Apple Silicon Metal / MPS (macOS — built automatically by `make`)**: Homoiconic S-expression and fused SSA kernels compile directly in pure LiTorch Scheme to **Apple Metal Shading Language (`.metal`)** with **zero Python even on cache misses**, and launch via `MTLComputeCommandEncoder` directly onto PyTorch's active `at::mps::getCurrentMPSStream()`.
- **Intel Arc XPU (`USE_XPU=1`)**: SPIR-V (`.spv`) compiled via `scripts/triton_aot_compile.py` and loaded via Level Zero (`libze_loader.so.1`) + SYCL directly onto PyTorch's active XPU queue (`c10::xpu::getCurrentXPUStream().queue()`).
- **NVIDIA CUDA (`USE_CUDA=1`)**: CUBIN/PTX compiled via `scripts/triton_aot_compile.py` and loaded via the CUDA Driver API (`libcuda.so.1`) directly onto PyTorch's active CUDA stream (`c10::cuda::getCurrentCUDAStream().stream()`).

The compiled shader/binary and JSON launch metadata are cached by content hash in `build/triton_cache/`. Every subsequent call — including in brand-new `./litorch` processes — loads the `.metal`/`.spv`/`.cubin` artifact natively through `build/liblitorch_triton.so` with **no Python interpreter involved**:

```
(define-triton ...) / (define-triton-fused ...)
         │
         ├──► [macOS / Apple Silicon MPS — pure Scheme, ZERO Python even on cache miss]
         │    packages/triton/metal.scm      ──►  build/triton_cache/<hash>.metal + .json
         │
         └──► [Linux XPU / CUDA — cache miss only, once per (source, signature, constexprs)]
              scripts/triton_aot_compile.py  ──►  build/triton_cache/<hash>.spv/.cubin + .json
                        │
                        ▼  [every runtime call — ZERO Python]
              build/liblitorch_triton.so     ──►  PyTorch active MPS / SYCL / CUDA stream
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

### Apple Silicon (macOS — Metal / MPS)
Built automatically out of the box on macOS (zero extra Python packages required):
```bash
make -j$(sysctl -n hw.ncpu)
./litorch tests/test_triton.scm
./litorch examples/homoiconic-ai/triton_gpu_demo.scm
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
| `LITORCH_TRITON_PYTHON` | Override Python binary used on XPU/CUDA AOT cache misses or `define-triton-py` AST lowering (default: `.opt/torch-xpu/bin/python` if present, else `.venv/bin/python3` / `python3`) |

---

## 2. Effortless High-Level APIs (Start Here!)

You rarely need to write low-level pointer arithmetic to get Triton GPU speedups in LiTorch:

### 2.1 Automatic Acceleration in `lib/nnlib` (Zero Code Changes)

`lib/nnlib` lazily loads `packages/triton` the first time a GPU (`mps`/`xpu`/`cuda`) tensor enters an accelerated layer (preserving fast CPU startup when running on CPU):

- **`RMSNorm`** automatically dispatches to fused `triton-rmsnorm` (forward + exact backward, ~2.5×–5× faster than 6 eager ops).
- **`SwiGLUMLP`** automatically dispatches to fused `triton-swiglu` (forward + exact backward).
- Toggle anytime with `(nn-enable-triton! #t|#f|'auto)` or inspect with `(nn-triton-active?)`.

### 2.2 Ready-Made Differentiable GPU Ops (`packages/triton/ops.scm`)

All built-in ops support arbitrary `[..., C]` batch shapes, `float32`/`bfloat16`/`float16`, automatic `BLOCK` sizing, exact PyTorch autograd backward, and transparent CPU fallback:

```scheme
(import "triton")

(triton-rmsnorm x weight 1e-6)              ; Fused RMSNorm (fwd + exact dx/dw)
(triton-add-rmsnorm x residual weight 1e-6) ; Fused Residual-Add + RMSNorm
(triton-layernorm x weight bias 1e-5)       ; Fused LayerNorm (fwd + exact dx/dw/db)
(triton-softmax x)                          ; Fused Softmax over last dim
(triton-swiglu gate up)                     ; Fused SiLU(gate) * up
(triton-geglu gate up)                      ; Fused GELU(gate) * up
(triton-cross-entropy logits targets)       ; Tiled streaming Cross-Entropy (any vocab size, zero [N,V] softmax tensor!)
```

### 2.3 1-Line Inline Fusion (`triton-map` & `triton-fuse`)

Fuse any plain elementwise expression — including **mixed tensors, scalar arguments, and 1D last-dimension broadcasts** (like bias/scale vectors) — with automatic forward + backward autograd and AST-hash caching:

```scheme
(import "triton")

;; 1-line inline fused GPU kernel (with scalar + 1D bias broadcast & full autograd!)
(define y (triton-map (lambda (u bias s) (+ (* s (nn-silu u)) bias)) x bias 0.5))

;; Or create an anonymous reusable differentiable fused op:
(define gated-act (triton-fuse (x y) (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 y))))
```

### 2.4 Automatic GPU Fusion in `packages/dl_opt` (`define-optimized`)

`dl-optimize`, `dl-fuse-kernels`, and `define-optimized` automatically select `'triton` as the fusion backend whenever a Triton GPU (MPS/XPU/CUDA) is available (override with `'backend 'triton` or `'backend 'native`, and inspect generated kernels with `(dl-gpu-source expr 'triton)`):

```scheme
(import "dl_opt")

(define-optimized (my-block x y)
  (+ (* (nn-silu x) y) (nn-gelu x)))
```

### 2.5 Persistent GPU Autotuning (`triton-autotune`)

Benchmark candidate `(BLOCK, num-warps)` configs once per shape, cache the fastest winner in `build/triton_cache/autotune_*.json`, and launch it with zero overhead thereafter:

```scheme
(define fast-add
  (triton-autotune vec-add
    (lambda (cfg args) (triton-cdiv (list-ref args 3) (cdr (assq 'BLOCK cfg))))
    '(((BLOCK . 128) (num-warps . 4))
      ((BLOCK . 256) (num-warps . 4))
      ((BLOCK . 512) (num-warps . 8)))))
(fast-add x y out n)
```

---

## 3. Authoring Custom Triton GPU Kernels

### 3.1 Homoiconic S-Expression Triton DSL (`define-triton`)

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

(define dev (triton-backend)) ; 'mps, 'xpu, or 'cuda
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
- **Portable math**: `tl-tanh`, `tl-softplus`, `tl-gelu`, `tl-silu`, `tl-relu` emit numerically stable implementations that work identically on Apple Silicon Metal (MPS), Intel Arc XPU (SPIR-V), and NVIDIA CUDA.
- **Inspection**: `(triton-source vec-add)` returns the exact generated `@triton.jit` Python source string.

---

### 3.2 Raw Inline `@triton.jit` Python (`define-triton-py`)

Paste any existing Triton kernel verbatim and have LiTorch AOT-compile, cache, and launch it natively with zero Python at runtime (on Apple Silicon MPS, `scripts/triton_py_to_sexpr.py` parses `@triton.jit` via Python's built-in `ast` module—no `triton` pip package needed—and compiles it through `metal.scm`):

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

### 3.3 Differentiable Custom GPU Ops (`define-triton-autograd`)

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

### 3.4 Named Homoiconic Forward + Backward GPU Fusion (`define-triton-fused`)

Because LiTorch code is homoiconic S-expressions, `define-triton-fused` inspects any plain LiTorch elementwise math expression (including mixed tensors, scalar parameters, and 1D last-dim broadcasts), builds an SSA tape, performs **source-to-source reverse-mode automatic differentiation**, and synthesizes **both** a fused forward Triton kernel and a fused register-recomputing analytical backward Triton kernel — wrapped automatically in PyTorch `autograd-function`:

```scheme
(define-triton-fused (fused-swiglu-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x))
     (* 0.5 (nn-softplus (- x y)))))

(define x (tensor-randn '(1048576) 'dtype 'float32 'device (triton-backend) 'requires-grad #t))
(define y (tensor-randn '(1048576) 'dtype 'float32 'device (triton-backend) 'requires-grad #t))
(define out (fused-swiglu-gate x y))  ; 1 fused Metal/SPIR-V/CUBIN launch (no intermediate DRAM!)
(tensor-backward! (tensor-sum out))   ; 1 fused backward Metal/SPIR-V/CUBIN launch!
```

- Supports `+`, `-`, `*`, `/`, `expt`/`pow`, `exp`, `log`, `sqrt`, `abs`, `sin`, `cos`, `tanh`, `nn-sigmoid`, `nn-relu`, `nn-silu`, `nn-gelu`, `nn-softplus`, `square`, `clamp`, `maximum`, `minimum`, and `let`/`let*` common subexpressions.
- Automatically handles `float32`, `bfloat16`, `float16`, and `float64` (computing in fp32 registers and casting back on store).
- Automatically falls back to eager LiTorch execution if called with CPU tensors or mismatched broadcast shapes.
- Inspect the generated forward and backward Triton source via `(triton-source fused-swiglu-gate)` or `(triton-fused-source 'f '(x y) '(+ (tanh x) y))`.

---

## 4. Verified Live Benchmarks

### NVIDIA H200 (Hopper `sm_90a` — CUDA / CUBIN)

Measured on Linux (**NVIDIA H200 SXM**, 141 GB HBM3e @ 4.8 TB/s, PyTorch `2.15.0+cu132`, CUDA `13.4`, Triton `3.9.0`; sustained `[8192 × 8192]` BF16 Tensor Core GEMM = **795.7 TFLOPS**):

| Workload | Eager PyTorch CUDA | Fused AOT Triton CUBIN | Speedup |
|---|---:|---:|---:|
| BF16 `RMSNorm` (`[65536 × 4096]`, LLM batch) | 1.68 ms | **0.304 ms** | **5.50×** |
| Streaming `triton-cross-entropy` (`N=4096, V=128256` Llama-3 vocab) | 2.80 ms | **0.428 ms** | **6.53×** |
| `dl_opt` `define-optimized` (9-op gated block, `67M` fp32 = 805 MB I/O) | 0.948 ms | **0.188 ms** *(4.28 TB/s)* | **5.03×** |

### Apple Silicon (Apple M5 — Metal / MPS)

Measured on macOS (**Apple M5 GPU**, Metal Shading Language `.metal` + PyTorch `MPSStream`) with `./litorch examples/homoiconic-ai/triton_gpu_demo.scm` (zero Python even on cache misses):

| Workload | Eager PyTorch MPS | Fused Triton Metal (`.metal`) | Speedup |
|---|---:|---:|---:|
| `nnlib` `RMSNorm` (`[4096 × 1024]`, auto-dispatched) | 1.48 ms | **0.29 ms** | **5.03×** |
| Streaming `triton-cross-entropy` (`N=512, V=32000` LLM vocab) | 2.19 ms | **0.53 ms** | **4.11×** |
| `dl_opt` `define-optimized` (9-op gated block, 4M floats) | 2.75 ms | **0.47 ms** | **5.89×** |

### Intel Arc 140V (XPU / SPIR-V)

Measured on Intel Core Ultra 200V (**Intel Arc Graphics 140V**, 64 EUs, Lunar Lake) with `./litorch examples/homoiconic-ai/triton_gpu_demo.scm` (zero Python at runtime):

| Workload | Eager PyTorch XPU | Fused AOT Triton SPIR-V | Speedup |
|---|---:|---:|---:|
| `nnlib` `RMSNorm` (`[4096 × 1024]`, auto-dispatched) | 1.60 ms | **0.64 ms** | **2.49×** |
| Streaming `triton-cross-entropy` (`N=512, V=32000` LLM vocab) | 1.60 ms | **0.66 ms** | **2.41×** |
| `dl_opt` `define-optimized` (9-op gated block, 4M floats) | 3.74 ms | **0.81 ms** | **4.62×** |

For full end-to-end MLP, ResNet-18, Transformer, and GPT benchmarks combining Triton with AMP `bfloat16`, OpenMP, `PrefetchDataLoader`, and OpenVINO — plus Intel, Apple Silicon, NVIDIA, and AMD playbooks — see the **[Performance & Optimization Guide](optimization_guide.md)**.

---

## 5. API & Cache Management

| Symbol | Description |
|---|---|
| `(triton-map (lambda (x ...) expr) args...)` | 1-line inline fused GPU execution (forward+backward, scalar & 1D broadcast) |
| `(triton-fuse (x ...) expr)` | Anonymous cached differentiable fused GPU op |
| `(triton-rmsnorm x w [eps])` / `(triton-add-rmsnorm x r w [eps])` | Fused differentiable RMSNorm & Residual+RMSNorm |
| `(triton-layernorm x w b [eps])` / `(triton-softmax x)` | Fused differentiable LayerNorm & Softmax |
| `(triton-swiglu g u)` / `(triton-geglu g u)` | Fused differentiable SwiGLU & GeGLU |
| `(triton-cross-entropy logits targets)` | Tiled streaming Cross-Entropy (any vocab size, zero `[N,V]` softmax tensor) |
| `(triton-autotune kernel grid-fn configs ...)` | Persistent GPU autotuner cached in `build/triton_cache/` |
| `(nn-enable-triton! #t\|#f\|'auto)` / `(nn-triton-active?)` | Control automatic Triton dispatch in `lib/nnlib` |
| `(triton-backend)` / `(triton-available?)` | Active GPU backend (`'mps`, `'xpu`, `'cuda`, or `'none`) and availability check |
| `(triton-cdiv n d)` / `(triton-next-pow2 n)` | Launch grid ceiling division & power-of-2 block sizing |
| `(triton-sync!)` | Synchronize active MPS/XPU/CUDA stream |
| `(triton-source fn)` / `(triton-fused-source name params expr [modes])` | Inspect generated `@triton.jit` Python source |
| `(triton-fused-source name params expr)` | Return `(list fwd-py bwd-py)` source strings for a fused expression |
| `(triton-stats)` | Return dict with `'backend`, `'cache-dir`, `'compiles`, `'disk-hits`, `'mem-hits` |
| `(triton-clear-cache!)` | Clear both in-memory kernel handles and `build/triton_cache/` on disk |

Run the full test suite and benchmark demo:
```bash
./litorch tests/test_triton.scm
./litorch examples/homoiconic-ai/triton_gpu_demo.scm
```
