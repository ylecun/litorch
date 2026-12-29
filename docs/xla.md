# StableHLO / XLA / Shardy via Native PJRT C-API (`packages/xla`)

`packages/xla` lets LiTorch compile and execute whole tensor graphs through **OpenXLA (StableHLO + Shardy SPMD + XLA)** over the pure-C **PJRT C-API** — with **zero Python at runtime**, **zero OpenXLA build required**, and **one uniform binary** across **CPU**, **NVIDIA CUDA**, **Google Cloud TPU**, **AMD ROCm**, and **Apple MPS**.

```text
LiTorch S-expr / Functional Ops  (define-xla / xla-jit / xla-value-and-grad)
            │
            ▼  Typed SSA IR + Exact Source-to-Source Reverse-Mode AD
  StableHLO MLIR + Shardy (`sdy.mesh`, `sdy.sharding`, `sdy.sharding_constraint`)
            │
            ▼  build/liblitorch_pjrt.so (pure-C pjrt_c_api.h via dlopen — ZERO Python)
  Vendor PJRT Plugin:  CPU  |  NVIDIA CUDA  |  Google TPU (libtpu.so)  |  AMD ROCm  |  Apple MPS
```

---

## 1. Setup & Building

`build/liblitorch_pjrt.so` is an **on-demand native extension** (never linked into core `./litorch`), compiled against the vendored Apache-2.0 header [`include/third_party/pjrt_c_api.h`](../include/third_party/pjrt_c_api.h).

Use [`scripts/setup_pjrt.sh`](../scripts/setup_pjrt.sh) to download the prebuilt PJRT plugin(s) for your hardware into `.opt/pjrt/lib/` and build `build/liblitorch_pjrt.so`:

```bash
# CPU PJRT plugin (works on any Linux host; supports multi-device Shardy simulation!)
bash scripts/setup_pjrt.sh --cpu

# NVIDIA CUDA 12 / 13 PJRT plugin
bash scripts/setup_pjrt.sh --cuda        # or --cuda13

# Google Cloud TPU plugin (libtpu.so — also auto-detected on Cloud TPU VMs / Colab TPU)
bash scripts/setup_pjrt.sh --tpu

# AMD ROCm or Apple Silicon MPS
bash scripts/setup_pjrt.sh --rocm
bash scripts/setup_pjrt.sh --mps
```

Or build the C++ extension alone if you already have a PJRT plugin `.so` (e.g. `/usr/lib/libtpu.so` on a Google Cloud TPU VM or `LITORCH_PJRT_PLUGIN=/path/to/plugin.so`):
```bash
make -j$(nproc) pjrt
```

---

## 2. Quick Start

### 2.1 Homoiconic Whole-Program JIT & Automatic Differentiation (`define-xla`, `define-xla-grad`)

Write plain LiTorch math — `define-xla` and `define-xla-grad` trace the expression into typed SSA IR, run **exact source-to-source reverse-mode AD** before lowering to StableHLO, and compile forward + backward into a **single fused XLA executable**:

```scheme
(import "xla")

(define-xla (mlp-fwd x w1 b1 w2 b2)
  (let* ((h (nn-silu (nn-linear x w1 b1))))
    (nn-linear h w2 b2)))

(define-xla-grad (mlp-loss-and-grad x target w1 b1 w2 b2)
  (let* ((h    (nn-silu (nn-linear x w1 b1)))
         (pred (nn-linear h w2 b2)))
    (mse-loss pred target)))

(define res   (mlp-loss-and-grad x target w1 b1 w2 b2))
(define loss  (car res))
(define grads (cadr res))   ; '(dx dtarget dw1 db1 dw2 db2)
```

### 2.2 Functional `xla-jit` & `xla-value-and-grad` (JAX-Style)

For programmatic models (loops over layers, reusable blocks, attention heads), compose `xla-*` ops directly inside `xla-jit` / `xla-value-and-grad`:

```scheme
(define attn-vag
  (xla-value-and-grad
    (lambda (q k v rms-w)
      (let* ((qn     (xla-rms-norm q rms-w 1e-5))
             (scores (xla-mul (xla-matmul qn (xla-transpose k 1 2)) 0.25))
             (probs  (xla-softmax scores -1))
             (ctx    (xla-matmul probs v)))
        (xla-mean (xla-mul ctx ctx))))))

(define res (attn-vag q k v rms-w))
```

### 2.3 Automatic Multi-Device Sharding with Shardy (`sdy.mesh` & `sdy.sharding`)

Annotate a 2D device mesh (e.g. `data=2 × model=2` across 4 GPUs, 4 TPU cores, or 4 virtual CPU devices) and OpenXLA's **Shardy** partitioner automatically propagates shardings through **both forward and backward** and inserts optimal `all_reduce` / `all_gather` / `reduce_scatter` collectives:

```scheme
(import "xla")
(xla-init! 'cpu 'devices 4)                ; or (xla-init! 'cuda) / (xla-init! 'tpu)

(define mesh (xla-mesh '((data 2) (model 2))))

;; Megatron-style 2D Data + Tensor Parallel MLP (Forward + Backward in 1 SPMD executable!)
(define megatron-vag
  (xla-value-and-grad
    (lambda (x y w1 w2)
      (let* ((h    (xla-sharding-constraint (xla-relu (xla-matmul x w1)) '("data" "model")))
             (pred (xla-matmul h w2)))
        (xla-mse-loss pred y)))
    'mesh mesh
    'in-shardings '(("data" #f) ("data" #f) (#f "model") ("model" #f))))

(define res (megatron-vag x y w1 w2))      ; automatically shards inputs, runs SPMD, unshards outputs!
```

Inspect the exact generated StableHLO + Shardy MLIR text at any time with `(xla-stablehlo ...)`:
```scheme
(display (xla-stablehlo fn (list x y w1 w2)
                        'grad? #t 'mesh mesh
                        'in-shardings '(("data" #f) ("data" #f) (#f "model") ("model" #f))))
```

### 2.4 Seamless PyTorch Autograd Interop (`xla-autograd`)

Embed an XLA/PJRT-compiled block directly inside a standard `lib/nnlib` PyTorch autograd graph:
```scheme
(define xla-block (xla-autograd (lambda (x w) (xla-gelu (xla-matmul x w)))))
(define out (xla-block x w))
(tensor-backward! (tensor-sum (* out out)))   ; backward runs through XLA/PJRT!
```

---

## 3. Running on NVIDIA GPU or Google Cloud TPU

Because `build/liblitorch_pjrt.so` loads PJRT plugins dynamically via `dlopen`:

- **Google Cloud TPU / Colab TPU:**
  ```bash
  make -j$(nproc) pjrt
  # libtpu.so is preinstalled on Cloud TPU VMs (or run `bash scripts/setup_pjrt.sh --tpu`)
  ./litorch -e '(import "xla") (xla-init! (quote tpu)) (println (xla-client-info))'
  ```
- **NVIDIA CUDA GPU:**
  ```bash
  bash scripts/setup_pjrt.sh --cuda
  ./litorch -e '(import "xla") (xla-init! (quote cuda)) (println (xla-client-info))'
  ```
- **Explicit plugin override:** Set `LITORCH_PJRT_PLUGIN=/path/to/plugin.so` or call `(xla-init! "/path/to/plugin.so")`.

---

## 4. API Reference

| Symbol | Description |
|---|---|
| `(xla-init! [backend-or-path] ['devices N])` | Load PJRT plugin (`'auto`, `'cpu`, `'cuda`, `'tpu`, `'rocm`, `'mps`, or `.so` path) |
| `(xla-available?)`, `(xla-backend)`, `(xla-devices)`, `(xla-client-info)` | Inspect active PJRT runtime and devices |
| `(xla-mesh '((axis size) ...))` | Define a Shardy `sdy.mesh` device topology |
| `(xla-jit fn ['mesh m] ['in-shardings ...] ['out-shardings ...])` | Compile `fn` via StableHLO + XLA + Shardy with shape/dtype executable caching |
| `(xla-value-and-grad fn ['argnums ...] ['mesh m] ['in-shardings ...])` | Fuse forward + exact reverse-mode AD into one compiled XLA/Shardy executable |
| `(xla-grad fn ...)` | Compiled gradient-only wrapper |
| `(xla-autograd fn ...)` | Wrap an XLA/PJRT computation in PyTorch `autograd-function` |
| `(define-xla (name args...) expr)` / `(define-xla-grad (name args...) expr)` | Homoiconic macros compiling plain LiTorch math expressions directly to XLA |
| `(xla-stablehlo fn sample-inputs ...)` | Return generated StableHLO + Shardy MLIR text |
| `(xla-compile-raw mlir-str [opts-dict])` | Compile and execute raw StableHLO/Shardy MLIR text directly on PJRT |
| `(xla-stats)` / `(xla-clear-cache!)` | Inspect compilation/cache counts or clear cached executables |
| Low-level C-API (`liblitorch_pjrt.so`) | `pjrt-load-plugin!`, `pjrt-client-info`, `pjrt-compile`, `pjrt-executable-info`, `pjrt-buffer-from-tensor`, `pjrt-buffer->tensor`, `pjrt-buffer-info`, `pjrt-buffer-free!`, `pjrt-execute!`, `pjrt-run!`, `pjrt-run-spmd!` |

Run the test suite and demo:
```bash
./litorch tests/test_xla.scm
./litorch examples/homoiconic-ai/xla_shardy_demo.scm
```
