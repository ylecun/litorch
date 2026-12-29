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
# Auto-detect current host (Apple Silicon MPS, Linux NVIDIA CUDA 12/13, or Linux CPU)
bash scripts/setup_pjrt.sh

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

### 2.5 Persistent On-Device Execution (`xla-device-put` & `xla-shard-put`)

For tight GPU/TPU training and inference loops, keep weights and activations resident in accelerator memory so `xla-jit`, `xla-value-and-grad`, `define-xla`, and Shardy SPMD run **100% on-device with zero host copies**:

```scheme
(define bx  (xla-device-put x))              ; persistent PJRT_Buffer on GPU/TPU/MPS
(define bw1 (xla-device-put w1))
(define bb1 (xla-device-put b1))
(define bw2 (xla-device-put w2))
(define bb2 (xla-device-put b2))

(define out-buf (mlp-fwd bx bw1 bb1 bw2 bb2)) ; runs via pjrt-execute! (zero PCIe copies)
(define out-t   (xla-device-get out-buf))     ; fetch Tensor to host only when needed
(xla-device-free! (list bx bw1 bb1 bw2 bb2 out-buf))
```

For multi-GPU / multi-TPU Shardy meshes, `(xla-shard-put tensor mesh sharding)` places each shard directly on devices `0..N-1` and executes SPMD collectives over NVLink/ICI via `pjrt-execute-spmd!`.

---

## 3. Writing a Generic Network in `nnlib` and Transforming It to XLA or Triton

You do **not** have to maintain separate model definitions for PyTorch Eager, AOT Triton (`packages/triton`), and OpenXLA (`packages/xla`). Write your network architecture **once** using standard `lib/nnlib` modules, then transform that exact `Module` instance onto whichever backend best matches your target hardware.

```text
                    ┌──► (net 'to! dev) + (nn-enable-triton! #t)
                    │    or (auto-tune-model net sample-x ...)
                    │       ──► AOT Triton (.metal / .cubin / .spv + CUDA Graphs / FP8)
  Generic `nnlib`   │
  Module `net`  ────┼──► (xla-compile-module net)
                    │       ──► Whole-Graph OpenXLA / PJRT (CUDA / Cloud TPU / ROCm / MPS / CPU)
                    │
                    └──► ((xla-compile-module block) 'autograd)
                            ──► Hybrid PyTorch + Triton + XLA Autograd Graph
```

### 3.1 Step 1 — Define One Backend-Agnostic Architecture with `lib/nnlib`

Author your model with ordinary `nnlib` containers and layers (`Sequential`, `Residual`, `Linear`, `RMSNorm`, `LayerNorm`, `BatchNorm1d`/`BatchNorm2d`, `MLP`, `SwiGLUMLP`, `MultiHeadAttention`, `CausalSelfAttention`, `TransformerBlock`, `TransformerEncoderBlock`, and standard activations):

```scheme
(import "nnlib")

;; Pure, hardware-agnostic architecture definition
(define (make-classifier d-model n-heads n-classes)
  (Sequential
    (TransformerBlock d-model n-heads 'norm 'rmsnorm 'mlp 'swiglu)
    (TransformerBlock d-model n-heads 'norm 'rmsnorm 'mlp 'swiglu)
    (RMSNorm d-model)
    (Linear d-model n-classes)))

(define net (make-classifier 256 4 10))
```

### 3.2 Step 2A — Transform `net` to Use the AOT Triton Backend (`packages/triton` / `dl_opt`)

- **Zero-code-change Triton dispatch:** Moving `net` to a GPU (`'mps`, `'cuda`, or `'xpu`) and enabling Triton automatically routes `RMSNorm`, `LayerNorm`, `SwiGLUMLP`, fused residual-norms (`forward-stream`), and Hopper `FP8` `Linear` (`nn-enable-fp8!`) to cached `.metal` / `.cubin` / `.spv` kernels:
  ```scheme
  (import "triton")
  (define dev (triton-backend))               ; 'mps, 'cuda, or 'xpu
  (net 'to! dev)
  (net 'to-dtype! 'bfloat16)                  ; optional live BF16 weights
  (nn-enable-triton! #t)

  (define out-triton (net x-gpu))             ; runs fused Triton kernels on PyTorch's GPU stream
  ```
- **Automatic hardware tuning (`auto-tune-model`):** Let `packages/dl_opt` automatically benchmark PyTorch (`FP32` / `BF16` / Hopper `FP8`), AOT Triton, CUDA Graphs, OpenVINO, **and OpenXLA / PJRT (`xla-<backend>-fp32` / `xla-<backend>-bf16`, `'xla? 'auto`)** on `net` and return the fastest accuracy-verified training and inference wrappers:
  ```scheme
  (import "dl_opt")
  (define tuned     (auto-tune-model net sample-x 'mode 'both))
  (define train-mod (tuned 'train-model))
  (define infer-mod (tuned 'infer-model))
  ```

### 3.3 Step 2B — Transform the Exact Same `net` to Use OpenXLA / PJRT (`xla-compile-module`)

Pass `net` directly to **`(xla-compile-module net)`**. LiTorch recursively lowers the `nnlib` module tree into typed XLA SSA IR, uploads all parameters once into persistent PJRT device memory (`PJRT_Buffer`), and compiles the entire multi-layer network into a **single fused OpenXLA executable**:

```scheme
(import "xla")

;; 1. Compile the generic `nnlib` Module into a callable `XlaModule`
(define xla-net (xla-compile-module net 'name "classifier_xla"))

;; 2. Whole-graph XLA inference (weights stay resident on GPU / TPU / MPS!)
(define x (tensor-randn '(8 64 256) 'dtype 'float32))
(define y (tensor-randn '(8 64 10)  'dtype 'float32))
(define logits (xla-net x))

;; Inspect the exact StableHLO MLIR generated from `net`:
(display (xla-net 'stablehlo x))

;; 3. Fused Forward + Loss + Reverse-Mode AD in 1 XLA executable:
(define vag   (xla-net 'value-and-grad x y xla-mse-loss))
(define loss  (car vag))
(define grads (cadr vag))                     ; exact gradients matching `(net 'parameters)`

;; 4. 100% On-Device Fused Training Step (Fwd + Loss + AD + SGD update in 1 XLA launch!):
(define loss-val (xla-net 'train-step! x y 1e-2 xla-mse-loss))

;; 5. Sync trained PJRT weights back into `net` (for Triton inference, inspection, or .safetensors):
(xla-net 'push-weights!)                      ; PJRT buffers -> live `nnlib` Tensors
;; Or pull updated PyTorch/Triton weights into XLA at any time:
;; (xla-net 'sync-weights!)                   ; live `nnlib` Tensors -> PJRT buffers
```

### 3.4 Custom `nnlib` Modules That Lower to Both Triton and XLA

When writing a custom `Module` subclass with bespoke elementwise math:
- Use `packages/dl_opt`'s `define-optimized` (or `define-triton-fused`) inside `forward` so the PyTorch/Triton path automatically fuses it into a single GPU kernel.
- Add an optional **`(method (xla-forward x lookup-tensor) ...)`** hook so `(xla-compile-module ...)` lowers your custom layer into the surrounding whole-graph XLA executable too:

```scheme
(import "nnlib")
(import "dl_opt")
(import "xla")

(define-optimized (gated-act u b)
  (+ (* (nn-sigmoid u) (tanh u)) b))

(define-class GatedLinear (Module)
  (fields proj gate-bias)
  (constructor (in-d out-d)
    (setq proj      (Linear in-d out-d)
          gate-bias (tensor-zeros (list out-d) 'requires-grad #t)))
  (method (own-parameters) (list gate-bias))
  (method (submodules)     (list proj))

  ;; Standard PyTorch / AOT Triton path (`gated-act` auto-fuses to Metal/CUBIN/SPIR-V!)
  (method (forward x)
    (gated-act (proj x) gate-bias))

  ;; Optional OpenXLA lowering hook used by `xla-compile-module`:
  (method (xla-forward x lookup-tensor)
    (let ((u (%xla-lower-module proj x lookup-tensor))
          (b (lookup-tensor gate-bias)))
      (xla-add (xla-mul (xla-sigmoid u) (xla-tanh u)) b))))
```

### 3.5 Hybrid Graphs & Choosing Between Triton and XLA

You can also embed an XLA-compiled `nnlib` submodule directly inside a larger PyTorch + Triton training loop via **`(xla-net 'autograd)`** — gradients flow seamlessly to both the input activation and `(submod 'parameters)`:

```scheme
(define xla-block-fn ((xla-compile-module submod) 'autograd))
(define out (head-triton (xla-block-fn x)))
(tensor-backward! (loss-fn out target))       ; populates `.grad` on both head-triton & submod!
```

| Target Scenario | Recommended Transformation |
| :--- | :--- |
| **Apple Silicon Mac (`mps`)** | **Triton `.metal`** (`(net 'to! 'mps)` + `(nn-enable-triton! #t)`) — combines zero-Python `.metal` shaders with Apple `MPSGraph`'s fast hardware `bfloat16` GEMMs (**1.3×–6.8×** faster; see [Benchmarks](benchmarks.md)) |
| **Single NVIDIA GPU — custom ops, FlashAttention & FP8 LLMs (`D >= 1024`)** | **Triton `.cubin` + CUDA Graphs** (`(auto-tune-model net sample-x ...)`) |
| **NVIDIA GPU / Cloud TPU — multi-layer fusion-bound stacks & custom AD** | **OpenXLA (`(xla-compile-module net)`)** — fuses multi-layer forward + backward into a single executable (**up to 3.2×–6.9×** faster fwd+bwd on H200) |
| **Multi-GPU NVLink or Multi-Chip Cloud TPU** | **OpenXLA Shardy (`xla-mesh` + `xla-value-and-grad`)** — automatic 2D/3D data + tensor parallelism (**2.22 PFLOPS** on 4×H200) |

---

## 4. Running on NVIDIA GPU or Google Cloud TPU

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

## 5. API Reference

| Symbol | Description |
|---|---|
| `(xla-init! [backend-or-path] ['devices N])` | Load PJRT plugin (`'auto`, `'cpu`, `'cuda`, `'tpu`, `'rocm`, `'mps`, or `.so` path) |
| `(xla-available?)`, `(xla-backend)`, `(xla-devices)`, `(xla-client-info)` | Inspect active PJRT runtime and devices |
| `(xla-compile-module mod ['name str])` | Transform any generic `lib/nnlib` `Module` into a callable `XlaModule` (`forward`, `value-and-grad`, `train-step!`, `push-weights!`, `sync-weights!`, `autograd`, `stablehlo`, `free!`) |
| `(xla-mesh '((axis size) ...))` | Define a Shardy `sdy.mesh` device topology |
| `(xla-jit fn ['mesh m] ['in-shardings ...] ['out-shardings ...])` | Compile `fn` via StableHLO + XLA + Shardy with shape/dtype executable caching |
| `(xla-value-and-grad fn ['argnums ...] ['mesh m] ['in-shardings ...])` | Fuse forward + exact reverse-mode AD into one compiled XLA/Shardy executable |
| `(xla-grad fn ...)` | Compiled gradient-only wrapper |
| `(xla-autograd fn ...)` | Wrap an XLA/PJRT computation in PyTorch `autograd-function` |
| `(define-xla (name args...) expr)` / `(define-xla-grad (name args...) expr)` | Homoiconic macros compiling plain LiTorch math expressions directly to XLA |
| `xla-slice`, `xla-chunk`, `xla-pad`, `xla-iota`, `xla-sdpa` | Static tensor slicing/chunking, zero/constant padding, index generation, and causal/non-causal SDPA |
| `(xla-stablehlo fn sample-inputs ...)` | Return generated StableHLO + Shardy MLIR text |
| `(xla-compile-raw mlir-str [opts-dict])` | Compile and execute raw StableHLO/Shardy MLIR text directly on PJRT |
| `(xla-device-put t [dev])` / `(xla-device-get buf)` / `(xla-device-free! buf)` | Keep buffers resident in GPU/TPU/MPS memory across `xla-jit` / `xla-value-and-grad` calls |
| `(xla-shard-put t mesh sh)` / `(xla-unshard-get bufs mesh sh)` | Persistent per-device shard buffers for zero-PCIe multi-GPU/TPU Shardy SPMD |
| `(xla-stats)` / `(xla-clear-cache!)` | Inspect compilation/cache counts or clear cached executables |
| Low-level C-API (`liblitorch_pjrt.so`) | `pjrt-load-plugin!`, `pjrt-client-info`, `pjrt-compile`, `pjrt-executable-info`, `pjrt-buffer-from-tensor`, `pjrt-buffer->tensor`, `pjrt-buffer-info`, `pjrt-buffer-free!`, `pjrt-execute!`, `pjrt-execute-spmd!`, `pjrt-run!`, `pjrt-run-spmd!` |

Run the test suite, Shardy demo, and GPU benchmark suite (see **[Benchmarks](benchmarks.md)** for full NVIDIA H200, 4×H200 Shardy NVLink, and Apple Silicon M5 results):
```bash
./litorch tests/test_xla.scm
./litorch examples/homoiconic-ai/xla_shardy_demo.scm
./litorch examples/homoiconic-ai/xla_gpu_bench.scm
```
