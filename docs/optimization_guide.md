# LiTorch Performance & Optimization Guide

This guide is the end-to-end engineering playbook for getting maximum training and inference speed out of **LiTorch**—combining **PyTorch (`libtorch`)**, **Automatic Mixed Precision (`with-autocast`)**, **Zero-Python AOT Triton GPU Kernels (`packages/triton`)**, **Zero-Python OpenXLA / StableHLO / Shardy SPMD via PJRT (`packages/xla`)**, the **Homoiconic DL Compiler (`packages/dl_opt`, `shape_verify`, `ad_compile`)**, **Native C++17 + OpenMP (`define-native` / `parallel-for`)**, **Zero-GIL C++17 Data Loading (`lib/data.scm`)**, **OpenVINO (`lib/openvino.scm`)**, and **Multi-Node RPC (`lib/remote.scm`)**.

---

## Table of Contents

1. [The Optimization Ladder (Decision Matrix)](#1-the-optimization-ladder-decision-matrix)
2. [Automatic Hardware Model Auto-Tuning (`auto-tune-model`)](#2-automatic-hardware-model-auto-tuning-auto-tune-model)
3. [Benchmarks Across Common Architectures (MLP, ConvNet, Transformer, GPT)](#3-benchmarks-across-common-architectures-mlp-convnet-transformer-gpt)
4. [Part I — Training Optimization Tutorial](#4-part-i--training-optimization-tutorial)
5. [Part II — Inference Optimization Tutorial](#5-part-ii--inference-optimization-tutorial)
6. [Part III — Hardware-Specific Playbooks](#6-part-iii--hardware-specific-playbooks)
   - [6.1 Intel Machines (x86_64 CPU, Intel Arc XPU & Intel NPU)](#61-intel-machines-x86_64-cpu-intel-arc-xpu--intel-npu)
   - [6.2 Apple Silicon Macs (M1–M5 Unified Memory & Metal / MPS)](#62-apple-silicon-macs-m1m5-unified-memory--metal--mps)
   - [6.3 NVIDIA GPUs (CUDA, Tensor Cores & Triton CUBIN/PTX)](#63-nvidia-gpus-cuda-tensor-cores--triton-cubinptx)
   - [6.4 AMD Machines (Ryzen/EPYC CPUs & Radeon/Instinct ROCm GPUs)](#64-amd-machines-ryzenepyc-cpus--radeoninstinct-rocm-gpus)

---

## 1. The Optimization Ladder (Decision Matrix)

Always **profile before optimizing**, then climb this ladder from highest-leverage, lowest-effort wins down to custom kernels:

| Priority | Bottleneck | Tool in LiTorch | Effort | Typical Speedup |
| :---: | :--- | :--- | :---: | :---: |
| **0 (Auto)** | Don't know which backend/precision/graph is fastest | `packages/dl_opt` (`auto-tune-model`) | 1 call | Automatically picks best plan (**3×–1,296×**) |
| **1** | Shape bugs / wasted runs | `packages/shape_verify` (`verify-model-shapes`) | 1 line | Zero runtime cost |
| **2** | Unknown hotspot | `lib/profile.scm` (`profile-model`, `profile-run`, `memory-report`) | 2 lines | Finds true bottleneck |
| **3** | Data-loading & augmentation stalls | `DataLoader` `'num-workers 4` (`lib/data.scm` C++17 `PrefetchDataLoader`) | 1 arg | **2×–4×** loader throughput |
| **4** | CPU-bound tensor math | `(net 'to! (torch-default-device))` (CUDA / XPU / MPS) | 1 line | **5×–20×** |
| **5** | FP32 memory / compute bound on GPU | `(model 'to-dtype! 'bfloat16)` + C++ FP32 master-weight `optim-adamw`, `(with-autocast dev 'bfloat16 ...)`, or Hopper `FP8` (`nn-enable-fp8!`) | 1 line | **1.5×–4×** on Convs & Transformers |
| **6** | Memory-bound norms / SwiGLU / embeddings / LLM head | `packages/triton` (`nn-enable-triton!`, `triton-fused-add-rmsnorm`, `triton-fused-add-layernorm`, `triton-tok-pos-embed`, `triton-swiglu-packed`, `triton-linear-cross-entropy`, `define-triton-fused`) | 0–1 lines | **1.6×–6.5×** on GPU |
| **6b** | GPU host kernel-launch & autograd dispatch overhead | `torch-make-cuda-graph`, Hopper cuDNN SDPA (`torch-enable-hopper-sdp!`), & multi-tensor `optim-adamw` (`at::_fused_adamw_`) | 0–1 lines | **1.2×–6×** on CUDA |
| **6c** | Whole-graph cross-layer fusion & multi-GPU / TPU SPMD | `packages/xla` (`xla-compile-module`, `xla-jit`, `xla-value-and-grad`, `xla-device-put`, Shardy `xla-mesh`) | 1 wrapper | **2×–6.9×** fwd+bwd & **3.4×** on 4×H200 NVLink |
| **7** | Custom elementwise / mathematical subgraphs | `packages/dl_opt` (`define-optimized`, `dl-opt-matmul`) & `packages/ad_compile` (`define-native-vjp-batch`) | 1 macro | **1.5×–15×** |
| **8** | Scalar / preprocessing / custom-op loops | `define-native` + OpenMP `parallel-for` + `define-native-autograd` + `c-inline` | 1 function | **3.5×** (OpenMP) to **76×** (vs VM/Python) |
| **9** | Static inference latency | `(model 'eval!)`, `(no-grad ...)`, `(optimize-sequential model)`, `(ov-export-module ...)` | 2 lines | **2×–76×** vs eager CPU |
| **10** | Multi-process / multi-node throughput | `lib/remote.scm` (`WorkerPool` + `all-reduce!`) & `packages/remote_session` | ~10 lines | Near-linear scaling |

---

## 2. Automatic Hardware Model Auto-Tuning (`auto-tune-model`)

Because the fastest configuration depends on **both your model architecture and your exact machine** (for example, small MLPs/Transformers can win in **OpenXLA / PJRT** whole-graph compilation, ConvNet training wins in GPU AMP `bfloat16`, large GPTs win in GPU `bfloat16`/`FP8` + AOT Triton + CUDA Graphs, and ConvNet inference wins in OpenVINO GPU), `packages/dl_opt` ships a built-in **hardware-aware model auto-tuner**:

```scheme
(import "nnlib")
(import "dl_opt")

;; 1. Auto-tune both training and inference plans on the current hardware:
(define tuned
  (auto-tune-model model sample-x
                   'mode    'both           ; 'train | 'infer | 'both
                   'xla?    'auto           ; 'auto | #t | #f (benchmarks OpenXLA/PJRT via xla-compile-module)
                   'loss-fn (lambda (out) (nn-cross-entropy out (sample-y 'to (out 'device))))
                   'cache?  #t))            ; caches winning plan in build/autotune_cache/

;; 2. Get drop-in optimized callable wrappers:
(define train-mod (tuned 'train-model))     ; AutoTunedTrain (device + AMP + Triton + CUDA Graph / XLA)
(define infer-mod (tuned 'infer-model))     ; AutoTunedInfer (no-grad + folded / Triton / OpenVINO / XLA)

;; 3. Train using the winning training configuration:
;;    Works seamlessly with any PyTorch optimizer — even when an OpenXLA plan wins
;;    (routes through XlaModule's autograd bridge automatically)!
(define opt (train-mod 'make-optimizer 'type 'adamw 'lr 1e-3))
(train-mod 'step! opt x y (lambda (out tgt) (nn-cross-entropy out tgt)) 'grad-clip 1.0)

;;    Or, when `(eq? (train-mod 'backend) 'xla)`, run 100% fused on-device XLA SGD steps:
;;    (train-mod 'xla-step! x y 1e-3)
;;    (train-mod 'push-weights!)            ; copy PJRT buffers back into PyTorch parameters

;; 4. Refresh the inference runner (folded Conv+BN, OpenVINO, or OpenXLA) with trained weights & run:
(infer-mod 'sync-weights! (train-mod 'model))
(define logits (infer-mod x))
```

### What `auto-tune-model` Does Automatically
1. **Hardware Discovery (`autotune-hw-info`)**: Detects CPU threads/oneDNN, GPU (`xpu` / `cuda` / `mps`), AOT Triton backend, OpenXLA / PJRT (`cpu` / `cuda` / `tpu` / `rocm` / `mps`), and OpenVINO devices (`NPU`, `GPU`, `CPU`).
2. **Non-Destructive Weight Snapshots**: Saves every parameter and BatchNorm buffer via `state-dict` before benchmarking and restores exact original weights afterward.
3. **Numerical Accuracy Gate**: Compares every candidate's deterministic `eval!` output against the FP32 CPU reference—rejecting any candidate producing `NaN`/`Inf` or exceeding `'atol` (default `0.15` for reduced precision, strict `1e-2` for FP32).
4. **Synchronized Median Timing**: Warms up every candidate (triggering AOT Triton / OpenXLA / OpenVINO compilation once), calls the proper GPU synchronize primitive, and ranks candidates by median latency. Pass `'xla? #f` to skip OpenXLA candidates (defaults to `'auto`).
5. **Persistent Disk Caching (`build/autotune_cache/`)**: Keys the winning plan by `(hardware-fingerprint, model-structure, input-shape, mode)` so subsequent launches instantiate the winning wrappers immediately without re-benchmarking (`(autotune-clear-cache!)` clears the cache).

### OpenXLA / PJRT Candidate Plans in `auto-tune-model`

Whenever `build/liblitorch_pjrt.so` and a PJRT plugin (`scripts/setup_pjrt.sh --cpu` / `--cuda` / `--tpu`) are installed and `'xla?` is `'auto` (default) or `#t`, `auto-tune-model` automatically adds whole-graph OpenXLA candidates via [`xla-compile-module`](xla.md#33-step-2b--transform-the-exact-same-net-to-use-openxla--pjrt-xla-compile-module):

| Candidate Plan | Platforms | What It Benchmarks & Wraps |
| :--- | :--- | :--- |
| `xla-<backend>-fp32` | `cpu`, `cuda`, `tpu`, `rocm`, `mps` | Whole-graph FP32 StableHLO/XLA executable with weights resident in `PJRT_Buffer` memory |
| `xla-<backend>-bf16` | `cuda`, `tpu`, `rocm` | Whole-graph native `BF16` StableHLO/XLA executable on Tensor Cores / TPU MXUs |

- **Automatic graceful fallback**: Models containing layers not yet lowered to StableHLO (such as `Conv2d` without a custom `(method (xla-forward x lookup-tensor) ...)`) are cleanly marked `unsupported` while all other backends compete normally.
- **Drop-in `AutoTunedTrain` & `AutoTunedInfer` behavior**:
  - **`AutoTunedInfer`** (`(eq? (im 'backend) 'xla)`): Keeps weights permanently on the PJRT device. Accepts either standard PyTorch `Tensor`s (`(im x)`) **or** persistent PJRT buffer handles (`(im (xla-device-put x))`) for zero-copy on-device execution; `(im 'sync-weights! mod)` refreshes PJRT weight buffers after training.
  - **`AutoTunedTrain`** (`(eq? (tm 'backend) 'xla)`): Supports both standard PyTorch optimizers (`(tm 'step! opt x y loss-fn)` via `(xla-mod 'autograd)`) **and** 100% fused on-device forward+backward+SGD via `(tm 'xla-step! x y lr [xla-loss])` (or passing a numeric `lr` to `step!`), plus `(tm 'push-weights!)` / `(tm 'xla-module)`.
- **Example verified result (`./litorch tests/test_autotune.scm`)**: On a 4-layer `Linear -> GELU -> RMSNorm -> Linear` MLP (`B=16, D=32→64→8`) on Intel Core Ultra 7 268V + Arc 140V, `auto-tune-model` automatically picked **`xla-cpu-fp32`** over both PyTorch CPU and Arc XPU for **both training (`0.55 ms`, 70.7× vs CPU)** and **inference (`0.03 ms`, 282.4× vs CPU)** with `0.0` max error.

### Verified Auto-Tune Results (`./litorch examples/homoiconic-ai/autotune_model_demo.scm`)

Running [`examples/homoiconic-ai/autotune_model_demo.scm`](../examples/homoiconic-ai/autotune_model_demo.scm) on Intel Core Ultra 7 268V + Intel Arc 140V iGPU + OpenVINO 2026.5 + AOT Triton SPIR-V automatically selected **three distinct optimal plans**:

| Model | Selected Training Plan | Train Speedup | Selected Inference Plan | Infer Speedup |
| :--- | :--- | :---: | :--- | :---: |
| **4-Layer MLP** (`B=256, 512→1024→10`) | `xpu-fp32` (`3.37 ms`) | **4.18×** | `openvino-GPU-fp16` (`0.24 ms`) | **10.25×** |
| **Sequential ConvNet** (`Conv+BN+Drop, B=32`) | `xpu-amp-bf16` (`1.73 ms`) | **11.27×** | `openvino-GPU-fp32` (`0.29 ms`) | **10.74×** |
| **LLaMA-Style GPT** (`4L/6H/384D, V=4096`) | `xpu-amp-bf16-triton` (`34.52 ms`) | **3.31×** | `xpu-amp-bf16-triton` (`3.95 ms`) | **9.61×** |

Running the same auto-tuner on an **NVIDIA H200 SXM** (`141 GB HBM3e @ 4.8 TB/s`, PyTorch `2.15.0+cu132`, CUDA `13.4`, Triton `3.9.0`) automatically benchmarks **CUDA Graphs (`torch-make-cuda-graph`)**, **native `BF16` live weights + C++ `FP32` master-weight `AdamW` (`cuda-bf16-triton-graph`)**, **Hopper `FP8` (`e4m3fn` `at::_scaled_mm`, `cuda-fp8-triton-graph`)**, **Hopper cuDNN 9 `wgmma`/TMA SDPA**, and **C++-autograd AOT Triton CUBIN** plans:

| Model (on NVIDIA H200 SXM) | Selected Training Plan | Train Speedup | Selected Inference Plan | Infer Speedup |
| :--- | :--- | :---: | :--- | :---: |
| **4-Layer MLP** (`B=256, 512→1024×3→10`) | `cuda-bf16-triton-graph` (`0.20 ms`) | **30.20×** | `cuda-bf16-triton-graph` (`0.04 ms`) | **56.06×** |
| **Sequential ConvNet** (`Conv+BN+Drop, B=32`) | `cuda-fp32-graph` (`0.16 ms`) | **1,440.7×** | `cuda-fp32-triton-graph` (`0.04 ms`) | **294.0×** |
| **ResNet-18** (`small-stem, 3×64×64, B=32`) | `cuda-bf16-triton-graph` (`5.13 ms`) | **178.58×** | `cuda-fp8-triton-graph` (`1.19 ms`) | **152.75×** |
| **TransformerBlock** (`D=512, H=8, B=8, T=256`) | `cuda-bf16-triton-graph` (`0.38 ms`) | **115.41×** | `cuda-bf16-triton-graph` (`0.09 ms`) | **149.67×** |
| **TransformerBlock** (`D=1024, H=16, B=32, T=512`) | `cuda-bf16-triton-graph` (`3.29 ms`) | **642.31×** | `cuda-fp8-triton-graph` (`0.96 ms`) | **1,296.5×** |
| **Small GPT** (`6L/6H/384D, V=8192, B=4, T=128`) | `cuda-bf16-triton-graph` (`1.24 ms`) | **80.26×** | `cuda-bf16-triton-graph` (`0.26 ms`) | **70.98×** |
| **Datacenter GPT** (`6L/8H/512D, V=32k, B=32, T=256`) | `cuda-bf16-triton-graph` (`6.58 ms`) | **377.85×** | `cuda-bf16-triton-graph` (`1.67 ms`) | **1,102.3×** |

> **Why Stage 2 (`cuda-bf16-triton-graph` & `cuda-fp8-triton-graph`) unlocks another leap on Hopper:** Keeping live module weights in `bfloat16` (`(model 'to-dtype! 'bfloat16)`) while C++ `OptimizerObj` maintains `FP32` master weights eliminates ~200 per-step `autocast` weight-cast kernels; chunked `triton-linear-cross-entropy` never allocates `[B·T, V]` logits in HBM; single-pass SM-parallel `RMSNorm`/`LayerNorm` backward saturates all 132 H200 SMs; `torch-enable-hopper-sdp!` activates cuDNN 9's Hopper `wgmma`/TMA attention; and `cuda-fp8-triton-graph` taps Hopper's `1,979 TFLOPS` FP8 Tensor Cores on compute-bound layers (`16.31 ms` vs `20.25 ms` `torch.compile` on 24L 1.3B GPT inference).

---

## 3. Benchmarks Across Common Architectures (MLP, ConvNet, Transformer, GPT)

> **Standalone Benchmark Reference:** For the complete consolidated benchmark tables across **NVIDIA H200 SXM (1×H200 & 4×H200 Shardy NVLink)**, **Apple Silicon M5 (Metal / MPS)**, and **Intel Arc 140V (XPU / SPIR-V & OpenVINO)** — comparing **PyTorch Eager**, **LiTorch AOT Triton**, **LiTorch OpenXLA / PJRT (`packages/xla`)**, and **Python `torch.compile`** — see **[LiTorch Benchmarks (`docs/benchmarks.md`)](benchmarks.md)**.

All primary benchmarks below were measured by running the reproducible script [`examples/core/optimization_bench.scm`](../examples/core/optimization_bench.scm):

```bash
./litorch examples/core/optimization_bench.scm
```

> **Primary Test Machine:** Intel Core Ultra 7 268V (8 cores, x86_64 Linux 7.0, 30 GiB RAM), **Intel Arc Graphics 140V iGPU (`xpu`)**, PyTorch 2.7.1+xpu (oneDNN + OpenMP 8 threads), AOT Triton SPIR-V (`build/liblitorch_triton.so`), OpenVINO 2026.5 (`CPU`, `GPU`), `g++ 15.2.0 -O3 -march=native`.

### 3.1 MLP (4-Layer, 1024 Hidden, `Linear -> GELU`, Batch = 256)

| Mode | Training (ms/step) | Speedup vs CPU | Inference (ms/batch) | Speedup vs CPU |
| :--- | :---: | :---: | :---: | :---: |
| CPU FP32 (oneDNN + OpenMP 8 thr) | 28.08 ms | 1.00× | 6.62 ms | 1.00× |
| OpenVINO (`CPU`) | — | — | 3.59 ms | **1.84×** |
| Intel Arc XPU FP32 | **5.13 ms** | **5.47×** | 0.66 ms | **10.06×** |
| Intel Arc XPU AMP `bfloat16` | 7.39 ms | 3.80× | 0.63 ms | **10.55×** |
| OpenVINO (`GPU`) | — | — | **0.46 ms** | **14.34×** |

> **Engineering lesson:** On small/medium MLPs (`1024×1024`), AMP `bfloat16` casting overhead during backward can exceed the GEMM savings on an integrated GPU (`7.39 ms` vs `5.13 ms`), whereas inference benefits cleanly and **OpenVINO GPU** fuses the entire MLP into **0.46 ms (14.34×)**. Always profile AMP on your exact batch size!

### 3.2 ConvNet — ResNet-18 (`3×64×64`, Batch = 32) & `Conv2d+BatchNorm2d` Folding

| Mode | Training (ms/step) | Speedup vs CPU | Inference (ms/batch) | Speedup vs CPU |
| :--- | :---: | :---: | :---: | :---: |
| CPU FP32 (oneDNN + OpenMP 8 thr) | 1,969.0 ms | 1.00× | 544.95 ms | 1.00× |
| OpenVINO (`CPU`) | — | — | 351.43 ms | **1.55×** |
| Intel Arc XPU FP32 | 282.98 ms | **6.96×** | 85.00 ms | **6.41×** |
| Intel Arc XPU AMP `bfloat16` | **107.22 ms** | **18.36×** | 27.36 ms | **19.92×** |
| OpenVINO (`GPU`) | — | — | **7.17 ms** | **75.98×** |

For compact `Sequential` ConvNets (`3 × Conv2d+BatchNorm2d+ReLU+Dropout`, `B=32`, `3×64×64`), `dl_opt`'s `(optimize-sequential net)` algebraically folds `BatchNorm2d` into `Conv2d` weights/biases and strips `Dropout` (38.04 ms → 37.69 ms on CPU, and **1.93 ms / 19.72×** when exported via `ov-export-module` to OpenVINO GPU).

### 3.3 LLaMA-Style Transformer Block (`RMSNorm + CausalSelfAttention + SwiGLUMLP`, `D=512, H=8, B=8, T=256`)

| Mode | Training (ms/step) | Speedup vs CPU | Inference (ms/batch) | Speedup vs CPU |
| :--- | :---: | :---: | :---: | :---: |
| CPU FP32 | 209.54 ms | 1.00× | 37.67 ms | 1.00× |
| Intel Arc XPU FP32 (Triton OFF) | 33.53 ms | **6.25×** | 7.91 ms | **4.76×** |
| Intel Arc XPU FP32 (Triton ON) | 37.39 ms | 5.60× | 7.13 ms | **5.28×** |
| Intel Arc XPU AMP `bfloat16` + Triton ON | **23.66 ms** | **8.86×** | **4.53 ms** | **8.32×** |

### 3.4 GPT Language Model (6L / 6H / 384D, `V=8192`, `B=4, T=128`, `RMSNorm + SwiGLU`)

| Mode | Train (ms/step) | Train Throughput | Speedup | Prefill Infer (ms) | Infer Throughput | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CPU FP32 | 203.67 ms | 2,514 tok/s | 1.00× | 105.22 ms | 4,866 tok/s | 1.00× |
| XPU FP32 (Triton OFF) | 125.52 ms | 4,079 tok/s | 1.62× | 9.79 ms | 52,283 tok/s | 10.74× |
| XPU FP32 (Triton ON) | 54.82 ms | 9,339 tok/s | **3.72×** | — | — | — |
| XPU AMP `bfloat16` + Triton ON | **46.26 ms** | **11,068 tok/s** | **4.40×** | **6.16 ms** | **83,105 tok/s** | **17.08×** |

> **Why Triton shines in multi-layer GPT:** With 6 layers × (`2 RMSNorm + 1 SwiGLU`) + final `RMSNorm`, eager PyTorch launches dozens of small memory-bound elementwise kernels per step. Auto-dispatched AOT Triton cuts XPU FP32 GPT training time from **125.52 ms → 54.82 ms (2.29× from Triton alone!)**, and adding AMP `bfloat16` pushes it to **46.26 ms (11,068 tok/s)**.

### 3.5 Custom Subgraph Fusion, LLM Cross-Entropy, OpenMP & Data Loading

| Benchmark | Baseline | Optimized | Speedup |
| :--- | :---: | :---: | :---: |
| **LLM Cross-Entropy** (`N=512, V=32,000`, XPU fwd+bwd) | 8.08 ms (eager) | **4.97 ms** (`triton-cross-entropy`) | **1.62×** (+ zero `[N,V]` softmax tensor) |
| **9-Op Gated Subgraph** (`4.19M` floats, fwd+bwd) | 51.31 ms (CPU eager) / 10.02 ms (XPU eager) | **3.41 ms** (`define-triton-fused` XPU) | **2.94× vs XPU / 15.05× vs CPU** |
| **Custom 4M-Float Kernel** (`define-native` C++17) | 10.51 ms (1 thread) | **3.00 ms** (`parallel-for` OpenMP 8 thr) | **3.51×** |
| **Data Loading** (`16,384 × [3,32,32]`, `B=64`, 1 epoch) | 39.25 ms (`num-workers 0`) | **17.01 ms** (`PrefetchDataLoader` 4 thr) | **2.31×** |

### 3.6 Apple Silicon M5 Reference Benchmarks (`packages/triton` Native Metal `.metal`)

Measured on macOS (**Apple M5 GPU**, zero Python even on cache misses) with `./litorch examples/homoiconic-ai/triton_gpu_demo.scm`:

| Workload | Eager PyTorch MPS | Fused Triton Metal (`.metal`) | Speedup |
| :--- | :---: | :---: | :---: |
| `nnlib` `RMSNorm` (`[4096 × 1024]`, auto-dispatched) | 1.48 ms | **0.29 ms** | **5.03×** |
| Streaming `triton-cross-entropy` (`N=512, V=32,000`) | 2.19 ms | **0.53 ms** | **4.11×** |
| `dl_opt` `define-optimized` (9-op gated block, 4M floats) | 2.75 ms | **0.47 ms** | **5.89×** |

### 3.7 NVIDIA H200 SXM Datacenter Benchmarks & Python PyTorch Comparison

Measured on Linux (**NVIDIA H200 SXM**, 141 GB HBM3e @ 4.8 TB/s, Hopper `sm_90a`, 16 CPU threads, PyTorch `2.15.0+cu132`, CUDA `13.4`, Triton `3.9.0`, `g++ 13.3 -O3 -march=native`), comparing LiTorch **without auto-tune**, **with AOT Triton CUBIN**, **with `auto-tune-model`**, and **head-to-head against Python PyTorch (`Eager` & `torch.compile`)** on the exact same GPU and `libtorch_cuda.so`:

#### 3.7.1 Core H200 Compute, AOT Triton CUBIN Kernels & OpenMP

| Workload | Baseline | LiTorch Optimized | Result / Speedup |
| :--- | :---: | :---: | :---: |
| **BF16 Tensor Core GEMM** (`[8192 × 8192]`) | — | **1.38 ms** (`matmul`) | **795.7 TFLOPS** |
| **BF16 `RMSNorm`** (`[65536 × 4096]`, fwd) | 1.68 ms (eager CUDA) | **0.304 ms** (`triton-rmsnorm`) | **5.50×** |
| **Streaming `triton-cross-entropy`** (`[4096 × 128,256]` Llama-3 vocab, BF16 fwd) | 2.80 ms (eager CUDA) | **0.428 ms** (AOT Triton CUBIN) | **6.53×** (zero 2 GiB `[N,V]` buffer) |
| **Streaming `triton-cross-entropy`** (`[4096 × 128,256]` BF16 fwd + bwd) | 7.66 ms (LiTorch eager) / 6.13 ms (PyTorch eager) | **2.22 ms** (AOT Triton CUBIN) | **3.45× vs LiTorch / 2.76× vs PyTorch eager** |
| **`dl_opt` `define-optimized`** (9-op gated block, `67M` fp32 = 805 MB I/O, fwd) | 0.948 ms (eager CUDA) | **0.188 ms** (AOT Triton CUBIN) | **5.03× (4.28 TB/s HBM3e)** |
| **`define-triton-fused`** (9-op gated block, `67M` fp32, fwd + bwd) | 3.82 ms (LiTorch eager) / 3.03 ms (PyTorch eager) | **1.10 ms** (AOT Triton CUBIN) | **3.47× vs LiTorch / 2.75× vs PyTorch eager** |
| **Custom Native C++17 Kernel** (`4.19M` floats on CPU) | 15.07 ms (1 thread) | **1.92 ms** (`parallel-for` OpenMP 16 thr) | **7.83×** |

#### 3.7.2 End-to-End Architecture Ablation (No Auto-Tune vs Triton vs CUDA Graph / `auto-tune-model` vs Python PyTorch)

*All latencies below are synchronized `ms/step` (Train: `zero-grad` + fwd + loss + `backward!` + fused `AdamW step!`) and `ms/batch` (Infer: `eval!` + `no-grad` fwd) on the same H200 GPU, comparing against Python PyTorch `Eager` (`AdamW(fused=True)`), `torch.compile` (`default`), and `torch.compile(mode="reduce-overhead")` (CUDAGraphs):*

| Architecture & Mode | CPU FP32 | LiTorch CUDA FP32 *(no Triton)* | LiTorch Stage 1 *(AMP BF16 + Triton + Graph)* | **LiTorch Stage 2** *(Live-BF16 / FP8 + Triton + Graph)* | Python PyTorch Eager *(BF16, fused AdamW)* | Python `torch.compile` *(default / reduce-overhead)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4-Layer MLP** (`B=256, 512→1024×3→10`) — **Train** | 5.95 ms | 0.60 ms | 0.21 ms | **0.20 ms** *(`cuda-bf16-triton-graph`)* | 1.14 ms *(0.95 FP32)* | 1.21 ms |
| **4-Layer MLP** (`B=256`) — **Infer** | 2.04 ms | 0.12 ms | 0.05 ms | **0.04 ms** *(`cuda-bf16-triton-graph`)* | 0.20 ms *(0.12 FP32)* | 0.20 ms |
| **ResNet-18** (`3×64×64, B=32`) — **Train** | 916.7 ms | 7.75 ms | 5.18 ms | **5.13 ms** *(`cuda-bf16-triton-graph`)* | 6.49 ms | 5.64 ms |
| **ResNet-18** (`3×64×64, B=32`) — **Infer** | 182.5 ms | 1.82 ms | 1.25 ms | **1.19 ms** *(`cuda-fp8-triton-graph`)* | 1.98 ms | **0.90 ms** |
| **TransformerBlock** (`D=512, H=8, B=8, T=256`) — **Train** | 43.55 ms | 1.33 ms | 0.41 ms | **0.38 ms** *(`cuda-bf16-triton-graph`)* | 1.60 ms | 1.21 / 0.77 ms |
| **TransformerBlock** (`D=512, H=8, B=8, T=256`) — **Infer** | 12.91 ms | 0.30 ms | 0.11 ms | **0.09 ms** *(`cuda-bf16-triton-graph`)* | 0.36 ms | 0.23 / 0.13 ms |
| **TransformerBlock** (`D=1024, H=16, B=32, T=512`) — **Train** | 2,114.4 ms | 9.28 ms | 4.01 ms | **3.29 ms** *(`cuda-bf16-triton-graph`)* | 4.47 ms | **3.01 / 3.05 ms** |
| **TransformerBlock** (`D=1024, H=16, B=32, T=512`) — **Infer** | 1,245.9 ms | 2.68 ms | 1.16 ms | **0.96 ms** *(`cuda-fp8-triton-graph`)* | 1.47 ms | **0.88 / 0.91 ms** |
| **Small GPT** (`6L/6H/384D, V=8k, B=4, T=128`) — **Train** | 99.75 ms | 8.38 ms | 1.36 ms | **1.24 ms** *(`413k tok/s`)* | 8.33 ms | 4.07 / 1.55 ms |
| **Small GPT** (`6L/6H/384D, V=8k, B=4, T=128`) — **Infer** | 18.50 ms | 1.89 ms | 0.33 ms | **0.26 ms** *(`1.97M tok/s`)* | 2.17 ms | 0.88 / 0.30 ms |
| **Datacenter GPT** (`6L/8H/512D, V=32k, B=32, T=256`) — **Train** | 2,486.4 ms | 17.46 ms | 8.39 ms | **6.58 ms** *(`1.24M tok/s`)* | 10.94 ms | 7.17 / 7.13 ms |
| **Datacenter GPT** (`6L/8H/512D, V=32k, B=32, T=256`) — **Infer** | 1,844.4 ms | 4.17 ms | 1.93 ms | **1.67 ms** *(`4.90M tok/s`)* | 2.88 ms | 1.80 / 1.72 ms |
| **Large 24L GPT-350M** (`24L/16H/1024D, V=32k, B=16, T=512`) — **Train** | — | 140.39 ms | 55.30 ms | **47.22 ms** *(`173.5k tok/s`, Live-BF16)* | 66.27 ms | **42.11 / 41.48 ms** |
| **Large 24L GPT-350M** (`24L/16H/1024D, V=32k, B=16, T=512`) — **Infer** | — | 37.50 ms | 15.96 ms | **13.21 ms** *(`620.1k tok/s`, Hopper-FP8)* | 19.71 ms | **12.57 / 12.38 ms** |
| **XL 24L GPT-1.3B** (`24L/16H/2048D, V=32k, B=8, T=512`) — **Train** | — | — | 83.86 ms *(AMP)* | **73.20 ms** *(`56.0k tok/s`, Hopper-FP8)* | 93.15 ms | **71.00 / 70.53 ms** |
| **XL 24L GPT-1.3B** (`24L/16H/2048D, V=32k, B=8, T=512`) — **Infer** | — | — | 24.29 ms *(AMP)* | **16.31 ms** *(`251.2k tok/s`, Hopper-FP8)* | 27.51 ms | 20.40 / 20.25 ms |

> **Key takeaways from the Stage 2 H200 LiTorch vs `torch.compile` comparison:**
> 1. **Beats BOTH `torch.compile(default)` AND `torch.compile(mode="reduce-overhead")` across small, medium, and 6-layer Datacenter GPTs—and on 24-layer 1.3B GPT inference:** Stage 2 (`cuda-bf16-triton-graph` & `cuda-fp8-triton-graph`) beats `torch.compile` (`reduce-overhead`) on 4-layer MLP (**6.05×** train / **5.0×** infer), ResNet-18 training (`5.13 ms` vs `5.64 ms`), `D=512` TransformerBlock (`0.38 / 0.09 ms` vs `0.77 / 0.13 ms`), Small 6L GPT (`1.24 / 0.26 ms` vs `1.55 / 0.30 ms`), **Datacenter 6L GPT (`6.58 / 1.67 ms` vs `7.13 / 1.72 ms`, hitting `1.24M tok/s` train and `4.90M tok/s` infer!)**, and **24-layer 1.3B GPT inference (`16.31 ms` vs `20.25 ms` = `1.24×` faster!)**.
> 2. **1.27×–1.69× faster than Python PyTorch Eager (`AdamW(fused=True)`) on 24-layer 350M & 1.3B LLMs, matching `torch.compile` within ~3.6% on 1.3B training:** Combining chunked `triton-linear-cross-entropy` (zero `[B·T, V]` logit tensor allocation), single-pass SM-parallel `RMSNorm`/`LayerNorm` backward, fused `triton-tok-pos-embed`, Hopper cuDNN 9 `wgmma`/TMA SDPA (`torch-enable-hopper-sdp!`), native `BF16` live weights + C++ `FP32` master-weight `AdamW`, and Hopper `FP8` (`e4m3fn` `at::_scaled_mm`), 24L 350M GPT drops from `55.30 / 15.96 ms` → **`47.22 / 13.21 ms`** and 24L 1.3B GPT hits **`73.20 / 16.31 ms`** (vs `70.53 / 20.25 ms` `torch.compile`).
> 3. **Automatic precision/kernel selection via `auto-tune-model`:** `auto-tune-model` benchmarks `cuda-bf16-triton-graph` and `cuda-fp8-triton-graph` side-by-side behind a relative-error accuracy gate—automatically picking `BF16` where quantization overhead exceeds GEMM savings (`D <= 512`) and `FP8` where Hopper `1,979 TFLOPS` Tensor Cores dominate (`D >= 1024` inference & `D >= 2048` training).

---

## 4. Part I — Training Optimization Tutorial

Follow these 8 steps whenever you author and scale a model for training in LiTorch.

### Step 1: Verify Architecture Shapes Statically with Z3 (`packages/shape_verify`)

Before allocating gigabytes of weights or waiting for an epoch to crash on a bad linear dimension, prove your architecture's shapes symbolically with Microsoft Z3:

```scheme
(import "nnlib")
(import "shape_verify")

(define net
  (Sequential
    (Conv2d 3 32 3 1 1)  (BatchNorm2d 32) (ReLU) (MaxPool2d 2)
    (Conv2d 32 64 3 1 1) (BatchNorm2d 64) (ReLU) (MaxPool2d 2)
    (Flatten)
    (Linear (* 64 8 8) 128) (GELU) (Linear 128 10)))

;; Proves exact output shape `(B 10)` for symbolic batch B, or prints exact failing layer!
(verify-model-shapes net '(32 3 32 32))
```

### Step 2: Profile First (`lib/profile.scm`) — Never Guess

GPU execution is **asynchronous**: timing without synchronizing measures kernel enqueue time instead of real execution time! Always synchronize (`torch-xpu-synchronize!`, `torch-cuda-synchronize!`, `torch-mps-synchronize!`, or `(torch-synchronize!)` from `lib/profile.scm`) and inspect per-layer time and memory:

```scheme
(import "nnlib")
(import "profile")

(define dev (torch-default-device))
(define gpt (GPT 8192 128 6 6 384 'norm 'rmsnorm 'mlp 'swiglu 'device dev))
(define idx (tensor-randint 0 8192 '(4 128) 'dtype 'int64 'device dev))

;; 1. Per-layer shapes, parameters, latency & FLOPs
(profile-model gpt idx)

;; 2. Bytecode VM hotspot profiler (catches slow Scheme loops outside libtorch)
(profile-run (lambda ()
               (let ((l (gpt 'loss idx idx)))
                 (l 'backward!)
                 (torch-synchronize! dev))))
(profile-report)

;; 3. Live GC & tensor memory breakdown
(memory-report)
```

### Step 3: Eliminate Data-Loading Stalls (`lib/data.scm`)

Never slice and shuffle mini-batches one-by-one in a Scheme loop on large datasets. Pass `'num-workers N` (`N = 2..8`) and `'device dev` to `DataLoader`—`lib/nnlib` transparently delegates to LiTorch's zero-GIL C++17 `PrefetchDataLoader` (`build/liblitorch_data.so`), overlapping shuffling, C++ augmentations (`'hflip-prob`, `'noise-std`, `'norm-mean`, `'norm-std`), and async host→device copies while your GPU trains:

```scheme
(import "nnlib")
(import "data")

(define dev (torch-default-device))
(define loader
  (DataLoader X-train Y-train
              'batch-size  64
              'shuffle     #t
              'num-workers 4
              'prefetch    8
              'hflip-prob  0.5
              'device      dev))

(loader 'for-each-batch
  (lambda (bx by)
    ;; `bx` and `by` are already augmented and resident on `dev`!
    ...))
(loader 'close!)
```

### Step 4: Use Automatic Mixed Precision (`with-autocast`)

Wrap the forward pass and loss computation in `(with-autocast dev 'bfloat16 ...)` (prefer `'bfloat16` on Intel Arc XPU, NVIDIA Ampere+, Apple M3+ and modern CPUs—it has FP32's exponent range so it requires **no loss scaling**; use `'float16` on older Volta/Turing NVIDIA GPUs). Keep `backward!` and `opt 'step!` outside `with-autocast`:

```scheme
(define opt (optim-adamw (gpt 'parameters) 3e-4))
(define (train-step idx tgt)
  (opt 'zero-grad!)
  (let ((loss (with-autocast dev 'bfloat16
                (gpt 'loss idx tgt))))
    (loss 'backward!)
    (clip-grad-norm! (gpt 'parameters) 1.0)
    (opt 'step!)
    (loss 'item)))
```

> **Tip:** As our MLP benchmark showed, verify with a quick timing run that AMP speeds up your specific workload—large Convs, Attention, and GPT layers typically gain **1.5×–2.6×**, while very small MLPs can be faster in pure FP32.

### Step 5: Enable Zero-Code-Change & Built-In AOT Triton GPU Ops (`packages/triton`)

When building Transformers/GPTs, prefer modern **LLaMA-style** blocks (`'norm 'rmsnorm 'mlp 'swiglu`) over legacy `LayerNorm + GELU`:
1. `lib/nnlib`'s `RMSNorm` and `SwiGLUMLP` **automatically dispatch** to fused AOT Triton kernels (`triton-rmsnorm`, `triton-swiglu`) on `'mps`, `'xpu`, and `'cuda` with zero code changes! Confirm with `(nn-triton-active?)` or force with `(nn-enable-triton! #t)`.
2. For large vocabularies (`V >= 8192`), replace `(nn-cross-entropy logits targets)` with **`(triton-cross-entropy logits targets)`**: it streams the softmax normalization in SRAM tiles without ever materializing a huge `[B*T, V]` FP32 probability tensor in VRAM (cutting both memory and time by **1.6×–4.1×**).

```scheme
(import "nnlib")
(import "triton")
(nn-enable-triton! #t)

;; Modern Transformer block: RMSNorm & SwiGLUMLP auto-dispatch to AOT Triton on GPU!
(define gpt (GPT 32000 512 6 8 512 'norm 'rmsnorm 'mlp 'swiglu 'device (torch-default-device)))

;; Tiled streaming Cross-Entropy for large vocabularies:
(define logits (gpt 'forward idx))                      ; [B, T, 32000]
(define loss   (triton-cross-entropy (logits 'reshape '(-1 32000))
                                     (tgt    'reshape '(-1))))
```

### Step 6: Fuse Custom Subgraphs (`define-triton-fused`, `dl_opt`, `ad_compile`)

Whenever you write a custom activation, gating block, loss function, or residual math expression combining ≥ 2 elementwise ops, fuse it so intermediate tensors never hit DRAM:

```scheme
;; Option A — GPU (AOT Metal / SPIR-V / CUBIN forward + exact analytical backward):
(import "triton")
(define-triton-fused (gated-residual x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x))
     (* 0.5 (nn-softplus (- x y)))))

;; Option B — Backend-agnostic (`dl_opt` picks Triton on GPU, fused C++17 on CPU):
(import "dl_opt")
(define-optimized (auto-fused-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x))
     (* 0.5 (nn-softplus (- x y)))))

;; Option C — Zero-tape OpenMP C++17 source-to-source AD on CPU (`ad_compile`):
(import "ad_compile")
(define-native-vjp-batch (fast-energy-vg (x double) (y double))
  (+ (* (- 1.0 x) (- 1.0 x)) (* 100.0 (* (- y (* x x)) (- y (* x x))))))
;; `(fast-energy-vg xy-tensor)` computes [val, dE/dx, dE/dy] across all CPU cores with zero PyTorch tape!
```

Also use **`dl-opt-matmul`** whenever multiplying chains of 3+ matrices with mismatched inner dimensions (`A @ B @ C` can differ by **5×–10×** in FLOPs depending on parenthesization!).

### Step 7: Compile Hot Non-Tensor / Custom-Op Loops with `define-native` + OpenMP

If `(profile-report)` shows time spent in Scheme loops (custom tokenizers, data parsing, custom kernels, physics/simulation rollouts, or custom PyTorch ops):
- Use **`define-native`** + **`parallel-for`** (emits `#pragma omp parallel for schedule(static)` with `-O3 -march=native -fopenmp`) for raw `float*` zero-copy tensor loops (measured **3.51×** faster on 8 cores over 1-thread C++17, and **48×–76×** over Python/VM!).
- Use **`define-native-autograd`** when the custom C++17 kernel must participate in PyTorch autograd (zero `setup.py` / `pybind11`!).

```scheme
;; Zero-copy OpenMP C++17 custom differentiable PyTorch op
;; (input tensor `x` is automatically saved by `define-native-autograd` for `backward`!):
(define-native-autograd (fast-softsign (x tensor) -> tensor)
  "Compute y = x / (1 + |x|) with OpenMP C++17 forward and backward."
  (forward
    (let* ((xc  (tensor-contiguous x))
           (n   (tensor-numel xc))
           (out (tensor-empty-like xc))
           (px  (tensor-data-f32 xc))
           (po  (tensor-data-f32 out)))
      (parallel-for (i 0 n)
        (let ((v (aref px i)))
          (aset! po i (/ v (+ 1.0 (abs v))))))
      out))
  (backward (grad-out)
    (let* ((xc  (tensor-contiguous x))
           (gc  (tensor-contiguous grad-out))
           (n   (tensor-numel xc))
           (gx  (tensor-empty-like xc))
           (px  (tensor-data-f32 xc))
           (pg  (tensor-data-f32 gc))
           (po  (tensor-data-f32 gx)))
      (parallel-for (i 0 n)
        (let ((d (+ 1.0 (abs (aref px i)))))
          (aset! po i (/ (aref pg i) (* d d)))))
      gx)))
```

### Step 8: Scale Across Multiple Processes / GPUs / Nodes (`lib/remote.scm`)

Because LiTorch has no GIL and transfers PyTorch Tensors over a binary wire protocol (`LTRP`, ~400 MB/s on local pipes), data-parallel training across local workers or SSH cluster nodes takes just a few lines with `WorkerPool`:

```scheme
(import "remote")

;; 4 local processes, or `(WorkerPool 'hosts '("user@gpu1" "user@gpu2" ...))`
(define pool (WorkerPool 4))
(pool 'import "nnlib")
(pool 'broadcast '(define net (Sequential (Linear 64 128) (GELU) (Linear 128 10))))

;; After each worker computes gradients into `grads`:
;; Average gradients across all workers and broadcast the averaged list back:
(define mean-grads (pool 'all-reduce! 'grads 'mean))
(pool 'close)
```

For interactive remote GPU/Slurm training with live local Qt 6 plots & hyperparameter sliders, see [docs/remote_session.md](remote_session.md).

---

## 5. Part II — Inference Optimization Tutorial

Inference has different priorities from training: **no gradients, no autograd graph, static shapes, fused layers, lower precision, and minimal per-request overhead**. Follow this checklist:

### Step 1: Always Call `(model 'eval!)` and Wrap Inference in `(no-grad ...)`

Never benchmark or serve inference without both:
- `(model 'eval!)` switches `BatchNorm` to frozen running statistics and disables `Dropout`.
- `(no-grad ...)` wraps `torch::NoGradGuard`, eliminating autograd metadata, saved activation tensors, and ~30%–50% of memory bandwidth!

```scheme
(model 'eval!)
(define logits
  (no-grad
    (model 'forward x)))
```

### Step 2: Algebraically Fold Layers (`optimize-sequential`)

For ConvNets and MLPs using `Sequential`, `packages/dl_opt`'s `(optimize-sequential model)` mathematically folds every `(Conv2d, BatchNorm2d)` pair into a single equivalent `Conv2d` (absorbing BN scale/shift/variance into `W` and `b`) and removes `Identity` and eval-mode `Dropout` modules completely—zero numerical error, fewer kernel launches:

```scheme
(import "nnlib")
(import "dl_opt")

(model 'eval!)
(define fast-model (optimize-sequential model))
```

### Step 3: Reduce Precision (`bfloat16` / `float16`) & Use AOT Triton Fusion

For GPU inference, memory bandwidth is almost always the limiter. Halving activation/weight bandwidth with `bfloat16` or `float16` (`with-autocast` or `(model 'to! dev 'bfloat16)`) plus AOT Triton fused ops (`RMSNorm`, `SwiGLUMLP`, `triton-add-rmsnorm`, `define-triton-fused`) yields **8×–20×** speedups over CPU FP32:

```scheme
(import "triton")
(nn-enable-triton! #t)
(model 'eval!)
(model 'to! dev)

(define logits
  (no-grad
    (with-autocast dev 'bfloat16
      (model 'forward x))))
```

For custom Triton kernels invoked repeatedly on fixed production shapes, wrap them with **`triton-autotune`** so the optimal `(BLOCK, num-warps)` configuration is benchmarked once and permanently cached in `build/triton_cache/autotune_*.json`.

### Step 4: Autoregressive LLM / GPT Decoding Best Practices

Token-by-token generation is **100% memory-bandwidth bound** (batch size 1 reading the entire model weights per token):
- Always use an **incremental KV-cache** (built into [`ylecun/litorch-modelzoo`'s `llm`](https://github.com/ylecun/litorch-modelzoo/blob/main/packages/llm/README.md) package) so decoding is $O(T)$ per token instead of $O(T^2)$.
- Keep weights in **`bfloat16`** (or `float16`), cutting weight memory reads by 2×.
- Enable **`(nn-enable-triton! #t)`** so `RMSNorm`, `SwiGLUMLP`, and fused residual+norm (`triton-add-rmsnorm`) avoid extra VRAM round-trips at every decoder layer.
- Always wrap the generation loop in **`(no-grad ...)`**.

### Step 5: One-Line Ahead-of-Time OpenVINO Compilation (Intel CPU / Arc GPU / NPU)

On Intel hardware, **OpenVINO** performs aggressive whole-graph static compilation (operator fusion, Winograd/INT8/FP16 conv layout transforms, constant folding, and direct Intel NPU / Arc GPU dispatch). In our benchmarks, `ov-export-module` accelerated **ResNet-18 inference by 76.0× vs CPU** (`544.95 ms → 7.17 ms`) and **MLP inference by 14.3×** (`6.62 ms → 0.46 ms`)—with **zero Python and zero ONNX export**:

```scheme
(import "nnlib")
(import "openvino")

(model 'eval!)
;; 1-line export & compile to best Intel target ("NPU" -> "GPU" -> "CPU"):
(define ov-net
  (ov-export-module model '(32 3 64 64)
                    'device (ov-best-device)   ; or explicitly "GPU", "NPU", "CPU"
                    'fp16?  #t                 ; optional FP16 weight compression
                    'save   "resnet18_ov.xml"))

;; Call like a normal LiTorch module — accepts & returns PyTorch Tensors!
(define logits (ov-net x-cpu))
```

*(Note: Intel NPU requires static input shapes—pass the exact batch/spatial shape like `'(1 3 224 224)`.)*

### Step 5b: Whole-Graph OpenXLA / PJRT Compilation (`xla-compile-module`)

For Transformer, MLP, `SwiGLUMLP`, `RMSNorm`/`LayerNorm`, or custom `xla-forward` models across **NVIDIA CUDA, Google Cloud TPU, AMD ROCm, Apple MPS, or CPU**, `packages/xla` compiles the entire `nnlib` module into a **single fused OpenXLA executable** with persistent device-resident weights (`PJRT_Buffer`) and zero Python at runtime:

```scheme
(import "nnlib")
(import "xla")

(define xla-net (xla-compile-module model 'name "my_xla_model"))

;; Standard Tensor call (weights stay on PJRT device):
(define logits (xla-net x))

;; Zero-copy persistent on-device call (no H2D/D2H copy per step):
(define bx   (xla-device-put x))
(define bout (xla-net bx))
(define y    (xla-device-get bout))
(xla-device-free! (list bx bout))
```

Or simply let **`auto-tune-model`** (with default `'xla? 'auto`) benchmark `xla-<backend>-fp32` / `xla-<backend>-bf16` head-to-head against PyTorch, AOT Triton, CUDA Graphs, and OpenVINO automatically. See **[StableHLO / XLA / Shardy Guide (`docs/xla.md`)](xla.md)** and **[Multi-GPU Benchmarks (`docs/benchmarks.md`)](benchmarks.md)**.

### Step 6: Deterministic Memory Control for Low-Latency Serving

Unlike Python or tracing-GC Lisps, LiTorch uses **deterministic O(1) reference counting** (`docs/gc.md`): intermediate tensors are freed the instant they leave scope, with zero unpredictable stop-the-world GC pauses. For long-running inference servers, periodically call `(gc-collect-cycles)` between requests only if you allocate cyclic closures, and inspect `(gc-stats)` / `(memory-report)` to confirm zero memory growth.

---

## 6. Part III — Hardware-Specific Playbooks

### 6.1 Intel Machines (x86_64 CPU, Intel Arc XPU & Intel NPU)

#### Build & Setup
```bash
# Install Intel PyTorch XPU + OpenVINO SDK and build everything:
./scripts/setup_intel_accel.sh --all

# Build core + XPU + OpenVINO + AOT Triton SPIR-V + DataLoader:
make -j$(nproc) USE_XPU=1 NATIVE_ARCH=1 torch data openvino triton
```

#### CPU Tuning (Core Ultra / Xeon)
- **oneDNN / AVX2 / AVX-VNNI / AMX**: Active automatically in `libtorch` (`(torch-mkldnn-available?)` → `#t`). Verify ISA kernel dispatch with `ONEDNN_VERBOSE=1 ./litorch ...`.
- **Thread count**: Match physical cores (not hyperthreads) for GEMM/Conv workloads: `(torch-set-num-threads! 8)` or `OMP_NUM_THREADS=8`.
- **OpenMP C++17**: Use `(parallel-for (i 0 n) ...)` inside `define-native` (measured **3.51×** speedup on 8-core Lunar Lake).

#### Intel Arc GPU (`xpu` — Integrated Arc 140V / Discrete Arc A770/B580)
- **Device & sync**: `(torch-default-device)` selects `'xpu` automatically; synchronize with `(torch-xpu-synchronize!)` when timing.
- **Mixed precision**: `(with-autocast 'xpu 'bfloat16 ...)` taps Intel **XMX** matrix engines—up to **2.64× faster** than XPU FP32 on ResNet-18 training and **3.1×** on inference!
- **AOT Triton SPIR-V**: Compiled once via `pytorch-triton-xpu` into `build/triton_cache/*.spv`, then loaded directly via Level Zero + SYCL onto PyTorch's active XPU queue with **zero Python at runtime** (measured **2.29×** on GPT training, **2.94×** on custom gated fusion).
- **Linux permissions**: Ensure `libze-intel-gpu1` is installed and your user can access `/dev/dri/renderD128` (`render` group).

#### Intel NPU & Arc GPU Deployment (OpenVINO)
- Use **`ov-export-module`** for static-shape ConvNet/MLP/encoder inference: on Lunar Lake, OpenVINO `"GPU"` hit **76× vs CPU** on ResNet-18 and **14.3×** on MLP!
- For ultra-low-power always-on inference on Intel Core Ultra NPU (`/dev/accel/accel0`), install Intel's `linux-npu-driver` `.deb` packages and pass `'device "NPU"` with fixed batch/spatial shapes.

---

### 6.2 Apple Silicon Macs (M1–M5 Unified Memory & Metal / MPS)

#### Build & Setup
```bash
# Automated Homebrew + libtorch + Metal Triton + Qt 6 + FFmpeg build:
bash scripts/setup_macos.sh
# Or build directly:
make -j$(sysctl -n hw.ncpu) NATIVE_ARCH=1
```

#### Key Optimizations on Apple Silicon
- **Unified Memory Architecture (UMA)**: CPU and GPU share the same high-bandwidth memory pool (100–546+ GB/s). Large LLMs and batches fit without discrete VRAM limits, and `(x 'to 'mps)` transfers avoid slow PCIe bottlenecks.
- **Zero-Python Native Metal Triton (`packages/triton`)**: Built automatically by `make` on macOS! Unlike upstream Python Triton (which has no Apple Silicon backend), LiTorch's pure-Scheme compiler (`packages/triton/metal.scm`) compiles `define-triton`, `define-triton-fused`, `triton-map`, `dl_opt` `define-optimized`, `triton-rmsnorm`, `triton-swiglu`, and `triton-cross-entropy` directly into **Apple Metal Shading Language (`.metal`)** with **zero Python even on cache misses**, delivering **4.1×–5.9× speedups** over eager PyTorch MPS on Apple M5!
- **Auto-dispatch**: Keep `(nn-enable-triton! 'auto)` (default) so `RMSNorm` and `SwiGLUMLP` automatically run on native Metal kernels whenever tensors live on `'mps`.
- **Precision rules for Metal**:
  - **Never use `float64` on `'mps`** — Apple Metal does not support FP64 tensors (keep weights/inputs `float32`, `float16`, or `bfloat16` on M3+ / macOS 14+).
  - Use `(with-autocast 'mps 'float16 ...)` (M1/M2) or `'bfloat16` (M3/M4/M5) for Transformer/Conv workloads.
- **Timing & CPU**: Always call `(torch-mps-synchronize!)` before stopping timers. On CPU, Apple Clang + Accelerate/AMX handle BLAS automatically; `define-native` compiles with `-O3 -mcpu=native`.

---

### 6.3 NVIDIA GPUs (CUDA, Tensor Cores & Triton CUBIN/PTX)

#### Build & Setup
```bash
# Install CUDA-enabled PyTorch + OpenAI Triton:
pip install torch triton

# Build LiTorch with CUDA libtorch + AOT Triton CUBIN/PTX launcher + DataLoader:
make -j$(nproc) USE_CUDA=1 NATIVE_ARCH=1 torch data triton
```
*(The Makefile automatically detects both system `/usr/local/cuda` and pip `nvidia-*-cu*` headers/libraries.)*

#### Key Optimizations on NVIDIA GPUs
- **Tensor Cores via AMP**:
  - On **Ampere / Ada / Hopper / Blackwell** (RTX 30xx/40xx/50xx, A100, H100, B200): always wrap forward+loss in **`(with-autocast 'cuda 'bfloat16 ...)`** (zero loss-scaling hassle, full Tensor Core throughput).
  - On **Volta / Turing** (V100, T4, RTX 20xx): use `'float16`.
  - **Dimension alignment**: Keep hidden sizes, channel counts, batch sizes, and vocabulary sizes multiples of **8** (FP16/BF16) or **16/64** (Hopper/Blackwell TMA) to maximize Tensor Core occupancy.
- **Zero-Python AOT Triton CUBIN/PTX**: `packages/triton` compiles kernels via `triton` once per content hash to `.cubin`/`.ptx` in `build/triton_cache/`, then launches them straight through the CUDA Driver API (`libcuda.so.1`) onto `c10::cuda::getCurrentCUDAStream()` with **zero Python overhead** (reaching **4.28 TB/s** HBM3e bandwidth and **5.0×–6.5×** speedups on NVIDIA H200 — see [Section 3.7](#37-nvidia-h200-sxm-datacenter-benchmarks--python-pytorch-comparison)).
- **Hopper / Ada Native `FP8` (`e4m3fn` `at::_scaled_mm`) & `BF16` Live Weights**:
  - Call `(model 'to-dtype! 'bfloat16)` so weights live natively in `BF16` with zero runtime `autocast` weight-cast kernels while `optim-adamw` / `optim-adam` automatically maintain `FP32` master weights in C++.
  - On SM89+/SM90+ GPUs (`(torch-fp8-available?)` → `#t`), `(nn-enable-fp8! #t)` (or `auto-tune-model`'s `cuda-fp8-triton-graph` plan) accelerates `Linear` and `GPT` layers with 2D fused `cast+transpose+amax` Triton kernels + `at::_scaled_mm` FP8 Tensor Cores (and cached pre-quantized FP8 weights in inference).
  - `(torch-enable-hopper-sdp! #t)` (enabled automatically by `auto-tune-model` on SM90+) prioritizes cuDNN 9's Hopper `wgmma`/TMA FlashAttention-3 style SDPA ahead of Ampere FlashAttention-2.
- **CUDA Graphs (`torch-make-cuda-graph`) & Multi-Tensor Fused `AdamW`**:
  - `optim-adamw` and `optim-adam` automatically dispatch to ATen's multi-tensor `at::_fused_adamw_` / `at::_fused_adam_` with GPU-resident tensor learning rates (and `at::_foreach_zero_` in `zero-grad!`, `at::_foreach_norm` + `at::_foreach_mul_` in `clip-grad-norm!`), making full training steps + LR schedules 100% CUDA-Graph-capturable.
  - `(auto-tune-model model sample-x)` automatically benchmarks `cuda-*-graph` plans, or you can wrap any fixed-shape step/forward directly via `(torch-make-cuda-graph fn 'warmup 2 'params (model 'parameters) 'optimizer opt)` to replay 100+ GPU kernels in `< 5 µs`.
- **Autotuning**: Wrap custom `define-triton` kernels with **`triton-autotune`** across `BLOCK` (`128..2048`) and `num-warps` (`2, 4, 8`) to saturate SM warps on your exact GPU generation.
- **Zero-GIL DataLoader + Timing**: Use `(DataLoader X Y 'batch-size 128 'num-workers 4 'prefetch 8 'device 'cuda)` to keep the GPU fed, and always call `(torch-cuda-synchronize!)` before measuring latency.
- **OpenXLA / PJRT Whole-Graph Fusion & Multi-GPU Shardy SPMD**:
  - Install the CUDA PJRT plugin (`bash scripts/setup_pjrt.sh --cuda && make USE_CUDA=1 pjrt`) to unlock whole-graph StableHLO/XLA compilation (`xla-compile-module`, `xla-jit`, `xla-value-and-grad`) and automatic `xla-cuda-fp32` / `xla-cuda-bf16` plans inside `auto-tune-model` (plus **3.4× multi-GPU NVLink scaling** via Shardy `xla-mesh` on 4×H200 — see [docs/xla.md](xla.md) and [docs/benchmarks.md](benchmarks.md)).
- **Multi-GPU & Slurm HPC**: Use `packages/remote_session` (`(rs.connect 'host "..." 'gpu 0 'slurm '((partition . "gpu") (gres . "gpu:1") ...))`) or `WorkerPool` across multiple worker processes (each pinned via `CUDA_VISIBLE_DEVICES`).

---

### 6.4 AMD Machines (Ryzen/EPYC CPUs & Radeon/Instinct ROCm GPUs)

#### AMD Ryzen & EPYC CPUs (Zen 3 / Zen 4 / Zen 5)
AMD x86_64 CPUs are first-class targets in LiTorch with zero extra configuration:
```bash
# Build with -march=native to unlock AVX2 (Zen 3) and AVX-512 (Zen 4 / Zen 5):
make -j$(nproc) USE_XPU=0 USE_CUDA=0 NATIVE_ARCH=1
```
- **AVX-512 & SIMD**: `define-native` and `ad_compile` always compile with `-O3 -march=native`, automatically vectorizing loops with AVX2/AVX-512 on Zen 4/5 Ryzen and EPYC processors.
- **High-Core-Count OpenMP & NUMA Tuning (EPYC / Threadripper)**:
  - Use `(parallel-for (i 0 n) ...)` inside `define-native` and `define-native-vjp-batch` (`ad_compile`) to scale across cores.
  - On multi-CCD / dual-socket EPYC machines, pin threads to physical cores and keep memory local to prevent cross-NUMA cache bouncing:
    ```bash
    OMP_NUM_THREADS=16 OMP_PROC_BIND=close OMP_PLACES=cores ./litorch my_train.scm
    ```
- **Data Loading & CPU Inference**: Combine `PrefetchDataLoader` (`'num-workers 4..8`), `(with-autocast 'cpu 'bfloat16 ...)` (hardware AVX-512 BF16 on Zen 4/5!), `(optimize-sequential net)` Conv+BN folding, and `dl-opt-matmul` for maximum CPU throughput.

#### AMD Radeon & Instinct GPUs (ROCm / HIP on Linux)
Because PyTorch's Linux **ROCm** wheels expose AMD GPUs through PyTorch's HIP-translated `cuda` device API (`libtorch_hip` / `libtorch_cuda` compatibility):
```bash
# 1. Install PyTorch ROCm wheel in a Python venv (match your installed ROCm version):
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2

# 2. Point TORCH_PREFIX at that ROCm torch installation and build:
make -j$(nproc) USE_XPU=0 USE_CUDA=1 NATIVE_ARCH=1 torch data
```
- **What works out of the box on ROCm GPUs**:
  - `(torch-cuda-available?)` → `#t`, `(torch-default-device)` → `'cuda`, `(net 'to! 'cuda)`, `(torch-cuda-synchronize!)`
  - **Matrix Cores (MFMA/WMMA)**: `(with-autocast 'cuda 'bfloat16 ...)` (CDNA2/CDNA3 MI250/MI300 & RDNA3/4 RX 7900/9070) or `'float16` via hipBLASLt, MIOpen, and FlashAttention/rocWMMA SDPA (`nn-scaled-dot-product-attention`)
  - All of `lib/nnlib`, `PrefetchDataLoader` (`'device 'cuda`), `dl_opt` algebraic rewrites, `dl-opt-matmul`, `optimize-sequential` Conv+BN folding, and multi-GPU `WorkerPool` (pin workers with `HIP_VISIBLE_DEVICES=0,1,...`)
- **Current status of `packages/triton` on ROCm**:
  - `build/liblitorch_triton.so`'s CUDA launcher currently binds NVIDIA's `libcuda.so.1` driver API for CUBIN/PTX modules (rather than AMD's `libamdhip64.so` HSACO loader). On ROCm systems, keep `(nn-enable-triton! #f)` (or don't build `make triton`) so `lib/nnlib` runs cleanly on ROCm PyTorch's native MIOpen/hipBLASLt/FlashAttention kernels.

---

## Quick Verification Checklist Before Any Production Run

1. `(verify-model-shapes net input-shape)` passes with zero shape errors.
2. `(profile-model net sample-x)` confirms compute is spent in GEMM/Conv/Attention, not Scheme loops.
3. `DataLoader` uses `'num-workers > 0` (`(loader 'native?)` → `#t`).
4. GPU device is active (`(torch-default-device)` ≠ `'cpu`), timings call `(torch-synchronize!)`, and AMP `bfloat16` has been A/B-tested on your batch size.
5. `RMSNorm`/`SwiGLUMLP` + `triton-cross-entropy` + `define-triton-fused` are active on supported Triton GPUs (`mps`/`xpu`/`cuda`).
6. Inference runs under `(model 'eval!)` + `(no-grad ...)` + `(optimize-sequential model)` (and `ov-export-module` on Intel targets or `xla-compile-module` / `auto-tune-model` `'xla? 'auto` for whole-graph OpenXLA compilation).

<!-- doc-nav -->
---

← Previous: [Hardware Acceleration & OpenVINO](accelerators.md) · [Documentation Index](README.md) · Next: [Homoiconic DL Compiler](dl_compiler.md) →
