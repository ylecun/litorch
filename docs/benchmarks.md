# LiTorch Benchmarks: NVIDIA H200, Apple Silicon M5 & Intel Arc

This document consolidates all verified **kernel**, **whole-graph compiler**, **end-to-end architecture**, and **multi-GPU SPMD** benchmarks across LiTorch's execution backends — **Zero-Python AOT Triton (`packages/triton`)**, **Zero-Python OpenXLA / Shardy PJRT (`packages/xla`)**, **CUDA Graphs & Hardware Auto-Tuner (`packages/dl_opt`)**, **Native C++17 + OpenMP (`define-native`)**, and **OpenVINO (`lib/openvino.scm`)** — compared head-to-head against **PyTorch Eager** and **Python `torch.compile`**.

---

## Table of Contents

1. [Test Platforms & Reproducibility](#1-test-platforms--reproducibility)
2. [Executive Summary: Which Backend Wins Where?](#2-executive-summary-which-backend-wins-where)
3. [Cross-Platform Head-to-Head: OpenXLA / PJRT vs AOT Triton vs PyTorch (NVIDIA H200 vs Apple M5)](#3-cross-platform-head-to-head-openxla--pjrt-vs-aot-triton-vs-pytorch-nvidia-h200-vs-apple-m5)
   - [3.1 NVIDIA H200 SXM (`cuda` — 1× H200)](#31-nvidia-h200-sxm-cuda--1-h200)
   - [3.2 Apple Silicon M5 (`mps` — Unified Memory Metal)](#32-apple-silicon-m5-mps--unified-memory-metal)
   - [3.3 Direct GPU vs Apple Silicon Comparison (Identical Shapes)](#33-direct-gpu-vs-apple-silicon-comparison-identical-shapes)
4. [Multi-GPU Scaling: 4× NVIDIA H200 OpenXLA Shardy 2D SPMD (NVLink 4.0)](#4-multi-gpu-scaling-4-nvidia-h200-openxla-shardy-2d-spmd-nvlink-40)
5. [AOT Triton Kernel Benchmarks Across All Three GPU Families (H200, Apple M5, Intel Arc 140V)](#5-aot-triton-kernel-benchmarks-across-all-three-gpu-families-h200-apple-m5-intel-arc-140v)
6. [End-to-End Model Training & Inference (MLP, ResNet-18, Transformer, 1.3B GPT vs `torch.compile`)](#6-end-to-end-model-training--inference-mlp-resnet-18-transformer-13b-gpt-vs-torchcompile)
   - [6.1 NVIDIA H200 SXM (`auto-tune-model` Live-BF16 / Hopper-FP8 vs Python `torch.compile`)](#61-nvidia-h200-sxm-auto-tune-model-live-bf16--hopper-fp8-vs-python-torchcompile)
   - [6.2 Intel Core Ultra 7 268V + Intel Arc 140V (`xpu` + OpenVINO)](#62-intel-core-ultra-7-268v--intel-arc-140v-xpu--openvino)

---

## 1. Test Platforms & Reproducibility

| Platform | Hardware | Software Stack | Zero-Python Backends Tested |
| :--- | :--- | :--- | :--- |
| **Datacenter GPU (1× & 4×)** | **NVIDIA H200 SXM** (`sm_90a`, 141 GB HBM3e @ 4.8 TB/s per GPU, NVLink 4.0 @ 900 GB/s; sustained `[8192×8192]` BF16 GEMM = **795.7 TFLOPS**) | Linux x86_64, CUDA `13.4` (Driver `590.48`), cuDNN `9.26`, PyTorch `2.15.0+cu132`, Triton `3.9.0`, OpenXLA PJRT `pjrt-2026-12-29` (`cuda13`) | `libtorch_cuda.so`, AOT Triton `.cubin`, CUDA Graphs, Hopper FP8 (`at::_scaled_mm`), OpenXLA CUDA PJRT & 4-GPU Shardy SPMD |
| **Mac / Apple Silicon** | **Apple M5** (arm64, 16 GB Unified Memory, integrated Apple M5 GPU) | macOS, Apple Clang `-O3`, PyTorch `2.8.0` (`mps`), OpenXLA Metal/MLX PJRT `pjrt-2026-12-29` (`mps`) | `libtorch` `MPSStream`, pure-Scheme AOT Metal `.metal` (`packages/triton`), OpenXLA MPS PJRT (`pjrt_c_api_mps_plugin.dylib`) |
| **Client x86_64 + iGPU** | **Intel Core Ultra 7 268V** (8 cores, 30 GiB RAM) + **Intel Arc Graphics 140V** (64 EUs, Lunar Lake) | Linux 7.0, `g++ 15.2 -O3 -march=native`, PyTorch `2.7.1+xpu`, `pytorch-triton-xpu 3.3.1`, OpenVINO `2026.5` | `libtorch_xpu.so`, AOT Triton `.spv` (Level Zero + SYCL), OpenVINO (`GPU`/`CPU`), OpenMP C++17 |

Reproduce every benchmark directly from the repository root:

```bash
# 1. Install the native OpenXLA PJRT plugin for the current host (auto-detects MPS / CUDA / CPU)
bash scripts/setup_pjrt.sh

# 2. Cross-platform PyTorch Eager vs AOT Triton vs OpenXLA/PJRT (+ 4-GPU Shardy SPMD) benchmark
./litorch examples/homoiconic-ai/xla_gpu_bench.scm

# 3. Focused AOT Triton kernel & fusion demo
./litorch examples/homoiconic-ai/triton_gpu_demo.scm

# 4. End-to-end architecture & auto-tuner benchmarks
./litorch examples/core/optimization_bench.scm
./litorch examples/homoiconic-ai/autotune_model_demo.scm
```

> **Measurement methodology:** All GPU benchmarks keep inputs and weights **100% resident in device memory** (`'device 'cuda` / `'device 'mps` for PyTorch & Triton; `xla-device-put` / `xla-shard-put` persistent `PJRT_Buffer`s via `pjrt-execute!` / `pjrt-execute-spmd!` for OpenXLA), run warmup iterations to complete all JIT/AOT compilations, synchronize the active device stream/PJRT completion event, and report the **median per-iteration latency (ms)** across 3 timed batches.

---

## 2. Executive Summary: Which Backend Wins Where?

| Workload Regime | Winner on **NVIDIA H200 (`cuda`)** | Winner on **Apple Silicon M5 (`mps`)** | Why |
| :--- | :--- | :--- | :--- |
| **Custom elementwise & reduction forward kernels** (`RMSNorm`, online `Cross-Entropy`, gated activations) | **LiTorch AOT Triton (`.cubin`)** (**1.6×–6.5×** vs Eager; **1.3×** vs `torch.compile`) | **LiTorch AOT Triton (`.metal`)** (**4.1×–6.9×** vs Eager; **1.5×–9.2×** vs XLA MPS) | Single hand/AST-fused SRAM-tiled kernel (`4.28 TB/s` on H200 HBM3e; zero `[N,V]` softmax materialization) |
| **Large multi-op Forward + Backward subgraphs & MLPs** (`xla-value-and-grad`) | **LiTorch OpenXLA PJRT (`cuda`)** (**6.94×** on 67M 9-op fwd+bwd; **3.52×** on BF16 MLP4 fwd+bwd) | **LiTorch AOT Triton (`.metal`)** (**2.8×** vs Eager; XLA MPS is **1.9×** in FP32) | OpenXLA fuses forward + loss + reverse-mode AD into a single GPU pass without saving intermediate DRAM tensors |
| **Multi-layer BF16 Transformers (moderate batch / fusion-bound)** (`6L, B=8, T=256, D=512`) | **LiTorch OpenXLA PJRT (`cuda`)** (**1.97×** fwd, **3.21×** fwd+bwd vs Eager; **2.4×** faster fwd+bwd than Triton+Graph) | **LiTorch AOT Triton (`.metal`)** (**1.50×** fwd, **1.31×** fwd+bwd vs Eager MPS) | On CUDA, OpenXLA compiles all 6 layers + backward into 1 executable (`gemm_fusion`); on MPS, PyTorch `MPSGraph` + LiTorch `.metal` leverages hardware BF16 GEMMs (`4×` faster than `jax-mps` MLX) |
| **Large single-GPU LLMs (`D >= 1024`, 350M–1.3B GPT, `V=32k+`)** | **LiTorch Stage 2 (`cuda-bf16/fp8-triton-graph`)** (**1.24×** faster than `torch.compile` on 1.3B GPT infer; matches `torch.compile` within ~3.6% on 1.3B train) | **LiTorch AOT Triton (`.metal`) + `bfloat16`** | Combines Hopper cuDNN 9 `wgmma`/TMA FlashAttention, Hopper `1,979 TFLOPS` FP8 `at::_scaled_mm`, chunked `triton-linear-cross-entropy`, and CUDA Graphs |
| **Multi-GPU / TPU Tensor + Data Parallelism** | **LiTorch OpenXLA Shardy (`packages/xla`)** (**3.37×** fwd = **2.22 PFLOPS**, **3.18×** fwd+bwd = **2.08 PFLOPS** on 4×H200 NVLink) | N/A *(single unified SoC GPU)* | `sdy.mesh` + `sdy.sharding` automatically partitions forward & backward and schedules overlapped NCCL NVLink `all-reduce` / `reduce-scatter` collectives |

---

## 3. Cross-Platform Head-to-Head: OpenXLA / PJRT vs AOT Triton vs PyTorch (NVIDIA H200 vs Apple M5)

Measured with [`examples/homoiconic-ai/xla_gpu_bench.scm`](../examples/homoiconic-ai/xla_gpu_bench.scm) (plus Python PyTorch `Eager` & `torch.compile` reference on the exact same shapes).

### 3.1 NVIDIA H200 SXM (`cuda` — 1× H200)

| Workload | Pass | LiTorch PyTorch Eager (`cuda`) | LiTorch AOT Triton (+ CUDA Graph) | **LiTorch OpenXLA PJRT (`cuda`)** | Python PyTorch `2.15` (`Eager` / `torch.compile`) | Best LiTorch Speedup vs Eager |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RMSNorm`** `[4096 × 1024]` FP32 | Fwd | 0.047 ms | **0.015 ms** | 0.054 ms | 0.015 / 0.031 ms | **3.16×** *(Triton)* |
| **`RMSNorm`** `[65536 × 4096]` BF16 | Fwd | 1.658 ms | **0.303 ms** | 0.345 ms | — | **5.47×** *(Triton)* / **4.81×** *(XLA)* |
| **9-Op Gated Subgraph** (`4.19M` FP32) | Fwd | 0.093 ms | **0.019 ms** | 0.091 ms | 0.092 / 0.025 ms | **4.90×** *(Triton — 1.32× vs `compile`)* |
| **9-Op Gated Subgraph** (`4.19M` FP32) | Fwd+Bwd | 0.289 ms | 0.116 ms | **0.114 ms** | 0.283 / 0.245 ms | **2.53×** *(XLA — 2.15× vs `compile`)* |
| **9-Op Gated Subgraph** (`67.1M` FP32, 805 MB) | Fwd | 1.269 ms | **0.194 ms** | 0.320 ms | — | **6.54×** *(Triton, 4.28 TB/s)* |
| **9-Op Gated Subgraph** (`67.1M` FP32) | Fwd+Bwd | 3.766 ms | 1.246 ms | **0.542 ms** | — | **6.94×** *(XLA whole-graph AD!)* |
| **Cross-Entropy** `[512 × 32,000]` FP32 | Fwd | 0.074 ms | 0.039 ms | 0.134 ms | 0.075 / **0.034 ms** | **1.90×** *(Triton)* |
| **Cross-Entropy** `[512 × 32,000]` FP32 | Fwd+Bwd | 0.239 ms | **0.151 ms** | 0.210 ms | 0.174 / 0.208 ms | **1.59×** *(Triton — 1.38× vs `compile`)* |
| **Llama-3 Cross-Entropy** `[4096 × 128,256]` BF16 | Fwd | 1.030 ms *(2.80 uncached)* | **0.649 ms** *(0.428 fwd-only)* | 1.235 ms | — | **1.59×–6.53×** *(Triton, 0 GiB buf)* |
| **Llama-3 Cross-Entropy** `[4096 × 128,256]` BF16 | Fwd+Bwd | 3.238 ms | **2.258 ms** | 2.509 ms | — | **1.43×** *(Triton)* / **1.29×** *(XLA)* |
| **4-Layer MLP** (`B=256, 512→1024×3→10`) FP32 | Fwd | **0.082 ms** | 0.083 ms | 0.144 ms | 0.118 / 0.099 ms | **1.44× vs PyTorch** *(libtorch)* |
| **4-Layer MLP** (`B=256`) FP32 | Fwd+Bwd | 0.509 ms | 0.509 ms | **0.207 ms** | 0.748 / 0.583 ms | **2.46×** *(XLA — 2.82× vs `compile`)* |
| **4-Layer MLP** (`B=256`) BF16 | Fwd | 0.078 ms | **0.077 ms** *(0.04 tuned)* | 0.130 ms | 0.108 / 0.094 ms | **1.22×–2.35× vs `compile`** |
| **4-Layer MLP** (`B=256`) BF16 | Fwd+Bwd | 0.565 ms | 0.566 ms *(0.20 step)* | **0.161 ms** | 0.638 / 0.534 ms | **3.52×** *(XLA — 3.32× vs `compile`)* |
| **LLaMA SwiGLU** `[2048 × 1024, H=2816]` FP32 | Fwd | 0.152 ms | **0.127 ms** | 0.219 ms | 0.147 / 0.154 ms | **1.19×** *(Triton)* |
| **LLaMA SwiGLU** `[2048 × 1024, H=2816]` FP32 | Fwd+Bwd | 0.666 ms | **0.573 ms** | 0.620 ms | 0.608 / 0.604 ms | **1.16×** *(Triton)* |
| **LLaMA SwiGLU** `[2048 × 1024, H=2816]` BF16 | Fwd | 0.088 ms | **0.068 ms** | 0.152 ms | 0.076 / 0.086 ms | **1.30×** *(Triton)* |
| **LLaMA SwiGLU** `[2048 × 1024, H=2816]` BF16 | Fwd+Bwd | 0.331 ms | **0.273 ms** | 0.301 ms | 0.443 / 0.449 ms | **1.21×** *(Triton — 1.64× vs `compile`)* |
| **LLaMA SwiGLU** `[8192 × 4096, H=16384]` BF16 | Fwd | 5.376 ms | 5.206 ms | **5.009 ms** | — | **1.07×** *(XLA, 658.5 TFLOPS)* |
| **LLaMA SwiGLU** `[8192 × 4096, H=16384]` BF16 | Fwd+Bwd | 16.764 ms | 16.081 ms | **15.130 ms** | — | **1.11×** *(XLA)* |
| **1-Layer LLaMA** (`B=8, T=256, D=512, H=8`) FP32 | Fwd | 0.250 ms | **0.174 ms** | 0.227 ms | 0.253 / 0.170 ms | **1.43×** *(Triton)* |
| **1-Layer LLaMA** (`B=8, T=256, D=512, H=8`) FP32 | Fwd+Bwd | 1.171 ms | 0.888 ms | **0.659 ms** | 1.180 / 1.505 ms | **1.78×** *(XLA)* |
| **1-Layer LLaMA** (`B=8, T=256, D=512, H=8`) BF16 | Fwd | 0.206 ms | **0.163 ms** *(0.09 tuned)* | 0.176 ms | 0.232 / 0.130 ms | **1.27×–2.29×** *(Triton+Graph)* |
| **1-Layer LLaMA** (`B=8, T=256, D=512, H=8`) BF16 | Fwd+Bwd | 1.155 ms | 0.870 ms *(0.38 tuned)* | **0.392 ms** | 1.308 / 0.770 ms | **2.95×** *(XLA)* / **3.04×** *(tuned)* |
| **6-Layer LLaMA** (`B=8, T=256, D=512, H=8`) BF16 | Fwd | 1.239 ms | 0.970 ms | **0.628 ms** | 1.356 ms | **1.97×** *(XLA whole-stack)* |
| **6-Layer LLaMA** (`B=8, T=256, D=512, H=8`) BF16 | Fwd+Bwd | 6.146 ms | 4.513 ms | **1.912 ms** | 6.123 ms | **3.21×** *(XLA whole-stack AD!)* |
| **1-Layer LLaMA** (`B=16, T=512, D=1024, H=16`) BF16 | Fwd | 0.703 ms | **0.528 ms** | 0.681 ms | 0.454 / 0.461 ms | **1.33×** *(Triton + cuDNN9 SDPA)* |
| **1-Layer LLaMA** (`B=16, T=512, D=1024, H=16`) BF16 | Fwd+Bwd | 2.244 ms | **1.672 ms** | 2.085 ms | 1.542 / 1.570 ms | **1.34×** *(Triton + cuDNN9 SDPA)* |

---

### 3.2 Apple Silicon M5 (`mps` — Unified Memory Metal)

Measured on **Apple M5** (`16 GB` unified memory, macOS) comparing **LiTorch PyTorch Eager (`mps`)**, **LiTorch Native Metal AOT Triton (`.metal`, zero Python even on cache misses)**, **LiTorch OpenXLA Metal/MLX PJRT (`mps`)**, and **Python PyTorch `2.8.0` (`mps`)** *(note: `torch.compile` Inductor GPU codegen is not supported on MPS in PyTorch 2.8)*:

| Workload | Pass | LiTorch PyTorch Eager (`mps`) | **LiTorch AOT Triton (`.metal`)** | LiTorch OpenXLA PJRT (`mps`) | Python PyTorch `2.8` (`mps`) | Best LiTorch Speedup vs Eager |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RMSNorm`** `[4096 × 1024]` FP32 | Fwd | 1.385 ms | **0.277 ms** | 0.812 ms | 0.277 ms *(`F.rms_norm`)* | **5.00×** *(Triton `.metal`)* / **1.71×** *(XLA)* |
| **9-Op Gated Subgraph** (`4.19M` FP32) | Fwd | 2.672 ms | **0.394 ms** | 0.608 ms | 2.639 ms | **6.78×** *(Triton `.metal`)* / **4.39×** *(XLA)* |
| **9-Op Gated Subgraph** (`4.19M` FP32) | Fwd+Bwd | 8.163 ms | **2.958 ms** | 4.390 ms | 7.045 ms | **2.76×** *(Triton — 2.38× vs PyTorch 2.8)* |
| **Cross-Entropy** `[512 × 32,000]` FP32 | Fwd | 2.104 ms | **0.509 ms** | 4.683 ms | 2.206 ms | **4.13×** *(Triton `.metal`)* |
| **Cross-Entropy** `[512 × 32,000]` FP32 | Fwd+Bwd | 7.652 ms | **3.583 ms** | 13.427 ms | 5.696 ms | **2.14×** *(Triton — 1.59× vs PyTorch 2.8)* |
| **4-Layer MLP** (`B=256, 512→1024×3→10`) FP32 | Fwd | **0.496 ms** | 0.496 ms | 0.673 ms | 0.492 ms | **1.00×** *(MPSGraph GEMM)* |
| **4-Layer MLP** (`B=256`) FP32 | Fwd+Bwd | 1.535 ms | 1.535 ms | 1.670 ms | 1.293 ms | — |
| **4-Layer MLP** (`B=256`) BF16 | Fwd | **0.152 ms** | **0.152 ms** | 0.663 ms | 0.186 ms | **1.22× vs PyTorch 2.8** *(MPS BF16)* |
| **4-Layer MLP** (`B=256`) BF16 | Fwd+Bwd | **0.525 ms** | **0.525 ms** | 1.518 ms | 0.578 ms | **1.10× vs PyTorch 2.8** *(MPS BF16)* |
| **LLaMA SwiGLU** `[2048 × 1024, H=2816]` FP32 | Fwd | 10.982 ms | **10.160 ms** | 10.894 ms | 10.534 ms | **1.08×** *(Triton `.metal`)* |
| **LLaMA SwiGLU** `[2048 × 1024, H=2816]` FP32 | Fwd+Bwd | 34.485 ms | **32.173 ms** | 32.626 ms | 32.057 ms | **1.07×** *(Triton)* / **1.06×** *(XLA)* |
| **LLaMA SwiGLU** `[2048 × 1024, H=2816]` BF16 | Fwd | 3.272 ms | **2.566 ms** | 9.342 ms | 2.671 ms | **1.28×** *(Triton `.metal`)* |
| **LLaMA SwiGLU** `[2048 × 1024, H=2816]` BF16 | Fwd+Bwd | 10.514 ms | **8.713 ms** | 28.832 ms | 8.829 ms | **1.21×** *(Triton `.metal`)* |
| **1-Layer LLaMA** (`B=8, T=256, D=512, H=8`) FP32 | Fwd | 6.445 ms | **5.352 ms** | 5.901 ms | 5.160 ms | **1.20×** *(Triton)* / **1.09×** *(XLA)* |
| **1-Layer LLaMA** (`B=8, T=256, D=512, H=8`) FP32 | Fwd+Bwd | 21.261 ms | **17.862 ms** | 18.370 ms | 19.541 ms | **1.19×** *(Triton — 1.09× vs PyTorch 2.8)* |
| **1-Layer LLaMA** (`B=8, T=256, D=512, H=8`) BF16 | Fwd | 3.044 ms | **2.051 ms** | 4.439 ms | 1.771 ms | **1.48×** *(Triton `.metal`)* |
| **1-Layer LLaMA** (`B=8, T=256, D=512, H=8`) BF16 | Fwd+Bwd | 12.095 ms | **9.253 ms** | 14.169 ms | 11.593 ms | **1.31×** *(Triton — 1.25× vs PyTorch 2.8)* |
| **6-Layer LLaMA** (`B=8, T=256, D=512, H=8`) BF16 | Fwd | 18.200 ms | **12.208 ms** | 25.206 ms | 10.585 ms | **1.49×** *(Triton `.metal`)* |
| **6-Layer LLaMA** (`B=8, T=256, D=512, H=8`) BF16 | Fwd+Bwd | 71.198 ms | **54.372 ms** | 84.379 ms | 67.657 ms | **1.31×** *(Triton — **1.24× vs PyTorch 2.8**)* |

> **Architectural analysis — Why AOT Triton `.metal` beats OpenXLA MPS on Apple Silicon:**
> 1. **Hardware `bfloat16` GEMMs + native `.metal` shaders:** On Apple M5, PyTorch's `MPSGraph` executes `bfloat16` matrix multiplications ~**3.8×–4.0× faster** than FP32 (`10.16 ms → 2.57 ms` on SwiGLU), and LiTorch's pure-Scheme Metal compiler (`packages/triton/metal.scm`) dispatches fused `.metal` compute shaders directly onto PyTorch's active `MPSStream` with zero copies. By contrast, OpenXLA's community `jax-mps` (MLX) PJRT plugin does not yet match `MPSGraph`'s `bfloat16` GEMM throughput (`9.34 ms` BF16 vs `10.89 ms` FP32) and does not support `float64`.
> 2. **Online SRAM-tiled reductions:** On `[512 × 32,000]` vocabulary Cross-Entropy, `triton-cross-entropy` streams `max`/`sum` in threadgroup SRAM (`0.509 ms`), whereas naive StableHLO `broadcast + select + reduce` in `jax-mps` materializes `[512, 32000]` buffers (`4.683 ms`).
> 3. **FP32 whole-graph fusion works well in OpenXLA MPS:** For pure FP32 elementwise subgraphs and FP32 Transformers, OpenXLA MPS outperforms Eager MPS (`0.608 ms` vs `2.672 ms` = **4.39×** on 9-op forward; `18.37 ms` vs `21.26 ms` = **1.16×** on 1L FP32 Transformer fwd+bwd).

---

### 3.3 Direct GPU vs Apple Silicon Comparison (Identical Shapes)

Comparing best LiTorch execution latency on **1× NVIDIA H200 SXM (`700 W` datacenter GPU)** vs **Apple Silicon M5 (`~25 W` laptop SoC)** on identical tensor shapes:

| Workload | Apple M5 Best (ms) | 1× NVIDIA H200 Best (ms) | H200 vs Apple M5 Ratio |
| :--- | :---: | :---: | :---: |
| **`RMSNorm`** `[4096 × 1024]` FP32 (Fwd) | 0.277 ms *(Triton `.metal`)* | **0.015 ms** *(Triton `.cubin`)* | **18.5×** *(bandwidth-bound: ~270 GB/s vs 4.8 TB/s)* |
| **9-Op Gated Subgraph** (`4.19M` FP32, Fwd) | 0.394 ms *(Triton `.metal`)* | **0.019 ms** *(Triton `.cubin`)* | **20.7×** |
| **9-Op Gated Subgraph** (`4.19M` FP32, Fwd+Bwd) | 2.958 ms *(Triton `.metal`)* | **0.114 ms** *(OpenXLA PJRT)* | **25.9×** |
| **Cross-Entropy** `[512 × 32,000]` FP32 (Fwd+Bwd) | 3.583 ms *(Triton `.metal`)* | **0.151 ms** *(Triton `.cubin`)* | **23.7×** |
| **4-Layer MLP** (`B=256`, BF16, Fwd+Bwd) | 0.525 ms *(MPS BF16)* | **0.161 ms** *(OpenXLA PJRT)* | **3.26×** *(small-batch launch-dominated)* |
| **LLaMA SwiGLU** `[2048 × 1024, H=2816]` BF16 (Fwd+Bwd) | 8.713 ms *(Triton `.metal`)* | **0.273 ms** *(Triton `.cubin`)* | **31.9×** *(Tensor Core compute-bound)* |
| **6-Layer LLaMA** (`B=8, T=256, D=512, H=8` BF16, Fwd) | 12.208 ms *(Triton `.metal`)* | **0.628 ms** *(OpenXLA PJRT)* | **19.4×** |
| **6-Layer LLaMA** (`B=8, T=256, D=512, H=8` BF16, Fwd+Bwd) | 54.372 ms *(Triton `.metal`)* | **1.912 ms** *(OpenXLA PJRT)* | **28.4×** |

---

## 4. Multi-GPU Scaling: 4× NVIDIA H200 OpenXLA Shardy 2D SPMD (NVLink 4.0)

Using `packages/xla`'s Shardy annotations (`(xla-mesh '((data 2) (model 2)))`, `'in-shardings`, and `xla-sharding-constraint`) with persistent per-GPU buffers (`xla-shard-put` + `pjrt-execute-spmd!`), OpenXLA automatically partitions both forward and reverse-mode AD across **4× NVIDIA H200 SXM GPUs** connected via **NVLink 4.0 (`900 GB/s` per GPU)** and schedules overlapped NCCL collectives — with **zero Python at runtime** and **zero manual collective calls**:

| Configuration (`SwiGLU FFN [8192 × 4096, H=16384]` BF16, `3.30 TFLOP` fwd / `9.90 TFLOP` fwd+bwd) | Forward Latency | Sustained Forward Compute | Fwd + Bwd Latency | Sustained Fwd + Bwd Compute | Scaling vs 1× H200 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1× H200** — PyTorch Eager (`cuda`) | 5.376 ms | 613.6 TFLOPS | 16.764 ms | 590.3 TFLOPS | 1.00× |
| **1× H200** — LiTorch AOT Triton + CUDA Graph | 5.206 ms | 633.6 TFLOPS | 16.081 ms | 615.4 TFLOPS | 1.04× |
| **1× H200** — LiTorch OpenXLA PJRT (`cuda`) | 5.009 ms | 658.5 TFLOPS | 15.130 ms | 654.0 TFLOPS | 1.11× |
| **4× H200** — **LiTorch OpenXLA Shardy `2×2` SPMD** (`data=2 × model=2`, NVLink 4.0) | **1.486 ms** | **2.22 PFLOPS** *(2,220 TFLOPS)* | **4.753 ms** | **2.08 PFLOPS** *(2,082 TFLOPS)* | **3.37× fwd / 3.18× fwd+bwd** vs 1×H200 XLA (**3.62× / 3.53×** vs Eager!) |

---

## 5. AOT Triton Kernel Benchmarks Across All Three GPU Families (H200, Apple M5, Intel Arc 140V)

Focused AOT Triton kernel fusion results (previously in [`docs/triton.md`](triton.md)), measured with [`examples/homoiconic-ai/triton_gpu_demo.scm`](../examples/homoiconic-ai/triton_gpu_demo.scm):

### NVIDIA H200 (Hopper `sm_90a` — CUDA / `.cubin`)

| Workload | Eager PyTorch CUDA | Fused AOT Triton CUBIN | Speedup |
| :--- | ---: | ---: | ---: |
| BF16 `RMSNorm` (`[65536 × 4096]`, LLM batch) | 1.68 ms | **0.304 ms** | **5.50×** |
| Streaming `triton-cross-entropy` (`N=4096, V=128,256` Llama-3 vocab) | 2.80 ms | **0.428 ms** | **6.53×** *(zero 2 GiB `[N,V]` buffer)* |
| `dl_opt` `define-optimized` (9-op gated block, `67M` fp32 = 805 MB I/O) | 0.948 ms | **0.188 ms** *(4.28 TB/s)* | **5.03×** |

### Apple Silicon (Apple M5 — Metal / `.metal`, Zero Python Even on Cache Misses)

| Workload | Eager PyTorch MPS | Fused Triton Metal (`.metal`) | Speedup |
| :--- | ---: | ---: | ---: |
| `nnlib` `RMSNorm` (`[4096 × 1024]`, auto-dispatched) | 1.48 ms *(1.39 ms)* | **0.28–0.29 ms** | **5.00×–5.03×** |
| Streaming `triton-cross-entropy` (`N=512, V=32,000` LLM vocab) | 2.19 ms *(2.10 ms)* | **0.51–0.53 ms** | **4.11×–4.13×** |
| `dl_opt` `define-optimized` (9-op gated block, `4M` floats) | 2.75 ms *(2.67 ms)* | **0.39–0.47 ms** | **5.89×–6.78×** |

### Intel Arc 140V (Lunar Lake — XPU / `.spv` SPIR-V)

| Workload | Eager PyTorch XPU | Fused AOT Triton SPIR-V | Speedup |
| :--- | ---: | ---: | ---: |
| `nnlib` `RMSNorm` (`[4096 × 1024]`, auto-dispatched) | 1.60 ms | **0.64 ms** | **2.49×** |
| Streaming `triton-cross-entropy` (`N=512, V=32,000` LLM vocab) | 1.60 ms | **0.66 ms** | **2.41×** |
| `dl_opt` `define-optimized` (9-op gated block, `4M` floats) | 3.74 ms | **0.81 ms** | **4.62×** |

---

## 6. End-to-End Model Training & Inference (MLP, ResNet-18, Transformer, 1.3B GPT vs `torch.compile`)

Full training step (`zero-grad!` + forward + loss + `backward!` + fused `AdamW` `step!`) and inference (`eval!` + `no-grad` forward) benchmarks across complete neural network architectures. For step-by-step optimization tutorials, see the **[Performance & Optimization Guide](optimization_guide.md)**.

### 6.1 NVIDIA H200 SXM (`auto-tune-model` Live-BF16 / Hopper-FP8 vs Python `torch.compile`)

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

---

### 6.2 Intel Core Ultra 7 268V + Intel Arc 140V (`xpu` + OpenVINO)

Measured with [`examples/core/optimization_bench.scm`](../examples/core/optimization_bench.scm) and [`examples/homoiconic-ai/autotune_model_demo.scm`](../examples/homoiconic-ai/autotune_model_demo.scm):

| Architecture | CPU FP32 Train / Infer | Best Intel Arc XPU Train *(Plan)* | Train Speedup | Best Intel Arc / OpenVINO Infer *(Plan)* | Infer Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4-Layer MLP** (`B=256, 512→1024×3→10`) | 28.08 / 6.62 ms | **5.13 ms** *(`xpu-fp32`)* | **5.47×** | **0.46 ms** *(OpenVINO `GPU`)* | **14.34×** |
| **ResNet-18** (`3×64×64, B=32`) | 1,969.0 / 544.95 ms | **107.22 ms** *(`xpu-amp-bf16`)* | **18.36×** | **7.17 ms** *(OpenVINO `GPU`)* | **75.98×** |
| **TransformerBlock** (`D=512, H=8, B=8, T=256`) | 209.54 / 37.67 ms | **23.66 ms** *(`xpu-amp-bf16-triton`)* | **8.86×** | **4.53 ms** *(`xpu-amp-bf16-triton`)* | **8.32×** |
| **Small GPT** (`6L/6H/384D, V=8192, B=4, T=128`) | 203.67 / 105.22 ms | **46.26 ms** *(`11.1k tok/s`, AMP+Triton)* | **4.40×** | **6.16 ms** *(`83.1k tok/s`, AMP+Triton)* | **17.08×** |
| **Custom C++17 Kernel** (`4.19M` floats, `define-native`) | 10.51 ms *(1 thr)* | **3.00 ms** *(OpenMP `parallel-for` 8 thr)* | **3.51×** *(7.83× on 16-thr H200 host)* | — | — |
| **C++17 `PrefetchDataLoader`** (`16,384 × [3,32,32]`, `B=64`) | 39.25 ms *(`workers=0`)* | **17.01 ms** *(`num-workers 4`)* | **2.31×** | — | — |
