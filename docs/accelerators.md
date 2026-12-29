# Hardware Acceleration Guide (CPU, Intel Arc XPU, NVIDIA CUDA, Apple MPS & OpenVINO NPU)

LiTorch is designed so that **regular CPU users** get a clean, zero-extra-dependency build by default (`make`), while users on **Intel Core Ultra** systems, **NVIDIA CUDA** machines, or **Apple Silicon Macs** can train natively on GPU (`xpu`, `cuda`, `mps`) and optionally accelerate inference on **Intel OpenVINO NPU/GPU/CPU**.

> Looking for step-by-step training & inference optimization tutorials, architecture benchmarks (MLP, ResNet-18, Transformer, GPT), and hardware playbooks for **Intel, Apple Silicon, NVIDIA, and AMD**? See the **[Performance & Optimization Guide](optimization_guide.md)**.

---

## 1. Inspecting Hardware & Backend Capabilities

From the LiTorch REPL or CLI:

```scheme
(torch-version)           ; e.g. "2.7.1"
(torch-devices)           ; e.g. (cpu), (cpu xpu), (cpu cuda), or (cpu mps)
(torch-default-device)    ; 'cuda -> 'xpu -> 'mps -> 'cpu
(torch-xpu-available?)    ; #t if Intel Arc XPU is compiled in and driver detects GPU
(torch-xpu-device-count)  ; integer count of detected XPU devices
(torch-cuda-available?)   ; #t if NVIDIA CUDA is available
(torch-mps-available?)    ; #t if Apple Silicon Metal (MPS) GPU is available on macOS
(torch-mkldnn-available?) ; #t if Intel oneDNN (MKL-DNN) CPU JIT kernels are active
(torch-openmp-available?) ; #t if OpenMP multithreading is enabled
(torch-num-threads)       ; active CPU thread count
(display (torch-config))  ; full libtorch build, MKL, oneDNN, AVX2/XPU/CUDA/MPS config
```

To inspect **live oneDNN CPU ISA dispatch** (confirming AVX2 / Intel DL Boost / AVX-VNNI kernels at runtime):
```bash
ONEDNN_VERBOSE=1 ./litorch -e "(nn-conv2d (tensor-randn '(64 1 28 28)) (tensor-randn '(6 1 5 5)))"
```

---

## 2. Switchable Build Options (`Makefile`)

All acceleration features are **completely optional and switchable**:

| Build Command | Behavior |
|---|---|
| `make -j$(nproc)` | Default portable build; links `libtorch_xpu.so` automatically only if present in `TORCH_PREFIX/lib` (`USE_XPU=auto`) |
| `make -j$(nproc) USE_XPU=0` | Force pure **CPU-only** build (ideal for regular CPUs) |
| `make -j$(nproc) USE_XPU=1` | Build with **Intel Arc GPU (XPU / SYCL)** support (auto-selects `.opt/torch-xpu` if installed) |
| `make -j$(nproc) NATIVE_ARCH=1` | Add `-march=native` when compiling the `litorch` binary itself (`define-native` always uses `-march=native`) |
| `make openvino` | Build the optional **OpenVINO** inference extension (`build/liblitorch_ov.so`) |
| `make USE_XPU=1 triton` / `make USE_CUDA=1 triton` *(auto-built by `make` on macOS)* | Build the **Zero-Python AOT Triton GPU** launcher extension (`build/liblitorch_triton.so`: Apple Silicon Metal/MPS, Intel XPU SPIR-V & CUDA, see [docs/triton.md](triton.md)) |
| `make pjrt` | Build the optional **StableHLO / XLA / Shardy PJRT** extension (`build/liblitorch_pjrt.so`) for CPU, NVIDIA CUDA, **Google TPU**, ROCm & MPS (see [docs/xla.md](xla.md)) |

A convenience helper script is provided in [scripts/setup_intel_accel.sh](../scripts/setup_intel_accel.sh):
```bash
./scripts/setup_intel_accel.sh --openvino      # Install optional OpenVINO C++ SDK into .opt/openvino & build liblitorch_ov.so
./scripts/setup_intel_accel.sh --xpu           # Install optional PyTorch 2.7.1+xpu into .opt/torch-xpu & build with USE_XPU=1
./scripts/setup_intel_accel.sh --all           # Install & build both
./scripts/setup_intel_accel.sh --cpu-only      # Switch back to CPU-only build
./scripts/setup_intel_accel.sh --drivers-info  # Check /dev/dri, /dev/accel, and Level Zero ICD status
```

---

## 3. Intel Arc GPU Training (`xpu`)

When built with `USE_XPU=1` (against an XPU-enabled `libtorch`) and the Intel Level Zero GPU driver is installed on Linux:

### Linux Userspace GPU Driver (Ubuntu)
```bash
sudo apt update
sudo apt install -y libze-intel-gpu1 intel-opencl-icd
```
*(Ensure your user has access to `/dev/dri/renderD128` via ACL or the `render` group.)*

### Using `'xpu` in LiTorch
```scheme
(define dev (torch-default-device)) ; 'xpu when Arc GPU is active, else 'cpu
(define a (tensor-randn '(512 512) 'device dev))
(define b (tensor-randn '(512 512) 'device dev))
(define c (a 'matmul b))
(torch-xpu-synchronize!)            ; wait for async XPU stream before timing
(define c-cpu (c 'to 'cpu))
```

In [examples/deep-learning/lenet_mnist.scm](../examples/deep-learning/lenet_mnist.scm), the **Train Dev** dropdown automatically includes `xpu (Intel Arc GPU)` whenever `(torch-xpu-available?)` is `#t` and lets you move LeNet-5 between `cpu` and `xpu` live!

---

## 4. OpenVINO Inference Extension (Intel NPU / Arc GPU / CPU)

Because PyTorch/`libtorch` does not natively execute autograd on Intel NPUs, LiTorch provides an optional C++17 **OpenVINO** extension ([src/openvino_ext.cpp](../src/openvino_ext.cpp), [lib/openvino.scm](../lib/openvino.scm)) that compiles and runs models directly on **Intel NPU (`/dev/accel/accel0`)**, **Intel Arc GPU**, or **CPU** — either from `.onnx`/`.xml` files or **built directly from live LiTorch PyTorch weights**.

### Linux Userspace NPU Driver (Intel Core Ultra / Lunar Lake / Meteor Lake)
1. Ensure `/dev/accel/accel0` exists (Linux kernel `intel_vpu` driver) and is accessible by your user.
2. Install Intel's `linux-npu-driver` `.deb` packages (`intel-driver-compiler-npu`, `intel-fw-npu`, `intel-level-zero-npu`) from https://github.com/intel/linux-npu-driver/releases.

### Scheme API (`(load "lib/openvino.scm")`)

Loading `lib/openvino.scm` is safe on all machines: if `build/liblitorch_ov.so` was not built, `(openvino-available?)` simply returns `#f`.

- **Device Discovery**:
  - `(openvino-available?)` — `#t` if `build/liblitorch_ov.so` is loaded
  - `(ov-version)` — OpenVINO runtime version string
  - `(ov-devices)` — list of detected devices, e.g. `'("CPU" "GPU" "NPU")`
  - `(ov-device-available? "NPU")` — `#t` / `#f`
  - `(ov-device-name "NPU")` — human-readable name (e.g. `"Intel(R) AI Boost"`)
  - `(ov-best-device)` — selects `"NPU"` → `"GPU"` → `"CPU"`
  - `(ov-info)` — prints version and all detected OpenVINO devices
- **Model Compilation & Inference**:
  - `(ov-read-model "model.onnx")` / `(ov-read-model "model.xml")`
  - `(ov-save-model model "out.xml" [compress-fp16?])` — exports OpenVINO IR (`.xml` + `.bin`, defaults to lossless FP32)
  - `(ov-compile-model model-or-path [device] [config-dict])`
  - `(ov-infer compiled input-tensor-or-list)` — accepts & returns LiTorch PyTorch `Tensor`s
  - `(OVModel model-or-path [device] [config-dict])` — callable OOP wrapper: `(define m (OVModel mod "NPU"))`, `(m input-tensor)`
- **Direct Graph Builder from PyTorch Weights** (zero Python / zero ONNX export required):
  - `(ov-param shape [dtype] [name])` — note: Intel NPU requires static shapes (e.g. `'(1 1 28 28)`)
  - `(ov-conv2d x weight [bias] [stride] [padding])`
  - `(ov-linear x weight [bias])`
  - `(ov-max-pool2d x kernel [stride] [padding])`, `(ov-avg-pool2d x kernel [stride] [padding])`
  - `(ov-relu x)`, `(ov-tanh x)`, `(ov-gelu x)`, `(ov-sigmoid x)`, `(ov-softmax x [axis])`
  - `(ov-flatten x [start-dim])`, `(ov-add a b)`, `(ov-mul a b)`
  - `(ov-build-model inputs outputs [name])`

### Example: Exporting Trained LeNet-5 Directly to OpenVINO NPU
```scheme
(load "lib/openvino.scm")
(ov-info)

;; Export a trained LeNet5 instance (from examples/deep-learning/lenet_mnist.scm) directly to NPU/GPU/CPU:
(define ov-graph (net 'export-openvino 1))
(define npu-net  (OVModel ov-graph (ov-best-device)))
(define logits   (npu-net (tensor-randn '(1 1 28 28))))
```

---

## 5. Apple Silicon GPU (`mps`) on macOS

On Apple Silicon Macs (M1 / M2 / M3 / M4 / M5), LiTorch compiles natively with Apple Clang against Homebrew dependencies and PyTorch's Metal Performance Shaders (**MPS**) backend—no extra build flags are needed:

```bash
# Automated Homebrew + PyTorch + LiTorch build:
bash scripts/setup_macos.sh
```

### Using `'mps` in LiTorch
```scheme
(os-platform)              ; => 'macos
(torch-mps-available?)     ; => #t on Apple Silicon macOS
(torch-devices)            ; => (cpu mps)
(torch-default-device)     ; => 'mps

(define a (tensor-randn '(1024 1024) 'device 'mps))
(define b (tensor-randn '(1024 1024) 'device 'mps))
(define c (a 'matmul b))
(torch-mps-synchronize!)   ; wait for Metal command buffer before benchmarking
(define c-cpu (c 'to 'cpu))
```

### Native Triton GPU Kernels on Apple Silicon (`packages/triton`)

Although upstream Python Triton does not support Apple Silicon, LiTorch's [`packages/triton`](triton.md) (`build/liblitorch_triton.so`, built automatically by `make` on macOS) compiles homoiconic Triton S-expression kernels (`define-triton`), fused elementwise autograd ops (`define-triton-fused`, `triton-map`, `triton-fuse`), `dl_opt` `define-optimized`, and all built-in ops (`triton-rmsnorm`, `triton-layernorm`, `triton-softmax`, `triton-swiglu`, `triton-cross-entropy`) **directly in pure LiTorch Scheme to Apple Metal Shading Language (`.metal`)** with **zero Python required**, launching them onto PyTorch's active `MPSStream` (4×–6× faster than eager PyTorch MPS on Apple M5; `nn.RMSNorm` and `nn.SwiGLUMLP` dispatch to it automatically on `'mps`).

> **Tip:** Prefer `float32` (or `float16`/`bfloat16` via `with-autocast`) on Apple MPS; Metal does not support `float64` tensors. All `lib/nnlib` modules (`(net 'to! 'mps)`) and `(torch-default-device)` automatically select `'mps` on Apple Silicon Macs.

<!-- doc-nav -->
---

← Previous: [nnlib Deep Learning](nnlib.md) · [Documentation Index](README.md) · Next: [Tensor Image Processing](image.md) →
