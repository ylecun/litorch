# LiTorch Examples

Run any example from the repository root with `./litorch <path>`.

The `examples/` directory mirrors the sections on the [main documentation front page](../README.md):

- [`core/`](core/) — Core language, native C++17 compiler benchmarks, and C/C++ FFI
- [`deep-learning/`](deep-learning/) — `lib/nnlib` neural nets, Vision, EBMs, Diffusion/Flow Matching, Implicit Fixed-Point Dynamics (RBP/DEQ/OptNet), and JEPA world models
- [`homoiconic-ai/`](homoiconic-ai/) — Homoiconic DL compiler (`dl_opt`/`shape_verify`/`ad_compile`), AOT Triton GPU kernels (`triton`), and CWM VM tracing (`trace`)
- [`gui-plotting/`](gui-plotting/) — Qt 6 OOP GUI widgets (`packages/gui`) and Matplotlib-style scientific plotting (`packages/plot`)
- [`vision/`](vision/) — Tensor image processing (`lib/image.scm`) and live camera/FFmpeg video (`lib/video.scm`)
- [`audio/`](audio/) — Audio & speech DSP (`lib/audio.scm`: CQT scalogram, LPC formants, Cepstrum, TD-PSOLA, Phase Vocoder & Qt 6 player)
- [`system/`](system/) — POSIX/Lisp shell (`packages/os`), binary Tensor RPC (`lib/remote.scm`), and `remote_session`

Domain examples live in their respective sibling repositories (install packages via `./lipip install <pkg>`):
- [`ylecun/litorch-math`](https://github.com/ylecun/litorch-math/tree/main/examples) — Applied math (`nummath`), numerical optimization (`optim`), PDEs, probabilistic programming (`prob`), symbolic regression, Nevergrad, graphs, SAT/MaxSAT, combinatorial optimization, FAISS, GOFAI, and Lean 4 Proof World Models
- [`ylecun/litorch-modelzoo`](https://github.com/ylecun/litorch-modelzoo/tree/main/examples) — Open-weights LLMs/MoE/SSMs, vision backbones (DINOv2/v3, CLIP/SigLIP, SAM, V-JEPA 2), VLMs, speech, generative diffusion/DiT, and detection/segmentation
- [`ylecun/litorch-cad`](https://github.com/ylecun/litorch-cad/tree/main/examples) — OpenGL 3.3 Core 3D (`gl3d`), OpenCSG parametric CAD, and CGAL exact B-Rep solid modeling
- [`ylecun/litorch-sim`](https://github.com/ylecun/litorch-sim/tree/main/examples) — MuJoCo robotics, neural control, Reinforcement Learning, raylib 5.5, and sprite-based arcade games (with `examples/assets/`)

---

## Core Language, Compiler & FFI (`examples/core/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`teaser.scm`](core/teaser.scm) | Live 5-second feature showcase (Tensors, `[slice]`, `{infix}`, `define-native`, `define-native-autograd`, MLP, L-BFGS, FAISS, HF) | `./litorch examples/core/teaser.scm` |
| [`valley_2d_demo.scm`](core/valley_2d_demo.scm) | 2D valley autograd gradient descent + 2-panel contour/trajectory & loss plot (`packages/plot`) | `./litorch examples/core/valley_2d_demo.scm` |
| [`bench_fib.scm`](core/bench_fib.scm) | LiTorch VM vs `define-native` C++ compiler benchmark (compare with [`bench_fib.py`](core/bench_fib.py)) | `./litorch examples/core/bench_fib.scm` |
| [`optimization_bench.scm`](core/optimization_bench.scm) | End-to-end architecture benchmarks (MLP, ResNet-18, TransformerBlock, GPT, Triton, `dl_opt`, `ad_compile`, OpenMP, `PrefetchDataLoader`, OpenVINO) | `./litorch examples/core/optimization_bench.scm` |
| [`ffi_demo.scm`](core/ffi_demo.scm) | C FFI (`libm`, `libc` `qsort` callback) + C++ Tensor extension ([`cpp_ext_sample.cpp`](core/cpp_ext_sample.cpp)) | `./litorch examples/core/ffi_demo.scm` |

## Deep Learning (`examples/deep-learning/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`mlp_xor.scm`](deep-learning/mlp_xor.scm) | Minimal 2-layer PyTorch MLP learning XOR | `./litorch examples/deep-learning/mlp_xor.scm` |
| [`oop_nn.scm`](deep-learning/oop_nn.scm) | PyTorch `nn.Module`-style OOP `Sequential` MLP (`(import "nnlib" as 'nn)`) | `./litorch examples/deep-learning/oop_nn.scm` |
| [`lenet_mnist.scm`](deep-learning/lenet_mnist.scm) | Minimalist LeNet-5 CNN on MNIST (terminal loss & error rates) | `./litorch examples/deep-learning/lenet_mnist.scm` |
| [`lenet_mnist_gui.scm`](deep-learning/lenet_mnist_gui.scm) | LeNet-5 on MNIST with interactive Qt 6 hyperparameter dashboard & XPU/OpenVINO support | `./litorch examples/deep-learning/lenet_mnist_gui.scm --run` |
| [`gpt2_text.scm`](deep-learning/gpt2_text.scm) | Mini GPT-2 causal Transformer trained on text | `./litorch examples/deep-learning/gpt2_text.scm` |
| [`ebm_demo.scm`](deep-learning/ebm_demo.scm) | Modular Energy-Based Models (`EBM`, `RegressorEBM`, `JointEmbeddingEBM`, `LatentEBM`) + live energy plot | `./litorch examples/deep-learning/ebm_demo.scm` |
| [`diffusion_demo.scm`](deep-learning/diffusion_demo.scm) | Unified EBM & vector-field generative models (`packages/diffusion`: Scalar EBM + DSM, DAE Tweedie score & walk-jump, DDPM/DDIM + CFG, EDM Heun, OT-CFM Flow Matching + `log-prob`, 1-step Consistency Model) | `./litorch examples/deep-learning/diffusion_demo.scm` |
| [`diffusion_gui_demo.scm`](deep-learning/diffusion_gui_demo.scm) | Interactive Qt 6 Drawing Pad, Live Training & Vector-Field Studio (`packages/diffusion` + `packages/plot` + `packages/gui`: draw custom 2D manifolds or spray/erase samples, pick presets, click **Restart Training** to watch all 6 energy/vector fields evolve live — Scalar EBM $-\nabla E$, DAE Tweedie score, DDPM/EDM score fields, Flow Matching velocity & `log p(x)`, 1-step Consistency jump — plus live time slider) | `./litorch examples/deep-learning/diffusion_gui_demo.scm` |
| [`fixedpoint_demo.scm`](deep-learning/fixedpoint_demo.scm) | Implicit Fixed-Point Dynamics & $O(1)$-memory RBP showcase (`packages/fixedpoint`: exact RBP/Anderson/GMRES/BiCGSTAB vs 80-step BPTT, `AlmeidaPinedaRNN`, `MonotoneDEQ`, non-conservative `AttractorMemory`, Amos Simplex QP `ImplicitOptLayer`, `EnergyFixedPoint` bilevel EBM bridge) | `./litorch examples/deep-learning/fixedpoint_demo.scm` |
| [`fixedpoint_gui_demo.scm`](deep-learning/fixedpoint_gui_demo.scm) | Interactive Qt 6 Fixed-Point Attractor & Basins-of-Attraction Studio (`packages/fixedpoint` + `packages/plot` + `packages/gui`: click to place/remove attractors, pick adjoint solver, restart training & watch non-conservative phase portrait and basins evolve live!) | `./litorch examples/deep-learning/fixedpoint_gui_demo.scm` |
| [`ctp_jepa_demo.scm`](deep-learning/ctp_jepa_demo.scm) | Causal Temporal JEPA (`CTPJEPA`) & Action-Conditioned MPC world-model planning | `./litorch examples/deep-learning/ctp_jepa_demo.scm` |
| [`jepa_world_model_demo.scm`](deep-learning/jepa_world_model_demo.scm) | JEPA Hierarchy & Slow-SVReg visual showcase (`packages/jepa`: collapse vs SVReg/Slow-SVReg, latent maps & planning) | `./litorch examples/deep-learning/jepa_world_model_demo.scm` |
| [`ego_exo_world_model_demo.scm`](deep-learning/ego_exo_world_model_demo.scm) | Ego/Exo Factorized World Model training, held-out rollout, zero-shot ego gain shift adaptation & pushing benchmark (`EgoExoStatePredictor`) | `./litorch examples/deep-learning/ego_exo_world_model_demo.scm` |
| [`sparse_ae_mnist.scm`](deep-learning/sparse_ae_mnist.scm) | ConvNet / MLP Sparse Auto-Encoder on MNIST with `SparseStdRegularizer` (L1 + per-component std hinge, arXiv:2601.05230), linear probe & 4-panel visual | `./litorch examples/deep-learning/sparse_ae_mnist.scm` |
| [`drsae_imagenet.scm`](deep-learning/drsae_imagenet.scm) | Convolutional Discriminative Recurrent Sparse Auto-Encoder (`ConvDrSAE`, Rolfe & LeCun arXiv:1301.3775) + `SparseStdRegularizer` on ImageNet-1k with RGB filter-bank & reconstruction plots | `./litorch examples/deep-learning/drsae_imagenet.scm --smoke-test` |
| [`associative_memory_demo.scm`](deep-learning/associative_memory_demo.scm) | Differentiable Key-Value Associative Memory (configurable similarity/normalization + 50k FAISS top-m) | `./litorch examples/deep-learning/associative_memory_demo.scm` |
| [`imagenet_train.scm`](deep-learning/imagenet_train.scm) | ImageNet-1k streaming Parquet trainer/evaluator (`ResNet18/50`, `ConvNeXtTiny`, `ViTTiny`, `MobileNetV2`, `VGG11`) on XPU/CPU | `./litorch examples/deep-learning/imagenet_train.scm --smoke-test` |
| [`imagenet_retrieval_demo.scm`](deep-learning/imagenet_retrieval_demo.scm) | ImageNet-1k FAISS visual search + Differentiable `AssociativeMemory` metric learning + contact sheet PNG | `./litorch examples/deep-learning/imagenet_retrieval_demo.scm` |
| [`camera_convnext_demo.scm`](deep-learning/camera_convnext_demo.scm) | Real-time V4L2/AVFoundation camera or FFmpeg video classifier with pre-trained Hugging Face `ConvNeXt-Tiny` on XPU/MPS/CPU + live Top-5 bars | `./litorch examples/deep-learning/camera_convnext_demo.scm /dev/video1 --format MJPG --width 1280 --height 720` |

## Homoiconic DL Compiler & Execution Tracing (`examples/homoiconic-ai/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`homoiconic_dl_compiler_demo.scm`](homoiconic-ai/homoiconic_dl_compiler_demo.scm) | Homoiconic DL Compiler Suite (`packages/dl_opt`, `shape_verify`, `ad_compile`): algebraic graph optimizer + C++17 fusion, Z3 static shape proofs, and zero-tape OpenMP AD | `./litorch examples/homoiconic-ai/homoiconic_dl_compiler_demo.scm` |
| [`autotune_model_demo.scm`](homoiconic-ai/autotune_model_demo.scm) | Hardware-aware model auto-tuner (`auto-tune-model` in `packages/dl_opt`): automatically selects & caches optimal training/inference plans across CPU, GPU, AMP, Triton & OpenVINO for MLP, ConvNet & GPT | `./litorch examples/homoiconic-ai/autotune_model_demo.scm` |
| [`triton_gpu_demo.scm`](homoiconic-ai/triton_gpu_demo.scm) | Zero-Python AOT Triton GPU Kernels (`packages/triton`): homoiconic S-expr DSL RMSNorm, `define-triton-fused` auto forward+backward Metal/SPIR-V/CUBIN fusion & live GPU benchmark | `./litorch examples/homoiconic-ai/triton_gpu_demo.scm` |
| [`xla_shardy_demo.scm`](homoiconic-ai/xla_shardy_demo.scm) | StableHLO / XLA / Shardy via PJRT (`packages/xla`): whole-program `define-xla-grad` MLP training, live 4-device Shardy 2×2 Megatron SPMD & PyTorch `xla-autograd` interop | `./litorch examples/homoiconic-ai/xla_shardy_demo.scm` |
| [`xla_gpu_bench.scm`](homoiconic-ai/xla_gpu_bench.scm) | Cross-platform GPU benchmark comparing PyTorch Eager, LiTorch AOT Triton (+ CUDA Graphs), and OpenXLA / PJRT (+ 4-GPU Shardy SPMD) on NVIDIA CUDA and Apple Silicon MPS | `./litorch examples/homoiconic-ai/xla_gpu_bench.scm` |
| [`cwm_trace_demo.scm`](homoiconic-ai/cwm_trace_demo.scm) | C++ VM execution tracer (`packages/trace`) generating `(state_t, instruction, state_t1, delta)` JSONL Code World Model trajectories | `./litorch examples/homoiconic-ai/cwm_trace_demo.scm` |

## IDE, GUI & Plotting (`examples/gui-plotting/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`qt_widgets_demo.scm`](gui-plotting/qt_widgets_demo.scm) | Qt 6 widgets, timed drawings, sliders, text boxes & callbacks showcase (`packages/gui`) | `./litorch examples/gui-plotting/qt_widgets_demo.scm` |
| [`gui_tensor_demo.scm`](gui-plotting/gui_tensor_demo.scm) | Live animated PyTorch Tensor visualizer in Qt 6 (`packages/gui`) | `./litorch examples/gui-plotting/gui_tensor_demo.scm` |
| [`plot_gallery_demo.scm`](gui-plotting/plot_gallery_demo.scm) | Matplotlib-style 2×3 multi-panel scientific gallery + dark-theme DL training figure (`packages/plot`, PNG/SVG export) | `./litorch examples/gui-plotting/plot_gallery_demo.scm` |
| [`plot_interactive_demo.scm`](gui-plotting/plot_interactive_demo.scm) | Interactive Qt 6 Plot Studio (`packages/plot`: live theme/colormap/zoom/3D camera inspector & custom `(plt.interact ...)` controls) | `./litorch examples/gui-plotting/plot_interactive_demo.scm` |

## Vision & Video (`examples/vision/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`image_demo.scm`](vision/image_demo.scm) | Tensor image processing studio (`lib/image.scm`: filters, Canny, Harris, morphology, FFT, SSIM, Qt 6) | `./litorch examples/vision/image_demo.scm` |
| [`video_camera_demo.scm`](vision/video_camera_demo.scm) | Live V4L2/AVFoundation Camera & FFmpeg PyTorch Vision Studio (`lib/video.scm`: Sobel edges, motion detector, thermal map & MP4 recording) | `./litorch examples/vision/video_camera_demo.scm` |

## Audio & Speech DSP (`examples/audio/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`audio_demo.scm`](audio/audio_demo.scm) | Audio & speech DSP studio (`lib/audio.scm`: Time-Domain CQT scalogram, LPC formants, Cepstrum, TD-PSOLA & Phase Vocoder pitch shifting, Schroeder reverb, WAV export & Qt 6 player) | `./litorch examples/audio/audio_demo.scm` |
| [`audio_capture_gui_demo.scm`](audio/audio_capture_gui_demo.scm) | Interactive Qt 6 Live Audio Capture, Spectrogram, DSP & Playback Studio (`lib/audio.scm` + `packages/gui` + `packages/os`: live mic recording, VU meter, oscilloscope, STFT spectrogram, non-blocking playhead, Pitch/Speed/LPF/Reverb FX & WAV I/O) | `./litorch examples/audio/audio_capture_gui_demo.scm` |

## System & Distributed Computing (`examples/system/`)

| File | Description | Command |
| :--- | :--- | :--- |
| [`os_shell_demo.scm`](system/os_shell_demo.scm) | System, POSIX & Lisp shell utilities showcase (`packages/os`) | `./litorch examples/system/os_shell_demo.scm` |
| [`remote_demo.scm`](system/remote_demo.scm) | `RemoteLiTorch` binary Tensor RPC & 4-worker data-parallel gradients (`lib/remote.scm`) | `./litorch examples/system/remote_demo.scm` |
| [`remote_session_demo.scm`](system/remote_session_demo.scm) | Remote GPU training + live local Qt 6 monitor (`packages/remote_session`: local worker, SSH, Slurm, or TCP) | `./litorch examples/system/remote_session_demo.scm` |

## Sibling-Repository Examples

Additional domain examples live in the official sibling repositories (install their packages with `./lipip install <pkg>`):

- **[`ylecun/litorch-math/examples`](https://github.com/ylecun/litorch-math/tree/main/examples)** — `nummath_demo.scm`, `optim_demo.scm`, `optim_gui_demo.scm`, `pde_demo.scm`, `pde_gui_demo.scm`, `prob_demo.scm`, `symreg_demo.scm`, `nevergrad_demo.scm`, `graph_demo.scm`, `sat_demo.scm`, `combopt_demo.scm`, `faiss_demo.scm`, `gofai_demo.scm`, `proof_world_model_demo.scm`
- **[`ylecun/litorch-modelzoo/examples`](https://github.com/ylecun/litorch-modelzoo/tree/main/examples)** — `modelzoo_tour.scm`, `llm_zoo_demo.scm`, `llm_generate_demo.scm`, `llm_chatbot_demo.scm`, `vision_zoo_demo.scm`, `vlm_zoo_demo.scm`, `speech_zoo_demo.scm`, `genmodels_zoo_demo.scm`, `detection_zoo_demo.scm`
- **[`ylecun/litorch-cad/examples`](https://github.com/ylecun/litorch-cad/tree/main/examples)** — `gl3d_demo.scm`, `opencsg_demo.scm`, `cgal_demo.scm`
- **[`ylecun/litorch-sim/examples`](https://github.com/ylecun/litorch-sim/tree/main/examples)** — `mujoco_demo.scm`, `truck_backer_upper.scm`, `raylib_demo.scm`, `rl_demo.scm`, `rl_gui_demo.scm`, `lunar_lander.scm`, `air_taxi.scm`, `spacewar.scm`
