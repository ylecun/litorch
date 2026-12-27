# Homoiconic Deep Learning Compiler Suite

Because LiTorch is **homoiconic** (`code == AST data`), has built-in algebraic pattern matching (`lib/match.scm`), an embedded Microsoft Z3 SMT solver (`packages/z3`), and a live C++17 JIT compiler (`define-native` / `define-native-autograd`), deep learning compiler passes that require thousands of lines of C++/Python bytecode tracing in PyTorch fit cleanly into three composable LiTorch libraries:

1. **[`packages/dl_opt`](../packages/dl_opt/init.scm)** — Algebraic & Numerical Stability Rewrites, Optimal Matrix-Chain DP, CSE, Automatic C++17 Autograd Kernel Fusion (`define-optimized`), and Conv2d+BatchNorm2d Inference Folding.
2. **[`packages/shape_verify`](../packages/shape_verify/init.scm)** — Static Z3 Symbolic Tensor Shape Verification, Counterexample Synthesis, and Backwards Input Shape Solving.
3. **[`packages/ad_compile`](../packages/ad_compile/init.scm)** — Source-to-Source Reverse-Mode (VJP) & Forward-Mode (JVP) Automatic Differentiation compiled to Zero-Tape OpenMP C++17 Native Kernels.

Run the live end-to-end showcase:
```bash
./litorch examples/homoiconic-ai/homoiconic_dl_compiler_demo.scm
```

For the broader architectural picture — with runnable examples of differentiable program synthesis, CEGIS verification-in-the-loop with Z3, self-modifying computation graphs, and hybrid symbolic–numeric AD — see **[Why Homoiconicity + Autograd? Superpowers Unlocked](homoiconicity_autograd.md)**. For end-to-end training & inference recipes combining `dl_opt`, `shape_verify`, and `ad_compile` with Triton, AMP, OpenMP, and OpenVINO, see the **[Performance & Optimization Guide](optimization_guide.md)**.

---

## 1. Graph Optimizer & Automatic C++17 Kernel Fuser (`packages/dl_opt`)

```scheme
(import "nnlib")
(import "dl_opt")
```

### Algebraic & Numerical Stability Rewrites (`dl-rewrite`)
Applies fixed-point pattern rewrites via `lib/match.scm`:
- `(log (tensor-sum (exp x) [d]))` → `(tensor-logsumexp x [d])`
- `(log (nn-softmax x d))` → `(nn-log-softmax x d)`
- `(log (+ 1.0 (exp x)))` → `(nn-softplus x)`
- `(* x (nn-sigmoid x))` → `(nn-silu x)`
- Redundant `(nn-relu (nn-relu x))`, double transposes `((x 't) 't)` / `(tensor-transpose (tensor-transpose x a b) a b)`, double negation `(- (- x))`, and `0`/`1` identities.

### Optimal Matrix-Chain Parenthesization (`dl-opt-matmul`)
Uses dynamic programming over known matrix shapes to minimize exact `2*M*K*N` FLOPs:
```scheme
(define sh (make-dict))
(dict-set! sh 'A '(128 64))
(dict-set! sh 'B '(64 4))
(dict-set! sh 'C '(4 64))

(dl-opt-matmul '(tensor-matmul A (tensor-matmul B C)) sh)
;; => (tensor-matmul (tensor-matmul A B) C)   ; 1,081,344 -> 131,072 FLOPs (8.25x faster!)
```

### Common Subexpression Elimination (`dl-cse`)
Hoists repeated pure tensor subexpressions into shared `let*` bindings so expensive ops run only once.

### Automatic Elementwise Subgraph Fusion (`dl-fuse-kernels`, `define-optimized`)
Detects maximal multi-op elementwise subgraphs (depth ≥ 2) and JIT-compiles each into a single fused C++17 `define-native-autograd` kernel (with exact analytical forward + backward!) or OpenMP `define-native` kernel — eliminating intermediate tensor allocations:
```scheme
(define-optimized (fused-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 y)))

;; Supports full PyTorch autograd (forward + exact backward in 1 fused C++17 pass)!
(define out (fused-gate gx gy))
((tensor-sum (* out out)) 'backward!)
```

### Inference Module Folding (`fold-conv-bn`, `optimize-sequential`)
Algebraically folds eval-mode `(Conv2d, BatchNorm2d)` pairs into a single equivalent `Conv2d` and strips `Identity` / eval-mode `Dropout` layers:
```scheme
(model 'eval!)
(define fast-model (optimize-sequential model))
```

### Hardware-Aware Model Auto-Tuning (`auto-tune-model`, `packages/dl_opt/autotune.scm`)
Automatically probes available hardware (`CPU`, `XPU`/`CUDA`/`MPS`, AOT `triton`, and `openvino` `NPU`/`GPU`/`CPU`), benchmarks safe training & inference plans with numerical accuracy verification against an FP32 reference, caches the winning plans in `build/autotune_cache/`, and returns drop-in callable `AutoTunedTrain` and `AutoTunedInfer` wrappers:

```scheme
(import "nnlib")
(import "dl_opt")

(define tuned (auto-tune-model model sample-x 'mode 'both))
(define tm  (tuned 'train-model))
(define im  (tuned 'infer-model))
(define opt (tm 'make-optimizer 'type 'adamw 'lr 1e-3))
(tm 'step! opt x y (lambda (out tgt) (nn-cross-entropy out tgt)))
(im 'sync-weights! (tm 'model))
(define logits (im x))
```

Key helpers: `(autotune-hw-info)`, `(autotune-clear-cache!)`, `(fold-model-for-inference model)`.
Run the demo & test suite:
```bash
./litorch examples/homoiconic-ai/autotune_model_demo.scm
./litorch tests/test_autotune.scm
```
See [docs/optimization_guide.md](optimization_guide.md#2-automatic-hardware-model-auto-tuning-auto-tune-model) for full benchmark tables and hardware playbooks.

---

## 2. Static Z3 Symbolic Shape Verification & Shape Solving (`packages/shape_verify`)

Powered by Microsoft Z3 (`packages/z3`, install via `bash scripts/setup_z3.sh` if not already present). Verifies tensor shapes **before allocating a single tensor**.

```scheme
(import "nnlib")
(import "shape_verify")
```

### Universal Shape Verification for `nnlib` Models (`verify-model-shapes`)
Supports `Sequential`, `Residual`, `Linear`, `Conv1d`/`Conv2d`/`ConvTranspose2d`, `MaxPool1d`/`MaxPool2d`/`AvgPool1d`/`AvgPool2d`/`AdaptiveAvgPool2d`, `BatchNorm1d`/`BatchNorm2d`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `Flatten`, `Embedding`, `Dropout`, `Identity`, and all standard activations.

```scheme
;; Prove CNN is shape-safe for ALL B > 0 and ALL H, W >= 4:
(verify-model-shapes good-cnn '(B 3 H W) '((>= H 4) (>= W 4)))
;; => #dict((status . verified) (output-shape . (B 10)) (checks . 7) ...)

;; Without H >= 2, Z3 catches the bug at MaxPool2d and synthesizes a concrete counterexample!
(verify-model-shapes good-cnn '(B 3 H W))
;; => #dict((status . error) (layer-index . 3) (layer-type . MaxPool2d)
;;          (counterexample . #dict((H . 1) ...)) ...)
```

### Backwards Input Shape Synthesis (`solve-valid-input-shape`)
Runs Z3 **backwards** through nonlinear `Conv2d` / `MaxPool2d` integer division + `Flatten` product + `Linear` equations to synthesize valid input dimensions:
```scheme
;; LeNet: Conv(3->8, k=3) -> Pool(2) -> Conv(8->16, k=3) -> Pool(2) -> Flatten -> Linear(256, 10)
(solve-valid-input-shape lenet '(B 3 H W) '((= B 4) (= H W) (<= H 64)))
;; => #dict((status . sat) (input-shape . (4 3 22 22)) (output-shape . (4 10)) ...)
```

### Raw Tensor AST Verification (`verify-expr-shapes`)
Proves shape safety of raw LiTorch S-expressions (`tensor-matmul`/`@`, broadcasting `+`/`-`/`*`/`/`, `nn-linear`, `tensor-transpose`, `(x 't)`, `tensor-cat`, `tensor-sum`/`tensor-mean`, `let`/`let*`):
```scheme
(verify-expr-shapes
  '(tensor-matmul (nn-softmax (tensor-matmul Q (tensor-transpose K -2 -1)) -1) V)
  '((Q . (B H T D)) (K . (B H S D)) (V . (B H S Dv))))
;; => #dict((status . verified) (output-shape . (B H T Dv)) (checks . 6))
```

---

## 3. Source-to-Source AD → Zero-Tape C++17 Compiler (`packages/ad_compile`)

True compile-time **Source-to-Source Automatic Differentiation** (like Enzyme / Tapenade / Zygote):
1. Lowers nested expressions (`let`, `let*`, `if` branching, arithmetic, transcendentals, `sigmoid`, `softplus`, `silu`, `relu`, `abs`, `max`, `min`) to **A-Normal Form (ANF)** SSA triples in **O(N) size** (zero expression swell on shared intermediates!).
2. Emits either **inspectable Scheme ASTs** (`ad-vjp-ast`, `ad-jvp-ast`) or **zero-tape, register-only C++17 `-O3 -march=native` kernels**:

```scheme
(import "ad_compile")

;; 1. Scalar Zero-Tape C++17 Reverse-Mode VJP -> returns float64 tensor [val, df/dx, df/dy]
(define-native-vjp (rosen-vg (x double) (y double))
  (let* ((a (- 1.0 x))
         (b (- y (* x x))))
    (+ (* a a) (* 100.0 (* b b)))))
(rosen-vg 1.2 1.5)   ;; => tensor([0.4, -28.4, 12.0])

;; 2. OpenMP Batched Zero-Tape C++17 VJP -> [N, D] tensor -> [N, D+1] tensor in parallel!
(define-native-vjp-batch (rosen-batch-vg (x double) (y double))
  (let* ((a (- 1.0 x))
         (b (- y (* x x))))
    (+ (* a a) (* 100.0 (* b b)))))
(rosen-batch-vg (tensor-randn '(100000 2)))  ;; 100k exact VJPs in ~1 ms!

;; 3. Scalar Zero-Tape C++17 Forward-Mode JVP -> takes (x y dx dy) -> [val, dval]
(define-native-jvp (rosen-jvp (x double) (y double))
  (let* ((a (- 1.0 x))
         (b (- y (* x x))))
    (+ (* a a) (* 100.0 (* b b)))))
(rosen-jvp 1.2 1.5 1.0 0.0)  ;; => tensor([0.4, -28.4])

;; 4. Control flow (`if`) is differentiated cleanly in both VJP and JVP!
(define-native-vjp (huber-vg (pred double) (target double))
  (let* ((r (- pred target)))
    (if (> r 1.0) (- r 0.5)
        (if (< r -1.0) (- (- r) 0.5) (* 0.5 (* r r))))))
```

---

## 4. Multi-Backend GPU Fused Kernel Codegen (CUDA, Metal/MPS, Intel XPU/SYCL)

`packages/sym`, `packages/dl_opt`, and `packages/ad_compile` compile fused kernels directly to native GPU machine code on **NVIDIA CUDA (`nvcc`)**, **Apple Silicon Metal/MPS (`clang++ -ObjC++ -framework Metal`)**, and **Intel Arc XPU (`icpx -fsycl`)** — while keeping a clean CPU OpenMP + on-device LibTorch fallback when no GPU toolchain is present:

- **Two-file ABI separation**: Pure GPU kernel code (`.cu`, `.mm`/MSL, or SYCL `.cpp`) compiles cleanly without `<torch/torch.h>` template bloat and links as a cached `.o` into the host LibTorch `.so` wrapper.
- **Zero-copy strided broadcasting & mixed precision**: Up to 8D broadcasts pass a small `LtBroadcastDesc` struct by value (zero extra allocations or `.contiguous()` copies), computing in FP32 for `float32`/`float16`/`bfloat16` and FP64 for `float64` on PyTorch's active stream (`getCurrentCUDAStream` / `getCurrentMPSStream` / `getCurrentXPUStream`).
- **Single-launch fused analytical backward**: `sym->native-autograd` and `define-optimized` emit a single fused GPU backward kernel computing all required input gradients simultaneously.
- **Zero-tape GPU batched VJP**: `define-native-vjp-batch` runs reverse-mode AD (including `let*` SSA and `if` branches) entirely in GPU registers without copying tensors back to CPU.

```scheme
(gpu-codegen-backends)          ;; => '(cuda) / '(mps) / '(xpu) / '()
(gpu-codegen-active-backend)    ;; controlled by *gpu-codegen* ('auto | 'cuda | 'mps | 'xpu | 'off)

;; Inspect generated GPU kernel source on ANY machine (even CPU-only!):
(import "sym")
(display (sym->cuda-source  'my-swish '(* x (sigmoid (+ x y))) '(x y)))
(display (sym->metal-source 'my-swish '(* x (sigmoid (+ x y))) '(x y)))
(display (sym->sycl-source  'my-swish '(* x (sigmoid (+ x y))) '(x y)))

(import "dl_opt")
(dl-gpu-source '(+ (* 2.0 (nn-sigmoid (+ x y))) (tanh x)) 'cuda)

(import "ad_compile")
(display (ad-vjp-batch->cuda-source 'rosen '(x y)
           '(let* ((a (- 1.0 x)) (b (- y (* x x)))) (+ (* a a) (* 100.0 (* b b))))))

;; After compiling with an active GPU backend, inspect the compiled GPU code directly:
(gpu-source my-fused-fn)
```

---

## Automated Tests

```bash
./litorch tests/test_dl_opt.scm         # rewrites, DP matmul, CSE, fused C++17/GPU autograd, Conv+BN folding
./litorch tests/test_shape_verify.scm   # Z3 CNN/Residual/Attention proofs, counterexamples, LeNet shape solver
./litorch tests/test_ad_compile.scm     # Scheme VJP AST, C++17 VJP/JVP vs PyTorch float64, `if` Huber, OpenMP/GPU batch
./litorch tests/test_gpu_codegen.scm    # CUDA/Metal/SYCL codegen + g++ stub compilation & numerical verification vs PyTorch
```

<!-- doc-nav -->
---

← Previous: [Remote Interpreters & RPC](remote.md) · [Documentation Index](README.md) · Next: [Symbolic Codegen & Z3 SMT](advanced_libraries.md) →
