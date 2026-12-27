# Why Homoiconicity + Autograd? Superpowers Unlocked

In mainstream Python/PyTorch workflows, there is a fundamental **impedance mismatch between code and computation graphs**: PyTorch has to rely on bytecode interception (TorchDynamo), proxy tracing (`torch.fx`), and separate C++ IRs just to recover a graph of a model — and still hits graph breaks on control flow, data-dependent branches, or custom ops.

In **LiTorch**, **the program itself is already an inspectable, rewritable AST (S-expression)** sitting in the same runtime as:
- full **PyTorch (`libtorch`) autograd** (CPU, Intel Arc XPU, NVIDIA CUDA, Apple Silicon MPS),
- an embedded **Microsoft Z3 SMT solver** (`packages/z3`) and **Lean 4 proof server** (`packages/lean`),
- a live **C++17 JIT compiler** (`define-native` & `define-native-autograd`) and **zero-Python AOT Triton GPU compiler** (`packages/triton`), and
- a **zero-overhead C++ VM execution tracer** (`packages/trace`).

Having **homoiconicity** (full mastery over *discrete structure*: syntax, proofs, compilers, program search) and **autograd** (full mastery over *continuous parameters*: gradients, learning, control) operate natively on the **exact same representation** unlocks capabilities that are awkward or brittle in conventional ML frameworks.

> Every example on this page is runnable directly with `./litorch`.

---

## 1. The Model *Is* the Compiler IR (No Tracer Required)

Because a neural network expression is already a plain Lisp list, compiler passes do not need bytecode hooks or proxy tensors — they are ordinary recursive list transformations.

### Example: A 6-Line Architecture Rewriter + Built-In Graph Fusion

Swap every `nn-relu` in any computation graph to `nn-gelu` (or apply the same pattern for automatic LoRA injection, quantization, or activation checkpointing) and differentiate the result immediately:

```scheme
(define (rewrite-op expr old-op new-op)
  (cond ((not (pair? expr)) expr)
        ((eq? (car expr) old-op)
         (cons new-op (map (lambda (e) (rewrite-op e old-op new-op)) (cdr expr))))
        (else (map (lambda (e) (rewrite-op e old-op new-op)) expr))))

(define mlp-ast  '(nn-linear (nn-relu (nn-linear x W1 b1)) W2 b2))
(define gelu-ast (rewrite-op mlp-ast 'nn-relu 'nn-gelu))
;; => (nn-linear (nn-gelu (nn-linear x W1 b1)) W2 b2)

;; Compile and run PyTorch autograd through the rewritten AST immediately:
(define fwd-gelu (eval `(lambda (x W1 b1 W2 b2) ,gelu-ast)))

(define x  (tensor-randn '(4 3)))
(define W1 (tensor-randn '(8 3) 'requires-grad #t))
(define b1 (tensor-zeros '(8)   'requires-grad #t))
(define W2 (tensor-randn '(2 8) 'requires-grad #t))
(define b2 (tensor-zeros '(2)   'requires-grad #t))

(define out (fwd-gelu x W1 b1 W2 b2))
((tensor-sum (* out out)) 'backward!)
(println "out:" out.shape "  W1.grad:" W1.grad.shape)
;; out: (4 2)   W1.grad: (8 3)
```

The bundled **[Homoiconic DL Compiler Suite](dl_compiler.md)** (`packages/dl_opt`, `packages/shape_verify`, `packages/ad_compile`) and **[Zero-Python AOT Triton GPU Kernels](triton.md)** (`packages/triton`) build directly on this pattern for algebraic/numerical stability rewrites, DP matrix-chain re-association (up to 8× fewer FLOPs), common subexpression elimination, and automatic forward + backward kernel fusion on both CPU (C++17) and GPU (Apple Metal on Apple Silicon MPS, Triton SPIR-V on Intel Arc XPU & CUBIN/PTX on NVIDIA CUDA):

```scheme
(import "dl_opt")
(import "triton")

;; Automatically fuses elementwise ops into a single C++17 or Triton GPU forward + backward kernel:
(define-optimized (fused-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 y)))

;; 1-line inline Triton GPU kernel fusion (scalar + 1D bias broadcast & full PyTorch autograd):
(define y (triton-map (lambda (u bias s) (+ (* s (nn-silu u)) bias)) x bias 0.5))

;; Ready-made fused GPU ops (also dispatched automatically by nn.RMSNorm / nn.SwiGLUMLP on GPU):
(define h (triton-rmsnorm x weight 1e-6))
```

Because `packages/triton` compiles S-expression kernels Ahead-of-Time once into content-hashed `.metal`/`.spv`/`.cubin` shaders & binaries (`build/triton_cache/`), every subsequent call launches directly onto PyTorch's active GPU stream with **zero Python at runtime** (and zero Python even on cache misses on Apple Silicon MPS). See **[docs/triton.md](triton.md)** for the S-expression Triton DSL (`define-triton`, `define-triton-fused`) and persistent autotuning (`triton-autotune`).

---

## 2. Differentiable Program Synthesis (Discrete Structure + Continuous Gradients)

Because programs are first-class lists, a discrete search algorithm (enumeration, genetic programming, MCTS, beam search, or a neural policy) can construct or mutate **executable LiTorch programs** containing free tensor parameters — and immediately run **PyTorch autograd** through each candidate to fit its continuous constants.

### Example: Discovering a Symbolic Law & Its Continuous Parameters from Data

Given samples from an unknown function `y = 2.5 sin(1.5 x) + 0.3`, LiTorch evaluates candidate S-expressions, fits their free parameters via Adam + autograd, and discovers both the exact symbolic form and its constants:

```scheme
(torch-manual-seed! 0)
(define xs (tensor-linspace -2.0 2.0 40))
(define ys (+ (* 2.5 (sin (* 1.5 xs))) 0.3))

;; Candidate program ASTs (plain Lisp data!)
(define candidates
  '((+ (* a x) b)
    (+ (* a (* x x)) (* b x) c)
    (+ (* a (sin (* b x))) c)))

(define (fit-candidate expr steps lr)
  (let* ((a   (tensor 1.0 'requires-grad #t))
         (b   (tensor 1.0 'requires-grad #t))
         (c   (tensor 0.0 'requires-grad #t))
         (fn  (eval `(lambda (x a b c) ,expr)))
         (opt (optim-adam (list a b c) lr)))
    (for (step 0 steps)
      (opt 'zero-grad!)
      (let* ((pred (fn xs a b c))
             (loss (tensor-mean (* (- pred ys) (- pred ys)))))
        (loss 'backward!)
        (opt 'step!)))
    (let* ((pred (fn xs a b c))
           (mse  ((tensor-mean (* (- pred ys) (- pred ys))) 'item)))
      (list mse expr (a 'item) (b 'item) (c 'item)))))

(for-each (lambda (e)
            (let ((r (fit-candidate e 250 0.05)))
              (println "MSE=" (car r) "  expr=" (cadr r) "  params=" (cddr r))))
          candidates)
```

Measured output:
```text
MSE= 1.129486    expr= (+ (* a x) b)                params= (1.2127 0.3000 0.0)
MSE= 1.129486    expr= (+ (* a (* x x)) (* b x) c)  params= (2.7e-6 1.2127 0.3000)
MSE= 3.05e-12    expr= (+ (* a (sin (* b x))) c)    params= (2.5000 1.5000 0.3000)
```

The same loop applies directly to **PDE & physics discovery** (`packages/pde`), **differentiable neural audio synthesis** (`packages/neural_synth`), **symbolic control law synthesis** (`packages/control`), and **expressive Neural Architecture Search**.

---

## 3. Hybrid Symbolic–Numeric Differentiation & Zero-Tape Kernels

Because the same S-expression can be simplified symbolically (`packages/sym`), differentiated at compile time (`packages/ad_compile`), and executed on PyTorch tensors:
- **Algebraic singularities cancel before autograd runs** (e.g., `(log (exp x))` → `x`, `(log (nn-softmax x d))` → `(nn-log-softmax x d)`), avoiding `NaN` gradients.
- **Analytical forward & backward passes compile directly to fused C++17**, eliminating intermediate tensor allocations and autograd tape overhead.
- **Exact higher-order derivatives** (Jacobians, Hessians, Taylor expansions) are available symbolically alongside PyTorch's dynamic autograd.

### Example: Symbolic Expression → Fused C++17 PyTorch Autograd Kernel

```scheme
(import "sym")

;; Simplify and inspect exact derivatives symbolically:
(sym-simplify '(log (exp (+ (* x 1) 0))))       ; => x
(sym-diff '(* x (sigmoid (* 1.702 x))) 'x)      ; => exact analytical derivative AST

;; Compile the S-expression into a fused C++17 torch::autograd::Function
;; with BOTH forward and analytical backward passes generated automatically:
(sym->native-autograd 'fast-gelu '(* x (sigmoid (* 1.702 x))) '(x))

(define x (tensor '(0.5 -1.0 2.0 0.0) 'requires-grad #t))
(define y (fast-gelu x))
((tensor-sum (* y y)) 'backward!)
(println "y =" y "  dL/dx =" x.grad)
```

And for arbitrary expressions with local bindings (`let*`) and control flow (`if`), `packages/ad_compile` compiles zero-tape OpenMP C++17 Reverse-Mode (VJP) and Forward-Mode (JVP) kernels directly from source:

```scheme
(import "ad_compile")

(define-native-vjp-batch (rosen-batch-vg (x double) (y double))
  (let* ((a (- 1.0 x))
         (b (- y (* x x))))
    (+ (* a a) (* 100.0 (* b b)))))

;; Evaluates 100,000 exact values + gradients in parallel C++17 (~1 ms, zero autograd tape):
(rosen-batch-vg (tensor-randn '(100000 2)))
```

The same macro pattern also supports **implicit differentiation layers** (wrapping a fixed-point, QP, or ODE solver in `autograd-function` so gradients differentiate through the *solution* via the Implicit Function Theorem rather than unrolling dozens of solver iterations on the tape).

---

## 4. Verification-in-the-Loop Training (CEGIS: Z3 + Autograd)

Since Microsoft Z3 (`packages/z3`) and Lean 4 (`packages/lean`) live in the same runtime and read S-expressions directly, you can put a **formal verifier inside your training loop** (Counterexample-Guided Inductive Synthesis, *CEGIS*):

1. Ask Z3 whether *any* input `x*` in the domain violates a safety, monotonicity, or robustness invariant.
2. If Z3 produces a concrete counterexample `x*`, inject `x*` straight into the PyTorch autograd loss and take gradient steps.
3. Repeat until Z3 returns `'unsat` — **mathematically proving the property holds for every real input in the domain**.

### Example: Provably Safe Controller Synthesis with Z3 + PyTorch Autograd

Ensure a parameterized linear policy `u(x) = w·x + b` satisfies the safety invariant `u(x) ≥ 0` for **all** real `x ∈ [-1, 1]`:

```scheme
(import "z3")

(define w (tensor -1.2 'requires-grad #t))
(define b (tensor  0.2 'requires-grad #t))
(define opt (optim-adam (list w b) 0.15))

(define (find-counterexample wv bv)
  ;; Ask Z3: exists x in [-1, 1] such that w*x + b < 0?
  (z3-solve `((>= x -1.0)
              (<= x  1.0)
              (< (+ (* ,wv x) ,bv) 0.0))
            '((x Real))))

(let loop ((round 1))
  (let ((ce (find-counterexample (w 'item) (b 'item))))
    (if (not (dict? ce))
        (println "PROVED SAFE on [-1, 1] after" (- round 1)
                 "CEGIS round(s)!  w=" (w 'item) " b=" (b 'item))
        (let ((x-bad (dict-ref ce 'x)))
          (println "Round" round ": Z3 counterexample x*=" x-bad)
          (for (k 0 15)
            (opt 'zero-grad!)
            (let* ((u (+ (* w x-bad) b))
                   ;; Enforce safety margin u(x*) >= 0.1 while nudging w toward 0.5
                   (loss (+ (nn-relu (- 0.1 u))
                            (* 0.05 (* (- w 0.5) (- w 0.5))))))
              (loss 'backward!)
              (opt 'step!)))
          (when (< round 20) (loop (+ round 1)))))))
```

Measured output:
```text
Round 1 : Z3 counterexample x*= 1.0
PROVED SAFE on [-1, 1] after 1 CEGIS round(s)!  w= 0.3558  b= 1.6380
```

For neural network dimensions, `packages/shape_verify` applies the same Z3 bridge to prove shape safety across arbitrary symbolic batch/spatial sizes — or run Z3 *backwards* to synthesize valid input shapes before allocating a single tensor (see [Homoiconic DL Compiler Suite](dl_compiler.md#2-static-z3-symbolic-shape-verification--shape-solving-packagesshape_verify)).

---

## 5. Self-Modifying & Plastic Computation Graphs

A training loop can inspect and rewrite its own model's S-expression at runtime — pruning dead branches, splicing in residual or nonlinear terms when underfitting is detected, folding converged `Conv2d + BatchNorm2d` layers (`optimize-sequential`), or hot-compiling hot subgraphs to C++17 — while keeping existing trained weights live in memory.

### Example: Growing a Model's AST Mid-Training When Underfitting Is Detected

```scheme
(torch-manual-seed! 1)
(define xs (tensor-linspace -2.0 2.0 32))
(define ys (* xs xs))  ; nonlinear target y = x^2

(define w-lin  (tensor 0.1 'requires-grad #t))
(define b-lin  (tensor 0.0 'requires-grad #t))
(define w-quad (tensor 0.1 'requires-grad #t))

;; Start with a purely linear model AST:
(define model-ast '(+ (* w-lin x) b-lin))
(define (compile-ast ast) (eval `(lambda (x) ,ast)))
(define model-fn (compile-ast model-ast))

(define (train-steps! params steps lr)
  (let ((opt (optim-adam params lr)))
    (for (i 0 steps)
      (opt 'zero-grad!)
      (let* ((err  (- (model-fn xs) ys))
             (loss (tensor-mean (* err err))))
        (loss 'backward!)
        (opt 'step!)))
    ((tensor-mean (* (- (model-fn xs) ys) (- (model-fn xs) ys))) 'item)))

(define loss-before (train-steps! (list w-lin b-lin) 100 0.05))
(println "Linear AST:" model-ast " -> MSE=" loss-before)

;; Underfitting detected: splice a quadratic branch directly into the AST & hot-recompile!
(when (> loss-before 0.5)
  (set! model-ast `(+ ,model-ast (* w-quad (* x x))))
  (set! model-fn (compile-ast model-ast)))

(define loss-after (train-steps! (list w-lin b-lin w-quad) 150 0.05))
(println "Evolved AST:" model-ast " -> MSE=" loss-after)
```

Measured output:
```text
Linear AST:  (+ (* w-lin x) b-lin)                      -> MSE= 1.607
Evolved AST: (+ (+ (* w-lin x) b-lin) (* w-quad (* x x))) -> MSE= 9.07e-9
```

---

## 6. Differentiable & Macro-Inspectable Probabilistic Programming

In `packages/prob`, generative models are ordinary LiTorch expressions backed by PyTorch autograd for MAP estimation, Stochastic Variational Inference (SVI), and Hamiltonian Monte Carlo (HMC). Because models are S-expressions, macros can also statically inspect a model's `sample` and `observe` sites to build guides, check dependencies, or compile custom log-joint evaluators without hidden global state:

```scheme
(import "prob")

(define obs-y (tensor '(2.8 3.2 2.9 3.1 3.0 2.7 3.3 3.0 2.95 3.05)))

(define (bayes-model)
  (let ((mu (sample 'mu (Normal 0.0 2.0))))
    (observe 'y (Normal mu 1.0) obs-y)
    mu))

(define (bayes-guide)
  (let ((q-loc     (param 'q-loc 0.0))
        (q-log-std (param 'q-log-std 0.0)))
    (sample 'mu (Normal q-loc (exp q-log-std)))))

;; Differentiable variational inference via reparameterized PyTorch gradients:
(define svi (SVI bayes-model bayes-guide 0.05))
(svi.fit! 350 4)
(println "Posterior mean ≈" ((dict-ref (svi.params) 'q-loc) 'item)
         "  std ≈" (exp ((dict-ref (svi.params) 'q-log-std) 'item)))
```

See [`packages/prob` (`ylecun/litorch-math`)](https://github.com/ylecun/litorch-math/blob/main/packages/prob/README.md) for the full probabilistic programming guide (`./lipip install prob`).

---

## 7. Closed-Loop Execution Tracing & World Models

Because code, ASTs, VM execution traces (`packages/trace`), formal tactics (`packages/lean`), and differentiable models (`packages/proof_world_model`, `lib/nnlib`) all share one uniform runtime and S-expression representation, a neural model running *inside* LiTorch can:

1. read LiTorch programs as data,
2. record exact `(state_t, op, state_t1)` VM + tensor summary/value transitions via `trace-run`,
3. propose new code, compiler rewrites, or Lean 4 proof tactics,
4. verify them symbolically and tune their continuous parts with autograd, and
5. execute them live in the same interpreter.

```scheme
(import "trace")

;; Capture structured CWM-style execution traces including PyTorch tensor summaries & grads:
(define rec
  (trace-expr
    (let* ((w (tensor '(2.0 -1.0) 'requires-grad #t))
           (y (tensor-sum (* w w))))
      (y 'backward!)
      (y 'item))
    'mode 'source 'format 'sexpr 'tensor-mode 'values))

(println "Result:" (dict-ref rec 'result)
         "  Recorded" (dict-ref rec 'steps) "state transitions")
```

Run the full demos:
```bash
./litorch examples/homoiconic-ai/cwm_trace_demo.scm
./litorch examples/homoiconic-ai/homoiconic_dl_compiler_demo.scm
./litorch examples/homoiconic-ai/triton_gpu_demo.scm
# After `./lipip install proof_world_model` (from litorch-math):
./litorch local/examples/proof_world_model/proof_world_model_demo.scm
```

---

## Related Documentation

- **[Homoiconic Deep Learning Compiler Suite](dl_compiler.md)** — `packages/dl_opt`, `packages/shape_verify`, and `packages/ad_compile`
- **[Zero-Python AOT Triton GPU Kernels](triton.md)** — `packages/triton`: S-expression Triton DSL, `triton-map`/`triton-fuse`, fused GPU ops (`RMSNorm`, `SwiGLU`, `CrossEntropy`), and `triton-autotune`
- **[Symbolic Codegen & Z3 SMT](advanced_libraries.md)** — `packages/sym` and `packages/z3`
- **[GOFAI Symbolic & Neuro-Symbolic Inference (`litorch-math`)](https://github.com/ylecun/litorch-math/blob/main/packages/gofai/README.md)** — Unification, Prolog, differentiable soft-logic, CSP, and STRIPS planning
- **[Lean 4 Bridge (`litorch-math`)](https://github.com/ylecun/litorch-math/blob/main/packages/lean/README.md) & [Proof World Model](https://github.com/ylecun/litorch-math/blob/main/packages/proof_world_model/README.md)** — Persistent tactic server & JEPA proof search
- **[Execution Tracing for Code World Models](tracing.md)** — Zero-overhead C++ VM tracer

<!-- doc-nav -->
---

← Previous: [3-Minute Teaser](teaser.md) · [Documentation Index](README.md) · Next: [Homoiconic DL Compiler Suite](dl_compiler.md) →
