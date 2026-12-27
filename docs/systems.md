# Pattern Matching & Deep Learning Systems (`lib/match.scm`, `lib/data.scm`, `lib/profile.scm`)

This chapter covers LiTorch's built-in standard library and runtime systems modules (`lib/`) for algebraic pattern matching, zero-GIL multi-threaded data loading, mixed precision (AMP), OpenMP parallelism, and VM/model profiling.

> For an end-to-end tutorial showing how to combine `PrefetchDataLoader`, `with-autocast`, OpenMP `parallel-for`, `lib/profile.scm`, Triton, `dl_opt`, and OpenVINO to accelerate real models, see the **[Performance & Optimization Guide](optimization_guide.md)**.

---

## 1. Algebraic Pattern Matching (`lib/match.scm` — loaded in prelude)

`match`, `match-lambda`, `match-let`, and `match-let*` are loaded automatically and support literals, wildcards `_`, quoted data, lists & dotted pairs `(h . t)`, vectors `#(...)`, predicates `(? pred [pat])`, combinators (`and`/`or`/`not`), `when` guards, dicts, OOP instances, and **PyTorch Tensor shapes & dtypes**:

```scheme
(match x
  ((tensor (B 3 H W) 'float32) (format "RGB batch B=~a ~ax~a" B H W))
  ((obj Point (x px) (y py))   (+ (* px px) (* py py)))
  ((dict ('lr lr) ('epochs e)) (* lr e))
  (('+ a b) (when (number? a)) (+ a b))
  (_ 'other))
```

Test: `./litorch tests/test_match.scm`

---

## 2. Zero-GIL Multi-Threaded DataLoader (`lib/data.scm`)

Built via `make data` (`src/dataloader_ext.cpp` → `build/liblitorch_data.so`), `PrefetchDataLoader` runs background C++17 `std::thread` workers with zero GIL contention for shuffling, batch gathering, native C++ augmentations (`hflip-prob`, `norm-mean`/`norm-std`, `noise-std`), and optional async device transfer:

```scheme
(import "data")

(define loader (PrefetchDataLoader X Y 'batch-size 64 'shuffle #t 'num-workers 4 'prefetch 3))
;; Iterate over pre-fetched mini-batches without blocking the main thread
```

Test: `./litorch tests/test_data.scm`

---

## 3. Mixed Precision (`with-autocast`) & OpenMP Parallel Loops

- **Automatic Mixed Precision (`with-autocast` in `lib/prelude.scm` + `src/tensor.cpp`)**:
  ```scheme
  (with-autocast 'cpu 'bfloat16
    (tensor-matmul a b))
  ```
- **OpenMP Parallel Loops in `define-native` (`lib/compiler.scm`)**:
  `(parallel-for (i 0 n) ...)` emits `#pragma omp parallel for schedule(static)` and automatically passes `-fopenmp` to the C++17 compiler.
- **Distributed Collectives (`lib/remote.scm`)**:
  `WorkerPool` supports `(pool 'set-all! sym val)`, `(pool 'all-gather sym)`, `(pool 'all-reduce-tensors ts ['mean|'sum])`, and `(pool 'all-reduce! sym ['mean|'sum])`. See [Remote Interpreters & Parallel RPC](remote.md).

---

## 4. VM Profiler, Model Profiler & Memory Explorer (`lib/profile.scm`)

```scheme
(import "profile")

;; Zero-overhead C++ VM function call profiler
(profile-run (lambda () (my-training-step)))
(profile-report)

;; Per-layer nnlib shapes, latency, parameter count & FLOPs
(profile-model net sample-input)

;; Live heap & tensor memory breakdown
(memory-report)
```

Test: `./litorch tests/test_systems.scm`

<!-- doc-nav -->
---

← Previous: [Reference-Counted GC](gc.md) · [Documentation Index](README.md) · Next: [PyTorch Tensors](tensors.md) →
