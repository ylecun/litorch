# Reference-Counted Garbage Collector & Internals

LiTorch uses an **intrusive reference-counting garbage collector** paired with a **Bacon-Rajan synchronous cycle collector** ([src/gc.hpp](../src/gc.hpp), [src/gc.cpp](../src/gc.cpp)) to deliver **predictable run times** without stop-the-world tracing pauses, while still safely reclaiming cyclic Scheme closures and circular data structures.

---

## 1. Value Representation (`Val` vs `RcObject`)

Every Lisp value is represented as a **16-byte tagged `Val`** ([src/value.hpp](../src/value.hpp)):
- **Immediates** (`Nil`, `Void`, `Bool`, `Int`, `Float`, `Char`) are stored inline inside `Val` with **zero heap allocation** and **zero refcount traffic**.
- **Heap objects** inherit from `HeapObject : public RcObject`, carrying an intrusive `int64_t refcount_` (initialized to `1`), Bacon-Rajan color bits, and intrusive doubly-linked purple-buffer pointers.
- `Val`'s copy/move constructors and destructor automatically call `retain()` and `release()`.

---

## 2. Deterministic O(1) Reclamation & Iterative Freeing

When a heap object's reference count hits `0`:
1. It is destroyed **immediately**—so large PyTorch `Tensor` buffers, C `ffi-alloc` buffers, and temporary `EnvObj` frames are freed the exact instant they leave scope.
2. To prevent C++ call-stack overflow when destroying arbitrarily deep structures (e.g., a 100,000-element `cons` list), `GcRuntime::release_zero()` pushes dying objects onto an **iterative free worklist** (`free_queue_`), calling `clear_children()` and `delete` iteratively in O(N) time and O(1) C++ stack space.
3. Because tail-call optimization drops the previous lexical frame on every tail jump, tail-recursive loops and neural network training loops maintain **strictly constant live-object counts** with zero GC pauses.

---

## 3. Handling Cycles (Bacon-Rajan Cycle Collector)

Scheme programs naturally create reference cycles in three situations:
- Recursive functions (`(define (f x) ...)` or `(letrec ((f ...)) ...)`, where `EnvObj` holds `ClosureObj` and `ClosureObj` captures `EnvObj`)
- Circular pairs or vectors (`set-cdr!`, `vector-set!`)
- Cyclic OOP instances (e.g., doubly linked nodes or closures capturing `self`/`super` stored in a field)

### How LiTorch Reclaims Cycles Safely
- **Cyclic containers** (`ConsObj`, `VectorObj`, `DictObj`, `EnvObj`, `ClosureObj`, `MacroObj`, `OptimizerObj`, `FFICallbackObj`, `ClassObj`, `InstanceObj`, `SuperObj`) override `is_cyclic_container() -> true`, `trace_children()`, and `clear_children()`.
- **Leaf objects** (`TensorObj`, `StringObj`, `SymbolObj`, `PointerObj`, `BuiltinObj`, `FFILibObj`, `FFIFuncObj`) return `is_cyclic_container() -> false` and are never buffered as cycle roots.
- Whenever a cyclic container's `refcount_` drops to a value `> 0`, `possible_root()` colors it `Purple` and links it into an intrusive doubly-linked purple list in O(1) time (zero extra allocation).
- When `collect_cycles()` runs (either explicitly or when `purple_count >= cycle_threshold` and `auto_cycle_collect` is `#t`):
  1. **MarkGray** (iterative): trial-decrements refcounts along cyclic-container edges reachable from purple roots.
  2. **Scan / ScanBlack** (iterative): any node still having `refcount_ > 0` is externally reachable and restored to `Black` (restoring its subgraph's refcounts); nodes remaining at `0` are marked `White` (confirmed cyclic garbage).
  3. **CollectWhite**: gathers all `White` nodes, restores trial-decremented outgoing edges so external live containers keep exact refcounts, marks garbage nodes `dying_ = true`, runs `clear_children()` (which immediately frees any attached leaf objects such as `TensorObj`s!), and deletes all cyclic garbage nodes.

---

## 4. GC Introspection & Tuning Builtins

| Procedure | Description |
|---|---|
| `(rc-count obj)` | Returns the exact reference count of `obj` (excluding the temporary argument copy); returns `0` for immediate values |
| `(gc-stats)` | Returns a dictionary of live GC metrics (see keys below) |
| `(gc-collect-cycles)` | Synchronously runs Bacon-Rajan cycle collection and returns the count of cyclic objects reclaimed |
| `(gc-set-auto-cycle! bool)` | Enable (`#t`, default) or disable (`#f`) automatic threshold-triggered cycle collection for strict real-time predictability |
| `(gc-set-cycle-threshold! n)` | Set the purple-buffer threshold (`n >= 1`, default `4096`) at which automatic cycle collection triggers |

### Keys Returned by `(gc-stats)`
- `'total-allocs` — cumulative `RcObject` allocations
- `'total-frees` — cumulative `RcObject` destructions
- `'live-objects` — currently live heap objects
- `'peak-live-objects` — high-water mark of live heap objects
- `'cycle-collections` — number of Bacon-Rajan cycle collection passes run
- `'cycles-freed` — total cyclic objects reclaimed
- `'purple-count` — current size of the possible-root buffer
- `'auto-cycle-collect` — `#t` or `#f`
- `'cycle-threshold` — current auto-collection threshold

### Real-Time Usage Pattern
For latency-critical loops (e.g., real-time control, 60 FPS games, or training loops):
```scheme
(gc-set-auto-cycle! #f)      ; pure O(1) deterministic refcounting during critical section
;; ... run latency-sensitive loop (all non-cyclic tensors & frames freed immediately) ...
(gc-collect-cycles)          ; reclaim any cyclic garbage at a chosen safe point
(gc-set-auto-cycle! #t)
```

<!-- doc-nav -->
---

← Previous: [C & C++ FFI](ffi.md) · [Documentation Index](README.md) · Next: [Pattern Matching & DL Systems](systems.md) →
