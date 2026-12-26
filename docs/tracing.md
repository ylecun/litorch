# Execution Tracing for Code World Models (CWM)

LiTorch includes a **zero-overhead C++ VM execution tracer** ([src/trace.hpp](../src/trace.hpp), [src/trace.cpp](../src/trace.cpp), [packages/trace](../packages/trace/init.scm)) that records fine-grained execution trajectories as `(state_t, instruction, state_t1, delta)` transitions — designed for training **Code World Models** (cf. Synnaeve et al., Meta FAIR) and debugging or analyzing program dynamics.

When tracing is inactive, the VM dispatch loop executes only a single branch-predicted check (`__builtin_expect(g_vm_trace_active, 0)`), adding virtually zero overhead to normal execution.

---

## Quick Start

```scheme
(import "trace")

(define (gcd-iter a b)
  (while (not (= b 0))
    (let ((r (modulo a b)))
      (setq a b b r)))
  a)

;; Record source-level CWM transitions directly to a JSONL file:
(define res
  (trace-expr (gcd-iter 48 18)
    'mode 'source
    'format 'jsonl
    'output "/tmp/gcd_trace.jsonl"))

(println "result =" (dict-ref res 'result) "steps =" (dict-ref res 'steps))
```

Or inspect in memory in the REPL:
```scheme
(define res (trace-expr (gcd-iter 48 18) 'mode 'source 'format 'sexpr))
(trace-print res 10)
```

---

## Transition Schema (JSONL)

Each line in the JSONL output is a self-contained JSON object representing one transition $s_t \xrightarrow{a_t} s_{t+1}$:

```json
{
  "t": 1,
  "state_t": {
    "call_stack": [
      {
        "fn": "fib-iter",
        "depth": 0,
        "pc": 0,
        "file": "<cli>",
        "locals": {"n": 5},
        "upvalues": {},
        "self_class": "...",
        "self_fields": {}
      }
    ],
    "operand_stack": []
  },
  "instruction": {
    "fn": "fib-iter",
    "pc": 0,
    "file": "<cli>",
    "source": "(let ((a 0) (b 1)) ...)",
    "op": "INT16 0"
  },
  "state_t1": {
    "call_stack": [
      {
        "fn": "fib-iter",
        "depth": 0,
        "pc": 6,
        "file": "<cli>",
        "locals": {"n": 5, "a": 0, "b": 1}
      }
    ]
  },
  "delta": {
    "event": "step",
    "changes": {
      "locals.a": {"op": "add", "after": 0},
      "locals.b": {"op": "add", "after": 1}
    }
  }
}
```

- **`delta.event`**: `"step"`, `"call"`, `"tail_call"`, or `"return"`.
- **`delta.changes`**: compact diff of added/mutated/removed `locals.*`, OOP `self.*` fields, and `upval.*` bindings.
- **Final step**: `state_t1` carries `"return_value"` with the serialized return value of the traced thunk.

---

## API Reference

### Built-ins (`src/trace.cpp`)
- `(trace-run thunk [options...])` — executes zero-arg `thunk` under the C++ VM tracer and returns a dict with keys `'result`, `'steps`, `'truncated?`, `'mode`, `'output`, and `'trace`.
- `(trace-active?)` — returns `#t` if tracing is currently active.

| Option | Values | Default | Description |
|---|---|---|---|
| `'mode` | `'source`, `'bytecode`, `'both` | `'source` | `'source` collapses linear intra-expression opcodes into CWM-style expression steps; `'bytecode`/`'both` records every VM opcode |
| `'output` | `"path.jsonl"` or `#f` | `#f` | Stream directly to disk (constant RAM), or return records in memory under `'trace` |
| `'format` | `'jsonl`, `'sexpr` | `'jsonl` | JSON Lines strings or native LiTorch `Dict`s in memory |
| `'diff?` | `#t`, `#f` | `#t` | Include compact `delta` diff between `state_t` and `state_t1` |
| `'max-steps` | integer | `10000` | Safety cap; sets `'truncated?` to `#t` if reached |
| `'tensor-mode` | `'summary`, `'values`, `'shape` | `'summary` | How PyTorch `Tensor` values are serialized in states |
| `'tensor-max-elems` | integer | `16` | Element threshold for exact value dumps in `'values` mode |
| `'include-stack?` | `#t`, `#f` | `#t` | Include active frame VM operand stack |
| `'include-upvalues?` | `#t`, `#f` | `#t` | Include captured lexical closure upvalues |
| `'include-self?` | `#t`, `#f` | `#t` | Include OOP `self` class name and fields |
| `'max-list-len` | integer | `32` | Truncation bound for long lists/vectors/dicts (cycle-safe) |

### Scheme Helpers (`packages/trace`)
- `(trace-expr expr options...)` — macro wrapping `expr` in `(lambda () expr)` and calling `trace-run`.
- `(trace-print res [limit=20])` — human-readable trace inspection in the REPL.
- `(trace->cwm-text res)` — formats JSONL transitions into `<transition>...</transition>` sequences for causal LM / world-model training.
- `(trace-dataset! out-jsonl tasks options...)` — runs a list of `(episode-id . thunk)` pairs and writes a combined, episode-tagged JSONL dataset.

---

## Tensor-Aware Code World Models

Because LiTorch values include live PyTorch `Tensor`s, `'tensor-mode` serializes tensors cleanly with autograd metadata:
- `'summary` (default): `{"_type":"Tensor","shape":[3,4],"dtype":"Float","device":"cpu","requires_grad":true,"has_grad":false,"min":-1.8,"max":2.1,"mean":0.04,"std":0.97}`
- `'values`: includes exact `"values":[...]` for tensors with `numel <= tensor-max-elems`, falling back to summary stats for larger tensors.
- `'shape`: compact shape/dtype/device/grad metadata only.

---

## Demo & Tests

```bash
./litorch examples/homoiconic-ai/cwm_trace_demo.scm
./litorch tests/test_trace.scm
```

<!-- doc-nav -->
---

← Previous: [Symbolic Codegen & Z3 SMT](advanced_libraries.md) · [Documentation Index](README.md) · Next: [DWIM & PyTorch Translators](translators.md) →
