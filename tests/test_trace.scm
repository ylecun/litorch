;; tests/test_trace.scm — Comprehensive Tests for the C++ VM Code World Model (CWM) Tracer

(import "trace")
(import "nnlib")

(println "=== Running test_trace.scm ===")

;; ---- 1. Recursive function: verify call stack growth & return value ----
(define (fib-rec n)
  (if (< n 2)
      n
      (+ (fib-rec (- n 1)) (fib-rec (- n 2)))))

(define r-rec (trace-expr (fib-rec 5) 'mode 'source 'format 'sexpr))
(assert (= (dict-ref r-rec 'result) 5) "fib-rec result")
(assert (> (dict-ref r-rec 'steps) 5) "fib-rec recorded steps")
(assert (not (dict-ref r-rec 'truncated?)) "fib-rec not truncated")
(assert (not (trace-active?)) "tracer disabled after exit")

;; Check that max call-stack depth > 1 for recursion
(define max-depth 0)
(for-each
  (lambda (step)
    (let ((d (length (dict-ref (dict-ref step 'state-t) 'call-stack '()))))
      (when (> d max-depth) (setq max-depth d))))
  (dict-ref r-rec 'trace))
(assert (>= max-depth 4) (format "expected recursive call-stack depth >= 4, got ~a" max-depth))
(println (format "  [PASS] Recursive trace ('source, 'sexpr): steps=~a max-depth=~a"
                 (dict-ref r-rec 'steps) max-depth))

;; ---- 2. Bytecode vs Source vs Both modes ----
(define (sum-loop n)
  (let ((acc 0))
    (for* (i 1 (+ n 1))
      (setq acc (+ acc i)))
    acc))

(define r-src (trace-expr (sum-loop 5) 'mode 'source 'format 'jsonl))
(define r-bc  (trace-expr (sum-loop 5) 'mode 'bytecode 'format 'jsonl))
(define r-bth (trace-expr (sum-loop 5) 'mode 'both 'format 'jsonl))
(assert (= (dict-ref r-src 'result) 15) "sum-loop source result")
(assert (= (dict-ref r-bc 'result) 15) "sum-loop bytecode result")
(assert (= (dict-ref r-bth 'result) 15) "sum-loop both result")
(assert (>= (dict-ref r-bc 'steps) (dict-ref r-src 'steps)) "bytecode has >= steps than source")
(println (format "  [PASS] Modes: source=~a steps, bytecode=~a steps, both=~a steps"
                 (dict-ref r-src 'steps) (dict-ref r-bc 'steps) (dict-ref r-bth 'steps)))

;; ---- 3. OOP class method tracing (self_class, self_fields, self.<field> deltas) ----
(define-class Accumulator ()
  (fields (total 0) (count 0))
  (method (add! x)
    (setq total (+ total x)
          count (+ count 1))
    total))

(define acc-obj (Accumulator))
(define r-oop (trace-expr (begin (acc-obj 'add! 10) (acc-obj 'add! 25))
                          'mode 'source 'format 'jsonl 'output "/tmp/test_trace_oop.jsonl"))
(assert (= (dict-ref r-oop 'result) 35) "OOP result")
(define oop-text (read-file "/tmp/test_trace_oop.jsonl"))
(assert (> (string-length oop-text) 100) "OOP jsonl non-empty")
(println (format "  [PASS] OOP self-field tracing: steps=~a" (dict-ref r-oop 'steps)))

;; ---- 4. PyTorch Tensor & Autograd tracing ('summary, 'values, 'shape) ----
(define (tiny-train-step)
  (let* ((lin  (Linear 4 2))
         (x    (tensor-ones (list 2 4)))
         (tgt  (tensor-zeros (list 2 2)))
         (pred (nn-relu (lin x)))
         (loss (nn-mse-loss pred tgt)))
    (loss 'backward!)
    (loss 'item)))

(define r-t-sum (trace-expr (tiny-train-step)
                            'mode 'source 'format 'jsonl
                            'tensor-mode 'summary
                            'output "/tmp/test_trace_tensor.jsonl"))
(define r-t-val (trace-expr (let ((a (tensor (list 1.0 2.0 3.0)))) (* a 2.0))
                            'mode 'source 'format 'jsonl
                            'tensor-mode 'values 'tensor-max-elems 8
                            'output "/tmp/test_trace_tvals.jsonl"))
(assert (>= (dict-ref r-t-sum 'result) 0.0) "tensor train loss >= 0")
(assert (> (dict-ref r-t-sum 'steps) 5) "tensor train steps recorded")
(println (format "  [PASS] Tensor & Autograd tracing: summary steps=~a, values steps=~a"
                 (dict-ref r-t-sum 'steps) (dict-ref r-t-val 'steps)))

;; ---- 5. Safety cap ('max-steps) and exception cleanup ----
(define r-cap (trace-expr (sum-loop 500) 'mode 'bytecode 'max-steps 25 'format 'jsonl))
(assert (= (dict-ref r-cap 'steps) 25) "max-steps cap respected")
(assert (dict-ref r-cap 'truncated?) "truncated? is #t")
(assert (not (trace-active?)) "tracer inactive after cap")

(define caught (try (trace-expr (error "intentional boom") 'mode 'source) (catch e e)))
(assert (not (trace-active?)) "tracer inactive after exception")
(println "  [PASS] max-steps truncation and exception RAII cleanup")

;; ---- 6. Multi-episode CWM dataset export + Python JSON validation ----
(define total-ep-steps
  (trace-dataset! "/tmp/test_trace_dataset.jsonl"
    (list (cons "fib_4"  (lambda () (fib-rec 4)))
          (cons "sum_4"  (lambda () (sum-loop 4)))
          (cons "nn_step" (lambda () (tiny-train-step))))
    'mode 'source 'tensor-mode 'summary))
(assert (> total-ep-steps 20) "multi-episode dataset steps > 20")

;; Validate EVERY JSONL file with Python's strict json.loads()!
(define py-check
  (shell-exec
    "python3 -c '
import json
for path in [\"/tmp/test_trace_oop.jsonl\", \"/tmp/test_trace_tensor.jsonl\", \"/tmp/test_trace_tvals.jsonl\", \"/tmp/test_trace_dataset.jsonl\"]:
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    assert len(rows) > 0, f\"empty {path}\"
    for r in rows:
        assert \"t\" in r and \"state_t\" in r and \"instruction\" in r and \"state_t1\" in r and \"delta\" in r
with open(\"/tmp/test_trace_oop.jsonl\") as f:
    oop_rows = [json.loads(l) for l in f if l.strip()]
assert any(f.get(\"self_class\") == \"Accumulator\" for r in oop_rows for f in r[\"state_t\"][\"call_stack\"]), \"missing Accumulator self_class\"
assert any(\"self.total\" in r[\"delta\"][\"changes\"] for r in oop_rows), \"missing self.total delta\"
with open(\"/tmp/test_trace_tensor.jsonl\") as f:
    t_rows = [json.loads(l) for l in f if l.strip()]
assert any(isinstance(v, dict) and v.get(\"_type\") == \"Tensor\" and \"mean\" in v for r in t_rows for fr in r[\"state_t1\"][\"call_stack\"] for v in fr[\"locals\"].values()), \"missing Tensor summary\"
with open(\"/tmp/test_trace_tvals.jsonl\") as f:
    tv_rows = [json.loads(l) for l in f if l.strip()]
assert any(isinstance(v, dict) and v.get(\"_type\") == \"Tensor\" and v.get(\"values\") == [2, 4, 6] for r in tv_rows for v in [r[\"state_t1\"].get(\"return_value\")]), \"missing exact Tensor values\"
with open(\"/tmp/test_trace_dataset.jsonl\") as f:
    ds_rows = [json.loads(l) for l in f if l.strip()]
eps = {r[\"episode\"] for r in ds_rows}
assert eps == {\"fib_4\", \"sum_4\", \"nn_step\"}, f\"bad episodes {eps}\"
print(\"JSON_VALIDATION_OK\", len(oop_rows), len(t_rows), len(ds_rows))
'"))
(assert (= (car py-check) 0) (format "Python JSON validation failed: ~a" py-check))
(println (format "  [PASS] Strict Python JSONL schema & CWM content validation: ~a" (cadr py-check)))

;; ---- 7. CWM prompt text helper ----
(define cwm-txt (trace->cwm-text r-src))
(assert (> (string-length cwm-txt) 50) "trace->cwm-text non-empty")
(println "  [PASS] trace->cwm-text formatting")

(println "=== test_trace.scm PASSED ===")
