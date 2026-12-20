;; examples/homoiconic-ai/cwm_trace_demo.scm — Code World Model (CWM) Execution Trace Demo
;;
;; Demonstrates LiTorch's zero-overhead C++ VM execution tracer (`trace-run`, `lib/trace.scm`)
;; producing structured `(state_t, instruction, state_t1, delta)` JSONL datasets suitable
;; for training Code World Models (cf. Synnaeve et al., Meta FAIR).
;;
;; Run:
;;   ./litorch examples/homoiconic-ai/cwm_trace_demo.scm

(import "trace")
(import "nnlib")

(println "=== LiTorch Code World Model (CWM) Execution Trace Demo ===\n")

;; 1. Iterative algorithm trace (in-memory S-expr preview)
(define (gcd-iter a b)
  (while (not (= b 0))
    (let ((r (modulo a b)))
      (setq a b b r)))
  a)

(define r1 (trace-expr (gcd-iter 48 18) 'mode 'source 'format 'sexpr))
(trace-print r1 8)

;; 2. PyTorch Tensor & Autograd step trace (streaming JSONL with Tensor stats!)
(define (mlp-step)
  (let* ((fc1  (Linear 4 8))
         (fc2  (Linear 8 2))
         (x    (tensor-randn (list 3 4)))
         (tgt  (tensor-zeros (list 3 2)))
         (h    (nn-gelu (fc1 x)))
         (pred (fc2 h))
         (loss (nn-mse-loss pred tgt)))
    (loss 'backward!)
    (loss 'item)))

(define out-file "/tmp/cwm_litorch_dataset.jsonl")
(define n-total
  (trace-dataset! out-file
    (list (cons "gcd_48_18" (lambda () (gcd-iter 48 18)))
          (cons "mlp_step"  (lambda () (mlp-step))))
    'mode 'source
    'tensor-mode 'summary))

(println (format "\nWrote ~a CWM transitions to ~a" n-total out-file))
(println "Inspect with: head -n 3 /tmp/cwm_litorch_dataset.jsonl | python3 -m json.tool")
