;; ============================================================================
;; lib/trace.scm — Code World Model (CWM) Execution Tracing Helpers
;; ============================================================================
;;
;; Load via: (import "trace")
;;
;; Wraps the C++ zero-overhead VM execution tracer (`trace-run`, `trace-active?`)
;; with ergonomic macros, pretty-printers, and CWM training-text formatters:
;;
;;   (trace-expr expr ['mode 'source|'bytecode|'both] ['output path] ...)
;;   (trace-print res [max-steps=20])
;;   (trace->cwm-text res [use-diff?=#t])
;;   (trace-dataset! out-jsonl tasks ['mode 'source] ...)

(define-macro (trace-expr expr . opts)
  "Convenience macro wrapping `expr` in a zero-arg thunk and running `(trace-run ...)`."
  `(trace-run (lambda () ,expr) ,@opts))

(define (trace-print res . rest)
  "Pretty-print a trace result dict returned by `trace-run` (in 'sexpr or 'jsonl format)."
  (let ((limit (if (null? rest) 20 (car rest)))
        (steps (dict-ref res 'steps 0))
        (mode  (dict-ref res 'mode 'source))
        (trunc (dict-ref res 'truncated? #f))
        (out   (dict-ref res 'output #f))
        (tr    (dict-ref res 'trace '())))
    (println (format "=== Execution Trace (mode=~a, steps=~a~a) | result=~a ==="
                     mode steps (if trunc ", TRUNCATED" "") (dict-ref res 'result)))
    (if out
        (println (format "  (streamed to JSONL file: ~a)" out))
        (let loop ((xs tr) (i 0))
          (when (and (pair? xs) (< i limit))
            (let ((rec (car xs)))
              (if (string? rec)
                  (println (format "  [~a] ~a" i rec))
                  (let* ((ins (dict-ref rec 'instruction))
                         (st0 (dict-ref rec 'state-t))
                         (st1 (dict-ref rec 'state-t1))
                         (f0  (dict-ref st0 'call-stack '()))
                         (top0 (if (pair? f0) (car (reverse f0)) #f)))
                    (println (format "  t=~a  fn=~a pc=~a | expr=~a | op=~a"
                                     (dict-ref rec 't)
                                     (dict-ref ins 'fn)
                                     (dict-ref ins 'pc)
                                     (dict-ref ins 'source)
                                     (dict-ref ins 'op)))
                    (when top0
                      (println (format "        locals_t=~a" (dict-ref top0 'locals))))
                    (when (dict-has? rec 'delta-json)
                      (println (format "        delta=~a" (dict-ref rec 'delta-json)))))))
            (loop (cdr xs) (+ i 1)))))
    res))

(define (trace->cwm-text res . rest)
  "Format a `trace-run` result (`'format 'jsonl` in memory) into a CWM-style sequence:
  <state_t> ... </state_t>
  <instruction> ... </instruction>
  <state_t1> ... </state_t1>
ready for causal language model / world-model pretraining or fine-tuning."
  (let ((tr (dict-ref res 'trace '()))
        (lines '()))
    (for-each
      (lambda (rec)
        (when (string? rec)
          (setq lines (cons (format "<transition>~a</transition>" rec) lines))))
      tr)
    (string-join (reverse lines) "\n")))

(define (trace-dataset! out-path tasks . opts)
  "Run a list of `(task-id . thunk)` pairs under `trace-run` and write a combined JSONL
dataset to `out-path` (each line tagged with `episode_id` and `step`). Returns total steps."
  (let ((all-lines '())
        (total 0))
    (for-each
      (lambda (task)
        (let* ((tid   (car task))
               (thunk (cdr task))
               (res   (apply trace-run thunk 'format 'jsonl 'output #f opts))
               (tr    (dict-ref res 'trace '())))
          (for-each
            (lambda (line)
              ;; Inject `"episode":"<tid>",` cleanly right after the opening `{`
              (let ((tagged (string-append (format "{\"episode\":~s," (format "~a" tid))
                                           (substring line 1 (string-length line)))))
                (setq all-lines (cons tagged all-lines)
                      total (+ total 1))))
            tr)))
      tasks)
    (write-file out-path (string-append (string-join (reverse all-lines) "\n") "\n"))
    total))
