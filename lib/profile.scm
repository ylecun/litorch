;; ============================================================================
;; lib/profile.scm — Interactive VM Profiler, Model Profiler & Memory Explorer
;; ============================================================================
;;
;; Load via: (import "profile")
;;
;; Provides:
;;   (profile-run thunk)          ; profile VM function calls (nanosecond inclusive & self time)
;;   (profile-report [stats] [n]) ; formatted table of hottest VM functions
;;   (profile-model model x)      ; per-submodule wall time, shapes, params, and estimated FLOPs
;;   (memory-report)              ; live GC object counts, cycles, and memory explorer summary

(define (profile-run thunk)
  "Execute zero-arg `thunk` under the C++ VM profiler.
Returns `(dict 'result val 'elapsed-ms dt 'stats (list ...))`."
  (let ((t0 (time-ms)))
    (vm-profile-start!)
    (let ((res (try (let ((v (thunk)))
                      (vm-profile-stop!)
                      (list #t v))
                    (catch e
                      (vm-profile-stop!)
                      (list #f e)))))
      (let ((dt (- (time-ms) t0)))
        (unless (car res)
          (error (cadr res)))
        (let ((d (make-dict)))
          (dict-set! d 'result (cadr res))
          (dict-set! d 'elapsed-ms dt)
          (dict-set! d 'stats (vm-profile-stats))
          d)))))

(define (profile-report . rest)
  "Pretty-print VM profiler statistics (either from `(profile-run ...)` dict, raw stats list, or last run)."
  (let* ((arg   (if (pair? rest) (car rest) (vm-profile-stats)))
         (stats (if (dict? arg) (dict-ref arg 'stats '()) arg))
         (top-n (if (>= (length rest) 2) (cadr rest) 20)))
    (println "=== LiTorch VM Function Profile ===")
    (println "  Function                       Calls     Total (ms)    Self (ms)")
    (println "  -----------------------------------------------------------------")
    (let loop ((xs stats) (k 0))
      (when (and (pair? xs) (< k top-n))
        (let* ((r    (car xs))
               (nm   (dict-ref r 'name ""))
               (c    (dict-ref r 'calls 0))
               (tot  (/ (round (* (dict-ref r 'total-ms 0.0) 1000.0)) 1000.0))
               (slf  (/ (round (* (dict-ref r 'self-ms  0.0) 1000.0)) 1000.0))
               (pad  (let lp ((s nm)) (if (< (string-length s) 30) (lp (string-append s " ")) (substring s 0 30)))))
          (println (format "  ~a ~a        ~a          ~a" pad c tot slf)))
        (loop (cdr xs) (+ k 1))))
    stats))

(define (%profile-tensor-numel sh)
  (let loop ((xs sh) (acc 1))
    (if (null? xs) acc (loop (cdr xs) (* acc (car xs))))))

(define (%profile-est-flops mod in-shape out-shape)
  "Estimate MACs/FLOPs (2*MACs) for standard nnlib layers."
  (let ((cname (if (instance? mod) (symbol->string (class-name (class-of mod))) "")))
    (cond
      ((string=? cname "Linear")
       (let* ((in-f  (if (has-field? mod 'in-features) (field mod 'in-features) 0))
              (out-f (if (has-field? mod 'out-features) (field mod 'out-features) 0))
              (batch (if (> in-f 0) (/ (%profile-tensor-numel in-shape) in-f) 1)))
         (* 2 batch in-f out-f)))
      ((string=? cname "Conv2d")
       (let* ((w     (if (has-field? mod 'weight) (field mod 'weight) #f))
              (wsh   (if (tensor? w) (w 'shape) '()))
              (kh    (if (>= (length wsh) 3) (list-ref wsh 2) 1))
              (kw    (if (>= (length wsh) 4) (list-ref wsh 3) 1))
              (cin   (if (>= (length wsh) 2) (list-ref wsh 1) 1)))
         (* 2 (%profile-tensor-numel out-shape) cin kh kw)))
      ((string=? cname "Conv1d")
       (let* ((w   (if (has-field? mod 'weight) (field mod 'weight) #f))
              (wsh (if (tensor? w) (w 'shape) '()))
              (k   (if (>= (length wsh) 3) (list-ref wsh 2) 1))
              (cin (if (>= (length wsh) 2) (list-ref wsh 1) 1)))
         (* 2 (%profile-tensor-numel out-shape) cin k)))
      (else 0))))

(define (profile-model model x . rest)
  "Profile a `Module` forward pass: measures total wall time, per-submodule param counts,
and (for `Sequential` / composite models) per-layer shapes, timing, and estimated FLOPs.
Optional `[warmup=1] [iters=5] [print?=#t]`."
  (let* ((warmup (if (>= (length rest) 1) (car rest) 1))
         (iters  (if (>= (length rest) 2) (cadr rest) 5))
         (print? (if (>= (length rest) 3) (caddr rest) #t)))
    ;; Warmup
    (repeat warmup (no-grad (model x)))
    (let* ((t0 (time-ms))
           (out (let lp ((i 0) (last #f))
                  (if (>= i iters) last (lp (+ i 1) (no-grad (model x))))))
           (avg-ms (/ (- (time-ms) t0) (* 1.0 iters)))
           (params (try (model 'parameters) (catch _ '())))
           (total-params (let lp ((ps params) (acc 0))
                           (if (null? ps) acc (lp (cdr ps) (+ acc ((car ps) 'numel))))))
           (layers '())
           (total-flops 0))
      ;; If model is Sequential or has a `layers` list, time each layer sequentially
      (when (and (instance? model) (has-field? model 'layers) (list? (field model 'layers)))
        (let loop ((ls (field model 'layers)) (idx 0) (cur x) (acc '()))
          (if (null? ls)
              (setq layers (reverse acc))
              (let* ((m   (car ls))
                     (ish (if (tensor? cur) (cur 'shape) '()))
                     (lt0 (time-ms))
                     (nxt (let ilp ((k 0) (v #f))
                            (if (>= k iters) v (ilp (+ k 1) (no-grad (m cur))))))
                     (lms (/ (- (time-ms) lt0) (* 1.0 iters)))
                     (osh (if (tensor? nxt) (nxt 'shape) '()))
                     (mp  (let lp ((ps (try (m 'parameters) (catch _ '()))) (a 0))
                            (if (null? ps) a (lp (cdr ps) (+ a ((car ps) 'numel))))))
                     (fl  (%profile-est-flops m ish osh))
                     (row (make-dict)))
                (setq total-flops (+ total-flops fl))
                (dict-set! row 'index idx)
                (dict-set! row 'type (if (instance? m) (symbol->string (class-name (class-of m))) "fn"))
                (dict-set! row 'in-shape ish)
                (dict-set! row 'out-shape osh)
                (dict-set! row 'params mp)
                (dict-set! row 'flops fl)
                (dict-set! row 'ms lms)
                (loop (cdr ls) (+ idx 1) nxt (cons row acc))))))
      (when print?
        (println (format "=== Model Profile (~a) ==="
                         (if (instance? model) (class-name (class-of model)) "callable")))
        (println (format "  Input shape : ~a  ->  Output shape : ~a"
                         (if (tensor? x) (x 'shape) (type-of x))
                         (if (tensor? out) (out 'shape) (type-of out))))
        (println (format "  Total params: ~a  (~a KB fp32)"
                         total-params (/ (round (* (/ (* total-params 4.0) 1024.0) 100.0)) 100.0)))
        (println (format "  Avg forward : ~a ms (over ~a iters)"
                         (/ (round (* avg-ms 1000.0)) 1000.0) iters))
        (when (> total-flops 0)
          (println (format "  Est. FLOPs  : ~a (~a MFLOPs)"
                           total-flops (/ (round (* (/ total-flops 1e6) 1000.0)) 1000.0))))
        (when (pair? layers)
          (println "  Layers:")
          (for-each
            (lambda (r)
              (println (format "    [~a] ~a  ~a -> ~a  | params=~a  flops=~a  ~a ms"
                               (dict-ref r 'index)
                               (dict-ref r 'type)
                               (dict-ref r 'in-shape)
                               (dict-ref r 'out-shape)
                               (dict-ref r 'params)
                               (dict-ref r 'flops)
                               (/ (round (* (dict-ref r 'ms) 1000.0)) 1000.0))))
            layers)))
      (let ((res (make-dict)))
        (dict-set! res 'avg-ms avg-ms)
        (dict-set! res 'params total-params)
        (dict-set! res 'flops total-flops)
        (dict-set! res 'out-shape (if (tensor? out) (out 'shape) '()))
        (dict-set! res 'layers layers)
        res))))

(define (memory-report)
  "Inspect current LiTorch GC & memory allocation statistics."
  (let ((st (gc-stats)))
    (println "=== LiTorch Memory & GC Report ===")
    (println (format "  GC stats : ~a" st))
    (println (format "  Devices  : ~a (default: ~a)" (torch-devices) (torch-default-device)))
    st))
