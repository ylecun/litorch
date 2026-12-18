;; ============================================================================
;; lib/py_compat.scm — Lightweight Runtime Helpers for PyTorch -> LiTorch Code
;; ============================================================================
;;
;; Used by code generated from `scripts/torch2litorch.py` and `scripts/fx2litorch.py`
;; whenever a Python construct is polymorphic at AST time (e.g. `len(x)`, `x[i]`,
;; `enumerate(xs)`, `zip(a, b)`, `opt.zero_grad()` vs `model.zero_grad()`, early
;; `return`, or PyTorch `nn.*Loss` callable criterion classes).

(import "nnlib")

(define (%py-str-contains? hay needle)
  (let ((hn (string-length hay)) (nn (string-length needle)))
    (cond
      ((= nn 0) #t)
      ((> nn hn) #f)
      (else
       (let loop ((i 0))
         (cond ((> (+ i nn) hn) #f)
               ((string=? (substring hay i (+ i nn)) needle) #t)
               (else (loop (+ i 1)))))))))

(define string-contains? %py-str-contains?)

;; ==================== 1. Polymorphic Python Builtins ====================

(define (py-len x)
  "Polymorphic Python `len(x)` for tensors, lists, vectors, strings, dicts, and Sequential/ModuleList."
  (cond
    ((tensor? x) (x 'size 0))
    ((list? x)   (length x))
    ((vector? x) (vector-length x))
    ((string? x) (string-length x))
    ((dict? x)   (length (dict-keys x)))
    ((or (is-a? x Sequential) (is-a? x ModuleList)) (x 'length))
    (else (error "py-len: unsupported type:" (type-of x)))))

(define (py-ref x idx)
  "Polymorphic Python `x[idx]` (supports negative indices) for tensors, lists, vectors, strings, dicts, and ModuleList/Sequential."
  (cond
    ((tensor? x)
     (let* ((n (x 'size 0))
            (i (if (and (integer? idx) (< idx 0)) (+ n idx) idx)))
       (if (integer? i)
           (x 'select 0 i)
           (x 'index-select 0 i))))
    ((dict? x)   (dict-ref x idx))
    ((list? x)
     (let* ((n (length x))
            (i (if (< idx 0) (+ n idx) idx)))
       (list-ref x i)))
    ((vector? x)
     (let* ((n (vector-length x))
            (i (if (< idx 0) (+ n idx) idx)))
       (vector-ref x i)))
    ((string? x)
     (let* ((n (string-length x))
            (i (if (< idx 0) (+ n idx) idx)))
       (substring x i (+ i 1))))
    ((or (is-a? x Sequential) (is-a? x ModuleList))
     (let* ((n (x 'length))
            (i (if (< idx 0) (+ n idx) idx)))
       (x 'ref i)))
    (else (error "py-ref: unsupported container:" (type-of x)))))

(define (py-set! x idx val)
  "Polymorphic Python `x[idx] = val` for dicts, vectors, and tensors."
  (cond
    ((dict? x)   (dict-set! x idx val))
    ((vector? x)
     (let* ((n (vector-length x))
            (i (if (< idx 0) (+ n idx) idx)))
       (vector-set! x i val)))
    ((tensor? x)
     (if (integer? idx)
         (let* ((n (x 'size 0))
                (i (if (< idx 0) (+ n idx) idx))
                (row (x 'select 0 i)))
           (if (tensor? val)
               (row 'copy! val)
               (row 'fill! val)))
         (x 'set! idx val)))
    (else (error "py-set!: unsupported container:" (type-of x)))))

(define (py-iter x)
  "Convert a Python iterable (list, vector, tensor, dict, ModuleList/Sequential, string) into a Scheme list."
  (cond
    ((list? x)   x)
    ((vector? x) (vector->list x))
    ((dict? x)   (dict-keys x))
    ((is-a? x Sequential) (field x 'layers))
    ((is-a? x ModuleList) (field x 'modules))
    ((tensor? x)
     (let ((n (x 'size 0)) (acc '()))
       (for* (i 0 n) (setq acc (cons (x 'select 0 i) acc)))
       (reverse acc)))
    ((string? x)
     (let ((n (string-length x)) (acc '()))
       (for* (i 0 n) (setq acc (cons (substring x i (+ i 1)) acc)))
       (reverse acc)))
    (else (error "py-iter: not iterable:" (type-of x)))))

(define (py-range . args)
  "Python `range(stop)`, `range(start, stop)`, or `range(start, stop, step)` returning a list."
  (let* ((nargs (length args))
         (start (if (= nargs 1) 0 (car args)))
         (stop  (if (= nargs 1) (car args) (cadr args)))
         (step  (if (= nargs 3) (caddr args) 1))
         (acc   '()))
    (when (= step 0) (error "py-range: step must not be 0"))
    (let loop ((i start))
      (if (if (> step 0) (< i stop) (> i stop))
          (begin (setq acc (cons i acc)) (loop (+ i step)))
          (reverse acc)))))

(define (py-enumerate xs . rest)
  "Python `enumerate(xs, start=0)` returning list of `(index element)` pairs."
  (let ((start (if (null? rest) 0 (car rest)))
        (items (py-iter xs))
        (acc   '()))
    (let loop ((i start) (ls items))
      (if (null? ls)
          (reverse acc)
          (begin
            (setq acc (cons (list i (car ls)) acc))
            (loop (+ i 1) (cdr ls)))))))

(define (py-zip . seqs)
  "Python `zip(a, b, ...)` returning list of tuples (lists) up to shortest sequence."
  (let ((lists (map py-iter seqs)))
    (if (null? lists)
        '()
        (let loop ((cur lists) (acc '()))
          (if (let any-null? ((ls cur))
                (cond ((null? ls) #f)
                      ((null? (car ls)) #t)
                      (else (any-null? (cdr ls)))))
              (reverse acc)
              (loop (map cdr cur) (cons (map car cur) acc)))))))

(define (py-in? item container)
  "Python `item in container` for lists, dicts, strings, and vectors."
  (cond
    ((dict? container)   (dict-has? container item))
    ((list? container)   (if (member item container) #t #f))
    ((vector? container) (if (member item (vector->list container)) #t #f))
    ((string? container) (string-contains? container item))
    (else #f)))

(define (py-dict . kvs)
  "Create a dict from alternating `key val ...` arguments."
  (let ((d (make-dict)))
    (let loop ((xs kvs))
      (when (and (pair? xs) (pair? (cdr xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (py-int x)
  (cond
    ((tensor? x)  (inexact->exact (truncate (x 'item))))
    ((boolean? x) (if x 1 0))
    ((string? x)  (inexact->exact (truncate (string->number x))))
    (else         (inexact->exact (truncate x)))))

(define (py-float x)
  (cond
    ((tensor? x)  (exact->inexact (x 'item)))
    ((boolean? x) (if x 1.0 0.0))
    ((string? x)  (exact->inexact (string->number x)))
    (else         (exact->inexact x))))

(define (py-bool x)
  (cond
    ((not x)      #f)
    ((number? x)  (not (= x 0)))
    ((string? x)  (> (string-length x) 0))
    ((list? x)    (not (null? x)))
    ((vector? x)  (> (vector-length x) 0))
    ((dict? x)    (> (length (dict-keys x)) 0))
    ((tensor? x)  (not (= (x 'item) 0)))
    (else         #t)))

(define (py-str x)
  (cond
    ((string? x) x)
    ((symbol? x) (symbol->string x))
    ((number? x) (number->string x))
    ((boolean? x) (if x "True" "False"))
    (else (format "~a" x))))

(define (py-sum xs . rest)
  "Python `sum(xs, start=0)`."
  (let ((init (if (null? rest) 0 (car rest))))
    (fold-left + init (py-iter xs))))

(define (py-fmt-fixed x digits)
  "Format number `x` to `digits` decimal places (used by Python f-strings like `{x:.4f}`)."
  (let* ((v     (if (tensor? x) (x 'item) (exact->inexact x)))
         (scale (** 10.0 digits))
         (r     (/ (round (* v scale)) scale)))
    (format "~a" r)))

;; ==================== 2. Early Return & Loop Break Support ====================

(define %py-ret-stack '())

(define (py-return val)
  "Unwind to the enclosing `py-with-return` block with `val`."
  (setq %py-ret-stack (cons val %py-ret-stack))
  (error "%PY_RETURN%"))

(define (py-with-return thunk)
  "Execute `(thunk)` catching any early `(py-return val)`."
  (try
    (thunk)
    (catch e
      (if (and (string? e) (string-contains? e "%PY_RETURN%"))
          (let ((v (car %py-ret-stack)))
            (setq %py-ret-stack (cdr %py-ret-stack))
            v)
          (error e)))))

(define (py-break)
  "Unwind to the enclosing `py-with-break` loop."
  (error "%PY_BREAK%"))

(define (py-with-break thunk)
  "Execute `(thunk)` catching `(py-break)`."
  (try
    (thunk)
    (catch e
      (if (and (string? e) (string-contains? e "%PY_BREAK%"))
          '()
          (error e)))))

;; ==================== 3. Polymorphic PyTorch Helpers ====================

(define (py-zero-grad! obj)
  "Polymorphic `obj.zero_grad()` working for both Optimizers and Modules/Tensors."
  (cond
    ((eq? (type-of obj) 'optimizer) (optim-zero-grad! obj))
    ((tensor? obj)                  (obj 'zero-grad!))
    ((eq? (type-of obj) 'instance)  (obj 'zero-grad!))
    (else (error "py-zero-grad!: unsupported object:" (type-of obj)))))

(define (py-step! obj)
  "Polymorphic `obj.step()` for Optimizers (and Schedulers)."
  (if (eq? (type-of obj) 'optimizer)
      (optim-step! obj)
      (obj 'step!)))

(define (py-to obj target)
  "Polymorphic `.to(device_or_dtype)` for Tensors and Modules."
  (cond
    ((tensor? obj)      (obj 'to target))
    ((is-a? obj Module) (obj 'to! target))
    (else               (obj 'to target))))

(define (py-param t . rest)
  "Equivalent of `nn.Parameter(data, requires_grad=True)`."
  (let ((rg (if (null? rest) #t (car rest))))
    (tensor-requires-grad! (t 'detach) rg)))

;; ==================== 4. Callable PyTorch Criterion Classes ====================

(define-class MSELoss (Module)
  "Callable PyTorch-compatible `nn.MSELoss`."
  (method (forward pred target) (nn-mse-loss pred target)))

(define-class CrossEntropyLoss (Module)
  "Callable PyTorch-compatible `nn.CrossEntropyLoss`."
  (method (forward logits target) (nn-cross-entropy logits target)))

(define-class L1Loss (Module)
  "Callable PyTorch-compatible `nn.L1Loss`."
  (method (forward pred target) (nn-l1-loss pred target)))

(define-class SmoothL1Loss (Module)
  "Callable PyTorch-compatible `nn.SmoothL1Loss`."
  (method (forward pred target) (nn-smooth-l1-loss pred target)))

(define-class NLLLoss (Module)
  "Callable PyTorch-compatible `nn.NLLLoss`."
  (method (forward log-probs target) (nn-nll-loss log-probs target)))

(define-class BCELoss (Module)
  "Callable PyTorch-compatible `nn.BCELoss`."
  (method (forward pred target) (nn-bce-loss pred target)))

(define-class BCEWithLogitsLoss (Module)
  "Callable PyTorch-compatible `nn.BCEWithLogitsLoss`."
  (method (forward logits target) (nn-bce-with-logits-loss logits target)))

(define-class KLDivLoss (Module)
  "Callable PyTorch-compatible `nn.KLDivLoss`."
  (method (forward input target) (nn-kl-div-loss input target)))

;; ==================== 5. Safetensors Weight Loader Helper ====================

(define (py-load-field-weights! target-obj sd prefix)
  "Recursively copy matching `<prefix>.weight`, `<prefix>.bias`, `<prefix>.running_mean`, `<prefix>.running_var` tensors from safetensors dict `sd`."
  (no-grad
    (define (try-copy! field-sym key)
      (when (dict-has? sd key)
        (let ((dst (field target-obj field-sym)))
          (when (tensor? dst)
            (dst 'copy! ((dict-ref sd key) 'to (dst 'device)))))))
    (cond
      ((or (is-a? target-obj Linear) (is-a? target-obj Conv1d)
           (is-a? target-obj Conv2d) (is-a? target-obj Conv3d)
           (is-a? target-obj ConvTranspose2d) (is-a? target-obj LayerNorm)
           (is-a? target-obj GroupNorm))
       (try-copy! 'weight (string-append prefix ".weight"))
       (try-copy! 'bias   (string-append prefix ".bias")))
      ((is-a? target-obj Embedding)
       (try-copy! 'weight (string-append prefix ".weight")))
      ((is-a? target-obj RMSNorm)
       (try-copy! 'weight (string-append prefix ".weight")))
      ((is-a? target-obj BatchNorm2d)
       (try-copy! 'weight       (string-append prefix ".weight"))
       (try-copy! 'bias         (string-append prefix ".bias"))
       (try-copy! 'running-mean (string-append prefix ".running_mean"))
       (try-copy! 'running-var  (string-append prefix ".running_var")))
      ((or (is-a? target-obj Sequential) (is-a? target-obj ModuleList))
       (let ((ms (target-obj 'submodules)))
         (let loop ((i 0) (xs ms))
           (when (pair? xs)
             (py-load-field-weights! (car xs) sd (format "~a.~a" prefix i))
             (loop (+ i 1) (cdr xs))))))
      (else #f)))
  target-obj)
