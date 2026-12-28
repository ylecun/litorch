;; lib/nnlib/core.scm — Core Module Protocol & Composable Containers
;;
;; Provides the base `Module` class plus standard containers:
;;   Module, Sequential, ModuleList, Residual, Identity, Flatten

;; Keyword-option helper shared across nnlib constructors:
;; Extracts ('key val ...) pairs from a rest argument list.
(define (%nn-parse-opts args defaults)
  "Parse alternating ('key val ...) pairs into a dict initialized with `defaults` alist."
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs args))
      (when (not (null? xs))
        (when (null? (cdr xs))
          (error "nnlib option missing value:" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (%nn-leaf-tensor t dev)
  "Create a detached leaf tensor on `dev` with requires-grad=#t."
  (tensor-requires-grad! ((t 'detach) 'to dev) #t))

(define (%nn-pair val)
  "Normalize integer k -> (list k k), or keep 2-element list unchanged."
  (if (pair? val) val (list val val)))

(define (%nn-triple val)
  "Normalize integer k -> (list k k k), or keep 3-element list unchanged."
  (if (pair? val) val (list val val val)))

(define (%nn-param-tensor? v)
  "Return #t if `v` is a trainable leaf parameter tensor (`requires-grad?` and `is-leaf?`)."
  (and (tensor? v) (v 'requires-grad?) (v 'is-leaf?)))

(define (%nn-buffer-tensor? v)
  "Return #t if `v` is a non-gradient buffer tensor."
  (and (tensor? v) (not (v 'requires-grad?))))

(define (%nn-collect-own-params-val v acc)
  (cond
    ((%nn-param-tensor? v)
     (if (memq v acc) acc (cons v acc)))
    ((list? v)
     (fold-left (lambda (a el)
                  (if (%nn-param-tensor? el)
                      (if (memq el a) a (cons el a))
                      a))
                acc v))
    ((vector? v)
     (let ((n (vector-length v)))
       (let loop ((i 0) (a acc))
         (if (>= i n)
             a
             (let ((el (vector-ref v i)))
               (loop (+ i 1)
                     (if (and (%nn-param-tensor? el) (not (memq el a)))
                         (cons el a)
                         a)))))))
    (else acc)))

(define (%nn-module? v)
  "Return #t if `v` is a `Module` instance (including across isolated `nnlib` module namespaces)."
  (and (instance? v)
       (or (is-a? v Module)
           (and (has-field? v 'training?)
                (has-field? v 'device)
                (let ((ms (class-methods (class-of v))))
                  (and (memq 'own-parameters ms)
                       (memq 'submodules ms)))))))

(define (%nn-collect-submodules-val v self acc)
  (cond
    ((and (%nn-module? v) (not (eq? v self)))
     (if (memq v acc) acc (cons v acc)))
    ((list? v)
     (fold-left (lambda (a el)
                  (if (and (%nn-module? el) (not (eq? el self)) (not (memq el a)))
                      (cons el a)
                      a))
                acc v))
    ((vector? v)
     (let ((n (vector-length v)))
       (let loop ((i 0) (a acc))
         (if (>= i n)
             a
             (let ((el (vector-ref v i)))
               (loop (+ i 1)
                     (if (and (%nn-module? el) (not (eq? el self)) (not (memq el a)))
                         (cons el a)
                         a)))))))
    (else acc)))

(define (%nn-move-tensors-in-field! obj fname pred mover cache)
  (let ((v (field obj fname)))
    (define (move-one t)
      (let ((hit (assq t (car cache))))
        (if hit
            (cdr hit)
            (let ((nt (mover t)))
              (set-car! cache (cons (cons t nt) (car cache)))
              nt))))
    (cond
      ((pred v)
       (set-field! obj fname (move-one v)))
      ((list? v)
       (when (any pred v)
         (set-field! obj fname (map (lambda (el) (if (pred el) (move-one el) el)) v))))
      ((vector? v)
       (let ((n (vector-length v)))
         (let loop ((i 0))
           (when (< i n)
             (let ((el (vector-ref v i)))
               (when (pred el)
                 (vector-set! v i (move-one el))))
             (loop (+ i 1)))))))))

(define (%nn-walk-modules root fn)
  "Depth-first cycle-safe traversal over `root` and all reachable `(m 'submodules)`."
  (let ((visited '()))
    (define (visit m)
      (when (and (%nn-module? m) (not (memq m visited)))
        (set! visited (cons m visited))
        (fn m)
        (for-each visit (m 'submodules))))
    (visit root)))

;; ============================================================================
;; Optional Lazy Triton GPU Kernel Dispatch (Zero Overhead on CPU)
;; ============================================================================

(define *nn-use-triton* 'auto
  "Controls automatic Triton GPU kernel acceleration in `lib/nnlib` (`'auto` [default], `#t`, or `#f`).
When enabled and a GPU (`xpu`/`cuda`/`mps`) tensor enters `RMSNorm`, `LayerNorm`, `SwiGLUMLP`, or `GPT`,
`nnlib` lazily loads `packages/triton` (if `build/liblitorch_triton.so` is present) and runs AOT-compiled
fused GPU kernels.")

(define *nn-use-fp8* #f
  "Controls Hopper/Ada FP8 (`float8_e4m3fn` via `at::_scaled_mm`) acceleration in `nnlib` `Linear` & `GPT`.
Enable via `(nn-enable-fp8! #t)` or automatically via `(auto-tune-model ...)` on SM89+/SM90+ CUDA GPUs.")

(define %nn-triton-mod #f)
(define %nn-triton-checked? #f)
(define %nn-triton-rmsnorm-fn #f)
(define %nn-triton-fused-add-rmsnorm-fn #f)
(define %nn-triton-layernorm-fn #f)
(define %nn-triton-fused-add-layernorm-fn #f)
(define %nn-triton-tok-pos-embed-fn #f)
(define %nn-triton-swiglu-fn #f)
(define %nn-triton-swiglu-packed-fn #f)
(define %nn-triton-ce-fn #f)
(define %nn-triton-linear-ce-fn #f)
(define %nn-triton-fp8-linear-fn #f)

(define (%nn-gpu-tensor? t)
  (and (tensor? t)
       (let ((d (t 'device)))
         (or (eq? d 'xpu)
             (eq? d 'cuda)
             (eq? d 'mps)
             (let* ((s (symbol->string d))
                    (n (string-length s)))
               (or (and (>= n 4) (string=? (substring s 0 4) "xpu:"))
                   (and (>= n 5) (string=? (substring s 0 5) "cuda:"))
                   (and (>= n 4) (string=? (substring s 0 4) "mps:"))))))))

(define (%nn-ensure-triton!)
  (cond
    ((not *nn-use-triton*) #f)
    (%nn-triton-mod %nn-triton-mod)
    (%nn-triton-checked? #f)
    (else
     (set! %nn-triton-checked? #t)
     (let ((m (try (import-module "triton") (catch _ #f))))
       (if (and m (try ((module-ref m 'triton-available?)) (catch _ #f)))
           (begin
             (set! %nn-triton-mod m)
             (set! %nn-triton-rmsnorm-fn             (module-ref m 'triton-rmsnorm))
             (set! %nn-triton-fused-add-rmsnorm-fn   (module-ref m 'triton-fused-add-rmsnorm))
             (set! %nn-triton-layernorm-fn           (module-ref m 'triton-layernorm))
             (set! %nn-triton-fused-add-layernorm-fn (module-ref m 'triton-fused-add-layernorm))
             (set! %nn-triton-tok-pos-embed-fn       (module-ref m 'triton-tok-pos-embed))
             (set! %nn-triton-swiglu-fn              (module-ref m 'triton-swiglu))
             (set! %nn-triton-swiglu-packed-fn       (module-ref m 'triton-swiglu-packed))
             (set! %nn-triton-ce-fn                  (module-ref m 'triton-cross-entropy))
             (set! %nn-triton-linear-ce-fn           (module-ref m 'triton-linear-cross-entropy))
             (set! %nn-triton-fp8-linear-fn          (module-ref m 'triton-fp8-linear))
             m)
           #f)))))

(define (nn-enable-triton! . rest)
  "Enable or disable automatic Triton GPU kernel dispatch in `lib/nnlib`.
Usage: `(nn-enable-triton!)`, `(nn-enable-triton! #t)`, `(nn-enable-triton! #f)`, or `(nn-enable-triton! 'auto)`.
Returns `#t` if Triton GPU acceleration is active, `#f` otherwise."
  (let ((flag (if (pair? rest) (car rest) #t)))
    (set! *nn-use-triton* flag)
    (when flag (set! %nn-triton-checked? #f))
    (if flag (not (not (%nn-ensure-triton!))) #f)))

(define (nn-triton-active?)
  "Return `#t` if automatic Triton GPU kernel dispatch in `lib/nnlib` is enabled and available."
  (and (not (not *nn-use-triton*)) (not (not (%nn-ensure-triton!)))))

(define (nn-enable-fp8! . rest)
  "Enable or disable Hopper/Ada FP8 (`float8_e4m3fn`) Tensor-Core `Linear` acceleration in `lib/nnlib`.
Returns `#t` if FP8 GPU acceleration is active, `#f` otherwise."
  (let ((flag (if (pair? rest) (car rest) #t)))
    (if (and flag (try (torch-fp8-available?) (catch _ #f)) (%nn-ensure-triton!))
        (begin (set! *nn-use-fp8* #t) #t)
        (begin (set! *nn-use-fp8* #f) #f))))

(define (nn-fp8-active?)
  "Return `#t` if Hopper/Ada FP8 Tensor-Core acceleration is currently active in `lib/nnlib`."
  (and *nn-use-fp8* (try (torch-fp8-available?) (catch _ #f)) (not (not (%nn-ensure-triton!)))))

;; ============================================================================
;; Module Base Class
;; ============================================================================

(define *nn-forward-hook* #f
  "Optional forward-pass instrumentation hook `(lambda (mod args invoke-fn) ...)` used by `profile-model`.
When `#f` (default), `Module.call` dispatches directly to `forward` with zero hook overhead.")

(define-class Module ()
  "Base class for all neural network modules in `lib/nnlib`.
Automatically discovers direct trainable leaf parameter tensors (`requires-grad?` + `is-leaf?`),
non-gradient tensor buffers, and child `Module` instances stored in declared fields (directly or
inside lists/vectors), with identity deduplication and cycle safety.
Subclasses only need to override `(forward x ...)`; `(own-parameters)`, `(submodules)`,
`(move-own-parameters! dev)`, and `(move-buffers! dev)` remain optional override hooks for
custom behavior (e.g. excluding frozen EMA target networks).
Supports callable syntax `(mod x ...)`, recursive `(train!)` / `(eval!)`,
`(to! device)`, `(parameters)`, `(num-parameters)`, `(zero-grad!)`,
`(reset-parameters!)`, `(save-weights! prefix)`, and `(load-weights! prefix)`."
  (fields (training? #t) (device 'cpu))

  (method (call . args)
    "Callable object protocol: `(mod x ...)` invokes `(mod 'forward x ...)`."
    (if *nn-forward-hook*
        (*nn-forward-hook* self args (lambda () (apply send self 'forward args)))
        (apply send self 'forward args)))

  (method (forward x)
    "Default forward pass (identity); override in subclasses."
    x)

  (method (own-parameters)
    "Return direct trainable leaf parameter tensors owned by this module (excluding submodules).
Default implementation automatically inspects declared fields in declaration order."
    (let ((fnames (class-fields (class-of self))))
      (reverse
        (fold-left (lambda (acc f)
                     (if (or (eq? f 'training?) (eq? f 'device))
                         acc
                         (%nn-collect-own-params-val (field self f) acc)))
                   '() fnames))))

  (method (submodules)
    "Return direct child `Module` instances owned by this module.
Default implementation automatically inspects declared fields in declaration order."
    (let ((fnames (class-fields (class-of self))))
      (reverse
        (fold-left (lambda (acc f)
                     (if (or (eq? f 'training?) (eq? f 'device))
                         acc
                         (%nn-collect-submodules-val (field self f) self acc)))
                   '() fnames))))

  (method (parameters)
    "Recursively collect all unique trainable parameter tensors from this module and its submodules."
    (let ((acc '()))
      (%nn-walk-modules self
        (lambda (m)
          (for-each (lambda (p)
                      (when (and (tensor? p) (not (memq p acc)))
                        (set! acc (cons p acc))))
                    (m 'own-parameters))))
      (reverse acc)))

  (method (num-parameters)
    "Return total scalar count of trainable parameters across this module and all submodules."
    (fold-left (lambda (acc p) (+ acc (p 'numel))) 0 (self 'parameters)))

  (method (train!)
    "Set training mode (`training? = #t`) recursively on this module and all submodules."
    (%nn-walk-modules self
      (lambda (m)
        (set-field! m 'training? #t)))
    self)

  (method (eval!)
    "Set evaluation mode (`training? = #f`) recursively on this module and all submodules."
    (%nn-walk-modules self
      (lambda (m)
        (set-field! m 'training? #f)))
    self)

  (method (move-own-parameters! dev)
    "Move direct trainable leaf parameter tensors owned by this module to `dev`.
Default implementation automatically moves discovered parameter fields while preserving weight tying."
    (let ((cache (list '())))
      (for-each (lambda (f)
                  (unless (or (eq? f 'training?) (eq? f 'device))
                    (%nn-move-tensors-in-field! self f %nn-param-tensor?
                                                (lambda (t) (%nn-leaf-tensor t dev))
                                                cache)))
                (class-fields (class-of self))))
    self)

  (method (move-buffers! dev)
    "Move direct non-gradient buffer tensors owned by this module to `dev`.
Default implementation automatically moves discovered non-grad tensor fields."
    (let ((cache (list '())))
      (for-each (lambda (f)
                  (unless (or (eq? f 'training?) (eq? f 'device))
                    (%nn-move-tensors-in-field! self f %nn-buffer-tensor?
                                                (lambda (t) (t 'to dev))
                                                cache)))
                (class-fields (class-of self))))
    self)

  (method (to! dev)
    "Move all parameters and buffers recursively to `dev` ('cpu, 'xpu, 'cuda, 'mps)."
    (%nn-walk-modules self
      (lambda (m)
        (set-field! m 'device dev)
        (m 'move-own-parameters! dev)
        (m 'move-buffers! dev)))
    self)

  (method (to-dtype! dt)
    "Cast floating-point parameters and non-BatchNorm floating-point buffers recursively to `dt`
(`'float32`, `'bfloat16`, `'float16`), preserving weight tying across submodules and keeping
`BatchNorm1d`/`BatchNorm2d` affine parameters & running statistics in `float32` for stability.
When paired with `optim-adamw` / `optim-adam`, `bfloat16`/`float16` parameters automatically
maintain `float32` master weights in C++!"
    (let ((param-cache (list '()))
          (buf-cache   (list '())))
      (%nn-walk-modules self
        (lambda (m)
          (unless (memq (class-name (class-of m)) '(BatchNorm1d BatchNorm2d))
            (for-each
              (lambda (f)
                (unless (or (eq? f 'training?) (eq? f 'device))
                  (%nn-move-tensors-in-field!
                    m f %nn-param-tensor?
                    (lambda (t)
                      (if (and (memq (t 'dtype) '(float32 float64 float16 bfloat16))
                               (not (eq? (t 'dtype) dt)))
                          (%nn-leaf-tensor (t 'to dt) (t 'device))
                          t))
                    param-cache)
                  (%nn-move-tensors-in-field!
                    m f %nn-buffer-tensor?
                    (lambda (t)
                      (if (and (memq (t 'dtype) '(float32 float64 float16 bfloat16))
                               (not (eq? (t 'dtype) dt)))
                          (t 'to dt)
                          t))
                    buf-cache)))
              (class-fields (class-of m)))))))
    self)

  (method (zero-grad!)
    "Zero accumulated gradients on all parameters of this module."
    (for-each (lambda (p) (p 'zero-grad!)) (self 'parameters))
    self)

  (method (reset-parameters!)
    "Reset parameters recursively across all submodules (leaf layers override this)."
    (for-each (lambda (m) (m 'reset-parameters!)) (self 'submodules))
    self)

  (method (state-dict)
    "Return a dict mapping deterministic dotted parameter & buffer names (e.g. \"conv1.weight\",
\"bn1.running-mean\", \"layers.0.weight\") to live tensors across this module and all submodules."
    (let ((sd (make-dict))
          (visited '()))
      (define (state-tensor? v)
        (or (%nn-param-tensor? v) (%nn-buffer-tensor? v)))
      (define (walk m pfx)
        (when (and (%nn-module? m) (not (memq m visited)))
          (set! visited (cons m visited))
          (for-each
            (lambda (f)
              (unless (or (eq? f 'training?) (eq? f 'device))
                (let* ((v   (field m f))
                       (fn  (symbol->string f))
                       (key (if (= (string-length pfx) 0) fn (string-append pfx "." fn))))
                  (cond
                    ((state-tensor? v)
                     (dict-set! sd key v))
                    ((%nn-module? v)
                     (walk v key))
                    ((list? v)
                     (let loop ((xs v) (idx 0))
                       (when (pair? xs)
                         (let ((el   (car xs))
                               (ekey (string-append key "." (number->string idx))))
                           (cond ((state-tensor? el) (dict-set! sd ekey el))
                                 ((%nn-module? el)   (walk el ekey))))
                         (loop (cdr xs) (+ idx 1)))))
                    ((vector? v)
                     (let ((n (vector-length v)))
                       (let loop ((idx 0))
                         (when (< idx n)
                           (let ((el   (vector-ref v idx))
                                 (ekey (string-append key "." (number->string idx))))
                             (cond ((state-tensor? el) (dict-set! sd ekey el))
                                   ((%nn-module? el)   (walk el ekey))))
                           (loop (+ idx 1))))))))))
            (class-fields (class-of m)))))
      (walk self "")
      sd))

  (method (load-state-dict! sd . rest)
    "Load tensors from `sd` (a dict of string-key -> tensor, e.g. from `state-dict` or `safetensors-load`)
into this module's parameters and buffers in place. Optional `'strict #t|#f` (default `#t`)."
    (let* ((cfg     (%nn-parse-opts rest '((strict . #t))))
           (strict? (dict-ref cfg 'strict #t))
           (cur     (self 'state-dict))
           (missing '()))
      (no-grad
        (for-each
          (lambda (k)
            (let ((dst (dict-ref cur k)))
              (if (dict-has? sd k)
                  (let ((src (dict-ref sd k)))
                    (dst 'copy! ((src 'to (dst 'device)) 'to (dst 'dtype))))
                  (set! missing (cons k missing)))))
          (dict-keys cur)))
      (when (and strict? (pair? missing))
        (error "load-state-dict!: missing keys:" (reverse missing)))
      self))

  (method (save-weights! path . rest)
    "Save all parameters and buffers of this module as a single `.safetensors` file.
If `path` ends with \".safetensors\", writes directly to `path`; otherwise treats `path` as a
directory and writes `<path>/model.safetensors`. Optional 2nd arg: metadata dict."
    (let* ((meta   (if (pair? rest) (car rest) #f))
           (stfile (if (%path-ends-with? path ".safetensors")
                       path
                       (begin (mkdir-p path) (%path-join path "model.safetensors")))))
      (safetensors-save stfile (self 'state-dict) meta)
      #t))

  (method (load-weights! path . rest)
    "Load saved parameters and buffers from a `.safetensors` file, `<dir>/model.safetensors`,
or legacy `<dir>/param_*.pt` directory. Optional `'strict #t|#f`."
    (let* ((st-path (cond
                      ((%path-ends-with? path ".safetensors") path)
                      ((regular-file? (%path-join path "model.safetensors"))
                       (%path-join path "model.safetensors"))
                      (else #f))))
      (if st-path
          (apply send self 'load-state-dict! (safetensors-load st-path) rest)
          ;; Legacy fallback: directory of param_0.pt, param_1.pt, ...
          (no-grad
            (let loop ((i 0) (ps (self 'parameters)))
              (when (not (null? ps))
                (let* ((p (car ps))
                       (loaded (tensor-load (format "~a/param_~a.pt" path i))))
                  (p 'copy! (loaded 'to (p 'device))))
                (loop (+ i 1) (cdr ps)))))))
    self))

;; ============================================================================
;; Standard Structural Containers
;; ============================================================================

(define-class Sequential (Module)
  "Sequential container chaining modules in order: `(Sequential m1 m2 ...)` or `(Sequential (list m1 m2 ...))`."
  (fields (layers '()))
  (constructor args
    "Create a Sequential container from module arguments or a single list of modules."
    (if (and (= (length args) 1) (list? (car args)))
        (setq layers (car args))
        (setq layers args)))
  (method (append! mod)
    "Append a module to the end of the Sequential chain."
    (setq layers (append layers (list mod)))
    self)
  (method (length)
    "Return number of layers in this Sequential container."
    (length layers))
  (method (ref idx)
    "Return the layer at 0-based index `idx`."
    (list-ref layers idx))
  (method (submodules)
    layers)
  (method (forward x)
    (fold-left (lambda (acc layer) (layer acc)) x layers)))

(define-class ModuleList (Module)
  "Indexed list of child modules whose parameters, device, and train/eval mode are tracked automatically."
  (fields (modules '()))
  (constructor args
    "Create a ModuleList from module arguments or a single list of modules."
    (if (and (= (length args) 1) (list? (car args)))
        (setq modules (car args))
        (setq modules args)))
  (method (append! mod)
    "Append a module to the ModuleList."
    (setq modules (append modules (list mod)))
    self)
  (method (length) (length modules))
  (method (ref idx) (list-ref modules idx))
  (method (for-each fn) (for-each fn modules))
  (method (map fn) (map fn modules))
  (method (submodules) modules))

(define-class Residual (Module)
  "Residual skip-connection wrapper computing `x + inner(x)` or `shortcut(x) + inner(x)`."
  (fields inner shortcut)
  (constructor (inner-mod . rest)
    "Create `(Residual inner-module [shortcut-module])`."
    (setq inner inner-mod
          shortcut (if (null? rest) #f (car rest))))
  (method (submodules)
    (if shortcut (list inner shortcut) (list inner)))
  (method (forward x)
    (let ((skip (if shortcut (shortcut x) x)))
      (skip 'add (inner x)))))

(define-class Identity (Module)
  "No-op identity module returning its input tensor unchanged."
  (method (forward x) x))

(define-class Flatten (Module)
  "Flatten contiguous dimensions of a tensor: `(Flatten [start-dim=1] [end-dim=-1])`."
  (fields (start-dim 1) (end-dim -1))
  (constructor args
    (when (>= (length args) 1) (setq start-dim (car args)))
    (when (>= (length args) 2) (setq end-dim (cadr args))))
  (method (forward x)
    (x 'flatten start-dim end-dim)))
