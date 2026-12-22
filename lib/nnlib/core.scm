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
;; Module Base Class
;; ============================================================================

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
    (apply send self 'forward args))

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

  (method (zero-grad!)
    "Zero accumulated gradients on all parameters of this module."
    (for-each (lambda (p) (p 'zero-grad!)) (self 'parameters))
    self)

  (method (reset-parameters!)
    "Reset parameters recursively across all submodules (leaf layers override this)."
    (for-each (lambda (m) (m 'reset-parameters!)) (self 'submodules))
    self)

  (method (save-weights! dir)
    "Save all parameter tensors in deterministic order into directory `dir` via `tensor-save`."
    (mkdir-p dir)
    (let loop ((i 0) (ps (self 'parameters)))
      (when (not (null? ps))
        (tensor-save ((car ps) 'to 'cpu) (format "~a/param_~a.pt" dir i))
        (loop (+ i 1) (cdr ps))))
    #t)

  (method (load-weights! dir)
    "Load saved parameter tensors from directory `dir` in place via `tensor-load`."
    (no-grad
      (let loop ((i 0) (ps (self 'parameters)))
        (when (not (null? ps))
          (let* ((p (car ps))
                 (loaded (tensor-load (format "~a/param_~a.pt" dir i))))
            (p 'copy! (loaded 'to (p 'device))))
          (loop (+ i 1) (cdr ps)))))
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
