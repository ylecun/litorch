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

;; ============================================================================
;; Module Base Class
;; ============================================================================

(define-class Module ()
  "Base class for all neural network modules in `lib/nnlib`.
Subclasses override `(forward x ...)` and either:
  - `(own-parameters)` / `(move-own-parameters! dev)` for leaf layers with weights, or
  - `(submodules)` for composite modules containing child `Module` instances.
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
    "Return direct trainable parameter tensors owned by this module (excluding submodules)."
    '())

  (method (submodules)
    "Return direct child `Module` instances owned by this module."
    '())

  (method (parameters)
    "Recursively collect all trainable parameter tensors from this module and its submodules."
    (append (self 'own-parameters)
            (apply append (map (lambda (m) (m 'parameters)) (self 'submodules)))))

  (method (num-parameters)
    "Return total scalar count of trainable parameters across this module and all submodules."
    (fold-left (lambda (acc p) (+ acc (p 'numel))) 0 (self 'parameters)))

  (method (train!)
    "Set training mode (`training? = #t`) recursively on this module and all submodules."
    (setq training? #t)
    (for-each (lambda (m) (m 'train!)) (self 'submodules))
    self)

  (method (eval!)
    "Set evaluation mode (`training? = #f`) recursively on this module and all submodules."
    (setq training? #f)
    (for-each (lambda (m) (m 'eval!)) (self 'submodules))
    self)

  (method (move-own-parameters! dev)
    "Hook overridden by leaf layers to move their own weight/bias tensors to `dev`."
    self)

  (method (move-buffers! dev)
    "Hook overridden by modules with non-parameter buffers (e.g. BatchNorm stats, pos-ids)."
    self)

  (method (to! dev)
    "Move all parameters and buffers recursively to `dev` ('cpu, 'xpu, 'cuda)."
    (setq device dev)
    (self 'move-own-parameters! dev)
    (self 'move-buffers! dev)
    (for-each (lambda (m) (m 'to! dev)) (self 'submodules))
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
