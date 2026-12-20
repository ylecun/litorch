;; ============================================================================
;; packages/jepa/state.scm — Multi-Modal Spatiotemporal `State` Container
;; ============================================================================
;;
;; A `State` holds user-defined named modalities (e.g. 'video, 'audio, 'proprio,
;; 'touch, 'text, 'action, 'mask, 'latent, ...).
;;
;; Canonical tensor layout per modality:
;;   [Batch, Sequence, Channels, Height, Width]  (5D: B x T x C x H x W)
;;
;; Lower-rank tensors passed to `State` are promoted cleanly to 5D:
;;   - [B, C]          -> [B, 1, C, 1, 1]   (single-step vector)
;;   - [B, T, C]       -> [B, T, C, 1, 1]   (vector sequence)
;;   - [B, C, H, W]    -> [B, 1, C, H, W]   (single image / spatial grid)
;;   - [B, T, C, H, W] -> [B, T, C, H, W]   (video / spatiotemporal map)
;;
;; All modality fields inside a `State` share the same Batch size `B`, Sequence
;; length `T`, and sampling `period` (`dt`, default 1.0).

(define (%state-to-5d t)
  "Promote a 2D/3D/4D tensor to canonical 5D `[B, T, C, H, W]` (leaves 5D unchanged)."
  (unless (tensor? t)
    (error "State: modality value must be a Tensor, got" t))
  (let ((nd (t 'ndim)))
    (cond
      ((= nd 5) t)
      ((= nd 4) (t 'unsqueeze 1))                         ;; [B, C, H, W] -> [B, 1, C, H, W]
      ((= nd 3) ((t 'unsqueeze 3) 'unsqueeze 4))          ;; [B, T, C]    -> [B, T, C, 1, 1]
      ((= nd 2) (((t 'unsqueeze 1) 'unsqueeze 3) 'unsqueeze 4)) ;; [B, C] -> [B, 1, C, 1, 1]
      ((= nd 1) ((((t 'unsqueeze 0) 'unsqueeze 1) 'unsqueeze 3) 'unsqueeze 4))
      (else (error "State: expected tensor with ndim <= 5, got shape" (t 'shape))))))

(define (%state-key->str k)
  (if (symbol? k) (symbol->string k) k))

(define (%state-key->sym k)
  (if (symbol? k) k (string->symbol k)))

(define-class State ()
  "Multi-modal spatiotemporal State container with user-defined modality fields.
Every modality holds a canonical 5D PyTorch Tensor `[B, T, C, H, W]`, and all
modalities in a `State` share the same batch size `B`, sequence length `T`,
and temporal sampling `period` (default 1.0).

Usage:
  (define x (State 'video vid-tensor 'proprio prop-tensor 'period 0.05))
  (x 'get 'video)                ; -> [B, T, C, H, W]
  (x 'modalities)                ; -> '(proprio video)
  (x 'batch-size)                ; -> B
  (x 'seq-len)                   ; -> T
  (x 'period)                    ; -> 0.05
  (x 'slice-time 2 6)            ; -> new State covering timesteps [2, 6)
  (x 'cat-time x2)               ; -> new State concatenated along time dim 1"
  (fields data
          (period 1.0)
          (batch-size 0)
          (seq-len 0))

  (constructor args
    (setq data (make-dict) period 1.0 batch-size 0 seq-len 0)
    ;; Support (State existing-dict ['period dt]) OR (State 'k1 t1 'k2 t2 ... ['period dt])
    (let ((pairs
            (if (and (= (length args) 1) (dict? (car args)))
                (let ((d (car args)))
                  (let lp ((ks (dict-keys d)) (acc '()))
                    (if (null? ks) acc
                        (lp (cdr ks) (cons (cons (%state-key->sym (car ks)) (dict-ref d (car ks))) acc)))))
                (let lp ((xs args) (acc '()))
                  (cond
                    ((null? xs) (reverse acc))
                    ((null? (cdr xs)) (error "State: expected key/value pairs, trailing arg" (car xs)))
                    (else (lp (cddr xs) (cons (cons (%state-key->sym (car xs)) (cadr xs)) acc))))))))
      (for-each
        (lambda (kv)
          (let ((k (car kv)) (v (cdr kv)))
            (if (eq? k 'period)
                (setq period (exact->inexact v))
                (self 'set! k v))))
        pairs)))

  (method (set! name t)
    "Set modality `name` (symbol or string) to tensor `t` (auto-promoted to `[B, T, C, H, W]`).
Validates that batch size `B` and sequence length `T` match existing modalities."
    (let* ((k  (%state-key->str name))
           (t5 (%state-to-5d t))
           (B  (t5 'size 0))
           (T  (t5 'size 1)))
      (if (= batch-size 0)
          (setq batch-size B seq-len T)
          (begin
            (unless (= B batch-size)
              (error (format "State: modality '~a batch size ~a != existing batch size ~a" k B batch-size)))
            (unless (= T seq-len)
              (error (format "State: modality '~a sequence length ~a != existing sequence length ~a" k T seq-len)))))
      (dict-set! data k t5)
      self))

  (method (get name . rest)
    "Retrieve 5D tensor `[B, T, C, H, W]` for modality `name` (optional default if missing)."
    (let ((k (%state-key->str name)))
      (if (dict-has? data k)
          (dict-ref data k)
          (if (pair? rest)
              (car rest)
              (error (format "State: missing modality '~a (available: ~a)" k (self 'modalities)))))))

  (method (has? name)
    (dict-has? data (%state-key->str name)))

  (method (modalities)
    "Return sorted list of modality name symbols present in this State."
    (map string->symbol (dict-keys data)))

  (method (num-modalities)
    (length (dict-keys data)))

  (method (shape name)
    ((self 'get name) 'shape))

  (method (device)
    (let ((ks (dict-keys data)))
      (if (null? ks) 'cpu ((dict-ref data (car ks)) 'device))))

  (method (dtype)
    (let ((ks (dict-keys data)))
      (if (null? ks) 'float32 ((dict-ref data (car ks)) 'dtype))))

  (method (empty?)
    (null? (dict-keys data)))

  (method (map-tensors fn)
    "Return a new `State` with `(fn modality-sym tensor)` applied to every modality (preserving `period`)."
    (let ((ns (State 'period period)))
      (for-each
        (lambda (k)
          (ns 'set! k (fn (string->symbol k) (dict-ref data k))))
        (dict-keys data))
      ns))

  (method (slice-time start end)
    "Slice every modality along the Sequence dimension 1 to `[start, end)`."
    (self 'map-tensors (lambda (_ t) (t 'slice 1 start end))))

  (method (step-at t-idx)
    "Return a length-1 `State` containing timestep `t-idx` across all modalities."
    (self 'slice-time t-idx (+ t-idx 1)))

  (method (last-step)
    "Return a length-1 `State` containing the final timestep `T-1`."
    (self 'slice-time (- seq-len 1) seq-len))

  (method (cat-time other)
    "Concatenate `self` and `other` along Sequence dimension 1 across all shared modalities."
    (let ((ns (State 'period period)))
      (for-each
        (lambda (k)
          (let ((t1 (dict-ref data k))
                (t2 (other 'get k)))
            (ns 'set! k (tensor-cat (list t1 t2) 1))))
        (dict-keys data))
      ns))

  (method (cat-batch other)
    "Concatenate `self` and `other` along Batch dimension 0 across all modalities."
    (let ((ns (State 'period period)))
      (for-each
        (lambda (k)
          (let ((t1 (dict-ref data k))
                (t2 (other 'get k)))
            (ns 'set! k (tensor-cat (list t1 t2) 0))))
        (dict-keys data))
      ns))

  (method (repeat-batch factor)
    "Expand each batch element `factor` times (`[B, T, C, H, W]` -> `[B*factor, T, C, H, W]`),
used by population-based inference procedures such as CEM."
    (self 'map-tensors
      (lambda (_ t)
        (let ((sh (t 'shape)))
          (((t 'unsqueeze 1) 'expand (cons batch-size (cons factor (cdr sh))))
           'reshape (cons (* batch-size factor) (cdr sh)))))))

  (method (detach)
    (self 'map-tensors (lambda (_ t) (t 'detach))))

  (method (clone)
    (self 'map-tensors (lambda (_ t) (t 'clone))))

  (method (to dev)
    (self 'map-tensors (lambda (_ t) (t 'to dev))))

  (method (requires-grad! flag)
    (self 'map-tensors (lambda (_ t) (tensor-requires-grad! t flag))))

  (method (add other)
    "Element-wise addition of two compatible States (or State + scalar)."
    (if (is-a? other State)
        (self 'map-tensors (lambda (k t) (t 'add (other 'get k))))
        (self 'map-tensors (lambda (_ t) (t 'add other)))))

  (method (sub other)
    (if (is-a? other State)
        (self 'map-tensors (lambda (k t) (t 'sub (other 'get k))))
        (self 'map-tensors (lambda (_ t) (t 'sub other)))))

  (method (mul other)
    (if (is-a? other State)
        (self 'map-tensors (lambda (k t) (t 'mul (other 'get k))))
        (self 'map-tensors (lambda (_ t) (t 'mul other)))))

  (method (flatten-vector)
    "Flatten all modalities into a single `[B, D_total]` tensor (ordered by `(modalities)`)."
    (let ((parts (map (lambda (k) ((dict-ref data k) 'reshape (list batch-size -1)))
                      (dict-keys data))))
      (if (= (length parts) 1) (car parts) (tensor-cat parts 1))))

  (method (total-numel-per-batch)
    (let ((acc 0))
      (for-each
        (lambda (k)
          (let ((sh (cdr ((dict-ref data k) 'shape))))
            (set! acc (+ acc (apply * sh)))))
        (dict-keys data))
      acc)))

(define (make-state . args)
  "Convenience constructor alias for `(State ...)`."
  (apply State args))

(define (state-from-flat template vec)
  "Reconstruct a `State` with the exact modalities, shapes, and period of `template`
from a flattened `[B', D_total]` tensor `vec` (supports new batch size `B'`, e.g. `B*P` in CEM!)."
  (let* ((B   (vec 'size 0))
         (ns  (State 'period (field template 'period)))
         (ks  (dict-keys (field template 'data)))
         (off 0))
    (for-each
      (lambda (k)
        (let* ((orig-sh (cdr ((template 'get k) 'shape))) ;; (T C H W)
               (sz      (apply * orig-sh))
               (sl      (vec 'slice 1 off (+ off sz))))
          (ns 'set! k (sl 'reshape (cons B orig-sh)))
          (set! off (+ off sz))))
      ks)
    ns))

(define (ensure-state x . rest)
  "If `x` is already a `State`, return it; if a raw `Tensor`, wrap it under modality `default-key` (default `'x`)."
  (cond
    ((is-a? x State) x)
    ((tensor? x)
     (let ((k (if (pair? rest) (car rest) 'x)))
       (State k x)))
    ((not x) #f)
    (else (error "ensure-state: expected State, Tensor, or #f, got" x))))

(define (state-cat-time states)
  "Concatenate a non-empty list of `State` objects along the Sequence dimension 1."
  (let loop ((ss (cdr states)) (acc (car states)))
    (if (null? ss)
        acc
        (loop (cdr ss) (acc 'cat-time (car ss))))))
