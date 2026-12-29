;; ============================================================================
;; packages/xla/module.scm — Generic `lib/nnlib` Module -> OpenXLA / PJRT Compiler
;; ============================================================================
;;
;; Lets users write ONE backend-agnostic neural network using standard `lib/nnlib`
;; (`Sequential`, `Residual`, `Linear`, `RMSNorm`, `LayerNorm`, `BatchNorm1d/2d`,
;; `MLP`, `SwiGLUMLP`, `MultiHeadAttention`, `CausalSelfAttention`,
;; `TransformerBlock`, `TransformerEncoderBlock`, activations, or custom modules
;; implementing `(method (xla-forward x-val lookup-tensor) ...)`) and compile it
;; directly to a whole-graph OpenXLA / PJRT executable (`xla-compile-module`).

(define (%xla-class-has-method? cls mname)
  (not (not (memq mname (class-methods cls)))))

(define (%xla-collect-module-tensors mod)
  "Collect all unique leaf parameter & running-stat buffer tensors referenced by `mod` in deterministic walk order."
  (let ((acc '()))
    (define (add-t! t)
      (when (and (tensor? t) (not (memq t acc)))
        (set! acc (cons t acc))))
    (define (visit m)
      (when (instance? m)
        (let* ((cls (class-of m))
               (cname (symbol->string (class-name cls))))
          (when (%xla-class-has-method? cls 'own-parameters)
            (for-each add-t! (m 'own-parameters)))
          (when (or (string=? cname "BatchNorm2d") (string=? cname "BatchNorm1d"))
            (add-t! (field m 'running-mean))
            (add-t! (field m 'running-var)))
          (when (%xla-class-has-method? cls 'submodules)
            (for-each visit (m 'submodules))))))
    (visit mod)
    (reverse acc)))

(define (%xla-lower-module mod node lookup-tensor)
  "Recursively lower an `nnlib` `Module` instance into typed XLA SSA IR nodes."
  (unless (instance? mod)
    (error "xla-compile-module: expected an nnlib Module instance, got" mod))
  (let* ((cls   (class-of mod))
         (cname (symbol->string (class-name cls))))
    (cond
      ;; User-defined custom XLA hook on any Module subclass:
      ;;   `(method (xla-forward x-node lookup-tensor) ...)`
      ((%xla-class-has-method? cls 'xla-forward)
       (mod 'xla-forward node lookup-tensor))

      ;; Containers & structural layers
      ((string=? cname "Sequential")
       (fold-left (lambda (cur layer) (%xla-lower-module layer cur lookup-tensor))
                  node
                  (field mod 'layers)))
      ((string=? cname "Residual")
       (let* ((inner    (field mod 'inner))
              (shortcut (field mod 'shortcut))
              (skip     (if shortcut (%xla-lower-module shortcut node lookup-tensor) node)))
         (xla-add skip (%xla-lower-module inner node lookup-tensor))))
      ((or (string=? cname "Identity") (string=? cname "Dropout"))
       node)
      ((string=? cname "Flatten")
       (let* ((sh (%xla-val-shape node))
              (rk (length sh))
              (sd (%xla-norm-axis (field mod 'start-dim) rk))
              (ed (%xla-norm-axis (field mod 'end-dim) rk))
              (pre (%xla-list-take sh sd))
              (mid (%xla-list-take (%xla-list-drop sh sd) (+ (- ed sd) 1)))
              (post (%xla-list-drop sh (+ ed 1)))
              (flat-d (let lp ((ds mid) (p 1))
                        (if (null? ds) p (lp (cdr ds) (* p (car ds)))))))
         (xla-reshape node (append pre (cons flat-d post)))))

      ;; Core parametric & normalization layers
      ((string=? cname "Linear")
       (let ((w (lookup-tensor (field mod 'weight)))
             (b (and (field mod 'use-bias) (lookup-tensor (field mod 'bias)))))
         (xla-linear node w b)))
      ((string=? cname "RMSNorm")
       (xla-rms-norm node (lookup-tensor (field mod 'weight)) (field mod 'eps)))
      ((string=? cname "LayerNorm")
       (xla-layer-norm node
                       (lookup-tensor (field mod 'weight))
                       (lookup-tensor (field mod 'bias))
                       (field mod 'eps)))
      ((or (string=? cname "BatchNorm1d") (string=? cname "BatchNorm2d"))
       (let* ((w   (lookup-tensor (field mod 'weight)))
              (b   (lookup-tensor (field mod 'bias)))
              (rm  (lookup-tensor (field mod 'running-mean)))
              (rv  (lookup-tensor (field mod 'running-var)))
              (eps (field mod 'eps))
              (c   (field mod 'num-features))
              (sh  (%xla-val-shape node))
              (rk  (length sh))
              (bsh (cons 1 (cons c (map (lambda (_) 1) (%xla-range 2 rk)))))
              (inv (xla-rsqrt (xla-add rv eps)))
              (sc  (xla-reshape (xla-mul w inv) bsh))
              (shf (xla-reshape (xla-sub b (xla-mul rm (xla-mul w inv))) bsh)))
         (xla-add (xla-mul node sc) shf)))

      ;; Activations
      ((string=? cname "ReLU")    (xla-relu node))
      ((string=? cname "GELU")    (xla-gelu node))
      ((string=? cname "SiLU")    (xla-silu node))
      ((string=? cname "Tanh")    (xla-tanh node))
      ((string=? cname "Sigmoid") (xla-sigmoid node))
      ((string=? cname "Softplus") (xla-softplus node))
      ((string=? cname "Softmax") (xla-softmax node (field mod 'dim)))
      ((string=? cname "LogSoftmax")
       (let* ((ax (field mod 'dim))
              (m  (xla-max node ax #t))
              (s  (xla-sub node m)))
         (xla-sub s (xla-log (xla-sum (xla-exp s) ax #t)))))
      ((string=? cname "LeakyReLU")
       (let ((sl (field mod 'negative-slope)))
         (xla-where (xla-ge node 0.0) node (xla-mul sl node))))
      ((string=? cname "ELU")
       (let ((al (field mod 'alpha)))
         (xla-where (xla-ge node 0.0) node (xla-mul al (xla-sub (xla-exp node) 1.0)))))

      ;; Composite Transformer & MLP blocks
      ((string=? cname "MLP")
       (let* ((h1 (%xla-lower-module (field mod 'c-fc) node lookup-tensor))
              (h2 (%xla-lower-module (field mod 'act) h1 lookup-tensor)))
         (%xla-lower-module (field mod 'c-proj) h2 lookup-tensor)))

      ((string=? cname "SwiGLUMLP")
       (if (has-field? mod 'w-gate-up)
           (let* ((gu    (%xla-lower-module (field mod 'w-gate-up) node lookup-tensor))
                  (parts (xla-chunk gu 2 -1))
                  (gated (xla-mul (xla-silu (car parts)) (cadr parts))))
             (%xla-lower-module (field mod 'w-down) gated lookup-tensor))
           (let* ((g (xla-silu (%xla-lower-module (field mod 'w-gate) node lookup-tensor)))
                  (u (%xla-lower-module (field mod 'w-up) node lookup-tensor)))
             (%xla-lower-module (field mod 'w-down) (xla-mul g u) lookup-tensor))))

      ((string=? cname "MultiHeadAttention")
       (let* ((sh  (%xla-val-shape node))
              (B   (car sh))
              (T   (cadr sh))
              (D   (field mod 'n-embd))
              (H   (field mod 'n-head))
              (Hd  (field mod 'head-dim))
              (q   (xla-transpose (xla-reshape (%xla-lower-module (field mod 'q-proj) node lookup-tensor)
                                               (list B T H Hd)) '(0 2 1 3)))
              (k   (xla-transpose (xla-reshape (%xla-lower-module (field mod 'k-proj) node lookup-tensor)
                                               (list B T H Hd)) '(0 2 1 3)))
              (v   (xla-transpose (xla-reshape (%xla-lower-module (field mod 'v-proj) node lookup-tensor)
                                               (list B T H Hd)) '(0 2 1 3)))
              (ctx (xla-reshape (xla-transpose (xla-sdpa q k v 'causal? #f) '(0 2 1 3))
                                (list B T D))))
         (%xla-lower-module (field mod 'out-proj) ctx lookup-tensor)))

      ((string=? cname "CausalSelfAttention")
       (let* ((sh  (%xla-val-shape node))
              (B   (car sh))
              (T   (cadr sh))
              (D   (field mod 'n-embd))
              (H   (field mod 'n-head))
              (Hd  (field mod 'head-dim))
              (qkv (%xla-lower-module (field mod 'c-attn) node lookup-tensor))
              (pts (xla-chunk qkv 3 -1))
              (q   (xla-transpose (xla-reshape (car pts)   (list B T H Hd)) '(0 2 1 3)))
              (k   (xla-transpose (xla-reshape (cadr pts)  (list B T H Hd)) '(0 2 1 3)))
              (v   (xla-transpose (xla-reshape (caddr pts) (list B T H Hd)) '(0 2 1 3)))
              (ctx (xla-reshape (xla-transpose (xla-sdpa q k v 'causal? #t) '(0 2 1 3))
                                (list B T D))))
         (%xla-lower-module (field mod 'c-proj) ctx lookup-tensor)))

      ((or (string=? cname "TransformerBlock")
           (string=? cname "TransformerEncoderBlock"))
       (let* ((a  (%xla-lower-module (field mod 'attn)
                                     (%xla-lower-module (field mod 'ln1) node lookup-tensor)
                                     lookup-tensor))
              (h1 (xla-add node a))
              (m  (%xla-lower-module (field mod 'mlp)
                                     (%xla-lower-module (field mod 'ln2) h1 lookup-tensor)
                                     lookup-tensor)))
         (xla-add h1 m)))

      (else
       (error (format "xla-compile-module: unsupported Module class '~a' — define `(method (xla-forward x lookup-tensor) ...)` on ~a to lower custom layers"
                      cname cname))))))

(define-class XlaModule ()
  "Callable OpenXLA / PJRT compiled wrapper around any generic `lib/nnlib` `Module`.
Keeps all module weights resident in PJRT device memory (`PJRT_Buffer`) across calls:
  - `(xla-mod x)` / `(xla-mod 'forward x)` — run compiled whole-graph forward pass
  - `(xla-mod 'value-and-grad x target [loss-fn])` — fused forward + loss + reverse-mode AD
  - `(xla-mod 'train-step! x target lr [loss-fn])` — 100% on-device fused forward + AD + SGD step
  - `(xla-mod 'sync-weights!)` — copy live `nnlib` PyTorch parameters -> PJRT device buffers
  - `(xla-mod 'push-weights!)` — copy PJRT device buffers -> live `nnlib` PyTorch parameters
  - `(xla-mod 'autograd)` — return PyTorch `autograd-function` callable for hybrid graphs
  - `(xla-mod 'stablehlo sample-x)` — return generated StableHLO MLIR text"
  (fields base-module all-tensors param-indices dev-bufs fwd-jit vag-cache step-cache mod-name)

  (constructor (mod . opts)
    (let ((nm "xla_module"))
      (let loop ((xs opts))
        (when (pair? xs)
          (when (eq? (car xs) 'name) (set! nm (cadr xs)))
          (loop (cddr xs))))
      (let* ((ts (%xla-collect-module-tensors mod))
             (ps (mod 'parameters))
             (pidxs (let loop ((i 0) (xs ts) (acc '()))
                      (if (null? xs)
                          (reverse acc)
                          (loop (+ i 1) (cdr xs)
                                (if (memq (car xs) ps) (cons i acc) acc)))))
             (trace-fwd
               (lambda all-args
                 (let ((x-val (car all-args))
                       (t-vals (cdr all-args)))
                   (define (lookup-tensor t)
                     (let lp ((ks ts) (vs t-vals))
                       (cond ((null? ks) (error "xla-compile-module: uncollected module tensor" t))
                             ((eq? (car ks) t) (car vs))
                             (else (lp (cdr ks) (cdr vs))))))
                   (%xla-lower-module mod x-val lookup-tensor)))))
        (setq base-module   mod
              all-tensors   ts
              param-indices pidxs
              dev-bufs      #f
              fwd-jit       (xla-jit trace-fwd 'name nm)
              vag-cache     (make-dict)
              step-cache    (make-dict)
              mod-name      nm))))

  (method (module) base-module)

  (method (ensure-buffers!)
    (unless dev-bufs
      (setq dev-bufs (map (lambda (t) (xla-device-put (tensor-detach t))) all-tensors)))
    dev-bufs)

  (method (sync-weights!)
    "Upload current `base-module` PyTorch parameter/buffer values to PJRT device memory."
    (when dev-bufs
      (xla-device-free! dev-bufs)
      (setq dev-bufs #f))
    (self 'ensure-buffers!)
    self)

  (method (push-weights!)
    "Copy PJRT device weight buffers back into `base-module`'s live `nnlib` PyTorch tensors."
    (when dev-bufs
      (let loop ((ts all-tensors) (bs dev-bufs))
        (when (pair? ts)
          (let* ((dst (car ts))
                 (src (tensor-to (xla-device-get (car bs)) (tensor-device dst))))
            (no-grad (tensor-copy! dst (if (eq? (tensor-dtype src) (tensor-dtype dst))
                                           src
                                           (tensor-to src (tensor-dtype dst))))))
          (loop (cdr ts) (cdr bs)))))
    base-module)

  (method (free!)
    "Release persistent PJRT device weight buffers."
    (when dev-bufs
      (xla-device-free! dev-bufs)
      (setq dev-bufs #f)))

  (method (forward x)
    (let ((wbs (self 'ensure-buffers!)))
      (if (integer? x)
          ;; Zero-copy persistent on-device input -> returns persistent on-device output buffer
          (apply fwd-jit (cons x wbs))
          ;; Host/PyTorch Tensor input -> uploads `x` only (weights stay resident on PJRT device!)
          (let* ((bx   (xla-device-put x))
                 (bout (apply fwd-jit (cons bx wbs)))
                 (tout (xla-device-get bout)))
            (xla-device-free! bx)
            (xla-device-free! bout)
            (if (eq? (tensor-device x) 'cpu)
                tout
                (tensor-to tout (tensor-device x)))))))

  (method (call x)
    (self 'forward x))

  (method (stablehlo sample-x)
    "Return the generated StableHLO MLIR string for `base-module` given `sample-x`."
    (let ((trace-fwd
            (lambda all-args
              (let ((x-val (car all-args))
                    (t-vals (cdr all-args)))
                (define (lookup-tensor t)
                  (let lp ((ks all-tensors) (vs t-vals))
                    (if (eq? (car ks) t) (car vs) (lp (cdr ks) (cdr vs)))))
                (%xla-lower-module base-module x-val lookup-tensor)))))
      (xla-stablehlo trace-fwd (cons sample-x all-tensors) 'name mod-name)))

  (method (value-and-grad x target . rest)
    "Compute `(list loss param-grads)` in a single fused XLA forward + backward executable."
    (let* ((loss-fn (if (pair? rest) (car rest) xla-mse-loss))
           (lkey    (format "~a" loss-fn))
           (vag-fn  (or (dict-ref vag-cache lkey #f)
                        (let* ((argnums (map (lambda (pi) (+ pi 2)) param-indices))
                               (vf (xla-value-and-grad
                                     (lambda all-args
                                       (let* ((in-x (car all-args))
                                              (in-y (cadr all-args))
                                              (t-vals (cddr all-args)))
                                         (define (lookup-tensor t)
                                           (let lp ((ks all-tensors) (vs t-vals))
                                             (if (eq? (car ks) t) (car vs) (lp (cdr ks) (cdr vs)))))
                                         (loss-fn (%xla-lower-module base-module in-x lookup-tensor) in-y)))
                                     'argnums argnums
                                     'name (string-append mod-name "_vag"))))
                          (dict-set! vag-cache lkey vf)
                          vf)))
           (wbs (self 'ensure-buffers!)))
      (if (and (integer? x) (integer? target))
          (apply vag-fn (cons x (cons target wbs)))
          (let* ((bx  (xla-device-put x))
                 (by  (xla-device-put target))
                 (res (apply vag-fn (cons bx (cons by wbs))))
                 (out (xla-device-get res)))
            (xla-device-free! bx)
            (xla-device-free! by)
            (xla-device-free! res)
            out))))

  (method (train-step! x target lr . rest)
    "Run 100% on-device fused forward + loss + reverse-mode AD + SGD update (`w <- w - lr * dw`)
in ONE compiled XLA executable, updating persistent PJRT weight buffers in place and returning scalar loss."
    (let* ((loss-fn (if (pair? rest) (car rest) xla-mse-loss))
           (wbs     (self 'ensure-buffers!))
           (bx      (if (integer? x) x (xla-device-put x)))
           (by      (if (integer? target) target (xla-device-put target)))
           (blr     (xla-device-put (tensor (* 1.0 lr) 'dtype 'float32)))
           (all-bufs (cons bx (cons by (cons blr wbs))))
           (specs   (map (lambda (b) (%xla-arg-spec b #f #f)) all-bufs))
           (skey    (hash-string (format "step|~a|~a|~a" mod-name loss-fn specs)))
           (cid     (%xla-ensure-client!))
           (eid     (%xla-compile-cached
                      cid skey
                      (lambda ()
                        ;; 1. Trace forward + loss + reverse-mode AD w.r.t. trainable parameter slots (`+3` offset)
                        (let* ((argnums (map (lambda (pi) (+ pi 3)) param-indices))
                               (g (%xla-trace-value-and-grad
                                    (lambda step-args
                                      (let ((in-x   (car step-args))
                                            (in-y   (cadr step-args))
                                            (t-vals (cdddr step-args)))
                                        (define (lookup-tensor t)
                                          (let lp ((ks all-tensors) (vs t-vals))
                                            (if (eq? (car ks) t) (car vs) (lp (cdr ks) (cdr vs)))))
                                        (loss-fn (%xla-lower-module base-module in-x lookup-tensor) in-y)))
                                    specs
                                    argnums))
                               (prev *xla-active-graph*))
                          ;; 2. Append in-graph SGD updates `p_new = p - lr * dp` into the SAME XlaGraph!
                          (set! *xla-active-graph* g)
                          (try
                            (let* ((ins      (dict-ref g 'inputs))
                                   (in-lr    (caddr ins))
                                   (t-ins    (cdddr ins))
                                   (vag-outs (dict-ref g 'outputs))
                                   (loss-v   (car vag-outs))
                                   (grad-vs  (cdr vag-outs))
                                   (upd-ts
                                     (let loop ((i 0) (ts t-ins) (gs grad-vs) (pis param-indices) (acc '()))
                                       (if (null? ts)
                                           (reverse acc)
                                           (if (and (pair? pis) (= i (car pis)))
                                               (let* ((p  (car ts))
                                                      (gr (car gs))
                                                      (lr-c (%xla-cast-if-needed in-lr (%xla-val-dtype p)))
                                                      (np (xla-sub p (xla-mul lr-c gr))))
                                                 (loop (+ i 1) (cdr ts) (cdr gs) (cdr pis) (cons np acc)))
                                               (loop (+ i 1) (cdr ts) gs pis (cons (car ts) acc)))))))
                              (dict-set! g 'outputs (cons loss-v upd-ts))
                              (set! *xla-active-graph* prev)
                              (xla-graph->stablehlo g (string-append mod-name "_train_step")))
                            (catch err
                              (set! *xla-active-graph* prev)
                              (error err)))))
                      #f))
           (outs     (pjrt-execute! eid all-bufs))
           (loss-buf (car outs))
           (new-wbs  (cdr outs))
           (loss-val (tensor-item (xla-device-get loss-buf))))
      (unless (integer? x) (xla-device-free! bx))
      (unless (integer? target) (xla-device-free! by))
      (xla-device-free! blr)
      (xla-device-free! loss-buf)
      ;; Free only replaced trainable parameter buffers (non-trainable buffers return fresh PJRT handles too)
      (xla-device-free! wbs)
      (setq dev-bufs new-wbs)
      loss-val))

  (method (autograd)
    "Return a PyTorch `autograd-function` callable wrapping `base-module` on XLA/PJRT:
propagates gradients both to input `x` AND accumulates `.grad` onto `base-module`'s PyTorch parameters!"
    (let* ((params (base-module 'parameters))
           (raw-ag
             (xla-autograd
               (lambda all-args
                 (let ((in-x (car all-args))
                       (t-vals (cdr all-args)))
                   (define (lookup-tensor t)
                     (let lp ((ks all-tensors) (vs t-vals))
                       (if (eq? (car ks) t) (car vs) (lp (cdr ks) (cdr vs)))))
                   (%xla-lower-module base-module in-x lookup-tensor))))))
      (lambda (x)
        (let ((out (apply raw-ag (cons x all-tensors))))
          (if (eq? (tensor-device x) 'cpu)
              out
              (tensor-to out (tensor-device x))))))))

(define (xla-compile-module mod . opts)
  "Transform any generic `lib/nnlib` `Module` (`Sequential`, `Linear`, `RMSNorm`, `LayerNorm`,
`MLP`, `SwiGLUMLP`, `MultiHeadAttention`, `CausalSelfAttention`, `TransformerBlock`, `Residual`, etc.)
into a callable OpenXLA / PJRT `XlaModule` keeping weights resident in accelerator memory."
  (apply XlaModule (cons mod opts)))
