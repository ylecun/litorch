;; ============================================================================
;; packages/xla/ir.scm — Typed SSA Tensor Graph IR & Functional Tracer
;; ============================================================================
;;
;; Traces LiTorch tensor computations into a static-shape, typed SSA graph
;; ready for exact source-to-source Reverse-Mode AD (`ad.scm`) and
;; StableHLO + Shardy MLIR emission (`stablehlo.scm`).

(define *xla-active-graph* #f)

(define (%xla-make-graph)
  (let ((g (make-dict)))
    (dict-set! g 'next-id 0)
    (dict-set! g 'inputs '())     ; list of XlaVal (in order)
    (dict-set! g 'nodes '())      ; reversed list of node dicts
    (dict-set! g 'outputs '())    ; list of XlaVal
    g))

(define (%xla-val? x)
  (and (dict? x) (eq? (dict-ref x 'tag #f) 'xla-val)))

(define (%xla-make-val g shape dtype)
  (let* ((id (dict-ref g 'next-id))
         (v (make-dict)))
    (dict-set! g 'next-id (+ id 1))
    (dict-set! v 'tag 'xla-val)
    (dict-set! v 'id id)
    (dict-set! v 'shape shape)
    (dict-set! v 'dtype dtype)
    v))

(define (%xla-val-id v)    (dict-ref v 'id))
(define (%xla-val-shape v) (dict-ref v 'shape))
(define (%xla-val-dtype v) (dict-ref v 'dtype))

(define (%xla-add-input! g shape dtype)
  (let ((v (%xla-make-val g shape dtype)))
    (dict-set! g 'inputs (append (dict-ref g 'inputs) (list v)))
    v))

(define (%xla-emit! op args shape dtype . attr-pairs)
  (let* ((g *xla-active-graph*))
    (unless g
      (error "xla: XLA op called outside `xla-jit` / `xla-value-and-grad` trace:" op))
    (let* ((out (%xla-make-val g shape dtype))
           (node (make-dict))
           (attrs (make-dict)))
      (let loop ((xs attr-pairs))
        (when (pair? xs)
          (dict-set! attrs (car xs) (cadr xs))
          (loop (cddr xs))))
      (dict-set! node 'op op)
      (dict-set! node 'args args)
      (dict-set! node 'out out)
      (dict-set! node 'attrs attrs)
      (dict-set! g 'nodes (cons node (dict-ref g 'nodes)))
      out)))

(define (%xla-graph-nodes g)
  (reverse (dict-ref g 'nodes)))

;; ==================== Shape & Broadcasting Utilities ====================

(define (%xla-list-take lst k)
  (let loop ((xs lst) (i 0) (acc '()))
    (if (or (>= i k) (null? xs))
        (reverse acc)
        (loop (cdr xs) (+ i 1) (cons (car xs) acc)))))

(define (%xla-list-drop lst k)
  (let loop ((xs lst) (i 0))
    (if (or (>= i k) (null? xs))
        xs
        (loop (cdr xs) (+ i 1)))))

(define (%xla-range start end)
  (let loop ((i start) (acc '()))
    (if (>= i end) (reverse acc) (loop (+ i 1) (cons i acc)))))

(define (%xla-broadcast-shape s1 s2)
  ;; Standard NumPy/PyTorch right-aligned broadcasting shape calculation.
  (let loop ((r1 (reverse s1)) (r2 (reverse s2)) (acc '()))
    (cond
      ((and (null? r1) (null? r2)) acc)
      ((null? r1) (loop '() (cdr r2) (cons (car r2) acc)))
      ((null? r2) (loop (cdr r1) '() (cons (car r1) acc)))
      (else
       (let ((d1 (car r1)) (d2 (car r2)))
         (cond
           ((= d1 d2) (loop (cdr r1) (cdr r2) (cons d1 acc)))
           ((= d1 1)  (loop (cdr r1) (cdr r2) (cons d2 acc)))
           ((= d2 1)  (loop (cdr r1) (cdr r2) (cons d1 acc)))
           (else (error "xla: incompatible broadcast shapes" s1 s2))))))))

(define (%xla-broadcast-dims in-shape out-shape)
  ;; Compute `broadcast_in_dim` target dimension indices for right-aligned broadcasting.
  (let ((in-rank (length in-shape))
        (out-rank (length out-shape)))
    (%xla-range (- out-rank in-rank) out-rank)))

(define (%xla-ensure-val x ref-dtype)
  (cond
    ((%xla-val? x) x)
    ((number? x)
     (let ((dt (or ref-dtype (if (integer? x) 'int32 'float32))))
       (%xla-emit! 'const '() '() dt 'value (if (memq dt '(float32 float64 float16 bfloat16))
                                                (* 1.0 x)
                                                x))))
    ((boolean? x)
     (%xla-emit! 'const '() '() 'bool 'value x))
    (else
     (error "xla: expected XlaVal or scalar literal, got" x))))

(define (%xla-promote-dtype dt1 dt2)
  (cond
    ((eq? dt1 dt2) dt1)
    ((or (eq? dt1 'float64) (eq? dt2 'float64)) 'float64)
    ((or (eq? dt1 'float32) (eq? dt2 'float32)) 'float32)
    ((or (eq? dt1 'bfloat16) (eq? dt2 'bfloat16)) 'bfloat16)
    ((or (eq? dt1 'float16) (eq? dt2 'float16)) 'float16)
    ((or (eq? dt1 'int64) (eq? dt2 'int64)) 'int64)
    (else dt1)))

(define (%xla-cast-if-needed v target-dt)
  (if (eq? (%xla-val-dtype v) target-dt)
      v
      (%xla-emit! 'convert (list v) (%xla-val-shape v) target-dt)))

(define (%xla-broadcast-to v target-shape)
  (if (equal? (%xla-val-shape v) target-shape)
      v
      (%xla-emit! 'broadcast (list v) target-shape (%xla-val-dtype v)
                  'dims (%xla-broadcast-dims (%xla-val-shape v) target-shape))))

(define (%xla-binop op a b)
  (let* ((ref-dt (cond ((%xla-val? a) (%xla-val-dtype a))
                       ((%xla-val? b) (%xla-val-dtype b))
                       (else 'float32)))
         (va (%xla-ensure-val a ref-dt))
         (vb (%xla-ensure-val b ref-dt))
         (dt (%xla-promote-dtype (%xla-val-dtype va) (%xla-val-dtype vb)))
         (ca (%xla-cast-if-needed va dt))
         (cb (%xla-cast-if-needed vb dt))
         (sh (%xla-broadcast-shape (%xla-val-shape ca) (%xla-val-shape cb)))
         (ba (%xla-broadcast-to ca sh))
         (bb (%xla-broadcast-to cb sh)))
    (%xla-emit! op (list ba bb) sh dt)))

(define (%xla-unary op a)
  (let ((va (%xla-ensure-val a 'float32)))
    (%xla-emit! op (list va) (%xla-val-shape va) (%xla-val-dtype va))))

(define (%xla-norm-axis axis rank)
  (let ((a (if (< axis 0) (+ rank axis) axis)))
    (when (or (< a 0) (>= a rank))
      (error "xla: axis out of bounds" axis rank))
    a))

(define (%xla-norm-axes axes rank)
  (cond
    ((or (not axes) (null? axes)) (%xla-range 0 rank))
    ((integer? axes) (list (%xla-norm-axis axes rank)))
    ((list? axes) (map (lambda (a) (%xla-norm-axis a rank)) axes))
    (else (error "xla: invalid axes specification" axes))))

;; ==================== Public Functional XLA Tensor Operations ====================

(define (xla-const val shape . rest)
  "Create a constant tensor of `shape` filled with scalar `val` (default dtype `'float32`)."
  (let* ((dt (if (pair? rest) (car rest) 'float32))
         (c (%xla-emit! 'const '() '() dt 'value (if (memq dt '(float32 float64 float16 bfloat16))
                                                     (* 1.0 val)
                                                     val))))
    (%xla-broadcast-to c shape)))

(define (xla-cast x dtype)
  "Convert tensor `x` to element type `dtype`."
  (%xla-cast-if-needed (%xla-ensure-val x dtype) dtype))

(define (xla-add a b . more)
  (let loop ((acc (%xla-binop 'add a b)) (xs more))
    (if (null? xs) acc (loop (%xla-binop 'add acc (car xs)) (cdr xs)))))

(define (xla-sub a . more)
  (if (null? more)
      (%xla-unary 'neg a)
      (let loop ((acc (%xla-binop 'sub a (car more))) (xs (cdr more)))
        (if (null? xs) acc (loop (%xla-binop 'sub acc (car xs)) (cdr xs))))))

(define (xla-mul a b . more)
  (let loop ((acc (%xla-binop 'mul a b)) (xs more))
    (if (null? xs) acc (loop (%xla-binop 'mul acc (car xs)) (cdr xs)))))

(define (xla-div a b)     (%xla-binop 'div a b))
(define (xla-pow a b)     (%xla-binop 'pow a b))
(define (xla-maximum a b) (%xla-binop 'maximum a b))
(define (xla-minimum a b) (%xla-binop 'minimum a b))

(define (xla-neg a)   (%xla-unary 'neg a))
(define (xla-abs a)   (%xla-unary 'abs a))
(define (xla-exp a)   (%xla-unary 'exp a))
(define (xla-log a)   (%xla-unary 'log a))
(define (xla-sqrt a)  (%xla-unary 'sqrt a))
(define (xla-rsqrt a) (%xla-unary 'rsqrt a))
(define (xla-sin a)   (%xla-unary 'sin a))
(define (xla-cos a)   (%xla-unary 'cos a))
(define (xla-tanh a)  (%xla-unary 'tanh a))
(define (xla-sigmoid a) (%xla-unary 'sigmoid a))

(define (xla-cmp dir a b)
  (let* ((ref-dt (if (%xla-val? a) (%xla-val-dtype a) 'float32))
         (va (%xla-ensure-val a ref-dt))
         (vb (%xla-ensure-val b ref-dt))
         (dt (%xla-promote-dtype (%xla-val-dtype va) (%xla-val-dtype vb)))
         (ca (%xla-cast-if-needed va dt))
         (cb (%xla-cast-if-needed vb dt))
         (sh (%xla-broadcast-shape (%xla-val-shape ca) (%xla-val-shape cb))))
    (%xla-emit! 'compare (list (%xla-broadcast-to ca sh) (%xla-broadcast-to cb sh))
                sh 'bool 'direction dir)))

(define (xla-gt a b) (xla-cmp 'GT a b))
(define (xla-ge a b) (xla-cmp 'GE a b))
(define (xla-lt a b) (xla-cmp 'LT a b))
(define (xla-le a b) (xla-cmp 'LE a b))
(define (xla-eq a b) (xla-cmp 'EQ a b))

(define (xla-where cond a b)
  (let* ((vc (%xla-ensure-val cond 'bool))
         (ref-dt (cond ((%xla-val? a) (%xla-val-dtype a))
                       ((%xla-val? b) (%xla-val-dtype b))
                       (else 'float32)))
         (va (%xla-ensure-val a ref-dt))
         (vb (%xla-ensure-val b ref-dt))
         (dt (%xla-promote-dtype (%xla-val-dtype va) (%xla-val-dtype vb)))
         (sh (%xla-broadcast-shape (%xla-val-shape vc)
                                   (%xla-broadcast-shape (%xla-val-shape va) (%xla-val-shape vb)))))
    (%xla-emit! 'select
                (list (%xla-broadcast-to vc sh)
                      (%xla-broadcast-to (%xla-cast-if-needed va dt) sh)
                      (%xla-broadcast-to (%xla-cast-if-needed vb dt) sh))
                sh dt)))

(define (xla-relu x)
  (let ((vx (%xla-ensure-val x 'float32)))
    (xla-maximum vx (xla-const 0.0 (%xla-val-shape vx) (%xla-val-dtype vx)))))

(define (xla-silu x)
  (let ((vx (%xla-ensure-val x 'float32)))
    (xla-mul vx (xla-sigmoid vx))))

(define (xla-gelu x)
  ;; Exact pure-StableHLO tanh GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
  (let* ((vx (%xla-ensure-val x 'float32))
         (x3 (xla-mul vx (xla-mul vx vx)))
         (inner (xla-mul 0.7978845608028654 (xla-add vx (xla-mul 0.044715 x3)))))
    (xla-mul 0.5 (xla-mul vx (xla-add 1.0 (xla-tanh inner))))))

(define (xla-softplus x)
  ;; Overflow-safe softplus: max(x, 0) + log(1 + exp(-abs(x)))
  (let ((vx (%xla-ensure-val x 'float32)))
    (xla-add (xla-relu vx) (xla-log (xla-add 1.0 (xla-exp (xla-neg (xla-abs vx))))))))

(define (xla-reshape x new-shape)
  (let ((vx (%xla-ensure-val x 'float32)))
    (%xla-emit! 'reshape (list vx) new-shape (%xla-val-dtype vx))))

(define (xla-transpose x . rest)
  (let* ((vx (%xla-ensure-val x 'float32))
         (sh (%xla-val-shape vx))
         (rk (length sh))
         (perm (cond
                 ((null? rest) (reverse (%xla-range 0 rk)))
                 ((and (= (length rest) 1) (list? (car rest))) (car rest))
                 ((= (length rest) 2)
                  ;; PyTorch-style swap two dims: `(xla-transpose x d0 d1)`
                  (let ((d0 (%xla-norm-axis (car rest) rk))
                        (d1 (%xla-norm-axis (cadr rest) rk)))
                    (map (lambda (i) (cond ((= i d0) d1) ((= i d1) d0) (else i)))
                         (%xla-range 0 rk))))
                 (else (error "xla-transpose: invalid permutation" rest))))
         (out-sh (map (lambda (p) (list-ref sh p)) perm)))
    (%xla-emit! 'transpose (list vx) out-sh (%xla-val-dtype vx) 'perm perm)))

(define (xla-matmul a b)
  ;; Supports 2D [M,K]@[K,N] and batched N-D [...,M,K]@[...,K,N] via `stablehlo.dot_general`.
  (let* ((va (%xla-ensure-val a 'float32))
         (vb (%xla-ensure-val b 'float32))
         (dt (%xla-promote-dtype (%xla-val-dtype va) (%xla-val-dtype vb)))
         (ca (%xla-cast-if-needed va dt))
         (cb (%xla-cast-if-needed vb dt))
         (sa (%xla-val-shape ca))
         (sb (%xla-val-shape cb))
         (ra (length sa))
         (rb (length sb)))
    (unless (and (>= ra 2) (>= rb 2) (= ra rb))
      (error "xla-matmul: expects rank >= 2 tensors of equal rank, got" sa sb))
    (let* ((batch-rank (- ra 2))
           (batch-dims (%xla-range 0 batch-rank))
           (lhs-batch (%xla-list-take sa batch-rank))
           (rhs-batch (%xla-list-take sb batch-rank))
           (m (list-ref sa batch-rank))
           (k1 (list-ref sa (+ batch-rank 1)))
           (k2 (list-ref sb batch-rank))
           (n (list-ref sb (+ batch-rank 1))))
      (unless (and (equal? lhs-batch rhs-batch) (= k1 k2))
        (error "xla-matmul: incompatible shapes" sa sb))
      (let ((out-sh (append lhs-batch (list m n))))
        (%xla-emit! 'dot-general (list ca cb) out-sh dt
                    'lhs-batch batch-dims
                    'rhs-batch batch-dims
                    'lhs-contract (list (+ batch-rank 1))
                    'rhs-contract (list batch-rank))))))

(define (xla-linear x weight . rest)
  "Affine linear layer `y = x @ W^T + b` (optional bias `b`).
Supports arbitrary input rank >= 2 (`[B, In]`, `[B, T, In]`, `[..., In]`)."
  (let* ((vx (%xla-ensure-val x 'float32))
         (sh (%xla-val-shape vx))
         (rk (length sh))
         (wt (xla-transpose weight))
         (out-dim (car (%xla-val-shape weight))))
    (unless (>= rk 2)
      (error "xla-linear: expects input rank >= 2, got" sh))
    (if (= rk 2)
        (let ((y (xla-matmul vx wt)))
          (if (and (pair? rest) (car rest))
              (xla-add y (car rest))
              y))
        (let* ((lead (%xla-list-take sh (- rk 1)))
               (in-dim (list-ref sh (- rk 1)))
               (m (let loop ((ds lead) (p 1))
                    (if (null? ds) p (loop (cdr ds) (* p (car ds))))))
               (flat (xla-reshape vx (list m in-dim)))
               (y2d  (xla-matmul flat wt))
               (yb   (if (and (pair? rest) (car rest))
                         (xla-add y2d (car rest))
                         y2d)))
          (xla-reshape yb (append lead (list out-dim)))))))

(define (xla-iota shape dim . rest)
  "Create a tensor of `shape` filled with index coordinates `0..shape[dim]-1` along `dim` (default dtype `'int32`)."
  (let* ((dt (if (pair? rest) (car rest) 'int32))
         (d  (%xla-norm-axis dim (length shape))))
    (%xla-emit! 'iota '() shape dt 'dim d)))

(define (xla-slice x starts limits)
  "Extract static sub-tensor `x[starts[0]:limits[0], ...]` (unit stride).
Also accepts `(xla-slice x dim start end)` 4-argument shorthand."
  (error "internal: overridden below"))

(define (xla-sum x . rest)
  "Sum reduction over optional `axes` (int or list, default all) and optional `keepdims?` (default #f)."
  (let* ((vx (%xla-ensure-val x 'float32))
         (sh (%xla-val-shape vx))
         (rk (length sh))
         (axes (if (pair? rest) (%xla-norm-axes (car rest) rk) (%xla-range 0 rk)))
         (keepdims? (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f))
         (red-sh (let loop ((i 0) (acc '()))
                   (if (>= i rk)
                       (reverse acc)
                       (loop (+ i 1) (if (member i axes) acc (cons (list-ref sh i) acc))))))
         (r (%xla-emit! 'reduce-sum (list vx) red-sh (%xla-val-dtype vx) 'axes axes)))
    (if keepdims?
        (let ((ksh (let loop ((i 0) (acc '()))
                     (if (>= i rk)
                         (reverse acc)
                         (loop (+ i 1) (cons (if (member i axes) 1 (list-ref sh i)) acc))))))
          (xla-reshape r ksh))
        r)))

(define (xla-mean x . rest)
  "Mean reduction over optional `axes` (default all) and optional `keepdims?` (default #f)."
  (let* ((vx (%xla-ensure-val x 'float32))
         (sh (%xla-val-shape vx))
         (rk (length sh))
         (axes (if (pair? rest) (%xla-norm-axes (car rest) rk) (%xla-range 0 rk)))
         (keepdims? (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f))
         (cnt (let loop ((as axes) (p 1))
                (if (null? as) p (loop (cdr as) (* p (list-ref sh (car as)))))))
         (s (xla-sum vx axes keepdims?)))
    (xla-div s (* 1.0 cnt))))

(define (xla-max x . rest)
  "Max reduction over optional `axes` (default all) and optional `keepdims?` (default #f)."
  (let* ((vx (%xla-ensure-val x 'float32))
         (sh (%xla-val-shape vx))
         (rk (length sh))
         (axes (if (pair? rest) (%xla-norm-axes (car rest) rk) (%xla-range 0 rk)))
         (keepdims? (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f))
         (red-sh (let loop ((i 0) (acc '()))
                   (if (>= i rk)
                       (reverse acc)
                       (loop (+ i 1) (if (member i axes) acc (cons (list-ref sh i) acc))))))
         (r (%xla-emit! 'reduce-max (list vx) red-sh (%xla-val-dtype vx) 'axes axes)))
    (if keepdims?
        (let ((ksh (let loop ((i 0) (acc '()))
                     (if (>= i rk)
                         (reverse acc)
                         (loop (+ i 1) (cons (if (member i axes) 1 (list-ref sh i)) acc))))))
          (xla-reshape r ksh))
        r)))

(define (xla-softmax x . rest)
  "Numerically stable softmax along `axis` (default `-1`)."
  (let* ((vx (%xla-ensure-val x 'float32))
         (axis (if (pair? rest) (car rest) -1))
         (m (xla-max vx axis #t))
         (ex (xla-exp (xla-sub vx m)))
         (den (xla-sum ex axis #t)))
    (xla-div ex den)))

(define (xla-rms-norm x weight . rest)
  "RMSNorm along the last dimension: `x * rsqrt(mean(x^2, -1) + eps) * weight`."
  (let* ((eps (if (pair? rest) (car rest) 1e-5))
         (ms (xla-mean (xla-mul x x) -1 #t))
         (rstd (xla-rsqrt (xla-add ms eps))))
    (xla-mul (xla-mul x rstd) weight)))

(define (xla-layer-norm x weight bias . rest)
  "LayerNorm along the last dimension."
  (let* ((eps (if (pair? rest) (car rest) 1e-5))
         (mu (xla-mean x -1 #t))
         (xc (xla-sub x mu))
         (var (xla-mean (xla-mul xc xc) -1 #t))
         (xn (xla-mul xc (xla-rsqrt (xla-add var eps)))))
    (xla-add (xla-mul xn weight) bias)))

(define (xla-mse-loss pred target)
  "Mean squared error loss `mean((pred - target)^2)`."
  (let ((diff (xla-sub pred target)))
    (xla-mean (xla-mul diff diff))))

(define (xla-sharding-constraint x sharding-spec)
  "Attach a Shardy `sdy.sharding_constraint` to tensor `x` (e.g. `'(\"data\" #f)` or `'(\"data\" \"model\")`)."
  (let ((vx (%xla-ensure-val x 'float32)))
    (%xla-emit! 'sharding-constraint (list vx) (%xla-val-shape vx) (%xla-val-dtype vx)
                'sharding sharding-spec)))

(define (xla-slice x a1 a2 . rest)
  "Slice tensor `x`:
  - `(xla-slice x starts-list limits-list)` — full N-D static slice
  - `(xla-slice x dim start end)` — single-axis slice shorthand"
  (let* ((vx (%xla-ensure-val x 'float32))
         (sh (%xla-val-shape vx))
         (rk (length sh)))
    (if (pair? rest)
        (let* ((dim (%xla-norm-axis a1 rk))
               (st  a2)
               (en  (car rest))
               (starts (let loop ((i 0) (acc '()))
                         (if (>= i rk) (reverse acc)
                             (loop (+ i 1) (cons (if (= i dim) st 0) acc)))))
               (limits (let loop ((i 0) (s sh) (acc '()))
                         (if (>= i rk) (reverse acc)
                             (loop (+ i 1) (cdr s) (cons (if (= i dim) en (car s)) acc)))))
               (out-sh (map - limits starts)))
          (%xla-emit! 'slice (list vx) out-sh (%xla-val-dtype vx)
                      'starts starts 'limits limits))
        (let ((out-sh (map - a2 a1)))
          (%xla-emit! 'slice (list vx) out-sh (%xla-val-dtype vx)
                      'starts a1 'limits a2)))))

(define (xla-pad x pad-val lows highs)
  "Pad tensor `x` with scalar `pad-val` by `lows` and `highs` elements per axis (`interior = 0`)."
  (let* ((vx (%xla-ensure-val x 'float32))
         (dt (%xla-val-dtype vx))
         (pv (%xla-cast-if-needed (%xla-ensure-val pad-val dt) dt))
         (sh (%xla-val-shape vx))
         (out-sh (map (lambda (d lo hi) (+ d lo hi)) sh lows highs)))
    (%xla-emit! 'pad (list vx pv) out-sh dt 'lows lows 'highs highs)))

(define (xla-chunk x chunks . rest)
  "Split tensor `x` into `chunks` equal slices along `dim` (default `-1`)."
  (let* ((vx (%xla-ensure-val x 'float32))
         (sh (%xla-val-shape vx))
         (rk (length sh))
         (dim (%xla-norm-axis (if (pair? rest) (car rest) -1) rk))
         (dlen (list-ref sh dim))
         (step (quotient dlen chunks)))
    (unless (= (* step chunks) dlen)
      (error "xla-chunk: dimension size not divisible by chunks" dlen chunks))
    (map (lambda (c)
           (xla-slice vx dim (* c step) (* (+ c 1) step)))
         (%xla-range 0 chunks))))

(define (xla-sdpa q k v . opts)
  "Scaled Dot-Product Attention over `[B, H, T_q, Hd]` (`'causal? #t|#f`, `'mask <val>`).
When `'causal? #t`, synthesizes the lower-triangular mask directly in StableHLO via `stablehlo.iota`."
  (let ((causal? #f)
        (mask #f))
    (let loop ((xs opts))
      (when (pair? xs)
        (cond ((eq? (car xs) 'causal?) (set! causal? (cadr xs)) (loop (cddr xs)))
              ((eq? (car xs) 'mask)    (set! mask (cadr xs))    (loop (cddr xs)))
              (else (loop (cdr xs))))))
    (let* ((qsh (%xla-val-shape q))
           (ksh (%xla-val-shape k))
           (rk  (length qsh))
           (tq  (list-ref qsh (- rk 2)))
           (tk  (list-ref ksh (- rk 2)))
           (hd  (list-ref qsh (- rk 1)))
           (kt  (xla-transpose k (- rk 2) (- rk 1)))
           (sc  (xla-mul (xla-matmul q kt) (/ 1.0 (sqrt (* 1.0 hd)))))
           (dt  (%xla-val-dtype sc))
           (sc-m (cond
                   (mask (xla-add sc mask))
                   (causal?
                    (let* ((r (xla-iota (list tq tk) 0 'int32))
                           (c (xla-iota (list tq tk) 1 'int32))
                           (valid (xla-reshape (xla-le c r)
                                               (append (map (lambda (_) 1) (%xla-range 0 (- rk 2)))
                                                       (list tq tk))))
                           (neg-inf (xla-const (if (eq? dt 'float16) -10000.0 -1.0e9)
                                               (%xla-val-shape sc) dt)))
                      (xla-where valid sc neg-inf)))
                   (else sc)))
           (probs (xla-softmax sc-m -1)))
      (xla-matmul probs v))))

;; ==================== Graph Tracing Driver ====================

(define (%xla-trace-fn fn input-specs)
  ;; `input-specs`: list of `(cons shape dtype)` pairs.
  ;; Returns traced `XlaGraph` dict.
  (let ((g (%xla-make-graph))
        (prev *xla-active-graph*))
    (set! *xla-active-graph* g)
    (try
      (let* ((in-vals (map (lambda (sp) (%xla-add-input! g (car sp) (cdr sp))) input-specs))
             (res (apply fn in-vals))
             (outs (if (list? res) res (list res))))
        (for-each (lambda (o)
                    (unless (%xla-val? o)
                      (error "xla: traced function must return XlaVal or list of XlaVals, got" o)))
                  outs)
        (dict-set! g 'outputs outs)
        (set! *xla-active-graph* prev)
        g)
      (catch err
        (set! *xla-active-graph* prev)
        (error err)))))
