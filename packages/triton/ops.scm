;; ============================================================================
;; packages/triton/ops.scm — Batteries-Included Differentiable Triton GPU Ops
;; ============================================================================
;;
;; Ready-made, zero-Python-at-runtime, autograd-enabled GPU ops with automatic
;; block-size selection, float32/bfloat16/float16 support, and transparent
;; eager PyTorch fallback on CPU tensors:
;;
;;   (triton-rmsnorm x weight [eps=1e-6])
;;   (triton-add-rmsnorm x residual weight [eps=1e-6])
;;   (triton-layernorm x weight bias [eps=1e-5])
;;   (triton-softmax x)
;;   (triton-swiglu gate up)
;;   (triton-geglu gate up)
;;   (triton-cross-entropy logits targets)

;; ==================== 1. Fused SwiGLU & GeGLU ====================

(define-triton-fused (triton-swiglu gate up)
  (* (nn-silu gate) up))

(define-triton-fused (triton-geglu gate up)
  (* (nn-gelu gate) up))

;; ==================== 2. Fused RMSNorm (Forward + Exact Backward) ====================

(define-triton (%triton-rmsnorm-fwd-k
                (x-ptr ptr) (w-ptr ptr) (out-ptr ptr) (rstd-ptr ptr)
                (n-cols i32) (eps fp32)
                (BLOCK constexpr 256))
  (let* ((row     (tl-program-id 0))
         (offs    (tl-arange 0 BLOCK))
         (mask    (< offs n-cols))
         (base    (* row n-cols))
         (x       (tl-cast (tl-load (+ x-ptr base offs) 'mask mask 'other 0.0) tl-float32))
         (w       (tl-cast (tl-load (+ w-ptr offs) 'mask mask 'other 0.0) tl-float32))
         (mean-sq (/ (tl-sum (* x x) 'axis 0) n-cols))
         (rstd    (tl-rsqrt (+ mean-sq eps)))
         (y       (* x rstd w)))
    (tl-store (+ rstd-ptr row) rstd)
    (tl-store (+ out-ptr base offs) (tl-cast y (attr (attr out-ptr dtype) element_ty)) 'mask mask)))

(define-triton (%triton-rmsnorm-bwd-dx-k
                (x-ptr ptr) (w-ptr ptr) (dy-ptr ptr) (rstd-ptr ptr) (dx-ptr ptr)
                (n-cols i32)
                (BLOCK constexpr 256))
  (let* ((row  (tl-program-id 0))
         (offs (tl-arange 0 BLOCK))
         (mask (< offs n-cols))
         (base (* row n-cols))
         (x    (tl-cast (tl-load (+ x-ptr base offs) 'mask mask 'other 0.0) tl-float32))
         (w    (tl-cast (tl-load (+ w-ptr offs) 'mask mask 'other 0.0) tl-float32))
         (dy   (tl-cast (tl-load (+ dy-ptr base offs) 'mask mask 'other 0.0) tl-float32))
         (rstd (tl-load (+ rstd-ptr row)))
         (m    (* dy w))
         (c1   (* (tl-sum (* m x) 'axis 0) (/ (* rstd rstd) n-cols)))
         (dx   (* (- m (* x c1)) rstd)))
    (tl-store (+ dx-ptr base offs) (tl-cast dx (attr (attr dx-ptr dtype) element_ty)) 'mask mask)))

(define-triton-py %triton-rmsnorm-bwd-dw-k
  ((x-ptr ptr) (dy-ptr ptr) (rstd-ptr ptr) (dw-ptr ptr) (n-rows i32) (n-cols i32)
   (BLOCK_R constexpr 64) (BLOCK_C constexpr 64))
  "import triton
import triton.language as tl

@triton.jit
def _triton_rmsnorm_bwd_dw_k(x_ptr, dy_ptr, rstd_ptr, dw_ptr, n_rows, n_cols,
                             BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    col_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = col_offs < n_cols
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for r0 in range(0, n_rows, BLOCK_R):
        row_offs = r0 + tl.arange(0, BLOCK_R)
        rmask = row_offs < n_rows
        mask2d = rmask[:, None] & cmask[None, :]
        ptrs = row_offs[:, None] * n_cols + col_offs[None, :]
        x = tl.load(x_ptr + ptrs, mask=mask2d, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + ptrs, mask=mask2d, other=0.0).to(tl.float32)
        r = tl.load(rstd_ptr + row_offs, mask=rmask, other=0.0)[:, None]
        acc = acc + tl.sum(dy * x * r, axis=0)
    tl.store(dw_ptr + col_offs, acc.to(dw_ptr.dtype.element_ty), mask=cmask)
")

(define %triton-rmsnorm-ag
  (autograd-function
    (lambda (ctx x w eps)
      (let* ((xc    (tensor-contiguous x))
             (wc    (tensor-contiguous w))
             (orig  (tensor-shape xc))
             (dt    (tensor-dtype xc))
             (dev   (tensor-device xc))
             (cols  (%triton-last-elem orig))
             (rows  (quotient (tensor-numel xc) cols))
             (x2d   (xc 'reshape (list rows cols)))
             (out2d (tensor-empty (list rows cols) 'dtype dt 'device dev))
             (rstd  (tensor-empty (list rows) 'dtype 'float32 'device dev))
             (blk   (triton-next-pow2 cols))
             (warps (%triton-row-num-warps blk)))
        (%triton-rmsnorm-fwd-k rows x2d wc out2d rstd cols (* 1.0 eps)
                               'BLOCK blk 'num-warps warps)
        (autograd-save! ctx x2d wc rstd)
        (dict-set! ctx 'orig orig)
        (dict-set! ctx 'rows rows)
        (dict-set! ctx 'cols cols)
        (dict-set! ctx 'blk blk)
        (dict-set! ctx 'warps warps)
        (out2d 'reshape orig)))
    (lambda (ctx grad-out)
      (let* ((saved (autograd-saved ctx))
             (x2d   (list-ref saved 0))
             (wc    (list-ref saved 1))
             (rstd  (list-ref saved 2))
             (orig  (dict-ref ctx 'orig))
             (rows  (dict-ref ctx 'rows))
             (cols  (dict-ref ctx 'cols))
             (blk   (dict-ref ctx 'blk))
             (warps (dict-ref ctx 'warps))
             (dt    (tensor-dtype x2d))
             (dev   (tensor-device x2d))
             (dy2d  ((tensor-contiguous grad-out) 'reshape (list rows cols)))
             (dx2d  (tensor-empty (list rows cols) 'dtype dt 'device dev))
             (dw    (tensor-empty (list cols) 'dtype (tensor-dtype wc) 'device dev)))
        (%triton-rmsnorm-bwd-dx-k rows x2d wc dy2d rstd dx2d cols
                                  'BLOCK blk 'num-warps warps)
        (%triton-rmsnorm-bwd-dw-k (triton-cdiv cols 64) x2d dy2d rstd dw rows cols
                                  'BLOCK_R 64 'BLOCK_C 64 'num-warps 4)
        (list (dx2d 'reshape orig) dw)))))

(define (triton-rmsnorm x weight . rest)
  "Fused differentiable RMSNorm over the last dimension: `x * rsqrt(mean(x^2) + eps) * weight`.
Runs a single AOT-compiled Triton GPU kernel on XPU/CUDA (forward + exact backward) and
transparently falls back to eager PyTorch on CPU tensors or `dim > 8192`.
Usage: `(triton-rmsnorm x weight [eps=1e-6])`"
  (let* ((eps  (if (pair? rest) (car rest) 1e-6))
         (sh   (tensor-shape x))
         (cols (if (pair? sh) (%triton-last-elem sh) 0)))
    (if (and (triton-available?)
             (%triton-gpu-tensor? x)
             (%triton-gpu-tensor? weight)
             (eq? (tensor-device x) (tensor-device weight))
             (> cols 0)
             (<= cols 8192))
        (%triton-rmsnorm-ag x weight eps)
        ;; Eager fallback
        (let* ((ms  ((x 'pow 2.0) 'mean -1 #t))
               (inv ((ms 'add eps) 'rsqrt)))
          ((x 'mul inv) 'mul weight)))))

;; ==================== 3. Fused Residual-Add + RMSNorm ====================

(define-triton (%triton-add-rmsnorm-fwd-k
                (x-ptr ptr) (res-ptr ptr) (w-ptr ptr) (h-ptr ptr) (out-ptr ptr) (rstd-ptr ptr)
                (n-cols i32) (eps fp32)
                (BLOCK constexpr 256))
  (let* ((row     (tl-program-id 0))
         (offs    (tl-arange 0 BLOCK))
         (mask    (< offs n-cols))
         (base    (* row n-cols))
         (x       (tl-cast (tl-load (+ x-ptr base offs) 'mask mask 'other 0.0) tl-float32))
         (r       (tl-cast (tl-load (+ res-ptr base offs) 'mask mask 'other 0.0) tl-float32))
         (h       (+ x r))
         (w       (tl-cast (tl-load (+ w-ptr offs) 'mask mask 'other 0.0) tl-float32))
         (mean-sq (/ (tl-sum (* h h) 'axis 0) n-cols))
         (rstd    (tl-rsqrt (+ mean-sq eps)))
         (y       (* h rstd w)))
    (tl-store (+ h-ptr base offs) (tl-cast h (attr (attr h-ptr dtype) element_ty)) 'mask mask)
    (tl-store (+ rstd-ptr row) rstd)
    (tl-store (+ out-ptr base offs) (tl-cast y (attr (attr out-ptr dtype) element_ty)) 'mask mask)))

(define %triton-add-rmsnorm-ag
  (autograd-function
    (lambda (ctx x residual w eps)
      (let* ((xc    (tensor-contiguous x))
             (rc    (tensor-contiguous residual))
             (wc    (tensor-contiguous w))
             (orig  (tensor-shape xc))
             (dt    (tensor-dtype xc))
             (dev   (tensor-device xc))
             (cols  (%triton-last-elem orig))
             (rows  (quotient (tensor-numel xc) cols))
             (x2d   (xc 'reshape (list rows cols)))
             (r2d   (rc 'reshape (list rows cols)))
             (h2d   (tensor-empty (list rows cols) 'dtype dt 'device dev))
             (out2d (tensor-empty (list rows cols) 'dtype dt 'device dev))
             (rstd  (tensor-empty (list rows) 'dtype 'float32 'device dev))
             (blk   (triton-next-pow2 cols))
             (warps (%triton-row-num-warps blk)))
        (%triton-add-rmsnorm-fwd-k rows x2d r2d wc h2d out2d rstd cols (* 1.0 eps)
                                   'BLOCK blk 'num-warps warps)
        (autograd-save! ctx h2d wc rstd)
        (dict-set! ctx 'orig orig)
        (dict-set! ctx 'rows rows)
        (dict-set! ctx 'cols cols)
        (dict-set! ctx 'blk blk)
        (dict-set! ctx 'warps warps)
        (out2d 'reshape orig)))
    (lambda (ctx grad-out)
      (let* ((saved (autograd-saved ctx))
             (h2d   (list-ref saved 0))
             (wc    (list-ref saved 1))
             (rstd  (list-ref saved 2))
             (orig  (dict-ref ctx 'orig))
             (rows  (dict-ref ctx 'rows))
             (cols  (dict-ref ctx 'cols))
             (blk   (dict-ref ctx 'blk))
             (warps (dict-ref ctx 'warps))
             (dt    (tensor-dtype h2d))
             (dev   (tensor-device h2d))
             (dy2d  ((tensor-contiguous grad-out) 'reshape (list rows cols)))
             (dh2d  (tensor-empty (list rows cols) 'dtype dt 'device dev))
             (dw    (tensor-empty (list cols) 'dtype (tensor-dtype wc) 'device dev)))
        (%triton-rmsnorm-bwd-dx-k rows h2d wc dy2d rstd dh2d cols
                                  'BLOCK blk 'num-warps warps)
        (%triton-rmsnorm-bwd-dw-k (triton-cdiv cols 64) h2d dy2d rstd dw rows cols
                                  'BLOCK_R 64 'BLOCK_C 64 'num-warps 4)
        (let ((dh (dh2d 'reshape orig)))
          (list dh dh dw))))))

(define (triton-add-rmsnorm x residual weight . rest)
  "Fused Residual-Add + RMSNorm: `rmsnorm(x + residual, weight, eps)` in a single GPU pass
with exact analytical backward. Falls back to eager PyTorch on CPU or `dim > 8192`.
Usage: `(triton-add-rmsnorm x residual weight [eps=1e-6])`"
  (let* ((eps  (if (pair? rest) (car rest) 1e-6))
         (sh   (tensor-shape x))
         (cols (if (pair? sh) (%triton-last-elem sh) 0)))
    (if (and (triton-available?)
             (%triton-gpu-tensor? x)
             (%triton-gpu-tensor? residual)
             (%triton-gpu-tensor? weight)
             (equal? sh (tensor-shape residual))
             (eq? (tensor-device x) (tensor-device residual))
             (eq? (tensor-device x) (tensor-device weight))
             (> cols 0)
             (<= cols 8192))
        (%triton-add-rmsnorm-ag x residual weight eps)
        (let* ((h   (x 'add residual))
               (ms  ((h 'pow 2.0) 'mean -1 #t))
               (inv ((ms 'add eps) 'rsqrt)))
          ((h 'mul inv) 'mul weight)))))

;; ==================== 4. Fused Softmax (Forward + Exact Backward) ====================

(define-triton-py %triton-softmax-fwd-k
  ((x-ptr ptr) (out-ptr ptr) (n-cols i32) (BLOCK constexpr 256))
  "import triton
import triton.language as tl

@triton.jit
def _triton_softmax_fwd_k(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    base = row * n_cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=-float('inf')).to(tl.float32)
    x_max = tl.max(x, axis=0)
    num = tl.exp(x - x_max)
    den = tl.sum(num, axis=0)
    y = num / den
    tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)
")

(define-triton (%triton-softmax-bwd-k
                (y-ptr ptr) (dy-ptr ptr) (dx-ptr ptr) (n-cols i32)
                (BLOCK constexpr 256))
  (let* ((row  (tl-program-id 0))
         (offs (tl-arange 0 BLOCK))
         (mask (< offs n-cols))
         (base (* row n-cols))
         (y    (tl-cast (tl-load (+ y-ptr base offs) 'mask mask 'other 0.0) tl-float32))
         (dy   (tl-cast (tl-load (+ dy-ptr base offs) 'mask mask 'other 0.0) tl-float32))
         (dot  (tl-sum (* dy y) 'axis 0))
         (dx   (* y (- dy dot))))
    (tl-store (+ dx-ptr base offs) (tl-cast dx (attr (attr dx-ptr dtype) element_ty)) 'mask mask)))

(define %triton-softmax-ag
  (autograd-function
    (lambda (ctx x)
      (let* ((xc    (tensor-contiguous x))
             (orig  (tensor-shape xc))
             (dt    (tensor-dtype xc))
             (dev   (tensor-device xc))
             (cols  (%triton-last-elem orig))
             (rows  (quotient (tensor-numel xc) cols))
             (x2d   (xc 'reshape (list rows cols)))
             (out2d (tensor-empty (list rows cols) 'dtype dt 'device dev))
             (blk   (triton-next-pow2 cols))
             (warps (%triton-row-num-warps blk)))
        (%triton-softmax-fwd-k rows x2d out2d cols 'BLOCK blk 'num-warps warps)
        (autograd-save! ctx out2d)
        (dict-set! ctx 'orig orig)
        (dict-set! ctx 'rows rows)
        (dict-set! ctx 'cols cols)
        (dict-set! ctx 'blk blk)
        (dict-set! ctx 'warps warps)
        (out2d 'reshape orig)))
    (lambda (ctx grad-out)
      (let* ((y2d   (car (autograd-saved ctx)))
             (orig  (dict-ref ctx 'orig))
             (rows  (dict-ref ctx 'rows))
             (cols  (dict-ref ctx 'cols))
             (blk   (dict-ref ctx 'blk))
             (warps (dict-ref ctx 'warps))
             (dy2d  ((tensor-contiguous grad-out) 'reshape (list rows cols)))
             (dx2d  (tensor-empty (list rows cols) 'dtype (tensor-dtype y2d) 'device (tensor-device y2d))))
        (%triton-softmax-bwd-k rows y2d dy2d dx2d cols 'BLOCK blk 'num-warps warps)
        (dx2d 'reshape orig)))))

(define (triton-softmax x)
  "Fused differentiable Softmax over the last dimension (`dim = -1`).
Falls back to PyTorch `nn-softmax` on CPU tensors or `dim > 8192`."
  (let* ((sh   (tensor-shape x))
         (cols (if (pair? sh) (%triton-last-elem sh) 0)))
    (if (and (triton-available?)
             (%triton-gpu-tensor? x)
             (> cols 0)
             (<= cols 8192))
        (%triton-softmax-ag x)
        (nn-softmax x -1))))

;; ==================== 5. Fused LayerNorm (Forward + Exact Backward) ====================

(define-triton-py %triton-layernorm-fwd-k
  ((x-ptr ptr) (w-ptr ptr) (b-ptr ptr) (out-ptr ptr) (mean-ptr ptr) (rstd-ptr ptr)
   (n-cols i32) (eps fp32) (BLOCK constexpr 256))
  "import triton
import triton.language as tl

@triton.jit
def _triton_layernorm_fwd_k(x_ptr, w_ptr, b_ptr, out_ptr, mean_ptr, rstd_ptr,
                            n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    base = row * n_cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / n_cols
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / n_cols
    rstd = tl.rsqrt(var + eps)
    xhat = xc * rstd
    w = tl.load(w_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = xhat * w + b
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)
")

(define-triton-py %triton-layernorm-bwd-dx-k
  ((x-ptr ptr) (w-ptr ptr) (dy-ptr ptr) (mean-ptr ptr) (rstd-ptr ptr) (dx-ptr ptr)
   (n-cols i32) (BLOCK constexpr 256))
  "import triton
import triton.language as tl

@triton.jit
def _triton_layernorm_bwd_dx_k(x_ptr, w_ptr, dy_ptr, mean_ptr, rstd_ptr, dx_ptr,
                               n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    base = row * n_cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + row)
    rstd = tl.load(rstd_ptr + row)
    xhat = tl.where(mask, (x - mean) * rstd, 0.0)
    m = tl.where(mask, dy * w, 0.0)
    c1 = tl.sum(m * xhat, axis=0) / n_cols
    c2 = tl.sum(m, axis=0) / n_cols
    dx = (m - xhat * c1 - c2) * rstd
    tl.store(dx_ptr + base + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
")

(define-triton-py %triton-layernorm-bwd-dwdb-k
  ((x-ptr ptr) (dy-ptr ptr) (mean-ptr ptr) (rstd-ptr ptr) (dw-ptr ptr) (db-ptr ptr)
   (n-rows i32) (n-cols i32) (BLOCK_R constexpr 64) (BLOCK_C constexpr 64))
  "import triton
import triton.language as tl

@triton.jit
def _triton_layernorm_bwd_dwdb_k(x_ptr, dy_ptr, mean_ptr, rstd_ptr, dw_ptr, db_ptr,
                                 n_rows, n_cols, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    col_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = col_offs < n_cols
    acc_w = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc_b = tl.zeros([BLOCK_C], dtype=tl.float32)
    for r0 in range(0, n_rows, BLOCK_R):
        row_offs = r0 + tl.arange(0, BLOCK_R)
        rmask = row_offs < n_rows
        mask2d = rmask[:, None] & cmask[None, :]
        ptrs = row_offs[:, None] * n_cols + col_offs[None, :]
        x = tl.load(x_ptr + ptrs, mask=mask2d, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + ptrs, mask=mask2d, other=0.0).to(tl.float32)
        mu = tl.load(mean_ptr + row_offs, mask=rmask, other=0.0)[:, None]
        r = tl.load(rstd_ptr + row_offs, mask=rmask, other=0.0)[:, None]
        xhat = (x - mu) * r
        acc_w = acc_w + tl.sum(dy * xhat, axis=0)
        acc_b = acc_b + tl.sum(dy, axis=0)
    tl.store(dw_ptr + col_offs, acc_w.to(dw_ptr.dtype.element_ty), mask=cmask)
    tl.store(db_ptr + col_offs, acc_b.to(db_ptr.dtype.element_ty), mask=cmask)
")

(define %triton-layernorm-ag
  (autograd-function
    (lambda (ctx x w b eps)
      (let* ((xc    (tensor-contiguous x))
             (wc    (tensor-contiguous w))
             (bc    (tensor-contiguous b))
             (orig  (tensor-shape xc))
             (dt    (tensor-dtype xc))
             (dev   (tensor-device xc))
             (cols  (%triton-last-elem orig))
             (rows  (quotient (tensor-numel xc) cols))
             (x2d   (xc 'reshape (list rows cols)))
             (out2d (tensor-empty (list rows cols) 'dtype dt 'device dev))
             (mean  (tensor-empty (list rows) 'dtype 'float32 'device dev))
             (rstd  (tensor-empty (list rows) 'dtype 'float32 'device dev))
             (blk   (triton-next-pow2 cols))
             (warps (%triton-row-num-warps blk)))
        (%triton-layernorm-fwd-k rows x2d wc bc out2d mean rstd cols (* 1.0 eps)
                                 'BLOCK blk 'num-warps warps)
        (autograd-save! ctx x2d wc mean rstd)
        (dict-set! ctx 'orig orig)
        (dict-set! ctx 'rows rows)
        (dict-set! ctx 'cols cols)
        (dict-set! ctx 'blk blk)
        (dict-set! ctx 'warps warps)
        (dict-set! ctx 'b-dt (tensor-dtype bc))
        (out2d 'reshape orig)))
    (lambda (ctx grad-out)
      (let* ((saved (autograd-saved ctx))
             (x2d   (list-ref saved 0))
             (wc    (list-ref saved 1))
             (mean  (list-ref saved 2))
             (rstd  (list-ref saved 3))
             (orig  (dict-ref ctx 'orig))
             (rows  (dict-ref ctx 'rows))
             (cols  (dict-ref ctx 'cols))
             (blk   (dict-ref ctx 'blk))
             (warps (dict-ref ctx 'warps))
             (dt    (tensor-dtype x2d))
             (dev   (tensor-device x2d))
             (dy2d  ((tensor-contiguous grad-out) 'reshape (list rows cols)))
             (dx2d  (tensor-empty (list rows cols) 'dtype dt 'device dev))
             (dw    (tensor-empty (list cols) 'dtype (tensor-dtype wc) 'device dev))
             (db    (tensor-empty (list cols) 'dtype (dict-ref ctx 'b-dt) 'device dev)))
        (%triton-layernorm-bwd-dx-k rows x2d wc dy2d mean rstd dx2d cols
                                    'BLOCK blk 'num-warps warps)
        (%triton-layernorm-bwd-dwdb-k (triton-cdiv cols 64) x2d dy2d mean rstd dw db rows cols
                                      'BLOCK_R 64 'BLOCK_C 64 'num-warps 4)
        (list (dx2d 'reshape orig) dw db)))))

(define (triton-layernorm x weight bias . rest)
  "Fused differentiable LayerNorm over the last dimension.
Falls back to PyTorch `nn-layer-norm` on CPU tensors or `dim > 8192`.
Usage: `(triton-layernorm x weight bias [eps=1e-5])`"
  (let* ((eps  (if (pair? rest) (car rest) 1e-5))
         (sh   (tensor-shape x))
         (cols (if (pair? sh) (%triton-last-elem sh) 0)))
    (if (and (triton-available?)
             (%triton-gpu-tensor? x)
             (%triton-gpu-tensor? weight)
             (%triton-gpu-tensor? bias)
             (eq? (tensor-device x) (tensor-device weight))
             (eq? (tensor-device x) (tensor-device bias))
             (> cols 0)
             (<= cols 8192))
        (%triton-layernorm-ag x weight bias eps)
        (nn-layer-norm x (list cols) weight bias eps))))

;; ==================== 6. Fused Tiled Streaming Cross-Entropy ====================
;; Handles arbitrary vocabulary sizes V (from 10 to 256,000+) in O(1) SRAM without
;; ever materializing an [N, V] softmax probability tensor!

(define-triton-py %triton-ce-fwd-k
  ((logits-ptr ptr) (targets-ptr ptr) (lse-ptr ptr) (loss-ptr ptr) (n-cols i32)
   (BLOCK constexpr 1024))
  "import triton
import triton.language as tl

@triton.jit
def _triton_ce_fwd_k(logits_ptr, targets_ptr, lse_ptr, loss_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * n_cols
    m_i = -float('inf')
    d_i = 0.0
    for col0 in range(0, n_cols, BLOCK):
        offs = col0 + tl.arange(0, BLOCK)
        mask = offs < n_cols
        x = tl.load(logits_ptr + base + offs, mask=mask, other=-float('inf')).to(tl.float32)
        blk_max = tl.max(x, axis=0)
        new_m = tl.maximum(m_i, blk_max)
        d_i = tl.where(d_i == 0.0, 0.0, d_i * tl.exp(m_i - new_m)) + tl.sum(tl.exp(x - new_m), axis=0)
        m_i = new_m
    lse = m_i + tl.log(d_i)
    t_idx = tl.load(targets_ptr + row).to(tl.int64)
    t_val = tl.load(logits_ptr + base + t_idx).to(tl.float32)
    tl.store(lse_ptr + row, lse)
    tl.store(loss_ptr + row, lse - t_val)
")

(define-triton-py %triton-ce-bwd-k
  ((logits-ptr ptr) (targets-ptr ptr) (lse-ptr ptr) (go-ptr ptr) (dlogits-ptr ptr)
   (n-rows i32) (n-cols i32) (BLOCK constexpr 1024))
  "import triton
import triton.language as tl

@triton.jit
def _triton_ce_bwd_k(logits_ptr, targets_ptr, lse_ptr, go_ptr, dlogits_ptr,
                     n_rows, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * n_cols
    lse = tl.load(lse_ptr + row)
    t_idx = tl.load(targets_ptr + row).to(tl.int64)
    scale = tl.load(go_ptr).to(tl.float32) / n_rows
    for col0 in range(0, n_cols, BLOCK):
        offs = col0 + tl.arange(0, BLOCK)
        mask = offs < n_cols
        x = tl.load(logits_ptr + base + offs, mask=mask, other=-float('inf')).to(tl.float32)
        p = tl.exp(x - lse)
        is_t = (offs.to(tl.int64) == t_idx)
        g = (p - tl.where(is_t, 1.0, 0.0)) * scale
        tl.store(dlogits_ptr + base + offs, g.to(dlogits_ptr.dtype.element_ty), mask=mask)
")

(define %triton-ce-ag
  (autograd-function
    (lambda (ctx logits targets)
      (let* ((lc     (tensor-contiguous logits))
             (tc     (tensor-contiguous (if (eq? (tensor-dtype targets) 'int64)
                                            targets
                                            (tensor-to targets 'int64))))
             (orig   (tensor-shape lc))
             (dev    (tensor-device lc))
             (cols   (%triton-last-elem orig))
             (rows   (quotient (tensor-numel lc) cols))
             (l2d    (lc 'reshape (list rows cols)))
             (t1d    (tc 'reshape (list rows)))
             (lse    (tensor-empty (list rows) 'dtype 'float32 'device dev))
             (losses (tensor-empty (list rows) 'dtype 'float32 'device dev))
             (blk    (min 1024 (triton-next-pow2 cols)))
             (warps  (%triton-row-num-warps blk)))
        (%triton-ce-fwd-k rows l2d t1d lse losses cols 'BLOCK blk 'num-warps warps)
        (autograd-save! ctx l2d t1d lse)
        (dict-set! ctx 'orig orig)
        (dict-set! ctx 'rows rows)
        (dict-set! ctx 'cols cols)
        (dict-set! ctx 'blk blk)
        (dict-set! ctx 'warps warps)
        (tensor-mean losses)))
    (lambda (ctx grad-out)
      (let* ((saved (autograd-saved ctx))
             (l2d   (list-ref saved 0))
             (t1d   (list-ref saved 1))
             (lse   (list-ref saved 2))
             (orig  (dict-ref ctx 'orig))
             (rows  (dict-ref ctx 'rows))
             (cols  (dict-ref ctx 'cols))
             (blk   (dict-ref ctx 'blk))
             (warps (dict-ref ctx 'warps))
             (go    (tensor-contiguous grad-out))
             (dl2d  (tensor-empty (list rows cols) 'dtype (tensor-dtype l2d) 'device (tensor-device l2d))))
        (%triton-ce-bwd-k rows l2d t1d lse go dl2d rows cols 'BLOCK blk 'num-warps warps)
        (list (dl2d 'reshape orig) #f)))))

(define (triton-cross-entropy logits targets)
  "Fused streaming Cross-Entropy loss (`mean(-log_softmax(logits)[targets])`) with exact backward.
Uses tiled online log-sum-exp so it works for ANY vocabulary size (including 50k–128k LLM vocabs)
without materializing an `[N, V]` softmax tensor. Falls back to `nn-cross-entropy` on CPU."
  (let* ((sh   (tensor-shape logits))
         (cols (if (pair? sh) (%triton-last-elem sh) 0)))
    (if (and (triton-available?)
             (%triton-gpu-tensor? logits)
             (%triton-gpu-tensor? targets)
             (eq? (tensor-device logits) (tensor-device targets))
             (> cols 0))
        (%triton-ce-ag logits targets)
        (let* ((rows (if (> cols 0) (quotient (tensor-numel logits) cols) 1))
               (l2d  ((tensor-contiguous logits) 'reshape (list rows cols)))
               (t1d  ((tensor-contiguous targets) 'reshape (list rows))))
          (nn-cross-entropy l2d t1d)))))
