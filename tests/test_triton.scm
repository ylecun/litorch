;; ============================================================================
;; tests/test_triton.scm — Zero-Python AOT Triton GPU Kernel Test Suite
;; ============================================================================
;; Verifies on live Intel Arc XPU (SPIR-V) or NVIDIA CUDA (CUBIN/PTX):
;;   1. Homoiconic S-expression DSL (`define-triton`): fp32, bf16, scalar args,
;;      constexpr overrides (`'BLOCK 512`)
;;   2. Raw inline `@triton.jit` Python (`define-triton-py`): fused row-wise
;;      Softmax (exercises shared local memory `sycl::local_accessor` on XPU)
;;      and LLM-style RMSNorm
;;   3. Persistent disk cache & zero-Python runtime hits (RAM hit + fresh process disk hit)
;;   4. Differentiable custom GPU ops (`define-triton-autograd`) vs PyTorch autograd
;;   5. Automatic homoiconic forward+backward GPU kernel fusion (`define-triton-fused`):
;;      multi-op fp32 & bf16 autograd accuracy, `let*` CSE, GELU/SiLU/ReLU/softplus/tanh,
;;      and graceful CPU fallback

(import "triton")

(define pass-count 0)
(define fail-count 0)

(define (assert-true msg cond)
  (if cond
      (set! pass-count (+ pass-count 1))
      (begin
        (set! fail-count (+ fail-count 1))
        (println "FAIL:" msg))))

(define (assert-close msg a b tol)
  (let ((err (tensor-item (tensor-max (tensor-abs (- a b))))))
    (if (<= err tol)
        (set! pass-count (+ pass-count 1))
        (begin
          (set! fail-count (+ fail-count 1))
          (println "FAIL:" msg "| max_abs_err =" err "> tol =" tol)))))

;; ==================== 1. Backend & Pure-Lisp Transpiler Checks ====================

(define dev (triton-backend))
(assert-true "triton-backend returns valid symbol"
             (not (not (memq dev '(xpu cuda mps none)))))

;; Always test DSL & fuser source generation (works even on CPU-only hosts)
(define-triton (vec-add (x-ptr ptr) (y-ptr ptr) (out-ptr ptr) (n i32) (BLOCK constexpr 256))
  (let* ((pid  (tl-program-id 0))
         (offs (+ (* pid BLOCK) (tl-arange 0 BLOCK)))
         (mask (< offs n))
         (x    (tl-load (+ x-ptr offs) 'mask mask))
         (y    (tl-load (+ y-ptr offs) 'mask mask)))
    (tl-store (+ out-ptr offs) (+ x y) 'mask mask)))

(let ((src (triton-source vec-add)))
  (assert-true "triton-source returns Python string with @triton.jit"
               (and (string? src) (> (string-length src) 40))))

(define-triton (saxpy (x-ptr ptr) (y-ptr ptr) (out-ptr ptr) (alpha fp32) (n i32)
                      (BLOCK constexpr 256))
  (let* ((pid  (tl-program-id 0))
         (offs (+ (* pid BLOCK) (tl-arange 0 BLOCK)))
         (mask (< offs n))
         (x    (tl-load (+ x-ptr offs) 'mask mask))
         (y    (tl-load (+ y-ptr offs) 'mask mask)))
    (tl-store (+ out-ptr offs) (+ (* alpha x) y) 'mask mask)))

(define-triton-py softmax-row
  ((out-ptr ptr) (in-ptr ptr) (row-stride i32) (n-cols i32) (BLOCK constexpr 256))
  "import triton
import triton.language as tl

@triton.jit
def softmax_row(out_ptr, in_ptr, row_stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_offs = tl.arange(0, BLOCK)
    mask = col_offs < n_cols
    x = tl.load(in_ptr + row * row_stride + col_offs, mask=mask, other=-float('inf')).to(tl.float32)
    x_max = tl.max(x, axis=0)
    num = tl.exp(x - x_max)
    den = tl.sum(num, axis=0)
    out = num / den
    tl.store(out_ptr + row * row_stride + col_offs, out.to(out_ptr.dtype.element_ty), mask=mask)
")

(define-triton (rmsnorm-row (out-ptr ptr) (in-ptr ptr) (w-ptr ptr)
                            (row-stride i32) (n-cols i32) (eps fp32)
                            (BLOCK constexpr 256))
  (let* ((row      (tl-program-id 0))
         (offs     (tl-arange 0 BLOCK))
         (mask     (< offs n-cols))
         (base     (* row row-stride))
         (x        (tl-cast (tl-load (+ in-ptr base offs) 'mask mask 'other 0.0) tl-float32))
         (w        (tl-cast (tl-load (+ w-ptr offs) 'mask mask 'other 0.0) tl-float32))
         (mean-sq  (/ (tl-sum (* x x) 'axis 0) n-cols))
         (rstd     (tl-rsqrt (+ mean-sq eps)))
         (y        (* x rstd w)))
    (tl-store (+ out-ptr base offs) y 'mask mask)))

(define-triton-fused (fused-gate x y)
  (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 (nn-softplus (- x y)))))

(define-triton-fused (fused-mlp-act x)
  (let* ((g (nn-gelu x))
         (s (nn-silu (* 0.5 x))))
    (+ (* g s) (* 0.25 (nn-relu x)) (* 0.1 (expt x 2)))))

;; CPU fallback check for define-triton-fused (always runs)
(let* ((xc (tensor-randn '(64) 'dtype 'float32 'device 'cpu 'requires-grad #t))
       (yc (tensor-randn '(64) 'dtype 'float32 'device 'cpu 'requires-grad #t))
       (out-c (fused-gate xc yc))
       (ref-c (+ (* (nn-sigmoid (+ xc yc)) (tanh xc)) (* 0.5 (nn-softplus (- xc yc))))))
  (assert-close "define-triton-fused CPU fallback matches eager" out-c ref-c 1e-6))

;; ==================== 2. Live GPU Execution Tests (XPU / CUDA) ====================

(if (not (triton-available?))
    (println "SKIP: No XPU or CUDA GPU available — skipping live GPU execution tests.")
    (begin
      (println "Running live Triton AOT GPU tests on backend:" dev)

      ;; --- 2a. DSL vec-add (float32) ---
      (let* ((n 100003)
             (x (tensor-randn (list n) 'dtype 'float32 'device dev))
             (y (tensor-randn (list n) 'dtype 'float32 'device dev))
             (out (tensor-empty (list n) 'dtype 'float32 'device dev)))
        (vec-add (triton-cdiv n 256) x y out n)
        (triton-sync!)
        (assert-close "DSL vec-add float32 matches PyTorch" out (+ x y) 1e-6))

      ;; --- 2b. DSL vec-add (bfloat16 dynamic specialization) ---
      (let* ((n 16384)
             (x (tensor-randn (list n) 'dtype 'bfloat16 'device dev))
             (y (tensor-randn (list n) 'dtype 'bfloat16 'device dev))
             (out (tensor-empty (list n) 'dtype 'bfloat16 'device dev)))
        (vec-add (triton-cdiv n 256) x y out n)
        (triton-sync!)
        (assert-close "DSL vec-add bfloat16 matches PyTorch"
                      (tensor-to out 'float32)
                      (tensor-to (+ x y) 'float32)
                      1e-2))

      ;; --- 2c. DSL saxpy with float scalar arg + constexpr override ('BLOCK 512) ---
      (let* ((n 32777)
             (alpha 2.75)
             (x (tensor-randn (list n) 'dtype 'float32 'device dev))
             (y (tensor-randn (list n) 'dtype 'float32 'device dev))
             (out (tensor-empty (list n) 'dtype 'float32 'device dev)))
        (saxpy (triton-cdiv n 512) x y out alpha n 'BLOCK 512)
        (triton-sync!)
        (assert-close "DSL saxpy (scalar f32 + BLOCK=512 override)"
                      out (+ (* alpha x) y) 1e-5))

      ;; --- 2d. Inline Python softmax-row (exercises shared memory on XPU!) ---
      (let* ((rows 64)
             (cols 200)
             (inp (tensor-randn (list rows cols) 'dtype 'float32 'device dev))
             (out (tensor-empty (list rows cols) 'dtype 'float32 'device dev)))
        (softmax-row rows out inp cols cols)
        (triton-sync!)
        (assert-close "define-triton-py softmax-row (shared mem) matches nn-softmax"
                      out (nn-softmax inp -1) 1e-5))

      ;; --- 2e. DSL RMSNorm (reduction + rsqrt + weight broadcast) ---
      (let* ((rows 32)
             (cols 192)
             (eps 1e-5)
             (inp (tensor-randn (list rows cols) 'dtype 'float32 'device dev))
             (w   (tensor-randn (list cols) 'dtype 'float32 'device dev))
             (out (tensor-empty (list rows cols) 'dtype 'float32 'device dev))
             (ref (* inp (tensor-rsqrt (+ (tensor-mean (* inp inp) -1 #t) eps)) w)))
        (rmsnorm-row rows out inp w cols cols eps)
        (triton-sync!)
        (assert-close "DSL rmsnorm-row matches PyTorch" out ref 1e-5))

      ;; --- 2f. RAM cache hit + fresh-process ZERO-Python disk cache hit ---
      (let* ((before-compiles (dict-ref (triton-stats) 'compiles))
             (before-mem      (dict-ref (triton-stats) 'mem-hits))
             (n 1024)
             (x (tensor-randn (list n) 'dtype 'float32 'device dev))
             (y (tensor-randn (list n) 'dtype 'float32 'device dev))
             (out (tensor-empty (list n) 'dtype 'float32 'device dev)))
        (vec-add (triton-cdiv n 256) x y out n)
        (triton-sync!)
        (assert-true "RAM cache hit increments mem-hits with 0 new compiles"
                     (and (= (dict-ref (triton-stats) 'compiles) before-compiles)
                          (> (dict-ref (triton-stats) 'mem-hits) before-mem))))

      ;; Fresh subprocess with LITORCH_TRITON_PYTHON=/nonexistent proves ZERO Python invoked on disk hit!
      (let* ((probe (shell-exec
                      "LITORCH_TRITON_PYTHON=/nonexistent/python ./litorch -e '(import \"triton\") (define-triton (vec-add (x-ptr ptr) (y-ptr ptr) (out-ptr ptr) (n i32) (BLOCK constexpr 256)) (let* ((pid (tl-program-id 0)) (offs (+ (* pid BLOCK) (tl-arange 0 BLOCK))) (mask (< offs n)) (x (tl-load (+ x-ptr offs) (quote mask) mask)) (y (tl-load (+ y-ptr offs) (quote mask) mask))) (tl-store (+ out-ptr offs) (+ x y) (quote mask) mask))) (define d (triton-backend)) (define x (tensor-ones (list 512) (quote dtype) (quote float32) (quote device) d)) (define y (tensor-ones (list 512) (quote dtype) (quote float32) (quote device) d)) (define o (tensor-empty (list 512) (quote dtype) (quote float32) (quote device) d)) (vec-add 2 x y o 512) (triton-sync!) (display (list (dict-ref (triton-stats) (quote compiles)) (dict-ref (triton-stats) (quote disk-hits)) (tensor-item (tensor-sum o))))'")))
        (assert-true "Fresh process disk-cache hit runs with ZERO Python (compiles=0, disk-hits=1)"
                     (and (= (car probe) 0)
                          (string=? (cadr probe) "(0 1 1024.0)"))))

      ;; --- 2g. define-triton-autograd custom forward+backward GPU op ---
      (define-triton (scale-shift-fwd (x-ptr ptr) (out-ptr ptr) (s fp32) (b fp32) (n i32) (BLOCK constexpr 256))
        (let* ((pid  (tl-program-id 0))
               (offs (+ (* pid BLOCK) (tl-arange 0 BLOCK)))
               (mask (< offs n))
               (x    (tl-load (+ x-ptr offs) 'mask mask)))
          (tl-store (+ out-ptr offs) (+ (* s x) b) 'mask mask)))

      (define-triton (scale-shift-bwd (go-ptr ptr) (gx-ptr ptr) (s fp32) (n i32) (BLOCK constexpr 256))
        (let* ((pid  (tl-program-id 0))
               (offs (+ (* pid BLOCK) (tl-arange 0 BLOCK)))
               (mask (< offs n))
               (go   (tl-load (+ go-ptr offs) 'mask mask)))
          (tl-store (+ gx-ptr offs) (* s go) 'mask mask)))

      (define-triton-autograd triton-affine-3x-plus-1
        (lambda (ctx x)
          (let* ((xc (tensor-contiguous x))
                 (n  (tensor-numel xc))
                 (out (tensor-empty (tensor-shape xc) 'dtype (tensor-dtype xc) 'device (tensor-device xc))))
            (scale-shift-fwd (triton-cdiv n 256) xc out 3.0 1.0 n)
            out))
        (lambda (ctx grad-out)
          (let* ((gc (tensor-contiguous grad-out))
                 (n  (tensor-numel gc))
                 (gx (tensor-empty (tensor-shape gc) 'dtype (tensor-dtype gc) 'device (tensor-device gc))))
            (scale-shift-bwd (triton-cdiv n 256) gc gx 3.0 n)
            gx)))

      (let* ((x (tensor-randn '(2048) 'dtype 'float32 'device dev 'requires-grad #t))
             (y (triton-affine-3x-plus-1 x))
             (loss (tensor-sum (* y y)))
             (xr (tensor-detach x)))
        (tensor-backward! loss)
        (tensor-requires-grad! xr #t)
        (let* ((yr (+ (* 3.0 xr) 1.0))
               (lr (tensor-sum (* yr yr))))
          (tensor-backward! lr)
          (assert-close "define-triton-autograd forward matches PyTorch" y yr 1e-5)
          (assert-close "define-triton-autograd backward matches PyTorch" (tensor-grad x) (tensor-grad xr) 1e-4)))

      ;; --- 2h. define-triton-fused automatic forward+backward GPU kernel (fp32) ---
      (let* ((x (tensor-randn '(8192) 'dtype 'float32 'device dev 'requires-grad #t))
             (y (tensor-randn '(8192) 'dtype 'float32 'device dev 'requires-grad #t))
             (w (tensor-randn '(8192) 'dtype 'float32 'device dev))
             (out (fused-gate x y))
             (xr (tensor-detach x))
             (yr (tensor-detach y)))
        (tensor-backward! (tensor-sum (* out w)))
        (tensor-requires-grad! xr #t)
        (tensor-requires-grad! yr #t)
        (let ((ref (+ (* (nn-sigmoid (+ xr yr)) (tanh xr)) (* 0.5 (nn-softplus (- xr yr))))))
          (tensor-backward! (tensor-sum (* ref w)))
          (assert-close "define-triton-fused (2-input) forward matches PyTorch" out ref 1e-5)
          (assert-close "define-triton-fused (2-input) d/dx matches PyTorch" (tensor-grad x) (tensor-grad xr) 1e-4)
          (assert-close "define-triton-fused (2-input) d/dy matches PyTorch" (tensor-grad y) (tensor-grad yr) 1e-4)))

      ;; --- 2i. define-triton-fused with let*, GELU, SiLU, ReLU, expt (fp32) ---
      (let* ((x (tensor-randn '(4096) 'dtype 'float32 'device dev 'requires-grad #t))
             (w (tensor-randn '(4096) 'dtype 'float32 'device dev))
             (out (fused-mlp-act x))
             (xr (tensor-detach x)))
        (tensor-backward! (tensor-sum (* out w)))
        (tensor-requires-grad! xr #t)
        (let* ((g (nn-gelu xr))
               (s (nn-silu (* 0.5 xr)))
               (ref (+ (* g s) (* 0.25 (nn-relu xr)) (* 0.1 (* xr xr)))))
          (tensor-backward! (tensor-sum (* ref w)))
          (assert-close "define-triton-fused (let*/GELU/SiLU/ReLU/x^2) forward" out ref 1e-5)
          (assert-close "define-triton-fused (let*/GELU/SiLU/ReLU/x^2) d/dx" (tensor-grad x) (tensor-grad xr) 1e-4)))

      ;; --- 2j. define-triton-fused on bfloat16 tensors ---
      (let* ((x (tensor-randn '(4096) 'dtype 'bfloat16 'device dev 'requires-grad #t))
             (y (tensor-randn '(4096) 'dtype 'bfloat16 'device dev 'requires-grad #t))
             (out (fused-gate x y))
             (xr (tensor-to (tensor-detach x) 'float32))
             (yr (tensor-to (tensor-detach y) 'float32)))
        (tensor-backward! (tensor-sum out))
        (tensor-requires-grad! xr #t)
        (tensor-requires-grad! yr #t)
        (let ((ref (+ (* (nn-sigmoid (+ xr yr)) (tanh xr)) (* 0.5 (nn-softplus (- xr yr))))))
          (tensor-backward! (tensor-sum ref))
          (assert-close "define-triton-fused bfloat16 forward"
                        (tensor-to out 'float32) ref 2e-2)
          (assert-close "define-triton-fused bfloat16 d/dx"
                        (tensor-to (tensor-grad x) 'float32) (tensor-grad xr) 3e-2)))

      ;; --- 2k. Effortless inline `triton-map` + scalar & 1D broadcast autograd ---
      (let* ((x (tensor-randn '(16 64) 'dtype 'float32 'device dev 'requires-grad #t))
             (b (tensor-randn '(64)    'dtype 'float32 'device dev 'requires-grad #t))
             (w (tensor-randn '(16 64) 'dtype 'float32 'device dev))
             (alpha 0.75)
             (out (triton-map (lambda (u bias s) (+ (* s (nn-silu u)) bias)) x b alpha))
             (xr (tensor-detach x))
             (br (tensor-detach b)))
        (tensor-backward! (tensor-sum (* out w)))
        (tensor-requires-grad! xr #t)
        (tensor-requires-grad! br #t)
        (let ((ref (+ (* alpha (nn-silu xr)) br)))
          (tensor-backward! (tensor-sum (* ref w)))
          (assert-close "triton-map (scalar + 1D bias broadcast) forward" out ref 1e-5)
          (assert-close "triton-map (scalar + 1D bias broadcast) d/dx" (tensor-grad x) (tensor-grad xr) 1e-4)
          (assert-close "triton-map (scalar + 1D bias broadcast) d/dbias" (tensor-grad b) (tensor-grad br) 1e-3)))

      ;; --- 2l. Built-in `triton-rmsnorm` (3D [B, T, C] forward + exact dx & dw) ---
      (let* ((x (tensor-randn '(4 16 192) 'dtype 'float32 'device dev 'requires-grad #t))
             (g (tensor-randn '(192)      'dtype 'float32 'device dev 'requires-grad #t))
             (w (tensor-randn '(4 16 192) 'dtype 'float32 'device dev))
             (out (triton-rmsnorm x g 1e-5))
             (xr (tensor-detach x))
             (gr (tensor-detach g)))
        (tensor-backward! (tensor-sum (* out w)))
        (tensor-requires-grad! xr #t)
        (tensor-requires-grad! gr #t)
        (let ((ref (* xr (tensor-rsqrt (+ (tensor-mean (* xr xr) -1 #t) 1e-5)) gr)))
          (tensor-backward! (tensor-sum (* ref w)))
          (assert-close "triton-rmsnorm 3D forward" out ref 1e-5)
          (assert-close "triton-rmsnorm 3D d/dx" (tensor-grad x) (tensor-grad xr) 1e-4)
          (assert-close "triton-rmsnorm 3D d/dw" (tensor-grad g) (tensor-grad gr) 1e-3)))

      ;; --- 2m. Built-in `triton-add-rmsnorm` (fused residual + RMSNorm fwd + bwd) ---
      (let* ((x (tensor-randn '(8 128) 'dtype 'float32 'device dev 'requires-grad #t))
             (r (tensor-randn '(8 128) 'dtype 'float32 'device dev 'requires-grad #t))
             (g (tensor-randn '(128)   'dtype 'float32 'device dev 'requires-grad #t))
             (w (tensor-randn '(8 128) 'dtype 'float32 'device dev))
             (out (triton-add-rmsnorm x r g 1e-6))
             (xr (tensor-detach x))
             (rr (tensor-detach r))
             (gr (tensor-detach g)))
        (tensor-backward! (tensor-sum (* out w)))
        (tensor-requires-grad! xr #t)
        (tensor-requires-grad! rr #t)
        (tensor-requires-grad! gr #t)
        (let* ((h (+ xr rr))
               (ref (* h (tensor-rsqrt (+ (tensor-mean (* h h) -1 #t) 1e-6)) gr)))
          (tensor-backward! (tensor-sum (* ref w)))
          (assert-close "triton-add-rmsnorm forward" out ref 1e-5)
          (assert-close "triton-add-rmsnorm d/dx" (tensor-grad x) (tensor-grad xr) 1e-4)
          (assert-close "triton-add-rmsnorm d/dres" (tensor-grad r) (tensor-grad rr) 1e-4)
          (assert-close "triton-add-rmsnorm d/dw" (tensor-grad g) (tensor-grad gr) 1e-3)))

      ;; --- 2n. Built-in `triton-layernorm` (forward + exact dx, dw, db) ---
      (let* ((x (tensor-randn '(8 16 192) 'dtype 'float32 'device dev 'requires-grad #t))
             (g (tensor-randn '(192)      'dtype 'float32 'device dev 'requires-grad #t))
             (b (tensor-randn '(192)      'dtype 'float32 'device dev 'requires-grad #t))
             (w (tensor-randn '(8 16 192) 'dtype 'float32 'device dev))
             (out (triton-layernorm x g b 1e-5))
             (xr (tensor-detach x))
             (gr (tensor-detach g))
             (br (tensor-detach b)))
        (tensor-backward! (tensor-sum (* out w)))
        (tensor-requires-grad! xr #t)
        (tensor-requires-grad! gr #t)
        (tensor-requires-grad! br #t)
        (let ((ref (nn-layer-norm xr '(192) gr br 1e-5)))
          (tensor-backward! (tensor-sum (* ref w)))
          (assert-close "triton-layernorm forward" out ref 1e-5)
          (assert-close "triton-layernorm d/dx" (tensor-grad x) (tensor-grad xr) 1e-4)
          (assert-close "triton-layernorm d/dw" (tensor-grad g) (tensor-grad gr) 1e-3)
          (assert-close "triton-layernorm d/db" (tensor-grad b) (tensor-grad br) 1e-3)))

      ;; --- 2o. Built-in `triton-softmax` (forward + exact backward) ---
      (let* ((x (tensor-randn '(32 200) 'dtype 'float32 'device dev 'requires-grad #t))
             (w (tensor-randn '(32 200) 'dtype 'float32 'device dev))
             (out (triton-softmax x))
             (xr (tensor-detach x)))
        (tensor-backward! (tensor-sum (* out w)))
        (tensor-requires-grad! xr #t)
        (let ((ref (nn-softmax xr -1)))
          (tensor-backward! (tensor-sum (* ref w)))
          (assert-close "triton-softmax forward" out ref 1e-5)
          (assert-close "triton-softmax d/dx" (tensor-grad x) (tensor-grad xr) 1e-5)))

      ;; --- 2p. Built-in `triton-swiglu` & `triton-geglu` (forward + exact backward) ---
      (let* ((g (tensor-randn '(16 256) 'dtype 'float32 'device dev 'requires-grad #t))
             (u (tensor-randn '(16 256) 'dtype 'float32 'device dev 'requires-grad #t))
             (w (tensor-randn '(16 256) 'dtype 'float32 'device dev))
             (out (triton-swiglu g u))
             (gr (tensor-detach g))
             (ur (tensor-detach u)))
        (tensor-backward! (tensor-sum (* out w)))
        (tensor-requires-grad! gr #t)
        (tensor-requires-grad! ur #t)
        (let ((ref (* (nn-silu gr) ur)))
          (tensor-backward! (tensor-sum (* ref w)))
          (assert-close "triton-swiglu forward" out ref 1e-5)
          (assert-close "triton-swiglu d/dgate" (tensor-grad g) (tensor-grad gr) 1e-4)
          (assert-close "triton-swiglu d/dup" (tensor-grad u) (tensor-grad ur) 1e-4)))

      ;; --- 2q. Built-in tiled streaming `triton-cross-entropy` (multi-tile V=2500 > BLOCK=1024!) ---
      (let* ((N 32)
             (V 2500)
             (logits (tensor-randn (list N V) 'dtype 'float32 'device dev 'requires-grad #t))
             (targets (tensor-to (tensor-randint 0 V (list N) 'device dev) 'int64))
             (loss (triton-cross-entropy logits targets))
             (lr (tensor-detach logits)))
        (tensor-backward! loss)
        (tensor-requires-grad! lr #t)
        (let ((ref-loss (nn-cross-entropy lr targets)))
          (tensor-backward! ref-loss)
          (assert-close "triton-cross-entropy multi-tile (V=2500) forward loss" loss ref-loss 1e-4)
          (assert-close "triton-cross-entropy multi-tile (V=2500) d/dlogits"
                        (tensor-grad logits) (tensor-grad lr) 1e-5)))

      ;; --- 2r. Persistent GPU `triton-autotune` ---
      (let* ((tuned-add
               (triton-autotune vec-add
                 (lambda (cfg args) (triton-cdiv (list-ref args 3) (cdr (assq 'BLOCK cfg))))
                 '(((BLOCK . 128) (num-warps . 4))
                   ((BLOCK . 256) (num-warps . 4))
                   ((BLOCK . 512) (num-warps . 8)))
                 'warmup 2 'iters 4))
             (n 16384)
             (x (tensor-randn (list n) 'dtype 'float32 'device dev))
             (y (tensor-randn (list n) 'dtype 'float32 'device dev))
             (out (tensor-empty (list n) 'dtype 'float32 'device dev)))
        (tuned-add x y out n)
        (tuned-add x y out n)
        (triton-sync!)
        (assert-close "triton-autotune produces exact result" out (+ x y) 1e-6))))

(println "=== Triton GPU Test Summary ===" pass-count "passed," fail-count "failed ===")
(when (> fail-count 0)
  (exit 1))
