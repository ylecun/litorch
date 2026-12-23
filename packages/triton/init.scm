;; ============================================================================
;; packages/triton/init.scm — Zero-Python-at-Runtime AOT Triton GPU Kernels
;; ============================================================================
;;
;; Compiles Triton GPU kernels AOT to native SPIR-V (Intel Arc XPU) or
;; CUBIN/PTX (NVIDIA CUDA) once per unique `(source, signature, constexprs)`
;; hash, caches the compiled binary in `build/triton_cache/`, and launches it
;; directly on PyTorch's active GPU stream via `build/liblitorch_triton.so`
;; with ZERO Python at runtime.
;;
;; Public API:
;;   (define-triton (name (x *fp32) ... (BLOCK constexpr 256)) body...)
;;   (define-triton-py name (params...) python-source)
;;   (define-triton-autograd name fwd-fn bwd-fn)
;;   (define-triton-fused (name x y ...) expr)
;;   (triton-cdiv n d)
;;   (triton-available?)
;;   (triton-backend)
;;   (triton-sync!)
;;   (triton-source fn)
;;   (triton-fused-source name params expr)
;;   (triton-clear-cache!)
;;   (triton-stats)

(define __doc__ "Zero-Python-at-runtime AOT Triton GPU kernels for Intel Arc XPU (SPIR-V via SYCL/Level Zero) and NVIDIA CUDA (CUBIN/PTX). Provides homoiconic S-expression Triton DSL (`define-triton`), inline Python `@triton.jit` (`define-triton-py`), differentiable custom ops (`define-triton-autograd`), and automatic fused forward+backward elementwise GPU kernel synthesis (`define-triton-fused`).")

;; Ensure LibTorch is loaded first so XPU/CUDA streams are initialized cleanly
(torch-devices)

;; Load native C++17 Triton GPU launcher extension on demand
(unless (try (begin triton-runtime-backend #t) (catch _ #f))
  (let* ((exe-dir (executable-dir))
         (so (or (resolve-load-path "build/liblitorch_triton.so")
                 (and (file-exists? "build/liblitorch_triton.so") "build/liblitorch_triton.so")
                 (and exe-dir (file-exists? (string-append exe-dir "/build/liblitorch_triton.so"))
                      (string-append exe-dir "/build/liblitorch_triton.so"))
                 (error "packages/triton: build/liblitorch_triton.so not found — run `make USE_XPU=1 triton` (or `make USE_CUDA=1 triton`)"))))
    (ffi-load-extension so)))

;; Load DSL & homoiconic fuser submodules from the same directory
(let ((pkg-dir (let ((p (resolve-load-path "packages/triton/dsl.scm")))
                 (if p
                     (substring p 0 (- (string-length p) (string-length "/dsl.scm")))
                     "packages/triton"))))
  (load (string-append pkg-dir "/dsl.scm"))
  (load (string-append pkg-dir "/fuse.scm")))

;; ==================== Configuration & Runtime State ====================

(define *triton-cache-dir*
  (let ((env (getenv "LITORCH_TRITON_CACHE")))
    (if (and env (> (string-length env) 0))
        env
        "build/triton_cache")))

(define *triton-verbose* #f)
(define *triton-handle-cache* (make-dict))
(define *triton-source-registry* (make-dict))
(define *triton-compile-count* 0)
(define *triton-disk-hits* 0)
(define *triton-mem-hits* 0)

(define (triton-backend)
  "Return active GPU backend symbol for Triton (`'xpu`, `'cuda`, or `'none`)."
  (triton-runtime-backend))

(define (triton-available?)
  "Return `#t` if a GPU backend (Intel Arc XPU or NVIDIA CUDA) is available for Triton."
  (not (eq? (triton-runtime-backend) 'none)))

(define (triton-cdiv n d)
  "Ceiling integer division `(n + d - 1) // d` for computing Triton 1D/2D/3D launch grids."
  (quotient (+ n (- d 1)) d))

(define (triton-stats)
  "Return a dict with AOT compilation and cache statistics (`'compiles`, `'disk-hits`, `'mem-hits`, `'cache-dir`, `'backend`)."
  (let ((d (make-dict)))
    (dict-set! d 'backend (triton-runtime-backend))
    (dict-set! d 'cache-dir *triton-cache-dir*)
    (dict-set! d 'compiles *triton-compile-count*)
    (dict-set! d 'disk-hits *triton-disk-hits*)
    (dict-set! d 'mem-hits *triton-mem-hits*)
    d))

(define (triton-clear-cache!)
  "Clear both the in-memory Triton kernel handle cache and the on-disk AOT cache directory."
  (set! *triton-handle-cache* (make-dict))
  (when (file-exists? *triton-cache-dir*)
    (remove-path! *triton-cache-dir*))
  (mkdir-p *triton-cache-dir*)
  #t)

(define (triton-source fn-or-name)
  "Return the generated `@triton.jit` Python source string for a `define-triton` / `define-triton-py` / `define-triton-fused` function."
  (let ((key (if (symbol? fn-or-name) fn-or-name fn-or-name)))
    (or (dict-ref *triton-source-registry* key #f)
        (error "triton-source: no registered Triton source for" fn-or-name))))

;; ==================== Self-Contained Hash & Minimal JSON Parser ====================

(define (%triton-fnv1a-hex str)
  ;; Fast C++ FNV-1a hash from core LiTorch (`hash-string`)
  (hash-string str))

(define (%triton-digit-char? c)
  (not (not (memq c '(#\0 #\1 #\2 #\3 #\4 #\5 #\6 #\7 #\8 #\9)))))

(define (%triton-parse-json s)
  ;; Lightweight recursive-descent JSON parser (objects -> dict with string keys, arrays -> list)
  (let ((n (string-length s))
        (pos 0))
    (define (skip-ws!)
      (let loop ()
        (when (< pos n)
          (let ((c (string-ref s pos)))
            (when (or (eq? c #\space) (eq? c #\tab) (eq? c #\newline) (eq? c #\return))
              (set! pos (+ pos 1))
              (loop))))))
    (define (peek)
      (skip-ws!)
      (if (< pos n) (string-ref s pos) #f))
    (define (parse-str)
      (set! pos (+ pos 1)) ; skip '"'
      (let loop ((acc '()))
        (if (>= pos n)
            (error "triton json: unterminated string")
            (let ((c (string-ref s pos)))
              (set! pos (+ pos 1))
              (cond
                ((eq? c #\") (string-join (reverse acc) ""))
                ((eq? c #\\)
                 (let ((e (string-ref s pos)))
                   (set! pos (+ pos 1))
                   (loop (cons (cond ((eq? e #\n) "\n")
                                     ((eq? e #\t) "\t")
                                     ((eq? e #\r) "\r")
                                     (else (substring s (- pos 1) pos)))
                               acc))))
                (else (loop (cons (substring s (- pos 1) pos) acc))))))))
    (define (parse-num)
      (let ((start pos))
        (let loop ()
          (when (< pos n)
            (let ((c (string-ref s pos)))
              (when (or (%triton-digit-char? c) (eq? c #\-) (eq? c #\+)
                        (eq? c #\.) (eq? c #\e) (eq? c #\E))
                (set! pos (+ pos 1))
                (loop)))))
        (string->number (substring s start pos))))
    (define (parse-arr)
      (set! pos (+ pos 1)) ; skip '['
      (if (equal? (peek) #\])
          (begin (set! pos (+ pos 1)) '())
          (let loop ((acc '()))
            (let ((v (parse-val)))
              (let ((c (peek)))
                (cond
                  ((equal? c #\,) (set! pos (+ pos 1)) (loop (cons v acc)))
                  ((equal? c #\]) (set! pos (+ pos 1)) (reverse (cons v acc)))
                  (else (error "triton json: expected , or ]"))))))))
    (define (parse-obj)
      (set! pos (+ pos 1)) ; skip '{'
      (let ((d (make-dict)))
        (if (equal? (peek) #\})
            (begin (set! pos (+ pos 1)) d)
            (let loop ()
              (skip-ws!)
              (let ((k (parse-str)))
                (skip-ws!)
                (unless (and (< pos n) (eq? (string-ref s pos) #\:))
                  (error "triton json: expected :"))
                (set! pos (+ pos 1))
                (let ((v (parse-val)))
                  (dict-set! d k v)
                  (let ((c (peek)))
                    (cond
                      ((equal? c #\,) (set! pos (+ pos 1)) (loop))
                      ((equal? c #\}) (set! pos (+ pos 1)) d)
                      (else (error "triton json: expected , or }"))))))))))
    (define (parse-val)
      (let ((c (peek)))
        (cond
          ((not c) (error "triton json: unexpected end of input"))
          ((eq? c #\") (parse-str))
          ((eq? c #\{) (parse-obj))
          ((eq? c #\[) (parse-arr))
          ((eq? c #\t) (set! pos (+ pos 4)) #t)
          ((eq? c #\f) (set! pos (+ pos 5)) #f)
          ((eq? c #\n) (set! pos (+ pos 4)) '())
          (else (parse-num)))))
    (parse-val)))

;; ==================== Compile-Time-Only AOT Compiler Driver ====================

(define (%triton-shell-quote s)
  (let ((n (string-length s)))
    (let loop ((i 0) (acc (list "'")))
      (if (>= i n)
          (string-join (reverse (cons "'" acc)) "")
          (let ((c (string-ref s i)))
            (if (eq? c #\')
                (loop (+ i 1) (cons "'\\''" acc))
                (loop (+ i 1) (cons (substring s i (+ i 1)) acc))))))))

(define (%triton-find-python)
  (let* ((env-py (getenv "LITORCH_TRITON_PYTHON"))
         (exe-dir (executable-dir))
         (opt-rel ".opt/torch-xpu/bin/python")
         (opt-exe (and exe-dir (string-append exe-dir "/.opt/torch-xpu/bin/python"))))
    (cond
      ((and env-py (> (string-length env-py) 0)) env-py)
      ((file-exists? opt-rel) opt-rel)
      ((and opt-exe (file-exists? opt-exe)) opt-exe)
      (else "python3"))))

(define (%triton-find-aot-script)
  (let ((exe-dir (executable-dir)))
    (or (resolve-load-path "scripts/triton_aot_compile.py")
        (and (file-exists? "scripts/triton_aot_compile.py") "scripts/triton_aot_compile.py")
        (and exe-dir (file-exists? (string-append exe-dir "/scripts/triton_aot_compile.py"))
             (string-append exe-dir "/scripts/triton_aot_compile.py"))
        (error "triton: scripts/triton_aot_compile.py not found"))))

(define (%triton-infer-arg-type val)
  (cond
    ((tensor? val)
     (let ((dt (tensor-dtype val)))
       (cond
         ((eq? dt 'float32)  "*fp32")
         ((eq? dt 'bfloat16) "*bf16")
         ((eq? dt 'float16)  "*fp16")
         ((eq? dt 'float64)  "*fp64")
         ((eq? dt 'int32)    "*i32")
         ((eq? dt 'int64)    "*i64")
         ((eq? dt 'int16)    "*i16")
         ((eq? dt 'int8)     "*i8")
         ((eq? dt 'uint8)    "*u8")
         ((eq? dt 'bool)     "*i1")
         (else (error "triton: unsupported tensor dtype" dt)))))
    ((integer? val) "i32")
    ((number? val)  "fp32")
    ((boolean? val) "i1")
    (else (error "triton: cannot infer Triton type for argument" val))))

(define (%triton-resolve-signature rt-specs call-args)
  (unless (= (length rt-specs) (length call-args))
    (error "triton: kernel arity mismatch — expected" (length rt-specs) "got" (length call-args)))
  (map (lambda (spec arg)
         (let ((pname (%triton-ident (car spec)))
               (pty (cdr spec)))
           (cons pname (if (eq? pty 'auto) (%triton-infer-arg-type arg) pty))))
       rt-specs call-args))

(define (%triton-ensure-loaded py-src py-kernel-name sig-alist ce-alist num-warps num-stages)
  ;; Return integer native kernel handle from RAM cache, disk cache, or AOT compile.
  (let* ((backend (symbol->string (triton-runtime-backend)))
         (sig-str (string-join (map (lambda (kv) (string-append (car kv) ":" (cdr kv))) sig-alist) ","))
         (ce-str  (string-join (map (lambda (kv)
                                      (let ((v (cdr kv)))
                                        (string-append (car kv) ":"
                                                       (cond ((boolean? v) (if v "True" "False"))
                                                             ((number? v)  (number->string v))
                                                             ((symbol? v)  (symbol->string v))
                                                             (else v)))))
                                    ce-alist) ","))
         (key-material (string-append backend "|" py-kernel-name "|" sig-str "|" ce-str "|"
                                      (number->string num-warps) "|" (number->string num-stages)
                                      "|" py-src))
         (cache-key (string-append py-kernel-name "_" (%triton-fnv1a-hex key-material)))
         (mem-hit (dict-ref *triton-handle-cache* cache-key #f)))
    (if mem-hit
        (begin
          (set! *triton-mem-hits* (+ *triton-mem-hits* 1))
          mem-hit)
        (let* ((prefix (string-append *triton-cache-dir* "/" cache-key))
               (meta-path (string-append prefix ".json"))
               (src-path  (string-append prefix ".py")))
          (mkdir-p *triton-cache-dir*)
          (if (file-exists? meta-path)
              (set! *triton-disk-hits* (+ *triton-disk-hits* 1))
              (begin
                ;; Cache miss: invoke Python + Triton AOT compiler ONCE
                (write-file src-path py-src)
                (let* ((py (%triton-find-python))
                       (script (%triton-find-aot-script))
                       (sys-libstd "/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
                       (preload (if (file-exists? sys-libstd)
                                    (string-append "LD_PRELOAD=" (%triton-shell-quote sys-libstd) " ")
                                    ""))
                       (cmd (string-append
                              preload
                              (%triton-shell-quote py) " "
                              (%triton-shell-quote script)
                              " --src " (%triton-shell-quote src-path)
                              " --kernel " (%triton-shell-quote py-kernel-name)
                              " --sig " (%triton-shell-quote sig-str)
                              (if (> (string-length ce-str) 0)
                                  (string-append " --constexprs " (%triton-shell-quote ce-str))
                                  "")
                              " --out-prefix " (%triton-shell-quote prefix)
                              " --backend " backend
                              " --num-warps " (number->string num-warps)
                              " --num-stages " (number->string num-stages)))
                       (res (begin
                              (when *triton-verbose*
                                (println "[triton] AOT compiling" py-kernel-name "(" backend ") ->" prefix))
                              (shell-exec cmd)))
                       (code (car res))
                       (out (cadr res)))
                  (unless (= code 0)
                    (error (string-append "triton AOT compilation failed for " py-kernel-name ":\n" out)))
                  (set! *triton-compile-count* (+ *triton-compile-count* 1)))))
          ;; Load native binary from disk into GPU runtime (ZERO Python!)
          (let* ((meta (%triton-parse-json (read-file meta-path)))
                 (m-backend (dict-ref meta "backend"))
                 (m-bin     (dict-ref meta "binary_path"))
                 (m-name    (dict-ref meta "kernel_name"))
                 (m-warps   (dict-ref meta "num_warps"))
                 (m-tpw     (dict-ref meta "threads_per_warp"))
                 (m-shared  (dict-ref meta "shared"))
                 (m-flags   (dict-ref meta "build_flags"))
                 (m-types   (dict-ref meta "arg_types"))
                 (handle (triton-load-kernel! m-backend m-bin m-name m-warps m-tpw m-shared m-flags m-types)))
            (dict-set! *triton-handle-cache* cache-key handle)
            handle)))))

;; ==================== Runtime Kernel Wrapper Builder ====================

(define (%triton-parse-grid g)
  (cond
    ((integer? g) (list g 1 1))
    ((and (pair? g) (null? (cdr g))) (list (car g) 1 1))
    ((and (pair? g) (pair? (cdr g)) (null? (cddr g))) (list (car g) (cadr g) 1))
    ((and (pair? g) (pair? (cdr g)) (pair? (cddr g))) (list (car g) (cadr g) (caddr g)))
    (else (error "triton: invalid grid specification (expected int or 1-3 element list)" g))))

(define (%triton-split-call-args n-rt all-args)
  ;; First `n-rt` elements are positional runtime kernel args; trailing pairs are keyword options
  ;; (`'num-warps`, `'num-stages`, or constexpr overrides like `'BLOCK 512`).
  (let loop ((i 0) (xs all-args) (pos '()))
    (cond
      ((= i n-rt) (list (reverse pos) xs))
      ((null? xs) (error "triton: too few runtime arguments for kernel"))
      (else (loop (+ i 1) (cdr xs) (cons (car xs) pos))))))

(define (%triton-make-kernel-callable name py-src rt-specs ce-specs)
  (let* ((py-name (%triton-ident name))
         (n-rt (length rt-specs))
         (fn
           (lambda (grid . rest)
             (unless (triton-available?)
               (error "triton: no XPU or CUDA GPU device available"))
             (let* ((split (%triton-split-call-args n-rt rest))
                    (rt-args (car split))
                    (opts (cadr split))
                    (num-warps 4)
                    (num-stages 2)
                    (ce-overrides (make-dict)))
               ;; Parse optional keyword overrides
               (let oloop ((xs opts))
                 (when (pair? xs)
                   (when (null? (cdr xs))
                     (error "triton: missing value for keyword option" (car xs)))
                   (let ((k (car xs)) (v (cadr xs)))
                     (cond
                       ((eq? k 'num-warps)  (set! num-warps v))
                       ((eq? k 'num-stages) (set! num-stages v))
                       (else (dict-set! ce-overrides (%triton-ident k) v))))
                   (oloop (cddr xs))))
               (let* ((sig-alist (%triton-resolve-signature rt-specs rt-args))
                      (ce-alist
                        (map (lambda (spec)
                               (let* ((k (%triton-ident (car spec)))
                                      (v (dict-ref ce-overrides k (cdr spec))))
                                 (when (eq? v #f)
                                   (error "triton: missing required constexpr value for" (car spec)))
                                 (cons k v)))
                             ce-specs))
                      (g (%triton-parse-grid grid))
                      (handle (%triton-ensure-loaded py-src py-name sig-alist ce-alist num-warps num-stages)))
                 (triton-launch! handle (car g) (cadr g) (caddr g) rt-args))))))
    (dict-set! *triton-source-registry* name py-src)
    (dict-set! *triton-source-registry* fn py-src)
    fn))

;; ==================== Public User-Facing Macros ====================

(define-macro (define-triton header . body)
  "Define a homoiconic S-expression Triton GPU kernel compiled AOT to SPIR-V/CUBIN.
Usage:
  (define-triton (vec-add (x *fp32) (y *fp32) (out *fp32) (n i32) (BLOCK constexpr 256))
    (let* ((pid  (tl-program-id 0))
           (offs (+ (* pid BLOCK) (tl-arange 0 BLOCK)))
           (mask (< offs n)))
      (tl-store (+ out offs) (+ (tl-load (+ x offs) 'mask mask)
                                (tl-load (+ y offs) 'mask mask))
                'mask mask)))"
  (let* ((kname (car header))
         (params (cdr header))
         (parsed (triton-parse-param-specs params))
         (rt-specs (car parsed))
         (ce-specs (cadr parsed))
         (py-src (triton-dsl->python kname params body)))
    `(define ,kname
       (,%triton-make-kernel-callable ',kname ,py-src ',rt-specs ',ce-specs))))

(define-macro (define-triton-py name params py-source)
  "Define a Triton GPU kernel from raw inline `@triton.jit` Python source, compiled AOT and cached.
Usage:
  (define-triton-py my-kernel ((x *fp32) (out *fp32) (n i32) (BLOCK constexpr 256))
    \"import triton\\nimport triton.language as tl\\n@triton.jit\\ndef my_kernel(...): ...\")"
  (let* ((parsed (triton-parse-param-specs params))
         (rt-specs (car parsed))
         (ce-specs (cadr parsed)))
    `(define ,name
       (,%triton-make-kernel-callable ',name ,py-source ',rt-specs ',ce-specs))))

(define-macro (define-triton-autograd name fwd-fn bwd-fn)
  "Bind `name` to a differentiable PyTorch `autograd-function` backed by Triton forward & backward closures."
  `(define ,name (autograd-function ,fwd-fn ,bwd-fn)))

(define (%triton-gpu-tensor? t)
  (and (tensor? t)
       (let ((dev (symbol->string (tensor-device t))))
         (or (%triton-string-starts-with? dev "xpu")
             (%triton-string-starts-with? dev "cuda")))))

(define (%triton-same-shape? tensors)
  (if (or (null? tensors) (null? (cdr tensors)))
      #t
      (let ((s0 (tensor-shape (car tensors))))
        (let loop ((xs (cdr tensors)))
          (cond ((null? xs) #t)
                ((not (equal? (tensor-shape (car xs)) s0)) #f)
                (else (loop (cdr xs))))))))

(define (%triton-make-fused-op name params expr fallback-fn)
  (let* ((srcs (triton-fused-source name params expr))
         (fwd-src (car srcs))
         (bwd-src (cadr srcs))
         (base (%triton-ident name))
         (fwd-rt-specs (append (map (lambda (p) (cons (string->symbol (string-append (%triton-ident p) "_ptr")) 'auto)) params)
                               (list (cons 'out_ptr 'auto) (cons 'n_elements "i32"))))
         (bwd-rt-specs (append (map (lambda (p) (cons (string->symbol (string-append (%triton-ident p) "_ptr")) 'auto)) params)
                               (list (cons 'grad_out_ptr 'auto))
                               (map (lambda (p) (cons (string->symbol (string-append "grad_" (%triton-ident p) "_ptr")) 'auto)) params)
                               (list (cons 'n_elements "i32"))))
         (ce-specs (list (cons 'BLOCK 256)))
         (fwd-kernel (%triton-make-kernel-callable (string->symbol (string-append base "_fwd"))
                                                   fwd-src fwd-rt-specs ce-specs))
         (bwd-kernel (%triton-make-kernel-callable (string->symbol (string-append base "_bwd"))
                                                   bwd-src bwd-rt-specs ce-specs))
         (n-params (length params))
         (ag-fn
           (autograd-function
             (lambda (ctx . inputs)
               (let* ((c-inputs (map tensor-contiguous inputs))
                      (t0 (car c-inputs))
                      (shape (tensor-shape t0))
                      (dt (tensor-dtype t0))
                      (dev (tensor-device t0))
                      (n (tensor-numel t0))
                      (out (tensor-empty shape 'dtype dt 'device dev))
                      (grid (triton-cdiv n 256)))
                 (apply autograd-save! (cons ctx c-inputs))
                 (apply fwd-kernel (append (list grid) c-inputs (list out n)))
                 out))
             (lambda (ctx grad-out)
               (let* ((saved (autograd-saved ctx))
                      (g-out (tensor-contiguous grad-out))
                      (t0 (car saved))
                      (shape (tensor-shape t0))
                      (dt (tensor-dtype t0))
                      (dev (tensor-device t0))
                      (n (tensor-numel t0))
                      (grads (map (lambda (_) (tensor-empty shape 'dtype dt 'device dev)) saved))
                      (grid (triton-cdiv n 256)))
                 (apply bwd-kernel (append (list grid) saved (list g-out) grads (list n)))
                 (if (= n-params 1) (car grads) grads)))))
         (wrapper
           (lambda args
             (if (and (triton-available?)
                      (= (length args) n-params)
                      (every %triton-gpu-tensor? args)
                      (%triton-same-shape? args))
                 (apply ag-fn args)
                 (apply fallback-fn args)))))
    (dict-set! *triton-source-registry* name (string-append "# === FORWARD ===\n" fwd-src "\n# === BACKWARD ===\n" bwd-src))
    (dict-set! *triton-source-registry* wrapper (string-append "# === FORWARD ===\n" fwd-src "\n# === BACKWARD ===\n" bwd-src))
    wrapper))

(define-macro (define-triton-fused header expr)
  "Automatically synthesize BOTH forward and exact analytical backward fused Triton GPU kernels
from a plain LiTorch elementwise expression, AOT-compiled to SPIR-V/CUBIN and wrapped in PyTorch autograd.
Usage:
  (define-triton-fused (fused-act x y)
    (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 y)))"
  (let ((fname (car header))
        (params (cdr header)))
    `(define ,fname
       (,%triton-make-fused-op ',fname ',params ',expr
                               (lambda ,params ,expr)))))
