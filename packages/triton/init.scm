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
;;   Effortless High-Level Fusion & Built-in Ops:
;;     (triton-map (lambda (x y ...) expr) arg1 arg2 ...)
;;     (triton-fuse (x y ...) expr)
;;     (define-triton-fused (name x y ...) expr)   ; supports tensors, scalars & 1D broadcasts!
;;     (triton-rmsnorm x weight [eps=1e-6])
;;     (triton-add-rmsnorm x residual weight [eps=1e-6])
;;     (triton-layernorm x weight bias [eps=1e-5])
;;     (triton-softmax x)
;;     (triton-swiglu gate up)
;;     (triton-geglu gate up)
;;     (triton-cross-entropy logits targets)
;;
;;   Custom GPU Kernels & Autotuning:
;;     (define-triton (name (x ptr) ... (BLOCK constexpr 256)) body...)
;;     (define-triton-py name (params...) python-source)
;;     (define-triton-autograd name fwd-fn bwd-fn)
;;     (triton-autotune kernel grid-fn configs)
;;     (triton-cdiv n d) / (triton-next-pow2 n)
;;     (triton-available?) / (triton-backend) / (triton-sync!)
;;     (triton-source fn) / (triton-fused-source name params expr [modes])
;;     (triton-clear-cache!) / (triton-stats)

(define __doc__ "Zero-Python-at-runtime AOT Triton GPU kernels for Apple Silicon Metal/MPS (`.metal` via `MPSStream`), Intel Arc XPU (SPIR-V via SYCL/Level Zero), and NVIDIA CUDA (CUBIN/PTX). Provides effortless inline fusion (`triton-map`, `triton-fuse`, `define-triton-fused` with scalar & 1D broadcast autograd), ready-made differentiable GPU ops (`triton-rmsnorm`, `triton-add-rmsnorm`, `triton-layernorm`, `triton-softmax`, `triton-swiglu`, `triton-geglu`, `triton-cross-entropy`), persistent kernel autotuning (`triton-autotune`), homoiconic S-expression DSL (`define-triton`), inline Python `@triton.jit` (`define-triton-py`), and custom `define-triton-autograd`.")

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

;; Locate sibling files in packages/triton/
(define %triton-pkg-dir
  (let ((p (resolve-load-path "packages/triton/dsl.scm")))
    (if p
        (substring p 0 (- (string-length p) (string-length "/dsl.scm")))
        "packages/triton")))

;; Load DSL, homoiconic fuser, and native Apple Metal (MPS) compiler submodules
(load (string-append %triton-pkg-dir "/dsl.scm"))
(load (string-append %triton-pkg-dir "/fuse.scm"))
(load (string-append %triton-pkg-dir "/metal.scm"))

;; ==================== Configuration & Runtime State ====================

(define *triton-cache-dir*
  (let ((env (getenv "LITORCH_TRITON_CACHE")))
    (if (and env (> (string-length env) 0))
        env
        "build/triton_cache")))

(define *triton-verbose* #f)
(define *triton-handle-cache* (make-dict))
(define *triton-source-registry* (make-dict))
(define *triton-fused-op-cache* (make-dict))
(define *triton-autotune-cache* (make-dict))
(define *triton-fast-op-cache* (make-dict))
(define *triton-compile-count* 0)
(define *triton-disk-hits* 0)
(define *triton-mem-hits* 0)

(define (triton-backend)
  "Return active GPU backend symbol for Triton (`'xpu`, `'cuda`, `'mps`, or `'none`)."
  (triton-runtime-backend))

(define (triton-available?)
  "Return `#t` if a GPU backend (Apple Silicon MPS, Intel Arc XPU, or NVIDIA CUDA) is available for Triton."
  (not (eq? (triton-runtime-backend) 'none)))

(define (triton-cdiv n d)
  "Ceiling integer division `(n + d - 1) // d` for computing Triton 1D/2D/3D launch grids."
  (quotient (+ n (- d 1)) d))

(define (triton-next-pow2 n)
  "Return the smallest power of two >= `n` (minimum 16), useful for Triton `BLOCK` sizes."
  (let loop ((p 16))
    (if (>= p n) p (loop (* p 2)))))

(define (%triton-auto-block n)
  (cond ((<= n 4096)  128)
        ((<= n 65536) 256)
        (else         512)))

(define (%triton-row-num-warps block)
  (cond ((<= block 128) 2)
        ((<= block 256) 4)
        (else           8)))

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
  "Clear both the in-memory Triton kernel/autotune caches and the on-disk AOT cache directory."
  (set! *triton-handle-cache* (make-dict))
  (set! *triton-fused-op-cache* (make-dict))
  (set! *triton-autotune-cache* (make-dict))
  (set! *triton-fast-op-cache* (make-dict))
  (when (file-exists? *triton-cache-dir*)
    (remove-path! *triton-cache-dir*))
  (mkdir-p *triton-cache-dir*)
  #t)

(define (triton-source fn-or-name)
  "Return the generated `@triton.jit` Python source string for a `define-triton` / `define-triton-py` / `define-triton-fused` function."
  (or (dict-ref *triton-source-registry* fn-or-name #f)
      (error "triton-source: no registered Triton source for" fn-or-name)))

;; ==================== Self-Contained Hash & Minimal JSON Parser ====================

(define (%triton-fnv1a-hex str)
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

(define (%triton-find-py2sexpr-script)
  (let ((exe-dir (executable-dir)))
    (or (resolve-load-path "scripts/triton_py_to_sexpr.py")
        (and (file-exists? "scripts/triton_py_to_sexpr.py") "scripts/triton_py_to_sexpr.py")
        (and exe-dir (file-exists? (string-append exe-dir "/scripts/triton_py_to_sexpr.py"))
             (string-append exe-dir "/scripts/triton_py_to_sexpr.py"))
        (error "triton: scripts/triton_py_to_sexpr.py not found"))))

(define (%triton-ensure-loaded py-src py-kernel-name sig-alist ce-alist num-warps num-stages . rest)
  ;; Return integer native kernel handle from RAM cache, disk cache, or AOT compile.
  ;; Optional 7th arg `sexpr-body`: homoiconic S-expr body for direct zero-Python Metal/MPS codegen!
  (let* ((sexpr-body (and (pair? rest) (car rest)))
         (backend (symbol->string (triton-runtime-backend)))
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
              (if (string=? backend "mps")
                  ;; Apple Silicon Metal (MPS): compile S-expr directly to .metal + .json!
                  (let* ((body-forms
                           (or sexpr-body
                               (begin
                                 (write-file src-path py-src)
                                 (let* ((py (%triton-find-python))
                                        (sc (%triton-find-py2sexpr-script))
                                        (sx-path (string-append prefix ".sexpr"))
                                        (res (exec-argv (list py sc src-path py-kernel-name))))
                                   (unless (= (car res) 0)
                                     (error (string-append "triton(mps): @triton.jit AST lowering failed for "
                                                           py-kernel-name ":\n" (cadr res))))
                                   (write-file sx-path (cadr res))
                                   (let ((forms (%read-file-forms sx-path)))
                                     (remove-path! sx-path)
                                     (car forms))))))
                         (compiled  (triton-dsl->metal py-kernel-name body-forms sig-alist ce-alist num-warps))
                         (msl-src   (list-ref compiled 0))
                         (tg-size   (list-ref compiled 1))
                         (arg-kinds (list-ref compiled 2))
                         (msl-path  (string-append prefix ".metal"))
                         (types-json (string-join (map (lambda (t) (string-append "\"" t "\"")) arg-kinds) ", ")))
                    (when *triton-verbose*
                      (println "[triton] Compiling Metal MSL" py-kernel-name "(tg=" tg-size ") ->" msl-path))
                    (write-file msl-path msl-src)
                    (write-file meta-path
                      (format "{\n  \"backend\": \"mps\",\n  \"binary_path\": \"~a\",\n  \"kernel_name\": \"~a\",\n  \"num_warps\": 1,\n  \"threads_per_warp\": ~a,\n  \"shared\": 0,\n  \"build_flags\": \"\",\n  \"arg_types\": [~a]\n}\n"
                              msl-path py-kernel-name tg-size types-json))
                    (set! *triton-compile-count* (+ *triton-compile-count* 1)))
                  ;; Intel Arc XPU / NVIDIA CUDA: invoke Python + Triton AOT compiler ONCE via shell-free exec-argv
                  (begin
                    (write-file src-path py-src)
                    (let* ((py (%triton-find-python))
                           (script (%triton-find-aot-script))
                           (sys-libstd "/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
                           (base-argv (if (file-exists? sys-libstd)
                                          (list "env" (string-append "LD_PRELOAD=" sys-libstd) py script)
                                          (list py script)))
                           (opt-args (append
                                       (list "--src" src-path
                                             "--kernel" py-kernel-name
                                             "--sig" sig-str)
                                       (if (> (string-length ce-str) 0)
                                           (list "--constexprs" ce-str)
                                           '())
                                       (list "--out-prefix" prefix
                                             "--backend" backend
                                             "--num-warps" (number->string num-warps)
                                             "--num-stages" (number->string num-stages))))
                           (argv (append base-argv opt-args))
                           (res (begin
                                  (when *triton-verbose*
                                    (println "[triton] AOT compiling" py-kernel-name "(" backend ") ->" prefix))
                                  (exec-argv argv)))
                           (code (car res))
                           (out (cadr res)))
                      (unless (= code 0)
                        (error (string-append "triton AOT compilation failed for " py-kernel-name ":\n" out)))
                      (set! *triton-compile-count* (+ *triton-compile-count* 1))))))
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
                 (handle (try (triton-load-kernel! m-backend m-bin m-name m-warps m-tpw m-shared m-flags m-types)
                              (catch err
                                (when (file-exists? meta-path) (remove-path! meta-path))
                                (error err)))))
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
  (let loop ((i 0) (xs all-args) (pos '()))
    (cond
      ((= i n-rt) (list (reverse pos) xs))
      ((null? xs) (error "triton: too few runtime arguments for kernel"))
      (else (loop (+ i 1) (cdr xs) (cons (car xs) pos))))))

(define (%triton-make-kernel-callable name py-src rt-specs ce-specs . rest)
  (let* ((sexpr-body (and (pair? rest) (car rest)))
         (py-name (%triton-ident name))
         (n-rt (length rt-specs))
         (fn
           (lambda (grid . rest)
             (unless (triton-available?)
               (error "triton: no MPS, XPU, or CUDA GPU device available"))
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
                      (handle (%triton-ensure-loaded py-src py-name sig-alist ce-alist num-warps num-stages sexpr-body)))
                 (if (eq? grid 'resolve-handle)
                     handle
                     (let ((g (%triton-parse-grid grid)))
                       (triton-launch! handle (car g) (cadr g) (caddr g) rt-args))))))))
    (dict-set! *triton-source-registry* name py-src)
    (dict-set! *triton-source-registry* fn py-src)
    fn))

;; ==================== Persistent GPU Kernel Autotuner ====================

(define (%triton-config->kv-list cfg)
  ;; Convert alist `((BLOCK . 256) (num-warps . 4))` into flat `'BLOCK 256 'num-warps 4`
  (let loop ((xs cfg) (acc '()))
    (if (null? xs)
        (reverse acc)
        (loop (cdr xs) (cons (cdar xs) (cons (caar xs) acc))))))

(define (%triton-cfg-key-str cfg)
  (string-join (map (lambda (kv) (format "~a=~a" (car kv) (cdr kv))) cfg) ","))

(define (%triton-args-shape-key args)
  (string-join
    (map (lambda (a)
           (cond ((tensor? a) (format "T:~a:~a" (tensor-dtype a) (tensor-shape a)))
                 ((integer? a) (format "I:~a" a))
                 ((number? a) "F")
                 (else "O")))
         args)
    "|"))

(define (triton-autotune kernel grid-fn configs . rest)
  "Wrap a Triton `kernel` with persistent GPU autotuning over `configs`.
Each config in `configs` is an alist of constexpr/launch overrides, e.g.:
  '(((BLOCK . 128) (num-warps . 4))
    ((BLOCK . 256) (num-warps . 4))
    ((BLOCK . 512) (num-warps . 8)))
`grid-fn` is `(lambda (cfg args) -> grid-int-or-list)`.
Optional keyword args: `'warmup 3`, `'iters 10`, `'key-fn (lambda (args) ...)`.
On the first call for a given shape key, benchmarks each config, caches the winning
config index to RAM + `build/triton_cache/autotune_*.json`, and launches the winner
with zero overhead on every subsequent call (including across restarts)."
  (let ((warmup 3)
        (iters  10)
        (key-fn %triton-args-shape-key)
        (k-src  (dict-ref *triton-source-registry* kernel "")))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'warmup) (set! warmup (cadr xs)))
              ((eq? (car xs) 'iters)  (set! iters  (cadr xs)))
              ((eq? (car xs) 'key-fn) (set! key-fn (cadr xs))))
        (lp (cddr xs))))
    (let ((cfgs-str (string-join (map %triton-cfg-key-str configs) ";")))
      (lambda args
        (let* ((backend  (symbol->string (triton-runtime-backend)))
               (akey     (key-fn args))
               (full-key (%triton-fnv1a-hex (string-append backend "|" k-src "|" cfgs-str "|" akey)))
               (best-idx (dict-ref *triton-autotune-cache* full-key #f)))
          (unless best-idx
            (let ((disk-path (string-append *triton-cache-dir* "/autotune_" full-key ".json")))
              (mkdir-p *triton-cache-dir*)
              (if (file-exists? disk-path)
                  (let* ((j (%triton-parse-json (read-file disk-path)))
                         (idx (dict-ref j "best_index" 0)))
                    (set! best-idx idx)
                    (dict-set! *triton-autotune-cache* full-key idx))
                  (let ((best-ms 1e30)
                        (win-i   0))
                    (let loop ((cs configs) (i 0))
                      (when (pair? cs)
                        (let* ((cfg  (car cs))
                               (g    (grid-fn cfg args))
                               (opts (%triton-config->kv-list cfg))
                               (call-all (append (list g) args opts)))
                          ;; Warmup (also compiles & loads SPIR-V/CUBIN)
                          (let wlp ((w 0))
                            (when (< w warmup)
                              (apply kernel call-all)
                              (wlp (+ w 1))))
                          (triton-sync!)
                          (let ((t0 (time-ms)))
                            (let tlp ((k 0))
                              (when (< k iters)
                                (apply kernel call-all)
                                (tlp (+ k 1))))
                            (triton-sync!)
                            (let ((ms (/ (- (time-ms) t0) (* 1.0 iters))))
                              (when *triton-verbose*
                                (println "[triton-autotune] config" i (%triton-cfg-key-str cfg) "->" ms "ms"))
                              (when (< ms best-ms)
                                (set! best-ms ms)
                                (set! win-i i)))))
                        (loop (cdr cs) (+ i 1))))
                    (set! best-idx win-i)
                    (dict-set! *triton-autotune-cache* full-key win-i)
                    (write-file disk-path
                                (format "{\"best_index\": ~a, \"best_ms\": ~a}\n" win-i best-ms))))))
          (let* ((cfg (list-ref configs best-idx))
                 (g   (grid-fn cfg args))
                 (opts (%triton-config->kv-list cfg)))
            (apply kernel (append (list g) args opts))))))))

;; ==================== Public User-Facing Macros ====================

(define-macro (define-triton header . body)
  "Define a homoiconic S-expression Triton GPU kernel compiled AOT to SPIR-V/CUBIN.
Usage:
  (define-triton (vec-add (x-ptr ptr) (y-ptr ptr) (out-ptr ptr) (n i32) (BLOCK constexpr 256))
    (let* ((pid  (tl-program-id 0))
           (offs (+ (* pid BLOCK) (tl-arange 0 BLOCK)))
           (mask (< offs n)))
      (tl-store (+ out-ptr offs) (+ (tl-load (+ x-ptr offs) 'mask mask)
                                    (tl-load (+ y-ptr offs) 'mask mask))
                'mask mask)))"
  (let* ((kname (car header))
         (params (cdr header))
         (parsed (triton-parse-param-specs params))
         (rt-specs (car parsed))
         (ce-specs (cadr parsed))
         (py-src (triton-dsl->python kname params body)))
    `(define ,kname
       (,%triton-make-kernel-callable ',kname ,py-src ',rt-specs ',ce-specs ',body))))

(define-macro (define-triton-py name params py-source)
  "Define a Triton GPU kernel from raw inline `@triton.jit` Python source, compiled AOT and cached."
  (let* ((parsed (triton-parse-param-specs params))
         (rt-specs (car parsed))
         (ce-specs (cadr parsed)))
    `(define ,name
       (,%triton-make-kernel-callable ',name ,py-source ',rt-specs ',ce-specs))))

(define-macro (define-triton-autograd name fwd-fn bwd-fn)
  "Bind `name` to a differentiable PyTorch `autograd-function` backed by Triton forward & backward closures."
  `(define ,name (autograd-function ,fwd-fn ,bwd-fn)))

;; ==================== Upgraded Fused Elementwise + Broadcast + Scalar Op ====================

(define (%triton-gpu-tensor? t)
  (and (tensor? t)
       (let ((dev (symbol->string (tensor-device t))))
         (or (%triton-string-starts-with? dev "xpu")
             (%triton-string-starts-with? dev "cuda")
             (%triton-string-starts-with? dev "mps")))))

(define (%triton-last-elem lst)
  (if (null? (cdr lst)) (car lst) (%triton-last-elem (cdr lst))))

(define (%triton-classify-fused-args args)
  ;; Classify runtime arguments into `(list ref-shape ref-cols modes)` where each mode is
  ;; `'full` (matches ref-shape), `'row` (1D [ref-cols] broadcast), or `'scalar` (number),
  ;; OR `#f` if arguments cannot run on Triton (CPU tensor, unsupported broadcast, no GPU tensor).
  (let ((ref-t #f)
        (ref-shape #f)
        (ref-ndim 0))
    ;; Find primary (highest-rank / largest) GPU tensor
    (let lp ((xs args))
      (when (pair? xs)
        (let ((a (car xs)))
          (when (%triton-gpu-tensor? a)
            (let* ((sh (tensor-shape a))
                   (nd (length sh)))
              (when (or (not ref-t) (> nd ref-ndim)
                        (and (= nd ref-ndim) (> (tensor-numel a) (tensor-numel ref-t))))
                (set! ref-t a)
                (set! ref-shape sh)
                (set! ref-ndim nd)))))
        (lp (cdr xs))))
    (if (or (not ref-t) (null? ref-shape))
        #f
        (let ((ref-cols (%triton-last-elem ref-shape))
              (ref-dev  (tensor-device ref-t)))
          (let loop ((xs args) (modes '()))
            (if (null? xs)
                (list ref-shape ref-cols (reverse modes))
                (let ((a (car xs)))
                  (cond
                    ((number? a)
                     (loop (cdr xs) (cons 'scalar modes)))
                    ((and (%triton-gpu-tensor? a) (eq? (tensor-device a) ref-dev))
                     (let ((sh (tensor-shape a)))
                       (cond
                         ((equal? sh ref-shape)
                          (loop (cdr xs) (cons 'full modes)))
                         ((and (= (length sh) 1) (> ref-ndim 1) (= (car sh) ref-cols))
                          (loop (cdr xs) (cons 'row modes)))
                         (else #f))))
                    (else #f)))))))))

(define (%triton-build-fused-variant name params expr modes)
  (let* ((has-row? (any (lambda (m) (eq? m 'row)) modes))
         (mode-tag (string-join (map (lambda (m)
                                       (cond ((eq? m 'full) "f")
                                             ((eq? m 'row)  "r")
                                             (else          "s")))
                                     modes) ""))
         (vname    (string->symbol (string-append (%triton-ident name) "_" mode-tag)))
         (srcs     (triton-fused-source vname params expr modes))
         (fwd-src  (car srcs))
         (bwd-src  (cadr srcs))
         (sexprs   (triton-fused-sexpr-bodies params expr modes))
         (fwd-sx   (car sexprs))
         (bwd-sx   (cadr sexprs))
         (base     (%triton-ident vname))
         (in-rt-specs
           (map (lambda (p m)
                  (if (eq? m 'scalar)
                      (cons (string->symbol (string-append (%triton-ident p) "_val")) "fp32")
                      (cons (string->symbol (string-append (%triton-ident p) "_ptr")) 'auto)))
                params modes))
         (grad-rt-specs
           (let loop ((ps params) (ms modes) (acc '()))
             (if (null? ps)
                 (reverse acc)
                 (if (eq? (car ms) 'scalar)
                     (loop (cdr ps) (cdr ms) acc)
                     (loop (cdr ps) (cdr ms)
                           (cons (cons (string->symbol (string-append "grad_" (%triton-ident (car ps)) "_ptr")) 'auto)
                                 acc))))))
         (tail-specs (if has-row?
                         (list (cons 'n_elements "i32") (cons 'n_cols "i32"))
                         (list (cons 'n_elements "i32"))))
         (fwd-rt-specs (append in-rt-specs (list (cons 'out_ptr 'auto)) tail-specs))
         (bwd-rt-specs (append in-rt-specs (list (cons 'grad_out_ptr 'auto)) grad-rt-specs tail-specs))
         (ce-specs (list (cons 'BLOCK 256)))
         (fwd-kernel (%triton-make-kernel-callable (string->symbol (string-append base "_fwd"))
                                                   fwd-src fwd-rt-specs ce-specs fwd-sx))
         (bwd-kernel (%triton-make-kernel-callable (string->symbol (string-append base "_bwd"))
                                                   bwd-src bwd-rt-specs ce-specs bwd-sx))
         (ag-fn
           (autograd-function
             (lambda (ctx . inputs)
               (let* ((ref-shape #f)
                      (ref-dt    #f)
                      (ref-dev   #f)
                      (ref-n     0)
                      (ref-cols  1)
                      (prep-args '())
                      (to-save   '())
                      (saved-scalars '()))
                 ;; Prepare contiguous tensors & capture scalar args
                 (let loop ((xs inputs) (ms modes))
                   (when (pair? xs)
                     (let ((a (car xs)) (m (car ms)))
                       (if (eq? m 'scalar)
                           (let ((fv (* 1.0 a)))
                             (set! prep-args (cons fv prep-args))
                             (set! saved-scalars (cons fv saved-scalars)))
                           (let ((ca (tensor-contiguous a)))
                             (set! prep-args (cons ca prep-args))
                             (set! to-save (cons ca to-save))
                             (when (and (eq? m 'full) (not ref-shape))
                               (set! ref-shape (tensor-shape ca))
                               (set! ref-dt    (tensor-dtype ca))
                               (set! ref-dev   (tensor-device ca))
                               (set! ref-n     (tensor-numel ca))
                               (set! ref-cols  (%triton-last-elem ref-shape))))))
                     (loop (cdr xs) (cdr ms))))
                 (let* ((prep-args (reverse prep-args))
                        (to-save   (reverse to-save))
                        (saved-scalars (reverse saved-scalars))
                        (blk  (%triton-auto-block ref-n))
                        (grid (triton-cdiv ref-n blk))
                        (out  (tensor-empty ref-shape 'dtype ref-dt 'device ref-dev))
                        (tail (if has-row? (list ref-n ref-cols 'BLOCK blk) (list ref-n 'BLOCK blk))))
                   (apply autograd-save! (cons ctx to-save))
                   (dict-set! ctx 'scalars saved-scalars)
                   (dict-set! ctx 'ref-shape ref-shape)
                   (dict-set! ctx 'ref-dt ref-dt)
                   (dict-set! ctx 'ref-dev ref-dev)
                   (dict-set! ctx 'ref-n ref-n)
                   (dict-set! ctx 'ref-cols ref-cols)
                   (dict-set! ctx 'blk blk)
                   (apply fwd-kernel (append (list grid) prep-args (list out) tail))
                   out)))
             (lambda (ctx grad-out)
               (let* ((saved-ts  (autograd-saved ctx))
                      (saved-sc  (dict-ref ctx 'scalars '()))
                      (ref-shape (dict-ref ctx 'ref-shape))
                      (ref-dt    (dict-ref ctx 'ref-dt))
                      (ref-dev   (dict-ref ctx 'ref-dev))
                      (ref-n     (dict-ref ctx 'ref-n))
                      (ref-cols  (dict-ref ctx 'ref-cols))
                      (blk       (dict-ref ctx 'blk 256))
                      (g-out     (tensor-contiguous grad-out))
                      (grid      (triton-cdiv ref-n blk))
                      (bwd-in    '())
                      (grad-bufs '())
                      (grad-dts  '())
                      (grad-modes '()))
                 ;; Reconstruct bwd input list (tensors + scalars) and allocate grad buffers
                 (let loop ((ms modes) (ts saved-ts) (scs saved-sc))
                   (when (pair? ms)
                     (let ((m (car ms)))
                       (if (eq? m 'scalar)
                           (begin
                             (set! bwd-in (cons (car scs) bwd-in))
                             (loop (cdr ms) ts (cdr scs)))
                           (let* ((t  (car ts))
                                  (dt (tensor-dtype t))
                                  (gb (if (eq? m 'row)
                                          ;; atomic_add accumulates in fp32
                                          (tensor-zeros (list ref-cols) 'dtype 'float32 'device ref-dev)
                                          (tensor-empty ref-shape 'dtype dt 'device ref-dev))))
                             (set! bwd-in (cons t bwd-in))
                             (set! grad-bufs (cons gb grad-bufs))
                             (set! grad-dts  (cons dt grad-dts))
                             (set! grad-modes (cons m grad-modes))
                             (loop (cdr ms) (cdr ts) scs))))))
                 (let* ((bwd-in     (reverse bwd-in))
                        (grad-bufs  (reverse grad-bufs))
                        (grad-dts   (reverse grad-dts))
                        (grad-modes (reverse grad-modes))
                        (tail (if has-row? (list ref-n ref-cols 'BLOCK blk) (list ref-n 'BLOCK blk))))
                   (apply bwd-kernel (append (list grid) bwd-in (list g-out) grad-bufs tail))
                   ;; Cast fp32 atomic buffers back to original tensor dtype when needed
                   (let ((final-grads
                           (map (lambda (gb dt m)
                                  (if (and (eq? m 'row) (not (eq? dt 'float32)))
                                      (tensor-to gb dt)
                                      gb))
                                grad-bufs grad-dts grad-modes)))
                     (if (= (length final-grads) 1)
                         (car final-grads)
                         final-grads))))))))
    (list ag-fn fwd-src bwd-src)))

(define (%triton-make-fused-op name params expr fallback-fn)
  (let* ((n-params (length params))
         (variant-cache (make-dict))
         ;; Pre-generate default all-full source for `(triton-source fn)` inspection
         (default-srcs (triton-fused-source name params expr))
         (default-src-str (string-append "# === FORWARD ===\n" (car default-srcs)
                                         "\n# === BACKWARD ===\n" (cadr default-srcs)))
         (wrapper
           (lambda args
             (let ((cls (and (triton-available?)
                             (= (length args) n-params)
                             (%triton-classify-fused-args args))))
               (if (not cls)
                   (apply fallback-fn args)
                   (let* ((modes (caddr cls))
                          (mkey  (string-join (map symbol->string modes) ","))
                          (var   (dict-ref variant-cache mkey #f)))
                     (unless var
                       (set! var (%triton-build-fused-variant name params expr modes))
                       (dict-set! variant-cache mkey var))
                     (apply (car var) args)))))))
    (dict-set! *triton-source-registry* name default-src-str)
    (dict-set! *triton-source-registry* wrapper default-src-str)
    wrapper))

(define-macro (define-triton-fused header expr)
  "Automatically synthesize BOTH forward and exact analytical backward fused Triton GPU kernels
from a plain LiTorch elementwise expression (supporting tensors, scalar arguments, and 1D last-dim
broadcasting!), AOT-compiled to SPIR-V/CUBIN and wrapped in PyTorch autograd.
Usage:
  (define-triton-fused (fused-act x y bias alpha)
    (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* alpha bias)))"
  (let ((fname (car header))
        (params (cdr header)))
    `(define ,fname
       (,%triton-make-fused-op ',fname ',params ',expr
                               (lambda ,params ,expr)))))

(define-macro (triton-fuse params expr)
  "Create an anonymous differentiable fused Triton GPU op (forward + exact backward, CPU fallback).
Cached by expression hash so repeated evaluations reuse the same compiled kernel.
Usage:
  (define f (triton-fuse (x y) (+ (* (nn-silu x) y) (tanh x))))
  (f A B)"
  (let* ((h (hash-string (format "~s|~s" params expr)))
         (aname (string->symbol (string-append "triton_anon_" h))))
    `(let ((hit (dict-ref ,*triton-fused-op-cache* ,h #f)))
       (if hit
           hit
           (let ((op (,%triton-make-fused-op ',aname ',params ',expr
                                             (lambda ,params ,expr))))
             (dict-set! ,*triton-fused-op-cache* ,h op)
             op)))))

(define-macro (triton-map fn-form . arg-exprs)
  "Effortless 1-line inline GPU kernel fusion: fuse `(lambda (x y ...) expr)` and apply it to `arg-exprs`!
Automatically synthesizes forward + backward Triton kernels (cached by AST hash), supports scalars
and 1D last-dim broadcasts, and falls back seamlessly on CPU tensors.
Usage:
  (triton-map (lambda (x y) (+ (* (nn-sigmoid x) y) (tanh x))) A B)
  (triton-map (lambda (x b s) (+ (* s (nn-silu x)) b)) X bias 0.5)"
  (unless (and (pair? fn-form)
               (or (eq? (car fn-form) 'lambda) (eq? (car fn-form) 'λ))
               (pair? (cdr fn-form))
               (pair? (cddr fn-form)))
    (error "triton-map: first argument must be a `(lambda (args...) expr)` form"))
  (let* ((params (cadr fn-form))
         (body   (cddr fn-form))
         (expr   (if (null? (cdr body)) (car body) (cons 'begin body))))
    `((triton-fuse ,params ,expr) ,@arg-exprs)))

;; Load ready-made differentiable GPU ops library (`triton-rmsnorm`, `triton-swiglu`,
;; `triton-geglu`, `triton-softmax`, `triton-layernorm`, `triton-cross-entropy`, `triton-add-rmsnorm`)
(load (string-append %triton-pkg-dir "/ops.scm"))
