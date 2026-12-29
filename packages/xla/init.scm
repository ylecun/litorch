;; ============================================================================
;; packages/xla/init.scm — StableHLO / XLA / Shardy via Native PJRT C-API
;; ============================================================================
;;
;; Zero-Python-at-runtime OpenXLA backend for LiTorch supporting:
;;   - CPU (with multi-device Shardy SPMD simulation)
;;   - NVIDIA CUDA (`pjrt_c_api_cuda_plugin.so`)
;;   - Google Cloud TPU (`libtpu.so` / `pjrt_c_api_tpu_plugin.so`)
;;   - AMD ROCm (`pjrt_c_api_rocm_plugin.so`)
;;   - Apple Silicon MPS (`pjrt_c_api_mps_plugin.dylib`)
;;
;; Public API:
;;   (xla-init! [backend-or-path] ['devices N])
;;   (xla-available?) / (xla-backend) / (xla-devices) / (xla-client-info) / (xla-stats)
;;   (xla-mesh '((data 2) (model 2)))
;;   (xla-jit fn ['mesh m] ['in-shardings ...] ['out-shardings ...])
;;   (xla-value-and-grad fn ['argnums ...] ['mesh m] ['in-shardings ...])
;;   (xla-grad fn ...)
;;   (xla-autograd fn)
;;   (define-xla (name x y ...) expr)
;;   (define-xla-grad (name x y ...) expr)
;;   (xla-stablehlo fn sample-inputs ['grad? #f] ['mesh m] ...)
;;   (xla-compile-raw mlir-str [opts-dict])
;;   (xla-shard-tensor tensor mesh sharding) / (xla-unshard-tensor shards mesh sharding)

(define __doc__ "Zero-Python StableHLO / XLA / Shardy SPMD compiler and native PJRT C-API runtime for CPU, NVIDIA CUDA, Google Cloud TPU, AMD ROCm, and Apple MPS. Provides JAX-style `xla-jit`, source-to-source reverse-mode AD (`xla-value-and-grad`, `xla-grad`), homoiconic `define-xla`/`define-xla-grad`, Shardy multi-device sharding (`xla-mesh`, `xla-sharding-constraint`), and PyTorch `autograd-function` interop (`xla-autograd`).")

;; Ensure LibTorch is loaded first
(torch-devices)

;; Load native PJRT C-API extension on demand
(unless (try (begin pjrt-load-plugin! #t) (catch _ #f))
  (let* ((exe-dir (executable-dir))
         (so (or (resolve-load-path "build/liblitorch_pjrt.so")
                 (and (file-exists? "build/liblitorch_pjrt.so") "build/liblitorch_pjrt.so")
                 (and exe-dir (file-exists? (string-append exe-dir "/build/liblitorch_pjrt.so"))
                      (string-append exe-dir "/build/liblitorch_pjrt.so"))
                 (error "packages/xla: build/liblitorch_pjrt.so not found — run `make pjrt` (or `bash scripts/setup_pjrt.sh --cpu`)"))))
    (ffi-load-extension so)))

;; Load IR tracer, source-to-source Reverse-Mode AD, and StableHLO+Shardy emitter
(define *xla-pkg-dir*
  (let ((p (resolve-load-path "packages/xla/ir.scm")))
    (if p
        (substring p 0 (- (string-length p) (string-length "/ir.scm")))
        "packages/xla")))

(load (string-append *xla-pkg-dir* "/ir.scm"))
(load (string-append *xla-pkg-dir* "/ad.scm"))
(load (string-append *xla-pkg-dir* "/stablehlo.scm"))

;; ==================== Plugin Discovery & Client Lifecycle ====================

(define *xla-client-id* #f)
(define *xla-client-info* #f)
(define *xla-exec-cache* (make-dict))
(define *xla-compile-count* 0)
(define *xla-cache-hits* 0)

(define (%xla-plugin-candidates backend)
  (let* ((exe-dir (executable-dir))
         (roots (if exe-dir (list ".opt/pjrt/lib" (string-append exe-dir "/.opt/pjrt/lib"))
                            (list ".opt/pjrt/lib")))
         (names
           (cond
             ((eq? backend 'tpu)
              '("pjrt_c_api_tpu_plugin.so" "libtpu.so"))
             ((eq? backend 'cuda)
              '("pjrt_c_api_cuda_plugin.so" "xla_cuda_plugin.so" "pjrt_c_api_gpu_plugin.so"))
             ((eq? backend 'rocm)
              '("pjrt_c_api_rocm_plugin.so" "xla_rocm_plugin.so"))
             ((eq? backend 'mps)
              '("pjrt_c_api_mps_plugin.dylib" "libpjrt_plugin_mps.dylib"))
             ((eq? backend 'xpu)
              '("pjrt_c_api_xpu_plugin.so" "xla_oneapi_plugin.so"))
             ((eq? backend 'cpu)
              '("pjrt_c_api_cpu_plugin.so" "xla_cpu_pjrt.so"))
             (else
              ;; Auto priority: TPU -> CUDA -> ROCm -> MPS -> CPU
              '("pjrt_c_api_tpu_plugin.so" "pjrt_c_api_cuda_plugin.so"
                "pjrt_c_api_rocm_plugin.so" "pjrt_c_api_mps_plugin.dylib"
                "pjrt_c_api_cpu_plugin.so"))))
         (sys-paths
           (cond
             ((eq? backend 'tpu) '("/usr/lib/libtpu.so" "/usr/local/lib/libtpu.so"))
             ((eq? backend 'auto) '("/usr/lib/libtpu.so" "/usr/local/lib/libtpu.so"))
             (else '())))
         (cands '()))
    (for-each
      (lambda (r)
        (for-each (lambda (nm) (set! cands (cons (string-append r "/" nm) cands))) names))
      roots)
    (append (reverse cands) sys-paths)))

(define (%xla-find-plugin backend)
  (let ((env-p (getenv "LITORCH_PJRT_PLUGIN")))
    (cond
      ((and (string? backend) (file-exists? backend)) backend)
      ((and (eq? backend 'auto) env-p (> (string-length env-p) 0) (file-exists? env-p)) env-p)
      (else
       (let loop ((cs (%xla-plugin-candidates backend)))
         (cond ((null? cs) #f)
               ((file-exists? (car cs)) (car cs))
               (else (loop (cdr cs)))))))))

(define (xla-init! . args)
  "Initialize (or re-initialize) the active PJRT backend.
Examples:
  (xla-init!)                         ; auto-detect TPU -> CUDA -> ROCm -> MPS -> CPU
  (xla-init! 'cpu 'devices 4)         ; CPU with 4 virtual devices (for Shardy SPMD!)
  (xla-init! 'cuda)                   ; NVIDIA CUDA PJRT plugin
  (xla-init! 'tpu)                    ; Google Cloud TPU (libtpu.so)
  (xla-init! \"/path/to/plugin.so\")   ; explicit PJRT plugin path"
  (let ((backend 'auto)
        (opts (make-dict)))
    (let loop ((xs args))
      (when (pair? xs)
        (let ((a (car xs)))
          (cond
            ((or (eq? a 'devices) (eq? a 'cpu-device-count))
             (dict-set! opts 'cpu-device-count (cadr xs))
             (loop (cddr xs)))
            ((and (symbol? a) (pair? (cdr xs)) (not (memq a '(auto cpu cuda tpu rocm mps xpu))))
             (dict-set! opts a (cadr xs))
             (loop (cddr xs)))
            (else
             (set! backend a)
             (loop (cdr xs)))))))
    (let ((plugin (%xla-find-plugin backend)))
      (unless plugin
        (error (string-append "xla-init!: no PJRT plugin found for backend '"
                              (if (symbol? backend) (symbol->string backend) backend)
                              "'. Run `bash scripts/setup_pjrt.sh --cpu` (or --cuda / --tpu) or set LITORCH_PJRT_PLUGIN.")))
      (let ((cid (pjrt-load-plugin! plugin opts)))
        (set! *xla-client-id* cid)
        (set! *xla-client-info* (pjrt-client-info cid))
        (set! *xla-exec-cache* (make-dict))
        *xla-client-info*))))

(define (%xla-ensure-client!)
  (unless *xla-client-id*
    (xla-init!))
  *xla-client-id*)

(define (xla-available?)
  "Return `#t` if a PJRT plugin is loaded or discoverable."
  (or (not (not *xla-client-id*))
      (not (not (%xla-find-plugin 'auto)))))

(define (xla-client-info)
  "Return active PJRT client info dict (`'platform`, `'version`, `'num-devices`, `'devices`, ...)."
  (%xla-ensure-client!)
  *xla-client-info*)

(define (xla-backend)
  "Return active PJRT platform symbol (e.g. `'cpu`, `'cuda`, `'tpu`)."
  (string->symbol (dict-ref (xla-client-info) 'platform)))

(define (xla-devices)
  "Return list of addressable PJRT device dicts on the active client."
  (dict-ref (xla-client-info) 'devices))

(define (xla-stats)
  "Return dict with XLA compilation/cache stats (`'backend`, `'num-devices`, `'compiles`, `'cache-hits`)."
  (let ((d (make-dict)))
    (dict-set! d 'backend (if *xla-client-info* (string->symbol (dict-ref *xla-client-info* 'platform)) 'uninitialized))
    (dict-set! d 'num-devices (if *xla-client-info* (dict-ref *xla-client-info* 'num-devices) 0))
    (dict-set! d 'compiles *xla-compile-count*)
    (dict-set! d 'cache-hits *xla-cache-hits*)
    d))

(define (xla-clear-cache!)
  "Clear cached compiled PJRT executables."
  (set! *xla-exec-cache* (make-dict))
  #t)

;; ==================== Persistent On-Device PJRT Buffer Helpers ====================

(define (xla-device-put t . rest)
  "Transfer Tensor `t` to persistent PJRT device memory on `device-idx` (default 0).
Passing persistent buffer handles directly to `xla-jit` / `xla-value-and-grad` / `define-xla`
executes 100% on-device via `pjrt-execute!` with zero host copies and returns persistent buffer handle(s)."
  (let ((cid (%xla-ensure-client!))
        (dev (if (pair? rest) (car rest) 0)))
    (pjrt-buffer-from-tensor cid t dev)))

(define (xla-device-get buf)
  "Copy a persistent PJRT device buffer handle (or nested list of handles) back to host Tensor(s)."
  (cond
    ((integer? buf) (pjrt-buffer->tensor buf))
    ((pair? buf)    (map xla-device-get buf))
    (else           buf)))

(define (xla-device-free! buf)
  "Free a persistent PJRT device buffer handle (or nested list of handles)."
  (cond
    ((integer? buf) (pjrt-buffer-free! buf))
    ((pair? buf)    (for-each xla-device-free! buf))
    (else           (void))))

(define (xla-shard-put t mesh sharding)
  "Shard Tensor `t` across `mesh` according to `sharding` and place each shard into persistent PJRT memory on devices `0..N-1`."
  (let* ((cid (%xla-ensure-client!))
         (shards (xla-shard-tensor t mesh sharding))
         (ndev (length shards)))
    (map (lambda (d s) (pjrt-buffer-from-tensor cid s d))
         (%xla-range 0 ndev) shards)))

(define (xla-unshard-get shard-bufs mesh sharding)
  "Fetch a list of per-device PJRT buffer handles back to host and reassemble into one logical Tensor."
  (xla-unshard-tensor (map pjrt-buffer->tensor shard-bufs) mesh sharding))

;; ==================== Shardy Tensor Sharding & Unsharding Helpers ====================

(define (%xla-mesh-coords mesh dev-idx)
  ;; Convert linear device index `dev-idx` into an alist of `(axis-name . coord)` in row-major mesh order.
  (let ((axes (dict-ref mesh 'axes)))
    (let loop ((xs (reverse axes)) (rem dev-idx) (acc '()))
      (if (null? xs)
          acc
          (let* ((ax (car xs))
                 (sz (cdr ax)))
            (loop (cdr xs) (quotient rem sz) (cons (cons (car ax) (modulo rem sz)) acc)))))))

(define (%xla-dim-sharding-axes dim-spec)
  (cond
    ((or (not dim-spec) (null? dim-spec) (eq? dim-spec '_) (eq? dim-spec 'replicated)) '())
    ((symbol? dim-spec) (list (symbol->string dim-spec)))
    ((string? dim-spec) (list dim-spec))
    ((list? dim-spec) (map (lambda (a) (if (symbol? a) (symbol->string a) a)) dim-spec))
    (else (error "xla shardy: invalid dim spec" dim-spec))))

(define (%xla-shard-index-and-count mesh coords dim-spec)
  ;; Return `(cons shard-idx num-shards)` for a single tensor dimension under `dim-spec`.
  (let ((ax-names (%xla-dim-sharding-axes dim-spec))
        (mesh-axes (dict-ref mesh 'axes)))
    (let loop ((as ax-names) (idx 0) (cnt 1))
      (if (null? as)
          (cons idx cnt)
          (let* ((an (car as))
                 (sz-p (assoc an mesh-axes))
                 (co-p (assoc an coords)))
            (unless sz-p (error "xla shardy: unknown mesh axis" an))
            (loop (cdr as) (+ (* idx (cdr sz-p)) (cdr co-p)) (* cnt (cdr sz-p))))))))

(define (xla-shard-tensor t mesh sharding)
  "Split logical Tensor `t` into a list of `num-devices` per-device shards matching `mesh` and `sharding`."
  (let* ((ndev (dict-ref mesh 'num-devices))
         (shape (tensor-shape t))
         (rk (length shape))
         (eff-sh (if (or (not sharding) (eq? sharding 'replicated))
                     (let loop ((i 0) (acc '())) (if (>= i rk) acc (loop (+ i 1) (cons #f acc))))
                     sharding)))
    (map (lambda (d)
           (let ((coords (%xla-mesh-coords mesh d)))
             (let loop ((dim 0) (cur t))
               (if (>= dim rk)
                   (tensor-contiguous cur)
                   (let* ((ic (%xla-shard-index-and-count mesh coords (list-ref eff-sh dim)))
                          (sidx (car ic))
                          (scnt (cdr ic)))
                     (if (= scnt 1)
                         (loop (+ dim 1) cur)
                         (let* ((dim-len (list-ref shape dim))
                                (chunk (quotient dim-len scnt))
                                (start (* sidx chunk)))
                           (unless (= (* chunk scnt) dim-len)
                             (error "xla shardy: tensor dim not divisible by shard count" dim-len scnt))
                           (loop (+ dim 1) (tensor-slice cur dim start (+ start chunk))))))))))
         (%xla-range 0 ndev))))

(define (xla-unshard-tensor shards mesh sharding)
  "Reassemble a list of `num-devices` per-device shards back into one global logical Tensor."
  (let* ((t0 (car shards))
         (rk (length (tensor-shape t0)))
         (eff-sh (if (or (not sharding) (eq? sharding 'replicated))
                     (let loop ((i 0) (acc '())) (if (>= i rk) acc (loop (+ i 1) (cons #f acc))))
                     sharding))
         (ndev (dict-ref mesh 'num-devices)))
    ;; Find unique shard coordinates per sharded dimension, then concatenate along each sharded axis
    (let ((sharded-dims
            (let loop ((d 0) (acc '()))
              (if (>= d rk)
                  (reverse acc)
                  (let* ((ax-names (%xla-dim-sharding-axes (list-ref eff-sh d))))
                    (loop (+ d 1) (if (pair? ax-names) (cons d acc) acc)))))))
      (if (null? sharded-dims)
          t0
          (let* ((coords-table (map (lambda (d) (%xla-mesh-coords mesh d)) (%xla-range 0 ndev)))
                 ;; Map coordinate tuple over sharded-dims -> shard tensor
                 (grid-map (make-dict)))
            (let loop ((d 0) (ss shards))
              (when (pair? ss)
                (let* ((co (list-ref coords-table d))
                       (key (string-join
                              (map (lambda (dim)
                                     (number->string (car (%xla-shard-index-and-count mesh co (list-ref eff-sh dim)))))
                                   sharded-dims)
                              ",")))
                  (dict-set! grid-map key (car ss))
                  (loop (+ d 1) (cdr ss)))))
            ;; Recursively concatenate along `sharded-dims`
            (letrec ((cat-dims
                       (lambda (rem-dims prefix-keys)
                         (if (null? rem-dims)
                             (dict-ref grid-map (string-join (map number->string (reverse prefix-keys)) ","))
                             (let* ((dim (car rem-dims))
                                    (scnt (cdr (%xla-shard-index-and-count mesh (car coords-table)
                                                                           (list-ref eff-sh dim))))
                                    (pieces (map (lambda (i)
                                                   (cat-dims (cdr rem-dims) (cons i prefix-keys)))
                                                 (%xla-range 0 scnt))))
                               (tensor-cat pieces dim))))))
              (cat-dims sharded-dims '())))))))

;; ==================== Compilation, Execution & Caching ====================

(define (%xla-spec-key tag specs mesh in-shs out-shs grad? argnums)
  (hash-string
    (format "~a|~a|~a|~a|~a|~a|~a"
            tag specs
            (if mesh (dict-ref mesh 'axes) #f)
            in-shs out-shs grad? argnums)))

(define (%xla-compile-cached cid key build-mlir-thunk mesh)
  (let ((hit (dict-ref *xla-exec-cache* key #f)))
    (if hit
        (begin
          (set! *xla-cache-hits* (+ *xla-cache-hits* 1))
          hit)
        (let* ((mlir (build-mlir-thunk))
               (copts (make-dict)))
          (when mesh
            (dict-set! copts 'num-partitions (dict-ref mesh 'num-devices))
            (dict-set! copts 'shardy? #t))
          (let ((eid (pjrt-compile cid mlir copts)))
            (set! *xla-compile-count* (+ *xla-compile-count* 1))
            (dict-set! *xla-exec-cache* key eid)
            eid)))))

(define (xla-compile-raw mlir-code . rest)
  "Compile a raw StableHLO (+ optional Shardy) MLIR string on the active PJRT client.
Returns a callable `(lambda args ...)` running directly on PJRT."
  (let* ((cid (%xla-ensure-client!))
         (copts (if (pair? rest) (car rest) (make-dict)))
         (eid (pjrt-compile cid mlir-code copts))
         (info (pjrt-executable-info eid))
         (ndev (dict-ref info 'num-devices)))
    (if (= ndev 1)
        (lambda args
          (let ((outs (pjrt-run! eid args)))
            (if (= (length outs) 1) (car outs) outs)))
        (lambda (per-dev-args)
          (pjrt-run-spmd! eid per-dev-args)))))

(define (xla-stablehlo fn sample-inputs . opts)
  "Return the generated StableHLO (+ optional Shardy) MLIR text for `fn` given sample Tensors or `(shape . dtype)` specs.
Options: `'grad? #f`, `'argnums #f`, `'mesh #f`, `'in-shardings #f`, `'out-shardings #f`, `'name \"litorch_xla\"`."
  (let ((cfg (make-dict)))
    (let loop ((xs opts))
      (when (pair? xs)
        (dict-set! cfg (car xs) (cadr xs))
        (loop (cddr xs))))
    (let* ((specs (map (lambda (x)
                         (if (tensor? x)
                             (cons (tensor-shape x) (tensor-dtype x))
                             x))
                       sample-inputs))
           (grad? (dict-ref cfg 'grad? #f))
           (argnums (dict-ref cfg 'argnums #f))
           (mesh (dict-ref cfg 'mesh #f))
           (in-shs (dict-ref cfg 'in-shardings #f))
           (out-shs (dict-ref cfg 'out-shardings #f))
           (name (dict-ref cfg 'name "litorch_xla"))
           (g (if grad?
                  (%xla-trace-value-and-grad fn specs argnums)
                  (%xla-trace-fn fn specs))))
      (xla-graph->stablehlo g name 'mesh mesh 'in-shardings in-shs 'out-shardings out-shs))))

(define (%xla-arg-spec x mesh sharding)
  (cond
    ((tensor? x) (cons (tensor-shape x) (tensor-dtype x)))
    ((integer? x)
     (let ((info (pjrt-buffer-info x)))
       (cons (dict-ref info 'shape) (dict-ref info 'dtype))))
    ;; Sharded per-device buffer list `(buf0 buf1 ...)` -> reconstruct logical global shape!
    ((and mesh (pair? x) (integer? (car x)))
     (let* ((info (pjrt-buffer-info (car x)))
            (lsh (dict-ref info 'shape))
            (dt (dict-ref info 'dtype))
            (rk (length lsh))
            (eff-sh (if (or (not sharding) (eq? sharding 'replicated))
                        (let loop ((i 0) (acc '())) (if (>= i rk) acc (loop (+ i 1) (cons #f acc))))
                        sharding))
            (co0 (car (map (lambda (d) (%xla-mesh-coords mesh d)) '(0))))
            (gsh (let loop ((d 0) (ls lsh) (acc '()))
                   (if (null? ls)
                       (reverse acc)
                       (let ((scnt (cdr (%xla-shard-index-and-count mesh co0 (list-ref eff-sh d)))))
                         (loop (+ d 1) (cdr ls) (cons (* (car ls) scnt) acc)))))))
       (cons gsh dt)))
    (else (error "xla: expected Tensor or PJRT buffer handle, got" x))))

(define (%xla-run-compiled eid args mesh in-shs out-shs)
  (cond
    ;; Fast path 1: single-device persistent on-device PJRT buffers (zero host copies!)
    ((and (not mesh) (pair? args) (integer? (car args)))
     (pjrt-execute! eid args))
    ;; Fast path 2: multi-device Shardy SPMD persistent per-device PJRT buffers (zero PCIe copies!)
    ((and mesh (pair? args) (pair? (car args)) (integer? (caar args)))
     (let* ((ndev (dict-ref mesh 'num-devices))
            (nargs (length args))
            (per-dev-bufs
              (map (lambda (d)
                     (map (lambda (a) (list-ref (list-ref args a) d))
                          (%xla-range 0 nargs)))
                   (%xla-range 0 ndev)))
            (per-dev-outs (pjrt-execute-spmd! eid per-dev-bufs))
            (nouts (length (car per-dev-outs))))
       ;; Transpose `[dev][out]` -> `[out][dev]` so each output is a shard-buffer list matching `xla-shard-put`!
       (map (lambda (o)
              (map (lambda (d) (list-ref (list-ref per-dev-outs d) o))
                   (%xla-range 0 ndev)))
            (%xla-range 0 nouts))))
    ;; Standard Tensor path (single-device)
    ((not mesh)
     (pjrt-run! eid args))
    ;; Standard Tensor path (multi-device Shardy SPMD)
    (else
     (let* ((ndev (dict-ref mesh 'num-devices))
            (nargs (length args))
            ;; Shard each logical input tensor across the mesh devices
            (sharded-by-arg
              (let loop ((i 0) (xs args) (acc '()))
                (if (null? xs)
                    (reverse acc)
                    (let ((sh (if in-shs (list-ref in-shs i) #f)))
                      (loop (+ i 1) (cdr xs) (cons (xla-shard-tensor (car xs) mesh sh) acc))))))
            ;; Transpose [arg][dev] -> [dev][arg]
            (per-dev-args
              (map (lambda (d)
                     (map (lambda (a) (list-ref (list-ref sharded-by-arg a) d))
                          (%xla-range 0 nargs)))
                   (%xla-range 0 ndev)))
            (per-dev-outs (pjrt-run-spmd! eid per-dev-args))
            (nouts (length (car per-dev-outs))))
       ;; Unshard each output tensor back to its logical shape
       (map (lambda (o)
              (let ((shards (map (lambda (d) (list-ref (list-ref per-dev-outs d) o))
                                 (%xla-range 0 ndev)))
                    (osh (if out-shs (list-ref out-shs o) #f)))
                (xla-unshard-tensor shards mesh osh)))
            (%xla-range 0 nouts))))))

(define (xla-jit fn . opts)
  "Compile a functional LiTorch procedure `fn` via StableHLO -> XLA (+ optional Shardy SPMD) -> PJRT.
Caches the compiled `PJRT_LoadedExecutable` per `(input shapes, dtypes, mesh, shardings)`.
Accepts either `Tensor` arguments (returning `Tensor`s) or persistent `xla-device-put` / `xla-shard-put`
buffer handles (executing 100% on-device with zero host copies and returning buffer handle(s)).
Options: `'mesh <xla-mesh>`, `'in-shardings <list>`, `'out-shardings <list>`, `'name <str>`."
  (let ((cfg (make-dict)))
    (let loop ((xs opts))
      (when (pair? xs)
        (dict-set! cfg (car xs) (cadr xs))
        (loop (cddr xs))))
    (let* ((mesh (dict-ref cfg 'mesh #f))
           (in-shs (dict-ref cfg 'in-shardings #f))
           (out-shs (dict-ref cfg 'out-shardings #f))
           (name (dict-ref cfg 'name "litorch_jit"))
           (fn-id (hash-string (format "~a|~a" name (time-ms)))))
      (lambda args
        (let* ((cid (%xla-ensure-client!))
               (specs (let loop ((i 0) (xs args) (acc '()))
                        (if (null? xs)
                            (reverse acc)
                            (loop (+ i 1) (cdr xs)
                                  (cons (%xla-arg-spec (car xs) mesh (and in-shs (list-ref in-shs i))) acc)))))
               (key (%xla-spec-key fn-id specs mesh in-shs out-shs #f #f))
               (eid (%xla-compile-cached
                      cid key
                      (lambda ()
                        (let ((g (%xla-trace-fn fn specs)))
                          (xla-graph->stablehlo g name
                                                'mesh mesh
                                                'in-shardings in-shs
                                                'out-shardings out-shs)))
                      mesh))
               (outs (%xla-run-compiled eid args mesh in-shs out-shs)))
          (if (= (length outs) 1) (car outs) outs))))))

(define (xla-value-and-grad fn . opts)
  "Compile `fn` (returning a scalar loss) + its EXACT reverse-mode gradients into ONE fused XLA/Shardy executable!
Returns `(list loss grads)` where `grads` is a list of gradient Tensors (or persistent device buffer handles
when called with `xla-device-put` / `xla-shard-put` buffers) matching `'argnums` (default all inputs).
Options: `'argnums <list-of-int>`, `'mesh <xla-mesh>`, `'in-shardings <list>`, `'name <str>`."
  (let ((cfg (make-dict)))
    (let loop ((xs opts))
      (when (pair? xs)
        (dict-set! cfg (car xs) (cadr xs))
        (loop (cddr xs))))
    (let* ((argnums (dict-ref cfg 'argnums #f))
           (mesh (dict-ref cfg 'mesh #f))
           (in-shs (dict-ref cfg 'in-shardings #f))
           (name (dict-ref cfg 'name "litorch_vag"))
           (fn-id (hash-string (format "vag|~a|~a" name (time-ms)))))
      (lambda args
        (let* ((cid (%xla-ensure-client!))
               (specs (let loop ((i 0) (xs args) (acc '()))
                        (if (null? xs)
                            (reverse acc)
                            (loop (+ i 1) (cdr xs)
                                  (cons (%xla-arg-spec (car xs) mesh (and in-shs (list-ref in-shs i))) acc)))))
               (eff-argnums (or argnums (%xla-range 0 (length args))))
               ;; Output shardings: scalar loss is replicated (#f), each grad inherits its input's sharding!
               (out-shs (if (and mesh in-shs)
                            (cons #f (map (lambda (idx) (list-ref in-shs idx)) eff-argnums))
                            #f))
               (key (%xla-spec-key fn-id specs mesh in-shs out-shs #t eff-argnums))
               (eid (%xla-compile-cached
                      cid key
                      (lambda ()
                        (let ((g (%xla-trace-value-and-grad fn specs eff-argnums)))
                          (xla-graph->stablehlo g name
                                                'mesh mesh
                                                'in-shardings in-shs
                                                'out-shardings out-shs)))
                      mesh))
               (outs (%xla-run-compiled eid args mesh in-shs out-shs)))
          (list (car outs) (cdr outs)))))))

(define (xla-grad fn . opts)
  "Compile `fn` to return only the gradient tensor (if 1 argnum) or list of gradient tensors."
  (let ((vag (apply xla-value-and-grad (cons fn opts))))
    (lambda args
      (let ((gs (cadr (apply vag args))))
        (if (= (length gs) 1) (car gs) gs)))))

(define (xla-autograd fn . opts)
  "Wrap an XLA-compiled forward + backward function in PyTorch's native `autograd-function`,
so XLA/PJRT blocks compose seamlessly inside standard `lib/nnlib` PyTorch autograd graphs!"
  (let* ((fwd-jit (apply xla-jit (cons fn opts)))
         ;; Differentiate `sum(fn(args...) * grad_out)` for general non-scalar VJP!
         (vjp-fn (lambda (grad-out . in-xs)
                   (xla-sum (xla-mul (apply fn in-xs) grad-out))))
         (bwd-vag (xla-value-and-grad vjp-fn 'argnums #f)))
    (autograd-function
      (lambda (ctx . inputs)
        (apply autograd-save! (cons ctx inputs))
        (apply fwd-jit inputs))
      (lambda (ctx grad-out)
        (let* ((saved (autograd-saved ctx))
               (res (apply bwd-vag (cons grad-out saved)))
               (all-grads (cadr res))
               ;; Drop gradient w.r.t. `grad-out` (index 0)
               (in-grads (cdr all-grads)))
          (if (= (length in-grads) 1) (car in-grads) in-grads))))))

;; ==================== Homoiconic S-Expression Rewriter (`define-xla`) ====================

(define %xla-expr-op-map
  '((+ . xla-add) (- . xla-sub) (* . xla-mul) (/ . xla-div)
    (expt . xla-pow) (pow . xla-pow) (** . xla-pow)
    (maximum . xla-maximum) (minimum . xla-minimum)
    (neg . xla-neg) (abs . xla-abs) (exp . xla-exp) (log . xla-log)
    (sqrt . xla-sqrt) (rsqrt . xla-rsqrt) (sin . xla-sin) (cos . xla-cos)
    (tanh . xla-tanh) (sigmoid . xla-sigmoid) (nn-sigmoid . xla-sigmoid)
    (relu . xla-relu) (nn-relu . xla-relu)
    (silu . xla-silu) (nn-silu . xla-silu)
    (gelu . xla-gelu) (nn-gelu . xla-gelu)
    (softplus . xla-softplus) (nn-softplus . xla-softplus)
    (softmax . xla-softmax) (nn-softmax . xla-softmax)
    (matmul . xla-matmul) (tensor-matmul . xla-matmul)
    (linear . xla-linear) (nn-linear . xla-linear)
    (transpose . xla-transpose) (tensor-transpose . xla-transpose)
    (reshape . xla-reshape) (tensor-reshape . xla-reshape)
    (sum . xla-sum) (tensor-sum . xla-sum)
    (mean . xla-mean) (tensor-mean . xla-mean)
    (max . xla-max) (tensor-max . xla-max)
    (rms-norm . xla-rms-norm) (layer-norm . xla-layer-norm)
    (mse-loss . xla-mse-loss)
    (where . xla-where) (> . xla-gt) (>= . xla-ge) (< . xla-lt) (<= . xla-le) (= . xla-eq)
    (sharding-constraint . xla-sharding-constraint)))

(define (%xla-rewrite-expr e)
  (cond
    ((not (pair? e)) e)
    ((eq? (car e) 'quote) e)
    ((or (eq? (car e) 'let) (eq? (car e) 'let*))
     (let ((bs (map (lambda (b) (list (car b) (%xla-rewrite-expr (cadr b)))) (cadr e)))
           (body (map %xla-rewrite-expr (cddr e))))
       (cons (car e) (cons bs body))))
    ((eq? (car e) 'begin)
     (cons 'begin (map %xla-rewrite-expr (cdr e))))
    ((eq? (car e) 'list)
     (cons 'list (map %xla-rewrite-expr (cdr e))))
    (else
     (let ((hit (and (symbol? (car e)) (assq (car e) %xla-expr-op-map))))
       (if hit
           (cons (cdr hit) (map %xla-rewrite-expr (cdr e)))
           (cons (car e) (map %xla-rewrite-expr (cdr e))))))))

(define-macro (define-xla header expr)
  "Define a homoiconic XLA/PJRT-compiled function from a plain LiTorch expression.
Usage:
  (define-xla (mlp-fwd x w1 b1 w2 b2)
    (let* ((h (nn-gelu (nn-linear x w1 b1))))
      (nn-linear h w2 b2)))"
  (let* ((fname (car header))
         (params (cdr header))
         (rewritten (%xla-rewrite-expr expr)))
    `(define ,fname
       (,xla-jit (lambda ,params ,rewritten) 'name ,(symbol->string fname)))))

(define-macro (define-xla-grad header expr)
  "Define a homoiconic XLA/PJRT-compiled `(value, grads)` function from a plain LiTorch scalar loss expression.
Usage:
  (define-xla-grad (mlp-loss-and-grad x y w1 b1 w2 b2)
    (let* ((h (nn-gelu (nn-linear x w1 b1)))
           (pred (nn-linear h w2 b2)))
      (mse-loss pred y)))"
  (let* ((fname (car header))
         (params (cdr header))
         (rewritten (%xla-rewrite-expr expr)))
    `(define ,fname
       (,xla-value-and-grad (lambda ,params ,rewritten) 'name ,(symbol->string fname)))))

;; Load generic `lib/nnlib` Module -> OpenXLA/PJRT compiler (`XlaModule`, `xla-compile-module`)
(load (string-append *xla-pkg-dir* "/module.scm"))
