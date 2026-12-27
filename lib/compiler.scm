;; LiTorch Lush-Style C/C++ Transpiler (`define-native` & `define-native-module`)
;;
;; Compiles typed Lisp functions and PyTorch tensor kernels directly to C++17,
;; builds a shared library with `g++ -O3 -march=native` (cached by content hash
;; in build/native_cache/), and hot-loads it into the live REPL via FFI.
;;
;; Example:
;;   (define-native (fib-c (n int64) -> int64)
;;     "Native C-compiled recursive Fibonacci."
;;     (if (< n 2) n (+ (fib-c (- n 1)) (fib-c (- n 2)))))
;;
;;   (c-source fib-c)   ; inspect generated C++ source
;;   (help fib-c)       ; view online doc

(define (%litorch-find-root)
  "Locate the LiTorch installation/source root containing `include/litorch_ffi.hpp`."
  (let ((exe (executable-dir)))
    (cond
      ((and exe (regular-file? (%path-join exe "include/litorch_ffi.hpp"))) exe)
      ((regular-file? "include/litorch_ffi.hpp") ".")
      ((regular-file? "../include/litorch_ffi.hpp") "..")
      (exe exe)
      (else "."))))

(define *litorch-root* (%litorch-find-root)
  "Root directory of the LiTorch installation (used for `-Isrc`, `-Iinclude`, and native cache).")

(define (%litorch-default-native-cache)
  (let ((env-cache (getenv "LITORCH_NATIVE_CACHE")))
    (cond
      ((and env-cache (> (string-length env-cache) 0)) env-cache)
      (else
       (let ((repo-cache (%path-join *litorch-root* "build/native_cache")))
         (if (mkdir-p repo-cache)
             repo-cache
             (%path-join (or (getenv "HOME") (system-temp-dir)) ".litorch/native_cache")))))))

(define *native-cache-dir* (%litorch-default-native-cache))
(define *native-sources* (make-dict))
(define *native-verbose* #f)
(define *gpu-codegen* 'auto
  "Target GPU kernel codegen mode for fused kernels: `'auto` (default), `'cuda`, `'mps`, `'xpu`, or `'off`.")
(define *gpu-sources* (make-dict)
  "Generated GPU kernel sources (CUDA / Metal MSL / SYCL) keyed by function symbol.")

;; ==================== Identifier & Type Helpers ====================

(define (%c-escape-char ch)
  (cond ((eq? ch #\-) "_")
        ((eq? ch #\?) "_p")
        ((eq? ch #\!) "_bang")
        ((eq? ch #\>) "_gt_")
        ((eq? ch #\<) "_lt_")
        ((eq? ch #\*) "_star")
        ((eq? ch #\+) "_plus")
        ((eq? ch #\/) "_div")
        ((eq? ch #\%) "_mod")
        ((eq? ch #\=) "_eq")
        ((eq? ch #\.) "_")
        (else (format "~a" ch))))

(define (%c-ident sym)
  (let* ((s (if (symbol? sym) (symbol->string sym) sym))
         (n (string-length s)))
    (let loop ((i 0) (acc ""))
      (if (>= i n)
          acc
          (loop (+ i 1) (string-append acc (%c-escape-char (string-ref s i))))))))

(define (%c-fn-ident sym)
  (string-append "lt_fn_" (%c-ident sym)))

(define (%c-var-ident sym)
  (string-append "v_" (%c-ident sym)))

(define (%c-escape-string s)
  (let ((n (string-length s)))
    (let loop ((i 0) (acc "\""))
      (if (>= i n)
          (string-append acc "\"")
          (let ((ch (string-ref s i)))
            (loop (+ i 1)
                  (string-append acc
                    (cond ((eq? ch #\") "\\\"")
                          ((eq? ch #\\) "\\\\")
                          ((eq? ch #\newline) "\\n")
                          ((eq? ch #\tab) "\\t")
                          (else (format "~a" ch))))))))))

(define (%c-type tsym)
  (case tsym
    ((int64 long)       "int64_t")
    ((int32 int)        "int32_t")
    ((float64 double)   "double")
    ((float32 float)    "float")
    ((bool)             "bool")
    ((void)             "void")
    ((string)           "std::string")
    ((pointer ptr)      "void*")
    ((f32*)             "float*")
    ((f64*)             "double*")
    ((i64*)             "int64_t*")
    ((i32*)             "int32_t*")
    ((tensor)           "torch::Tensor")
    (else (error "define-native: unknown native type" tsym))))

(define (%uses-torch? form)
  (cond ((symbol? form)
         (or (eq? form 'tensor)
             (eq? form 'tensor-data-f32)
             (eq? form 'tensor-data-f64)
             (eq? form 'tensor-data-i64)
             (eq? form 'tensor-data-i32)
             (eq? form 'tensor-numel)
             (eq? form 'tensor-size)
             (eq? form 'tensor-zeros-f32)
             (eq? form 'tensor-zeros-f64)))
        ((pair? form)
         (or (%uses-torch? (car form)) (%uses-torch? (cdr form))))
        (else #f)))

;; ==================== Signature Parser ====================
;; Parses: (name (p1 T1) (p2 T2) ... -> RetType)
;; Returns: (list name-sym params-alist ret-type-sym)

(define (%parse-native-sig sig)
  (unless (and (pair? sig) (symbol? (car sig)))
    (error "define-native: signature must be (name (arg type) ... -> ret-type)" sig))
  (let ((fname (car sig)))
    (let loop ((xs (cdr sig)) (params '()))
      (cond
        ((null? xs)
         (error "define-native: missing '-> ret-type' in signature" sig))
        ((eq? (car xs) '->)
         (unless (and (pair? (cdr xs)) (null? (cddr xs)) (symbol? (cadr xs)))
           (error "define-native: expected single return type after '->'" sig))
         (list fname (reverse params) (cadr xs)))
        (else
         (let ((p (car xs)))
           (unless (and (pair? p) (symbol? (car p)) (pair? (cdr p)) (symbol? (cadr p)) (null? (cddr p)))
             (error "define-native: parameter must be (name type), got" p))
           (loop (cdr xs) (cons (cons (car p) (cadr p)) params))))))))

;; ==================== C++ Code Emitter ====================

(define (%emit-binop op args fn-set)
  (let ((c-args (map (lambda (a) (%emit-expr a fn-set)) args)))
    (if (= (length c-args) 1)
        (format "(~a(~a))" op (car c-args))
        (let loop ((rest (cdr c-args)) (acc (car c-args)))
          (if (null? rest)
              acc
              (loop (cdr rest) (format "(~a ~a ~a)" acc op (car rest))))))))

(define (%emit-expr expr fn-set)
  (cond
    ((integer? expr) (format "int64_t(~aLL)" expr))
    ((real? expr)    (number->string expr))
    ((boolean? expr) (if expr "true" "false"))
    ((string? expr)  (%c-escape-string expr))
    ((symbol? expr)  (%c-var-ident expr))
    ((not (pair? expr))
     (error "define-native: unsupported literal in native code" expr))
    (else
     (let ((op (car expr))
           (args (cdr expr)))
       (case op
         ;; Raw inline C++ escape hatch (Lush #{ ... #})
         ((c-inline)
          (format "(~a)" (car args)))

         ;; Explicit numeric/bool casts
         ((int64)         (format "static_cast<int64_t>(~a)" (%emit-expr (car args) fn-set)))
         ((int32 int)     (format "static_cast<int32_t>(~a)" (%emit-expr (car args) fn-set)))
         ((float64 double)(format "static_cast<double>(~a)"  (%emit-expr (car args) fn-set)))
         ((float32 float) (format "static_cast<float>(~a)"   (%emit-expr (car args) fn-set)))
         ((bool)          (format "static_cast<bool>(~a)"    (%emit-expr (car args) fn-set)))

         ;; Arithmetic & bitwise
         ((+)             (%emit-binop "+" args fn-set))
         ((-)             (if (= (length args) 1)
                              (format "(-(~a))" (%emit-expr (car args) fn-set))
                              (%emit-binop "-" args fn-set)))
         ((*)             (%emit-binop "*" args fn-set))
         ((/)             (if (= (length args) 1)
                              (format "(1.0 / (~a))" (%emit-expr (car args) fn-set))
                              (%emit-binop "/" args fn-set)))
         ((modulo remainder %) (%emit-binop "%" args fn-set))
         ((bit-and)       (%emit-binop "&" args fn-set))
         ((bit-or)        (%emit-binop "|" args fn-set))
         ((bit-xor)       (%emit-binop "^" args fn-set))
         ((bit-shl)       (%emit-binop "<<" args fn-set))
         ((bit-shr)       (%emit-binop ">>" args fn-set))

         ;; Comparisons & logic
         ((=)             (%emit-binop "==" args fn-set))
         ((!=)            (%emit-binop "!=" args fn-set))
         ((<)             (%emit-binop "<"  args fn-set))
         ((<=)            (%emit-binop "<=" args fn-set))
         ((>)             (%emit-binop ">"  args fn-set))
         ((>=)            (%emit-binop ">=" args fn-set))
         ((and)           (if (null? args) "true"  (%emit-binop "&&" args fn-set)))
         ((or)            (if (null? args) "false" (%emit-binop "||" args fn-set)))
         ((not)           (format "(!(~a))" (%emit-expr (car args) fn-set)))

         ;; Standard C++ math library
         ((sin cos tan asin acos atan sinh cosh tanh exp log log2 log10 sqrt fabs floor ceil round)
          (format "std::~a(~a)" (symbol->string op) (%emit-expr (car args) fn-set)))
         ((abs)
          (format "std::abs(~a)" (%emit-expr (car args) fn-set)))
         ((pow expt)
          (format "std::pow(~a, ~a)" (%emit-expr (car args) fn-set) (%emit-expr (cadr args) fn-set)))
         ((atan2 hypot fmod)
          (format "std::~a(~a, ~a)" (symbol->string op)
                  (%emit-expr (car args) fn-set) (%emit-expr (cadr args) fn-set)))
         ((min max)
          (format "((~a) ~a (~a) ? (~a) : (~a))"
                  (%emit-expr (car args) fn-set)
                  (if (eq? op 'min) "<" ">")
                  (%emit-expr (cadr args) fn-set)
                  (%emit-expr (car args) fn-set)
                  (%emit-expr (cadr args) fn-set)))

         ;; Zero-copy PyTorch tensor data pointers & raw indexing
         ((tensor-data-f32) (format "(~a).data_ptr<float>()"   (%emit-expr (car args) fn-set)))
         ((tensor-data-f64) (format "(~a).data_ptr<double>()"  (%emit-expr (car args) fn-set)))
         ((tensor-data-i64) (format "(~a).data_ptr<int64_t>()" (%emit-expr (car args) fn-set)))
         ((tensor-data-i32) (format "(~a).data_ptr<int32_t>()" (%emit-expr (car args) fn-set)))
         ((tensor-numel)    (format "(~a).numel()"             (%emit-expr (car args) fn-set)))
         ((tensor-size)     (format "(~a).size(~a)" (%emit-expr (car args) fn-set) (%emit-expr (cadr args) fn-set)))
         ((tensor-contiguous) (format "(~a).contiguous()"      (%emit-expr (car args) fn-set)))
         ((tensor-empty-like) (format "torch::empty_like(~a)"  (%emit-expr (car args) fn-set)))
         ((tensor-zeros-like) (format "torch::zeros_like(~a)"  (%emit-expr (car args) fn-set)))
         ((tensor-ones-like)  (format "torch::ones_like(~a)"   (%emit-expr (car args) fn-set)))
         ((no-grad-tensor)    "torch::Tensor()")
         ((grads)
          (format "torch::autograd::variable_list{~a}"
                  (string-join (map (lambda (a) (%emit-expr a fn-set)) args) ", ")))
         ((tensor-zeros-f32)
          (format "torch::zeros({~a}, torch::kFloat32)"
                  (string-join (map (lambda (a) (%emit-expr a fn-set)) args) ", ")))
         ((tensor-zeros-f64)
          (format "torch::zeros({~a}, torch::kFloat64)"
                  (string-join (map (lambda (a) (%emit-expr a fn-set)) args) ", ")))
         ((aref)
          (format "((~a)[~a])" (%emit-expr (car args) fn-set) (%emit-expr (cadr args) fn-set)))
         ((aset!)
          (format "((~a)[~a] = (~a))"
                  (%emit-expr (car args) fn-set)
                  (%emit-expr (cadr args) fn-set)
                  (%emit-expr (caddr args) fn-set)))

         ;; Conditional expression
         ((if)
          (if (= (length args) 3)
              (format "((~a) ? (~a) : (~a))"
                      (%emit-expr (car args) fn-set)
                      (%emit-expr (cadr args) fn-set)
                      (%emit-expr (caddr args) fn-set))
              (error "define-native: expression-position if requires else branch" expr)))

         ;; Assignment expression
         ((set!)
          (format "(~a = (~a))" (%c-var-ident (car args)) (%emit-expr (cadr args) fn-set)))
         ((setq)
          (let loop ((xs args) (parts '()))
            (if (null? xs)
                (format "(~a)" (string-join (reverse parts) ", "))
                (loop (cddr xs)
                      (cons (format "(~a = (~a))"
                                    (%c-var-ident (car xs))
                                    (%emit-expr (cadr xs) fn-set))
                            parts)))))

         ;; Expression-position let / begin via C++ IIFE lambda
         ((let let* begin cond)
          (format "([&]() { ~a })()" (%emit-stmt expr fn-set #t)))

         ;; Function call (self or sibling in module, or raw C function)
         (else
          (let ((callee (if (memq op fn-set) (%c-fn-ident op) (symbol->string op)))
                (c-args (map (lambda (a) (%emit-expr a fn-set)) args)))
            (format "~a(~a)" callee (string-join c-args ", ")))))))))

(define (%emit-binding-decl bf fn-set)
  ;; Supports (x init) -> auto v_x = init;  OR  ((x type) init) -> CType v_x = init;
  (let ((lhs (car bf))
        (rhs (%emit-expr (cadr bf) fn-set)))
    (if (pair? lhs)
        (format "~a ~a = ~a;" (%c-type (cadr lhs)) (%c-var-ident (car lhs)) rhs)
        (format "auto ~a = ~a;" (%c-var-ident lhs) rhs))))

(define (%emit-seq forms fn-set is-ret)
  (let loop ((xs forms) (acc '()))
    (cond
      ((null? xs) (string-join (reverse acc) "\n"))
      ((null? (cdr xs))
       (string-join (reverse (cons (%emit-stmt (car xs) fn-set is-ret) acc)) "\n"))
      (else
       (loop (cdr xs) (cons (%emit-stmt (car xs) fn-set #f) acc))))))

(define (%emit-stmt expr fn-set is-ret)
  (if (not (pair? expr))
      (if is-ret
          (format "  return ~a;" (%emit-expr expr fn-set))
          (format "  (void)(~a);" (%emit-expr expr fn-set)))
      (let ((op (car expr))
            (args (cdr expr)))
        (case op
          ((c-inline)
           (if is-ret
               (format "  return (~a);" (car args))
               (format "  ~a;" (car args))))

          ((return)
           (if (null? args)
               "  return;"
               (format "  return ~a;" (%emit-expr (car args) fn-set))))

          ((begin)
           (%emit-seq args fn-set is-ret))

          ((if)
           (let ((c (%emit-expr (car args) fn-set))
                 (t (%emit-stmt (cadr args) fn-set is-ret)))
             (if (= (length args) 3)
                 (format "  if (~a) {\n~a\n  } else {\n~a\n  }"
                         c t (%emit-stmt (caddr args) fn-set is-ret))
                 (format "  if (~a) {\n~a\n  }" c t))))

          ((when)
           (format "  if (~a) {\n~a\n  }"
                   (%emit-expr (car args) fn-set)
                   (%emit-seq (cdr args) fn-set #f)))

          ((unless)
           (format "  if (!(~a)) {\n~a\n  }"
                   (%emit-expr (car args) fn-set)
                   (%emit-seq (cdr args) fn-set #f)))

          ((cond)
           (let loop ((clauses args) (first #t) (acc ""))
             (if (null? clauses)
                 acc
                 (let* ((cl (car clauses))
                        (test (car cl))
                        (body (%emit-seq (cdr cl) fn-set is-ret)))
                   (cond
                     ((eq? test 'else)
                      (string-append acc (format " else {\n~a\n  }" body)))
                     (first
                      (loop (cdr clauses) #f
                            (format "  if (~a) {\n~a\n  }" (%emit-expr test fn-set) body)))
                     (else
                      (loop (cdr clauses) #f
                            (string-append acc
                              (format " else if (~a) {\n~a\n  }" (%emit-expr test fn-set) body)))))))))

          ((while)
           (format "  while (~a) {\n~a\n  }"
                   (%emit-expr (car args) fn-set)
                   (%emit-seq (cdr args) fn-set #f)))

          ((for)
           ;; (for (i start end [step]) body...)
           (let* ((spec (car args))
                  (var  (%c-var-ident (car spec)))
                  (s0   (%emit-expr (cadr spec) fn-set))
                  (s1   (%emit-expr (caddr spec) fn-set))
                  (step (if (>= (length spec) 4) (%emit-expr (cadddr spec) fn-set) "1")))
             (format "  for (int64_t ~a = ~a; ~a < ~a; ~a += ~a) {\n~a\n  }"
                     var s0 var s1 var step (%emit-seq (cdr args) fn-set #f))))

          ((parallel-for)
           ;; (parallel-for (i start end [step]) body...) — OpenMP multi-threaded loop
           (let* ((spec (car args))
                  (var  (%c-var-ident (car spec)))
                  (s0   (%emit-expr (cadr spec) fn-set))
                  (s1   (%emit-expr (caddr spec) fn-set))
                  (step (if (>= (length spec) 4) (%emit-expr (cadddr spec) fn-set) "1")))
             (format "  #pragma omp parallel for schedule(static)\n  for (int64_t ~a = ~a; ~a < ~a; ~a += ~a) {\n~a\n  }"
                     var s0 var s1 var step (%emit-seq (cdr args) fn-set #f))))

          ((let let*)
           (let* ((bindings (car args))
                  (body (cdr args))
                  (decls (map (lambda (bf) (string-append "  " (%emit-binding-decl bf fn-set))) bindings)))
             (format "  {\n~a\n~a\n  }"
                     (string-join decls "\n")
                     (%emit-seq body fn-set is-ret))))

          ((set!)
           (let ((s (format "  ~a = ~a;" (%c-var-ident (car args)) (%emit-expr (cadr args) fn-set))))
             (if is-ret (string-append s "\n  return " (%c-var-ident (car args)) ";") s)))

          ((setq)
           (let loop ((xs args) (parts '()) (last-var ""))
             (if (null? xs)
                 (let ((body (string-join (reverse parts) "\n")))
                   (if is-ret
                       (string-append body "\n  return " last-var ";")
                       body))
                 (let ((v (%c-var-ident (car xs))))
                   (loop (cddr xs)
                         (cons (format "  ~a = ~a;" v (%emit-expr (cadr xs) fn-set)) parts)
                         v)))))

          (else
           (if is-ret
               (format "  return ~a;" (%emit-expr expr fn-set))
               (format "  ~a;" (%emit-expr expr fn-set))))))))

;; ==================== Module Codegen, Compilation & Hot-Loading ====================

(define (%extract-doc-and-body forms)
  (if (and (pair? forms) (string? (car forms)) (pair? (cdr forms)))
      (cons (car forms) (cdr forms))
      (cons "" forms)))

(define (%str-has-substr? hay needle)
  (let ((nh (string-length hay)) (nn (string-length needle)))
    (if (> nn nh)
        #f
        (let loop ((i 0))
          (cond ((> (+ i nn) nh) #f)
                ((string=? (substring hay i (+ i nn)) needle) #t)
                (else (loop (+ i 1))))))))

(define (%uses-omp? form)
  (cond
    ((string? form) (%str-has-substr? form "#pragma omp"))
    ((not (pair? form)) #f)
    ((eq? (car form) 'parallel-for) #t)
    (else (or (%uses-omp? (car form)) (%uses-omp? (cdr form))))))

(define (%native-shared-ext)
  (if (eq? (try (os-platform) (catch _ 'linux)) 'windows) ".dll" ".so"))

(define (%win-find-import-lib name)
  (let* ((exe-dir (try (executable-dir) (catch _ "")))
         (cands (list
                  (%path-join exe-dir name)
                  (%path-join (%path-join *litorch-root* "build-win/Release") name)
                  (%path-join (%path-join *litorch-root* "build/Release") name)
                  (%path-join (%path-join *litorch-root* "build") name))))
    (let loop ((xs cands))
      (cond ((null? xs) "")
            ((file-exists? (car xs)) (car xs))
            (else (loop (cdr xs)))))))

;; ==================== GPU Kernel Toolchain Discovery & Compilation ====================

(define (%compiler-split-char s ch)
  (let ((n (string-length s)))
    (let loop ((i 0) (st 0) (acc '()))
      (cond ((>= i n)
             (reverse (if (< st i) (cons (substring s st i) acc) acc)))
            ((eq? (string-ref s i) ch)
             (loop (+ i 1) (+ i 1) (if (< st i) (cons (substring s st i) acc) acc)))
            (else (loop (+ i 1) st acc))))))

(define (%compiler-find-exe name . extra-dirs)
  (let* ((plat (try (os-platform) (catch _ 'linux)))
         (win? (eq? plat 'windows))
         (sep  (if win? #\; #\:))
         (dirs (append (%compiler-split-char (or (getenv "PATH") "") sep) extra-dirs)))
    (let loop ((ds dirs))
      (if (null? ds)
          #f
          (let* ((d (car ds))
                 (p (and (string? d) (> (string-length d) 0) (%path-join d name)))
                 (p-exe (and p win? (string-append p ".exe"))))
            (cond ((and p (regular-file? p)) p)
                  ((and p-exe (regular-file? p-exe)) p-exe)
                  (else (loop (cdr ds)))))))))

(define (%gpu-find-nvcc)
  (let ((cuda-home (or (getenv "CUDA_HOME") (getenv "CUDA_PATH") "")))
    (%compiler-find-exe "nvcc"
                        (if (> (string-length cuda-home) 0) (%path-join cuda-home "bin") "")
                        "/usr/local/cuda/bin"
                        "/opt/cuda/bin")))

(define (%gpu-find-icpx)
  (%compiler-find-exe "icpx"
                      "/opt/intel/oneapi/compiler/latest/bin"
                      "/opt/intel/oneapi/compiler/latest/linux/bin"))

(define (%gpu-cuda-ready?)
  (let* ((nvcc   (%gpu-find-nvcc))
         (tp     (try (torch-prefix) (catch _ "")))
         (has-hdr (and (> (string-length tp) 0)
                       (regular-file? (%path-join tp "include/c10/cuda/CUDAStream.h")))))
    (and nvcc has-hdr
         (try (begin (torch-load!) (torch-cuda-available?)) (catch _ #f)))))

(define (%gpu-mps-ready?)
  (let* ((plat (try (os-platform) (catch _ 'linux)))
         (tp   (try (torch-prefix) (catch _ "")))
         (has-hdr (and (> (string-length tp) 0)
                       (regular-file? (%path-join tp "include/ATen/mps/MPSStream.h")))))
    (and (eq? plat 'macos) has-hdr
         (try (begin (torch-load!) (torch-mps-available?)) (catch _ #f)))))

(define (%gpu-xpu-ready?)
  (let* ((icpx (%gpu-find-icpx))
         (tp   (try (torch-prefix) (catch _ "")))
         (has-hdr (and (> (string-length tp) 0)
                       (regular-file? (%path-join tp "include/c10/xpu/XPUStream.h")))))
    (and icpx has-hdr
         (try (begin (torch-load!) (torch-xpu-available?)) (catch _ #f)))))

(define (gpu-codegen-backends)
  "Return the list of available native GPU JIT backends on this machine (subset of `'(cuda mps xpu)`)."
  (let ((acc '()))
    (when (%gpu-cuda-ready?) (set! acc (cons 'cuda acc)))
    (when (%gpu-mps-ready?)  (set! acc (cons 'mps acc)))
    (when (%gpu-xpu-ready?)  (set! acc (cons 'xpu acc)))
    (reverse acc)))

(define (gpu-codegen-active-backend)
  "Return the active GPU codegen backend symbol (`'cuda`, `'mps`, `'xpu`, or `#f`) based on `*gpu-codegen*`."
  (cond
    ((or (eq? *gpu-codegen* 'off) (not *gpu-codegen*)) #f)
    ((eq? *gpu-codegen* 'auto)
     (let ((bs (gpu-codegen-backends)))
       (if (null? bs) #f (car bs))))
    ((memq *gpu-codegen* (gpu-codegen-backends)) *gpu-codegen*)
    (else #f)))

(define (%gpu-cuda-arch-flags)
  (let ((env-arch (getenv "LITORCH_CUDA_ARCH")))
    (if (and env-arch (> (string-length env-arch) 0))
        (list (string-append "-arch=" env-arch))
        (let ((r (try (exec-argv (list "nvidia-smi" "--query-gpu=compute_cap" "--format=csv,noheader"))
                      (catch _ (list 1 "")))))
          (if (and (= (car r) 0) (> (string-length (cadr r)) 0))
              (let* ((raw (cadr r))
                     (line (car (%compiler-split-char raw #\newline)))
                     (parts (%compiler-split-char line #\.)))
                (if (>= (length parts) 2)
                    (list (format "-arch=sm_~a~a" (car parts) (cadr parts)))
                    (list "-arch=native")))
              (list "-arch=native"))))))

(define (%compile-cuda-obj cu-src)
  "Compile pure CUDA C++ `.cu` kernel source into a cached relocatable `.o` via `nvcc` (shell-free).
Returns `(list obj-path extra-link-flags)`."
  (let* ((nvcc    (or (%gpu-find-nvcc) (error "gpu-codegen: nvcc not found on PATH or CUDA_HOME")))
         (cu-bin  (%path-dirname nvcc))
         (cu-root (%path-dirname cu-bin))
         (cu-inc  (%path-join cu-root "include"))
         (cu-lib  (let ((l64 (%path-join cu-root "lib64"))
                        (l   (%path-join cu-root "lib")))
                    (if (directory? l64) l64 l)))
         (h       (hash-string cu-src))
         (cu-path (format "~a/lt_cu_~a.cu" *native-cache-dir* h))
         (o-path  (format "~a/lt_cu_~a.o"  *native-cache-dir* h)))
    (mkdir-p *native-cache-dir*)
    (unless (file-exists? o-path)
      (write-file cu-path cu-src)
      (let* ((argv (append (list nvcc "-std=c++17" "-O3" "--use_fast_math" "-Xcompiler" "-fPIC")
                           (%gpu-cuda-arch-flags)
                           (list "-c" cu-path "-o" o-path)))
             (res  (exec-argv argv)))
        (unless (= (car res) 0)
          (error (format "gpu-codegen (CUDA): nvcc failed:\n~a\n--- Generated CUDA ---\n~a"
                         (cadr res) cu-src)))))
    (list o-path
          (append
            (if (directory? cu-inc) (list "-isystem" cu-inc) '())
            (if (directory? cu-lib)
                (list (string-append "-L" cu-lib) (string-append "-Wl,-rpath," cu-lib) "-lcudart")
                (list "-lcudart"))))))

(define (%compile-metal-obj mm-src)
  "Compile an Objective-C++ Apple Metal (MPS) compute dispatcher `.mm` into a cached `.o`.
Returns `(list obj-path extra-link-flags)`."
  (let* ((tp      (torch-prefix))
         (cxx-std (try (torch-cxx-std) (catch _ "c++17")))
         (src-inc (%path-join *litorch-root* "src"))
         (hdr-inc (%path-join *litorch-root* "include"))
         (h       (hash-string mm-src))
         (mm-path (format "~a/lt_mps_~a.mm" *native-cache-dir* h))
         (o-path  (format "~a/lt_mps_~a.o"  *native-cache-dir* h)))
    (mkdir-p *native-cache-dir*)
    (unless (file-exists? o-path)
      (write-file mm-path mm-src)
      (let* ((argv (list "clang++" (string-append "-std=" cxx-std) "-ObjC++" "-fobjc-arc"
                         "-O3" "-fPIC"
                         (string-append "-I" src-inc) (string-append "-I" hdr-inc)
                         "-isystem" (string-append tp "/include")
                         "-isystem" (string-append tp "/include/torch/csrc/api/include")
                         "-c" mm-path "-o" o-path))
             (res  (exec-argv argv)))
        (unless (= (car res) 0)
          (error (format "gpu-codegen (Metal/MPS): clang++ failed:\n~a\n--- Generated Metal/ObjC++ ---\n~a"
                         (cadr res) mm-src)))))
    (list o-path (list "-framework" "Metal" "-framework" "Foundation"))))

(define (%compile-sycl-obj sycl-src)
  "Compile an Intel XPU SYCL C++ kernel `.cpp` into a cached `.o` via `icpx -fsycl`.
Returns `(list obj-path extra-link-flags)`."
  (let* ((icpx     (or (%gpu-find-icpx) (error "gpu-codegen: icpx not found on PATH or /opt/intel/oneapi")))
         (h        (hash-string sycl-src))
         (cpp-path (format "~a/lt_xpu_~a.cpp" *native-cache-dir* h))
         (o-path   (format "~a/lt_xpu_~a.o"   *native-cache-dir* h)))
    (mkdir-p *native-cache-dir*)
    (unless (file-exists? o-path)
      (write-file cpp-path sycl-src)
      (let* ((argv (list icpx "-fsycl" "-O3" "-fPIC" "-c" cpp-path "-o" o-path))
             (res  (exec-argv argv)))
        (unless (= (car res) 0)
          (error (format "gpu-codegen (XPU/SYCL): icpx failed:\n~a\n--- Generated SYCL ---\n~a"
                         (cadr res) sycl-src)))))
    (list o-path (list "-fsycl"))))

(define (%compile-gpu-obj backend src)
  (cond
    ((eq? backend 'cuda) (%compile-cuda-obj src))
    ((eq? backend 'mps)  (%compile-metal-obj src))
    ((eq? backend 'xpu)  (%compile-sycl-obj src))
    (else (error "gpu-codegen: unsupported backend:" backend))))

(define (%native-compile-argv src-inc hdr-inc cpp-path so-path . rest)
  (let* ((omp?        (and (pair? rest) (car rest)))
         (needs-torch (and (pair? rest) (pair? (cdr rest)) (cadr rest)))
         (extra-objs  (if (and (pair? rest) (pair? (cdr rest)) (pair? (cddr rest))) (caddr rest) '()))
         (extra-flags (if (and (pair? rest) (pair? (cdr rest)) (pair? (cddr rest)) (pair? (cdddr rest))) (cadddr rest) '()))
         (plat        (try (os-platform) (catch _ 'linux)))
         (macos?      (eq? plat 'macos))
         (windows?    (eq? plat 'windows))
         (cxx-std     (try (torch-cxx-std) (catch _ "c++17")))
         (tp          (if needs-torch (torch-prefix) ""))
         (abi-info    (try (litorch-abi-info) (catch _ #f)))
         (abi-backend (if (and abi-info (dict? abi-info)) (dict-ref abi-info 'backend "cpu") "cpu"))
         (torch-defs  (if needs-torch
                          (append
                            (cond
                              ((equal? abi-backend "xpu")
                               (list (if windows? "/DLITORCH_WITH_XPU=1" "-DLITORCH_WITH_XPU=1")))
                              ((equal? abi-backend "cuda")
                               (list (if windows? "/DLITORCH_WITH_CUDA=1" "-DLITORCH_WITH_CUDA=1")))
                              (else '()))
                            (if (> (string-length tp) 0)
                                (list (string-append (if windows? "/DLITORCH_TORCH_PREFIX=\"" "-DLITORCH_TORCH_PREFIX=\"")
                                                     tp "\""))
                                '()))
                          '())))
    (cond
      (windows?
       (let* ((core-lib  (%win-find-import-lib "litorch_core.lib"))
              (torch-lib (if needs-torch (%win-find-import-lib "litorch_torch.lib") "")))
         (append
           (list "cl" "/nologo" (string-append "/std:" cxx-std)
                 "/O2" "/EHsc" "/MD" "/utf-8" "/DNOMINMAX" "/D_CRT_SECURE_NO_WARNINGS" "/LD")
           torch-defs
           (if omp? (list "/openmp") '())
           (list (string-append "/I" src-inc) (string-append "/I" hdr-inc))
           (if needs-torch
               (list (string-append "/I" tp "/include")
                     (string-append "/I" tp "/include/torch/csrc/api/include"))
               '())
           (cons cpp-path extra-objs)
           (list (string-append "/Fe:" so-path) "/link")
           (if (> (string-length core-lib) 0) (list core-lib) '())
           (if needs-torch
               (append (list (string-append "/LIBPATH:" tp "/lib")
                             "torch.lib" "torch_cpu.lib" "c10.lib")
                       (if (> (string-length torch-lib) 0) (list torch-lib) '()))
               '())
           extra-flags)))
      (macos?
       (append
         (list "clang++" (string-append "-std=" cxx-std) "-O3" "-fPIC" "-shared"
               "-undefined" "dynamic_lookup")
         torch-defs
         (list (string-append "-I" src-inc) (string-append "-I" hdr-inc) cpp-path)
         extra-objs
         (if needs-torch
             (list "-isystem" (string-append tp "/include")
                   "-isystem" (string-append tp "/include/torch/csrc/api/include"))
             '())
         extra-flags
         (list "-o" so-path)))
      (else
       (let* ((abi (try (torch-cxx11-abi) (catch _ 1)))
              (use-icpx? (and (member "-fsycl" extra-flags) (%gpu-find-icpx))))
         (append
           (list (or use-icpx? "g++") (string-append "-std=" cxx-std) "-O3" "-march=native" "-fPIC" "-shared"
                 (format "-D_GLIBCXX_USE_CXX11_ABI=~a" abi))
           torch-defs
           (if omp? (list "-fopenmp") '())
           (list (string-append "-I" src-inc) (string-append "-I" hdr-inc) cpp-path)
           extra-objs
           (if needs-torch
               (list "-isystem" (string-append tp "/include")
                     "-isystem" (string-append tp "/include/torch/csrc/api/include"))
               '())
           extra-flags
           (list "-o" so-path)))))))

(define (%native-compile-cmd src-inc hdr-inc cpp-path torch-flags so-path . rest)
  (let* ((omp?        (and (pair? rest) (car rest)))
         (needs-torch (and (pair? rest) (pair? (cdr rest)) (cadr rest)))
         (plat        (try (os-platform) (catch _ 'linux)))
         (macos?      (eq? plat 'macos))
         (windows?    (eq? plat 'windows))
         (cxx-std     (try (torch-cxx-std) (catch _ "c++17")))
         (omp-flags   (if omp?
                          (cond (windows? "/openmp")
                                (macos?   "")
                                (else     "-fopenmp"))
                          "")))
    (cond
      (windows?
       (let* ((tp         (torch-prefix))
              (core-lib   (%win-find-import-lib "litorch_core.lib"))
              (torch-lib  (if needs-torch (%win-find-import-lib "litorch_torch.lib") ""))
              (t-inc      (if needs-torch
                              (format "/I\"~a/include\" /I\"~a/include/torch/csrc/api/include\"" tp tp)
                              ""))
              (t-link     (if needs-torch
                              (format "/LIBPATH:\"~a/lib\" torch.lib torch_cpu.lib c10.lib ~a"
                                      tp (if (> (string-length torch-lib) 0) (format "\"~a\"" torch-lib) ""))
                              ""))
              (c-link     (if (> (string-length core-lib) 0) (format "\"~a\"" core-lib) "")))
         (format "cl /nologo /std:~a /O2 /EHsc /MD /utf-8 /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS /LD ~a /I\"~a\" /I\"~a\" ~a \"~a\" /Fe:\"~a\" /link ~a ~a"
                 cxx-std omp-flags src-inc hdr-inc t-inc cpp-path so-path c-link t-link)))
      (macos?
       (format "clang++ -std=~a -O3 -fPIC -shared -undefined dynamic_lookup ~a -I\"~a\" -I\"~a\" \"~a\" ~a -o \"~a\""
               cxx-std omp-flags src-inc hdr-inc cpp-path torch-flags so-path))
      (else
       (let ((abi (try (torch-cxx11-abi) (catch _ 1))))
         (format "g++ -std=~a -O3 -march=native -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI=~a ~a -I\"~a\" -I\"~a\" \"~a\" ~a -o \"~a\""
                 cxx-std abi omp-flags src-inc hdr-inc cpp-path torch-flags so-path))))))

(define (%compile-native-module-impl fn-defs . rest)
  ;; fn-defs: list of `(c-include "<hdr>" ...)` directives and `(sig . body-with-optional-doc)`
  ;; optional rest: `(gpu-spec)` where gpu-spec is `#f` or `(list backend gpu-src host-decls [display-src])`
  (let* ((gpu-spec    (and (pair? rest) (car rest)))
         (gpu-backend (and gpu-spec (car gpu-spec)))
         (gpu-src     (and gpu-spec (cadr gpu-spec)))
         (gpu-decls   (if (and gpu-spec (>= (length gpu-spec) 3)) (caddr gpu-spec) ""))
         (gpu-disp    (if (and gpu-spec (>= (length gpu-spec) 4)) (list-ref gpu-spec 3) gpu-src))
         (extra-inc-lines
          (let loop ((xs fn-defs) (acc '()))
            (cond
              ((null? xs) (reverse acc))
              ((and (pair? (car xs)) (eq? (caar xs) 'c-include))
               (loop (cdr xs)
                     (append (reverse (map (lambda (h) (format "#include ~a\n" h)) (cdar xs))) acc)))
              (else (loop (cdr xs) acc)))))
         (extra-preamble
          (let loop ((xs fn-defs) (acc '()))
            (cond
              ((null? xs) (string-join (reverse acc) "\n"))
              ((and (pair? (car xs)) (eq? (caar xs) 'c-preamble))
               (loop (cdr xs) (append (reverse (cdar xs)) acc)))
              (else (loop (cdr xs) acc)))))
         (user-ldflags
          (let ((macos? (eq? (try (os-platform) (catch _ 'linux)) 'macos)))
            (let loop ((xs fn-defs) (acc '()))
              (cond
                ((null? xs) (reverse acc))
                ((and (pair? (car xs)) (eq? (caar xs) 'c-ldflags))
                 (loop (cdr xs) (append (reverse (cdar xs)) acc)))
                ((and (pair? (car xs)) (eq? (caar xs) 'c-macos-ldflags))
                 (loop (cdr xs) (if macos? (append (reverse (cdar xs)) acc) acc)))
                (else (loop (cdr xs) acc))))))
         (real-defs (filter (lambda (fd)
                              (not (and (pair? fd)
                                        (memq (car fd) '(c-include c-preamble c-ldflags c-macos-ldflags)))))
                            fn-defs))
         (parsed (map (lambda (fd)
                        (let* ((sig-info (%parse-native-sig (car fd)))
                               (db (%extract-doc-and-body (cdr fd))))
                          (list (car sig-info) (cadr sig-info) (caddr sig-info) (car db) (cdr db))))
                      real-defs))
         (fn-names (map car parsed))
         (needs-torch (or (not (not gpu-spec))
                          (any (lambda (p)
                                 (or (eq? (caddr p) 'tensor)
                                     (any (lambda (pa) (eq? (cdr pa) 'tensor)) (cadr p))
                                     (%uses-torch? (list-ref p 4))))
                               parsed)))
         (needs-omp   (any (lambda (p) (%uses-omp? (list-ref p 4))) parsed))
         (header (string-append
                   (if needs-torch
                       "#include \"litorch_ffi.hpp\"\n#include <cmath>\n#include <cstdint>\n#include <algorithm>\n"
                       "#include \"litorch_ffi_core.hpp\"\n#include <cmath>\n#include <cstdint>\n#include <algorithm>\n")
                   (if needs-omp "#ifdef _OPENMP\n#include <omp.h>\n#endif\n" "")
                   (string-join extra-inc-lines "")
                   (if (> (string-length extra-preamble) 0) (string-append "\n" extra-preamble "\n") "")
                   (if (> (string-length gpu-decls) 0) (string-append "\n" gpu-decls "\n") "")
                   "\n"))
         ;; Forward prototypes (supports mutual recursion!)
         (protos
          (map (lambda (p)
                 (let* ((fname (car p))
                        (params (cadr p))
                        (ret (%c-type (caddr p)))
                        (pstr (string-join
                                (map (lambda (pa)
                                       (format "~a ~a" (%c-type (cdr pa)) (%c-var-ident (car pa))))
                                     params)
                                ", ")))
                   (format "static ~a ~a(~a);" ret (%c-fn-ident fname) pstr)))
               parsed))
         ;; Function bodies
         (bodies
          (map (lambda (p)
                 (let* ((fname (car p))
                        (params (cadr p))
                        (ret-sym (caddr p))
                        (ret (%c-type ret-sym))
                        (body (list-ref p 4))
                        (pstr (string-join
                                (map (lambda (pa)
                                       (format "~a ~a" (%c-type (cdr pa)) (%c-var-ident (car pa))))
                                     params)
                                ", "))
                        (is-void (eq? ret-sym 'void)))
                   (format "static ~a ~a(~a) {\n~a\n}\n"
                           ret (%c-fn-ident fname) pstr (%emit-seq body fn-names (not is-void)))))
               parsed))
         ;; FFI registration entrypoint
         (regs
          (map (lambda (p)
                 (let ((fname (car p)))
                   (format "  litorch::ffi::register_fn(env, ~a, ~a);"
                           (%c-escape-string (symbol->string fname))
                           (%c-fn-ident fname))))
               parsed))
         (cpp-src
          (string-append
            header
            (string-join protos "\n")
            "\n\n"
            (string-join bodies "\n")
            "\nextern \"C\" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {\n"
            (string-join regs "\n")
            "\n}\n"))
         (hash-input (string-append
                       (if gpu-spec
                           (string-append cpp-src "\n/*GPU:" (symbol->string gpu-backend) "*/\n" gpu-src)
                           cpp-src)
                       (if (pair? user-ldflags)
                           (string-append "\n/*LDFLAGS:" (string-join user-ldflags " ") "*/")
                           "")
                       "\n/*LITORCH_ABI:" (litorch-abi-fingerprint) "*/"))
         (h (hash-string hash-input))
         (cpp-path (format "~a/lt_nat_~a.cpp" *native-cache-dir* h))
         (so-path  (format "~a/lt_nat_~a~a"   *native-cache-dir* h (%native-shared-ext))))

    (mkdir-p *native-cache-dir*)
    ;; Store generated source for (c-source name) and (gpu-source name)
    (for-each (lambda (p)
                (dict-set! *native-sources* (car p) cpp-src)
                (when gpu-disp
                  (dict-set! *gpu-sources* (car p) gpu-disp)))
              parsed)

    ;; Compile with C++ (and optional GPU) compiler directly via argv only on cache miss!
    (unless (file-exists? so-path)
      (write-file cpp-path cpp-src)
      (let* ((gpu-compiled (if gpu-spec (%compile-gpu-obj gpu-backend gpu-src) #f))
             (extra-objs   (if gpu-compiled (list (car gpu-compiled)) '()))
             (extra-flags  (append user-ldflags (if gpu-compiled (cadr gpu-compiled) '())))
             (src-inc (%path-join *litorch-root* "src"))
             (hdr-inc (%path-join *litorch-root* "include"))
             (argv (%native-compile-argv src-inc hdr-inc cpp-path so-path needs-omp needs-torch extra-objs extra-flags))
             (res  (exec-argv argv))
             (code (car res))
             (out  (cadr res)))
        (when *native-verbose*
          (println "[define-native] compiled:" so-path (if gpu-backend (format "(+ ~a GPU kernel)" gpu-backend) "")))
        (unless (= code 0)
          (error (format "define-native: native compilation failed:\n~a\n--- Generated C++ ---\n~a"
                         out cpp-src)))))

    ;; Hot-load into running LiTorch interpreter!
    ;; Ensure liblitorch_torch.so (+ libtorch/libc10) is in the global ELF scope when needed.
    (when needs-torch (torch-load!))
    (ffi-load-extension so-path)

    ;; If defined inside a module namespace, also expose in the active module
    (let ((mod (try (current-module) (catch _ #f))))
      (when mod
        (for-each (lambda (p)
                    (let ((fname (car p)))
                      (module-set! mod fname (eval fname))))
                  parsed)))

    ;; Attach docstrings to compiled native functions
    (for-each (lambda (p)
                (let ((fname (car p))
                      (fdoc  (cadddr p)))
                  (when (> (string-length fdoc) 0)
                    (set-doc! fname fdoc))))
              parsed)
    #t))

(define (%c-autograd-param-type t)
  ;; Function::apply passes torch::Tensor by value to forward()
  (if (eq? t 'tensor) "torch::Tensor" (%c-type t)))

(define (%c-save-scalar-stmt pname ptype)
  (let ((key (%c-escape-string (symbol->string pname)))
        (vid (%c-var-ident pname)))
    (case ptype
      ((int64 int32 int)
       (format "    ctx->saved_data[~a] = static_cast<int64_t>(~a);" key vid))
      ((float64 double float32 float)
       (format "    ctx->saved_data[~a] = static_cast<double>(~a);" key vid))
      ((bool)
       (format "    ctx->saved_data[~a] = static_cast<bool>(~a);" key vid))
      (else
       (error "define-native-autograd: unsupported scalar parameter type for saving" ptype)))))

(define (%c-load-scalar-stmt pname ptype)
  (let ((key (%c-escape-string (symbol->string pname)))
        (vid (%c-var-ident pname)))
    (case ptype
      ((int64)
       (format "    int64_t ~a = ctx->saved_data[~a].toInt(); (void)~a;" vid key vid))
      ((int32 int)
       (format "    int32_t ~a = static_cast<int32_t>(ctx->saved_data[~a].toInt()); (void)~a;" vid key vid))
      ((float64 double)
       (format "    double ~a = ctx->saved_data[~a].toDouble(); (void)~a;" vid key vid))
      ((float32 float)
       (format "    float ~a = static_cast<float>(ctx->saved_data[~a].toDouble()); (void)~a;" vid key vid))
      ((bool)
       (format "    bool ~a = ctx->saved_data[~a].toBool(); (void)~a;" vid key vid))
      (else
       (error "define-native-autograd: unsupported scalar parameter type for loading" ptype)))))

(define (%compile-native-autograd-impl sig clauses . rest)
  (let* ((gpu-spec    (and (pair? rest) (car rest)))
         (gpu-backend (and gpu-spec (car gpu-spec)))
         (gpu-src     (and gpu-spec (cadr gpu-spec)))
         (gpu-decls   (if (and gpu-spec (>= (length gpu-spec) 3)) (caddr gpu-spec) ""))
         (gpu-disp    (if (and gpu-spec (>= (length gpu-spec) 4)) (list-ref gpu-spec 3) gpu-src))
         (sig-info (%parse-native-sig sig))
         (fname    (car sig-info))
         (params   (cadr sig-info))
         (ret-sym  (caddr sig-info))
         (db       (%extract-doc-and-body clauses))
         (fdoc     (car db))
         (forms    (cdr db)))
    (unless (eq? ret-sym 'tensor)
      (error "define-native-autograd: return type must be tensor, got" ret-sym))
    (let ((save-syms #f)
          (fwd-body  #f)
          (bwd-arg   #f)
          (bwd-body  #f))
      (for-each
        (lambda (cl)
          (unless (pair? cl)
            (error "define-native-autograd: expected (save ...), (forward ...), or (backward ...), got" cl))
          (case (car cl)
            ((save)     (set! save-syms (cdr cl)))
            ((forward)  (set! fwd-body  (cdr cl)))
            ((backward)
             (unless (and (pair? (cdr cl)) (pair? (cadr cl)) (= (length (cadr cl)) 1) (symbol? (caadr cl)))
               (error "define-native-autograd: backward expects (backward (grad-out) body...)"))
             (set! bwd-arg  (caadr cl))
             (set! bwd-body (cddr cl)))
            (else
             (error "define-native-autograd: unknown clause" (car cl)))))
        forms)
      (unless fwd-body (error "define-native-autograd: missing (forward ...) clause"))
      (unless bwd-body (error "define-native-autograd: missing (backward (grad-out) ...) clause"))

      (let* ((tensor-params (filter (lambda (pa) (eq? (cdr pa) 'tensor)) params))
             (scalar-params (filter (lambda (pa) (not (eq? (cdr pa) 'tensor))) params))
             (saved-tensors (if save-syms save-syms (map car tensor-params)))
             (n-all         (length params))
             (n-tensors     (length tensor-params))
             (tensor-indices
              (let loop ((ps params) (idx 0) (acc '()))
                (if (null? ps)
                    (reverse acc)
                    (loop (cdr ps) (+ idx 1)
                          (if (eq? (cdar ps) 'tensor) (cons idx acc) acc)))))
             (fwd-params-str
              (string-join
                (cons "torch::autograd::AutogradContext* ctx"
                      (map (lambda (pa)
                             (format "~a ~a" (%c-autograd-param-type (cdr pa)) (%c-var-ident (car pa))))
                           params))
                ", "))
             (outer-params-str
              (string-join
                (map (lambda (pa)
                       (format "~a ~a" (%c-type (cdr pa)) (%c-var-ident (car pa))))
                     params)
                ", "))
             (apply-args-str
              (string-join (map (lambda (pa) (%c-var-ident (car pa))) params) ", "))
             (save-tensors-str
              (string-join (map %c-var-ident saved-tensors) ", "))
             (save-scalars-str
              (string-join
                (map (lambda (pa) (%c-save-scalar-stmt (car pa) (cdr pa))) scalar-params)
                "\n"))
             (load-tensors-str
              (let loop ((ts saved-tensors) (i 0) (acc '()))
                (if (null? ts)
                    (string-join (reverse acc) "\n")
                    (let ((vid (%c-var-ident (car ts))))
                      (loop (cdr ts) (+ i 1)
                            (cons (format "    torch::Tensor ~a = lt_saved[~a]; (void)~a;" vid i vid) acc))))))
             (load-scalars-str
              (string-join
                (map (lambda (pa) (%c-load-scalar-stmt (car pa) (cdr pa))) scalar-params)
                "\n"))
             (tidx-list-str
              (string-join (map number->string tensor-indices) ", "))
             (fwd-code (%emit-seq fwd-body '() #t))
             (bwd-code (%emit-seq bwd-body '() #t))
             (bwd-grad-vid (%c-var-ident bwd-arg))
             (fn-ident (%c-fn-ident fname))
             (struct-ident (string-append "LtAutograd_" fn-ident))
             (needs-omp (or (%uses-omp? fwd-body) (%uses-omp? bwd-body)))
             (cpp-src
              (string-append
                "#include \"litorch_ffi.hpp\"\n"
                "#include <cmath>\n#include <cstdint>\n#include <algorithm>\n"
                (if needs-omp "#ifdef _OPENMP\n#include <omp.h>\n#endif\n" "")
                (if (> (string-length gpu-decls) 0) (string-append "\n" gpu-decls "\n") "")
                "\n"
                (format "struct ~a : public torch::autograd::Function<~a> {\n" struct-ident struct-ident)
                (format "  static torch::autograd::variable_list lt_pack_grads(const torch::Tensor& g) {\n")
                (format "    static const int64_t kTIdx[] = {~a};\n" (if (null? tensor-indices) "0" tidx-list-str))
                (format "    if (~a != 1) throw litorch::LispError(\"~a: backward returned 1 tensor for ~a tensor inputs (use (grads ...))\");\n"
                        n-tensors fname n-tensors)
                (format "    torch::autograd::variable_list res(~a);\n" n-all)
                (format "    res[kTIdx[0]] = g;\n")
                (format "    return res;\n  }\n\n")
                (format "  static torch::autograd::variable_list lt_pack_grads(const torch::autograd::variable_list& gs) {\n")
                (format "    static const int64_t kTIdx[] = {~a};\n" (if (null? tensor-indices) "0" tidx-list-str))
                (format "    if (static_cast<int64_t>(gs.size()) == ~a) return gs;\n" n-all)
                (format "    if (static_cast<int64_t>(gs.size()) == ~a) {\n" n-tensors)
                (format "      torch::autograd::variable_list res(~a);\n" n-all)
                (format "      for (int64_t i = 0; i < ~a; ++i) res[kTIdx[i]] = gs[i];\n" n-tensors)
                (format "      return res;\n    }\n")
                (format "    throw litorch::LispError(\"~a: backward returned wrong number of gradients\");\n  }\n\n" fname)
                (format "  static torch::Tensor forward(~a) {\n" fwd-params-str)
                "    torch::Tensor lt_fwd_res = ([&]() -> torch::Tensor {\n"
                fwd-code "\n"
                "    })();\n"
                "    torch::Tensor v_out = lt_fwd_res; (void)v_out;\n"
                (if (null? saved-tensors)
                    ""
                    (format "    ctx->save_for_backward({~a});\n" save-tensors-str))
                (if (string=? save-scalars-str "") "" (string-append save-scalars-str "\n"))
                "    return lt_fwd_res;\n  }\n\n"
                "  static torch::autograd::variable_list backward(\n"
                "      torch::autograd::AutogradContext* ctx,\n"
                "      torch::autograd::variable_list grad_outputs) {\n"
                (format "    torch::Tensor ~a = grad_outputs[0]; (void)~a;\n" bwd-grad-vid bwd-grad-vid)
                (if (null? saved-tensors)
                    ""
                    (string-append "    auto lt_saved = ctx->get_saved_variables();\n" load-tensors-str "\n"))
                (if (string=? load-scalars-str "") "" (string-append load-scalars-str "\n"))
                "    auto lt_bwd_res = ([&]() {\n"
                bwd-code "\n"
                "    })();\n"
                "    return lt_pack_grads(lt_bwd_res);\n  }\n};\n\n"
                (format "static torch::Tensor ~a(~a) {\n" fn-ident outer-params-str)
                (format "  return ~a::apply(~a);\n}\n\n" struct-ident apply-args-str)
                "extern \"C\" LITORCH_EXPORT void litorch_init(litorch::EnvObj* env) {\n"
                (format "  litorch::ffi::register_fn(env, ~a, ~a);\n"
                        (%c-escape-string (symbol->string fname)) fn-ident)
                "}\n"))
             (hash-input (string-append
                           (if gpu-spec
                               (string-append cpp-src "\n/*GPU:" (symbol->string gpu-backend) "*/\n" gpu-src)
                               cpp-src)
                           "\n/*LITORCH_ABI:" (litorch-abi-fingerprint) "*/"))
             (h        (hash-string hash-input))
             (cpp-path (format "~a/lt_ag_~a.cpp" *native-cache-dir* h))
             (so-path  (format "~a/lt_ag_~a~a"   *native-cache-dir* h (%native-shared-ext))))

        (mkdir-p *native-cache-dir*)
        (dict-set! *native-sources* fname cpp-src)
        (when gpu-disp
          (dict-set! *gpu-sources* fname gpu-disp))

        (unless (file-exists? so-path)
          (write-file cpp-path cpp-src)
          (let* ((gpu-compiled (if gpu-spec (%compile-gpu-obj gpu-backend gpu-src) #f))
                 (extra-objs   (if gpu-compiled (list (car gpu-compiled)) '()))
                 (extra-flags  (if gpu-compiled (cadr gpu-compiled) '()))
                 (src-inc (%path-join *litorch-root* "src"))
                 (hdr-inc (%path-join *litorch-root* "include"))
                 (argv (%native-compile-argv src-inc hdr-inc cpp-path so-path needs-omp #t extra-objs extra-flags))
                 (res  (exec-argv argv))
                 (code (car res))
                 (out  (cadr res)))
            (when *native-verbose*
              (println "[define-native-autograd] compiled:" so-path (if gpu-backend (format "(+ ~a GPU kernel)" gpu-backend) "")))
            (unless (= code 0)
              (error (format "define-native-autograd: native compilation failed:\n~a\n--- Generated C++ ---\n~a"
                             out cpp-src)))))

        (torch-load!)
        (ffi-load-extension so-path)
        (let ((mod (try (current-module) (catch _ #f))))
          (when mod
            (module-set! mod fname (eval fname))))
        (when (> (string-length fdoc) 0)
          (set-doc! fname fdoc))
        #t))))

;; ==================== Public User Macros & Helpers ====================

(define-macro (define-native sig . body)
  "Compile a typed Lisp function directly to C++17 native machine code (Lush-style) and hot-load it.
Signature: (define-native (name (arg1 type1) ... -> ret-type) [\"docstring\"] body...)
Types: int64, int32, float64/double, float32/float, bool, void, string, pointer, f32*, f64*, i64*, tensor."
  `(%compile-native-module-impl (list (cons ',sig ',body))))

(define-macro (define-native-autograd sig . clauses)
  "Compile a differentiable custom C++17 `torch::autograd::Function` kernel with zero Scheme callback overhead.
Syntax:
  (define-native-autograd (name (x tensor) [(p float64) ...] -> tensor)
    [\"docstring\"]
    [(save x out ...)]        ; optional: defaults to all tensor inputs; `out` refers to forward output
    (forward  fwd-body...)    ; returns output tensor
    (backward (grad-out)      ; returns gx (for 1 tensor input) or (grads g1 g2 ...)
      bwd-body...))
All scalar parameters are saved automatically and re-bound in `backward`."
  `(%compile-native-autograd-impl ',sig ',clauses))

(define-macro (define-native-module . fn-defs)
  "Compile multiple (possibly mutually recursive) typed Lisp functions into one native C++17 .so module.
Each entry has the form: ((name (arg1 type1) ... -> ret-type) [\"docstring\"] body...)."
  `(%compile-native-module-impl ',fn-defs))

(define-macro (c-source name)
  "Print the generated C++17 source code for a define-native function."
  `(let ((src (dict-ref *native-sources* ',name #f)))
     (if src
         (display src)
         (println (format "No generated C++ source recorded for '~a'." ',name)))))

(define (c-source-string name)
  "Return the generated C++17 source code string for symbol name (or #f)."
  (dict-ref *native-sources* name #f))

(define-macro (gpu-source name)
  "Print the generated GPU kernel source code (CUDA / Metal / SYCL) for a compiled function."
  `(let ((src (dict-ref *gpu-sources* ',name #f)))
     (if src
         (display src)
         (println (format "No generated GPU kernel source recorded for '~a'." ',name)))))

(define (gpu-source-string name)
  "Return the generated GPU kernel source code string for symbol name (or #f)."
  (dict-ref *gpu-sources* name #f))
