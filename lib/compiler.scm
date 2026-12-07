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

(define *native-cache-dir* "build/native_cache")
(define *native-sources* (make-dict))
(define *native-verbose* #f)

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

(define (%compile-native-module-impl fn-defs)
  ;; fn-defs: list of (sig . body-with-optional-doc)
  (let* ((parsed (map (lambda (fd)
                        (let* ((sig-info (%parse-native-sig (car fd)))
                               (db (%extract-doc-and-body (cdr fd))))
                          (list (car sig-info) (cadr sig-info) (caddr sig-info) (car db) (cdr db))))
                      fn-defs))
         (fn-names (map car parsed))
         (needs-torch (any (lambda (p)
                             (or (eq? (caddr p) 'tensor)
                                 (any (lambda (pa) (eq? (cdr pa) 'tensor)) (cadr p))
                                 (%uses-torch? (list-ref p 4))))
                           parsed))
         (header (if needs-torch
                     "#include \"litorch_ffi.hpp\"\n#include <cmath>\n#include <cstdint>\n#include <algorithm>\n\n"
                     "#include \"litorch_ffi_core.hpp\"\n#include <cmath>\n#include <cstdint>\n#include <algorithm>\n\n"))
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
            "\nextern \"C\" void litorch_init(litorch::EnvObj* env) {\n"
            (string-join regs "\n")
            "\n}\n"))
         (h (hash-string cpp-src))
         (cpp-path (format "~a/lt_nat_~a.cpp" *native-cache-dir* h))
         (so-path  (format "~a/lt_nat_~a.so"  *native-cache-dir* h)))

    (mkdir-p *native-cache-dir*)
    ;; Store generated source for (c-source name)
    (for-each (lambda (p)
                (dict-set! *native-sources* (car p) cpp-src))
              parsed)

    ;; Compile with g++ only on cache miss!
    (unless (file-exists? so-path)
      (write-file cpp-path cpp-src)
      (let* ((tp (torch-prefix))
             (xpu-extra (let ((cand (string-append tp "/../../..")))
                          (if (file-exists? (string-append cand "/libsycl.so"))
                              (format " -L~a -Wl,-rpath,~a -Wl,-rpath-link,~a" cand cand cand)
                              "")))
             (torch-flags (if needs-torch
                              (format "-isystem ~a/include -isystem ~a/include/torch/csrc/api/include -L~a/lib -Wl,-rpath,~a/lib~a -ltorch -ltorch_cpu -lc10"
                                      tp tp tp tp xpu-extra)
                              ""))
             (cmd (format "g++ -std=c++17 -O3 -march=native -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI=1 -Isrc -Iinclude ~a ~a -o ~a"
                          cpp-path torch-flags so-path))
             (res (shell-exec cmd))
             (code (car res))
             (out  (cadr res)))
        (when *native-verbose*
          (println "[define-native] compiled:" so-path))
        (unless (= code 0)
          (error (format "define-native: g++ compilation failed:\n~a\n--- Generated C++ ---\n~a"
                         out cpp-src)))))

    ;; Hot-load into running LiTorch interpreter!
    (ffi-load-extension so-path)

    ;; Attach docstrings to compiled native functions
    (for-each (lambda (p)
                (let ((fname (car p))
                      (fdoc  (cadddr p)))
                  (when (> (string-length fdoc) 0)
                    (set-doc! fname fdoc))))
              parsed)
    #t))

;; ==================== Public User Macros & Helpers ====================

(define-macro (define-native sig . body)
  "Compile a typed Lisp function directly to C++17 native machine code (Lush-style) and hot-load it.
Signature: (define-native (name (arg1 type1) ... -> ret-type) [\"docstring\"] body...)
Types: int64, int32, float64/double, float32/float, bool, void, string, pointer, f32*, f64*, i64*, tensor."
  `(%compile-native-module-impl (list (cons ',sig ',body))))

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
