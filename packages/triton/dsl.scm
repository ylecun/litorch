;; ============================================================================
;; packages/triton/dsl.scm — Homoiconic S-Expression -> @triton.jit Python DSL
;; ============================================================================
;;
;; Transpiles clean Lisp S-expression GPU kernels into `@triton.jit` Python
;; source code, which is AOT-compiled once on cache miss into SPIR-V (Intel Arc
;; XPU) or CUBIN/PTX (NVIDIA CUDA) and launched natively with zero Python.

(define (%triton-ident name)
  ;; Convert Lisp symbol or string (e.g. `x-ptr`, `row-stride`) into a valid Python identifier.
  (let* ((s (if (symbol? name) (symbol->string name) name))
         (n (string-length s)))
    (let loop ((i 0) (acc '()))
      (if (>= i n)
          (string-join (reverse acc) "")
          (let ((c (string-ref s i)))
            (cond
              ((eq? c #\-) (loop (+ i 1) (cons "_" acc)))
              ((eq? c #\%) (loop (+ i 1) (cons "_" acc)))
              ((eq? c #\*) (loop (+ i 1) (cons "_" acc)))
              ((eq? c #\?) (loop (+ i 1) (cons "_p" acc)))
              ((eq? c #\!) (loop (+ i 1) (cons "_bang" acc)))
              (else        (loop (+ i 1) (cons (substring s i (+ i 1)) acc)))))))))

(define (%triton-indent depth)
  (let loop ((i 0) (acc '()))
    (if (>= i depth)
        (string-join acc "")
        (loop (+ i 1) (cons "    " acc)))))

(define (%triton-quote-sym? x)
  (and (pair? x) (eq? (car x) 'quote) (pair? (cdr x)) (null? (cddr x)) (symbol? (cadr x))))

(define (%triton-string-starts-with? s prefix)
  (let ((sn (string-length s))
        (pn (string-length prefix)))
    (and (>= sn pn) (string=? (substring s 0 pn) prefix))))

(define %triton-dtype-map
  '((tl-float32 . "tl.float32") (tl-fp32 . "tl.float32")
    (tl-float16 . "tl.float16") (tl-fp16 . "tl.float16")
    (tl-bfloat16 . "tl.bfloat16") (tl-bf16 . "tl.bfloat16")
    (tl-float8e4nv . "tl.float8e4nv") (tl-fp8e4nv . "tl.float8e4nv")
    (tl-float8e5 . "tl.float8e5") (tl-fp8e5 . "tl.float8e5")
    (tl-float64 . "tl.float64") (tl-fp64 . "tl.float64")
    (tl-int64 . "tl.int64") (tl-i64 . "tl.int64")
    (tl-int32 . "tl.int32") (tl-i32 . "tl.int32")
    (tl-int16 . "tl.int16") (tl-i16 . "tl.int16")
    (tl-int8 . "tl.int8") (tl-i8 . "tl.int8")
    (tl-uint8 . "tl.uint8") (tl-u8 . "tl.uint8")
    (tl-int1 . "tl.int1") (tl-i1 . "tl.int1") (tl-bool . "tl.int1")))

(define (%triton-emit-call-args args)
  ;; Convert mixed positional and `'kw val` arguments into Python call argument strings.
  (let loop ((xs args) (acc '()))
    (cond
      ((null? xs)
       (string-join (reverse acc) ", "))
      ((and (%triton-quote-sym? (car xs)) (pair? (cdr xs)))
       (let ((kw (%triton-ident (cadr (car xs))))
             (val (%triton-emit-expr (cadr xs))))
         (loop (cddr xs) (cons (string-append kw "=" val) acc))))
      (else
       (loop (cdr xs) (cons (%triton-emit-expr (car xs)) acc))))))

(define (%triton-emit-binop-chain op args)
  (cond
    ((null? args)
     (error "triton DSL: operator requires at least 1 argument" op))
    ((null? (cdr args))
     (if (string=? op "-")
         (string-append "(-" (%triton-emit-expr (car args)) ")")
         (%triton-emit-expr (car args))))
    (else
     (string-append "("
                    (string-join (map %triton-emit-expr args) (string-append " " op " "))
                    ")"))))

(define (%triton-emit-slice-idx idx)
  (cond
    ((and (%triton-quote-sym? idx) (eq? (cadr idx) 'all)) ":")
    ((and (%triton-quote-sym? idx) (eq? (cadr idx) 'newaxis)) "None")
    ((eq? idx 'all) ":")
    ((eq? idx 'newaxis) "None")
    ((eq? idx 'None) "None")
    (else (%triton-emit-expr idx))))

(define (%triton-emit-expr e)
  (cond
    ((boolean? e) (if e "True" "False"))
    ((number? e)
     (let ((s (number->string e)))
       (cond ((or (string=? s "inf") (string=? s "+inf") (string=? s "+inf.0")) "float('inf')")
             ((or (string=? s "-inf") (string=? s "-inf.0")) "(-float('inf'))")
             ((or (string=? s "nan") (string=? s "+nan.0") (string=? s "-nan.0")) "float('nan')")
             (else s))))
    ((string? e)  (string-append "\"" e "\""))
    ((symbol? e)
     (let ((dt (assq e %triton-dtype-map)))
       (cond
         (dt (cdr dt))
         ((eq? e '+inf) "float('inf')")
         ((eq? e '-inf) "(-float('inf'))")
         ((eq? e 'nan)  "float('nan')")
         ((eq? e 'None) "None")
         ((%triton-string-starts-with? (symbol->string e) "tl-")
          (let ((tail (substring (symbol->string e) 3 (string-length (symbol->string e)))))
            (string-append "tl." (%triton-ident tail))))
         (else (%triton-ident e)))))
    ((not (pair? e))
     (error "triton DSL: unsupported literal expression" e))
    (else
     (let ((head (car e))
           (args (cdr e)))
       (cond
         ;; Quoted symbol literal (e.g. 'float32, 'zero)
         ((eq? head 'quote)
          (if (and (pair? args) (symbol? (car args)))
              (let ((dt (assq (car args) %triton-dtype-map)))
                (if dt (cdr dt) (string-append "\"" (symbol->string (car args)) "\"")))
              (error "triton DSL: unsupported quote form" e)))

         ;; Arithmetic & bitwise binary/n-ary ops
         ((eq? head '+)  (%triton-emit-binop-chain "+" args))
         ((eq? head '-)  (%triton-emit-binop-chain "-" args))
         ((eq? head '*)  (%triton-emit-binop-chain "*" args))
         ((eq? head '/)  (%triton-emit-binop-chain "/" args))
         ((or (eq? head '//) (eq? head 'quotient)) (%triton-emit-binop-chain "//" args))
         ((or (eq? head '%) (eq? head 'modulo))    (%triton-emit-binop-chain "%" args))
         ((or (eq? head '**) (eq? head 'expt) (eq? head 'pow))
          (%triton-emit-binop-chain "**" args))

         ;; Comparisons
         ((eq? head '<)  (%triton-emit-binop-chain "<" args))
         ((eq? head '<=) (%triton-emit-binop-chain "<=" args))
         ((eq? head '>)  (%triton-emit-binop-chain ">" args))
         ((eq? head '>=) (%triton-emit-binop-chain ">=" args))
         ((or (eq? head '=) (eq? head '==)) (%triton-emit-binop-chain "==" args))
         ((eq? head '!=) (%triton-emit-binop-chain "!=" args))

         ;; Bitwise / mask boolean ops (Triton masks use & | ^ ~)
         ((or (eq? head '&) (eq? head 'and) (eq? head 'bit-and)) (%triton-emit-binop-chain "&" args))
         ((or (eq? head '\|) (eq? head 'or) (eq? head 'bit-or)) (%triton-emit-binop-chain "|" args))
         ((or (eq? head '^) (eq? head 'bit-xor)) (%triton-emit-binop-chain "^" args))
         ((eq? head '<<) (%triton-emit-binop-chain "<<" args))
         ((eq? head '>>) (%triton-emit-binop-chain ">>" args))
         ((or (eq? head '~) (eq? head 'not) (eq? head 'bit-not))
          (string-append "(~" (%triton-emit-expr (car args)) ")"))

         ;; Portable math helpers for Triton (work identically on XPU SPIR-V and CUDA)
         ((or (eq? head 'tl-tanh) (eq? head 'tanh))
          (let ((x (%triton-emit-expr (car args))))
            (string-append "_lt_tanh(" x ")")))
         ((or (eq? head 'tl-softplus) (eq? head 'softplus))
          (let ((x (%triton-emit-expr (car args))))
            (string-append "_lt_softplus(" x ")")))
         ((or (eq? head 'tl-silu) (eq? head 'silu))
          (let ((x (%triton-emit-expr (car args))))
            (string-append "(" x " * tl.sigmoid(" x "))")))
         ((or (eq? head 'tl-gelu) (eq? head 'gelu))
          (let ((x (%triton-emit-expr (car args))))
            (string-append "_lt_gelu(" x ")")))
         ((or (eq? head 'tl-relu) (eq? head 'relu))
          (string-append "tl.maximum(" (%triton-emit-expr (car args)) ", 0.0)"))

         ;; Type cast shorthand: (tl-cast x tl-float32 ['bitcast #t]) -> (x).to(tl.float32, ...)
         ((eq? head 'tl-cast)
          (string-append "(" (%triton-emit-expr (car args)) ").to("
                         (%triton-emit-call-args (cdr args)) ")"))

         ;; Tensor indexing / slicing: (slice a 'all 'newaxis) -> (a)[:, None]
         ((eq? head 'slice)
          (string-append "(" (%triton-emit-expr (car args)) ")["
                         (string-join (map %triton-emit-slice-idx (cdr args)) ", ")
                         "]"))

         ;; Attribute access: (attr obj field) -> (obj).field
         ((eq? head 'attr)
          (string-append "(" (%triton-emit-expr (car args)) ")." (%triton-ident (cadr args))))

         ;; Conditional expression: (if c a b) -> (a if c else b)
         ((eq? head 'if)
          (string-append "(" (%triton-emit-expr (cadr args))
                         " if " (%triton-emit-expr (car args))
                         " else " (%triton-emit-expr (caddr args)) ")"))

         ;; Tuple / shape literal: (tuple a b ...) -> (a, b, ...)
         ((or (eq? head 'tuple) (eq? head 'shape))
          (if (= (length args) 1)
              (string-append "(" (%triton-emit-expr (car args)) ",)")
              (string-append "(" (string-join (map %triton-emit-expr args) ", ") ")")))

         ;; Generic `tl-*` call: `(tl-load ptr 'mask m 'other 0.0)` -> `tl.load(ptr, mask=m, other=0.0)`
         ((and (symbol? head) (%triton-string-starts-with? (symbol->string head) "tl-"))
          (let ((fn (string-append "tl."
                                   (%triton-ident (substring (symbol->string head) 3
                                                             (string-length (symbol->string head)))))))
            (string-append fn "(" (%triton-emit-call-args args) ")")))

         ;; Generic helper function call
         ((symbol? head)
          (string-append (%triton-ident head) "(" (%triton-emit-call-args args) ")"))

         (else
          (error "triton DSL: unsupported expression head" head)))))))

(define (%triton-emit-stmt s depth)
  (let ((ind (%triton-indent depth)))
    (cond
      ((not (pair? s))
       (list (string-append ind (%triton-emit-expr s))))

      ;; (begin s1 s2 ...)
      ((eq? (car s) 'begin)
       (%triton-emit-stmts (cdr s) depth))

      ;; (let ((v1 e1) ...) body...) and (let* ((v1 e1) ...) body...)
      ((or (eq? (car s) 'let) (eq? (car s) 'let*))
       (let ((bindings (cadr s))
             (body (cddr s)))
         (append
           (map (lambda (b)
                  (string-append ind (%triton-ident (car b)) " = "
                                 (%triton-emit-expr (cadr b))))
                bindings)
           (%triton-emit-stmts body depth))))

      ;; (define var expr) / (set! var expr)
      ((or (eq? (car s) 'define) (eq? (car s) 'set!))
       (list (string-append ind (%triton-ident (cadr s)) " = "
                            (%triton-emit-expr (caddr s)))))

      ;; (when cond body...)
      ((eq? (car s) 'when)
       (cons (string-append ind "if " (%triton-emit-expr (cadr s)) ":")
             (%triton-emit-stmts (cddr s) (+ depth 1))))

      ;; (unless cond body...)
      ((eq? (car s) 'unless)
       (cons (string-append ind "if not (" (%triton-emit-expr (cadr s)) "):")
             (%triton-emit-stmts (cddr s) (+ depth 1))))

      ;; (if cond then-branch [else-branch])
      ((eq? (car s) 'if)
       (let ((cond-s (%triton-emit-expr (cadr s)))
             (then-s (%triton-emit-stmt (caddr s) (+ depth 1))))
         (if (pair? (cdddr s))
             (append (cons (string-append ind "if " cond-s ":") then-s)
                     (cons (string-append ind "else:")
                           (%triton-emit-stmt (cadddr s) (+ depth 1))))
             (cons (string-append ind "if " cond-s ":") then-s))))

      ;; (for (var start end [step]) body...)
      ((eq? (car s) 'for)
       (let* ((spec (cadr s))
              (var (%triton-ident (car spec)))
              (range-args (string-join (map %triton-emit-expr (cdr spec)) ", "))
              (body (cddr s)))
         (cons (string-append ind "for " var " in range(" range-args "):")
               (%triton-emit-stmts body (+ depth 1)))))

      ;; (while cond body...)
      ((eq? (car s) 'while)
       (cons (string-append ind "while " (%triton-emit-expr (cadr s)) ":")
             (%triton-emit-stmts (cddr s) (+ depth 1))))

      ;; Expression statement (e.g. tl-store, tl-atomic-add, tl-debug-barrier)
      (else
       (list (string-append ind (%triton-emit-expr s)))))))

(define (%triton-emit-stmts stmts depth)
  (if (null? stmts)
      (list (string-append (%triton-indent depth) "pass"))
      (let loop ((xs stmts) (acc '()))
        (if (null? xs)
            acc
            (loop (cdr xs) (append acc (%triton-emit-stmt (car xs) depth)))))))

(define %triton-portable-helpers-py
  (string-join
    (list
      "@triton.jit"
      "def _lt_tanh(x):"
      "    e = tl.exp(-2.0 * tl.abs(x))"
      "    t = (1.0 - e) / (1.0 + e)"
      "    return tl.where(x >= 0.0, t, -t)"
      ""
      "@triton.jit"
      "def _lt_softplus(x):"
      "    return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))"
      ""
      "@triton.jit"
      "def _lt_gelu(x):"
      "    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865475))"
      "")
    "\n"))

(define (triton-parse-param-specs params)
  ;; Parse parameter specs into `(list runtime-specs constexpr-specs)`:
  ;;   x-ptr                  -> runtime `(x-ptr . auto)`
  ;;   (x-ptr *fp32)          -> runtime `(x-ptr . "*fp32")`
  ;;   (n i32)                -> runtime `(n . "i32")`
  ;;   (BLOCK constexpr 256)  -> constexpr `(BLOCK . 256)`
  ;;   (BLOCK constexpr)      -> constexpr `(BLOCK . #f)`
  (let loop ((xs params) (rt '()) (ce '()))
    (if (null? xs)
        (list (reverse rt) (reverse ce))
        (let ((p (car xs)))
          (cond
            ((symbol? p)
             (loop (cdr xs) (cons (cons p 'auto) rt) ce))
            ((and (pair? p) (pair? (cdr p)) (eq? (cadr p) 'constexpr))
             (let ((defval (if (pair? (cddr p)) (caddr p) #f)))
               (loop (cdr xs) rt (cons (cons (car p) defval) ce))))
            ((and (pair? p) (pair? (cdr p)))
             (let* ((ty (cadr p))
                    (ty-str (cond
                              ((or (eq? ty 'auto) (eq? ty '*auto) (eq? ty 'ptr)) 'auto)
                              ((symbol? ty) (symbol->string ty))
                              ((string? ty) ty)
                              (else (error "triton: invalid parameter type" ty)))))
               (loop (cdr xs) (cons (cons (car p) ty-str) rt) ce)))
            (else
             (error "triton: invalid parameter spec" p)))))))

(define (triton-dsl->python kernel-name params body-forms)
  "Transpile a homoiconic S-expression Triton kernel into `@triton.jit` Python source."
  (let* ((parsed (triton-parse-param-specs params))
         (rt-specs (car parsed))
         (ce-specs (cadr parsed))
         (py-name (%triton-ident kernel-name))
         (py-params
           (append
             (map (lambda (p) (%triton-ident (car p))) rt-specs)
             (map (lambda (p) (string-append (%triton-ident (car p)) ": tl.constexpr")) ce-specs)))
         (body-lines (%triton-emit-stmts body-forms 1))
         (body-str (string-join body-lines "\n"))
         (needs-helpers (or (not (equal? body-str (string-append "" body-str))) #t)))
    (string-join
      (list
        "import triton"
        "import triton.language as tl"
        ""
        %triton-portable-helpers-py
        "@triton.jit"
        (string-append "def " py-name "(" (string-join py-params ", ") "):")
        body-str
        "")
      "\n")))
