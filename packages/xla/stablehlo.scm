;; ============================================================================
;; packages/xla/stablehlo.scm — StableHLO MLIR + Shardy (`sdy`) Code Emitter
;; ============================================================================
;;
;; Lowers a typed `XlaGraph` (with optional Shardy `sdy.mesh` + input/output/
;; mid-graph `sdy.sharding` annotations) into versioned StableHLO MLIR text
;; executable by any OpenXLA PJRT plugin (CPU, NVIDIA CUDA, Google TPU, ROCm).

(define (%xla-mlir-dtype dt)
  (cond
    ((eq? dt 'float32)  "f32")
    ((eq? dt 'float64)  "f64")
    ((eq? dt 'float16)  "f16")
    ((eq? dt 'bfloat16) "bf16")
    ((eq? dt 'int64)    "i64")
    ((eq? dt 'int32)    "i32")
    ((eq? dt 'int16)    "i16")
    ((eq? dt 'int8)     "i8")
    ((eq? dt 'uint8)    "ui8")
    ((eq? dt 'bool)     "i1")
    (else (error "xla stablehlo: unsupported dtype" dt))))

(define (%xla-mlir-type shape dtype)
  (let ((dt (%xla-mlir-dtype dtype)))
    (if (null? shape)
        (string-append "tensor<" dt ">")
        (string-append "tensor<"
                       (string-join (map number->string shape) "x")
                       "x" dt ">"))))

(define (%xla-mlir-val-name v)
  (string-append "%v" (number->string (%xla-val-id v))))

(define (%xla-mlir-val-type v)
  (%xla-mlir-type (%xla-val-shape v) (%xla-val-dtype v)))

(define (%xla-str-find-char s ch)
  (let ((n (string-length s)))
    (let loop ((i 0))
      (cond ((>= i n) #f)
            ((eq? (string-ref s i) ch) i)
            (else (loop (+ i 1)))))))

(define (%xla-mlir-const-literal val dtype)
  (cond
    ((eq? dtype 'bool) (if val "true" "false"))
    ((memq dtype '(int8 int16 int32 int64 uint8))
     (number->string (inexact->exact (round val))))
    (else
     ;; MLIR float literals REQUIRE a decimal point (e.g. `1.0e-05`, NOT `1e-05`)
     (let ((s (number->string (* 1.0 val))))
       (if (%xla-str-find-char s #\.)
           s
           (let ((ei (or (%xla-str-find-char s #\e) (%xla-str-find-char s #\E))))
             (if ei
                 (string-append (substring s 0 ei) ".0" (substring s ei (string-length s)))
                 (string-append s ".0"))))))))

;; ==================== Shardy (`sdy`) Mesh & Sharding Formatting ====================

(define (xla-mesh axes-alist)
  "Create a Shardy device mesh specification from an alist of `(axis-name size)` pairs.
Example:
  (xla-mesh '((data 2) (model 2)))   ; 4-device 2D mesh"
  (let ((d (make-dict))
        (norm (map (lambda (kv)
                     (let ((nm (if (symbol? (car kv)) (symbol->string (car kv)) (car kv)))
                           (sz (if (pair? (cdr kv)) (cadr kv) (cdr kv))))
                       (cons nm sz)))
                   axes-alist)))
    (dict-set! d 'tag 'xla-mesh)
    (dict-set! d 'axes norm)
    (dict-set! d 'num-devices
               (let loop ((xs norm) (p 1))
                 (if (null? xs) p (loop (cdr xs) (* p (cdar xs))))))
    d))

(define (%xla-mesh->mlir mesh)
  ;; `sdy.mesh @mesh = <["data"=2, "model"=2]>`
  (let ((parts (map (lambda (kv)
                      (string-append "\"" (car kv) "\"=" (number->string (cdr kv))))
                    (dict-ref mesh 'axes))))
    (string-append "  sdy.mesh @mesh = <[" (string-join parts ", ") "]>")))

(define (%xla-dim-sharding->mlir spec)
  ;; `#f` / `'()` / `'_` -> `{}` (replicated); `"x"` or `'x` -> `{"x"}`; `'("x" "y")` -> `{"x", "y"}`
  (cond
    ((or (not spec) (null? spec) (eq? spec '_) (eq? spec 'replicated)) "{}")
    ((symbol? spec) (string-append "{\"" (symbol->string spec) "\"}"))
    ((string? spec) (string-append "{\"" spec "\"}"))
    ((list? spec)
     (string-append "{"
                    (string-join
                      (map (lambda (a)
                             (string-append "\"" (if (symbol? a) (symbol->string a) a) "\""))
                           spec)
                      ", ")
                    "}"))
    (else (error "xla shardy: invalid dim sharding spec" spec))))

(define (%xla-sharding->mlir sharding rank)
  ;; `#sdy.sharding<@mesh, [{"x"}, {}]>`
  (let ((dims (cond
                ((or (not sharding) (eq? sharding 'replicated))
                 (let loop ((i 0) (acc '()))
                   (if (>= i rank) acc (loop (+ i 1) (cons "{}" acc)))))
                ((list? sharding)
                 (unless (= (length sharding) rank)
                   (error "xla shardy: sharding rank mismatch — expected" rank "got" sharding))
                 (map %xla-dim-sharding->mlir sharding))
                (else (error "xla shardy: invalid tensor sharding spec" sharding)))))
    (string-append "#sdy.sharding<@mesh, [" (string-join dims ", ") "]>")))

;; ==================== StableHLO Op Emission ====================

(define (%xla-emit-node-mlir node)
  (let* ((op (dict-ref node 'op))
         (args (dict-ref node 'args))
         (out (dict-ref node 'out))
         (attrs (dict-ref node 'attrs))
         (oname (%xla-mlir-val-name out))
         (otype (%xla-mlir-val-type out))
         (osh (%xla-val-shape out))
         (odt (%xla-val-dtype out)))
    (define (aname i) (%xla-mlir-val-name (list-ref args i)))
    (define (atype i) (%xla-mlir-val-type (list-ref args i)))
    (cond
      ((eq? op 'const)
       (string-append "    " oname " = stablehlo.constant dense<"
                      (%xla-mlir-const-literal (dict-ref attrs 'value) odt)
                      "> : " otype))

      ((eq? op 'convert)
       (string-append "    " oname " = stablehlo.convert " (aname 0)
                      " : (" (atype 0) ") -> " otype))

      ((eq? op 'broadcast)
       (let ((dims (dict-ref attrs 'dims)))
         (string-append "    " oname " = stablehlo.broadcast_in_dim " (aname 0)
                        ", dims = [" (string-join (map number->string dims) ", ") "]"
                        " : (" (atype 0) ") -> " otype)))

      ((eq? op 'reshape)
       (string-append "    " oname " = stablehlo.reshape " (aname 0)
                      " : (" (atype 0) ") -> " otype))

      ((eq? op 'transpose)
       (let ((perm (dict-ref attrs 'perm)))
         (string-append "    " oname " = stablehlo.transpose " (aname 0)
                        ", dims = [" (string-join (map number->string perm) ", ") "]"
                        " : (" (atype 0) ") -> " otype)))

      ((eq? op 'sharding-constraint)
       (let* ((sh-full (%xla-sharding->mlir (dict-ref attrs 'sharding) (length osh)))
              ;; Strip leading `#sdy.sharding` -> `<@mesh, [...]>` for `sdy.sharding_constraint` assembly format
              (sh-inner (substring sh-full (string-length "#sdy.sharding") (string-length sh-full))))
         (string-append "    " oname " = sdy.sharding_constraint " (aname 0)
                        " " sh-inner " : " otype)))

      ((eq? op 'iota)
       (string-append "    " oname " = stablehlo.iota dim = "
                      (number->string (dict-ref attrs 'dim)) " : " otype))

      ((eq? op 'slice)
       (let* ((starts (dict-ref attrs 'starts))
              (limits (dict-ref attrs 'limits))
              (ranges (map (lambda (s e)
                             (string-append (number->string s) ":" (number->string e)))
                           starts limits)))
         (string-append "    " oname " = stablehlo.slice " (aname 0)
                        " [" (string-join ranges ", ") "]"
                        " : (" (atype 0) ") -> " otype)))

      ((eq? op 'pad)
       (let* ((lows (dict-ref attrs 'lows))
              (highs (dict-ref attrs 'highs))
              (ints (map (lambda (_) "0") lows)))
         (string-append "    " oname " = stablehlo.pad " (aname 0) ", " (aname 1)
                        ", low = [" (string-join (map number->string lows) ", ") "]"
                        ", high = [" (string-join (map number->string highs) ", ") "]"
                        ", interior = [" (string-join ints ", ") "]"
                        " : (" (atype 0) ", " (atype 1) ") -> " otype)))

      ;; Standard binary elementwise StableHLO ops
      ((memq op '(add sub mul div pow maximum minimum))
       (let ((hlo-op (cond ((eq? op 'add)     "stablehlo.add")
                           ((eq? op 'sub)     "stablehlo.subtract")
                           ((eq? op 'mul)     "stablehlo.multiply")
                           ((eq? op 'div)     "stablehlo.divide")
                           ((eq? op 'pow)     "stablehlo.power")
                           ((eq? op 'maximum) "stablehlo.maximum")
                           ((eq? op 'minimum) "stablehlo.minimum"))))
         (string-append "    " oname " = " hlo-op " " (aname 0) ", " (aname 1) " : " otype)))

      ;; Standard unary elementwise StableHLO ops
      ((memq op '(neg abs exp log sqrt rsqrt sin cos tanh sigmoid))
       (let ((hlo-op (cond ((eq? op 'neg)     "stablehlo.negate")
                           ((eq? op 'abs)     "stablehlo.abs")
                           ((eq? op 'exp)     "stablehlo.exponential")
                           ((eq? op 'log)     "stablehlo.log")
                           ((eq? op 'sqrt)    "stablehlo.sqrt")
                           ((eq? op 'rsqrt)   "stablehlo.rsqrt")
                           ((eq? op 'sin)     "stablehlo.sine")
                           ((eq? op 'cos)     "stablehlo.cosine")
                           ((eq? op 'tanh)    "stablehlo.tanh")
                           ((eq? op 'sigmoid) "stablehlo.logistic"))))
         (string-append "    " oname " = " hlo-op " " (aname 0) " : " otype)))

      ((eq? op 'compare)
       (let* ((dir (symbol->string (dict-ref attrs 'direction)))
              (a-dt (%xla-val-dtype (car args)))
              (cmp-ty (if (memq a-dt '(float32 float64 float16 bfloat16)) "FLOAT" "SIGNED")))
         (string-append "    " oname " = stablehlo.compare " dir ", " (aname 0) ", " (aname 1)
                        ", " cmp-ty " : (" (atype 0) ", " (atype 1) ") -> " otype)))

      ((eq? op 'select)
       (string-append "    " oname " = stablehlo.select "
                      (aname 0) ", " (aname 1) ", " (aname 2)
                      " : " (atype 0) ", " otype))

      ((eq? op 'dot-general)
       (let* ((lb (dict-ref attrs 'lhs-batch))
              (rb (dict-ref attrs 'rhs-batch))
              (lc (dict-ref attrs 'lhs-contract))
              (rc (dict-ref attrs 'rhs-contract))
              (batch-part (if (null? lb)
                              ""
                              (string-append "batching_dims = [" (string-join (map number->string lb) ", ")
                                             "] x [" (string-join (map number->string rb) ", ") "], "))))
         (string-append "    " oname " = stablehlo.dot_general " (aname 0) ", " (aname 1) ", "
                        batch-part
                        "contracting_dims = [" (string-join (map number->string lc) ", ")
                        "] x [" (string-join (map number->string rc) ", ") "]"
                        " : (" (atype 0) ", " (atype 1) ") -> " otype)))

      ((or (eq? op 'reduce-sum) (eq? op 'reduce-max))
       (let* ((axes (dict-ref attrs 'axes))
              (init-name (string-append oname "_init"))
              (scalar-ty (%xla-mlir-type '() odt))
              (init-lit (if (eq? op 'reduce-sum)
                            (%xla-mlir-const-literal 0 odt)
                            (if (memq odt '(float32 float64 float16 bfloat16))
                                "0xFF800000"  ; -inf for f32 (handled below cleanly)
                                "-2147483648")))
              ;; Portable -inf constant for float max-reduction: use -3.4028235e+38 for f32/f64/bf16/f16
              (init-val (if (eq? op 'reduce-sum)
                            (%xla-mlir-const-literal 0 odt)
                            (cond ((eq? odt 'float64) "-1.7976931348623157e+308")
                                  ((eq? odt 'float16) "-65504.0")
                                  ((memq odt '(float32 bfloat16)) "-3.4028235e+38")
                                  (else "-2147483648"))))
              (comb-op (if (eq? op 'reduce-sum) "stablehlo.add" "stablehlo.maximum")))
         (string-join
           (list
             (string-append "    " init-name " = stablehlo.constant dense<" init-val "> : " scalar-ty)
             (string-append "    " oname " = stablehlo.reduce(" (aname 0) " init: " init-name
                            ") applies " comb-op " across dimensions = ["
                            (string-join (map number->string axes) ", ")
                            "] : (" (atype 0) ", " scalar-ty ") -> " otype))
           "\n")))

      (else
       (error "xla stablehlo: unsupported IR op" op)))))

(define (%xla-mlir-ident s)
  (let* ((str (if (symbol? s) (symbol->string s) s))
         (n (string-length str)))
    (let loop ((i 0) (acc '()))
      (if (>= i n)
          (string-join (reverse acc) "")
          (let ((c (string-ref str i)))
            (cond ((eq? c #\-) (loop (+ i 1) (cons "_" acc)))
                  ((eq? c #\?) (loop (+ i 1) (cons "_p" acc)))
                  ((eq? c #\!) (loop (+ i 1) (cons "_b" acc)))
                  (else (loop (+ i 1) (cons (substring str i (+ i 1)) acc)))))))))

(define (xla-graph->stablehlo g mod-name . opts)
  "Emit StableHLO MLIR text for `XlaGraph` `g`, optionally with Shardy `'mesh`, `'in-shardings`, `'out-shardings`."
  (let* ((opt-d (make-dict))
         (mod-id (%xla-mlir-ident mod-name)))
    (let loop ((xs opts))
      (when (pair? xs)
        (dict-set! opt-d (car xs) (cadr xs))
        (loop (cddr xs))))
    (let* ((mesh (dict-ref opt-d 'mesh #f))
           (in-shs (dict-ref opt-d 'in-shardings #f))
           (out-shs (dict-ref opt-d 'out-shardings #f))
           (inputs (dict-ref g 'inputs))
           (outputs (dict-ref g 'outputs))
           (nodes (%xla-graph-nodes g))
           (arg-strs
             (let loop ((i 0) (vs inputs) (acc '()))
               (if (null? vs)
                   (reverse acc)
                   (let* ((v (car vs))
                          (base (string-append (%xla-mlir-val-name v) ": " (%xla-mlir-val-type v)))
                          (sh (and mesh in-shs (list-ref in-shs i)))
                          (s (if sh
                                 (string-append base " {sdy.sharding = "
                                                (%xla-sharding->mlir sh (length (%xla-val-shape v))) "}")
                                 base)))
                     (loop (+ i 1) (cdr vs) (cons s acc))))))
           (ret-strs
             (let loop ((i 0) (vs outputs) (acc '()))
               (if (null? vs)
                   (reverse acc)
                   (let* ((v (car vs))
                          (base (%xla-mlir-val-type v))
                          (sh (and mesh out-shs (list-ref out-shs i)))
                          (s (if sh
                                 (string-append base " {sdy.sharding = "
                                                (%xla-sharding->mlir sh (length (%xla-val-shape v))) "}")
                                 base)))
                     (loop (+ i 1) (cdr vs) (cons s acc))))))
           (ret-sig (string-append "(" (string-join ret-strs ", ") ")"))
           (body-lines (map %xla-emit-node-mlir nodes))
           (ret-line (string-append "    return "
                                    (string-join (map %xla-mlir-val-name outputs) ", ")
                                    " : "
                                    (string-join (map %xla-mlir-val-type outputs) ", "))))
      (string-join
        (append
          (list (string-append "module @" mod-id " {"))
          (if mesh (list (%xla-mesh->mlir mesh)) '())
          (list (string-append "  func.func @main(" (string-join arg-strs ", ") ") -> " ret-sig " {"))
          body-lines
          (list ret-line
                "  }"
                "}"
                ""))
        "\n"))))
