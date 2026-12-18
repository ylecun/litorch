;; ============================================================================
;; lib/litorch2torch.scm — LiTorch (Scheme) -> PyTorch (Python) Translator
;; ============================================================================
;;
;; Translates LiTorch code (including `define-class` Module subclasses, `nnlib`
;; layers, `nn-*` functional ops, `tensor-*` ops, PyTorch-style `[a:b, :]`
;; slicing, dot-notation `obj.method`, `no-grad`, `for`/`for*`/`while`, named
;; `let` loops, optimizers, and training loops) into clean, standalone PyTorch
;; Python 3 code!
;;
;; Usage (in LiTorch):
;;   (import "litorch2torch")
;;   (litorch->torch "(define x (tensor-randn '(2 3))) (println (nn-relu x))")
;;   (litorch-file->torch "model.scm" "model.py")
;;
;; Usage (CLI):
;;   ./scripts/litorch2torch model.scm -o model.py

;; ==================== 1. String & Identifier Helpers ====================

(define %lt2py-keywords
  '("and" "as" "assert" "async" "await" "break" "class" "continue" "def" "del"
    "elif" "else" "except" "False" "finally" "for" "from" "global" "if"
    "import" "in" "is" "lambda" "None" "nonlocal" "not" "or" "pass" "raise"
    "return" "True" "try" "while" "with" "yield"))

(define (%lt2py-str-contains-char? s ch)
  (let ((n (string-length s)))
    (let loop ((i 0))
      (cond ((>= i n) #f)
            ((eq? (string-ref s i) ch) #t)
            (else (loop (+ i 1)))))))

(define (%lt2py-str-contains? hay needle)
  (let ((hn (string-length hay)) (nn (string-length needle)))
    (cond
      ((= nn 0) #t)
      ((> nn hn) #f)
      (else
       (let loop ((i 0))
         (cond ((> (+ i nn) hn) #f)
               ((string=? (substring hay i (+ i nn)) needle) #t)
               (else (loop (+ i 1)))))))))

(define string-contains? %lt2py-str-contains?)

(define (%lt2py-str-split-dot s)
  (let ((n (string-length s)))
    (let loop ((i 0) (start 0) (acc '()))
      (cond
        ((>= i n) (reverse (cons (substring s start n) acc)))
        ((eq? (string-ref s i) #\.)
         (loop (+ i 1) (+ i 1) (cons (substring s start i) acc)))
        (else (loop (+ i 1) start acc))))))

(define (%lt2py-ident sym-or-str)
  "Convert a LiTorch identifier into a valid Python snake_case identifier."
  (let* ((raw (if (symbol? sym-or-str) (symbol->string sym-or-str) sym-or-str))
         (n   (string-length raw))
         (out ""))
    (for* (i 0 n)
      (let ((c (string-ref raw i)))
        (cond
          ((eq? c #\-) (setq out (string-append out "_")))
          ((eq? c #\?) (setq out (string-append out "_p")))
          ((eq? c #\!) (setq out out))
          ((eq? c #\%) (setq out (string-append out "_")))
          ((eq? c #\>) (setq out (string-append out "_to_")))
          ((eq? c #\/) (setq out (string-append out "_")))
          ((eq? c #\*) (setq out (string-append out "_s_")))
          (else        (setq out (string-append out (substring raw i (+ i 1))))))))
    (when (and (> (string-length out) 0)
               (%lt2py-str-contains? "0123456789" (substring out 0 1)))
      (setq out (string-append "_" out)))
    (when (member out %lt2py-keywords)
      (setq out (string-append out "_")))
    out))

(define (%lt2py-escape-str s)
  (let ((n (string-length s)) (out "\""))
    (for* (i 0 n)
      (let ((c (string-ref s i)))
        (cond
          ((eq? c #\\)      (setq out (string-append out "\\\\")))
          ((eq? c #\")      (setq out (string-append out "\\\"")))
          ((eq? c #\newline)(setq out (string-append out "\\n")))
          ((eq? c #\tab)    (setq out (string-append out "\\t")))
          ((eq? c #\return) (setq out (string-append out "\\r")))
          (else             (setq out (string-append out (substring s i (+ i 1))))))))
    (string-append out "\"")))

(define (%lt2py-indent lines n)
  (let ((pad (let loop ((k 0) (s "")) (if (>= k n) s (loop (+ k 1) (string-append s " "))))))
    (map (lambda (l) (if (= (string-length l) 0) "" (string-append pad l))) lines)))

;; ==================== 2. Static Mapping Tables ====================

(define %lt2py-dtypes
  '((float32 . "torch.float32") (float . "torch.float32")
    (float64 . "torch.float64") (double . "torch.float64")
    (float16 . "torch.float16") (half . "torch.float16")
    (bfloat16 . "torch.bfloat16")
    (int64 . "torch.int64") (long . "torch.int64")
    (int32 . "torch.int32") (int . "torch.int32")
    (int16 . "torch.int16") (int8 . "torch.int8") (uint8 . "torch.uint8")
    (bool . "torch.bool")
    (complex64 . "torch.complex64") (complex128 . "torch.complex128")))

(define %lt2py-nn-classes
  '((Linear . "nn.Linear") (Conv1d . "nn.Conv1d") (Conv2d . "nn.Conv2d") (Conv2D . "nn.Conv2d")
    (Conv3d . "nn.Conv3d") (Conv3D . "nn.Conv3d") (ConvTranspose2d . "nn.ConvTranspose2d")
    (Embedding . "nn.Embedding") (Dropout . "nn.Dropout")
    (ReLU . "nn.ReLU") (LeakyReLU . "nn.LeakyReLU") (GELU . "nn.GELU")
    (SiLU . "nn.SiLU") (ELU . "nn.ELU") (Tanh . "nn.Tanh") (Sigmoid . "nn.Sigmoid")
    (Softmax . "nn.Softmax") (LogSoftmax . "nn.LogSoftmax") (Softplus . "nn.Softplus")
    (MaxPool1d . "nn.MaxPool1d") (AvgPool1d . "nn.AvgPool1d")
    (MaxPool2d . "nn.MaxPool2d") (AvgPool2d . "nn.AvgPool2d")
    (AdaptiveAvgPool2d . "nn.AdaptiveAvgPool2d")
    (MaxPool3d . "nn.MaxPool3d") (AvgPool3d . "nn.AvgPool3d")
    (LayerNorm . "nn.LayerNorm") (BatchNorm1d . "nn.BatchNorm1d")
    (BatchNorm2d . "nn.BatchNorm2d") (GroupNorm . "nn.GroupNorm")
    (Sequential . "nn.Sequential") (ModuleList . "nn.ModuleList")
    (Identity . "nn.Identity") (Flatten . "nn.Flatten")
    (MSELoss . "nn.MSELoss") (CrossEntropyLoss . "nn.CrossEntropyLoss")
    (L1Loss . "nn.L1Loss") (SmoothL1Loss . "nn.SmoothL1Loss")
    (NLLLoss . "nn.NLLLoss") (BCELoss . "nn.BCELoss")
    (BCEWithLogitsLoss . "nn.BCEWithLogitsLoss") (KLDivLoss . "nn.KLDivLoss")))

(define %lt2py-unary-math
  '((sin . "torch.sin") (cos . "torch.cos") (tan . "torch.tan")
    (asin . "torch.asin") (acos . "torch.acos") (atan . "torch.atan")
    (sinh . "torch.sinh") (cosh . "torch.cosh") (tanh . "torch.tanh")
    (exp . "torch.exp") (log . "torch.log") (log2 . "torch.log2") (log10 . "torch.log10")
    (sqrt . "torch.sqrt") (rsqrt . "torch.rsqrt") (abs . "abs")
    (floor . "math.floor") (ceil . "math.ceil") (round . "round")))

;; ==================== 3. Translator Class ====================

(define-class LiTorchToPyTorch ()
  "AST translator converting LiTorch Scheme forms into standalone PyTorch Python 3 code."
  (fields
    (tmp-id 0)
    (uses-torch? #f)
    (uses-nn? #f)
    (uses-F? #f)
    (uses-math? #f)
    (uses-fmt-helper? #f)
    (uses-safe-math? #f)
    (cur-class #f)
    (cur-class-is-module? #f)
    (cur-fields '())
    (mod-aliases '())   ; alist of (alias-str . module-name)
    (named-loop #f)     ; #f or (list loop-sym (var1 var2 ...))
    (warnings '()))

  (method (%fresh prefix)
    (setq tmp-id (+ tmp-id 1))
    (format "~a~a" prefix tmp-id))

  (method (%warn msg)
    (setq warnings (append warnings (list msg))))

  (method (%is-quoted-sym? expr)
    (and (pair? expr) (eq? (car expr) 'quote) (pair? (cdr expr)) (symbol? (cadr expr))))

  (method (%quoted-sym expr)
    (cadr expr))

  (method (%is-field? sym)
    (and cur-class (memq sym cur-fields)))

  (method (%ref-sym sym)
    (cond
      ((eq? sym 'self) "self")
      ((and cur-class-is-module? (eq? sym 'training?)) "self.training")
      ((self '%is-field? sym) (string-append "self." (%lt2py-ident sym)))
      (else
       (let ((s (symbol->string sym)))
         (if (%lt2py-str-contains-char? s #\.)
             (let* ((parts (%lt2py-str-split-dot s))
                    (head  (car parts))
                    (tail  (cdr parts)))
               (if (string=? head "self")
                   (string-append "self." (string-join (map %lt2py-ident tail) "."))
                   (string-join (map %lt2py-ident parts) ".")))
             (%lt2py-ident sym))))))

  ;; ---- Main Entrypoint ----

  (method (translate-forms forms)
    (let ((top-lines '()))
      (for-each
        (lambda (form)
          (let ((ls (self '%emit-stmt form #f)))
            (when (not (null? ls))
              (setq top-lines (append top-lines ls (list ""))))))
        forms)
      (let ((hdr (list "# Translated from LiTorch to PyTorch (Python) by lib/litorch2torch.scm")))
        (when uses-math?  (setq hdr (append hdr (list "import math"))))
        (when uses-torch? (setq hdr (append hdr (list "import torch"))))
        (when uses-nn?    (setq hdr (append hdr (list "import torch.nn as nn"))))
        (when uses-F?     (setq hdr (append hdr (list "import torch.nn.functional as F"))))
        (when uses-safe-math?
          (setq hdr (append hdr
            (list ""
                  "def _lt_math(fn_t, fn_m, x):"
                  "    return fn_t(x) if isinstance(x, torch.Tensor) else fn_m(x)"))))
        (when uses-fmt-helper?
          (setq hdr (append hdr
            (list ""
                  "def _lt_format(fmt, *args):"
                  "    out, i, ai, n = [], 0, 0, len(fmt)"
                  "    while i < n:"
                  "        if fmt[i] == '~' and i + 1 < n:"
                  "            c = fmt[i + 1]"
                  "            if c == '~': out.append('~')"
                  "            elif c in ('a', 's') and ai < len(args): out.append(str(args[ai])); ai += 1"
                  "            else: out.append(fmt[i:i+2])"
                  "            i += 2"
                  "        else:"
                  "            out.append(fmt[i]); i += 1"
                  "    return ''.join(out)"))))
        (when (not (null? warnings))
          (setq hdr (append hdr (list "# Translator notes:")
                            (map (lambda (w) (string-append "#   - " w)) warnings))))
        (string-append (string-join (append hdr (list "") top-lines) "\n") "\n"))))

  (method (translate-string src)
    (self 'translate-forms (read-all-string src)))

  ;; ---- Statement Emitter (returns list of Python lines) ----
  ;; `ret?` = #t means emit `return <expr>` for the final value!

  (method (%emit-stmt form ret?)
    (cond
      ((not (pair? form))
       (let* ((r (self '%emit-expr form))
              (pre (car r)) (ex (cdr r)))
         (if ret?
             (append pre (list (string-append "return " ex)))
             (append pre (list ex)))))

      (else
       (let ((head (car form)) (rest (cdr form)))
         (cond
           ;; Imports / loads
           ((memq head '(import load from-import))
            (when (and (pair? rest) (string? (car rest)))
              (let ((m (car rest)))
                (when (or (string-contains? m "nnlib") (string-contains? m "py_compat"))
                  (setq uses-torch? #t uses-nn? #t uses-F? #t))
                ;; Record `(import "nnlib" as 'nn)` alias
                (when (and (>= (length rest) 3) (eq? (cadr rest) 'as))
                  (let ((al (if (self '%is-quoted-sym? (caddr rest))
                                (symbol->string (self '%quoted-sym (caddr rest)))
                                (symbol->string (caddr rest)))))
                    (setq mod-aliases (cons (cons al m) mod-aliases))))))
            '())

           ;; Class definition: (define-class Name (Super...) ...)
           ((eq? head 'define-class)
            (self '%emit-class form))

           ;; Function or variable definition
           ((eq? head 'define)
            (if (pair? (car rest))
                (self '%emit-defun (car rest) (cdr rest))
                (let* ((vname (%lt2py-ident (car rest)))
                       (rhs-form (cadr rest))
                       (r (self '%emit-expr rhs-form)))
                  (append (car r) (list (format "~a = ~a" vname (cdr r)))))))

           ;; Assignment: (setq a 1 b 2) or (set! a 1)
           ((or (eq? head 'setq) (eq? head 'set!))
            (let loop ((xs rest) (acc '()) (last-lhs "None"))
              (if (or (null? xs) (null? (cdr xs)))
                  (if ret? (append acc (list (string-append "return " last-lhs))) acc)
                  (let* ((sym (car xs))
                         (lhs (self '%ref-sym sym))
                         (r   (self '%emit-expr (cadr xs)))
                         (rhs (cdr r))
                         ;; Inside nn.Module constructor, wrap trainable leaf tensors in nn.Parameter
                         (rhs2 (if (and cur-class-is-module?
                                        (self '%is-field? sym)
                                        (or (string-contains? rhs "requires_grad=True")
                                            (string-contains? rhs "_nn_leaf_tensor")))
                                   (begin (setq uses-nn? #t) (format "nn.Parameter(~a)" rhs))
                                   rhs)))
                    (loop (cddr xs)
                          (append acc (car r) (list (format "~a = ~a" lhs rhs2)))
                          lhs)))))

           ;; Field assignment: (set-field! obj 'attr val)
           ((eq? head 'set-field!)
            (let* ((ro (self '%emit-expr (car rest)))
                   (af (if (self '%is-quoted-sym? (cadr rest))
                           (%lt2py-ident (self '%quoted-sym (cadr rest)))
                           (%lt2py-ident (cadr rest))))
                   (rv (self '%emit-expr (caddr rest))))
              (append (car ro) (car rv) (list (format "~a.~a = ~a" (cdr ro) af (cdr rv))))))

           ;; Sequence: (begin e1 e2 ...)
           ((eq? head 'begin)
            (self '%emit-body rest ret?))

           ;; Let / Let* (including Named Let!)
           ((or (eq? head 'let) (eq? head 'let*))
            (if (and (eq? head 'let) (symbol? (car rest)))
                (self '%emit-named-let (car rest) (cadr rest) (cddr rest) ret?)
                (let* ((binds (car rest))
                       (body  (cdr rest))
                       (blines '()))
                  (for-each
                    (lambda (b)
                      (let* ((lhs (%lt2py-ident (car b)))
                             (r   (self '%emit-expr (cadr b))))
                        (setq blines (append blines (car r) (list (format "~a = ~a" lhs (cdr r)))))))
                    binds)
                  (append blines (self '%emit-body body ret?)))))

           ;; Conditional: (if cond then [else])
           ((eq? head 'if)
            (let* ((rc (self '%emit-expr (car rest)))
                   (th (self '%emit-stmt (cadr rest) ret?))
                   (has-el? (>= (length rest) 3)))
              (append (car rc)
                      (list (format "if ~a:" (cdr rc)))
                      (%lt2py-indent (if (null? th) (list "pass") th) 4)
                      (if has-el?
                          (let ((el (self '%emit-stmt (caddr rest) ret?)))
                            (append (list "else:")
                                    (%lt2py-indent (if (null? el) (list "pass") el) 4)))
                          '()))))

           ;; (when cond body...) / (unless cond body...)
           ((or (eq? head 'when) (eq? head 'unless))
            (let* ((rc (self '%emit-expr (car rest)))
                   (cond-s (if (eq? head 'when) (cdr rc) (format "not (~a)" (cdr rc))))
                   (bl (self '%emit-body (cdr rest) ret?)))
              (append (car rc)
                      (list (format "if ~a:" cond-s))
                      (%lt2py-indent (if (null? bl) (list "pass") bl) 4))))

           ;; (cond (c1 b1...) (c2 b2...) (else bn...))
           ((eq? head 'cond)
            (let loop ((cs rest) (first? #t) (acc '()))
              (if (null? cs)
                  acc
                  (let* ((cl (car cs))
                         (test (car cl))
                         (body (cdr cl))
                         (bl (self '%emit-body body ret?))
                         (bl2 (if (null? bl) (list "pass") bl)))
                    (if (eq? test 'else)
                        (append acc (list "else:") (%lt2py-indent bl2 4))
                        (let ((rc (self '%emit-expr test)))
                          (loop (cdr cs) #f
                                (append acc
                                        (car rc)
                                        (list (format "~a ~a:" (if first? "if" "elif") (cdr rc)))
                                        (%lt2py-indent bl2 4)))))))))

           ;; (no-grad body...) -> with torch.no_grad():
           ((eq? head 'no-grad)
            (setq uses-torch? #t)
            (let ((bl (self '%emit-body rest ret?)))
              (append (list "with torch.no_grad():")
                      (%lt2py-indent (if (null? bl) (list "pass") bl) 4))))

           ;; Lush/LiTorch loops: (for (i start end [step]) body...) [inclusive!]
           ;;                     (for* (i start end [step]) body...) [exclusive!]
           ((or (eq? head 'for) (eq? head 'for*))
            (let* ((spec (car rest))
                   (var  (%lt2py-ident (car spec)))
                   (r0   (self '%emit-expr (cadr spec)))
                   (r1   (self '%emit-expr (caddr spec)))
                   (has-step? (= (length spec) 4))
                   (r2   (if has-step? (self '%emit-expr (cadddr spec)) (cons '() "1")))
                   (stop-s (if (eq? head 'for) (format "(~a) + 1" (cdr r1)) (cdr r1)))
                   (rng  (if has-step?
                             (format "range(~a, ~a, ~a)" (cdr r0) stop-s (cdr r2))
                             (format "range(~a, ~a)" (cdr r0) stop-s)))
                   (bl   (self '%emit-body (cdr rest) #f)))
              (append (car r0) (car r1) (car r2)
                      (list (format "for ~a in ~a:" var rng))
                      (%lt2py-indent (if (null? bl) (list "pass") bl) 4))))

           ;; (while cond body...)
           ((eq? head 'while)
            (let* ((rc (self '%emit-expr (car rest)))
                   (bl (self '%emit-body (cdr rest) #f)))
              (append (car rc)
                      (list (format "while ~a:" (cdr rc)))
                      (%lt2py-indent (if (null? bl) (list "pass") bl) 4))))

           ;; (for-each (lambda (x) body...) xs) -> for x in xs:
           ((and (eq? head 'for-each)
                 (= (length rest) 2)
                 (pair? (car rest))
                 (eq? (caar rest) 'lambda)
                 (list? (cadar rest))
                 (= (length (cadar rest)) 1))
            (let* ((var (%lt2py-ident (car (cadar rest))))
                   (lbody (cddar rest))
                   (rxs (self '%emit-expr (cadr rest)))
                   (bl  (self '%emit-body lbody #f)))
              (append (car rxs)
                      (list (format "for ~a in ~a:" var (cdr rxs)))
                      (%lt2py-indent (if (null? bl) (list "pass") bl) 4))))

           ;; (assert cond [msg])
           ((eq? head 'assert)
            (let* ((rc (self '%emit-expr (car rest)))
                   (rm (if (pair? (cdr rest)) (self '%emit-expr (cadr rest)) #f)))
              (if rm
                  (append (car rc) (car rm) (list (format "assert ~a, ~a" (cdr rc) (cdr rm))))
                  (append (car rc) (list (format "assert ~a" (cdr rc)))))))

           ;; (try body (catch e handler...))
           ((eq? head 'try)
            (let* ((tbody (self '%emit-stmt (car rest) ret?))
                   (ccl   (cadr rest))
                   (evar  (%lt2py-ident (cadr ccl)))
                   (hbody (self '%emit-body (cddr ccl) ret?)))
              (append (list "try:")
                      (%lt2py-indent (if (null? tbody) (list "pass") tbody) 4)
                      (list (format "except Exception as ~a:" evar))
                      (%lt2py-indent (if (null? hbody) (list "pass") hbody) 4))))

           ;; Named-let tail recursive call -> state update + continue!
           ((and named-loop (eq? head (car named-loop)))
            (let* ((lvars (cadr named-loop))
                   (rs    (map (lambda (a) (self '%emit-expr a)) rest))
                   (pres  (apply append (map car rs)))
                   (vals  (map cdr rs)))
              (append pres
                      (list (format "~a = ~a" (string-join lvars ", ") (string-join vals ", "))
                            "continue"))))

           ;; Default: expression statement (or return)
           (else
            (let ((r (self '%emit-expr form)))
              (if ret?
                  (append (car r) (list (string-append "return " (cdr r))))
                  (append (car r) (list (cdr r)))))))))))

  (method (%emit-body forms ret?)
    ;; Strip leading docstring literal if multiple forms exist
    (let ((fs (if (and (pair? forms) (pair? (cdr forms)) (string? (car forms)))
                  (cdr forms)
                  forms)))
      (let loop ((xs fs) (acc '()))
        (cond
          ((null? xs) acc)
          ((null? (cdr xs))
           (append acc (self '%emit-stmt (car xs) ret?)))
          (else
           (loop (cdr xs) (append acc (self '%emit-stmt (car xs) #f))))))))

  ;; ---- Named Let -> Python `while True:` Loop ----

  (method (%emit-named-let lsym binds body ret?)
    (let* ((vars   (map (lambda (b) (%lt2py-ident (car b))) binds))
           (inits  (map (lambda (b) (self '%emit-expr (cadr b))) binds))
           (pres   (apply append (map car inits)))
           (ilines (let loop ((vs vars) (rs inits) (acc '()))
                     (if (null? vs) (reverse acc)
                         (loop (cdr vs) (cdr rs)
                               (cons (format "~a = ~a" (car vs) (cdar rs)) acc)))))
           (prev-loop named-loop))
      (setq named-loop (list lsym vars))
      (let ((bl (self '%emit-body body ret?)))
        (setq named-loop prev-loop)
        ;; Ensure non-continuing exits break if not returning
        (let ((tail-bl (if ret? bl (append bl (list "break")))))
          (append pres ilines
                  (list "while True:")
                  (%lt2py-indent tail-bl 4))))))

  ;; ---- Class & Function Definitions ----

  (method (%emit-params pspec add-self?)
    (let ((ps (if add-self? (list "self") '())))
      (cond
        ((null? pspec) (string-join ps ", "))
        ((symbol? pspec)
         (string-join (append ps (list (string-append "*" (%lt2py-ident pspec)))) ", "))
        (else
         (let loop ((xs pspec) (acc ps))
           (cond
             ((null? xs) (string-join acc ", "))
             ((symbol? xs) (string-join (append acc (list (string-append "*" (%lt2py-ident xs)))) ", "))
             (else (loop (cdr xs) (append acc (list (%lt2py-ident (car xs))))))))))))

  (method (%emit-defun sig body)
    (let* ((fname (%lt2py-ident (car sig)))
           (pstr  (self '%emit-params (cdr sig) #f))
           (bl    (self '%emit-body body #t)))
      (append (list (format "def ~a(~a):" fname pstr))
              (%lt2py-indent (if (null? bl) (list "pass") bl) 4))))

  (method (%emit-class form)
    (let* ((cname  (%lt2py-ident (cadr form)))
           (supers (caddr form))
           (items  (cdddr form))
           ;; Strip optional class docstring
           (items2 (if (and (pair? items) (string? (car items))) (cdr items) items))
           (is-mod? (or (memq 'Module supers) (memq 'nn.Module supers)))
           (py-supers (map (lambda (s)
                             (if (or (eq? s 'Module) (eq? s 'nn.Module))
                                 (begin (setq uses-torch? #t uses-nn? #t) "nn.Module")
                                 (%lt2py-ident s)))
                           supers))
           (field-syms '())
           (field-defaults '())
           (ctor #f)
           (methods '()))
      ;; Collect fields, constructor, methods
      (for-each
        (lambda (it)
          (when (pair? it)
            (cond
              ((eq? (car it) 'fields)
               (for-each
                 (lambda (f)
                   (if (pair? f)
                       (begin
                         (setq field-syms (append field-syms (list (car f)))
                               field-defaults (append field-defaults (list f))))
                       (setq field-syms (append field-syms (list f)))))
                 (cdr it)))
              ((eq? (car it) 'constructor) (setq ctor it))
              ((eq? (car it) 'method)      (setq methods (append methods (list it)))))))
        items2)

      (let ((prev-cls cur-class)
            (prev-mod cur-class-is-module?)
            (prev-f   cur-fields))
        (setq cur-class cname
              cur-class-is-module? is-mod?
              cur-fields field-syms)
        (let ((cls-lines (list (if (null? py-supers)
                                   (format "class ~a:" cname)
                                   (format "class ~a(~a):" cname (string-join py-supers ", ")))))
              (body-lines '()))
          ;; Emit __init__
          (let* ((cparams (if ctor (self '%emit-params (cadr ctor) #t) "self"))
                 (init-l  (if is-mod? (list "super().__init__()") '())))
            ;; Field defaults
            (for-each
              (lambda (fd)
                (let ((r (self '%emit-expr (cadr fd))))
                  (setq init-l (append init-l (car r)
                                       (list (format "self.~a = ~a" (%lt2py-ident (car fd)) (cdr r)))))))
              field-defaults)
            (when ctor
              (setq init-l (append init-l (self '%emit-body (cddr ctor) #f))))
            (when (or ctor (not (null? init-l)))
              (setq body-lines
                    (append body-lines
                            (list (format "def __init__(~a):" cparams))
                            (%lt2py-indent (if (null? init-l) (list "pass") init-l) 4)
                            (list "")))))

          ;; Emit methods (skipping nnlib plumbing hooks on nn.Module subclasses)
          (for-each
            (lambda (m)
              (let* ((sig   (cadr m))
                     (mname (car sig))
                     (skip? (and is-mod?
                                 (memq mname '(submodules own-parameters move-own-parameters! move-buffers!)))))
                (unless skip?
                  (let* ((py-mn (if (eq? mname 'call) "__call__" (%lt2py-ident mname)))
                         (pstr  (self '%emit-params (cdr sig) #t))
                         (bl    (self '%emit-body (cddr m) #t)))
                    (setq body-lines
                          (append body-lines
                                  (list (format "def ~a(~a):" py-mn pstr))
                                  (%lt2py-indent (if (null? bl) (list "pass") bl) 4)
                                  (list "")))))))
            methods)

          (setq cur-class prev-cls
                cur-class-is-module? prev-mod
                cur-fields prev-f)
          (append cls-lines
                  (%lt2py-indent (if (null? body-lines) (list "pass") body-lines) 4))))))

  ;; ---- Expression Emitter (returns `(cons hoisted-stmt-lines expr-str)`) ----

  (method (%emit-expr-list forms)
    (let loop ((xs forms) (pre '()) (exs '()))
      (if (null? xs)
          (cons pre (reverse exs))
          (let ((r (self '%emit-expr (car xs))))
            (loop (cdr xs) (append pre (car r)) (cons (cdr r) exs))))))

  (method (%emit-expr form)
    (cond
      ((boolean? form) (cons '() (if form "True" "False")))
      ((number? form)  (cons '() (number->string form)))
      ((string? form)  (cons '() (%lt2py-escape-str form)))
      ((null? form)    (cons '() "[]"))
      ((symbol? form)
       ;; Check known nnlib class symbols directly
       (let ((nc (assq form %lt2py-nn-classes)))
         (if nc
             (begin (setq uses-torch? #t uses-nn? #t) (cons '() (cdr nc)))
             (cons '() (self '%ref-sym form)))))
      ((vector? form)
       (let ((r (self '%emit-expr-list (vector->list form))))
         (cons (car r) (format "[~a]" (string-join (cdr r) ", ")))))

      ((pair? form)
       (let ((head (car form)) (rest (cdr form)))
         (cond
           ;; Quoted literals
           ((eq? head 'quote)
            (let ((q (car rest)))
              (cond
                ((null? q)   (cons '() "[]"))
                ((symbol? q)
                 (let ((dt (assq q %lt2py-dtypes)))
                   (if dt
                       (begin (setq uses-torch? #t) (cons '() (cdr dt)))
                       (cons '() (%lt2py-escape-str (symbol->string q))))))
                ((list? q)
                 (let ((r (self '%emit-expr-list (map (lambda (x) (if (symbol? x) (list 'quote x) x)) q))))
                   (cons (car r) (format "[~a]" (string-join (cdr r) ", ")))))
                (else (self '%emit-expr q)))))

           ;; Inline conditional expression
           ((eq? head 'if)
            (let* ((rc (self '%emit-expr (car rest)))
                   (rt (self '%emit-expr (cadr rest)))
                   (re (if (>= (length rest) 3) (self '%emit-expr (caddr rest)) (cons '() "None"))))
              (if (and (null? (car rt)) (null? (car re)))
                  (cons (car rc) (format "(~a if ~a else ~a)" (cdr rt) (cdr rc) (cdr re)))
                  ;; Hoist when branches need statements
                  (let ((tmp (self '%fresh "_if")))
                    (cons (append (car rc)
                                  (list (format "if ~a:" (cdr rc)))
                                  (%lt2py-indent (append (car rt) (list (format "~a = ~a" tmp (cdr rt)))) 4)
                                  (list "else:")
                                  (%lt2py-indent (append (car re) (list (format "~a = ~a" tmp (cdr re)))) 4))
                          tmp)))))

           ;; Expression-position `let` / `let*` / `begin` / `cond` / `no-grad` -> hoist cleanly!
           ((memq head '(let let* begin cond no-grad))
            (let ((tmp (self '%fresh "_blk")))
              (cond
                ((and (memq head '(let let*)) (not (symbol? (car rest))))
                 (let ((blines '()))
                   (for-each
                     (lambda (b)
                       (let* ((lhs (%lt2py-ident (car b)))
                              (r   (self '%emit-expr (cadr b))))
                         (setq blines (append blines (car r) (list (format "~a = ~a" lhs (cdr r)))))))
                     (car rest))
                   (let* ((body (cdr rest))
                          (init-stmts (if (> (length body) 1)
                                          (self '%emit-body (reverse (cdr (reverse body))) #f)
                                          '()))
                          (last-r (self '%emit-expr (car (reverse body)))))
                     (cons (append blines init-stmts (car last-r)) (cdr last-r)))))
                ((and (eq? head 'let) (symbol? (car rest)))
                 ;; Named let in expression position -> hoist loop setting tmp!
                 (let* ((binds (cadr rest))
                        (vars  (map (lambda (b) (%lt2py-ident (car b))) binds))
                        (inits (map (lambda (b) (self '%emit-expr (cadr b))) binds))
                        (pres  (apply append (map car inits)))
                        (ilines (let loop ((vs vars) (rs inits) (acc '()))
                                  (if (null? vs) (reverse acc)
                                      (loop (cdr vs) (cdr rs)
                                            (cons (format "~a = ~a" (car vs) (cdar rs)) acc)))))
                        (prev-loop named-loop))
                   (setq named-loop (list (car rest) vars))
                   ;; Emit body as statements setting tmp on terminal branch
                   (let ((bl (self '%emit-expr-to-var (cons 'begin (cddr rest)) tmp)))
                     (setq named-loop prev-loop)
                     (cons (append pres ilines
                                   (list "while True:")
                                   (%lt2py-indent (append bl (list "break")) 4))
                           tmp))))
                ((eq? head 'begin)
                 (let* ((init-stmts (if (> (length rest) 1)
                                        (self '%emit-body (reverse (cdr (reverse rest))) #f)
                                        '()))
                        (last-r (self '%emit-expr (car (reverse rest)))))
                   (cons (append init-stmts (car last-r)) (cdr last-r))))
                ((eq? head 'no-grad)
                 (setq uses-torch? #t)
                 (let ((bl (self '%emit-expr-to-var (cons 'begin rest) tmp)))
                   (cons (append (list "with torch.no_grad():") (%lt2py-indent bl 4)) tmp)))
                (else
                 ;; cond in expression position
                 (let ((clines (self '%emit-expr-to-var form tmp)))
                   (cons clines tmp))))))

           ;; Lambda expression
           ((eq? head 'lambda)
            (let* ((pstr (self '%emit-params (car rest) #f))
                   (body (cdr rest)))
              (if (= (length body) 1)
                  (let ((rb (self '%emit-expr (car body))))
                    (if (null? (car rb))
                        (cons '() (format "(lambda ~a: ~a)" pstr (cdr rb)))
                        (let ((fn (self '%fresh "_lam")))
                          (cons (append (list (format "def ~a(~a):" fn pstr))
                                        (%lt2py-indent (append (car rb) (list (string-append "return " (cdr rb)))) 4))
                                fn))))
                  (let ((fn (self '%fresh "_lam")))
                    (cons (append (list (format "def ~a(~a):" fn pstr))
                                  (%lt2py-indent (self '%emit-body body #t) 4))
                          fn)))))

           ;; Arithmetic, comparison & boolean operators
           ((memq head '(+ - * / // % ** @ = != < <= > >= and or not))
            (self '%emit-operator head rest))

           ;; List construction & list helpers
           ((eq? head 'list)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "[~a]" (string-join (cdr r) ", ")))))
           ((eq? head 'cons)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "([~a] + list(~a))" (car (cdr r)) (cadr (cdr r))))))
           ((eq? head 'car)
            (let ((r (self '%emit-expr (car rest))))
              (cons (car r) (format "(~a)[0]" (cdr r)))))
           ((eq? head 'cdr)
            (let ((r (self '%emit-expr (car rest))))
              (cons (car r) (format "(~a)[1:]" (cdr r)))))
           ((eq? head 'cadr)
            (let ((r (self '%emit-expr (car rest))))
              (cons (car r) (format "(~a)[1]" (cdr r)))))
           ((eq? head 'list-ref)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "(~a)[~a]" (car (cdr r)) (cadr (cdr r))))))
           ((eq? head 'length)
            (let ((r (self '%emit-expr (car rest))))
              (cons (car r) (format "len(~a)" (cdr r)))))
           ((eq? head 'null?)
            (let ((r (self '%emit-expr (car rest))))
              (cons (car r) (format "(len(~a) == 0)" (cdr r)))))
           ((eq? head 'append)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "(~a)" (string-join (cdr r) " + ")))))
           ((eq? head 'reverse)
            (let ((r (self '%emit-expr (car rest))))
              (cons (car r) (format "list(reversed(~a))" (cdr r)))))
           ((eq? head 'map)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "list(map(~a))" (string-join (cdr r) ", ")))))
           ((eq? head 'filter)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "list(filter(~a))" (string-join (cdr r) ", ")))))
           ((eq? head 'equal?)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "(~a == ~a)" (car (cdr r)) (cadr (cdr r))))))
           ((eq? head 'eq?)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "(~a == ~a)" (car (cdr r)) (cadr (cdr r))))))
           ((eq? head 'field)
            (let* ((ro (self '%emit-expr (car rest)))
                   (af (if (self '%is-quoted-sym? (cadr rest))
                           (%lt2py-ident (self '%quoted-sym (cadr rest)))
                           (%lt2py-ident (cadr rest)))))
              (cons (car ro) (format "~a.~a" (cdr ro) af))))

           ;; Printing & formatting
           ((or (eq? head 'println) (eq? head 'print))
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "print(~a)" (string-join (cdr r) ", ")))))
           ((eq? head 'format)
            (setq uses-fmt-helper? #t)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "_lt_format(~a)" (string-join (cdr r) ", ")))))
           ((eq? head 'min)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "min(~a)" (string-join (cdr r) ", ")))))
           ((eq? head 'max)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "max(~a)" (string-join (cdr r) ", ")))))
           ((eq? head 'quotient)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "(~a // ~a)" (car (cdr r)) (cadr (cdr r))))))
           ((eq? head 'modulo)
            (let ((r (self '%emit-expr-list rest)))
              (cons (car r) (format "(~a % ~a)" (car (cdr r)) (cadr (cdr r))))))
           ((eq? head 'exact->inexact)
            (let ((r (self '%emit-expr (car rest))))
              (cons (car r) (format "float(~a)" (cdr r)))))
           ((eq? head 'inexact->exact)
            (let ((r (self '%emit-expr (car rest))))
              (cons (car r) (format "int(~a)" (cdr r)))))

           ;; Tensor bracket slicing: (t (list '%slice-spec ...))
           ((and (= (length rest) 1)
                 (pair? (car rest))
                 (eq? (caar rest) 'list)
                 (pair? (cdar rest))
                 (self '%is-quoted-sym? (cadar rest))
                 (eq? (self '%quoted-sym (cadar rest)) '%slice-spec))
            (self '%emit-slice head (cddar rest)))

           ;; Object/Tensor quoted-symbol method dispatch: `(obj 'method args...)`
           ((and (pair? rest) (self '%is-quoted-sym? (car rest)))
            (self '%emit-method-call head (self '%quoted-sym (car rest)) (cdr rest)))

           ;; Dot-notation call: `(obj.method args...)` or `(nn.Linear ...)`
           ((and (symbol? head) (%lt2py-str-contains-char? (symbol->string head) #\.))
            (self '%emit-dotted-call (symbol->string head) rest))

           ;; Known LiTorch PyTorch / nnlib / optim / math calls
           ((symbol? head)
            (let ((special (self '%emit-special-call head rest)))
              (if special
                  special
                  (let* ((fn-s (self '%ref-sym head))
                         (r    (self '%emit-expr-list rest)))
                    (cons (car r) (format "~a(~a)" fn-s (string-join (cdr r) ", ")))))))

           ;; General call: `((expr) args...)`
           (else
            (let* ((rf (self '%emit-expr head))
                   (ra (self '%emit-expr-list rest)))
              (cons (append (car rf) (car ra))
                    (format "(~a)(~a)" (cdr rf) (string-join (cdr ra) ", "))))))))))

  (method (%emit-expr-to-var form var)
    (cond
      ((and (pair? form) (eq? (car form) 'begin))
       (let ((xs (cdr form)))
         (if (null? xs)
             (list (format "~a = None" var))
             (let ((init (if (> (length xs) 1) (self '%emit-body (reverse (cdr (reverse xs))) #f) '()))
                   (tail (self '%emit-expr-to-var (car (reverse xs)) var)))
               (append init tail)))))
      ((and (pair? form) (eq? (car form) 'if))
       (let* ((rc (self '%emit-expr (cadr form)))
              (th (self '%emit-expr-to-var (caddr form) var))
              (el (if (>= (length form) 4)
                      (self '%emit-expr-to-var (cadddr form) var)
                      (list (format "~a = None" var)))))
         (append (car rc)
                 (list (format "if ~a:" (cdr rc)))
                 (%lt2py-indent th 4)
                 (list "else:")
                 (%lt2py-indent el 4))))
      ((and (pair? form) (eq? (car form) 'cond))
       (let loop ((cs (cdr form)) (first? #t) (acc '()))
         (if (null? cs)
             acc
             (let* ((cl (car cs))
                    (test (car cl))
                    (bl (self '%emit-expr-to-var (cons 'begin (cdr cl)) var)))
               (if (eq? test 'else)
                   (append acc (list "else:") (%lt2py-indent bl 4))
                   (let ((rc (self '%emit-expr test)))
                     (loop (cdr cs) #f
                           (append acc (car rc)
                                   (list (format "~a ~a:" (if first? "if" "elif") (cdr rc)))
                                   (%lt2py-indent bl 4)))))))))
      ((and (pair? form) named-loop (eq? (car form) (car named-loop)))
       (self '%emit-stmt form #f))
      (else
       (let ((r (self '%emit-expr form)))
         (append (car r) (list (format "~a = ~a" var (cdr r))))))))

  ;; ---- Operators ----

  (method (%emit-operator op args)
    (let* ((r (self '%emit-expr-list args))
           (pre (car r))
           (es  (cdr r)))
      (cond
        ((eq? op 'not) (cons pre (format "(not ~a)" (car es))))
        ((and (eq? op '-) (= (length es) 1)) (cons pre (format "(-~a)" (car es))))
        ((and (eq? op '/) (= (length es) 1)) (cons pre (format "(1.0 / ~a)" (car es))))
        (else
         (let ((py-op (case op
                        ((=) "==") ((!=) "!=") ((and) "and") ((or) "or")
                        (else (symbol->string op)))))
           (cons pre (format "(~a)" (string-join es (format " ~a " py-op)))))))))

  ;; ---- Slice Emission ----

  (method (%emit-slice obj-form spec-items)
    (let* ((ro (self '%emit-expr obj-form))
           (pre (car ro))
           (parts '()))
      (for-each
        (lambda (it)
          (if (and (pair? it) (eq? (car it) 'list)
                   (pair? (cdr it)) (self '%is-quoted-sym? (cadr it))
                   (eq? (self '%quoted-sym (cadr it)) 'slice))
              (let* ((lo-f (list-ref it 2))
                     (hi-f (list-ref it 3))
                     (st-f (list-ref it 4))
                     (lo   (if (eq? lo-f #f) "" (let ((r (self '%emit-expr lo-f))) (setq pre (append pre (car r))) (cdr r))))
                     (hi   (if (eq? hi-f #f) "" (let ((r (self '%emit-expr hi-f))) (setq pre (append pre (car r))) (cdr r))))
                     (st   (if (eq? st-f #f) #f (let ((r (self '%emit-expr st-f))) (setq pre (append pre (car r))) (cdr r)))))
                (setq parts (append parts (list (if st (format "~a:~a:~a" lo hi st) (format "~a:~a" lo hi))))))
              (let ((r (self '%emit-expr it)))
                (setq pre (append pre (car r))
                      parts (append parts (list (cdr r)))))))
        spec-items)
      (cons pre (format "~a[~a]" (cdr ro) (string-join parts ", ")))))

  ;; ---- Dot-Notation Calls ----

  (method (%emit-dotted-call dotted-str args)
    (let* ((parts (%lt2py-str-split-dot dotted-str))
           (head  (car parts))
           (tail  (car (reverse parts)))
           (al    (assoc head mod-aliases)))
      (cond
        ;; `(nn.Linear ...)` when `(import "nnlib" as 'nn)`
        ((and al (string-contains? (cdr al) "nnlib"))
         (let* ((sym (string->symbol tail))
                (sp  (self '%emit-special-call sym args)))
           (if sp sp
               ;; Try `nn-<tail>` functional mapping
               (let ((sp2 (self '%emit-special-call (string->symbol (string-append "nn-" tail)) args)))
                 (if sp2 sp2
                     (let ((r (self '%emit-expr-list args)))
                       (setq uses-torch? #t uses-nn? #t)
                       (cons (car r) (format "nn.~a(~a)" (%lt2py-ident tail) (string-join (cdr r) ", ")))))))))
        ;; `(obj.method args...)` -> delegate to `%emit-method-call`
        (else
         (let* ((obj-parts (reverse (cdr (reverse parts))))
                (obj-sym   (string->symbol (string-join obj-parts "."))))
           (self '%emit-method-call obj-sym (string->symbol tail) args))))))

  ;; ---- Method Calls: `(obj 'method args...)` ----

  (method (%emit-method-call obj-form ms args)
    (let* ((ro  (self '%emit-expr obj-form))
           (ra  (self '%emit-expr-list args))
           (pre (append (car ro) (car ra)))
           (os  (cdr ro))
           (as  (cdr ra)))
      (cond
        ;; Tensor property methods -> Python properties
        ((and (memq ms '(shape ndim dtype device grad)) (null? as))
         (cons pre (format "~a.~a" os (symbol->string ms))))
        ((and (eq? ms 'requires-grad?) (null? as))
         (cons pre (format "~a.requires_grad" os)))
        ((and (eq? ms 'backward!) (null? as)) (cons pre (format "~a.backward()" os)))
        ((and (eq? ms 'zero-grad!) (null? as)) (cons pre (format "~a.zero_grad()" os)))
        ((and (eq? ms 'train!) (null? as)) (cons pre (format "~a.train()" os)))
        ((and (eq? ms 'eval!) (null? as)) (cons pre (format "~a.eval()" os)))
        ((and (eq? ms '->list) (null? as)) (cons pre (format "~a.tolist()" os)))
        ((and (eq? ms 'contiguous?) (null? as)) (cons pre (format "~a.is_contiguous()" os)))
        ((and (eq? ms 'zero!) (null? as)) (cons pre (format "~a.zero_()" os)))
        ((eq? ms 'to!) (cons pre (format "~a.to(~a)" os (string-join as ", "))))
        ((eq? ms 'requires-grad!) (cons pre (format "~a.requires_grad_(~a)" os (string-join as ", "))))
        ((memq ms '(add! sub! mul! div! fill! copy!))
         (let* ((s (symbol->string ms))
                (base (substring s 0 (- (string-length s) 1))))
           (cons pre (format "~a.~a_(~a)" os base (string-join as ", ")))))
        ((memq ms '(view reshape permute expand repeat))
         ;; Unpack single literal list arg `(list 2 3)` -> `.view(2, 3)`
         (if (and (= (length args) 1) (pair? (car args)) (eq? (caar args) 'list))
             (let ((rsh (self '%emit-expr-list (cdar args))))
               (cons (append (car ro) (car rsh))
                     (format "~a.~a(~a)" os (symbol->string ms) (string-join (cdr rsh) ", "))))
             (cons pre (format "~a.~a(~a)" os (symbol->string ms) (string-join as ", ")))))
        ((eq? ms 'forward) (cons pre (format "~a(~a)" os (string-join as ", "))))
        ((eq? ms 'ref)     (cons pre (format "~a[~a]" os (car as))))
        ((eq? ms 'append!) (cons pre (format "~a.append(~a)" os (car as))))
        (else
         (cons pre (format "~a.~a(~a)" os (%lt2py-ident ms) (string-join as ", ")))))))

  ;; ---- Keyword-option Splitter for LiTorch `('key val ...)` ----

  (method (%split-opts args)
    "Split `args` into `(cons positional-forms kw-alist)` where quoted symbols start kw pairs."
    (let loop ((xs args) (pos '()) (kws '()))
      (cond
        ((null? xs) (cons (reverse pos) (reverse kws)))
        ((and (self '%is-quoted-sym? (car xs)) (pair? (cdr xs)))
         (loop (cddr xs) pos (cons (cons (self '%quoted-sym (car xs)) (cadr xs)) kws)))
        (else
         (loop (cdr xs) (cons (car xs) pos) kws)))))

  (method (%emit-kw-args kw-alist)
    (let ((pre '()) (ks '()))
      (for-each
        (lambda (kv)
          (let* ((k (car kv))
                 (r (self '%emit-expr (cdr kv)))
                 (py-k (case k
                         ((requires-grad) "requires_grad")
                         ((init-std) #f)
                         (else (%lt2py-ident k)))))
            (when py-k
              (setq pre (append pre (car r))
                    ks  (append ks (list (format "~a=~a" py-k (cdr r))))))))
        kw-alist)
      (cons pre ks)))

  ;; ---- Special PyTorch / nnlib / optim / math Builtins ----

  (method (%emit-special-call head args)
    (cond
      ;; 1. `nnlib` Layer Constructors
      ((assq head %lt2py-nn-classes)
       (setq uses-torch? #t uses-nn? #t)
       (let* ((py-cls (cdr (assq head %lt2py-nn-classes)))
              (sp  (self '%split-opts args))
              (rp  (self '%emit-expr-list (car sp)))
              (rk  (self '%emit-kw-args (cdr sp)))
              ;; Drop `device=` from nn.Module constructors (PyTorch uses `.to(device)`)
              (k-clean (filter (lambda (s) (not (string-contains? s "device="))) (cdr rk)))
              (all-a (append (cdr rp) k-clean)))
         (cons (append (car rp) (car rk))
               (format "~a(~a)" py-cls (string-join all-a ", ")))))

      ;; 2. `MultiHeadAttention` -> `nn.MultiheadAttention(..., batch_first=True)`
      ((eq? head 'MultiHeadAttention)
       (setq uses-torch? #t uses-nn? #t)
       (let* ((sp (self '%split-opts args))
              (rp (self '%emit-expr-list (car sp)))
              (rk (self '%emit-kw-args (cdr sp)))
              (k-clean (filter (lambda (s) (not (string-contains? s "device="))) (cdr rk))))
         (cons (append (car rp) (car rk))
               (format "nn.MultiheadAttention(~a)"
                       (string-join (append (cdr rp) k-clean (list "batch_first=True")) ", ")))))

      ;; 3. Tensor Creation Ops
      ((memq head '(tensor tensor-zeros tensor-ones tensor-randn tensor-rand tensor-empty
                    tensor-full tensor-zeros-like tensor-ones-like tensor-randn-like
                    tensor-rand-like tensor-full-like tensor-arange tensor-linspace
                    tensor-logspace tensor-eye tensor-randint tensor-randperm))
       (setq uses-torch? #t)
       (let* ((py-fn (if (eq? head 'tensor)
                         "torch.tensor"
                         (string-append "torch." (%lt2py-ident (substring (symbol->string head) 7 (string-length (symbol->string head)))))))
              (sp (self '%split-opts args))
              (rp (self '%emit-expr-list (car sp)))
              (rk (self '%emit-kw-args (cdr sp))))
         (cons (append (car rp) (car rk))
               (format "~a(~a)" py-fn (string-join (append (cdr rp) (cdr rk)) ", ")))))

      ;; 4. Tensor Ops (`tensor-*`)
      ((and (> (string-length (symbol->string head)) 7)
            (string=? (substring (symbol->string head) 0 7) "tensor-"))
       (setq uses-torch? #t)
       (let* ((sub (substring (symbol->string head) 7 (string-length (symbol->string head))))
              (r   (self '%emit-expr-list args))
              (pre (car r)) (es (cdr r)))
         (cond
           ((string=? sub "allclose?") (cons pre (format "torch.allclose(~a)" (string-join es ", "))))
           ((string=? sub "cat")       (cons pre (format "torch.cat(~a, dim=~a)" (car es) (if (pair? (cdr es)) (cadr es) "0"))))
           ((string=? sub "stack")     (cons pre (format "torch.stack(~a, dim=~a)" (car es) (if (pair? (cdr es)) (cadr es) "0"))))
           ((string=? sub "clamp")     (cons pre (format "torch.clamp(~a, min=~a, max=~a)"
                                                         (car es)
                                                         (if (string=? (cadr es) "False") "None" (cadr es))
                                                         (if (string=? (caddr es) "False") "None" (caddr es)))))
           ((string=? sub "save")      (cons pre (format "torch.save(~a, ~a)" (car es) (cadr es))))
           ((string=? sub "load")      (cons pre (format "torch.load(~a)" (car es))))
           ((string=? sub "requires-grad!") (cons pre (format "(~a).requires_grad_(~a)" (car es) (cadr es))))
           ((string=? sub "item")      (cons pre (format "(~a).item()" (car es))))
           ((string=? sub "shape")     (cons pre (format "(~a).shape" (car es))))
           ((string=? sub "size")      (cons pre (format "(~a).size(~a)" (car es) (string-join (cdr es) ", "))))
           ((string=? sub "view")      (cons pre (format "(~a).view(~a)" (car es) (cadr es))))
           ((string=? sub "reshape")   (cons pre (format "(~a).reshape(~a)" (car es) (cadr es))))
           ((string=? sub "transpose") (cons pre (format "(~a).transpose(~a, ~a)" (car es) (cadr es) (caddr es))))
           ((string=? sub "permute")   (cons pre (format "(~a).permute(~a)" (car es) (cadr es))))
           ((string=? sub "flatten")   (cons pre (format "torch.flatten(~a)" (string-join es ", "))))
           ((string=? sub "detach")    (cons pre (format "(~a).detach()" (car es))))
           ((string=? sub "clone")     (cons pre (format "(~a).clone()" (car es))))
           ((string=? sub "backward!") (cons pre (format "(~a).backward()" (car es))))
           ((string=? sub "to")        (cons pre (format "(~a).to(~a)" (car es) (string-join (cdr es) ", "))))
           (else (cons pre (format "torch.~a(~a)" (%lt2py-ident sub) (string-join es ", ")))))))

      ;; 5. Functional Neural Net Ops (`nn-*`)
      ((and (> (string-length (symbol->string head)) 3)
            (string=? (substring (symbol->string head) 0 3) "nn-"))
       (setq uses-torch? #t uses-F? #t)
       (let* ((sub (substring (symbol->string head) 3 (string-length (symbol->string head))))
              (r   (self '%emit-expr-list args))
              (pre (car r)) (es (cdr r)))
         (cond
           ((string=? sub "bce-loss")             (cons pre (format "F.binary_cross_entropy(~a)" (string-join es ", "))))
           ((string=? sub "bce-with-logits-loss") (cons pre (format "F.binary_cross_entropy_with_logits(~a)" (string-join es ", "))))
           ((string=? sub "kl-div-loss")          (cons pre (format "F.kl_div(~a)" (string-join es ", "))))
           ((string=? sub "softmax")              (cons pre (format "F.softmax(~a, dim=~a)" (car es) (if (pair? (cdr es)) (cadr es) "-1"))))
           ((string=? sub "log-softmax")          (cons pre (format "F.log_softmax(~a, dim=~a)" (car es) (if (pair? (cdr es)) (cadr es) "-1"))))
           ((string=? sub "scaled-dot-product-attention")
            (let ((q (list-ref es 0)) (k (list-ref es 1)) (v (list-ref es 2))
                  (m (if (>= (length es) 4) (list-ref es 3) "None"))
                  (c (if (>= (length es) 5) (list-ref es 4) "False")))
              (cons pre (format "F.scaled_dot_product_attention(~a, ~a, ~a, attn_mask=~a, is_causal=~a)"
                                q k v (if (string=? m "False") "None" m) c))))
           ((member sub '("conv1d" "conv2d" "conv3d"))
            (let ((es2 (map (lambda (s) (if (string=? s "False") "None" s)) es)))
              (cons pre (format "F.~a(~a)" sub (string-join es2 ", ")))))
           (else
            (cons pre (format "F.~a(~a)" (%lt2py-ident sub) (string-join es ", ")))))))

      ;; 6. Optimizers (`optim-*`)
      ((eq? head 'optim-sgd)
       (setq uses-torch? #t)
       (let* ((r (self '%emit-expr-list args)) (es (cdr r)))
         (cons (car r)
               (cond
                 ((= (length es) 2) (format "torch.optim.SGD(~a, lr=~a)" (car es) (cadr es)))
                 ((= (length es) 3) (format "torch.optim.SGD(~a, lr=~a, momentum=~a)" (car es) (cadr es) (caddr es)))
                 (else (format "torch.optim.SGD(~a, lr=~a, momentum=~a, weight_decay=~a)"
                               (list-ref es 0) (list-ref es 1) (list-ref es 2) (list-ref es 3)))))))
      ((or (eq? head 'optim-adam) (eq? head 'optim-adamw))
       (setq uses-torch? #t)
       (let* ((cls (if (eq? head 'optim-adam) "torch.optim.Adam" "torch.optim.AdamW"))
              (r (self '%emit-expr-list args)) (es (cdr r)))
         (cons (car r)
               (cond
                 ((= (length es) 2) (format "~a(~a, lr=~a)" cls (car es) (cadr es)))
                 ((>= (length es) 6) (format "~a(~a, lr=~a, betas=(~a, ~a), eps=~a, weight_decay=~a)"
                                             cls (list-ref es 0) (list-ref es 1) (list-ref es 2)
                                             (list-ref es 3) (list-ref es 4) (list-ref es 5)))
                 ((>= (length es) 4) (format "~a(~a, lr=~a, betas=(~a, ~a))"
                                             cls (list-ref es 0) (list-ref es 1) (list-ref es 2) (list-ref es 3)))
                 (else (format "~a(~a)" cls (string-join es ", ")))))))
      ((eq? head 'optim-step!)
       (let ((r (self '%emit-expr (car args)))) (cons (car r) (format "~a.step()" (cdr r)))))
      ((eq? head 'optim-zero-grad!)
       (let ((r (self '%emit-expr (car args)))) (cons (car r) (format "~a.zero_grad()" (cdr r)))))

      ;; 7. `linalg-*`, `fft-*`, `torch-*`
      ((and (> (string-length (symbol->string head)) 7)
            (string=? (substring (symbol->string head) 0 7) "linalg-"))
       (setq uses-torch? #t)
       (let* ((sub (%lt2py-ident (substring (symbol->string head) 7 (string-length (symbol->string head)))))
              (r (self '%emit-expr-list args)))
         (cons (car r) (format "torch.linalg.~a(~a)" sub (string-join (cdr r) ", ")))))
      ((and (> (string-length (symbol->string head)) 4)
            (string=? (substring (symbol->string head) 0 4) "fft-"))
       (setq uses-torch? #t)
       (let* ((sub (%lt2py-ident (substring (symbol->string head) 4 (string-length (symbol->string head)))))
              (r (self '%emit-expr-list args)))
         (cons (car r) (format "torch.fft.~a(~a)" sub (string-join (cdr r) ", ")))))
      ((eq? head 'torch-manual-seed!)
       (setq uses-torch? #t)
       (let ((r (self '%emit-expr (car args)))) (cons (car r) (format "torch.manual_seed(~a)" (cdr r)))))
      ((eq? head 'torch-cuda-available?)
       (setq uses-torch? #t) (cons '() "torch.cuda.is_available()"))

      ;; 8. Polymorphic `py-*` helpers (round-trip back to clean Python!)
      ((eq? head 'py-len)
       (let ((r (self '%emit-expr (car args)))) (cons (car r) (format "len(~a)" (cdr r)))))
      ((eq? head 'py-ref)
       (let ((r (self '%emit-expr-list args))) (cons (car r) (format "~a[~a]" (car (cdr r)) (cadr (cdr r))))))
      ((eq? head 'py-set!)
       (let ((r (self '%emit-expr-list args)))
         (cons (append (car r) (list (format "~a[~a] = ~a" (list-ref (cdr r) 0) (list-ref (cdr r) 1) (list-ref (cdr r) 2))))
               "None")))
      ((eq? head 'py-zero-grad!)
       (let ((r (self '%emit-expr (car args)))) (cons (car r) (format "~a.zero_grad()" (cdr r)))))
      ((eq? head 'py-step!)
       (let ((r (self '%emit-expr (car args)))) (cons (car r) (format "~a.step()" (cdr r)))))
      ((eq? head 'py-to)
       (let ((r (self '%emit-expr-list args))) (cons (car r) (format "~a.to(~a)" (car (cdr r)) (cadr (cdr r))))))
      ((eq? head 'py-param)
       (setq uses-torch? #t uses-nn? #t)
       (let ((r (self '%emit-expr-list args))) (cons (car r) (format "nn.Parameter(~a)" (string-join (cdr r) ", ")))))
      ((eq? head 'py-iter)
       (self '%emit-expr (car args)))
      ((eq? head 'py-range)
       (let ((r (self '%emit-expr-list args))) (cons (car r) (format "range(~a)" (string-join (cdr r) ", ")))))
      ((eq? head 'py-enumerate)
       (let ((r (self '%emit-expr-list args))) (cons (car r) (format "enumerate(~a)" (string-join (cdr r) ", ")))))
      ((eq? head 'py-zip)
       (let ((r (self '%emit-expr-list args))) (cons (car r) (format "zip(~a)" (string-join (cdr r) ", ")))))
      ((eq? head 'py-sum)
       (let ((r (self '%emit-expr-list args))) (cons (car r) (format "sum(~a)" (string-join (cdr r) ", ")))))
      ((eq? head 'py-int)
       (let ((r (self '%emit-expr (car args)))) (cons (car r) (format "int(~a)" (cdr r)))))
      ((eq? head 'py-float)
       (let ((r (self '%emit-expr (car args)))) (cons (car r) (format "float(~a)" (cdr r)))))
      ((eq? head 'py-str)
       (let ((r (self '%emit-expr (car args)))) (cons (car r) (format "str(~a)" (cdr r)))))
      ((eq? head 'py-bool)
       (let ((r (self '%emit-expr (car args)))) (cons (car r) (format "bool(~a)" (cdr r)))))
      ((eq? head 'py-in?)
       (let ((r (self '%emit-expr-list args))) (cons (car r) (format "(~a in ~a)" (car (cdr r)) (cadr (cdr r))))))

      ;; 9. Unary math ops (polymorphic over scalar float & torch.Tensor!)
      ((assq head %lt2py-unary-math)
       (let* ((r (self '%emit-expr (car args)))
              (mfn (symbol->string head)))
         (cond
           ((memq head '(abs round))
            (cons (car r) (format "~a(~a)" mfn (cdr r))))
           ((memq head '(floor ceil))
            (setq uses-math? #t)
            (cons (car r) (format "math.~a(~a)" mfn (cdr r))))
           ((eq? head 'rsqrt)
            (setq uses-torch? #t)
            (cons (car r) (format "torch.rsqrt(~a)" (cdr r))))
           (else
            (setq uses-torch? #t uses-math? #t uses-safe-math? #t)
            (cons (car r) (format "_lt_math(torch.~a, math.~a, ~a)" mfn mfn (cdr r)))))))

      (else #f))))

;; ==================== 4. Public API ====================

(define (litorch->torch code)
  "Translate a LiTorch Scheme source string into standalone PyTorch Python 3 code."
  ((LiTorchToPyTorch) 'translate-string code))

(define (litorch-forms->torch forms)
  "Translate a list of LiTorch S-expression forms into standalone PyTorch Python 3 code."
  ((LiTorchToPyTorch) 'translate-forms forms))

(define (litorch-file->torch in-path . rest)
  "Translate LiTorch file `in-path` to PyTorch Python. Optionally writes to `out-path`."
  (let ((py (litorch->torch (read-file in-path))))
    (when (pair? rest)
      (write-file (car rest) py))
    py))
