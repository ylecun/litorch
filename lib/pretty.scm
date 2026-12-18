;; ============================================================================
;; LiTorch Universal Pretty-Printer & `:p` Inspector (`lib/pretty.scm`)
;; ============================================================================
;;
;; Pretty-prints objects of ALL types in LiTorch:
;;   - Compiled VM functions & interpreted closures (full indented Scheme source,
;;     metadata, bytecode stats, captured upvalues, docstrings, DWIM specs)
;;   - Macros (full indented `define-macro` source)
;;   - Classes (reconstructed `define-class` with fields, default exprs, and method sources)
;;   - Class instances (aligned field values with cycle & depth protection)
;;   - PyTorch Tensors (shape, dtype, device, stats, and formatted matrix/value preview)
;;   - Optimizers, Primitives, FFI handles, Dicts, Vectors, Lists, and Atoms
;;
;; Interactive REPL usage (bare colon-command dispatch!):
;;   litorch> :p fibo
;;   litorch> :p LeNet5
;;   litorch> :p (tensor-eye 4)
;;
;; Programmatic usage:
;;   (pretty obj [width=80])           ; print to stdout, returns #<void>
;;   (pprint obj [width=80])           ; alias for `pretty`
;;   (pretty-string obj [width=80])    ; return formatted string
;;   (pretty-code form [indent=0] [width=80])

(define *pretty-width* 80
  "Default target line width for `pretty` and `:p`.")

(define *pretty-max-depth* 6
  "Maximum nesting depth for recursive instance/container pretty-printing.")

;; ==================== String & Indentation Helpers ====================

(define (%pp-spaces n)
  (if (<= n 0)
      ""
      (let loop ((i 0) (acc '()))
        (if (>= i n)
            (apply string-append acc)
            (loop (+ i 1) (cons " " acc))))))

(define (%pp-pad-right s width)
  (let ((d (- width (string-length s))))
    (if (> d 0) (string-append s (%pp-spaces d)) s)))

(define (%pp-has-newline? s)
  (let ((n (string-length s)))
    (let loop ((i 0))
      (cond ((>= i n) #f)
            ((eq? (string-ref s i) #\newline) #t)
            (else (loop (+ i 1)))))))

(define (%pp-fmt-num x)
  (if (integer? x)
      (format "~a" x)
      (let ((r (/ (round (* x 10000.0)) 10000.0)))
        (format "~a" r))))

(define (%pp-proper-list? x)
  (let loop ((cur x) (steps 0))
    (cond ((null? cur) #t)
          ((> steps 10000) #f)
          ((pair? cur) (loop (cdr cur) (+ steps 1)))
          (else #f))))

(define (%pp-list->vec-and-tail x)
  "Split an improper or proper list into `(list elements-list tail-or-nil)` safely."
  (let loop ((cur x) (acc '()) (seen '()))
    (cond ((null? cur) (list (reverse acc) '()))
          ((not (pair? cur)) (list (reverse acc) cur))
          ((memq cur seen) (list (reverse (cons '<cycle> acc)) '()))
          (else (loop (cdr cur) (cons (car cur) acc) (cons cur seen))))))

;; ==================== Compact Single-Line S-Expr Formatter ====================

(define (%pp-flat form seen)
  (cond
    ((null? form) "()")
    ((boolean? form) (if form "#t" "#f"))
    ((or (number? form) (symbol? form) (string? form) (char? form))
     (format "~s" form))
    ((pair? form)
     (if (memq form seen)
         "#<cycle>"
         (let ((seen2 (cons form seen)))
           (cond
             ;; PyTorch/NumPy bracket slice sugar: (list '%slice-spec ...) -> [2:6, :]
             ((and (eq? (car form) 'list) (pair? (cdr form))
                   (equal? (cadr form) '(quote %slice-spec)))
              (let ((fmt-item
                     (lambda (it)
                       (cond
                         ((and (pair? it) (eq? (car it) 'list) (= (length it) 5)
                               (equal? (cadr it) '(quote slice)))
                          (let ((s (list-ref it 2)) (e (list-ref it 3)) (st (list-ref it 4)))
                            (let ((ss (if (eq? s #f) "" (%pp-flat s seen2)))
                                  (es (if (eq? e #f) "" (%pp-flat e seen2))))
                              (if (eq? st #f)
                                  (string-append ss ":" es)
                                  (string-append ss ":" es ":" (%pp-flat st seen2))))))
                         ((and (pair? it) (eq? (car it) 'quote) (pair? (cdr it)) (null? (cddr it))
                               (memq (cadr it) '(... None none)))
                          (symbol->string (cadr it)))
                         (else (%pp-flat it seen2))))))
                (string-append "[" (string-join (map fmt-item (cddr form)) ", ") "]")))
             ;; Reader macro sugar: 'x  `x  ,x  ,@x
             ((and (eq? (car form) 'quote) (pair? (cdr form)) (null? (cddr form)))
              (string-append "'" (%pp-flat (cadr form) seen2)))
             ((and (eq? (car form) 'quasiquote) (pair? (cdr form)) (null? (cddr form)))
              (string-append "`" (%pp-flat (cadr form) seen2)))
             ((and (eq? (car form) 'unquote) (pair? (cdr form)) (null? (cddr form)))
              (string-append "," (%pp-flat (cadr form) seen2)))
             ((and (eq? (car form) 'unquote-splicing) (pair? (cdr form)) (null? (cddr form)))
              (string-append ",@" (%pp-flat (cadr form) seen2)))
             (else
              (let* ((split (%pp-list->vec-and-tail form))
                     (elems (car split))
                     (tail  (cadr split))
                     (parts (map (lambda (e) (%pp-flat e seen2)) elems)))
                (if (null? tail)
                    (string-append "(" (string-join parts " ") ")")
                    (string-append "(" (string-join parts " ") " . " (%pp-flat tail seen2) ")"))))))))
    ((vector? form)
     (if (memq form seen)
         "#<cycle>"
         (let* ((seen2 (cons form seen))
                (items (vector->list form)))
           (string-append "#(" (string-join (map (lambda (e) (%pp-flat e seen2)) items) " ") ")"))))
    ((dict? form)
     (if (memq form seen)
         "#<cycle>"
         (let* ((seen2 (cons form seen))
                (ks (dict-keys form)))
           (string-append "#dict("
                          (string-join
                           (map (lambda (k)
                                  (format "(~s . ~a)" k (%pp-flat (dict-ref form k) seen2)))
                                ks)
                           " ")
                          ")"))))
    (else (format "~s" form))))

;; ==================== Indented Scheme Code Pretty-Printer ====================

(define (%pp-body-form-1? sym)
  (and (symbol? sym)
       (not (not (memq sym '(define define-macro lambda λ when unless while repeat
                             for for* let* letrec letrec* do catch method constructor
                             define-native define-native-module define-method))))))

(define (%pp-body-form-2? sym)
  (and (symbol? sym)
       (not (not (memq sym '(define-class define-dwim))))))

(define (%pp-format-bindings bindings indent max-w seen)
  "Format a `let` binding list `((k1 v1) (k2 v2) ...)` cleanly."
  (let ((flat (%pp-flat bindings seen)))
    (if (and (<= (+ indent (string-length flat)) max-w) (not (%pp-has-newline? flat)))
        flat
        (let* ((inner-ind (+ indent 1))
               (pad       (%pp-spaces inner-ind))
               (parts
                (map (lambda (b)
                       (if (and (pair? b) (pair? (cdr b)) (null? (cddr b)))
                           (let* ((k-str (format "~s" (car b)))
                                  (v-ind (+ inner-ind 1 (string-length k-str) 1))
                                  (v-str (%pp-code-rec (cadr b) v-ind max-w seen)))
                             (string-append "(" k-str " " v-str ")"))
                           (%pp-code-rec b inner-ind max-w seen)))
                     bindings)))
          (string-append "(" (string-join parts (string-append "\n" pad)) ")")))))

(define (%pp-join-body forms body-ind max-w seen)
  (let ((pad (%pp-spaces body-ind)))
    (string-join
     (map (lambda (f) (string-append pad (%pp-code-rec f body-ind max-w seen))) forms)
     "\n")))

(define (%pp-code-rec form indent max-w seen)
  (let ((flat (%pp-flat form seen)))
    (if (and (<= (+ indent (string-length flat)) max-w)
             (not (%pp-has-newline? flat)))
        flat
        (cond
          ((pair? form)
           (if (memq form seen)
               "#<cycle>"
               (let ((seen2 (cons form seen)))
                 (cond
                   ;; Reader sugar
                   ((and (eq? (car form) 'quote) (pair? (cdr form)) (null? (cddr form)))
                    (string-append "'" (%pp-code-rec (cadr form) (+ indent 1) max-w seen2)))
                   ((and (eq? (car form) 'quasiquote) (pair? (cdr form)) (null? (cddr form)))
                    (string-append "`" (%pp-code-rec (cadr form) (+ indent 1) max-w seen2)))
                   ((and (eq? (car form) 'unquote) (pair? (cdr form)) (null? (cddr form)))
                    (string-append "," (%pp-code-rec (cadr form) (+ indent 1) max-w seen2)))
                   ((and (eq? (car form) 'unquote-splicing) (pair? (cdr form)) (null? (cddr form)))
                    (string-append ",@" (%pp-code-rec (cadr form) (+ indent 2) max-w seen2)))

                   ;; Dotted / improper list
                   ((not (%pp-proper-list? form))
                    (let* ((split (%pp-list->vec-and-tail form))
                           (elems (car split))
                           (tail  (cadr split))
                           (ind2  (+ indent 2))
                           (pad   (%pp-spaces ind2)))
                      (string-append "("
                                     (%pp-code-rec (car elems) (+ indent 1) max-w seen2)
                                     (apply string-append
                                            (map (lambda (e)
                                                   (string-append "\n" pad (%pp-code-rec e ind2 max-w seen2)))
                                                 (cdr elems)))
                                     "\n" pad ". " (%pp-code-rec tail (+ ind2 2) max-w seen2) ")")))

                   ;; (begin e1 e2 ...)
                   ((eq? (car form) 'begin)
                    (if (null? (cdr form))
                        "(begin)"
                        (string-append "(begin\n"
                                       (%pp-join-body (cdr form) (+ indent 2) max-w seen2)
                                       ")")))

                   ;; (let [loop] ((v e) ...) body...)
                   ((and (eq? (car form) 'let) (>= (length form) 3))
                    (let* ((named?   (symbol? (cadr form)))
                           (hdr      (if named?
                                         (string-append "(let " (symbol->string (cadr form)) " ")
                                         "(let "))
                           (bindings (if named? (caddr form) (cadr form)))
                           (body     (if named? (cdddr form) (cddr form)))
                           (b-ind    (+ indent (string-length hdr)))
                           (b-str    (if (list? bindings)
                                         (%pp-format-bindings bindings b-ind max-w seen2)
                                         (%pp-code-rec bindings b-ind max-w seen2))))
                      (if (null? body)
                          (string-append hdr b-str ")")
                          (string-append hdr b-str "\n"
                                         (%pp-join-body body (+ indent 2) max-w seen2)
                                         ")"))))

                   ;; (let* / letrec / letrec* ((v e) ...) body...)
                   ((and (memq (car form) '(let* letrec letrec*)) (>= (length form) 3))
                    (let* ((hdr      (string-append "(" (symbol->string (car form)) " "))
                           (bindings (cadr form))
                           (body     (cddr form))
                           (b-ind    (+ indent (string-length hdr)))
                           (b-str    (if (list? bindings)
                                         (%pp-format-bindings bindings b-ind max-w seen2)
                                         (%pp-code-rec bindings b-ind max-w seen2))))
                      (string-append hdr b-str "\n"
                                     (%pp-join-body body (+ indent 2) max-w seen2)
                                     ")")))

                   ;; (setq k1 v1 k2 v2 ...) -> align key/value pairs neatly
                   ((and (eq? (car form) 'setq) (>= (length form) 3) (= (remainder (length (cdr form)) 2) 0))
                    (let* ((p-ind (+ indent 6))
                           (pad   (%pp-spaces p-ind))
                           (pairs (let loop ((xs (cdr form)) (acc '()))
                                    (if (null? xs)
                                        (reverse acc)
                                        (let* ((ks (format "~s" (car xs)))
                                               (vs (%pp-code-rec (cadr xs) (+ p-ind (string-length ks) 1) max-w seen2)))
                                          (loop (cddr xs) (cons (string-append ks " " vs) acc)))))))
                      (string-append "(setq " (string-join pairs (string-append "\n" pad)) ")")))

                   ;; (if test then [else])
                   ((and (eq? (car form) 'if) (>= (length form) 3))
                    (let* ((a-ind (+ indent 4))
                           (pad   (%pp-spaces a-ind))
                           (t-str (%pp-code-rec (cadr form) a-ind max-w seen2))
                           (c-str (%pp-code-rec (caddr form) a-ind max-w seen2)))
                      (if (= (length form) 4)
                          (string-append "(if " t-str "\n"
                                         pad c-str "\n"
                                         pad (%pp-code-rec (cadddr form) a-ind max-w seen2) ")")
                          (string-append "(if " t-str "\n" pad c-str ")"))))

                   ;; (cond clause1 clause2 ...)
                   ((and (eq? (car form) 'cond) (>= (length form) 2))
                    (string-append "(cond\n"
                                   (%pp-join-body (cdr form) (+ indent 2) max-w seen2)
                                   ")"))

                   ;; (case key clause1 ...)
                   ((and (eq? (car form) 'case) (>= (length form) 3))
                    (string-append "(case " (%pp-code-rec (cadr form) (+ indent 6) max-w seen2) "\n"
                                   (%pp-join-body (cddr form) (+ indent 2) max-w seen2)
                                   ")"))

                   ;; 2-header-arg body forms: (define-class Name (Super) body...)
                   ((and (%pp-body-form-2? (car form)) (>= (length form) 4))
                    (let* ((h1 (%pp-flat (car form) seen2))
                           (h2 (%pp-flat (cadr form) seen2))
                           (h3 (%pp-flat (caddr form) seen2)))
                      (string-append "(" h1 " " h2 " " h3 "\n"
                                     (%pp-join-body (cdddr form) (+ indent 2) max-w seen2)
                                     ")")))

                   ;; 1-header-arg body forms: (define (f x) ...), (lambda (x) ...), (for (i 1 n) ...), etc.
                   ((and (%pp-body-form-1? (car form)) (>= (length form) 3))
                    (let* ((h1  (symbol->string (car form)))
                           (h2  (%pp-code-rec (cadr form) (+ indent 2 (string-length h1)) max-w seen2)))
                      (string-append "(" h1 " " h2 "\n"
                                     (%pp-join-body (cddr form) (+ indent 2) max-w seen2)
                                     ")")))

                   ;; General list / procedure call
                   (else
                    (let* ((h-str (%pp-code-rec (car form) (+ indent 1) max-w seen2))
                           (args  (cdr form)))
                      (if (null? args)
                          (string-append "(" h-str ")")
                          (let* ((align-first? (and (not (%pp-has-newline? h-str))
                                                    (<= (string-length h-str) 14)))
                                 (arg-ind      (if align-first?
                                                   (+ indent 2 (string-length h-str))
                                                   (+ indent 2)))
                                 (pad          (%pp-spaces arg-ind))
                                 (first-str    (%pp-code-rec (car args) arg-ind max-w seen2))
                                 (rest-strs    (map (lambda (a)
                                                      (string-append "\n" pad (%pp-code-rec a arg-ind max-w seen2)))
                                                    (cdr args))))
                            (if align-first?
                                (string-append "(" h-str " " first-str (apply string-append rest-strs) ")")
                                (string-append "(" h-str "\n" pad first-str (apply string-append rest-strs) ")"))))))))))

          ((vector? form)
           (if (memq form seen)
               "#<cycle>"
               (let* ((seen2 (cons form seen))
                      (items (vector->list form))
                      (ind2  (+ indent 2))
                      (pad   (%pp-spaces ind2)))
                 (if (null? items)
                     "#()"
                     (string-append "#("
                                    (%pp-code-rec (car items) ind2 max-w seen2)
                                    (apply string-append
                                           (map (lambda (e) (string-append "\n" pad (%pp-code-rec e ind2 max-w seen2)))
                                                (cdr items)))
                                    ")")))))

          ((dict? form)
           (if (memq form seen)
               "#<cycle>"
               (let* ((seen2 (cons form seen))
                      (ks    (dict-keys form)))
                 (if (null? ks)
                     "#dict()"
                     (let* ((k-strs (map (lambda (k) (format "~s" k)) ks))
                            (max-k  (fold-left max 0 (map string-length k-strs)))
                            (ind2   (+ indent 2))
                            (pad    (%pp-spaces ind2))
                            (lines  (map (lambda (k ks-s)
                                           (let* ((v-ind (+ ind2 1 max-k 3))
                                                  (v-str (%pp-code-rec (dict-ref form k) v-ind max-w seen2)))
                                             (string-append pad "(" (%pp-pad-right ks-s max-k) " . " v-str ")")))
                                         ks k-strs)))
                       (string-append "#dict(\n" (string-join lines "\n") "\n" (%pp-spaces indent) ")"))))))

          (else flat)))))

(define (pretty-code form . rest)
  "Format a Scheme S-expression AST `form` with Lisp indentation.
Optional args: `[indent=0] [max-width=*pretty-width*]`."
  (let ((ind   (if (>= (length rest) 1) (car rest) 0))
        (max-w (if (>= (length rest) 2) (cadr rest) *pretty-width*)))
    (%pp-code-rec form ind max-w '())))

;; ==================== Reconstructing Formals & Function/Class Source ====================

(define (%pp-build-formals params rest-p)
  (if (not rest-p)
      params
      (if (null? params)
          rest-p
          (let loop ((ps params))
            (if (null? (cdr ps))
                (cons (car ps) rest-p)
                (cons (car ps) (loop (cdr ps))))))))

(define (%pp-fn-body-forms info sym-hint)
  (let* ((raw-body (dict-ref info 'body '()))
         (fn-name  (dict-ref info 'name ""))
         (dw-key   (cond ((> (string-length fn-name) 0) (string->symbol fn-name))
                         ((symbol? sym-hint) sym-hint)
                         (else #f)))
         (dw-ast   (try (if (and dw-key (procedure? dwim-source)) (dwim-source dw-key) #f)
                        (catch _ #f))))
    ;; If body is a single (dwim "...") and we have the synthesized AST, show the synthesized body!
    (if (and dw-ast (pair? raw-body) (null? (cdr raw-body))
             (pair? (car raw-body)) (eq? (caar raw-body) 'dwim))
        (list (list dw-ast) (cadar raw-body))
        (list raw-body #f))))

(define (%pp-format-closure obj info sym-hint max-w)
  (let* ((kind     (dict-ref info 'kind 'closure))
         (vm?      (eq? kind 'vm-closure))
         (fn-name  (dict-ref info 'name ""))
         (disp-nm  (cond ((> (string-length fn-name) 0) fn-name)
                         ((symbol? sym-hint) (symbol->string sym-hint))
                         (else "")))
         (doc-s    (dict-ref info 'doc ""))
         (src-file (dict-ref info 'source-file ""))
         (params   (dict-ref info 'params '()))
         (rest-p   (dict-ref info 'rest-param #f))
         (formals  (%pp-build-formals params rest-p))
         (bpair    (%pp-fn-body-forms info sym-hint))
         (body     (car bpair))
         (dw-spec  (cadr bpair))
         (upvals   (dict-ref info 'upvalues '()))
         (hdrs     '()))
    ;; Build metadata header lines
    (set! hdrs
          (cons (if vm?
                    (format ";; Function: ~a  (compiled VM bytecode, ~a instructions, ~a locals)"
                            (if (> (string-length disp-nm) 0) disp-nm "<lambda>")
                            (dict-ref info 'bytecode-len 0)
                            (dict-ref info 'num-locals 0))
                    (format ";; Function: ~a  (interpreted closure)"
                            (if (> (string-length disp-nm) 0) disp-nm "<lambda>")))
                hdrs))
    (when (> (string-length src-file) 0)
      (set! hdrs (cons (format ";; Defined in: ~a" src-file) hdrs)))
    (when dw-spec
      (set! hdrs (cons (format ";; Synthesized via dwim: ~s" dw-spec) hdrs)))
    (when (not (null? upvals))
      (let ((uv-str (string-join
                     (map (lambda (kv) (format "~a=~s" (car kv) (cdr kv))) upvals)
                     ", ")))
        (set! hdrs (cons (format ";; Captured upvalues: ~a" uv-str) hdrs))))
    ;; Reconstruct readable Scheme definition
    (let* ((body-with-doc (if (> (string-length doc-s) 0) (cons doc-s body) body))
           (ast (if (> (string-length disp-nm) 0)
                    (cons 'define (cons (cons (string->symbol disp-nm) formals) body-with-doc))
                    (cons 'lambda (cons formals body-with-doc)))))
      (string-append (string-join (reverse hdrs) "\n")
                     "\n"
                     (pretty-code ast 0 max-w)))))

(define (%pp-format-macro obj info sym-hint max-w)
  (let* ((mc-name  (dict-ref info 'name ""))
         (disp-nm  (cond ((> (string-length mc-name) 0) mc-name)
                         ((symbol? sym-hint) (symbol->string sym-hint))
                         (else "macro")))
         (doc-s    (dict-ref info 'doc ""))
         (src-file (dict-ref info 'source-file ""))
         (formals  (%pp-build-formals (dict-ref info 'params '()) (dict-ref info 'rest-param #f)))
         (body     (dict-ref info 'body '()))
         (bwd      (if (> (string-length doc-s) 0) (cons doc-s body) body))
         (ast      (cons 'define-macro (cons (cons (string->symbol disp-nm) formals) bwd)))
         (hdr      (if (> (string-length src-file) 0)
                       (format ";; Macro: ~a\n;; Defined in: ~a\n" disp-nm src-file)
                       (format ";; Macro: ~a\n" disp-nm))))
    (string-append hdr (pretty-code ast 0 max-w))))

(define (%pp-format-class obj info max-w)
  (let* ((cname    (dict-ref info 'name ""))
         (parent   (dict-ref info 'parent #f))
         (doc-s    (dict-ref info 'doc ""))
         (src-file (dict-ref info 'source-file ""))
         (own-f    (dict-ref info 'own-fields '()))
         (own-m    (dict-ref info 'own-methods '()))
         (inh-m    (dict-ref info 'inherited-methods '()))
         (hdrs     (list (if parent
                             (format ";; Class: ~a  (inherits ~a)" cname parent)
                             (format ";; Class: ~a" cname)))))
    (when (> (string-length src-file) 0)
      (set! hdrs (append hdrs (list (format ";; Defined in: ~a" src-file)))))
    (when (not (null? inh-m))
      (set! hdrs (append hdrs (list (format ";; Inherited methods: ~a"
                                            (string-join (map symbol->string inh-m) " "))))))
    ;; Reconstruct (define-class Name (Parent) [doc] (fields ...) (constructor ...) (method ...))
    (let ((clauses '()))
      (when (> (string-length doc-s) 0)
        (set! clauses (append clauses (list doc-s))))
      (when (not (null? own-f))
        (let ((fspecs (map (lambda (f)
                             (if (cadr f)
                                 (list (car f) (caddr f))
                                 (car f)))
                           own-f)))
          (set! clauses (append clauses (list (cons 'fields fspecs))))))
      (for-each
        (lambda (mp)
          (let* ((mname (car mp))
                 (mproc (cdr mp))
                 (mi    (object-info mproc))
                 (mk    (dict-ref mi 'kind 'other)))
            (if (or (eq? mk 'vm-closure) (eq? mk 'closure))
                (let* ((mp-list  (dict-ref mi 'params '()))
                       (m-rest   (dict-ref mi 'rest-param #f))
                       (mformals (%pp-build-formals mp-list m-rest))
                       (mdoc     (dict-ref mi 'doc ""))
                       (mbody    (dict-ref mi 'body '()))
                       (mbwd     (if (> (string-length mdoc) 0) (cons mdoc mbody) mbody)))
                  (if (eq? mname 'init)
                      (set! clauses (append clauses (list (cons 'constructor (cons mformals mbwd)))))
                      (set! clauses (append clauses (list (cons 'method (cons (cons mname mformals) mbwd)))))))
                (set! clauses (append clauses (list (list 'method mname mproc)))))))
        own-m)
      (let ((ast (cons 'define-class
                       (cons (string->symbol cname)
                             (cons (if parent (list (string->symbol parent)) '())
                                   clauses)))))
        (string-append (string-join hdrs "\n")
                       "\n"
                       (pretty-code ast 0 max-w))))))

(define (%pp-format-instance obj info indent max-w depth seen)
  (if (memq obj seen)
      "#<cycle>"
      (let* ((cname  (dict-ref info 'class-name ""))
             (parent (dict-ref info 'parent #f))
             (flds   (dict-ref info 'fields '()))
             (hdr    (if parent
                         (format "#<~a (inherits ~a)" cname parent)
                         (format "#<~a" cname))))
        (if (or (null? flds) (>= depth *pretty-max-depth*))
            (if (null? flds)
                (string-append hdr ">")
                (string-append hdr (format " (~a fields)>" (length flds))))
            (let* ((seen2  (cons obj seen))
                   (k-strs (map (lambda (kv) (symbol->string (car kv))) flds))
                   (max-k  (fold-left max 0 (map string-length k-strs)))
                   (ind2   (+ indent 2))
                   (pad    (%pp-spaces ind2))
                   (lines  (map (lambda (kv ks)
                                  (let* ((v     (cdr kv))
                                         (v-str (%pp-short-value v (+ ind2 max-k 3) max-w (+ depth 1) seen2)))
                                    (string-append pad (%pp-pad-right ks max-k) " = " v-str)))
                                flds k-strs)))
              (string-append hdr "\n" (string-join lines "\n") ">"))))))

(define (%pp-format-tensor t indent max-w)
  (let* ((sh    (t 'shape))
         (dt    (t 'dtype))
         (dev   (t 'device))
         (n     (t 'numel))
         (nd    (t 'ndim))
         (rg?   (t 'requires-grad?))
         (gf?   (t 'grad-fn?))
         (hdr   (format "#<Tensor shape=~s dtype=~a device=~a numel=~a~a~a>"
                        sh dt dev n
                        (if rg? " requires-grad=#t" "")
                        (if gf? " grad-fn=#t" ""))))
    (if (= n 0)
        hdr
        (let* ((stats
                (no-grad
                  (try
                    (let* ((tf  (if (or (eq? dt 'float32) (eq? dt 'float64) (eq? dt 'float16) (eq? dt 'bfloat16))
                                    t
                                    (t 'to 'float32)))
                           (mn  ((tf 'min) 'item))
                           (mx  ((tf 'max) 'item))
                           (avg ((tf 'mean) 'item)))
                      (format ";; min=~a  max=~a  mean=~a"
                              (%pp-fmt-num mn) (%pp-fmt-num mx) (%pp-fmt-num avg)))
                    (catch _ ""))))
               (body
                (no-grad
                  (cond
                    ((<= n 64)
                     (let ((lst (tensor->list (if (eq? dev 'cpu) t (t 'to 'cpu)))))
                       (if (and (= nd 2) (list? lst) (not (null? lst)))
                           ;; Clean row-aligned 2D matrix formatting
                           (let* ((rows (map (lambda (row)
                                               (string-append "(" (string-join (map %pp-fmt-num row) " ") ")"))
                                             lst))
                                  (pad  (%pp-spaces (+ indent 1))))
                             (string-append "(" (string-join rows (string-append "\n" pad)) ")"))
                           (pretty-code lst indent max-w))))
                    (else
                     (let* ((flat    ((if (eq? dev 'cpu) t (t 'to 'cpu)) 'flatten))
                            (preview (tensor->list (flat 'narrow 0 0 8))))
                       (format "[~a, ... (~a elements)]"
                               (string-join (map %pp-fmt-num preview) ", ") n)))))))
          (if (> (string-length stats) 0)
              (string-append hdr "\n" (%pp-spaces indent) stats "\n" (%pp-spaces indent) body)
              (string-append hdr "\n" (%pp-spaces indent) body))))))

(define (%pp-short-value v indent max-w depth seen)
  "Compact value formatter for instance fields (avoids dumping giant source bodies inline)."
  (let* ((info (object-info v))
         (kind (dict-ref info 'kind 'other)))
    (cond
      ((eq? kind 'instance)
       (%pp-format-instance v info indent max-w depth seen))
      ((eq? kind 'tensor)
       (format "#<Tensor shape=~s dtype=~a device=~a~a>"
               (v 'shape) (v 'dtype) (v 'device)
               (if (v 'requires-grad?) " grad" "")))
      ((or (eq? kind 'vm-closure) (eq? kind 'closure) (eq? kind 'macro)
           (eq? kind 'builtin) (eq? kind 'class) (eq? kind 'optimizer))
       (dict-ref info 'repr ""))
      (else
       (%pp-code-rec v indent max-w seen)))))

(define (%pp-format-any obj sym-hint max-w)
  (let* ((info (object-info obj))
         (kind (dict-ref info 'kind 'other)))
    (cond
      ((or (eq? kind 'vm-closure) (eq? kind 'closure))
       (%pp-format-closure obj info sym-hint max-w))
      ((eq? kind 'macro)
       (%pp-format-macro obj info sym-hint max-w))
      ((eq? kind 'class)
       (%pp-format-class obj info max-w))
      ((eq? kind 'instance)
       (%pp-format-instance obj info 0 max-w 0 '()))
      ((eq? kind 'tensor)
       (%pp-format-tensor obj 0 max-w))
      ((eq? kind 'optimizer)
       (format "#<Optimizer ~a lr=~a>" (dict-ref info 'repr "") (obj 'lr)))
      ((module? obj)
       (let* ((nm   (module-name obj))
              (fl   (module-file obj))
              (exps (if (try module-dir (catch _ #f)) (module-dir obj) (module-bindings obj)))
              (hdr  (if (> (string-length fl) 0)
                        (format ";; Module: ~a (~a)\n;; Exports (~a):" nm fl (length exps))
                        (format ";; Module: ~a\n;; Exports (~a):" nm (length exps)))))
         (if (null? exps)
             (string-append hdr " (none)")
             (string-append hdr "\n  " (string-join (map symbol->string exps) ", ")))))
      ((eq? kind 'builtin)
       (let* ((nm (dict-ref info 'name ""))
              (ds (dict-ref info 'doc ""))
              (d2 (if (> (string-length ds) 0)
                      ds
                      (let ((d (try (eval (list 'doc (string->symbol nm))) (catch _ '()))))
                        (if (string? d) d "")))))
         (if (> (string-length d2) 0)
             (format ";; Primitive: ~a\n~a" nm d2)
             (format ";; Primitive: ~a" nm))))
      ((memq kind '(pointer ffi-lib ffi-func ffi-callback))
       (format ";; ~a: ~a" (dict-ref info 'type "") (dict-ref info 'repr "")))
      (else
       (pretty-code obj 0 max-w)))))

;; ==================== Public Pretty-Printer API & `:p` Macro ====================

(define (pretty-string obj . rest)
  "Return a pretty-printed string representation of any LiTorch object (functions with
source code, macros, classes, instances, PyTorch tensors, dicts, vectors, lists, etc.).
Optional args: `[max-width=*pretty-width*] [sym-hint=#f]`."
  (let ((max-w    (if (>= (length rest) 1) (car rest) *pretty-width*))
        (sym-hint (if (>= (length rest) 2) (cadr rest) #f)))
    (%pp-format-any obj sym-hint max-w)))

(define (pretty obj . rest)
  "Pretty-print any LiTorch object to stdout and return `#<void>`.
Shows indented Scheme source code for functions, macros, and classes, aligned fields for
instances, and shape/stats/values for PyTorch tensors. Optional arg: `[max-width=*pretty-width*]`."
  (println (apply pretty-string obj rest))
  (when #f #f))

(define pprint pretty
  "Alias for `pretty`.")

(define-macro (:p . exprs)
  "Pretty-print one or more objects (Lush-style `:p`).
At the REPL, type without outer parentheses:
  litorch> :p fibo            ; displays source code & metadata for function `fibo`
  litorch> :p LeNet5          ; displays class definition, fields, and method sources
  litorch> :p (tensor-eye 4)  ; displays tensor metadata, stats, and aligned matrix
Also works in parenthesized form `(:p fibo)` and inside the `break[N]>` debugger."
  (if (null? exprs)
      '(begin (println "Usage: :p <expr> [expr2 ...]") (when #f #f))
      (cons 'begin
            (append
             (map (lambda (e)
                    (if (symbol? e)
                        `(println (pretty-string ,e *pretty-width* ',e))
                        `(println (pretty-string ,e *pretty-width* #f))))
                  exprs)
             (list '(when #f #f))))))
