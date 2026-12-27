;; ============================================================================
;; lib/ad_compile.scm — Source-to-Source Automatic Differentiation -> C++17
;; ============================================================================
;;
;; True compile-time Source-to-Source Automatic Differentiation (like Enzyme /
;; Tapenade / Zygote) enabled by LiTorch's homoiconicity!
;;
;; Unlike naive symbolic differentiation (which suffers exponential expression
;; swell on shared intermediates and `let*` chains), `lib/ad_compile.scm`:
;;   1. Lowers arbitrary LiTorch S-expressions (`let`, `let*`, `if`, arithmetic,
;;      transcendentals, `sigmoid`, `softplus`, `relu`, `tanh`, `max`, `min`, ...)
;;      into A-Normal Form (ANF) SSA triples in O(N) size.
;;   2. Synthesizes exact Reverse-Mode (VJP) and Forward-Mode (JVP) code as
;;      inspectable LiTorch S-expressions (`ad-vjp-ast`, `ad-jvp-ast`) OR
;;      directly compiles them into zero-tape, register-only C++17 `define-native`
;;      functions (`define-native-vjp`, `define-native-jvp`, `define-native-vjp-batch`)!
;;
;; Quick start:
;;   (import "ad_compile")
;;   (define-native-vjp (rosenbrock-vg (x double) (y double))
;;     (let* ((a (- 1.0 x))
;;            (b (- y (* x x))))
;;       (+ (* a a) (* 100.0 (* b b)))))
;;   (rosenbrock-vg 1.2 1.5)  ; => tensor([value, d/dx, d/dy]) computed with ZERO tape!

(define %ad-seq 0)
(define (%ad-fresh prefix)
  (setq %ad-seq (+ %ad-seq 1))
  (string->symbol (format "~a_~a" prefix %ad-seq)))

(define (%ad-c-sym sym)
  "Sanitize Scheme symbol into a valid C++ identifier."
  (let* ((s (if (symbol? sym) (symbol->string sym) sym))
         (n (string-length s)))
    (let loop ((i 0) (acc "ad_"))
      (if (>= i n)
          acc
          (let ((ch (string-ref s i)))
            (loop (+ i 1)
                  (string-append acc
                    (cond ((eq? ch #\-) "_")
                          ((eq? ch #\?) "_p")
                          ((eq? ch #\!) "_b")
                          ((eq? ch #\.) "_")
                          (else (format "~a" ch))))))))))

;; ==================== 1. A-Normal Form (ANF) Lowering ====================
;; Each SSA binding is `(var . rhs)` where `rhs` is one of:
;;   - number or symbol (copy/const)
;;   - `(op a1 ...)` with atomic (number or symbol) operands
;;   - `(if-cond cmp-op a b then-ssa then-atom else-ssa else-atom)`

(define (%ad-binarize expr)
  "Convert n-ary `+`, `-`, `*`, `/` into left-nested binary forms."
  (if (not (pair? expr))
      expr
      (let ((op (car expr)) (args (cdr expr)))
        (cond
          ((or (eq? op 'let) (eq? op 'let*))
           (list op
                 (map (lambda (b) (list (car b) (%ad-binarize (cadr b)))) (car args))
                 (%ad-binarize (cadr args))))
          ((eq? op 'if)
           (list 'if (%ad-binarize (car args)) (%ad-binarize (cadr args)) (%ad-binarize (caddr args))))
          ((and (memq op '(+ *)) (> (length args) 2))
           (fold-left (lambda (acc x) (list op acc (%ad-binarize x)))
                      (%ad-binarize (car args))
                      (cdr args)))
          ((and (memq op '(- /)) (> (length args) 2))
           (fold-left (lambda (acc x) (list op acc (%ad-binarize x)))
                      (%ad-binarize (car args))
                      (cdr args)))
          ((and (eq? op '+) (= (length args) 1))
           (%ad-binarize (car args)))
          ((and (eq? op '*) (= (length args) 1))
           (%ad-binarize (car args)))
          ((eq? op '**)
           (list 'expt (%ad-binarize (car args)) (%ad-binarize (cadr args))))
          ((eq? op 'nn-sigmoid) (list 'sigmoid (%ad-binarize (car args))))
          ((eq? op 'nn-softplus) (list 'softplus (%ad-binarize (car args))))
          ((eq? op 'nn-relu) (list 'relu (%ad-binarize (car args))))
          ((eq? op 'nn-tanh) (list 'tanh (%ad-binarize (car args))))
          ((eq? op 'nn-silu)
           (let ((x (%ad-binarize (car args))))
             (list 'silu x)))
          (else (cons op (map %ad-binarize args)))))))

(define (%ad-anf expr env)
  "Lower `expr` (under variable renaming alist `env`) to `(cons reversed-ssa-list result-atom)`."
  (cond
    ((number? expr) (cons '() expr))
    ((symbol? expr)
     (let ((p (assq expr env)))
       (cons '() (if p (cdr p) expr))))
    ((not (pair? expr))
     (error "ad-compile: unsupported literal:" expr))
    (else
     (let ((op (car expr)) (args (cdr expr)))
       (cond
         ;; `let*`: sequential bindings
         ((eq? op 'let*)
          (let loop ((bs (car args)) (cur-env env) (ssa '()))
            (if (null? bs)
                (let ((rb (%ad-anf (cadr args) cur-env)))
                  (cons (append (car rb) ssa) (cdr rb)))
                (let* ((b   (car bs))
                       (vr  (car b))
                       (r   (%ad-anf (cadr b) cur-env))
                       (tmp (%ad-fresh vr)))
                  (loop (cdr bs)
                        (cons (cons vr tmp) cur-env)
                        (cons (cons tmp (cdr r)) (append (car r) ssa)))))))

         ;; `let`: parallel bindings
         ((eq? op 'let)
          (let loop ((bs (car args)) (new-env env) (ssa '()))
            (if (null? bs)
                (let ((rb (%ad-anf (cadr args) new-env)))
                  (cons (append (car rb) ssa) (cdr rb)))
                (let* ((b   (car bs))
                       (vr  (car b))
                       (r   (%ad-anf (cadr b) env))
                       (tmp (%ad-fresh vr)))
                  (loop (cdr bs)
                        (cons (cons vr tmp) new-env)
                        (cons (cons tmp (cdr r)) (append (car r) ssa)))))))

         ;; `if`: (if (cmp a b) then-e else-e)
         ((eq? op 'if)
          (let* ((c-expr (car args))
                 (t-expr (cadr args))
                 (e-expr (caddr args)))
            (if (not (and (pair? c-expr) (= (length c-expr) 3)
                          (memq (car c-expr) '(< <= > >= =))))
                (error "ad-compile: `if` condition must be a comparison (<, <=, >, >=, =):" c-expr)
                (let* ((ra   (%ad-anf (cadr c-expr) env))
                       (rb   (%ad-anf (caddr c-expr) env))
                       (rt   (%ad-anf t-expr env))
                       (re   (%ad-anf e-expr env))
                       (cvar (%ad-fresh 'cond))
                       (rvar (%ad-fresh 'ifv))
                       (ssa  (append (car rb) (car ra))))
                  (cons (cons (list rvar 'if-branch cvar (car c-expr) (cdr ra) (cdr rb)
                                    (reverse (car rt)) (cdr rt)
                                    (reverse (car re)) (cdr re))
                              ssa)
                        rvar)))))

         ;; Primitive operation call: lower all arguments to atoms, bind result to fresh SSA var
         (else
          (let loop ((xs args) (ssa '()) (atoms '()))
            (if (null? xs)
                (let ((tmp (%ad-fresh 't)))
                  (cons (cons (cons tmp (cons op (reverse atoms))) ssa) tmp))
                (let ((r (%ad-anf (car xs) env)))
                  (loop (cdr xs) (append (car r) ssa) (cons (cdr r) atoms)))))))))))

(define (ad-anf expr)
  "Lower `expr` into ordered ANF SSA form: `(list ssa-bindings result-atom)`."
  (let ((r (%ad-anf (%ad-binarize expr) '())))
    (list (reverse (car r)) (cdr r))))

;; ==================== 2. Local Adjoint & Tangent Rules ====================

(define (%ad-local-vjp lhs rhs adj-lhs)
  "Return list of `(var . delta-expr)` adjoint increments for SSA statement `lhs = rhs`."
  (cond
    ((number? rhs) '())
    ((symbol? rhs) (list (cons rhs adj-lhs)))
    ((pair? rhs)
     (let ((op (car rhs)) (args (cdr rhs)))
       (cond
         ((and (eq? op '+) (= (length args) 2))
          (list (cons (car args) adj-lhs) (cons (cadr args) adj-lhs)))
         ((and (eq? op '-) (= (length args) 1))
          (list (cons (car args) `(- ,adj-lhs))))
         ((and (eq? op '-) (= (length args) 2))
          (list (cons (car args) adj-lhs) (cons (cadr args) `(- ,adj-lhs))))
         ((and (eq? op '*) (= (length args) 2))
          (list (cons (car args) `(* ,adj-lhs ,(cadr args)))
                (cons (cadr args) `(* ,adj-lhs ,(car args)))))
         ((and (eq? op '/) (= (length args) 2))
          (let ((a (car args)) (b (cadr args)))
            (list (cons a `(/ ,adj-lhs ,b))
                  (cons b `(- (/ (* ,adj-lhs ,lhs) ,b))))))
         ((and (eq? op 'expt) (= (length args) 2))
          (let ((a (car args)) (b (cadr args)))
            (cond
              ((number? b)
               (list (cons a `(* ,adj-lhs (* ,b (expt ,a ,(- b 1)))))))
              ((number? a)
               (list (cons b `(* ,adj-lhs (* ,lhs (log ,a))))))
              (else
               (list (cons a `(* ,adj-lhs (* ,b (expt ,a (- ,b 1)))))
                     (cons b `(* ,adj-lhs (* ,lhs (log ,a)))))))))
         ((eq? op 'exp)      (list (cons (car args) `(* ,adj-lhs ,lhs))))
         ((eq? op 'log)      (list (cons (car args) `(/ ,adj-lhs ,(car args)))))
         ((eq? op 'sqrt)     (list (cons (car args) `(/ ,adj-lhs (* 2.0 ,lhs)))))
         ((eq? op 'sin)      (list (cons (car args) `(* ,adj-lhs (cos ,(car args))))))
         ((eq? op 'cos)      (list (cons (car args) `(- (* ,adj-lhs (sin ,(car args)))))))
         ((eq? op 'tan)
          (let ((c `(cos ,(car args))))
            (list (cons (car args) `(/ ,adj-lhs (* ,c ,c))))))
         ((eq? op 'sinh)     (list (cons (car args) `(* ,adj-lhs (cosh ,(car args))))))
         ((eq? op 'cosh)     (list (cons (car args) `(* ,adj-lhs (sinh ,(car args))))))
         ((eq? op 'tanh)     (list (cons (car args) `(* ,adj-lhs (- 1.0 (* ,lhs ,lhs))))))
         ((eq? op 'sigmoid)  (list (cons (car args) `(* ,adj-lhs (* ,lhs (- 1.0 ,lhs))))))
         ((eq? op 'softplus) (list (cons (car args) `(* ,adj-lhs (sigmoid ,(car args))))))
         ((eq? op 'silu)
          (let ((x (car args)))
            (list (cons x `(* ,adj-lhs (+ (sigmoid ,x) (* ,lhs (- 1.0 (sigmoid ,x)))))))))
         ((eq? op 'relu)     (list (cons (car args) `(if (> ,(car args) 0.0) ,adj-lhs 0.0))))
         ((eq? op 'abs)      (list (cons (car args) `(if (> ,(car args) 0.0) ,adj-lhs (if (< ,(car args) 0.0) (- ,adj-lhs) 0.0)))))
         ((and (eq? op 'max) (= (length args) 2))
          (let ((a (car args)) (b (cadr args)))
            (list (cons a `(if (>= ,a ,b) ,adj-lhs 0.0))
                  (cons b `(if (>= ,a ,b) 0.0 ,adj-lhs)))))
         ((and (eq? op 'min) (= (length args) 2))
          (let ((a (car args)) (b (cadr args)))
            (list (cons a `(if (<= ,a ,b) ,adj-lhs 0.0))
                  (cons b `(if (<= ,a ,b) 0.0 ,adj-lhs)))))
         (else (error "ad-compile: unsupported op for reverse AD:" op)))))
    (else '())))

(define (%ad-local-jvp lhs rhs tan-of)
  "Compute tangent expression `d(lhs)` for SSA statement `lhs = rhs` given `(tan-of atom)`."
  (cond
    ((number? rhs) 0.0)
    ((symbol? rhs) (tan-of rhs))
    ((pair? rhs)
     (let ((op (car rhs)) (args (cdr rhs)))
       (cond
         ((and (eq? op '+) (= (length args) 2)) `(+ ,(tan-of (car args)) ,(tan-of (cadr args))))
         ((and (eq? op '-) (= (length args) 1)) `(- ,(tan-of (car args))))
         ((and (eq? op '-) (= (length args) 2)) `(- ,(tan-of (car args)) ,(tan-of (cadr args))))
         ((and (eq? op '*) (= (length args) 2))
          `(+ (* ,(tan-of (car args)) ,(cadr args)) (* ,(car args) ,(tan-of (cadr args)))))
         ((and (eq? op '/) (= (length args) 2))
          (let ((a (car args)) (b (cadr args)))
            `(/ (- (* ,(tan-of a) ,b) (* ,a ,(tan-of b))) (* ,b ,b))))
         ((and (eq? op 'expt) (= (length args) 2))
          (let ((a (car args)) (b (cadr args)))
            (cond
              ((number? b) `(* ,b (* (expt ,a ,(- b 1)) ,(tan-of a))))
              ((number? a) `(* ,lhs (* (log ,a) ,(tan-of b))))
              (else `(+ (* ,b (* (expt ,a (- ,b 1)) ,(tan-of a)))
                        (* ,lhs (* (log ,a) ,(tan-of b))))))))
         ((eq? op 'exp)      `(* ,lhs ,(tan-of (car args))))
         ((eq? op 'log)      `(/ ,(tan-of (car args)) ,(car args)))
         ((eq? op 'sqrt)     `(/ ,(tan-of (car args)) (* 2.0 ,lhs)))
         ((eq? op 'sin)      `(* (cos ,(car args)) ,(tan-of (car args))))
         ((eq? op 'cos)      `(- (* (sin ,(car args)) ,(tan-of (car args)))))
         ((eq? op 'tan)      `(/ ,(tan-of (car args)) (* (cos ,(car args)) (cos ,(car args)))))
         ((eq? op 'sinh)     `(* (cosh ,(car args)) ,(tan-of (car args))))
         ((eq? op 'cosh)     `(* (sinh ,(car args)) ,(tan-of (car args))))
         ((eq? op 'tanh)     `(* (- 1.0 (* ,lhs ,lhs)) ,(tan-of (car args))))
         ((eq? op 'sigmoid)  `(* (* ,lhs (- 1.0 ,lhs)) ,(tan-of (car args))))
         ((eq? op 'softplus) `(* (sigmoid ,(car args)) ,(tan-of (car args))))
         ((eq? op 'silu)
          (let ((x (car args)))
            `(* (+ (sigmoid ,x) (* ,lhs (- 1.0 (sigmoid ,x)))) ,(tan-of x))))
         ((eq? op 'relu)     `(if (> ,(car args) 0.0) ,(tan-of (car args)) 0.0))
         ((eq? op 'abs)      `(if (> ,(car args) 0.0) ,(tan-of (car args)) (if (< ,(car args) 0.0) (- ,(tan-of (car args))) 0.0)))
         ((and (eq? op 'max) (= (length args) 2))
          `(if (>= ,(car args) ,(cadr args)) ,(tan-of (car args)) ,(tan-of (cadr args))))
         ((and (eq? op 'min) (= (length args) 2))
          `(if (<= ,(car args) ,(cadr args)) ,(tan-of (car args)) ,(tan-of (cadr args))))
         (else (error "ad-compile: unsupported op for forward AD:" op)))))
    (else 0.0)))

;; ==================== 3. Pure-Scheme Source-to-Source AST Generators ====================

(define (%ad-adj-sym s) (string->symbol (format "adj_~a" s)))
(define (%ad-tan-sym s) (string->symbol (format "d_~a" s)))

(define (%ad-ssa-all-vars ssa)
  "Collect all SSA variables defined in `ssa` (including inside `if-branch`)."
  (fold-left (lambda (acc stmt)
               (if (and (pair? (cdr stmt)) (eq? (cadr stmt) 'if-branch))
                   (let ((lhs   (car stmt))
                         (t-ssa (list-ref stmt 6))
                         (e-ssa (list-ref stmt 8)))
                     (append acc (list lhs) (%ad-ssa-all-vars t-ssa) (%ad-ssa-all-vars e-ssa)))
                   (append acc (list (car stmt)))))
             '() ssa))

(define (%ad-prim->scheme e)
  "Translate symbolic primitive ops in `e` into executable Scheme expressions."
  (cond
    ((not (pair? e)) e)
    ((eq? (car e) 'sigmoid)  `(/ 1.0 (+ 1.0 (exp (- ,(%ad-prim->scheme (cadr e)))))))
    ((eq? (car e) 'softplus) `(log (+ 1.0 (exp ,(%ad-prim->scheme (cadr e))))))
    ((eq? (car e) 'silu)     (let ((x (%ad-prim->scheme (cadr e)))) `(/ ,x (+ 1.0 (exp (- ,x))))))
    ((eq? (car e) 'relu)     (let ((x (%ad-prim->scheme (cadr e)))) `(if (> ,x 0.0) ,x 0.0)))
    ((eq? (car e) 'expt)     `(** ,(%ad-prim->scheme (cadr e)) ,(%ad-prim->scheme (caddr e))))
    (else (cons (car e) (map %ad-prim->scheme (cdr e))))))

(define (ad-vjp-ast params body)
  "Source-to-source reverse-mode AD! Transforms `(params, body)` into an inspectable,
executable LiTorch `(lambda (params...) ...)` returning `(list value df/dp1 df/dp2 ...)`."
  (let* ((anf      (ad-anf body))
         (ssa      (car anf))
         (res-atom (cadr anf))
         (all-vars (append params (%ad-ssa-all-vars ssa))))

    (define (emit-fwd-stmts stmts)
      (map (lambda (st)
             (if (and (pair? (cdr st)) (eq? (cadr st) 'if-branch))
                 (let ((lhs   (car st))
                       (cvar  (list-ref st 2))
                       (cmp   (list-ref st 3))
                       (ca    (list-ref st 4))
                       (cb    (list-ref st 5))
                       (t-ssa (list-ref st 6))
                       (t-res (list-ref st 7))
                       (e-ssa (list-ref st 8))
                       (e-res (list-ref st 9)))
                   `(begin
                      (setq ,cvar (,cmp ,ca ,cb))
                      (if ,cvar
                          (begin ,@(emit-fwd-stmts t-ssa) (setq ,lhs ,t-res))
                          (begin ,@(emit-fwd-stmts e-ssa) (setq ,lhs ,e-res)))))
                 `(setq ,(car st) ,(%ad-prim->scheme (cdr st)))))
           stmts))

    (define (emit-bwd-stmts stmts)
      (apply append
        (map (lambda (st)
               (if (and (pair? (cdr st)) (eq? (cadr st) 'if-branch))
                   (let ((lhs   (car st))
                         (cvar  (list-ref st 2))
                         (t-ssa (list-ref st 6))
                         (t-res (list-ref st 7))
                         (e-ssa (list-ref st 8))
                         (e-res (list-ref st 9)))
                     (list
                       `(if ,cvar
                            (begin
                              ,@(if (symbol? t-res)
                                    `((setq ,(%ad-adj-sym t-res) (+ ,(%ad-adj-sym t-res) ,(%ad-adj-sym lhs))))
                                    '())
                              ,@(emit-bwd-stmts (reverse t-ssa)))
                            (begin
                              ,@(if (symbol? e-res)
                                    `((setq ,(%ad-adj-sym e-res) (+ ,(%ad-adj-sym e-res) ,(%ad-adj-sym lhs))))
                                    '())
                              ,@(emit-bwd-stmts (reverse e-ssa))))))
                   (let ((updates (%ad-local-vjp (car st) (cdr st) (%ad-adj-sym (car st)))))
                     (apply append
                       (map (lambda (u)
                              (if (symbol? (car u))
                                  (list `(setq ,(%ad-adj-sym (car u))
                                               (+ ,(%ad-adj-sym (car u)) ,(%ad-prim->scheme (cdr u)))))
                                  '()))
                            updates)))))
             stmts)))

    (define (collect-cond-vars stmts)
      (apply append
        (map (lambda (st)
               (if (and (pair? (cdr st)) (eq? (cadr st) 'if-branch))
                   (cons (list-ref st 2)
                         (append (collect-cond-vars (list-ref st 6))
                                 (collect-cond-vars (list-ref st 8))))
                   '()))
             stmts)))

    (let* ((ssa-vars  (%ad-ssa-all-vars ssa))
           (cond-vars (collect-cond-vars ssa))
           (init-b    (append
                        (map (lambda (v) (list v 0.0)) ssa-vars)
                        (map (lambda (c) (list c #f)) cond-vars)
                        (map (lambda (v) (list (%ad-adj-sym v) 0.0)) all-vars)))
           (seed-st   (if (symbol? res-atom)
                          `((setq ,(%ad-adj-sym res-atom) 1.0))
                          '())))
      `(lambda ,params
         (let ,init-b
           ,@(emit-fwd-stmts ssa)
           ,@seed-st
           ,@(emit-bwd-stmts (reverse ssa))
           (list ,res-atom ,@(map %ad-adj-sym params)))))))

(define (ad-jvp-ast params body)
  "Source-to-source forward-mode AD! Transforms `(params, body)` into a Scheme
`(lambda (p1 ... dp1 ...) ...)` returning `(list value dvalue)`."
  (let* ((anf      (ad-anf body))
         (ssa      (car anf))
         (res-atom (cadr anf))
         (dparams  (map %ad-tan-sym params)))
    (define (tan-of a)
      (if (symbol? a) (%ad-tan-sym a) 0.0))

    (define (emit-jvp-stmts stmts)
      (map (lambda (st)
             (if (and (pair? (cdr st)) (eq? (cadr st) 'if-branch))
                 (let ((lhs   (car st))
                       (cmp   (list-ref st 3))
                       (ca    (list-ref st 4))
                       (cb    (list-ref st 5))
                       (t-ssa (list-ref st 6))
                       (t-res (list-ref st 7))
                       (e-ssa (list-ref st 8))
                       (e-res (list-ref st 9)))
                   `(if (,cmp ,ca ,cb)
                        (begin ,@(emit-jvp-stmts t-ssa)
                               (setq ,lhs ,t-res)
                               (setq ,(%ad-tan-sym lhs) ,(tan-of t-res)))
                        (begin ,@(emit-jvp-stmts e-ssa)
                               (setq ,lhs ,e-res)
                               (setq ,(%ad-tan-sym lhs) ,(tan-of e-res)))))
                 `(begin
                    (setq ,(car st) ,(%ad-prim->scheme (cdr st)))
                    (setq ,(%ad-tan-sym (car st))
                          ,(%ad-prim->scheme (%ad-local-jvp (car st) (cdr st) tan-of))))))
           stmts))

    (let* ((ssa-vars (%ad-ssa-all-vars ssa))
           (init-b   (append (map (lambda (v) (list v 0.0)) ssa-vars)
                             (map (lambda (v) (list (%ad-tan-sym v) 0.0)) ssa-vars))))
      `(lambda ,(append params dparams)
         (let ,init-b
           ,@(emit-jvp-stmts ssa)
           (list ,res-atom ,(tan-of res-atom)))))))

;; ==================== 4. Zero-Tape C++17 Codegen (`define-native-vjp`, `define-native-jvp`) ====================

(define (%ad-expr->cpp expr sym->c)
  (cond
    ((number? expr) (format "(double)(~a)" (exact->inexact expr)))
    ((symbol? expr) (sym->c expr))
    ((pair? expr)
     (let ((op (car expr)) (args (cdr expr)))
       (cond
         ((and (eq? op '+) (= (length args) 2))
          (format "((~a) + (~a))" (%ad-expr->cpp (car args) sym->c) (%ad-expr->cpp (cadr args) sym->c)))
         ((and (eq? op '-) (= (length args) 1))
          (format "(-(~a))" (%ad-expr->cpp (car args) sym->c)))
         ((and (eq? op '-) (= (length args) 2))
          (format "((~a) - (~a))" (%ad-expr->cpp (car args) sym->c) (%ad-expr->cpp (cadr args) sym->c)))
         ((and (eq? op '*) (= (length args) 2))
          (format "((~a) * (~a))" (%ad-expr->cpp (car args) sym->c) (%ad-expr->cpp (cadr args) sym->c)))
         ((and (eq? op '/) (= (length args) 2))
          (format "((~a) / (~a))" (%ad-expr->cpp (car args) sym->c) (%ad-expr->cpp (cadr args) sym->c)))
         ((and (eq? op 'expt) (= (length args) 2))
          (if (equal? (cadr args) 2)
              (let ((ca (%ad-expr->cpp (car args) sym->c))) (format "((~a) * (~a))" ca ca))
              (format "std::pow(~a, ~a)" (%ad-expr->cpp (car args) sym->c) (%ad-expr->cpp (cadr args) sym->c))))
         ((eq? op 'exp)      (format "std::exp(~a)" (%ad-expr->cpp (car args) sym->c)))
         ((eq? op 'log)      (format "std::log(~a)" (%ad-expr->cpp (car args) sym->c)))
         ((eq? op 'sqrt)     (format "std::sqrt(~a)" (%ad-expr->cpp (car args) sym->c)))
         ((eq? op 'sin)      (format "std::sin(~a)" (%ad-expr->cpp (car args) sym->c)))
         ((eq? op 'cos)      (format "std::cos(~a)" (%ad-expr->cpp (car args) sym->c)))
         ((eq? op 'tan)      (format "std::tan(~a)" (%ad-expr->cpp (car args) sym->c)))
         ((eq? op 'sinh)     (format "std::sinh(~a)" (%ad-expr->cpp (car args) sym->c)))
         ((eq? op 'cosh)     (format "std::cosh(~a)" (%ad-expr->cpp (car args) sym->c)))
         ((eq? op 'tanh)     (format "std::tanh(~a)" (%ad-expr->cpp (car args) sym->c)))
         ((eq? op 'sigmoid)  (format "(1.0 / (1.0 + std::exp(-(~a))))" (%ad-expr->cpp (car args) sym->c)))
         ((eq? op 'softplus) (format "std::log1p(std::exp(~a))" (%ad-expr->cpp (car args) sym->c)))
         ((eq? op 'silu)
          (let ((cx (%ad-expr->cpp (car args) sym->c)))
            (format "((~a) / (1.0 + std::exp(-(~a))))" cx cx)))
         ((eq? op 'relu)
          (let ((cx (%ad-expr->cpp (car args) sym->c)))
            (format "((~a) > 0.0 ? (~a) : 0.0)" cx cx)))
         ((eq? op 'abs)      (format "std::fabs(~a)" (%ad-expr->cpp (car args) sym->c)))
         ((and (eq? op 'max) (= (length args) 2))
          (format "std::fmax(~a, ~a)" (%ad-expr->cpp (car args) sym->c) (%ad-expr->cpp (cadr args) sym->c)))
         ((and (eq? op 'min) (= (length args) 2))
          (format "std::fmin(~a, ~a)" (%ad-expr->cpp (car args) sym->c) (%ad-expr->cpp (cadr args) sym->c)))
         ((and (eq? op 'if) (= (length args) 3))
          (format "((~a) ? (~a) : (~a))"
                  (%ad-expr->cpp (car args) sym->c)
                  (%ad-expr->cpp (cadr args) sym->c)
                  (%ad-expr->cpp (caddr args) sym->c)))
         ((memq op '(< <= > >= =))
          (let ((cop (if (eq? op '=) "==" (symbol->string op))))
            (format "((~a) ~a (~a))" (%ad-expr->cpp (car args) sym->c) cop (%ad-expr->cpp (cadr args) sym->c))))
         (else (error "ad-compile: unsupported C++ op:" op)))))
    (else (format "~a" expr))))

(define (%ad-emit-vjp-cpp-core params body param-c-map indent)
  "Emit the register-only C++17 forward + reverse AD block computing value + gradients.
Returns `(list cpp-code result-c-expr grad-c-names)`."
  (let* ((anf      (ad-anf body))
         (ssa      (car anf))
         (res-atom (cadr anf))
         (ssa-vars (%ad-ssa-all-vars ssa))
         (all-vars (append params ssa-vars)))

    (define (sym->c s)
      (let ((p (assq s param-c-map)))
        (if p (cdr p) (%ad-c-sym s))))

    (define (adj->c s)
      (string-append "adj_" (%ad-c-sym s)))

    (define (collect-conds stmts)
      (apply append
        (map (lambda (st)
               (if (and (pair? (cdr st)) (eq? (cadr st) 'if-branch))
                   (cons (list-ref st 2)
                         (append (collect-conds (list-ref st 6))
                                 (collect-conds (list-ref st 8))))
                   '()))
             stmts)))

    (define (emit-fwd stmts ind)
      (string-join
        (map (lambda (st)
               (if (and (pair? (cdr st)) (eq? (cadr st) 'if-branch))
                   (let ((lhs   (car st))
                         (cvar  (list-ref st 2))
                         (cmp   (list-ref st 3))
                         (ca    (list-ref st 4))
                         (cb    (list-ref st 5))
                         (t-ssa (list-ref st 6))
                         (t-res (list-ref st 7))
                         (e-ssa (list-ref st 8))
                         (e-res (list-ref st 9)))
                     (string-append
                       (format "~a~a = ~a;\n" ind (%ad-c-sym cvar) (%ad-expr->cpp (list cmp ca cb) sym->c))
                       (format "~aif (~a) {\n" ind (%ad-c-sym cvar))
                       (emit-fwd t-ssa (string-append ind "  ")) "\n"
                       (format "~a  ~a = ~a;\n" ind (sym->c lhs) (%ad-expr->cpp t-res sym->c))
                       (format "~a} else {\n" ind)
                       (emit-fwd e-ssa (string-append ind "  ")) "\n"
                       (format "~a  ~a = ~a;\n" ind (sym->c lhs) (%ad-expr->cpp e-res sym->c))
                       (format "~a}" ind)))
                   (format "~a~a = ~a;" ind (sym->c (car st)) (%ad-expr->cpp (cdr st) sym->c))))
             stmts)
        "\n"))

    (define (emit-bwd stmts ind)
      (string-join
        (map (lambda (st)
               (if (and (pair? (cdr st)) (eq? (cadr st) 'if-branch))
                   (let ((lhs   (car st))
                         (cvar  (list-ref st 2))
                         (t-ssa (list-ref st 6))
                         (t-res (list-ref st 7))
                         (e-ssa (list-ref st 8))
                         (e-res (list-ref st 9)))
                     (string-append
                       (format "~aif (~a) {\n" ind (%ad-c-sym cvar))
                       (if (symbol? t-res)
                           (format "~a  ~a += ~a;\n" ind (adj->c t-res) (adj->c lhs))
                           "")
                       (emit-bwd (reverse t-ssa) (string-append ind "  ")) "\n"
                       (format "~a} else {\n" ind)
                       (if (symbol? e-res)
                           (format "~a  ~a += ~a;\n" ind (adj->c e-res) (adj->c lhs))
                           "")
                       (emit-bwd (reverse e-ssa) (string-append ind "  ")) "\n"
                       (format "~a}" ind)))
                   (let ((updates (%ad-local-vjp (car st) (cdr st) (%ad-adj-sym (car st)))))
                     (define (sym->c-bwd s)
                       (if (eq? s (%ad-adj-sym (car st)))
                           (adj->c (car st))
                           (sym->c s)))
                     (string-join
                       (filter (lambda (line) (> (string-length line) 0))
                         (map (lambda (u)
                                (if (symbol? (car u))
                                    (format "~a~a += ~a;" ind (adj->c (car u)) (%ad-expr->cpp (cdr u) sym->c-bwd))
                                    ""))
                              updates))
                       "\n"))))
             stmts)
        "\n"))

    (let* ((cond-vars (collect-conds ssa))
           (decl-ssa  (string-join (map (lambda (v) (format "~adouble ~a = 0.0;" indent (sym->c v))) ssa-vars) "\n"))
           (decl-cnd  (string-join (map (lambda (c) (format "~abool ~a = false;" indent (%ad-c-sym c))) cond-vars) "\n"))
           (decl-adj  (string-join (map (lambda (v) (format "~adouble ~a = 0.0;" indent (adj->c v))) all-vars) "\n"))
           (fwd-code  (emit-fwd ssa indent))
           (seed-code (if (symbol? res-atom)
                          (format "~a~a = 1.0;" indent (adj->c res-atom))
                          ""))
           (bwd-code  (emit-bwd (reverse ssa) indent))
           (full-code (string-join
                        (filter (lambda (s) (> (string-length s) 0))
                                (list decl-ssa decl-cnd decl-adj fwd-code seed-code bwd-code))
                        "\n")))
      (list full-code (%ad-expr->cpp res-atom sym->c) (map adj->c params)))))

(define (compile-native-vjp name params body)
  "Compile source-to-source reverse-mode AD of `(params, body)` into a zero-tape C++17
native function `(name p1 p2 ... -> tensor)` returning 1D float64 tensor `[val, df/dp1, ...]`."
  (let* ((pmap   (map (lambda (p) (cons p (%c-var-ident p))) params))
         (core   (%ad-emit-vjp-cpp-core params body pmap "  "))
         (code   (car core))
         (val-c  (cadr core))
         (gnames (caddr core))
         (n-out  (+ 1 (length params)))
         (writes (string-join
                   (cons (format "  pr[0] = ~a;" val-c)
                         (let lp ((i 1) (gs gnames) (acc '()))
                           (if (null? gs) (reverse acc)
                               (lp (+ i 1) (cdr gs) (cons (format "  pr[~a] = ~a;" i (car gs)) acc)))))
                   "\n"))
         (cbody  (string-append
                   "([&]() -> torch::Tensor {\n"
                   code "\n"
                   (format "  auto out = torch::empty({~a}, torch::kFloat64);\n" n-out)
                   "  double* pr = out.data_ptr<double>();\n"
                   writes "\n"
                   "  return out;\n})()"))
         (sig    (append (list name)
                         (map (lambda (p) (list p 'double)) params)
                         (list '-> 'tensor))))
    (eval `(define-native ,sig (c-inline ,cbody)))
    (eval name)))

;; ==================== 4b. Multi-Backend GPU Batched VJP Codegen (CUDA / Metal / SYCL) ====================

(define (%ad-gpu-ident s)
  (%c-ident s))

(define (%ad-expr->gpu expr sym->c comp-type)
  (cond
    ((number? expr) (format "~a(~a)" comp-type (exact->inexact expr)))
    ((symbol? expr) (sym->c expr))
    ((pair? expr)
     (let ((op (car expr)) (args (cdr expr)))
       (cond
         ((and (eq? op '+) (= (length args) 2))
          (format "((~a) + (~a))" (%ad-expr->gpu (car args) sym->c comp-type) (%ad-expr->gpu (cadr args) sym->c comp-type)))
         ((and (eq? op '-) (= (length args) 1))
          (format "(-(~a))" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((and (eq? op '-) (= (length args) 2))
          (format "((~a) - (~a))" (%ad-expr->gpu (car args) sym->c comp-type) (%ad-expr->gpu (cadr args) sym->c comp-type)))
         ((and (eq? op '*) (= (length args) 2))
          (format "((~a) * (~a))" (%ad-expr->gpu (car args) sym->c comp-type) (%ad-expr->gpu (cadr args) sym->c comp-type)))
         ((and (eq? op '/) (= (length args) 2))
          (format "((~a) / (~a))" (%ad-expr->gpu (car args) sym->c comp-type) (%ad-expr->gpu (cadr args) sym->c comp-type)))
         ((and (eq? op 'expt) (= (length args) 2))
          (if (equal? (cadr args) 2)
              (format "lt_sq(~a)" (%ad-expr->gpu (car args) sym->c comp-type))
              (format "lt_pow(~a, ~a)" (%ad-expr->gpu (car args) sym->c comp-type) (%ad-expr->gpu (cadr args) sym->c comp-type))))
         ((eq? op 'exp)      (format "lt_exp(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'log)      (format "lt_log(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'sqrt)     (format "lt_sqrt(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'sin)      (format "lt_sin(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'cos)      (format "lt_cos(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'tan)      (format "lt_tan(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'sinh)     (format "lt_sinh(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'cosh)     (format "lt_cosh(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'tanh)     (format "lt_tanh(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'sigmoid)  (format "lt_sigmoid(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'softplus) (format "lt_softplus(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'silu)     (format "lt_silu(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'relu)     (format "lt_relu(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((eq? op 'abs)      (format "lt_abs(~a)" (%ad-expr->gpu (car args) sym->c comp-type)))
         ((and (eq? op 'max) (= (length args) 2))
          (format "lt_fmax(~a, ~a)" (%ad-expr->gpu (car args) sym->c comp-type) (%ad-expr->gpu (cadr args) sym->c comp-type)))
         ((and (eq? op 'min) (= (length args) 2))
          (format "lt_fmin(~a, ~a)" (%ad-expr->gpu (car args) sym->c comp-type) (%ad-expr->gpu (cadr args) sym->c comp-type)))
         ((and (eq? op 'if) (= (length args) 3))
          (format "((~a) ? (~a) : (~a))"
                  (%ad-expr->gpu (car args) sym->c comp-type)
                  (%ad-expr->gpu (cadr args) sym->c comp-type)
                  (%ad-expr->gpu (caddr args) sym->c comp-type)))
         ((memq op '(< <= > >= =))
          (let ((cop (if (eq? op '=) "==" (symbol->string op))))
            (format "((~a) ~a (~a))" (%ad-expr->gpu (car args) sym->c comp-type) cop (%ad-expr->gpu (cadr args) sym->c comp-type))))
         (else (error "ad-compile: unsupported GPU op:" op)))))
    (else (format "~a" expr))))

(define (%ad-emit-vjp-gpu-core params body param-c-map indent comp-type)
  "Emit register-only GPU forward + reverse AD statements parameterized by scalar type `comp-type`.
Returns `(list gpu-code result-expr grad-var-names)`."
  (let* ((anf      (ad-anf body))
         (ssa      (car anf))
         (res-atom (cadr anf))
         (ssa-vars (%ad-ssa-all-vars ssa))
         (all-vars (append params ssa-vars)))

    (define (sym->c s)
      (let ((p (assq s param-c-map)))
        (if p (cdr p) (%ad-c-sym s))))

    (define (adj->c s)
      (string-append "adj_" (%ad-c-sym s)))

    (define (collect-conds stmts)
      (apply append
        (map (lambda (st)
               (if (and (pair? (cdr st)) (eq? (cadr st) 'if-branch))
                   (cons (list-ref st 2)
                         (append (collect-conds (list-ref st 6))
                                 (collect-conds (list-ref st 8))))
                   '()))
             stmts)))

    (define (emit-fwd stmts ind)
      (string-join
        (map (lambda (st)
               (if (and (pair? (cdr st)) (eq? (cadr st) 'if-branch))
                   (let ((lhs   (car st))
                         (cvar  (list-ref st 2))
                         (cmp   (list-ref st 3))
                         (ca    (list-ref st 4))
                         (cb    (list-ref st 5))
                         (t-ssa (list-ref st 6))
                         (t-res (list-ref st 7))
                         (e-ssa (list-ref st 8))
                         (e-res (list-ref st 9)))
                     (string-append
                       (format "~a~a = ~a;\n" ind (%ad-c-sym cvar) (%ad-expr->gpu (list cmp ca cb) sym->c comp-type))
                       (format "~aif (~a) {\n" ind (%ad-c-sym cvar))
                       (emit-fwd t-ssa (string-append ind "  ")) "\n"
                       (format "~a  ~a = ~a;\n" ind (sym->c lhs) (%ad-expr->gpu t-res sym->c comp-type))
                       (format "~a} else {\n" ind)
                       (emit-fwd e-ssa (string-append ind "  ")) "\n"
                       (format "~a  ~a = ~a;\n" ind (sym->c lhs) (%ad-expr->gpu e-res sym->c comp-type))
                       (format "~a}" ind)))
                   (format "~a~a = ~a;" ind (sym->c (car st)) (%ad-expr->gpu (cdr st) sym->c comp-type))))
             stmts)
        "\n"))

    (define (emit-bwd stmts ind)
      (string-join
        (map (lambda (st)
               (if (and (pair? (cdr st)) (eq? (cadr st) 'if-branch))
                   (let ((lhs   (car st))
                         (cvar  (list-ref st 2))
                         (t-ssa (list-ref st 6))
                         (t-res (list-ref st 7))
                         (e-ssa (list-ref st 8))
                         (e-res (list-ref st 9)))
                     (string-append
                       (format "~aif (~a) {\n" ind (%ad-c-sym cvar))
                       (if (symbol? t-res)
                           (format "~a  ~a += ~a;\n" ind (adj->c t-res) (adj->c lhs))
                           "")
                       (emit-bwd (reverse t-ssa) (string-append ind "  ")) "\n"
                       (format "~a} else {\n" ind)
                       (if (symbol? e-res)
                           (format "~a  ~a += ~a;\n" ind (adj->c e-res) (adj->c lhs))
                           "")
                       (emit-bwd (reverse e-ssa) (string-append ind "  ")) "\n"
                       (format "~a}" ind)))
                   (let ((updates (%ad-local-vjp (car st) (cdr st) (%ad-adj-sym (car st)))))
                     (define (sym->c-bwd s)
                       (if (eq? s (%ad-adj-sym (car st)))
                           (adj->c (car st))
                           (sym->c s)))
                     (string-join
                       (filter (lambda (line) (> (string-length line) 0))
                         (map (lambda (u)
                                (if (symbol? (car u))
                                    (format "~a~a += ~a;" ind (adj->c (car u)) (%ad-expr->gpu (cdr u) sym->c-bwd comp-type))
                                    ""))
                              updates))
                       "\n"))))
             stmts)
        "\n"))

    (let* ((cond-vars (collect-conds ssa))
           (decl-ssa  (string-join (map (lambda (v) (format "~a~a ~a = ~a(0.0);" indent comp-type (sym->c v) comp-type)) ssa-vars) "\n"))
           (decl-cnd  (string-join (map (lambda (c) (format "~abool ~a = false;" indent (%ad-c-sym c))) cond-vars) "\n"))
           (decl-adj  (string-join (map (lambda (v) (format "~a~a ~a = ~a(0.0);" indent comp-type (adj->c v) comp-type)) all-vars) "\n"))
           (fwd-code  (emit-fwd ssa indent))
           (seed-code (if (symbol? res-atom)
                          (format "~a~a = ~a(1.0);" indent (adj->c res-atom) comp-type)
                          ""))
           (bwd-code  (emit-bwd (reverse ssa) indent))
           (full-code (string-join
                        (filter (lambda (s) (> (string-length s) 0))
                                (list decl-ssa decl-cnd decl-adj fwd-code seed-code bwd-code))
                        "\n")))
      (list full-code (%ad-expr->gpu res-atom sym->c comp-type) (map adj->c params)))))

(define (ad-vjp-batch->cuda-source name params body)
  "Generate a standalone NVIDIA CUDA `.cu` zero-tape register-only batched reverse-mode AD kernel!
Computes `[N, D]` -> `[N, D+1]` (value + all partial derivatives) in GPU registers for `float32` and `float64`,
supporting `let*` SSA chains and `if`-branch control flow without any dynamic tape allocation."
  (let* ((id     (%ad-gpu-ident name))
         (d      (length params))
         (n-out  (+ 1 d))
         (pmap   (let lp ((i 0) (ps params) (acc '()))
                   (if (null? ps) (reverse acc)
                       (lp (+ i 1) (cdr ps) (cons (cons (car ps) (format "px[i * ~a + ~a]" d i)) acc)))))
         (core   (%ad-emit-vjp-gpu-core params body pmap "    " "CompT"))
         (code   (car core))
         (val-c  (cadr core))
         (gnames (caddr core))
         (writes (string-join
                   (cons (format "    po[i * ~a + 0] = ~a;" n-out val-c)
                         (let lp ((k 1) (gs gnames) (acc '()))
                           (if (null? gs) (reverse acc)
                               (lp (+ k 1) (cdr gs)
                                   (cons (format "    po[i * ~a + ~a] = ~a;" n-out k (car gs)) acc)))))
                   "\n")))
    (string-append
      "// Auto-generated by LiTorch Source-to-Source AD GPU codegen (CUDA)\n"
      "#include <cuda_runtime.h>\n"
      "#include <cmath>\n"
      "#include <cstdint>\n\n"
      "namespace {\n"
      "template <typename T> __device__ __forceinline__ T lt_sq(T x) { return x * x; }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_exp(float x)   { return expf(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_exp(double x)  { return exp(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_log(float x)   { return logf(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_log(double x)  { return log(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_log1p(float x) { return log1pf(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_log1p(double x){ return log1p(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_sqrt(float x)  { return sqrtf(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_sqrt(double x) { return sqrt(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_pow(float a, float b)   { return powf(a, b); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_pow(double a, double b) { return pow(a, b); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_sin(float x)   { return sinf(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_sin(double x)  { return sin(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_cos(float x)   { return cosf(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_cos(double x)  { return cos(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_tan(float x)   { return tanf(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_tan(double x)  { return tan(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_sinh(float x)  { return sinhf(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_sinh(double x) { return sinh(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_cosh(float x)  { return coshf(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_cosh(double x) { return cosh(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_tanh(float x)  { return tanhf(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_tanh(double x) { return tanh(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_abs(float x)   { return fabsf(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_abs(double x)  { return fabs(x); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_fmax(float a, float b)   { return fmaxf(a, b); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_fmax(double a, double b) { return fmax(a, b); }\n"
      "[[maybe_unused]] __device__ __forceinline__ float  lt_fmin(float a, float b)   { return fminf(a, b); }\n"
      "[[maybe_unused]] __device__ __forceinline__ double lt_fmin(double a, double b) { return fmin(a, b); }\n"
      "template <typename T> __device__ __forceinline__ T lt_sigmoid(T x)  { return T(1.0) / (T(1.0) + lt_exp(-x)); }\n"
      "template <typename T> __device__ __forceinline__ T lt_softplus(T x) { return x > T(20.0) ? x : lt_log1p(lt_exp(x)); }\n"
      "template <typename T> __device__ __forceinline__ T lt_silu(T x)     { return x * lt_sigmoid(x); }\n"
      "template <typename T> __device__ __forceinline__ T lt_relu(T x)     { return x > T(0.0) ? x : T(0.0); }\n"
      "} // namespace\n\n"
      "template <typename CompT>\n"
      (format "__global__ void lt_ad_cu_vjp_~a(const CompT* px, CompT* po, int64_t N) {\n" id)
      "  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;\n"
      "  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {\n"
      code "\n"
      writes "\n"
      "  }\n}\n\n"
      (format "extern \"C\" void lt_cuda_ad_vjp_~a(const void* px, void* po, int64_t N, int dtype_id, void* stream) {\n" id)
      "  if (N <= 0) return;\n"
      "  const int block = 256;\n"
      "  int64_t blocks = (N + block - 1) / block;\n"
      "  if (blocks > 65535) blocks = 65535;\n"
      "  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);\n"
      "  if (dtype_id == 0) {\n"
      (format "    lt_ad_cu_vjp_~a<float><<<static_cast<unsigned int>(blocks), block, 0, s>>>(reinterpret_cast<const float*>(px), reinterpret_cast<float*>(po), N);\n" id)
      "  } else {\n"
      (format "    lt_ad_cu_vjp_~a<double><<<static_cast<unsigned int>(blocks), block, 0, s>>>(reinterpret_cast<const double*>(px), reinterpret_cast<double*>(po), N);\n" id)
      "  }\n}\n")))

(define (ad-vjp-batch->metal-source name params body)
  "Generate a standalone Apple Silicon Metal Shading Language (MSL) zero-tape batched VJP shader!"
  (let* ((id     (%ad-gpu-ident name))
         (d      (length params))
         (n-out  (+ 1 d))
         (pmap   (let lp ((i 0) (ps params) (acc '()))
                   (if (null? ps) (reverse acc)
                       (lp (+ i 1) (cdr ps) (cons (cons (car ps) (format "px[i * ~a + ~a]" d i)) acc)))))
         (core   (%ad-emit-vjp-gpu-core params body pmap "  " "float"))
         (code   (car core))
         (val-c  (cadr core))
         (gnames (caddr core))
         (writes (string-join
                   (cons (format "  po[i * ~a + 0] = ~a;" n-out val-c)
                         (let lp ((k 1) (gs gnames) (acc '()))
                           (if (null? gs) (reverse acc)
                               (lp (+ k 1) (cdr gs)
                                   (cons (format "  po[i * ~a + ~a] = ~a;" n-out k (car gs)) acc)))))
                   "\n")))
    (string-append
      "// Auto-generated by LiTorch Source-to-Source AD GPU codegen (Apple Metal / MSL)\n"
      "#include <metal_stdlib>\n"
      "using namespace metal;\n\n"
      "inline float lt_sq(float x) { return x * x; }\n"
      "inline float lt_exp(float x) { return exp(x); }\n"
      "inline float lt_log(float x) { return log(x); }\n"
      "inline float lt_log1p(float x) { return log(1.0f + x); }\n"
      "inline float lt_sqrt(float x) { return sqrt(x); }\n"
      "inline float lt_pow(float a, float b) { return pow(a, b); }\n"
      "inline float lt_sin(float x) { return sin(x); }\n"
      "inline float lt_cos(float x) { return cos(x); }\n"
      "inline float lt_tan(float x) { return tan(x); }\n"
      "inline float lt_sinh(float x) { return sinh(x); }\n"
      "inline float lt_cosh(float x) { return cosh(x); }\n"
      "inline float lt_tanh(float x) { return tanh(x); }\n"
      "inline float lt_abs(float x) { return fabs(x); }\n"
      "inline float lt_fmax(float a, float b) { return fmax(a, b); }\n"
      "inline float lt_fmin(float a, float b) { return fmin(a, b); }\n"
      "inline float lt_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }\n"
      "inline float lt_softplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }\n"
      "inline float lt_silu(float x) { return x * lt_sigmoid(x); }\n"
      "inline float lt_relu(float x) { return x > 0.0f ? x : 0.0f; }\n\n"
      (format "kernel void lt_ad_mtl_vjp_~a_f32(\n" id)
      "    device const float* px [[buffer(0)]],\n"
      "    device float* po [[buffer(1)]],\n"
      "    constant int64_t& N [[buffer(2)]],\n"
      "    uint gid [[thread_position_in_grid]]) {\n"
      "  int64_t i = int64_t(gid);\n"
      "  if (i >= N) return;\n"
      code "\n"
      writes "\n}\n")))

(define (%ad-vjp-batch->metal-mm-source name msl-src)
  (let ((id (%ad-gpu-ident name)))
    (string-append
      "#include <ATen/mps/MPSStream.h>\n"
      "#import <Metal/Metal.h>\n"
      "#import <Foundation/Foundation.h>\n"
      "#include <cstdint>\n"
      "#include <mutex>\n"
      "#include <stdexcept>\n"
      "#include <string>\n\n"
      "namespace {\n"
      "static const char* kLtAdMslSrc = R\"LT_AD_MSL(\n"
      msl-src
      ")LT_AD_MSL\";\n\n"
      "static id<MTLComputePipelineState> lt_ad_get_pso(id<MTLDevice> dev) {\n"
      "  static std::once_flag once;\n"
      "  static id<MTLComputePipelineState> pso = nil;\n"
      "  std::call_once(once, [&]() {\n"
      "    NSError* err = nil;\n"
      "    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kLtAdMslSrc] options:[MTLCompileOptions new] error:&err];\n"
      "    if (!lib) throw std::runtime_error(err ? [[err localizedDescription] UTF8String] : \"Metal compile error\");\n"
      (format "    id<MTLFunction> fn = [lib newFunctionWithName:@\"lt_ad_mtl_vjp_~a_f32\"];\n" id)
      "    if (!fn) throw std::runtime_error(\"Metal AD function missing\");\n"
      "    pso = [dev newComputePipelineStateWithFunction:fn error:&err];\n"
      "    if (!pso) throw std::runtime_error(err ? [[err localizedDescription] UTF8String] : \"Metal PSO error\");\n"
      "  });\n  return pso;\n}\n} // namespace\n\n"
      (format "extern \"C\" void lt_mps_ad_vjp_~a(const void* x_buf, int64_t x_off, void* o_buf, int64_t o_off, int64_t N) {\n" id)
      "  if (N <= 0) return;\n"
      "  @autoreleasepool {\n"
      "    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();\n"
      "    id<MTLComputePipelineState> pso = lt_ad_get_pso(stream->device());\n"
      "    dispatch_sync(stream->queue(), ^() {\n"
      "      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();\n"
      "      [enc setComputePipelineState:pso];\n"
      "      [enc setBuffer:(__bridge id<MTLBuffer>)x_buf offset:static_cast<NSUInteger>(x_off) atIndex:0];\n"
      "      [enc setBuffer:(__bridge id<MTLBuffer>)o_buf offset:static_cast<NSUInteger>(o_off) atIndex:1];\n"
      "      [enc setBytes:&N length:sizeof(N) atIndex:2];\n"
      "      NSUInteger tg = pso.maxTotalThreadsPerThreadgroup;\n"
      "      if (tg > 256) tg = 256;\n"
      "      [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(N), 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];\n"
      "    });\n  }\n}\n")))

(define (ad-vjp-batch->sycl-source name params body)
  "Generate a standalone Intel Arc XPU SYCL C++ zero-tape batched VJP kernel!"
  (let* ((id     (%ad-gpu-ident name))
         (d      (length params))
         (n-out  (+ 1 d))
         (pmap   (let lp ((i 0) (ps params) (acc '()))
                   (if (null? ps) (reverse acc)
                       (lp (+ i 1) (cdr ps) (cons (cons (car ps) (format "px[i * ~a + ~a]" d i)) acc)))))
         (core   (%ad-emit-vjp-gpu-core params body pmap "    " "CompT"))
         (code   (car core))
         (val-c  (cadr core))
         (gnames (caddr core))
         (writes (string-join
                   (cons (format "    po[i * ~a + 0] = ~a;" n-out val-c)
                         (let lp ((k 1) (gs gnames) (acc '()))
                           (if (null? gs) (reverse acc)
                               (lp (+ k 1) (cdr gs)
                                   (cons (format "    po[i * ~a + ~a] = ~a;" n-out k (car gs)) acc)))))
                   "\n")))
    (string-append
      "// Auto-generated by LiTorch Source-to-Source AD GPU codegen (Intel XPU / SYCL)\n"
      "#include <sycl/sycl.hpp>\n"
      "#include <cmath>\n"
      "#include <cstdint>\n\n"
      "namespace {\n"
      "template <typename T> inline T lt_sq(T x) { return x * x; }\n"
      "[[maybe_unused]] inline float  lt_exp(float x)   { return sycl::exp(x); }\n"
      "[[maybe_unused]] inline double lt_exp(double x)  { return sycl::exp(x); }\n"
      "[[maybe_unused]] inline float  lt_log(float x)   { return sycl::log(x); }\n"
      "[[maybe_unused]] inline double lt_log(double x)  { return sycl::log(x); }\n"
      "[[maybe_unused]] inline float  lt_log1p(float x) { return sycl::log1p(x); }\n"
      "[[maybe_unused]] inline double lt_log1p(double x){ return sycl::log1p(x); }\n"
      "[[maybe_unused]] inline float  lt_sqrt(float x)  { return sycl::sqrt(x); }\n"
      "[[maybe_unused]] inline double lt_sqrt(double x) { return sycl::sqrt(x); }\n"
      "[[maybe_unused]] inline float  lt_pow(float a, float b)   { return sycl::pow(a, b); }\n"
      "[[maybe_unused]] inline double lt_pow(double a, double b) { return sycl::pow(a, b); }\n"
      "[[maybe_unused]] inline float  lt_sin(float x)   { return sycl::sin(x); }\n"
      "[[maybe_unused]] inline double lt_sin(double x)  { return sycl::sin(x); }\n"
      "[[maybe_unused]] inline float  lt_cos(float x)   { return sycl::cos(x); }\n"
      "[[maybe_unused]] inline double lt_cos(double x)  { return sycl::cos(x); }\n"
      "[[maybe_unused]] inline float  lt_tan(float x)   { return sycl::tan(x); }\n"
      "[[maybe_unused]] inline double lt_tan(double x)  { return sycl::tan(x); }\n"
      "[[maybe_unused]] inline float  lt_sinh(float x)  { return sycl::sinh(x); }\n"
      "[[maybe_unused]] inline double lt_sinh(double x) { return sycl::sinh(x); }\n"
      "[[maybe_unused]] inline float  lt_cosh(float x)  { return sycl::cosh(x); }\n"
      "[[maybe_unused]] inline double lt_cosh(double x) { return sycl::cosh(x); }\n"
      "[[maybe_unused]] inline float  lt_tanh(float x)  { return sycl::tanh(x); }\n"
      "[[maybe_unused]] inline double lt_tanh(double x) { return sycl::tanh(x); }\n"
      "[[maybe_unused]] inline float  lt_abs(float x)   { return sycl::fabs(x); }\n"
      "[[maybe_unused]] inline double lt_abs(double x)  { return sycl::fabs(x); }\n"
      "[[maybe_unused]] inline float  lt_fmax(float a, float b)   { return sycl::fmax(a, b); }\n"
      "[[maybe_unused]] inline double lt_fmax(double a, double b) { return sycl::fmax(a, b); }\n"
      "[[maybe_unused]] inline float  lt_fmin(float a, float b)   { return sycl::fmin(a, b); }\n"
      "[[maybe_unused]] inline double lt_fmin(double a, double b) { return sycl::fmin(a, b); }\n"
      "template <typename T> inline T lt_sigmoid(T x)  { return T(1.0) / (T(1.0) + lt_exp(-x)); }\n"
      "template <typename T> inline T lt_softplus(T x) { return x > T(20.0) ? x : lt_log1p(lt_exp(x)); }\n"
      "template <typename T> inline T lt_silu(T x)     { return x * lt_sigmoid(x); }\n"
      "template <typename T> inline T lt_relu(T x)     { return x > T(0.0) ? x : T(0.0); }\n"
      "} // namespace\n\n"
      "template <typename CompT>\n"
      (format "static void lt_ad_xpu_launch_~a(const CompT* px, CompT* po, int64_t N, sycl::queue& q) {\n" id)
      "  q.parallel_for(sycl::range<1>(static_cast<size_t>(N)), [=](sycl::id<1> idx) {\n"
      "    int64_t i = static_cast<int64_t>(idx[0]);\n"
      code "\n"
      writes "\n"
      "  });\n}\n\n"
      (format "extern \"C\" void lt_sycl_ad_vjp_~a(const void* px, void* po, int64_t N, int dtype_id, void* queue_ptr) {\n" id)
      "  if (N <= 0) return;\n"
      "  sycl::queue& q = *reinterpret_cast<sycl::queue*>(queue_ptr);\n"
      "  if (dtype_id == 0) {\n"
      (format "    lt_ad_xpu_launch_~a<float>(reinterpret_cast<const float*>(px), reinterpret_cast<float*>(po), N, q);\n" id)
      "  } else {\n"
      (format "    lt_ad_xpu_launch_~a<double>(reinterpret_cast<const double*>(px), reinterpret_cast<double*>(po), N, q);\n" id)
      "  }\n}\n")))

(define (compile-native-vjp-batch name params body)
  "Compile source-to-source reverse-mode AD into a batched zero-tape native kernel!
Takes a 2D `[N, D]` tensor `X` (where `D = (length params)`) and computes `[N, D+1]`
tensor where row `i` is `[f(X[i]), df/dp1, ..., df/dpD]` in parallel with ZERO autograd tape!
When a GPU backend (`cuda`, `mps`, or `xpu`) is active via `*gpu-codegen*`, executes directly
on the GPU in registers with zero host-device transfer; falls back to OpenMP C++17 on CPU."
  (let* ((id     (%ad-gpu-ident name))
         (gpu-be (gpu-codegen-active-backend))
         (d      (length params))
         (n-out  (+ 1 d))
         (gpu-spec
          (cond
            ((eq? gpu-be 'cuda)
             (let ((cu (ad-vjp-batch->cuda-source name params body)))
               (list 'cuda cu
                     (string-append "#include <c10/cuda/CUDAStream.h>\n"
                                    (format "extern \"C\" void lt_cuda_ad_vjp_~a(const void*, void*, int64_t, int, void*);\n" id))
                     cu)))
            ((eq? gpu-be 'mps)
             (let* ((msl (ad-vjp-batch->metal-source name params body))
                    (mm  (%ad-vjp-batch->metal-mm-source name msl)))
               (list 'mps mm
                     (format "extern \"C\" void lt_mps_ad_vjp_~a(const void*, int64_t, void*, int64_t, int64_t);\n" id)
                     msl)))
            ((eq? gpu-be 'xpu)
             (let ((sycl (ad-vjp-batch->sycl-source name params body)))
               (list 'xpu sycl
                     (string-append "#include <c10/xpu/XPUStream.h>\n"
                                    (format "extern \"C\" void lt_sycl_ad_vjp_~a(const void*, void*, int64_t, int, void*);\n" id))
                     sycl)))
            (else #f)))
         (pmap   (let lp ((i 0) (ps params) (acc '()))
                   (if (null? ps) (reverse acc)
                       (lp (+ i 1) (cdr ps) (cons (cons (car ps) (format "px[i * ~a + ~a]" d i)) acc)))))
         (core   (%ad-emit-vjp-cpp-core params body pmap "    "))
         (code   (car core))
         (val-c  (cadr core))
         (gnames (caddr core))
         (writes (string-join
                   (cons (format "    po[i * ~a + 0] = ~a;" n-out val-c)
                         (let lp ((k 1) (gs gnames) (acc '()))
                           (if (null? gs) (reverse acc)
                               (lp (+ k 1) (cdr gs)
                                   (cons (format "    po[i * ~a + ~a] = ~a;" n-out k (car gs)) acc)))))
                   "\n"))
         (gpu-dispatch
          (cond
            ((eq? gpu-be 'cuda)
             (string-append
               "  if (v_X.is_cuda()) {\n"
               "    auto dt = (v_X.scalar_type() == torch::kFloat32) ? torch::kFloat32 : torch::kFloat64;\n"
               "    auto tx = v_X.detach().to(dt).contiguous();\n"
               "    int64_t N = tx.size(0);\n"
               (format "    auto out = torch::empty({N, ~a}, tx.options());\n" n-out)
               "    void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(tx.get_device()).stream());\n"
               (format "    lt_cuda_ad_vjp_~a(tx.data_ptr(), out.data_ptr(), N, dt == torch::kFloat32 ? 0 : 1, stream);\n" id)
               "    return out;\n  }\n"))
            ((eq? gpu-be 'mps)
             (string-append
               "  if (v_X.is_mps()) {\n"
               "    auto tx = v_X.detach().to(torch::kFloat32).contiguous();\n"
               "    int64_t N = tx.size(0);\n"
               (format "    auto out = torch::empty({N, ~a}, tx.options());\n" n-out)
               (format "    lt_mps_ad_vjp_~a(tx.storage().data(), tx.storage_offset() * tx.element_size(), out.storage().mutable_data(), out.storage_offset() * out.element_size(), N);\n" id)
               "    return out;\n  }\n"))
            ((eq? gpu-be 'xpu)
             (string-append
               "  if (v_X.is_xpu()) {\n"
               "    auto dt = (v_X.scalar_type() == torch::kFloat32) ? torch::kFloat32 : torch::kFloat64;\n"
               "    auto tx = v_X.detach().to(dt).contiguous();\n"
               "    int64_t N = tx.size(0);\n"
               (format "    auto out = torch::empty({N, ~a}, tx.options());\n" n-out)
               "    void* qptr = reinterpret_cast<void*>(&c10::xpu::getCurrentXPUStream(tx.get_device()).queue());\n"
               (format "    lt_sycl_ad_vjp_~a(tx.data_ptr(), out.data_ptr(), N, dt == torch::kFloat32 ? 0 : 1, qptr);\n" id)
               "    return out;\n  }\n"))
            (else "")))
         (cbody  (string-append
                   "([&]() -> torch::Tensor {\n"
                   gpu-dispatch
                   "  auto tx = v_X.detach().to(torch::kCPU).to(torch::kFloat64).contiguous();\n"
                   "  int64_t N = tx.size(0);\n"
                   "  const double* px = tx.data_ptr<double>();\n"
                   (format "  auto out = torch::empty({N, ~a}, torch::kFloat64);\n" n-out)
                   "  double* po = out.data_ptr<double>();\n"
                   "  #pragma omp parallel for schedule(static)\n"
                   "  for (int64_t i = 0; i < N; ++i) {\n"
                   code "\n"
                   writes "\n"
                   "  }\n"
                   "  return out.to(v_X.device());\n})()")))
    (%compile-native-module-impl
      (list (list `(,name (X tensor) -> tensor)
                  '(parallel-for (%_omp_hint 0 0) (c-inline "(void)0"))
                  `(c-inline ,cbody)))
      gpu-spec)
    (eval name)))

(define (compile-native-jvp name params body)
  "Compile source-to-source forward-mode AD (JVP) into a zero-tape C++17 native function!
Takes `(p1 ... pD dp1 ... dpD)` (all `double`) and returns 1D float64 tensor `[val, JVP]`."
  (let* ((anf      (ad-anf body))
         (ssa      (car anf))
         (res-atom (cadr anf))
         (ssa-vars (%ad-ssa-all-vars ssa))
         (dparams  (map %ad-tan-sym params))
         (pmap     (append (map (lambda (p) (cons p (%c-var-ident p))) params)
                           (map (lambda (dp) (cons dp (%c-var-ident dp))) dparams))))

    (define (sym->c s)
      (let ((p (assq s pmap)))
        (if p (cdr p) (%ad-c-sym s))))

    (define (tan-of a)
      (if (symbol? a) (%ad-tan-sym a) 0.0))

    (define (emit-jvp stmts ind)
      (string-join
        (map (lambda (st)
               (if (and (pair? (cdr st)) (eq? (cadr st) 'if-branch))
                   (let ((lhs   (car st))
                         (cmp   (list-ref st 3))
                         (ca    (list-ref st 4))
                         (cb    (list-ref st 5))
                         (t-ssa (list-ref st 6))
                         (t-res (list-ref st 7))
                         (e-ssa (list-ref st 8))
                         (e-res (list-ref st 9)))
                     (string-append
                       (format "~aif (~a) {\n" ind (%ad-expr->cpp (list cmp ca cb) sym->c))
                       (emit-jvp t-ssa (string-append ind "  ")) "\n"
                       (format "~a  ~a = ~a;\n" ind (sym->c lhs) (%ad-expr->cpp t-res sym->c))
                       (format "~a  ~a = ~a;\n" ind (sym->c (%ad-tan-sym lhs)) (%ad-expr->cpp (tan-of t-res) sym->c))
                       (format "~a} else {\n" ind)
                       (emit-jvp e-ssa (string-append ind "  ")) "\n"
                       (format "~a  ~a = ~a;\n" ind (sym->c lhs) (%ad-expr->cpp e-res sym->c))
                       (format "~a  ~a = ~a;\n" ind (sym->c (%ad-tan-sym lhs)) (%ad-expr->cpp (tan-of e-res) sym->c))
                       (format "~a}" ind)))
                   (string-append
                     (format "~a~a = ~a;\n" ind (sym->c (car st)) (%ad-expr->cpp (cdr st) sym->c))
                     (format "~a~a = ~a;" ind (sym->c (%ad-tan-sym (car st)))
                             (%ad-expr->cpp (%ad-local-jvp (car st) (cdr st) tan-of) sym->c)))))
             stmts)
        "\n"))

    (let* ((decls  (string-join
                     (append
                       (map (lambda (v) (format "  double ~a = 0.0;" (sym->c v))) ssa-vars)
                       (map (lambda (v) (format "  double ~a = 0.0;" (sym->c (%ad-tan-sym v)))) ssa-vars))
                     "\n"))
           (code   (emit-jvp ssa "  "))
           (cbody  (string-append
                     "([&]() -> torch::Tensor {\n"
                     decls "\n"
                     code "\n"
                     "  auto out = torch::empty({2}, torch::kFloat64);\n"
                     "  double* pr = out.data_ptr<double>();\n"
                     (format "  pr[0] = ~a;\n" (%ad-expr->cpp res-atom sym->c))
                     (format "  pr[1] = ~a;\n" (%ad-expr->cpp (tan-of res-atom) sym->c))
                     "  return out;\n})()"))
           (sig    (append (list name)
                           (map (lambda (p) (list p 'double)) (append params dparams))
                           (list '-> 'tensor))))
      (eval `(define-native ,sig (c-inline ,cbody)))
      (eval name))))

;; ==================== 5. Ergonomic Top-Level Macros ====================

(define-macro (define-native-vjp sig body)
  "Define a zero-tape C++17 reverse-mode AD function returning `[val, df/dp1, ..., df/dpD]`.
Usage:
  (define-native-vjp (rosen-vg (x double) (y double))
    (let* ((a (- 1.0 x)) (b (- y (* x x))))
      (+ (* a a) (* 100.0 (* b b)))))"
  (let* ((fname  (car sig))
         (params (map (lambda (p) (if (pair? p) (car p) p)) (cdr sig))))
    `(compile-native-vjp ',fname ',params ',body)))

(define-macro (define-native-vjp-batch sig body)
  "Define an OpenMP batched zero-tape C++17 reverse-mode AD kernel!
Takes a `[N, D]` tensor and returns `[N, D+1]` where row `i` is `[val, df/dp1, ..., df/dpD]`.
Usage:
  (define-native-vjp-batch (rosen-batch (x double) (y double))
    (let* ((a (- 1.0 x)) (b (- y (* x x))))
      (+ (* a a) (* 100.0 (* b b)))))"
  (let* ((fname  (car sig))
         (params (map (lambda (p) (if (pair? p) (car p) p)) (cdr sig))))
    `(compile-native-vjp-batch ',fname ',params ',body)))

(define-macro (define-native-jvp sig body)
  "Define a zero-tape C++17 forward-mode AD (JVP) function!
Accepts `(p1 ... pD dp1 ... dpD)` and returns `[val, directional_deriv]`."
  (let* ((fname  (car sig))
         (params (map (lambda (p) (if (pair? p) (car p) p)) (cdr sig))))
    `(compile-native-jvp ',fname ',params ',body)))
