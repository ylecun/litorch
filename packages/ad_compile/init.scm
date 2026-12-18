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

(define (compile-native-vjp-batch name params body)
  "Compile source-to-source reverse-mode AD into a batched OpenMP C++17 native kernel!
Takes a 2D `[N, D]` tensor `X` (where `D = (length params)`) and computes `[N, D+1]` float64
tensor where row `i` is `[f(X[i]), df/dp1, ..., df/dpD]` in parallel with ZERO autograd tape!"
  (let* ((d      (length params))
         (pmap   (let lp ((i 0) (ps params) (acc '()))
                   (if (null? ps) (reverse acc)
                       (lp (+ i 1) (cdr ps) (cons (cons (car ps) (format "px[i * ~a + ~a]" d i)) acc)))))
         (core   (%ad-emit-vjp-cpp-core params body pmap "    "))
         (code   (car core))
         (val-c  (cadr core))
         (gnames (caddr core))
         (n-out  (+ 1 d))
         (writes (string-join
                   (cons (format "    po[i * ~a + 0] = ~a;" n-out val-c)
                         (let lp ((k 1) (gs gnames) (acc '()))
                           (if (null? gs) (reverse acc)
                               (lp (+ k 1) (cdr gs)
                                   (cons (format "    po[i * ~a + ~a] = ~a;" n-out k (car gs)) acc)))))
                   "\n"))
         (cbody  (string-append
                   "([&]() -> torch::Tensor {\n"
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
    (eval `(define-native (,name (X tensor) -> tensor)
             (parallel-for (%_omp_hint 0 0) (c-inline "(void)0"))
             (c-inline ,cbody)))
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
