;; ============================================================================
;; packages/symreg/expr.scm — Homoiconic Symbolic Expression Engine
;; ============================================================================
;;
;; Mathematical expressions in LiTorch ARE native S-expressions:
;;   - Constant leaf : real number (e.g. 2.5, -1.0)
;;   - Variable leaf : symbol (e.g. 'x0, 'x1, 't)
;;   - Unary node    : '(sin e), '(cos e), '(exp e), '(log e), '(sqrt e),
;;                     '(abs e), '(sq e), '(cube e), '(neg e), '(inv e), '(tanh e)
;;   - Binary node   : '(+ a b), '(- a b), '(* a b), '(/ a b), '(pow a b)
;;
;; Features:
;;   - Deterministic seeded PRNG (`symreg-seed!`)
;;   - Vectorized, autograd-compatible PyTorch Tensor evaluation (`eval-expr`)
;;   - Algebraic simplifier & constant folder (`simplify-expr`, `snap-constants`)
;;   - Exact symbolic differentiation (`diff-expr`)
;;   - Clean infix (`expr->infix`), LaTeX (`expr->latex`), PyTorch (`expr->pytorch`),
;;     and compiled LiTorch callable (`expr->fn`) exporters.

;; ==================== Deterministic Seeded PRNG ====================

(define *sr-rng-state* 123456789)

(define (symreg-seed! s)
  "Seed the symbolic regression PRNG for reproducible runs."
  (setq *sr-rng-state* (max 1 (modulo (inexact->exact (abs (round s))) 2147483647)))
  *sr-rng-state*)

(define (%sr-rand)
  "Uniform random float in `[0.0, 1.0)` using Park-Miller MLCG."
  ;; 48271 * state mod 2147483647 (fits cleanly in 64-bit exact integer!)
  (setq *sr-rng-state* (modulo (* *sr-rng-state* 48271) 2147483647))
  (/ (* 1.0 *sr-rng-state*) 2147483647.0))

(define (%sr-randint n)
  "Uniform random integer in `0 .. n-1`."
  (if (<= n 1) 0 (min (- n 1) (inexact->exact (floor (* (%sr-rand) n))))))

(define (%sr-choice lst)
  (list-ref lst (%sr-randint (length lst))))

(define (%sr-randn)
  "Standard normal `N(0, 1)` sample via Box-Muller transform."
  (let ((u1 (max 1e-12 (%sr-rand)))
        (u2 (%sr-rand)))
    (* (sqrt (* -2.0 (log u1))) (cos (* 6.283185307179586 u2)))))

;; ==================== Operator Tables & Helpers ====================

(define *sr-unary-ops*  '(sin cos exp log sqrt abs sq cube neg inv tanh))
(define *sr-binary-ops* '(+ - * / pow))

(define (%sr-unary? op)  (and (symbol? op) (not (not (memq op *sr-unary-ops*)))))
(define (%sr-binary? op) (and (symbol? op) (not (not (memq op *sr-binary-ops*)))))

(define (%sr-parse-kw opts)
  (let ((d (make-dict)))
    (let lp ((xs opts))
      (when (and (pair? xs) (pair? (cdr xs)))
        (dict-set! d (car xs) (cadr xs))
        (lp (cddr xs))))
    d))

(define (%sr-finite? x)
  (and (number? x) (= x x) (< (abs x) 1e30)))

(define (%sr-fmt-num v)
  (let ((x (* 1.0 v)))
    (cond
      ((< (abs x) 1e-10) "0")
      ((< (abs (- x (round x))) 1e-6)
       (format "~a" (inexact->exact (round x))))
      (else
       (let ((r (/ (round (* x 10000.0)) 10000.0)))
         (format "~a" r))))))

;; ==================== Tree Inspection & Structural Utilities ====================

(define (expr-size e)
  "Return node count (complexity) of symbolic expression `e`."
  (cond
    ((not (pair? e)) 1)
    ((eq? (car e) 'const-slot) 1)
    (else (+ 1 (fold-left + 0 (map expr-size (cdr e)))))))

(define (expr-depth e)
  "Return tree depth of symbolic expression `e` (leaves have depth 0)."
  (cond
    ((not (pair? e)) 0)
    ((eq? (car e) 'const-slot) 0)
    (else (+ 1 (fold-left max 0 (map expr-depth (cdr e)))))))

(define (expr-vars e)
  "Return deduplicated list of variable symbols occurring in `e`."
  (let ((acc '()))
    (let walk ((node e))
      (cond
        ((symbol? node)
         (unless (memq node acc) (setq acc (cons node acc))))
        ((and (pair? node) (not (eq? (car node) 'const-slot)))
         (for-each walk (cdr node)))))
    (reverse acc)))

(define (expr-count-constants e)
  "Return number of numeric constant leaves in `e`."
  (cond
    ((number? e) 1)
    ((not (pair? e)) 0)
    ((eq? (car e) 'const-slot) 1)
    (else (fold-left + 0 (map expr-count-constants (cdr e))))))

(define (expr-subtrees e)
  "Return list of `(path . subtree)` for every node in `e` (path is list of 1-based child indices)."
  (let ((out '()))
    (let walk ((node e) (path '()))
      (setq out (cons (cons (reverse path) node) out))
      (when (and (pair? node) (not (eq? (car node) 'const-slot)))
        (let lp ((cs (cdr node)) (i 1))
          (when (pair? cs)
            (walk (car cs) (cons i path))
            (lp (cdr cs) (+ i 1))))))
    (reverse out)))

(define (expr-replace-at e path replacement)
  "Return copy of `e` with node at `path` replaced by `replacement`."
  (if (null? path)
      replacement
      (let ((idx (car path)) (rest-p (cdr path)))
        (cons (car e)
              (let lp ((cs (cdr e)) (i 1) (acc '()))
                (if (null? cs)
                    (reverse acc)
                    (lp (cdr cs) (+ i 1)
                        (cons (if (= i idx)
                                  (expr-replace-at (car cs) rest-p replacement)
                                  (car cs))
                              acc))))))))

;; ==================== Vectorized Autograd-Safe PyTorch Evaluator ====================

(define (%sr-make-var-env X var-names)
  "Build dict mapping each variable symbol in `var-names` to a 1D `[N]` float64 PyTorch Tensor."
  (let* ((Xt   (if (tensor? X) (tensor-to (X 'detach) 'float64) (tensor X 'dtype 'float64)))
         (Xt2  (if (= (Xt 'ndim) 1) (Xt 'view (list (car (Xt 'shape)) 1)) Xt))
         (D    (cadr (Xt2 'shape)))
         (names (or var-names
                    (let lp ((i 0) (a '()))
                      (if (>= i D) (reverse a)
                          (lp (+ i 1) (cons (string->symbol (format "x~a" i)) a))))))
         (env  (make-dict)))
    (for* (j 0 D)
      (let* ((col (tensor-index-select Xt2 1 (tensor (list j) 'dtype 'int64)))
             (v1d (col 'reshape (list (car (Xt2 'shape))))))
        (dict-set! env (list-ref names j) v1d)))
    (cons env names)))

(define (%sr-ensure-tensor val ref-t)
  "Broadcast scalar number or 0D tensor to match `ref-t`'s shape `[N]` (preserving autograd!)."
  (cond
    ((tensor? val)
     (if (= (val 'ndim) 0)
         (* (tensor-ones (ref-t 'shape) 'dtype 'float64) val)
         val))
    ((number? val)
     (tensor-full (ref-t 'shape) (* 1.0 val) 'dtype 'float64))
    (else (error "eval-expr: unexpected value" val))))

(define (%sr-safe-div a b)
  ;; Smoothly protected division keeping autograd gradients well-behaved away from 0
  (let* ((eps   1e-6)
         (ones  (tensor-ones (b 'shape) 'dtype 'float64))
         (small (< (tensor-abs b) eps))
         (sgn   (tensor-where (< b 0.0) (- ones) ones))
         (b-ok  (tensor-where small (* sgn eps) b)))
    (/ a b-ok)))

(define (eval-expr e var-env . rest)
  "Evaluate symbolic expression `e` vectorized over PyTorch Tensor dict `var-env`!
Optional args: `[const-tensor]` (1D tensor for `'(const-slot i)` nodes, preserving `requires_grad`!) and `[safe?]` (default `#t`).
Returns a `[N]` float64 PyTorch Tensor."
  (let* ((c-vec (if (and (pair? rest) (car rest)) (car rest) #f))
         (safe? (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #t))
         (ref-t (let ((ks (dict-keys var-env)))
                  (if (pair? ks) (dict-ref var-env (car ks)) (tensor '(0.0) 'dtype 'float64)))))
    (let ev ((node e))
      (cond
        ((number? node)
         (tensor-full (ref-t 'shape) (* 1.0 node) 'dtype 'float64))
        ((symbol? node)
         (if (dict-has? var-env node)
             (dict-ref var-env node)
             (error "eval-expr: unbound variable" node)))
        ((and (pair? node) (eq? (car node) 'const-slot))
         (let* ((idx (cadr node))
                (sc  (c-vec [idx])))
           (* (tensor-ones (ref-t 'shape) 'dtype 'float64) sc)))
        ((pair? node)
         (let ((op (car node)))
           (cond
             ;; Binary operators
             ((eq? op '+) (+ (ev (cadr node)) (ev (caddr node))))
             ((eq? op '-) (- (ev (cadr node)) (ev (caddr node))))
             ((eq? op '*) (* (ev (cadr node)) (ev (caddr node))))
             ((eq? op '/)
              (let ((a (ev (cadr node))) (b (ev (caddr node))))
                (if safe? (%sr-safe-div a b) (/ a b))))
             ((eq? op 'pow)
              (let ((a (ev (cadr node))) (b (ev (caddr node))))
                (if safe?
                    (let* ((base (+ (tensor-abs a) 1e-6))
                           (ex   (tensor-clamp b -4.0 4.0)))
                      (tensor-exp (tensor-clamp (* ex (tensor-log base)) -20.0 20.0)))
                    (tensor-pow a b))))
             ;; Unary operators
             ((eq? op 'sin)  (tensor-sin (ev (cadr node))))
             ((eq? op 'cos)  (tensor-cos (ev (cadr node))))
             ((eq? op 'tanh) (tensor-tanh (ev (cadr node))))
             ((eq? op 'abs)  (tensor-abs (ev (cadr node))))
             ((eq? op 'neg)  (- (ev (cadr node))))
             ((eq? op 'sq)   (let ((u (ev (cadr node)))) (* u u)))
             ((eq? op 'cube) (let ((u (ev (cadr node)))) (* u u u)))
             ((eq? op 'inv)
              (let ((u (ev (cadr node))))
                (if safe? (%sr-safe-div (tensor-ones (ref-t 'shape) 'dtype 'float64) u)
                          (/ 1.0 u))))
             ((eq? op 'exp)
              (let ((u (ev (cadr node))))
                (tensor-exp (if safe? (tensor-clamp u -20.0 20.0) u))))
             ((eq? op 'log)
              (let ((u (ev (cadr node))))
                (tensor-log (if safe? (+ (tensor-abs u) 1e-6) u))))
             ((eq? op 'sqrt)
              (let ((u (ev (cadr node))))
                (tensor-sqrt (if safe? (+ (tensor-abs u) 1e-8) u))))
             (else (error "eval-expr: unknown operator" op)))))
        (else (error "eval-expr: invalid AST node" node))))))

;; ==================== Algebraic Simplifier & Constant Folding ====================

(define (%sr-eval-const-unary op a)
  (let ((res
         (cond
           ((eq? op 'sin)  (sin a))
           ((eq? op 'cos)  (cos a))
           ((eq? op 'tanh) (let ((e2 (exp (max -20.0 (min 20.0 (* 2.0 a)))))) (/ (- e2 1.0) (+ e2 1.0))))
           ((eq? op 'abs)  (abs a))
           ((eq? op 'neg)  (- a))
           ((eq? op 'sq)   (* a a))
           ((eq? op 'cube) (* a a a))
           ((eq? op 'inv)  (if (< (abs a) 1e-6) (/ 1.0 1e-6) (/ 1.0 a)))
           ((eq? op 'exp)  (exp (max -20.0 (min 20.0 a))))
           ((eq? op 'log)  (log (+ (abs a) 1e-6)))
           ((eq? op 'sqrt) (sqrt (+ (abs a) 1e-8)))
           (else #f))))
    (if (%sr-finite? res) res #f)))

(define (%sr-eval-const-binary op a b)
  (let ((res
         (cond
           ((eq? op '+) (+ a b))
           ((eq? op '-) (- a b))
           ((eq? op '*) (* a b))
           ((eq? op '/) (if (< (abs b) 1e-6) #f (/ a b)))
           ((eq? op 'pow) (exp (max -20.0 (min 20.0 (* (max -4.0 (min 4.0 b)) (log (+ (abs a) 1e-6)))))))
           (else #f))))
    (if (%sr-finite? res) res #f)))

(define (%sr-zero? e) (and (number? e) (< (abs e) 1e-9)))
(define (%sr-one?  e) (and (number? e) (< (abs (- e 1.0)) 1e-9)))
(define (%sr-mone? e) (and (number? e) (< (abs (+ e 1.0)) 1e-9)))

(define (%sr-simplify-once e)
  (cond
    ((number? e) (if (< (abs e) 1e-11) 0.0 (* 1.0 e)))
    ((not (pair? e)) e)
    ((eq? (car e) 'const-slot) e)
    ;; Unary operators
    ((= (length e) 2)
     (let ((op (car e)) (a (%sr-simplify-once (cadr e))))
       (cond
         ((number? a) (or (%sr-eval-const-unary op a) (list op a)))
         ((and (eq? op 'neg) (pair? a) (eq? (car a) 'neg)) (cadr a))
         ((and (eq? op 'inv) (pair? a) (eq? (car a) 'inv)) (cadr a))
         ((and (eq? op 'abs) (pair? a) (memq (car a) '(abs sq exp sqrt))) a)
         ((and (eq? op 'sq)  (pair? a) (eq? (car a) 'neg)) (list 'sq (cadr a)))
         ((and (eq? op 'sq)  (pair? a) (eq? (car a) 'abs)) (list 'sq (cadr a)))
         ((and (eq? op 'sq)  (pair? a) (eq? (car a) '*) (number? (cadr a)))
          (list '* (* (cadr a) (cadr a)) (list 'sq (caddr a))))
         ((and (eq? op 'cos) (pair? a) (eq? (car a) 'neg)) (list 'cos (cadr a)))
         ((and (eq? op 'sin) (pair? a) (eq? (car a) 'neg)) (list 'neg (list 'sin (cadr a))))
         ((and (eq? op 'exp) (pair? a) (eq? (car a) 'log)) (list 'abs (cadr a)))
         (else (list op a)))))
    ;; Binary operators
    ((= (length e) 3)
     (let ((op (car e))
           (a  (%sr-simplify-once (cadr e)))
           (b  (%sr-simplify-once (caddr e))))
       (cond
         ;; Constant folding
         ((and (number? a) (number? b))
          (or (%sr-eval-const-binary op a b) (list op a b)))
         ;; Addition rules
         ((eq? op '+)
          (cond
            ((%sr-zero? a) b)
            ((%sr-zero? b) a)
            ((equal? a b)  (list '* 2.0 a))
            ((and (pair? b) (eq? (car b) 'neg) (equal? a (cadr b))) 0.0)
            ((and (pair? a) (eq? (car a) 'neg) (equal? (cadr a) b)) 0.0)
            ;; Put numeric constant on left, and merge nested constants
            ((and (number? b) (not (number? a))) (list '+ b a))
            ((and (number? a) (pair? b) (eq? (car b) '+) (number? (cadr b)))
             (list '+ (+ a (cadr b)) (caddr b)))
            ;; Collect like linear terms: (+ (* c1 e) e) -> (* (+ c1 1) e), (+ (* c1 e) (* c2 e)) -> (* (+ c1 c2) e)
            ((and (pair? a) (eq? (car a) '*) (number? (cadr a)) (equal? (caddr a) b))
             (list '* (+ (cadr a) 1.0) b))
            ((and (pair? b) (eq? (car b) '*) (number? (cadr b)) (equal? (caddr b) a))
             (list '* (+ (cadr b) 1.0) a))
            ((and (pair? a) (eq? (car a) '*) (number? (cadr a))
                  (pair? b) (eq? (car b) '*) (number? (cadr b))
                  (equal? (caddr a) (caddr b)))
             (list '* (+ (cadr a) (cadr b)) (caddr a)))
            (else (list '+ a b))))
         ;; Subtraction rules
         ((eq? op '-)
          (cond
            ((%sr-zero? b) a)
            ((%sr-zero? a) (list 'neg b))
            ((equal? a b)  0.0)
            ((and (number? b) (< b 0.0)) (list '+ (- b) a))
            ((and (pair? b) (eq? (car b) 'neg)) (list '+ a (cadr b)))
            (else (list '- a b))))
         ;; Multiplication rules
         ((eq? op '*)
          (cond
            ((or (%sr-zero? a) (%sr-zero? b)) 0.0)
            ((%sr-one? a) b)
            ((%sr-one? b) a)
            ((%sr-mone? a) (list 'neg b))
            ((%sr-mone? b) (list 'neg a))
            ((equal? a b) (list 'sq a))
            ;; Put numeric constant on left and merge nested constants
            ((and (number? b) (not (number? a))) (list '* b a))
            ((and (number? a) (pair? b) (eq? (car b) '*) (number? (cadr b)))
             (list '* (* a (cadr b)) (caddr b)))
            ((and (number? a) (pair? b) (eq? (car b) 'neg))
             (list '* (- a) (cadr b)))
            ((and (pair? a) (eq? (car a) 'neg) (pair? b) (eq? (car b) 'neg))
             (list '* (cadr a) (cadr b)))
            ((and (pair? a) (eq? (car a) '*) (number? (cadr a))
                  (pair? b) (eq? (car b) '*) (number? (cadr b)))
             (list '* (* (cadr a) (cadr b)) (list '* (caddr a) (caddr b))))
            ((and (pair? a) (eq? (car a) '*) (number? (cadr a)))
             (list '* (cadr a) (list '* (caddr a) b)))
            ((and (pair? b) (eq? (car b) '*) (number? (cadr b)))
             (list '* (cadr b) (list '* a (caddr b))))
            (else (list '* a b))))
         ;; Division rules
         ((eq? op '/)
          (cond
            ((%sr-zero? a) 0.0)
            ((%sr-one? b) a)
            ((%sr-mone? b) (list 'neg a))
            ((equal? a b) 1.0)
            ((and (number? b) (> (abs b) 1e-6)) (list '* (/ 1.0 b) a))
            (else (list '/ a b))))
         ;; Power rules
         ((eq? op 'pow)
          (cond
            ((%sr-zero? b) 1.0)
            ((%sr-one? b)  a)
            ((and (number? b) (< (abs (- b 2.0)) 1e-8)) (list 'sq a))
            ((and (number? b) (< (abs (- b 3.0)) 1e-8)) (list 'cube a))
            (else (list 'pow a b))))
         (else (list op a b)))))
    (else e)))

(define (simplify-expr e)
  "Algebraically simplify symbolic S-expression `e` to a fixed point (constant folding, identity & cancellation rules)."
  (let lp ((cur e) (iter 0))
    (let ((nxt (%sr-simplify-once cur)))
      (if (or (equal? nxt cur) (>= iter 8))
          nxt
          (lp nxt (+ iter 1))))))

(define (snap-constants e . rest)
  "Snap near-zero and near-integer/half-integer constants within `tol` (default `1e-3`) and re-simplify!"
  (let ((tol (if (pair? rest) (car rest) 1e-3)))
    (define (snap-num x)
      (let* ((r1 (round x))
             (r2 (/ (round (* 2.0 x)) 2.0)))
        (cond
          ((< (abs x) tol) 0.0)
          ((< (abs (- x r1)) tol) (* 1.0 r1))
          ((< (abs (- x r2)) (* 0.5 tol)) (* 1.0 r2))
          (else x))))
    (simplify-expr
      (let walk ((node e))
        (cond
          ((number? node) (snap-num node))
          ((pair? node)   (cons (car node) (map walk (cdr node))))
          (else node))))))

;; ==================== Symbolic Differentiation ====================

(define (diff-expr e var)
  "Compute exact analytical derivative `d(e)/d(var)` and simplify the resulting S-expression!"
  (define (d node)
    (cond
      ((number? node) 0.0)
      ((symbol? node) (if (eq? node var) 1.0 0.0))
      ((not (pair? node)) 0.0)
      (else
       (let ((op (car node)))
         (cond
           ((eq? op '+) (list '+ (d (cadr node)) (d (caddr node))))
           ((eq? op '-) (list '- (d (cadr node)) (d (caddr node))))
           ((eq? op '*)
            (let ((u (cadr node)) (v (caddr node)))
              (list '+ (list '* (d u) v) (list '* u (d v)))))
           ((eq? op '/)
            (let ((u (cadr node)) (v (caddr node)))
              (list '/ (list '- (list '* (d u) v) (list '* u (d v))) (list 'sq v))))
           ((eq? op 'neg)  (list 'neg (d (cadr node))))
           ((eq? op 'sq)   (let ((u (cadr node))) (list '* (list '* 2.0 u) (d u))))
           ((eq? op 'cube) (let ((u (cadr node))) (list '* (list '* 3.0 (list 'sq u)) (d u))))
           ((eq? op 'inv)  (let ((u (cadr node))) (list 'neg (list '/ (d u) (list 'sq u)))))
           ((eq? op 'sin)  (let ((u (cadr node))) (list '* (list 'cos u) (d u))))
           ((eq? op 'cos)  (let ((u (cadr node))) (list '* (list 'neg (list 'sin u)) (d u))))
           ((eq? op 'exp)  (let ((u (cadr node))) (list '* (list 'exp u) (d u))))
           ((eq? op 'log)  (let ((u (cadr node))) (list '/ (d u) u)))
           ((eq? op 'sqrt) (let ((u (cadr node))) (list '/ (d u) (list '* 2.0 (list 'sqrt u)))))
           ((eq? op 'tanh) (let ((u (cadr node))) (list '* (list '- 1.0 (list 'sq (list 'tanh u))) (d u))))
           ((eq? op 'pow)
            (let ((u (cadr node)) (v (caddr node)))
              (if (number? v)
                  (list '* (list '* v (list 'pow u (- v 1.0))) (d u))
                  (list '* node (list '+ (list '* (d v) (list 'log u)) (list '* v (list '/ (d u) u)))))))
           (else 0.0))))))
  (simplify-expr (d e)))

;; ==================== Infix, LaTeX, PyTorch & Callable Exporters ====================

(define (%sr-prec e)
  (if (not (pair? e)) 10
      (let ((op (car e)))
        (cond ((memq op '(+ -)) 1)
              ((memq op '(* /)) 2)
              ((eq? op 'neg)    3)
              ((memq op '(pow sq cube)) 4)
              (else 9)))))

(define (expr->infix e)
  "Format symbolic S-expression `e` as clean human-readable infix math (e.g. `2.5*sin(x0) + x1^2`)."
  (define (wrap child parent-prec right-noncomm?)
    (let ((s (expr->infix child)) (cp (%sr-prec child)))
      (if (or (< cp parent-prec) (and right-noncomm? (= cp parent-prec)))
          (string-append "(" s ")")
          s)))
  (cond
    ((number? e) (%sr-fmt-num e))
    ((symbol? e) (symbol->string e))
    ((not (pair? e)) (format "~a" e))
    (else
     (let ((op (car e)))
       (cond
         ((eq? op '+)
          (let ((b (caddr e)))
            (cond
              ((and (pair? b) (eq? (car b) 'neg))
               (string-append (wrap (cadr e) 1 #f) " - " (wrap (cadr b) 1 #t)))
              ((and (number? b) (< b 0.0))
               (string-append (wrap (cadr e) 1 #f) " - " (%sr-fmt-num (- b))))
              ((and (pair? b) (eq? (car b) '*) (number? (cadr b)) (< (cadr b) 0.0))
               (let ((pos-b (simplify-expr (list '* (- (cadr b)) (caddr b)))))
                 (string-append (wrap (cadr e) 1 #f) " - " (wrap pos-b 1 #t))))
              (else
               (string-append (wrap (cadr e) 1 #f) " + " (wrap b 1 #f))))))
         ((eq? op '-)   (string-append (wrap (cadr e) 1 #f) " - " (wrap (caddr e) 1 #t)))
         ((eq? op '*)   (string-append (wrap (cadr e) 2 #f) "*"   (wrap (caddr e) 2 #f)))
         ((eq? op '/)   (string-append (wrap (cadr e) 2 #f) "/"   (wrap (caddr e) 2 #t)))
         ((eq? op 'pow) (string-append (wrap (cadr e) 4 #t) "^"   (wrap (caddr e) 4 #t)))
         ((eq? op 'sq)  (string-append (wrap (cadr e) 4 #t) "^2"))
         ((eq? op 'cube)(string-append (wrap (cadr e) 4 #t) "^3"))
         ((eq? op 'neg) (string-append "-" (wrap (cadr e) 3 #f)))
         ((eq? op 'inv) (string-append "1/" (wrap (cadr e) 2 #t)))
         (else          (format "~a(~a)" op (expr->infix (cadr e)))))))))

(define (expr->latex e)
  "Format symbolic S-expression `e` as publication-ready LaTeX!"
  (define (wrap child parent-prec right-noncomm?)
    (let ((s (expr->latex child)) (cp (%sr-prec child)))
      (if (or (< cp parent-prec) (and right-noncomm? (= cp parent-prec)))
          (string-append "\\left(" s "\\right)")
          s)))
  (define (fmt-sym sym)
    (let* ((s (symbol->string sym)) (n (string-length s)))
      ;; Format x0 -> x_0 nicely
      (if (and (>= n 2)
               (memq (string-ref s (- n 1)) '(#\0 #\1 #\2 #\3 #\4 #\5 #\6 #\7 #\8 #\9)))
          (string-append (substring s 0 (- n 1)) "_" (substring s (- n 1) n))
          s)))
  (cond
    ((number? e) (%sr-fmt-num e))
    ((symbol? e) (fmt-sym e))
    ((not (pair? e)) (format "~a" e))
    (else
     (let ((op (car e)))
       (cond
         ((eq? op '+)   (string-append (wrap (cadr e) 1 #f) " + " (wrap (caddr e) 1 #f)))
         ((eq? op '-)   (string-append (wrap (cadr e) 1 #f) " - " (wrap (caddr e) 1 #t)))
         ((eq? op '*)   (string-append (wrap (cadr e) 2 #f) " \\cdot " (wrap (caddr e) 2 #f)))
         ((eq? op '/)   (format "\\frac{~a}{~a}" (expr->latex (cadr e)) (expr->latex (caddr e))))
         ((eq? op 'inv) (format "\\frac{1}{~a}" (expr->latex (cadr e))))
         ((eq? op 'sq)  (format "{~a}^2" (wrap (cadr e) 4 #t)))
         ((eq? op 'cube)(format "{~a}^3" (wrap (cadr e) 4 #t)))
         ((eq? op 'pow) (format "{~a}^{~a}" (wrap (cadr e) 4 #t) (expr->latex (caddr e))))
         ((eq? op 'sqrt)(format "\\sqrt{~a}" (expr->latex (cadr e))))
         ((eq? op 'abs) (format "\\left|~a\\right|" (expr->latex (cadr e))))
         ((eq? op 'neg) (string-append "-" (wrap (cadr e) 3 #f)))
         ((memq op '(sin cos exp log tanh))
          (format "\\~a\\left(~a\\right)" op (expr->latex (cadr e))))
         (else (format "\\mathrm{~a}\\left(~a\\right)" op (expr->latex (cadr e)))))))))

(define (expr->pytorch e)
  "Format symbolic S-expression `e` as a Python/PyTorch expression string."
  (cond
    ((number? e) (%sr-fmt-num e))
    ((symbol? e) (symbol->string e))
    ((not (pair? e)) (format "~a" e))
    (else
     (let ((op (car e)))
       (cond
         ((eq? op '+)   (format "(~a + ~a)" (expr->pytorch (cadr e)) (expr->pytorch (caddr e))))
         ((eq? op '-)   (format "(~a - ~a)" (expr->pytorch (cadr e)) (expr->pytorch (caddr e))))
         ((eq? op '*)   (format "(~a * ~a)" (expr->pytorch (cadr e)) (expr->pytorch (caddr e))))
         ((eq? op '/)   (format "(~a / ~a)" (expr->pytorch (cadr e)) (expr->pytorch (caddr e))))
         ((eq? op 'pow) (format "(~a ** ~a)" (expr->pytorch (cadr e)) (expr->pytorch (caddr e))))
         ((eq? op 'sq)  (format "(~a ** 2)" (expr->pytorch (cadr e))))
         ((eq? op 'cube)(format "(~a ** 3)" (expr->pytorch (cadr e))))
         ((eq? op 'neg) (format "(-~a)" (expr->pytorch (cadr e))))
         ((eq? op 'inv) (format "(1.0 / ~a)" (expr->pytorch (cadr e))))
         ((memq op '(sin cos exp log sqrt abs tanh))
          (format "torch.~a(~a)" op (expr->pytorch (cadr e))))
         (else (format "~a(~a)" op (expr->pytorch (cadr e)))))))))

(define (expr->fn e var-names)
  "Compile symbolic S-expression `e` into a fast callable LiTorch function accepting a `[N, D]` (or `[N]`) PyTorch Tensor!"
  (lambda (X)
    (let* ((env-pair (%sr-make-var-env X var-names))
           (env      (car env-pair)))
      (eval-expr e env #f #t))))
