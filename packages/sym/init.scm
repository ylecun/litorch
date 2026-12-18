;; ============================================================================
;; lib/sym.scm — Symbolic Algebra, Calculus & Auto-Compiled Native C++17 Kernels
;; ============================================================================
;;
;; Showcases LiTorch's homoiconicity + inline C++17:
;;   - Symbolic differentiation (`sym-diff`, `sym-grad`, `sym-jacobian`, `sym-hessian`)
;;   - Algebraic simplifier (`sym-simplify`), Taylor series (`sym-taylor`), LaTeX (`sym->latex`)
;;   - Homoiconic codegen:
;;       (sym->lambda expr vars)               ; live Scheme/Tensor closure
;;       (sym->native-scalar 'fn expr vars)    ; JIT-compiled C++17 scalar function
;;       (sym->native-tensor 'fn expr vars)    ; fused OpenMP C++17 elementwise Tensor kernel
;;       (sym->native-autograd 'fn expr vars)  ; fused C++17 PyTorch autograd kernel with
;;                                             ; symbolically derived analytical backward pass!

(import "match")

;; ==================== 1. Helpers & Normalization ====================

(define (%sym-num? x) (number? x))
(define (%sym-zero? x) (and (number? x) (= x 0)))
(define (%sym-one? x)  (and (number? x) (= x 1)))
(define (%sym-neg1? x) (and (number? x) (= x -1)))

(define (%sym-binarize expr)
  "Normalize n-ary `+`, `*`, `-` into canonical binary/unary S-expressions."
  (if (not (pair? expr))
      expr
      (let ((op (car expr))
            (xs (map %sym-binarize (cdr expr))))
        (cond
          ((eq? op '+)
           (cond ((null? xs) 0)
                 ((null? (cdr xs)) (car xs))
                 (else (let loop ((r (cdr xs)) (acc (car xs)))
                         (if (null? r) acc (loop (cdr r) (list '+ acc (car r))))))))
          ((eq? op '*)
           (cond ((null? xs) 1)
                 ((null? (cdr xs)) (car xs))
                 (else (let loop ((r (cdr xs)) (acc (car xs)))
                         (if (null? r) acc (loop (cdr r) (list '* acc (car r))))))))
          ((eq? op '-)
           (cond ((null? xs) 0)
                 ((null? (cdr xs)) (list '- (car xs)))
                 (else (let loop ((r (cdr xs)) (acc (car xs)))
                         (if (null? r) acc (loop (cdr r) (list '- acc (car r))))))))
          ((eq? op '**) (cons 'expt xs))
          (else (cons op xs))))))

;; ==================== 2. Algebraic Simplifier ====================

(define (%sym-simp-step e)
  (match e
    ((? number? n) n)
    ((? symbol? s) s)

    ;; Unary negation
    (('- a)
     (let ((sa (%sym-simp-step a)))
       (match sa
         ((? number? n) (- n))
         (('- x) x)
         (('* (? number? n) x) (%sym-simp-step (list '* (- n) x)))
         (_ (list '- sa)))))

    ;; Addition
    (('+ a b)
     (let ((sa (%sym-simp-step a))
           (sb (%sym-simp-step b)))
       (cond
         ((and (number? sa) (number? sb)) (+ sa sb))
         ((%sym-zero? sa) sb)
         ((%sym-zero? sb) sa)
         ((equal? sa sb) (%sym-simp-step (list '* 2 sa)))
         ((and (pair? sb) (eq? (car sb) '-) (= (length sb) 2) (equal? sa (cadr sb))) 0)
         ((and (pair? sa) (eq? (car sa) '-) (= (length sa) 2) (equal? (cadr sa) sb)) 0)
         ((and (number? sb) (pair? sa) (eq? (car sa) '+) (number? (caddr sa)))
          (%sym-simp-step (list '+ (cadr sa) (+ (caddr sa) sb))))
         ((and (number? sa) (not (number? sb))) (list '+ sb sa))
         (else (list '+ sa sb)))))

    ;; Subtraction
    (('- a b)
     (let ((sa (%sym-simp-step a))
           (sb (%sym-simp-step b)))
       (cond
         ((and (number? sa) (number? sb)) (- sa sb))
         ((%sym-zero? sb) sa)
         ((%sym-zero? sa) (%sym-simp-step (list '- sb)))
         ((equal? sa sb) 0)
         ((and (pair? sb) (eq? (car sb) '-) (= (length sb) 2))
          (%sym-simp-step (list '+ sa (cadr sb))))
         (else (list '- sa sb)))))

    ;; Multiplication
    (('* a b)
     (let ((sa (%sym-simp-step a))
           (sb (%sym-simp-step b)))
       (cond
         ((and (number? sa) (number? sb)) (* sa sb))
         ((or (%sym-zero? sa) (%sym-zero? sb)) 0)
         ((%sym-one? sa) sb)
         ((%sym-one? sb) sa)
         ((%sym-neg1? sa) (%sym-simp-step (list '- sb)))
         ((%sym-neg1? sb) (%sym-simp-step (list '- sa)))
         ((and (number? sb) (not (number? sa)))
          (%sym-simp-step (list '* sb sa)))
         ((and (number? sa) (pair? sb) (eq? (car sb) '*) (number? (cadr sb)))
          (%sym-simp-step (list '* (* sa (cadr sb)) (caddr sb))))
         ((and (pair? sa) (eq? (car sa) '-) (= (length sa) 2))
          (%sym-simp-step (list '- (list '* (cadr sa) sb))))
         ((and (pair? sb) (eq? (car sb) '-) (= (length sb) 2))
          (%sym-simp-step (list '- (list '* sa (cadr sb)))))
         (else (list '* sa sb)))))

    ;; Division
    (('/ a b)
     (let ((sa (%sym-simp-step a))
           (sb (%sym-simp-step b)))
       (cond
         ((%sym-zero? sa) 0)
         ((%sym-one? sb) sa)
         ((%sym-neg1? sb) (%sym-simp-step (list '- sa)))
         ((and (number? sa) (number? sb) (not (= sb 0))) (/ (* 1.0 sa) (* 1.0 sb)))
         ((equal? sa sb) 1)
         (else (list '/ sa sb)))))

    ;; Power
    (('expt a b)
     (let ((sa (%sym-simp-step a))
           (sb (%sym-simp-step b)))
       (cond
         ((%sym-zero? sb) 1)
         ((%sym-one? sb) sa)
         ((%sym-zero? sa) 0)
         ((%sym-one? sa) 1)
         ((and (number? sa) (number? sb)) (** sa sb))
         ((and (pair? sa) (eq? (car sa) 'expt))
          (%sym-simp-step (list 'expt (cadr sa) (list '* (caddr sa) sb))))
         (else (list 'expt sa sb)))))

    ;; Elementary transcendental identities
    (('exp a)
     (let ((sa (%sym-simp-step a)))
       (cond ((%sym-zero? sa) 1)
             ((number? sa) (exp sa))
             ((and (pair? sa) (eq? (car sa) 'log)) (cadr sa))
             (else (list 'exp sa)))))
    (('log a)
     (let ((sa (%sym-simp-step a)))
       (cond ((%sym-one? sa) 0)
             ((and (number? sa) (> sa 0)) (log sa))
             ((and (pair? sa) (eq? (car sa) 'exp)) (cadr sa))
             (else (list 'log sa)))))
    (('sqrt a)
     (let ((sa (%sym-simp-step a)))
       (cond ((%sym-zero? sa) 0)
             ((%sym-one? sa) 1)
             ((and (number? sa) (>= sa 0)) (sqrt sa))
             (else (list 'sqrt sa)))))
    (('sin a)
     (let ((sa (%sym-simp-step a)))
       (cond ((%sym-zero? sa) 0)
             ((number? sa) (sin sa))
             (else (list 'sin sa)))))
    (('cos a)
     (let ((sa (%sym-simp-step a)))
       (cond ((%sym-zero? sa) 1)
             ((number? sa) (cos sa))
             (else (list 'cos sa)))))
    (('tanh a)
     (let ((sa (%sym-simp-step a)))
       (cond ((%sym-zero? sa) 0)
             ((number? sa) (tanh sa))
             (else (list 'tanh sa)))))
    ((op . args)
     (cons op (map %sym-simp-step args)))))

(define (sym-simplify expr)
  "Algebraically simplify symbolic S-expression `expr` to a fixed point."
  (let loop ((cur (%sym-binarize expr)) (k 0))
    (if (>= k 12)
        cur
        (let ((nxt (%sym-simp-step cur)))
          (if (equal? nxt cur) cur (loop nxt (+ k 1)))))))

;; ==================== 3. Symbolic Differentiation & Vector Calculus ====================

(define (%sym-diff-raw expr var)
  (match expr
    ((? number? _) 0)
    ((? symbol? s) (if (eq? s var) 1 0))

    (('- u)       (list '- (%sym-diff-raw u var)))
    (('+ u v)     (list '+ (%sym-diff-raw u var) (%sym-diff-raw v var)))
    (('- u v)     (list '- (%sym-diff-raw u var) (%sym-diff-raw v var)))
    (('* u v)     (list '+ (list '* (%sym-diff-raw u var) v)
                           (list '* u (%sym-diff-raw v var))))
    (('/ u v)     (list '/ (list '- (list '* (%sym-diff-raw u var) v)
                                    (list '* u (%sym-diff-raw v var)))
                           (list 'expt v 2)))
    (('expt u n) (when (number? n))
     (list '* n (list '* (list 'expt u (- n 1)) (%sym-diff-raw u var))))
    (('expt u v)
     ;; d/dx (u^v) = u^v * (v' * log(u) + v * u'/u)
     (list '* (list 'expt u v)
              (list '+ (list '* (%sym-diff-raw v var) (list 'log u))
                       (list '* v (list '/ (%sym-diff-raw u var) u)))))

    (('exp u)     (list '* (list 'exp u) (%sym-diff-raw u var)))
    (('log u)     (list '/ (%sym-diff-raw u var) u))
    (('sqrt u)    (list '/ (%sym-diff-raw u var) (list '* 2 (list 'sqrt u))))
    (('sin u)     (list '* (list 'cos u) (%sym-diff-raw u var)))
    (('cos u)     (list '* (list '- (list 'sin u)) (%sym-diff-raw u var)))
    (('tan u)     (list '/ (%sym-diff-raw u var) (list 'expt (list 'cos u) 2)))
    (('sinh u)    (list '* (list 'cosh u) (%sym-diff-raw u var)))
    (('cosh u)    (list '* (list 'sinh u) (%sym-diff-raw u var)))
    (('tanh u)    (list '* (list '- 1 (list 'expt (list 'tanh u) 2)) (%sym-diff-raw u var)))
    (('sigmoid u)
     (let ((s (list 'sigmoid u)))
       (list '* (list '* s (list '- 1 s)) (%sym-diff-raw u var))))
    (('softplus u)
     (list '* (list 'sigmoid u) (%sym-diff-raw u var)))
    (('relu u)
     (list '* (list 'step u) (%sym-diff-raw u var)))
    (('abs u)
     (list '* (list 'sign u) (%sym-diff-raw u var)))
    (_ (error "sym-diff: unsupported symbolic form:" expr))))

(define (sym-diff expr var . rest)
  "Symbolically differentiate `expr` with respect to `var` (optional `[order=1]`) and simplify."
  (let ((order (if (pair? rest) (car rest) 1)))
    (let loop ((k order) (cur (sym-simplify expr)))
      (if (<= k 0)
          cur
          (loop (- k 1) (sym-simplify (%sym-diff-raw cur var)))))))

(define (sym-grad expr vars)
  "Compute symbolic gradient list `(df/dv1 df/dv2 ...)` for scalar `expr` w.r.t. `vars`."
  (map (lambda (v) (sym-diff expr v)) vars))

(define (sym-jacobian exprs vars)
  "Compute symbolic Jacobian matrix `J[i][j] = d(exprs[i])/d(vars[j])`."
  (map (lambda (e) (sym-grad e vars)) exprs))

(define (sym-hessian expr vars)
  "Compute symbolic Hessian matrix `H[i][j] = d^2(expr)/(d(vars[i]) d(vars[j]))`."
  (let ((g (sym-grad expr vars)))
    (map (lambda (gi) (sym-grad gi vars)) g)))

(define (sym-subst expr subst-alist)
  "Substitute variables in `expr` according to alist `'((x . 2) (y . (+ a 1)))` and simplify."
  (define (walk e)
    (cond
      ((symbol? e)
       (let ((p (assq e subst-alist))) (if p (cdr p) e)))
      ((pair? e)
       (cons (car e) (map walk (cdr e))))
      (else e)))
  (sym-simplify (walk (%sym-binarize expr))))

(define (sym-taylor expr var x0 order)
  "Compute symbolic Taylor polynomial of `expr` around `var = x0` up to degree `order`."
  (let loop ((k 0) (fact 1) (deriv (sym-simplify expr)) (acc 0))
    (if (> k order)
        (sym-simplify acc)
        (let* ((coeff (sym-subst deriv (list (cons var x0))))
               (term  (if (= k 0)
                          coeff
                          (list '* (list '/ coeff fact)
                                   (list 'expt (list '- var x0) k)))))
          (loop (+ k 1)
                (* fact (+ k 1))
                (sym-diff deriv var)
                (list '+ acc term))))))

;; ==================== 4. LaTeX Formatting ====================

(define (sym->latex expr)
  "Render symbolic expression `expr` as a LaTeX math string."
  (match (sym-simplify expr)
    ((? number? n) (format "~a" n))
    ((? symbol? s) (symbol->string s))
    (('- a)        (format "-~a" (sym->latex a)))
    (('+ a b)      (format "(~a + ~a)" (sym->latex a) (sym->latex b)))
    (('- a b)      (format "(~a - ~a)" (sym->latex a) (sym->latex b)))
    (('* a b)      (format "~a \\cdot ~a" (sym->latex a) (sym->latex b)))
    (('/ a b)      (format "\\frac{~a}{~a}" (sym->latex a) (sym->latex b)))
    (('expt a b)   (format "{~a}^{~a}" (sym->latex a) (sym->latex b)))
    (('sqrt a)     (format "\\sqrt{~a}" (sym->latex a)))
    (('exp a)      (format "e^{~a}" (sym->latex a)))
    (('log a)      (format "\\ln(~a)" (sym->latex a)))
    (('sin a)      (format "\\sin(~a)" (sym->latex a)))
    (('cos a)      (format "\\cos(~a)" (sym->latex a)))
    (('tanh a)     (format "\\tanh(~a)" (sym->latex a)))
    (('sigmoid a)  (format "\\sigma(~a)" (sym->latex a)))
    ((op a)        (format "\\operatorname{~a}(~a)" op (sym->latex a)))
    (_             (format "~a" expr))))

;; ==================== 5. Homoiconic Codegen: Live Closures & Fused C++17 Kernels ====================

(define (%sym-eval-rewrite expr)
  "Rewrite symbolic primitives (`sigmoid`, `softplus`, `relu`, `step`, `sign`, `expt`) to Scheme/Tensor expressions."
  (match expr
    ((? number? n) n)
    ((? symbol? s) s)
    (('sigmoid u)  (let ((ru (%sym-eval-rewrite u))) `(/ 1.0 (+ 1.0 (exp (- ,ru))))))
    (('softplus u) (let ((ru (%sym-eval-rewrite u))) `(log (+ 1.0 (exp ,ru)))))
    (('relu u)     (let ((ru (%sym-eval-rewrite u))) `(if (tensor? ,ru) (nn-relu ,ru) (if (> ,ru 0.0) ,ru 0.0))))
    (('step u)     (let ((ru (%sym-eval-rewrite u))) `(if (> ,ru 0.0) 1.0 0.0)))
    (('sign u)     (let ((ru (%sym-eval-rewrite u))) `(if (> ,ru 0.0) 1.0 (if (< ,ru 0.0) -1.0 0.0))))
    (('expt a b)   `(** ,(%sym-eval-rewrite a) ,(%sym-eval-rewrite b)))
    ((op . args)   (cons op (map %sym-eval-rewrite args)))))

(define (sym->lambda expr vars)
  "Compile symbolic expression `expr` over `vars` into a live LiTorch Scheme/Tensor closure."
  (eval `(lambda ,vars ,(%sym-eval-rewrite (sym-simplify expr)))))

(define (%sym->c-expr expr var-map)
  "Emit a fast C++17 `double` expression string from symbolic S-expression `expr`."
  (match expr
    ((? number? n) (format "(double)(~a)" (exact->inexact n)))
    ((? symbol? s)
     (let ((p (assq s var-map)))
       (if p (cdr p) (format "v_~a" s))))
    (('- a)        (format "(-(~a))" (%sym->c-expr a var-map)))
    (('+ a b)      (format "((~a) + (~a))" (%sym->c-expr a var-map) (%sym->c-expr b var-map)))
    (('- a b)      (format "((~a) - (~a))" (%sym->c-expr a var-map) (%sym->c-expr b var-map)))
    (('* a b)      (format "((~a) * (~a))" (%sym->c-expr a var-map) (%sym->c-expr b var-map)))
    (('/ a b)      (format "((~a) / (~a))" (%sym->c-expr a var-map) (%sym->c-expr b var-map)))
    (('expt a 2)   (let ((ca (%sym->c-expr a var-map))) (format "((~a) * (~a))" ca ca)))
    (('expt a b)   (format "std::pow(~a, ~a)" (%sym->c-expr a var-map) (%sym->c-expr b var-map)))
    (('exp a)      (format "std::exp(~a)" (%sym->c-expr a var-map)))
    (('log a)      (format "std::log(~a)" (%sym->c-expr a var-map)))
    (('sqrt a)     (format "std::sqrt(~a)" (%sym->c-expr a var-map)))
    (('sin a)      (format "std::sin(~a)" (%sym->c-expr a var-map)))
    (('cos a)      (format "std::cos(~a)" (%sym->c-expr a var-map)))
    (('tan a)      (format "std::tan(~a)" (%sym->c-expr a var-map)))
    (('sinh a)     (format "std::sinh(~a)" (%sym->c-expr a var-map)))
    (('cosh a)     (format "std::cosh(~a)" (%sym->c-expr a var-map)))
    (('tanh a)     (format "std::tanh(~a)" (%sym->c-expr a var-map)))
    (('abs a)      (format "std::fabs(~a)" (%sym->c-expr a var-map)))
    (('sigmoid a)  (format "(1.0 / (1.0 + std::exp(-(~a))))" (%sym->c-expr a var-map)))
    (('softplus a) (format "std::log1p(std::exp(~a))" (%sym->c-expr a var-map)))
    (('relu a)     (let ((ca (%sym->c-expr a var-map))) (format "((~a) > 0.0 ? (~a) : 0.0)" ca ca)))
    (('step a)     (format "((~a) > 0.0 ? 1.0 : 0.0)" (%sym->c-expr a var-map)))
    (('sign a)     (let ((ca (%sym->c-expr a var-map))) (format "((~a) > 0.0 ? 1.0 : ((~a) < 0.0 ? -1.0 : 0.0))" ca ca)))
    (_ (error "sym->c-expr: unsupported symbolic form:" expr))))

(define (sym->native-scalar name expr vars)
  "Symbolically simplify `expr` and JIT-compile a native C++17 scalar function `(name (v1 double) ... -> double)`."
  (let* ((simp (sym-simplify expr))
         (vmap (map (lambda (v) (cons v (%c-var-ident v))) vars))
         (cex  (%sym->c-expr simp vmap))
         (sig  (append (list name)
                       (map (lambda (v) (list v 'double)) vars)
                       (list '-> 'double))))
    (eval `(define-native ,sig (c-inline ,cex)))
    (eval name)))

(define (sym->native-tensor name expr vars)
  "Symbolically simplify `expr` and JIT-compile a fused OpenMP C++17 elementwise PyTorch Tensor kernel!
Computes the entire formula in one parallel memory pass with zero intermediate tensor allocations."
  (let* ((simp   (sym-simplify expr))
         (v0     (car vars))
         (vmap   (map (lambda (v) (cons v (format "(double)p_~a[i]" v))) vars))
         (cex    (%sym->c-expr simp vmap))
         (sig    (append (list name)
                         (map (lambda (v) (list v 'tensor)) vars)
                         (list '-> 'tensor)))
         (prep   (string-join
                   (map (lambda (v)
                          (format "auto t_~a = ~a.detach().to(torch::kCPU).to(torch::kFloat32).contiguous(); const float* p_~a = t_~a.data_ptr<float>();"
                                  v (%c-var-ident v) v v))
                        vars)
                   "\n  "))
         (cbody  (string-append
                   "([&]() -> torch::Tensor {\n  "
                   prep "\n"
                   (format "  int64_t N = t_~a.numel();\n" v0)
                   (format "  auto out = torch::empty_like(t_~a);\n" v0)
                   "  float* po = out.data_ptr<float>();\n"
                   "  #pragma omp parallel for schedule(static)\n"
                   "  for (int64_t i = 0; i < N; ++i) {\n"
                   (format "    po[i] = (float)(~a);\n" cex)
                   "  }\n"
                   (format "  return out.to(~a.device());\n})()" (%c-var-ident v0)))))
    (eval `(define-native ,sig
             (parallel-for (%_omp_hint 0 0) (c-inline "(void)0"))
             (c-inline ,cbody)))
    (eval name)))

(define (sym->native-autograd name expr vars)
  "Symbolically simplify `expr`, derive exact analytical partial derivatives via `sym-diff`,
and JIT-compile a single fused C++17 PyTorch autograd kernel (`define-native-autograd`)!"
  (let* ((simp  (sym-simplify expr))
         (grads (sym-grad simp vars))
         (v0    (car vars))
         (vmap  (map (lambda (v) (cons v (format "(double)p_~a[i]" v))) vars))
         (f-cex (%sym->c-expr simp vmap))
         (sig   (append (list name)
                        (map (lambda (v) (list v 'tensor)) vars)
                        (list '-> 'tensor)))
         (fwd-prep (string-join
                     (map (lambda (v)
                            (format "auto t_~a = ~a.detach().to(torch::kCPU).to(torch::kFloat32).contiguous(); const float* p_~a = t_~a.data_ptr<float>();"
                                    v (%c-var-ident v) v v))
                          vars)
                     "\n    "))
         (fwd-c (string-append
                  "([&]() -> torch::Tensor {\n    "
                  fwd-prep "\n"
                  (format "    int64_t N = t_~a.numel();\n" v0)
                  (format "    auto out = torch::empty_like(t_~a);\n" v0)
                  "    float* po = out.data_ptr<float>();\n"
                  "    for (int64_t i = 0; i < N; ++i) {\n"
                  (format "      po[i] = (float)(~a);\n" f-cex)
                  "    }\n"
                  (format "    return out.to(~a.device());\n  })()" (%c-var-ident v0))))
         (bwd-prep (string-append
                     "auto t_go = v_grad_out.detach().to(torch::kCPU).to(torch::kFloat32).contiguous(); const float* p_go = t_go.data_ptr<float>();\n    "
                     fwd-prep "\n"
                     (format "    int64_t N = t_~a.numel();\n" v0)))
         (bwd-allocs (string-join
                       (map (lambda (v)
                              (format "auto g_~a = torch::empty_like(t_~a); float* pg_~a = g_~a.data_ptr<float>();"
                                      v v v v))
                            vars)
                       "\n    "))
         (bwd-loop-body (string-join
                          (map (lambda (v g)
                                 (format "      pg_~a[i] = (float)((double)p_go[i] * (~a));"
                                         v (%sym->c-expr g vmap)))
                               vars grads)
                          "\n"))
         (bwd-ret (string-join
                    (map (lambda (v) (format "g_~a.to(~a.device())" v (%c-var-ident v))) vars)
                    ", "))
         (bwd-c (string-append
                  "([&]() -> std::vector<torch::Tensor> {\n    "
                  bwd-prep
                  "    " bwd-allocs "\n"
                  "    for (int64_t i = 0; i < N; ++i) {\n"
                  bwd-loop-body "\n"
                  "    }\n"
                  (format "    return {~a};\n  })()" bwd-ret))))
    (eval `(define-native-autograd ,sig
             (forward (c-inline ,fwd-c))
             (backward (grad_out) (c-inline ,bwd-c))))
    (eval name)))
