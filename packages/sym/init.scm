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

(define (%sym-has-var? expr)
  (cond
    ((symbol? expr) #t)
    ((pair? expr) (any %sym-has-var? (cdr expr)))
    (else #f)))

(define (%sym->torch-cpp-expr expr var-map)
  "Emit a native LibTorch C++17 `torch::Tensor` (or scalar `double`) expression string for on-device execution."
  (if (not (%sym-has-var? expr))
      (%sym->c-expr expr var-map)
      (match expr
        ((? symbol? s)
         (let ((p (assq s var-map)))
           (if p (cdr p) (format "v_~a" s))))
        (('- a)        (format "(-(~a))" (%sym->torch-cpp-expr a var-map)))
        (('+ a b)      (format "((~a) + (~a))" (%sym->torch-cpp-expr a var-map) (%sym->torch-cpp-expr b var-map)))
        (('- a b)      (format "((~a) - (~a))" (%sym->torch-cpp-expr a var-map) (%sym->torch-cpp-expr b var-map)))
        (('* a b)      (format "((~a) * (~a))" (%sym->torch-cpp-expr a var-map) (%sym->torch-cpp-expr b var-map)))
        (('/ a b)      (format "((~a) / (~a))" (%sym->torch-cpp-expr a var-map) (%sym->torch-cpp-expr b var-map)))
        (('expt a 2)   (let ((ca (%sym->torch-cpp-expr a var-map))) (format "torch::square(~a)" ca)))
        (('expt a b)   (format "torch::pow(~a, ~a)" (%sym->torch-cpp-expr a var-map) (%sym->torch-cpp-expr b var-map)))
        (('exp a)      (format "torch::exp(~a)" (%sym->torch-cpp-expr a var-map)))
        (('log a)      (format "torch::log(~a)" (%sym->torch-cpp-expr a var-map)))
        (('sqrt a)     (format "torch::sqrt(~a)" (%sym->torch-cpp-expr a var-map)))
        (('sin a)      (format "torch::sin(~a)" (%sym->torch-cpp-expr a var-map)))
        (('cos a)      (format "torch::cos(~a)" (%sym->torch-cpp-expr a var-map)))
        (('tan a)      (format "torch::tan(~a)" (%sym->torch-cpp-expr a var-map)))
        (('sinh a)     (format "torch::sinh(~a)" (%sym->torch-cpp-expr a var-map)))
        (('cosh a)     (format "torch::cosh(~a)" (%sym->torch-cpp-expr a var-map)))
        (('tanh a)     (format "torch::tanh(~a)" (%sym->torch-cpp-expr a var-map)))
        (('abs a)      (format "torch::abs(~a)" (%sym->torch-cpp-expr a var-map)))
        (('sigmoid a)  (format "torch::sigmoid(~a)" (%sym->torch-cpp-expr a var-map)))
        (('softplus a) (format "at::softplus(~a)" (%sym->torch-cpp-expr a var-map)))
        (('relu a)     (format "torch::relu(~a)" (%sym->torch-cpp-expr a var-map)))
        (('step a)     (format "((~a) > 0.0).to(lt_dtype)" (%sym->torch-cpp-expr a var-map)))
        (('sign a)     (format "torch::sign(~a)" (%sym->torch-cpp-expr a var-map)))
        (_ (error "sym->torch-cpp-expr: unsupported symbolic form:" expr)))))

(define (%sym-unbroadcast-helper-cpp indent)
  (string-append
    indent "auto lt_unbroadcast = [](torch::Tensor g, c10::IntArrayRef target) -> torch::Tensor {\n"
    indent "  if (g.sizes() == target) return g;\n"
    indent "  int64_t g_dim = g.dim();\n"
    indent "  int64_t t_dim = static_cast<int64_t>(target.size());\n"
    indent "  std::vector<int64_t> reduce_dims;\n"
    indent "  for (int64_t d = 0; d < g_dim - t_dim; ++d) reduce_dims.push_back(d);\n"
    indent "  for (int64_t d = 0; d < t_dim; ++d) {\n"
    indent "    if (target[d] == 1 && g.size(d + (g_dim - t_dim)) != 1) {\n"
    indent "      reduce_dims.push_back(d + (g_dim - t_dim));\n"
    indent "    }\n"
    indent "  }\n"
    indent "  if (!reduce_dims.empty()) g = g.sum(reduce_dims, /*keepdim=*/true);\n"
    indent "  return g.reshape(target);\n"
    indent "};\n"))

;; ==================== Multi-Backend GPU Fused Kernel Codegen (CUDA / Metal / SYCL) ====================

(define (%sym-gpu-ident s)
  "Sanitize Scheme symbol into a clean GPU C/MSL identifier suffix."
  (%c-ident s))

(define (%sym->gpu-expr expr var-map comp-type)
  "Emit a single-evaluation GPU math expression string using templated `lt_*` helpers and `comp-type` constants."
  (match expr
    ((? number? n) (format "~a(~a)" comp-type (exact->inexact n)))
    ((? symbol? s)
     (let ((p (assq s var-map)))
       (if p (cdr p) (format "v_~a" (%sym-gpu-ident s)))))
    (('- a)        (format "(-(~a))" (%sym->gpu-expr a var-map comp-type)))
    (('+ a b)      (format "((~a) + (~a))" (%sym->gpu-expr a var-map comp-type) (%sym->gpu-expr b var-map comp-type)))
    (('- a b)      (format "((~a) - (~a))" (%sym->gpu-expr a var-map comp-type) (%sym->gpu-expr b var-map comp-type)))
    (('* a b)      (format "((~a) * (~a))" (%sym->gpu-expr a var-map comp-type) (%sym->gpu-expr b var-map comp-type)))
    (('/ a b)      (format "((~a) / (~a))" (%sym->gpu-expr a var-map comp-type) (%sym->gpu-expr b var-map comp-type)))
    (('expt a 2)   (format "lt_sq(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('expt a b)   (format "lt_pow(~a, ~a)" (%sym->gpu-expr a var-map comp-type) (%sym->gpu-expr b var-map comp-type)))
    (('exp a)      (format "lt_exp(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('log a)      (format "lt_log(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('sqrt a)     (format "lt_sqrt(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('sin a)      (format "lt_sin(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('cos a)      (format "lt_cos(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('tan a)      (format "lt_tan(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('sinh a)     (format "lt_sinh(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('cosh a)     (format "lt_cosh(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('tanh a)     (format "lt_tanh(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('abs a)      (format "lt_abs(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('sigmoid a)  (format "lt_sigmoid(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('softplus a) (format "lt_softplus(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('relu a)     (format "lt_relu(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('step a)     (format "lt_step(~a)" (%sym->gpu-expr a var-map comp-type)))
    (('sign a)     (format "lt_sign(~a)" (%sym->gpu-expr a var-map comp-type)))
    (_ (error "sym->gpu-expr: unsupported symbolic form:" expr))))

;; ---- Shared CUDA Device Math & Broadcast Preamble ----

(define (%cuda-math-preamble)
  (string-append
    "#include <cuda_runtime.h>\n"
    "#include <cuda_fp16.h>\n"
    "#include <cuda_bf16.h>\n"
    "#include <cmath>\n"
    "#include <cstdint>\n\n"
    "namespace {\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_sq(float x)  { return x * x; }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_sq(double x) { return x * x; }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_exp(float x)  { return expf(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_exp(double x) { return exp(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_log(float x)  { return logf(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_log(double x) { return log(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_log1p(float x)  { return log1pf(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_log1p(double x) { return log1p(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_sqrt(float x)  { return sqrtf(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_sqrt(double x) { return sqrt(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_pow(float a, float b)   { return powf(a, b); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_pow(double a, double b) { return pow(a, b); }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_sin(float x)  { return sinf(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_sin(double x) { return sin(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_cos(float x)  { return cosf(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_cos(double x) { return cos(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_tan(float x)  { return tanf(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_tan(double x) { return tan(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_sinh(float x)  { return sinhf(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_sinh(double x) { return sinh(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_cosh(float x)  { return coshf(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_cosh(double x) { return cosh(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_tanh(float x)  { return tanhf(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_tanh(double x) { return tanh(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ float  lt_abs(float x)  { return fabsf(x); }\n"
    "[[maybe_unused]] __device__ __forceinline__ double lt_abs(double x) { return fabs(x); }\n"
    "template <typename T> __device__ __forceinline__ T lt_sigmoid(T x) {\n"
    "  return T(1.0) / (T(1.0) + lt_exp(-x));\n"
    "}\n"
    "template <typename T> __device__ __forceinline__ T lt_softplus(T x) {\n"
    "  return x > T(20.0) ? x : lt_log1p(lt_exp(x));\n"
    "}\n"
    "template <typename T> __device__ __forceinline__ T lt_relu(T x) {\n"
    "  return x > T(0.0) ? x : T(0.0);\n"
    "}\n"
    "template <typename T> __device__ __forceinline__ T lt_step(T x) {\n"
    "  return x > T(0.0) ? T(1.0) : T(0.0);\n"
    "}\n"
    "template <typename T> __device__ __forceinline__ T lt_sign(T x) {\n"
    "  return x > T(0.0) ? T(1.0) : (x < T(0.0) ? T(-1.0) : T(0.0));\n"
    "}\n\n"
    "template <typename StorageT, typename CompT>\n"
    "__device__ __forceinline__ CompT lt_load(const StorageT* p, int64_t i) { return static_cast<CompT>(p[i]); }\n"
    "template <> __device__ __forceinline__ float lt_load<__half, float>(const __half* p, int64_t i) { return __half2float(p[i]); }\n"
    "template <> __device__ __forceinline__ float lt_load<__nv_bfloat16, float>(const __nv_bfloat16* p, int64_t i) { return __bfloat162float(p[i]); }\n\n"
    "template <typename StorageT, typename CompT>\n"
    "__device__ __forceinline__ void lt_store(StorageT* p, int64_t i, CompT v) { p[i] = static_cast<StorageT>(v); }\n"
    "template <> __device__ __forceinline__ void lt_store<__half, float>(__half* p, int64_t i, float v) { p[i] = __float2half(v); }\n"
    "template <> __device__ __forceinline__ void lt_store<__nv_bfloat16, float>(__nv_bfloat16* p, int64_t i, float v) { p[i] = __float2bfloat16(v); }\n\n"
    "template <int K>\n"
    "struct LtBroadcastDesc {\n"
    "  int32_t ndim;\n"
    "  int64_t sizes[8];\n"
    "  int64_t strides[K][8];\n"
    "};\n\n"
    "template <int K>\n"
    "__device__ __forceinline__ void lt_decode_offsets(int64_t i, const LtBroadcastDesc<K>& d, int64_t (&offs)[K]) {\n"
    "  for (int k = 0; k < K; ++k) offs[k] = 0;\n"
    "  int64_t rem = i;\n"
    "  for (int dim = d.ndim - 1; dim >= 0; --dim) {\n"
    "    int64_t sz = d.sizes[dim];\n"
    "    int64_t coord = rem % sz;\n"
    "    rem /= sz;\n"
    "    for (int k = 0; k < K; ++k) offs[k] += coord * d.strides[k][dim];\n"
    "  }\n"
    "}\n"
    "} // namespace\n\n"))

(define (sym->cuda-source name expr vars . rest)
  "Generate a complete, standalone NVIDIA CUDA `.cu` fused kernel source for symbolic expression `expr` over `vars`.
Supports `float32`, `float64`, `float16` (`__half`), and `bfloat16` (`__nv_bfloat16`) with FP32 compute
for half/bfloat16/fp32, grid-stride loops, contiguous fast paths, zero-copy up-to-8D strided broadcasting,
and optional single-launch fused analytical backward pass (`autograd? = #t` by default)."
  (let* ((autograd? (if (pair? rest) (car rest) #t))
         (id        (%sym-gpu-ident name))
         (simp      (sym-simplify expr))
         (grads     (if autograd? (sym-grad simp vars) '()))
         (K         (length vars))
         (v-idxs    (let lp ((i 0) (vs vars) (acc '()))
                      (if (null? vs) (reverse acc) (lp (+ i 1) (cdr vs) (cons (cons (car vs) i) acc)))))
         (vmap      (map (lambda (v) (cons v (format "v_~a" (%sym-gpu-ident v)))) vars))
         (fwd-ex    (%sym->gpu-expr simp vmap "CompT"))
         (in-params (string-join (map (lambda (vi) (format "const StorageT* in_~a" (cdr vi))) v-idxs) ", "))
         (go-params (string-join (map (lambda (vi) (format "StorageT* pg_~a" (cdr vi))) v-idxs) ", "))
         (load-contig
          (string-join
            (map (lambda (vi)
                   (let ((vn (%sym-gpu-ident (car vi))))
                     (format "    CompT v_~a = lt_load<StorageT, CompT>(in_~a, i); (void)v_~a;" vn (cdr vi) vn)))
                 v-idxs)
            "\n"))
         (load-strided
          (string-join
            (map (lambda (vi)
                   (let ((vn (%sym-gpu-ident (car vi))))
                     (format "    CompT v_~a = lt_load<StorageT, CompT>(in_~a, offs[~a]); (void)v_~a;" vn (cdr vi) (cdr vi) vn)))
                 v-idxs)
            "\n"))
         (bwd-writes
          (if autograd?
              (string-join
                (map (lambda (vi g)
                       (format "    if (pg_~a) lt_store<StorageT, CompT>(pg_~a, i, go_v * (~a));"
                               (cdr vi) (cdr vi) (%sym->gpu-expr g vmap "CompT")))
                     v-idxs grads)
                "\n")
              ""))
         (fwd-args-cast
          (string-join (map (lambda (vi) (format "reinterpret_cast<const StorageT*>(ins[~a])" (cdr vi))) v-idxs) ", "))
         (gout-args-cast
          (string-join (map (lambda (vi) (format "reinterpret_cast<StorageT*>(gouts[~a])" (cdr vi))) v-idxs) ", ")))
    (string-append
      "// Auto-generated by LiTorch symbolic GPU codegen (CUDA)\n"
      (%cuda-math-preamble)
      (format "template <typename StorageT, typename CompT>\n")
      (format "__global__ void lt_cu_fwd_contig_~a(~a, StorageT* out, int64_t N) {\n" id in-params)
      "  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;\n"
      "  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {\n"
      load-contig "\n"
      (format "    lt_store<StorageT, CompT>(out, i, ~a);\n" fwd-ex)
      "  }\n}\n\n"
      (format "template <typename StorageT, typename CompT>\n")
      (format "__global__ void lt_cu_fwd_strided_~a(~a, StorageT* out, int64_t N, LtBroadcastDesc<~a> desc) {\n" id in-params K)
      "  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;\n"
      "  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {\n"
      (format "    int64_t offs[~a];\n" K)
      (format "    lt_decode_offsets<~a>(i, desc, offs);\n" K)
      load-strided "\n"
      (format "    lt_store<StorageT, CompT>(out, i, ~a);\n" fwd-ex)
      "  }\n}\n\n"
      (format "template <typename StorageT, typename CompT>\n")
      (format "static void lt_cu_launch_fwd_~a(const void* const* ins, void* out, int64_t N, int is_contig, const LtBroadcastDesc<~a>& desc, cudaStream_t s) {\n" id K)
      "  const int block = 256;\n"
      "  int64_t blocks = (N + block - 1) / block;\n"
      "  if (blocks > 65535) blocks = 65535;\n"
      "  if (is_contig) {\n"
      (format "    lt_cu_fwd_contig_~a<StorageT, CompT><<<static_cast<unsigned int>(blocks), block, 0, s>>>(~a, reinterpret_cast<StorageT*>(out), N);\n"
              id fwd-args-cast)
      "  } else {\n"
      (format "    lt_cu_fwd_strided_~a<StorageT, CompT><<<static_cast<unsigned int>(blocks), block, 0, s>>>(~a, reinterpret_cast<StorageT*>(out), N, desc);\n"
              id fwd-args-cast)
      "  }\n}\n\n"
      (format "extern \"C\" void lt_cuda_fwd_~a(const void* const* ins, void* out, int64_t N, int dtype_id, int is_contig, int ndim, const int64_t* sizes, const int64_t* strides_flat, void* stream) {\n" id)
      "  if (N <= 0) return;\n"
      (format "  LtBroadcastDesc<~a> desc{};\n" K)
      "  if (!is_contig) {\n"
      "    desc.ndim = ndim;\n"
      "    for (int d = 0; d < ndim; ++d) {\n"
      "      desc.sizes[d] = sizes[d];\n"
      (format "      for (int k = 0; k < ~a; ++k) desc.strides[k][d] = strides_flat[k * ndim + d];\n" K)
      "    }\n  }\n"
      "  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);\n"
      "  switch (dtype_id) {\n"
      (format "    case 0: lt_cu_launch_fwd_~a<float, float>(ins, out, N, is_contig, desc, s); break;\n" id)
      (format "    case 1: lt_cu_launch_fwd_~a<double, double>(ins, out, N, is_contig, desc, s); break;\n" id)
      (format "    case 2: lt_cu_launch_fwd_~a<__half, float>(ins, out, N, is_contig, desc, s); break;\n" id)
      (format "    case 3: lt_cu_launch_fwd_~a<__nv_bfloat16, float>(ins, out, N, is_contig, desc, s); break;\n" id)
      "  }\n}\n"
      (if autograd?
          (string-append
            "\n"
            "template <typename StorageT, typename CompT>\n"
            (format "__global__ void lt_cu_bwd_contig_~a(const StorageT* go, ~a, ~a, int64_t N) {\n" id in-params go-params)
            "  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;\n"
            "  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {\n"
            "    CompT go_v = lt_load<StorageT, CompT>(go, i);\n"
            load-contig "\n"
            bwd-writes "\n"
            "  }\n}\n\n"
            "template <typename StorageT, typename CompT>\n"
            (format "__global__ void lt_cu_bwd_strided_~a(const StorageT* go, ~a, ~a, int64_t N, LtBroadcastDesc<~a> desc) {\n" id in-params go-params K)
            "  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;\n"
            "  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {\n"
            (format "    int64_t offs[~a];\n" K)
            (format "    lt_decode_offsets<~a>(i, desc, offs);\n" K)
            "    CompT go_v = lt_load<StorageT, CompT>(go, i);\n"
            load-strided "\n"
            bwd-writes "\n"
            "  }\n}\n\n"
            "template <typename StorageT, typename CompT>\n"
            (format "static void lt_cu_launch_bwd_~a(const void* go, const void* const* ins, void* const* gouts, int64_t N, int is_contig, const LtBroadcastDesc<~a>& desc, cudaStream_t s) {\n" id K)
            "  const int block = 256;\n"
            "  int64_t blocks = (N + block - 1) / block;\n"
            "  if (blocks > 65535) blocks = 65535;\n"
            "  if (is_contig) {\n"
            (format "    lt_cu_bwd_contig_~a<StorageT, CompT><<<static_cast<unsigned int>(blocks), block, 0, s>>>(reinterpret_cast<const StorageT*>(go), ~a, ~a, N);\n"
                    id fwd-args-cast gout-args-cast)
            "  } else {\n"
            (format "    lt_cu_bwd_strided_~a<StorageT, CompT><<<static_cast<unsigned int>(blocks), block, 0, s>>>(reinterpret_cast<const StorageT*>(go), ~a, ~a, N, desc);\n"
                    id fwd-args-cast gout-args-cast)
            "  }\n}\n\n"
            (format "extern \"C\" void lt_cuda_bwd_~a(const void* go, const void* const* ins, void* const* gouts, int64_t N, int dtype_id, int is_contig, int ndim, const int64_t* sizes, const int64_t* strides_flat, void* stream) {\n" id)
            "  if (N <= 0) return;\n"
            (format "  LtBroadcastDesc<~a> desc{};\n" K)
            "  if (!is_contig) {\n"
            "    desc.ndim = ndim;\n"
            "    for (int d = 0; d < ndim; ++d) {\n"
            "      desc.sizes[d] = sizes[d];\n"
            (format "      for (int k = 0; k < ~a; ++k) desc.strides[k][d] = strides_flat[k * ndim + d];\n" K)
            "    }\n  }\n"
            "  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);\n"
            "  switch (dtype_id) {\n"
            (format "    case 0: lt_cu_launch_bwd_~a<float, float>(go, ins, gouts, N, is_contig, desc, s); break;\n" id)
            (format "    case 1: lt_cu_launch_bwd_~a<double, double>(go, ins, gouts, N, is_contig, desc, s); break;\n" id)
            (format "    case 2: lt_cu_launch_bwd_~a<__half, float>(go, ins, gouts, N, is_contig, desc, s); break;\n" id)
            (format "    case 3: lt_cu_launch_bwd_~a<__nv_bfloat16, float>(go, ins, gouts, N, is_contig, desc, s); break;\n" id)
            "  }\n}\n")
          ""))))

;; ---- Apple Silicon Metal Shading Language (MSL) + ObjC++ MPS Dispatcher ----

(define (%metal-math-preamble K)
  (string-append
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
    "inline float lt_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }\n"
    "inline float lt_softplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }\n"
    "inline float lt_relu(float x) { return x > 0.0f ? x : 0.0f; }\n"
    "inline float lt_step(float x) { return x > 0.0f ? 1.0f : 0.0f; }\n"
    "inline float lt_sign(float x) { return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f); }\n\n"
    "struct LtBroadcastDesc {\n"
    "  int32_t ndim;\n"
    "  int32_t pad;\n"
    "  int64_t sizes[8];\n"
    (format "  int64_t strides[~a][8];\n" K)
    "};\n\n"
    (format "inline void lt_decode_offsets(int64_t i, constant LtBroadcastDesc& d, thread int64_t (&offs)[~a]) {\n" K)
    (format "  for (int k = 0; k < ~a; ++k) offs[k] = 0;\n" K)
    "  int64_t rem = i;\n"
    "  for (int dim = d.ndim - 1; dim >= 0; --dim) {\n"
    "    int64_t sz = d.sizes[dim];\n"
    "    int64_t coord = rem % sz;\n"
    "    rem /= sz;\n"
    (format "    for (int k = 0; k < ~a; ++k) offs[k] += coord * d.strides[k][dim];\n" K)
    "  }\n}\n\n"))

(define (sym->metal-source name expr vars . rest)
  "Generate a complete Apple Silicon Metal Shading Language (MSL) fused kernel source for `expr` over `vars`.
Emits `float` (fp32) and `half` (fp16, computed in fp32) contiguous and zero-copy strided broadcast
forward kernels, plus optional fused single-pass analytical backward kernels (`autograd? = #t` by default)."
  (let* ((autograd? (if (pair? rest) (car rest) #t))
         (id        (%sym-gpu-ident name))
         (simp      (sym-simplify expr))
         (grads     (if autograd? (sym-grad simp vars) '()))
         (K         (length vars))
         (v-idxs    (let lp ((i 0) (vs vars) (acc '()))
                      (if (null? vs) (reverse acc) (lp (+ i 1) (cdr vs) (cons (cons (car vs) i) acc)))))
         (vmap      (map (lambda (v) (cons v (format "v_~a" (%sym-gpu-ident v)))) vars))
         (fwd-ex    (%sym->gpu-expr simp vmap "float")))
    (define (emit-fwd-pair stype suffix)
      (let* ((in-decls (string-join
                         (map (lambda (vi) (format "    device const ~a* in_~a [[buffer(~a)]]" stype (cdr vi) (cdr vi))) v-idxs)
                         ",\n"))
             (out-buf  K)
             (n-buf    (+ K 1))
             (desc-buf (+ K 2))
             (loads-c  (string-join
                         (map (lambda (vi)
                                (let ((vn (%sym-gpu-ident (car vi))))
                                  (format "  float v_~a = float(in_~a[i]); (void)v_~a;" vn (cdr vi) vn)))
                              v-idxs)
                         "\n"))
             (loads-s  (string-join
                         (map (lambda (vi)
                                (let ((vn (%sym-gpu-ident (car vi))))
                                  (format "  float v_~a = float(in_~a[offs[~a]]); (void)v_~a;" vn (cdr vi) (cdr vi) vn)))
                              v-idxs)
                         "\n")))
        (string-append
          (format "kernel void lt_mtl_fwd_c_~a_~a(\n" id suffix)
          in-decls ",\n"
          (format "    device ~a* out [[buffer(~a)]],\n" stype out-buf)
          (format "    constant int64_t& N [[buffer(~a)]],\n" n-buf)
          "    uint gid [[thread_position_in_grid]]) {\n"
          "  int64_t i = int64_t(gid);\n"
          "  if (i >= N) return;\n"
          loads-c "\n"
          (format "  out[i] = ~a(~a);\n}\n\n" stype fwd-ex)
          (format "kernel void lt_mtl_fwd_s_~a_~a(\n" id suffix)
          in-decls ",\n"
          (format "    device ~a* out [[buffer(~a)]],\n" stype out-buf)
          (format "    constant int64_t& N [[buffer(~a)]],\n" n-buf)
          (format "    constant LtBroadcastDesc& desc [[buffer(~a)]],\n" desc-buf)
          "    uint gid [[thread_position_in_grid]]) {\n"
          "  int64_t i = int64_t(gid);\n"
          "  if (i >= N) return;\n"
          (format "  int64_t offs[~a];\n" K)
          "  lt_decode_offsets(i, desc, offs);\n"
          loads-s "\n"
          (format "  out[i] = ~a(~a);\n}\n\n" stype fwd-ex))))
    (define (emit-bwd-pair stype suffix)
      (let* ((in-decls (string-join
                         (map (lambda (vi) (format "    device const ~a* in_~a [[buffer(~a)]]" stype (cdr vi) (+ 1 (cdr vi)))) v-idxs)
                         ",\n"))
             (go-decls (string-join
                         (map (lambda (vi) (format "    device ~a* pg_~a [[buffer(~a)]]" stype (cdr vi) (+ 1 K (cdr vi)))) v-idxs)
                         ",\n"))
             (n-buf    (+ 1 (* 2 K)))
             (mask-buf (+ 2 (* 2 K)))
             (desc-buf (+ 3 (* 2 K)))
             (loads-c  (string-join
                         (map (lambda (vi)
                                (let ((vn (%sym-gpu-ident (car vi))))
                                  (format "  float v_~a = float(in_~a[i]); (void)v_~a;" vn (cdr vi) vn)))
                              v-idxs)
                         "\n"))
             (loads-s  (string-join
                         (map (lambda (vi)
                                (let ((vn (%sym-gpu-ident (car vi))))
                                  (format "  float v_~a = float(in_~a[offs[~a]]); (void)v_~a;" vn (cdr vi) (cdr vi) vn)))
                              v-idxs)
                         "\n"))
             (writes   (string-join
                         (map (lambda (vi g)
                                (format "  if (mask & (1u << ~a)) pg_~a[i] = ~a(go_v * (~a));"
                                        (cdr vi) (cdr vi) stype (%sym->gpu-expr g vmap "float")))
                              v-idxs grads)
                         "\n")))
        (string-append
          (format "kernel void lt_mtl_bwd_c_~a_~a(\n" id suffix)
          (format "    device const ~a* go [[buffer(0)]],\n" stype)
          in-decls ",\n"
          go-decls ",\n"
          (format "    constant int64_t& N [[buffer(~a)]],\n" n-buf)
          (format "    constant uint32_t& mask [[buffer(~a)]],\n" mask-buf)
          "    uint gid [[thread_position_in_grid]]) {\n"
          "  int64_t i = int64_t(gid);\n"
          "  if (i >= N) return;\n"
          "  float go_v = float(go[i]);\n"
          loads-c "\n"
          writes "\n}\n\n"
          (format "kernel void lt_mtl_bwd_s_~a_~a(\n" id suffix)
          (format "    device const ~a* go [[buffer(0)]],\n" stype)
          in-decls ",\n"
          go-decls ",\n"
          (format "    constant int64_t& N [[buffer(~a)]],\n" n-buf)
          (format "    constant uint32_t& mask [[buffer(~a)]],\n" mask-buf)
          (format "    constant LtBroadcastDesc& desc [[buffer(~a)]],\n" desc-buf)
          "    uint gid [[thread_position_in_grid]]) {\n"
          "  int64_t i = int64_t(gid);\n"
          "  if (i >= N) return;\n"
          (format "  int64_t offs[~a];\n" K)
          "  lt_decode_offsets(i, desc, offs);\n"
          "  float go_v = float(go[i]);\n"
          loads-s "\n"
          writes "\n}\n\n")))
    (string-append
      "// Auto-generated by LiTorch symbolic GPU codegen (Apple Metal / MSL)\n"
      (%metal-math-preamble K)
      (emit-fwd-pair "float" "f32")
      (emit-fwd-pair "half"  "f16")
      (if autograd?
          (string-append
            (emit-bwd-pair "float" "f32")
            (emit-bwd-pair "half"  "f16"))
          ""))))

(define (%sym->metal-mm-source name msl-src K autograd?)
  "Wrap Metal Shading Language `msl-src` into an Objective-C++ `.mm` runtime-compiled MPS dispatcher."
  (let ((id (%sym-gpu-ident name)))
    (string-append
      "#include <ATen/mps/MPSStream.h>\n"
      "#import <Metal/Metal.h>\n"
      "#import <Foundation/Foundation.h>\n"
      "#include <cstdint>\n"
      "#include <mutex>\n"
      "#include <stdexcept>\n"
      "#include <string>\n\n"
      "namespace {\n"
      "struct LtBroadcastDesc {\n"
      "  int32_t ndim;\n"
      "  int32_t pad;\n"
      "  int64_t sizes[8];\n"
      (format "  int64_t strides[~a][8];\n" K)
      "};\n\n"
      "static const char* kLtMslSrc = R\"LT_MSL(\n"
      msl-src
      ")LT_MSL\";\n\n"
      "struct LtMtlPipelines {\n"
      "  id<MTLComputePipelineState> fwd_c_f32, fwd_s_f32, fwd_c_f16, fwd_s_f16;\n"
      (if autograd?
          "  id<MTLComputePipelineState> bwd_c_f32, bwd_s_f32, bwd_c_f16, bwd_s_f16;\n"
          "")
      "};\n\n"
      "static id<MTLComputePipelineState> lt_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn) {\n"
      "  NSError* err = nil;\n"
      "  id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];\n"
      "  if (!f) throw std::runtime_error(std::string(\"Metal function missing: \") + fn);\n"
      "  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&err];\n"
      "  if (!pso) throw std::runtime_error(err ? [[err localizedDescription] UTF8String] : \"Metal PSO error\");\n"
      "  return pso;\n"
      "}\n\n"
      "static LtMtlPipelines& lt_get_pipelines(id<MTLDevice> dev) {\n"
      "  static std::once_flag once;\n"
      "  static LtMtlPipelines ps;\n"
      "  std::call_once(once, [&]() {\n"
      "    NSError* err = nil;\n"
      "    MTLCompileOptions* opts = [MTLCompileOptions new];\n"
      "    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kLtMslSrc] options:opts error:&err];\n"
      "    if (!lib) throw std::runtime_error(err ? [[err localizedDescription] UTF8String] : \"Metal compile error\");\n"
      (format "    ps.fwd_c_f32 = lt_make_pso(dev, lib, \"lt_mtl_fwd_c_~a_f32\");\n" id)
      (format "    ps.fwd_s_f32 = lt_make_pso(dev, lib, \"lt_mtl_fwd_s_~a_f32\");\n" id)
      (format "    ps.fwd_c_f16 = lt_make_pso(dev, lib, \"lt_mtl_fwd_c_~a_f16\");\n" id)
      (format "    ps.fwd_s_f16 = lt_make_pso(dev, lib, \"lt_mtl_fwd_s_~a_f16\");\n" id)
      (if autograd?
          (string-append
            (format "    ps.bwd_c_f32 = lt_make_pso(dev, lib, \"lt_mtl_bwd_c_~a_f32\");\n" id)
            (format "    ps.bwd_s_f32 = lt_make_pso(dev, lib, \"lt_mtl_bwd_s_~a_f32\");\n" id)
            (format "    ps.bwd_c_f16 = lt_make_pso(dev, lib, \"lt_mtl_bwd_c_~a_f16\");\n" id)
            (format "    ps.bwd_s_f16 = lt_make_pso(dev, lib, \"lt_mtl_bwd_s_~a_f16\");\n" id))
          "")
      "  });\n  return ps;\n}\n} // namespace\n\n"
      (format "extern \"C\" void lt_mps_fwd_~a(const void* const* in_bufs, const int64_t* in_offs, void* out_buf, int64_t out_off, int64_t N, int dtype_id, int is_contig, int ndim, const int64_t* sizes, const int64_t* strides_flat) {\n" id)
      "  if (N <= 0) return;\n"
      "  @autoreleasepool {\n"
      "    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();\n"
      "    id<MTLDevice> dev = stream->device();\n"
      "    auto& ps = lt_get_pipelines(dev);\n"
      "    id<MTLComputePipelineState> pso = (dtype_id == 0) ? (is_contig ? ps.fwd_c_f32 : ps.fwd_s_f32) : (is_contig ? ps.fwd_c_f16 : ps.fwd_s_f16);\n"
      "    dispatch_sync(stream->queue(), ^() {\n"
      "      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();\n"
      "      [enc setComputePipelineState:pso];\n"
      (format "      for (int k = 0; k < ~a; ++k) [enc setBuffer:(__bridge id<MTLBuffer>)in_bufs[k] offset:static_cast<NSUInteger>(in_offs[k]) atIndex:k];\n" K)
      (format "      [enc setBuffer:(__bridge id<MTLBuffer>)out_buf offset:static_cast<NSUInteger>(out_off) atIndex:~a];\n" K)
      (format "      [enc setBytes:&N length:sizeof(N) atIndex:~a];\n" (+ K 1))
      "      if (!is_contig) {\n"
      "        LtBroadcastDesc desc{};\n"
      "        desc.ndim = ndim;\n"
      "        for (int d = 0; d < ndim; ++d) {\n"
      "          desc.sizes[d] = sizes[d];\n"
      (format "          for (int k = 0; k < ~a; ++k) desc.strides[k][d] = strides_flat[k * ndim + d];\n" K)
      "        }\n"
      (format "        [enc setBytes:&desc length:sizeof(desc) atIndex:~a];\n" (+ K 2))
      "      }\n"
      "      NSUInteger tg = pso.maxTotalThreadsPerThreadgroup;\n"
      "      if (tg > 256) tg = 256;\n"
      "      [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(N), 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];\n"
      "    });\n  }\n}\n"
      (if autograd?
          (string-append
            "\n"
            (format "extern \"C\" void lt_mps_bwd_~a(const void* go_buf, int64_t go_off, const void* const* in_bufs, const int64_t* in_offs, void* const* gout_bufs, const int64_t* gout_offs, uint32_t mask, int64_t N, int dtype_id, int is_contig, int ndim, const int64_t* sizes, const int64_t* strides_flat) {\n" id)
            "  if (N <= 0 || mask == 0) return;\n"
            "  @autoreleasepool {\n"
            "    at::mps::MPSStream* stream = at::mps::getCurrentMPSStream();\n"
            "    id<MTLDevice> dev = stream->device();\n"
            "    auto& ps = lt_get_pipelines(dev);\n"
            "    id<MTLComputePipelineState> pso = (dtype_id == 0) ? (is_contig ? ps.bwd_c_f32 : ps.bwd_s_f32) : (is_contig ? ps.bwd_c_f16 : ps.bwd_s_f16);\n"
            "    dispatch_sync(stream->queue(), ^() {\n"
            "      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();\n"
            "      [enc setComputePipelineState:pso];\n"
            "      [enc setBuffer:(__bridge id<MTLBuffer>)go_buf offset:static_cast<NSUInteger>(go_off) atIndex:0];\n"
            (format "      for (int k = 0; k < ~a; ++k) [enc setBuffer:(__bridge id<MTLBuffer>)in_bufs[k] offset:static_cast<NSUInteger>(in_offs[k]) atIndex:1 + k];\n" K)
            (format "      for (int k = 0; k < ~a; ++k) {\n" K)
            "        const void* gb = gout_bufs[k] ? gout_bufs[k] : go_buf;\n"
            "        int64_t goff = gout_bufs[k] ? gout_offs[k] : 0;\n"
            (format "        [enc setBuffer:(__bridge id<MTLBuffer>)gb offset:static_cast<NSUInteger>(goff) atIndex:~a + k];\n" (+ 1 K))
            "      }\n"
            (format "      [enc setBytes:&N length:sizeof(N) atIndex:~a];\n" (+ 1 (* 2 K)))
            (format "      [enc setBytes:&mask length:sizeof(mask) atIndex:~a];\n" (+ 2 (* 2 K)))
            "      if (!is_contig) {\n"
            "        LtBroadcastDesc desc{};\n"
            "        desc.ndim = ndim;\n"
            "        for (int d = 0; d < ndim; ++d) {\n"
            "          desc.sizes[d] = sizes[d];\n"
            (format "          for (int k = 0; k < ~a; ++k) desc.strides[k][d] = strides_flat[k * ndim + d];\n" K)
            "        }\n"
            (format "        [enc setBytes:&desc length:sizeof(desc) atIndex:~a];\n" (+ 3 (* 2 K)))
            "      }\n"
            "      NSUInteger tg = pso.maxTotalThreadsPerThreadgroup;\n"
            "      if (tg > 256) tg = 256;\n"
            "      [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(N), 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];\n"
            "    });\n  }\n}\n")
          ""))))

;; ---- Intel Arc XPU / SYCL Fused Kernel Codegen ----

(define (%sycl-math-preamble)
  (string-append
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
    "template <typename T> inline T lt_sigmoid(T x)  { return T(1.0) / (T(1.0) + lt_exp(-x)); }\n"
    "template <typename T> inline T lt_softplus(T x) { return x > T(20.0) ? x : lt_log1p(lt_exp(x)); }\n"
    "template <typename T> inline T lt_relu(T x)     { return x > T(0.0) ? x : T(0.0); }\n"
    "template <typename T> inline T lt_step(T x)     { return x > T(0.0) ? T(1.0) : T(0.0); }\n"
    "template <typename T> inline T lt_sign(T x)     { return x > T(0.0) ? T(1.0) : (x < T(0.0) ? T(-1.0) : T(0.0)); }\n\n"
    "template <typename StorageT, typename CompT>\n"
    "inline CompT lt_load(const StorageT* p, int64_t i) { return static_cast<CompT>(p[i]); }\n"
    "template <typename StorageT, typename CompT>\n"
    "inline void lt_store(StorageT* p, int64_t i, CompT v) { p[i] = static_cast<StorageT>(v); }\n\n"
    "template <int K>\n"
    "struct LtBroadcastDesc {\n"
    "  int32_t ndim;\n"
    "  int64_t sizes[8];\n"
    "  int64_t strides[K][8];\n"
    "};\n\n"
    "template <int K>\n"
    "inline void lt_decode_offsets(int64_t i, const LtBroadcastDesc<K>& d, int64_t (&offs)[K]) {\n"
    "  for (int k = 0; k < K; ++k) offs[k] = 0;\n"
    "  int64_t rem = i;\n"
    "  for (int dim = d.ndim - 1; dim >= 0; --dim) {\n"
    "    int64_t sz = d.sizes[dim];\n"
    "    int64_t coord = rem % sz;\n"
    "    rem /= sz;\n"
    "    for (int k = 0; k < K; ++k) offs[k] += coord * d.strides[k][dim];\n"
    "  }\n}\n"
    "} // namespace\n\n"))

(define (sym->sycl-source name expr vars . rest)
  "Generate a complete Intel Arc XPU SYCL C++ fused kernel source for `expr` over `vars`.
Supports `float32`, `float64`, and `sycl::half` (`float16`, computed in fp32), contiguous and
zero-copy up-to-8D strided broadcasting, and optional single-launch fused analytical backward (`autograd? = #t`)."
  (let* ((autograd? (if (pair? rest) (car rest) #t))
         (id        (%sym-gpu-ident name))
         (simp      (sym-simplify expr))
         (grads     (if autograd? (sym-grad simp vars) '()))
         (K         (length vars))
         (v-idxs    (let lp ((i 0) (vs vars) (acc '()))
                      (if (null? vs) (reverse acc) (lp (+ i 1) (cdr vs) (cons (cons (car vs) i) acc)))))
         (vmap      (map (lambda (v) (cons v (format "v_~a" (%sym-gpu-ident v)))) vars))
         (fwd-ex    (%sym->gpu-expr simp vmap "CompT"))
         (unpack-in (string-join
                      (map (lambda (vi)
                             (format "  const StorageT* in_~a = reinterpret_cast<const StorageT*>(ins[~a]);" (cdr vi) (cdr vi)))
                           v-idxs)
                      "\n"))
         (unpack-go (string-join
                      (map (lambda (vi)
                             (format "  StorageT* pg_~a = reinterpret_cast<StorageT*>(gouts[~a]);" (cdr vi) (cdr vi)))
                           v-idxs)
                      "\n"))
         (load-c    (string-join
                      (map (lambda (vi)
                             (let ((vn (%sym-gpu-ident (car vi))))
                               (format "      CompT v_~a = lt_load<StorageT, CompT>(in_~a, i); (void)v_~a;" vn (cdr vi) vn)))
                           v-idxs)
                      "\n"))
         (load-s    (string-join
                      (map (lambda (vi)
                             (let ((vn (%sym-gpu-ident (car vi))))
                               (format "      CompT v_~a = lt_load<StorageT, CompT>(in_~a, offs[~a]); (void)v_~a;" vn (cdr vi) (cdr vi) vn)))
                           v-idxs)
                      "\n"))
         (bwd-writes
          (if autograd?
              (string-join
                (map (lambda (vi g)
                       (format "      if (pg_~a) lt_store<StorageT, CompT>(pg_~a, i, go_v * (~a));"
                               (cdr vi) (cdr vi) (%sym->gpu-expr g vmap "CompT")))
                     v-idxs grads)
                "\n")
              "")))
    (string-append
      "// Auto-generated by LiTorch symbolic GPU codegen (Intel XPU / SYCL)\n"
      (%sycl-math-preamble)
      "template <typename StorageT, typename CompT>\n"
      (format "static void lt_xpu_launch_fwd_~a(const void* const* ins, void* out_v, int64_t N, int is_contig, const LtBroadcastDesc<~a>& desc, sycl::queue& q) {\n" id K)
      unpack-in "\n"
      "  StorageT* out = reinterpret_cast<StorageT*>(out_v);\n"
      "  if (is_contig) {\n"
      "    q.parallel_for(sycl::range<1>(static_cast<size_t>(N)), [=](sycl::id<1> idx) {\n"
      "      int64_t i = static_cast<int64_t>(idx[0]);\n"
      load-c "\n"
      (format "      lt_store<StorageT, CompT>(out, i, ~a);\n" fwd-ex)
      "    });\n"
      "  } else {\n"
      "    q.parallel_for(sycl::range<1>(static_cast<size_t>(N)), [=](sycl::id<1> idx) {\n"
      "      int64_t i = static_cast<int64_t>(idx[0]);\n"
      (format "      int64_t offs[~a];\n" K)
      (format "      lt_decode_offsets<~a>(i, desc, offs);\n" K)
      load-s "\n"
      (format "      lt_store<StorageT, CompT>(out, i, ~a);\n" fwd-ex)
      "    });\n  }\n}\n\n"
      (format "extern \"C\" void lt_sycl_fwd_~a(const void* const* ins, void* out, int64_t N, int dtype_id, int is_contig, int ndim, const int64_t* sizes, const int64_t* strides_flat, void* queue_ptr) {\n" id)
      "  if (N <= 0) return;\n"
      (format "  LtBroadcastDesc<~a> desc{};\n" K)
      "  if (!is_contig) {\n"
      "    desc.ndim = ndim;\n"
      "    for (int d = 0; d < ndim; ++d) {\n"
      "      desc.sizes[d] = sizes[d];\n"
      (format "      for (int k = 0; k < ~a; ++k) desc.strides[k][d] = strides_flat[k * ndim + d];\n" K)
      "    }\n  }\n"
      "  sycl::queue& q = *reinterpret_cast<sycl::queue*>(queue_ptr);\n"
      "  switch (dtype_id) {\n"
      (format "    case 0: lt_xpu_launch_fwd_~a<float, float>(ins, out, N, is_contig, desc, q); break;\n" id)
      (format "    case 1: lt_xpu_launch_fwd_~a<double, double>(ins, out, N, is_contig, desc, q); break;\n" id)
      (format "    case 2: lt_xpu_launch_fwd_~a<sycl::half, float>(ins, out, N, is_contig, desc, q); break;\n" id)
      "  }\n}\n"
      (if autograd?
          (string-append
            "\n"
            "template <typename StorageT, typename CompT>\n"
            (format "static void lt_xpu_launch_bwd_~a(const void* go_v_ptr, const void* const* ins, void* const* gouts, int64_t N, int is_contig, const LtBroadcastDesc<~a>& desc, sycl::queue& q) {\n" id K)
            "  const StorageT* go = reinterpret_cast<const StorageT*>(go_v_ptr);\n"
            unpack-in "\n"
            unpack-go "\n"
            "  if (is_contig) {\n"
            "    q.parallel_for(sycl::range<1>(static_cast<size_t>(N)), [=](sycl::id<1> idx) {\n"
            "      int64_t i = static_cast<int64_t>(idx[0]);\n"
            "      CompT go_v = lt_load<StorageT, CompT>(go, i);\n"
            load-c "\n"
            bwd-writes "\n"
            "    });\n"
            "  } else {\n"
            "    q.parallel_for(sycl::range<1>(static_cast<size_t>(N)), [=](sycl::id<1> idx) {\n"
            "      int64_t i = static_cast<int64_t>(idx[0]);\n"
            (format "      int64_t offs[~a];\n" K)
            (format "      lt_decode_offsets<~a>(i, desc, offs);\n" K)
            "      CompT go_v = lt_load<StorageT, CompT>(go, i);\n"
            load-s "\n"
            bwd-writes "\n"
            "    });\n  }\n}\n\n"
            (format "extern \"C\" void lt_sycl_bwd_~a(const void* go, const void* const* ins, void* const* gouts, int64_t N, int dtype_id, int is_contig, int ndim, const int64_t* sizes, const int64_t* strides_flat, void* queue_ptr) {\n" id)
            "  if (N <= 0) return;\n"
            (format "  LtBroadcastDesc<~a> desc{};\n" K)
            "  if (!is_contig) {\n"
            "    desc.ndim = ndim;\n"
            "    for (int d = 0; d < ndim; ++d) {\n"
            "      desc.sizes[d] = sizes[d];\n"
            (format "      for (int k = 0; k < ~a; ++k) desc.strides[k][d] = strides_flat[k * ndim + d];\n" K)
            "    }\n  }\n"
            "  sycl::queue& q = *reinterpret_cast<sycl::queue*>(queue_ptr);\n"
            "  switch (dtype_id) {\n"
            (format "    case 0: lt_xpu_launch_bwd_~a<float, float>(go, ins, gouts, N, is_contig, desc, q); break;\n" id)
            (format "    case 1: lt_xpu_launch_bwd_~a<double, double>(go, ins, gouts, N, is_contig, desc, q); break;\n" id)
            (format "    case 2: lt_xpu_launch_bwd_~a<sycl::half, float>(go, ins, gouts, N, is_contig, desc, q); break;\n" id)
            "  }\n}\n")
          ""))))

;; ---- Host-Side GPU Dispatch Helpers for sym->native-tensor / sym->native-autograd ----

(define (%sym-build-gpu-spec backend name expr vars autograd?)
  (let ((id (%sym-gpu-ident name))
        (K  (length vars)))
    (cond
      ((eq? backend 'cuda)
       (let ((cu (sym->cuda-source name expr vars autograd?))
             (decls (string-append
                      "#include <c10/cuda/CUDAStream.h>\n"
                      (format "extern \"C\" void lt_cuda_fwd_~a(const void* const*, void*, int64_t, int, int, int, const int64_t*, const int64_t*, void*);\n" id)
                      (if autograd?
                          (format "extern \"C\" void lt_cuda_bwd_~a(const void*, const void* const*, void* const*, int64_t, int, int, int, const int64_t*, const int64_t*, void*);\n" id)
                          ""))))
         (list 'cuda cu decls cu)))
      ((eq? backend 'mps)
       (let* ((msl (sym->metal-source name expr vars autograd?))
              (mm  (%sym->metal-mm-source name msl K autograd?))
              (decls (string-append
                       (format "extern \"C\" void lt_mps_fwd_~a(const void* const*, const int64_t*, void*, int64_t, int64_t, int, int, int, const int64_t*, const int64_t*);\n" id)
                       (if autograd?
                           (format "extern \"C\" void lt_mps_bwd_~a(const void*, int64_t, const void* const*, const int64_t*, void* const*, const int64_t*, uint32_t, int64_t, int, int, int, const int64_t*, const int64_t*);\n" id)
                           ""))))
         (list 'mps mm decls msl)))
      ((eq? backend 'xpu)
       (let ((sycl (sym->sycl-source name expr vars autograd?))
             (decls (string-append
                      "#include <c10/xpu/XPUStream.h>\n"
                      (format "extern \"C\" void lt_sycl_fwd_~a(const void* const*, void*, int64_t, int, int, int, const int64_t*, const int64_t*, void*);\n" id)
                      (if autograd?
                          (format "extern \"C\" void lt_sycl_bwd_~a(const void*, const void* const*, void* const*, int64_t, int, int, int, const int64_t*, const int64_t*, void*);\n" id)
                          ""))))
         (list 'xpu sycl decls sycl)))
      (else #f))))

(define (%sym-gpu-fwd-branch backend name vars indent)
  (let* ((id (%sym-gpu-ident name))
         (K  (length vars))
         (all-dev (string-join
                    (map (lambda (v)
                           (cond ((eq? backend 'cuda) (format "~a.is_cuda()" (%c-var-ident v)))
                                 ((eq? backend 'mps)  (format "~a.is_mps()" (%c-var-ident v)))
                                 ((eq? backend 'xpu)  (format "~a.is_xpu()" (%c-var-ident v)))))
                         vars)
                    " && "))
         (dtype-cond (cond ((eq? backend 'cuda)
                            "(lt_dtype == torch::kFloat32 || lt_dtype == torch::kFloat64 || lt_dtype == torch::kHalf || lt_dtype == torch::kBFloat16)")
                           ((eq? backend 'mps)
                            "(lt_dtype == torch::kFloat32 || lt_dtype == torch::kHalf)")
                           ((eq? backend 'xpu)
                            "(lt_dtype == torch::kFloat32 || lt_dtype == torch::kFloat64 || lt_dtype == torch::kHalf)"))))
    (string-append
      indent (format "if (~a && ~a) {\n" all-dev dtype-cond)
      indent "  int lt_dt = (lt_dtype == torch::kFloat32) ? 0 : (lt_dtype == torch::kFloat64) ? 1 : (lt_dtype == torch::kHalf) ? 2 : 3;\n"
      indent (format "  int64_t N = lt_bc[0].numel();\n")
      indent "  auto out = torch::empty(lt_bc[0].sizes(), lt_bc[0].options().dtype(lt_dtype));\n"
      indent "  if (N == 0) return out;\n"
      indent "  int ndim = static_cast<int>(lt_bc[0].dim());\n"
      indent "  bool all_contig = true;\n"
      indent "  bool can_strided = (ndim <= 8);\n"
      indent (format "  for (int k = 0; k < ~a; ++k) {\n" K)
      indent "    if (lt_bc[k].scalar_type() != lt_dtype) lt_bc[k] = lt_bc[k].to(lt_dtype);\n"
      indent "    if (!lt_bc[k].is_contiguous()) all_contig = false;\n"
      indent "    if (can_strided) { for (int d = 0; d < ndim; ++d) if (lt_bc[k].stride(d) < 0) can_strided = false; }\n"
      indent "  }\n"
      indent "  if (!all_contig && !can_strided) {\n"
      indent (format "    for (int k = 0; k < ~a; ++k) lt_bc[k] = lt_bc[k].contiguous();\n" K)
      indent "    all_contig = true;\n"
      indent "  }\n"
      indent "  int64_t sizes[8] = {0};\n"
      indent (format "  int64_t strides[~a * 8] = {0};\n" K)
      indent "  if (!all_contig) {\n"
      indent "    for (int d = 0; d < ndim; ++d) {\n"
      indent "      sizes[d] = lt_bc[0].size(d);\n"
      indent (format "      for (int k = 0; k < ~a; ++k) strides[k * ndim + d] = lt_bc[k].stride(d);\n" K)
      indent "    }\n"
      indent "  }\n"
      (cond
        ((eq? backend 'cuda)
         (string-append
           indent (format "  const void* in_ptrs[~a];\n" K)
           indent (format "  for (int k = 0; k < ~a; ++k) in_ptrs[k] = lt_bc[k].data_ptr();\n" K)
           indent "  void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(lt_bc[0].get_device()).stream());\n"
           indent (format "  lt_cuda_fwd_~a(in_ptrs, out.data_ptr(), N, lt_dt, all_contig ? 1 : 0, ndim, sizes, strides, stream);\n" id)))
        ((eq? backend 'mps)
         (string-append
           indent (format "  const void* in_bufs[~a]; int64_t in_offs[~a];\n" K K)
           indent (format "  for (int k = 0; k < ~a; ++k) { in_bufs[k] = lt_bc[k].storage().data(); in_offs[k] = lt_bc[k].storage_offset() * lt_bc[k].element_size(); }\n" K)
           indent (format "  lt_mps_fwd_~a(in_bufs, in_offs, out.storage().mutable_data(), out.storage_offset() * out.element_size(), N, lt_dt, all_contig ? 1 : 0, ndim, sizes, strides);\n" id)))
        ((eq? backend 'xpu)
         (string-append
           indent (format "  const void* in_ptrs[~a];\n" K)
           indent (format "  for (int k = 0; k < ~a; ++k) in_ptrs[k] = lt_bc[k].data_ptr();\n" K)
           indent "  void* qptr = reinterpret_cast<void*>(&c10::xpu::getCurrentXPUStream(lt_bc[0].get_device()).queue());\n"
           indent (format "  lt_sycl_fwd_~a(in_ptrs, out.data_ptr(), N, lt_dt, all_contig ? 1 : 0, ndim, sizes, strides, qptr);\n" id))))
      indent "  return out;\n"
      indent "} else ")))

(define (%sym-gpu-bwd-branch backend name vars indent)
  (let* ((id (%sym-gpu-ident name))
         (K  (length vars))
         (v-idxs (let lp ((i 0) (vs vars) (acc '()))
                   (if (null? vs) (reverse acc) (lp (+ i 1) (cdr vs) (cons (cons (car vs) i) acc)))))
         (all-dev (string-join
                    (cons
                      (cond ((eq? backend 'cuda) "v_grad_out.is_cuda()")
                            ((eq? backend 'mps)  "v_grad_out.is_mps()")
                            ((eq? backend 'xpu)  "v_grad_out.is_xpu()"))
                      (map (lambda (v)
                             (cond ((eq? backend 'cuda) (format "~a.is_cuda()" (%c-var-ident v)))
                                   ((eq? backend 'mps)  (format "~a.is_mps()" (%c-var-ident v)))
                                   ((eq? backend 'xpu)  (format "~a.is_xpu()" (%c-var-ident v)))))
                           vars))
                    " && "))
         (dtype-cond (cond ((eq? backend 'cuda)
                            "(lt_dtype == torch::kFloat32 || lt_dtype == torch::kFloat64 || lt_dtype == torch::kHalf || lt_dtype == torch::kBFloat16)")
                           ((eq? backend 'mps)
                            "(lt_dtype == torch::kFloat32 || lt_dtype == torch::kHalf)")
                           ((eq? backend 'xpu)
                            "(lt_dtype == torch::kFloat32 || lt_dtype == torch::kFloat64 || lt_dtype == torch::kHalf)")))
         (req-init (string-join
                     (map (lambda (vi)
                            (format "~a  bool req_~a = ~a.requires_grad();" indent (cdr vi) (%c-var-ident (car vi))))
                          v-idxs)
                     "\n"))
         (alloc-gs (string-join
                     (map (lambda (vi)
                            (format "~a  torch::Tensor g_~a = req_~a ? torch::empty(lt_bc[0].sizes(), lt_bc[0].options().dtype(lt_dtype)) : torch::Tensor();"
                                    indent (cdr vi) (cdr vi)))
                          v-idxs)
                     "\n"))
         (ret-gs (string-join
                   (map (lambda (vi)
                          (format "(req_~a ? lt_unbroadcast(g_~a, ~a.sizes()).to(~a.scalar_type()) : torch::Tensor())"
                                  (cdr vi) (cdr vi) (%c-var-ident (car vi)) (%c-var-ident (car vi))))
                        v-idxs)
                   ", ")))
    (string-append
      indent (format "if (~a && ~a) {\n" all-dev dtype-cond)
      indent "  int lt_dt = (lt_dtype == torch::kFloat32) ? 0 : (lt_dtype == torch::kFloat64) ? 1 : (lt_dtype == torch::kHalf) ? 2 : 3;\n"
      indent "  int64_t N = lt_bc[0].numel();\n"
      indent "  auto t_go = v_grad_out.detach().to(lt_dtype).expand(lt_bc[0].sizes()).contiguous();\n"
      req-init "\n"
      alloc-gs "\n"
      indent "  if (N > 0) {\n"
      indent "    int ndim = static_cast<int>(lt_bc[0].dim());\n"
      indent "    bool all_contig = true;\n"
      indent "    bool can_strided = (ndim <= 8);\n"
      indent (format "    for (int k = 0; k < ~a; ++k) {\n" K)
      indent "      if (lt_bc[k].scalar_type() != lt_dtype) lt_bc[k] = lt_bc[k].to(lt_dtype);\n"
      indent "      if (!lt_bc[k].is_contiguous()) all_contig = false;\n"
      indent "      if (can_strided) { for (int d = 0; d < ndim; ++d) if (lt_bc[k].stride(d) < 0) can_strided = false; }\n"
      indent "    }\n"
      indent "    if (!all_contig && !can_strided) {\n"
      indent (format "      for (int k = 0; k < ~a; ++k) lt_bc[k] = lt_bc[k].contiguous();\n" K)
      indent "      all_contig = true;\n"
      indent "    }\n"
      indent "    int64_t sizes[8] = {0};\n"
      indent (format "    int64_t strides[~a * 8] = {0};\n" K)
      indent "    if (!all_contig) {\n"
      indent "      for (int d = 0; d < ndim; ++d) {\n"
      indent "        sizes[d] = lt_bc[0].size(d);\n"
      indent (format "        for (int k = 0; k < ~a; ++k) strides[k * ndim + d] = lt_bc[k].stride(d);\n" K)
      indent "      }\n"
      indent "    }\n"
      (cond
        ((eq? backend 'cuda)
         (string-append
           indent (format "    const void* in_ptrs[~a]; void* gout_ptrs[~a];\n" K K)
           indent (format "    for (int k = 0; k < ~a; ++k) in_ptrs[k] = lt_bc[k].data_ptr();\n" K)
           (string-join (map (lambda (vi) (format "~a    gout_ptrs[~a] = req_~a ? g_~a.data_ptr() : nullptr;" indent (cdr vi) (cdr vi) (cdr vi))) v-idxs) "\n") "\n"
           indent "    void* stream = reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream(lt_bc[0].get_device()).stream());\n"
           indent (format "    lt_cuda_bwd_~a(t_go.data_ptr(), in_ptrs, gout_ptrs, N, lt_dt, all_contig ? 1 : 0, ndim, sizes, strides, stream);\n" id)))
        ((eq? backend 'mps)
         (string-append
           indent (format "    const void* in_bufs[~a]; int64_t in_offs[~a];\n" K K)
           indent (format "    void* gout_bufs[~a]; int64_t gout_offs[~a]; uint32_t mask = 0;\n" K K)
           indent (format "    for (int k = 0; k < ~a; ++k) { in_bufs[k] = lt_bc[k].storage().data(); in_offs[k] = lt_bc[k].storage_offset() * lt_bc[k].element_size(); }\n" K)
           (string-join
             (map (lambda (vi)
                    (format "~a    if (req_~a) { mask |= (1u << ~a); gout_bufs[~a] = g_~a.storage().mutable_data(); gout_offs[~a] = g_~a.storage_offset() * g_~a.element_size(); } else { gout_bufs[~a] = nullptr; gout_offs[~a] = 0; }"
                            indent (cdr vi) (cdr vi) (cdr vi) (cdr vi) (cdr vi) (cdr vi) (cdr vi) (cdr vi) (cdr vi)))
                  v-idxs)
             "\n") "\n"
           indent (format "    lt_mps_bwd_~a(t_go.storage().data(), t_go.storage_offset() * t_go.element_size(), in_bufs, in_offs, gout_bufs, gout_offs, mask, N, lt_dt, all_contig ? 1 : 0, ndim, sizes, strides);\n" id)))
        ((eq? backend 'xpu)
         (string-append
           indent (format "    const void* in_ptrs[~a]; void* gout_ptrs[~a];\n" K K)
           indent (format "    for (int k = 0; k < ~a; ++k) in_ptrs[k] = lt_bc[k].data_ptr();\n" K)
           (string-join (map (lambda (vi) (format "~a    gout_ptrs[~a] = req_~a ? g_~a.data_ptr() : nullptr;" indent (cdr vi) (cdr vi) (cdr vi))) v-idxs) "\n") "\n"
           indent "    void* qptr = reinterpret_cast<void*>(&c10::xpu::getCurrentXPUStream(lt_bc[0].get_device()).queue());\n"
           indent (format "    lt_sycl_bwd_~a(t_go.data_ptr(), in_ptrs, gout_ptrs, N, lt_dt, all_contig ? 1 : 0, ndim, sizes, strides, qptr);\n" id))))
      indent "  }\n"
      indent (format "  return {~a};\n" ret-gs)
      indent "} else ")))

(define (sym->native-tensor name expr vars)
  "Symbolically simplify `expr` and JIT-compile a broadcast-safe fused elementwise PyTorch Tensor kernel!
When a GPU backend (`cuda`, `mps`, or `xpu`) is active via `*gpu-codegen*`, compiles and links a true
single-launch fused GPU kernel (supporting fp32/fp64/fp16/bf16 and zero-copy strided broadcasting on
PyTorch's active GPU stream). Runs a fused OpenMP C++17 loop on CPU and falls back safely to on-device
LibTorch ops otherwise."
  (let* ((simp      (sym-simplify expr))
         (gpu-be    (gpu-codegen-active-backend))
         (gpu-spec  (if gpu-be (%sym-build-gpu-spec gpu-be name simp vars #f) #f))
         (v-idxs    (let lp ((i 0) (vs vars) (acc '()))
                      (if (null? vs) (reverse acc) (lp (+ i 1) (cdr vs) (cons (cons (car vs) i) acc)))))
         (vmap-cpu  (map (lambda (v) (cons v (format "(double)p_~a[i]" (%sym-gpu-ident v)))) vars))
         (vmap-dev  (map (lambda (vi) (cons (car vi) (format "lt_bc[~a]" (cdr vi)))) v-idxs))
         (cex       (%sym->c-expr simp vmap-cpu))
         (dev-ex    (if (%sym-has-var? simp)
                        (%sym->torch-cpp-expr simp vmap-dev)
                        (format "torch::full_like(lt_bc[0], ~a)" (%sym->c-expr simp vmap-cpu))))
         (sig       (append (list name)
                            (map (lambda (v) (list v 'tensor)) vars)
                            (list '-> 'tensor)))
         (detach-list (string-join (map (lambda (v) (format "~a.detach()" (%c-var-ident v))) vars) ", "))
         (dtype-promo (string-join
                        (map (lambda (v)
                               (format "  lt_dtype = c10::promoteTypes(lt_dtype, ~a.scalar_type());" (%c-var-ident v)))
                             (cdr vars))
                        "\n"))
         (all-cpu-cond (string-join
                         (map (lambda (v) (format "~a.is_cpu()" (%c-var-ident v))) vars)
                         " && "))
         (v0-id     (%sym-gpu-ident (car vars)))
         (prep-f32  (string-join
                      (map (lambda (vi)
                             (let ((vid (%sym-gpu-ident (car vi))))
                               (format "    auto t_~a = lt_bc[~a].to(torch::kFloat32).contiguous(); const float* p_~a = t_~a.data_ptr<float>();"
                                       vid (cdr vi) vid vid)))
                           v-idxs)
                      "\n"))
         (prep-f64  (string-join
                      (map (lambda (vi)
                             (let ((vid (%sym-gpu-ident (car vi))))
                               (format "    auto t_~a = lt_bc[~a].to(torch::kFloat64).contiguous(); const double* p_~a = t_~a.data_ptr<double>();"
                                       vid (cdr vi) vid vid)))
                           v-idxs)
                      "\n"))
         (cast-bc   (string-join
                      (map (lambda (vi)
                             (format "    lt_bc[~a] = lt_bc[~a].to(lt_dtype);" (cdr vi) (cdr vi)))
                           v-idxs)
                      "\n"))
         (gpu-branch (if gpu-be (%sym-gpu-fwd-branch gpu-be name vars "  ") "  "))
         (cbody  (string-append
                   "([&]() -> torch::Tensor {\n"
                   (format "  auto lt_bc = torch::broadcast_tensors({~a});\n" detach-list)
                   (format "  auto lt_dtype = ~a.scalar_type();\n" (%c-var-ident (car vars)))
                   (if (string=? dtype-promo "") "" (string-append dtype-promo "\n"))
                   "  if (!c10::isFloatingType(lt_dtype)) lt_dtype = torch::kFloat32;\n"
                   gpu-branch
                   (format "if (~a && lt_dtype == torch::kFloat32) {\n" all-cpu-cond)
                   prep-f32 "\n"
                   (format "    int64_t N = t_~a.numel();\n" v0-id)
                   (format "    auto out = torch::empty_like(t_~a);\n" v0-id)
                   "    float* po = out.data_ptr<float>();\n"
                   "    #pragma omp parallel for schedule(static) if(N >= 4096)\n"
                   "    for (int64_t i = 0; i < N; ++i) {\n"
                   (format "      po[i] = (float)(~a);\n" cex)
                   "    }\n"
                   "    return out;\n"
                   (format "  } else if (~a && lt_dtype == torch::kFloat64) {\n" all-cpu-cond)
                   prep-f64 "\n"
                   (format "    int64_t N = t_~a.numel();\n" v0-id)
                   (format "    auto out = torch::empty_like(t_~a);\n" v0-id)
                   "    double* po = out.data_ptr<double>();\n"
                   "    #pragma omp parallel for schedule(static) if(N >= 4096)\n"
                   "    for (int64_t i = 0; i < N; ++i) {\n"
                   (format "      po[i] = (double)(~a);\n" cex)
                   "    }\n"
                   "    return out;\n"
                   "  } else {\n"
                   cast-bc "\n"
                   (format "    return (~a).to(lt_dtype);\n" dev-ex)
                   "  }\n})()")))
    (%compile-native-module-impl (list (list sig `(c-inline ,cbody))) gpu-spec)
    (eval name)))

(define (sym->native-autograd name expr vars)
  "Symbolically simplify `expr`, derive exact analytical partial derivatives via `sym-diff`,
and JIT-compile a broadcast-safe fused PyTorch autograd kernel (`define-native-autograd`)!
When a GPU backend (`cuda`, `mps`, or `xpu`) is active via `*gpu-codegen*`, compiles and links true
single-launch fused GPU forward and analytical backward kernels (supporting fp32/fp64/fp16/bf16 and
zero-copy strided broadcasting on PyTorch's active GPU stream). Uses OpenMP single-pass loops on CPU
and falls back cleanly to on-device LibTorch ops otherwise."
  (let* ((simp      (sym-simplify expr))
         (grads     (sym-grad simp vars))
         (gpu-be    (gpu-codegen-active-backend))
         (gpu-spec  (if gpu-be (%sym-build-gpu-spec gpu-be name simp vars #t) #f))
         (v-idxs    (let lp ((i 0) (vs vars) (acc '()))
                      (if (null? vs) (reverse acc) (lp (+ i 1) (cdr vs) (cons (cons (car vs) i) acc)))))
         (vmap-cpu  (map (lambda (v) (cons v (format "(double)p_~a[i]" (%sym-gpu-ident v)))) vars))
         (vmap-dev  (map (lambda (vi) (cons (car vi) (format "lt_bc[~a]" (cdr vi)))) v-idxs))
         (f-cex     (%sym->c-expr simp vmap-cpu))
         (f-dev-ex  (if (%sym-has-var? simp)
                        (%sym->torch-cpp-expr simp vmap-dev)
                        (format "torch::full_like(lt_bc[0], ~a)" (%sym->c-expr simp vmap-cpu))))
         (sig       (append (list name)
                            (map (lambda (v) (list v 'tensor)) vars)
                            (list '-> 'tensor)))
         (detach-list (string-join (map (lambda (v) (format "~a.detach()" (%c-var-ident v))) vars) ", "))
         (dtype-promo (string-join
                        (map (lambda (v)
                               (format "    lt_dtype = c10::promoteTypes(lt_dtype, ~a.scalar_type());" (%c-var-ident v)))
                             (cdr vars))
                        "\n"))
         (all-cpu-cond (string-join
                         (map (lambda (v) (format "~a.is_cpu()" (%c-var-ident v))) vars)
                         " && "))
         (v0-id     (%sym-gpu-ident (car vars)))
         (prep-f32  (string-join
                      (map (lambda (vi)
                             (let ((vid (%sym-gpu-ident (car vi))))
                               (format "      auto t_~a = lt_bc[~a].to(torch::kFloat32).contiguous(); const float* p_~a = t_~a.data_ptr<float>();"
                                       vid (cdr vi) vid vid)))
                           v-idxs)
                      "\n"))
         (prep-f64  (string-join
                      (map (lambda (vi)
                             (let ((vid (%sym-gpu-ident (car vi))))
                               (format "      auto t_~a = lt_bc[~a].to(torch::kFloat64).contiguous(); const double* p_~a = t_~a.data_ptr<double>();"
                                       vid (cdr vi) vid vid)))
                           v-idxs)
                      "\n"))
         (cast-bc   (string-join
                      (map (lambda (vi)
                             (format "      lt_bc[~a] = lt_bc[~a].to(lt_dtype);" (cdr vi) (cdr vi)))
                           v-idxs)
                      "\n"))
         (gpu-fwd-branch (if gpu-be (%sym-gpu-fwd-branch gpu-be name vars "    ") "    "))
         (fwd-c (string-append
                  "([&]() -> torch::Tensor {\n"
                  (format "    auto lt_bc = torch::broadcast_tensors({~a});\n" detach-list)
                  (format "    auto lt_dtype = ~a.scalar_type();\n" (%c-var-ident (car vars)))
                  (if (string=? dtype-promo "") "" (string-append dtype-promo "\n"))
                  "    if (!c10::isFloatingType(lt_dtype)) lt_dtype = torch::kFloat32;\n"
                  gpu-fwd-branch
                  (format "if (~a && lt_dtype == torch::kFloat32) {\n" all-cpu-cond)
                  prep-f32 "\n"
                  (format "      int64_t N = t_~a.numel();\n" v0-id)
                  (format "      auto out = torch::empty_like(t_~a);\n" v0-id)
                  "      float* po = out.data_ptr<float>();\n"
                  "      #pragma omp parallel for schedule(static) if(N >= 4096)\n"
                  "      for (int64_t i = 0; i < N; ++i) {\n"
                  (format "        po[i] = (float)(~a);\n" f-cex)
                  "      }\n"
                  "      return out;\n"
                  (format "    } else if (~a && lt_dtype == torch::kFloat64) {\n" all-cpu-cond)
                  prep-f64 "\n"
                  (format "      int64_t N = t_~a.numel();\n" v0-id)
                  (format "      auto out = torch::empty_like(t_~a);\n" v0-id)
                  "      double* po = out.data_ptr<double>();\n"
                  "      #pragma omp parallel for schedule(static) if(N >= 4096)\n"
                  "      for (int64_t i = 0; i < N; ++i) {\n"
                  (format "        po[i] = (double)(~a);\n" f-cex)
                  "      }\n"
                  "      return out;\n"
                  "    } else {\n"
                  cast-bc "\n"
                  (format "      return (~a).to(lt_dtype);\n" f-dev-ex)
                  "    }\n  })()"))
         (bwd-allocs-f32 (string-join
                           (map (lambda (v)
                                  (let ((vid (%sym-gpu-ident v)))
                                    (format "      auto g_~a = torch::empty_like(t_~a); float* pg_~a = g_~a.data_ptr<float>();"
                                            vid vid vid vid)))
                                vars)
                           "\n"))
         (bwd-allocs-f64 (string-join
                           (map (lambda (v)
                                  (let ((vid (%sym-gpu-ident v)))
                                    (format "      auto g_~a = torch::empty_like(t_~a); double* pg_~a = g_~a.data_ptr<double>();"
                                            vid vid vid vid)))
                                vars)
                           "\n"))
         (bwd-body-f32 (string-join
                         (map (lambda (v g)
                                (format "        pg_~a[i] = (float)((double)p_go[i] * (~a));"
                                        (%sym-gpu-ident v) (%sym->c-expr g vmap-cpu)))
                              vars grads)
                         "\n"))
         (bwd-body-f64 (string-join
                         (map (lambda (v g)
                                (format "        pg_~a[i] = (double)p_go[i] * (~a);"
                                        (%sym-gpu-ident v) (%sym->c-expr g vmap-cpu)))
                              vars grads)
                         "\n"))
         (bwd-ret-cpu (string-join
                        (map (lambda (v)
                               (format "(~a.requires_grad() ? lt_unbroadcast(g_~a, ~a.sizes()).to(~a.scalar_type()) : torch::Tensor())"
                                       (%c-var-ident v) (%sym-gpu-ident v) (%c-var-ident v) (%c-var-ident v)))
                             vars)
                        ", "))
         (bwd-dev-stmts (string-join
                          (map (lambda (v g)
                                 (let ((gv (if (and (number? g) (= g 0))
                                               (format "(~a.requires_grad() ? torch::zeros_like(~a) : torch::Tensor())"
                                                       (%c-var-ident v) (%c-var-ident v))
                                               (format "(~a.requires_grad() ? lt_unbroadcast(t_go * (~a), ~a.sizes()).to(~a.scalar_type()) : torch::Tensor())"
                                                       (%c-var-ident v)
                                                       (%sym->torch-cpp-expr g vmap-dev)
                                                       (%c-var-ident v)
                                                       (%c-var-ident v)))))
                                   (format "      torch::Tensor g_~a = ~a;" (%sym-gpu-ident v) gv)))
                               vars grads)
                          "\n"))
         (bwd-ret-dev (string-join (map (lambda (v) (format "g_~a" (%sym-gpu-ident v))) vars) ", "))
         (gpu-bwd-branch (if gpu-be (%sym-gpu-bwd-branch gpu-be name vars "    ") "    "))
         (bwd-c (string-append
                  "([&]() -> std::vector<torch::Tensor> {\n"
                  (%sym-unbroadcast-helper-cpp "    ")
                  (format "    auto lt_bc = torch::broadcast_tensors({~a});\n" detach-list)
                  (format "    auto lt_dtype = ~a.scalar_type();\n" (%c-var-ident (car vars)))
                  (if (string=? dtype-promo "") "" (string-append dtype-promo "\n"))
                  "    if (!c10::isFloatingType(lt_dtype)) lt_dtype = torch::kFloat32;\n"
                  gpu-bwd-branch
                  (format "if (v_grad_out.is_cpu() && ~a && lt_dtype == torch::kFloat32) {\n" all-cpu-cond)
                  "      auto t_go = v_grad_out.detach().to(torch::kFloat32).expand(lt_bc[0].sizes()).contiguous();\n"
                  "      const float* p_go = t_go.data_ptr<float>();\n"
                  prep-f32 "\n"
                  (format "      int64_t N = t_~a.numel();\n" v0-id)
                  bwd-allocs-f32 "\n"
                  "      #pragma omp parallel for schedule(static) if(N >= 4096)\n"
                  "      for (int64_t i = 0; i < N; ++i) {\n"
                  bwd-body-f32 "\n"
                  "      }\n"
                  (format "      return {~a};\n" bwd-ret-cpu)
                  (format "    } else if (v_grad_out.is_cpu() && ~a && lt_dtype == torch::kFloat64) {\n" all-cpu-cond)
                  "      auto t_go = v_grad_out.detach().to(torch::kFloat64).expand(lt_bc[0].sizes()).contiguous();\n"
                  "      const double* p_go = t_go.data_ptr<double>();\n"
                  prep-f64 "\n"
                  (format "      int64_t N = t_~a.numel();\n" v0-id)
                  bwd-allocs-f64 "\n"
                  "      #pragma omp parallel for schedule(static) if(N >= 4096)\n"
                  "      for (int64_t i = 0; i < N; ++i) {\n"
                  bwd-body-f64 "\n"
                  "      }\n"
                  (format "      return {~a};\n" bwd-ret-cpu)
                  "    } else {\n"
                  "      auto t_go = v_grad_out.detach().to(lt_dtype);\n"
                  cast-bc "\n"
                  bwd-dev-stmts "\n"
                  (format "      return {~a};\n" bwd-ret-dev)
                  "    }\n  })()")))
    (%compile-native-autograd-impl
      sig
      `((forward (c-inline ,fwd-c))
        (backward (grad_out) (c-inline ,bwd-c)))
      gpu-spec)
    (eval name)))
