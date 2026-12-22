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

(define (sym->native-tensor name expr vars)
  "Symbolically simplify `expr` and JIT-compile a broadcast-safe fused OpenMP C++17 elementwise PyTorch Tensor kernel!
Runs a single-pass fused OpenMP C++17 loop on CPU (preserving float32/float64 precision and full PyTorch broadcasting)
and automatically executes on-device via LibTorch C++ ops without host-device transfers for GPU or fp16/bf16 tensors."
  (let* ((simp      (sym-simplify expr))
         (n-vars    (length vars))
         (v-idxs    (let lp ((i 0) (vs vars) (acc '()))
                      (if (null? vs) (reverse acc) (lp (+ i 1) (cdr vs) (cons (cons (car vs) i) acc)))))
         (vmap-cpu  (map (lambda (v) (cons v (format "(double)p_~a[i]" v))) vars))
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
         (prep-f32  (string-join
                      (map (lambda (vi)
                             (format "    auto t_~a = lt_bc[~a].to(torch::kFloat32).contiguous(); const float* p_~a = t_~a.data_ptr<float>();"
                                     (car vi) (cdr vi) (car vi) (car vi)))
                           v-idxs)
                      "\n"))
         (prep-f64  (string-join
                      (map (lambda (vi)
                             (format "    auto t_~a = lt_bc[~a].to(torch::kFloat64).contiguous(); const double* p_~a = t_~a.data_ptr<double>();"
                                     (car vi) (cdr vi) (car vi) (car vi)))
                           v-idxs)
                      "\n"))
         (cast-bc   (string-join
                      (map (lambda (vi)
                             (format "    lt_bc[~a] = lt_bc[~a].to(lt_dtype);" (cdr vi) (cdr vi)))
                           v-idxs)
                      "\n"))
         (cbody  (string-append
                   "([&]() -> torch::Tensor {\n"
                   (format "  auto lt_bc = torch::broadcast_tensors({~a});\n" detach-list)
                   (format "  auto lt_dtype = ~a.scalar_type();\n" (%c-var-ident (car vars)))
                   (if (string=? dtype-promo "") "" (string-append dtype-promo "\n"))
                   "  if (!c10::isFloatingType(lt_dtype)) lt_dtype = torch::kFloat32;\n"
                   (format "  if (~a && lt_dtype == torch::kFloat32) {\n" all-cpu-cond)
                   prep-f32 "\n"
                   (format "    int64_t N = t_~a.numel();\n" (car vars))
                   (format "    auto out = torch::empty_like(t_~a);\n" (car vars))
                   "    float* po = out.data_ptr<float>();\n"
                   "    #pragma omp parallel for schedule(static) if(N >= 4096)\n"
                   "    for (int64_t i = 0; i < N; ++i) {\n"
                   (format "      po[i] = (float)(~a);\n" cex)
                   "    }\n"
                   "    return out;\n"
                   (format "  } else if (~a && lt_dtype == torch::kFloat64) {\n" all-cpu-cond)
                   prep-f64 "\n"
                   (format "    int64_t N = t_~a.numel();\n" (car vars))
                   (format "    auto out = torch::empty_like(t_~a);\n" (car vars))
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
    (eval `(define-native ,sig (c-inline ,cbody)))
    (eval name)))

(define (sym->native-autograd name expr vars)
  "Symbolically simplify `expr`, derive exact analytical partial derivatives via `sym-diff`,
and JIT-compile a broadcast-safe fused C++17 PyTorch autograd kernel (`define-native-autograd`)!
Uses OpenMP single-pass loops on CPU (float32/float64) with exact unbroadcast gradient reduction,
and executes natively on-device via LibTorch ops without host-device transfers for GPU or fp16/bf16 tensors."
  (let* ((simp      (sym-simplify expr))
         (grads     (sym-grad simp vars))
         (v-idxs    (let lp ((i 0) (vs vars) (acc '()))
                      (if (null? vs) (reverse acc) (lp (+ i 1) (cdr vs) (cons (cons (car vs) i) acc)))))
         (vmap-cpu  (map (lambda (v) (cons v (format "(double)p_~a[i]" v))) vars))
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
         (prep-f32  (string-join
                      (map (lambda (vi)
                             (format "      auto t_~a = lt_bc[~a].to(torch::kFloat32).contiguous(); const float* p_~a = t_~a.data_ptr<float>();"
                                     (car vi) (cdr vi) (car vi) (car vi)))
                           v-idxs)
                      "\n"))
         (prep-f64  (string-join
                      (map (lambda (vi)
                             (format "      auto t_~a = lt_bc[~a].to(torch::kFloat64).contiguous(); const double* p_~a = t_~a.data_ptr<double>();"
                                     (car vi) (cdr vi) (car vi) (car vi)))
                           v-idxs)
                      "\n"))
         (cast-bc   (string-join
                      (map (lambda (vi)
                             (format "      lt_bc[~a] = lt_bc[~a].to(lt_dtype);" (cdr vi) (cdr vi)))
                           v-idxs)
                      "\n"))
         (fwd-c (string-append
                  "([&]() -> torch::Tensor {\n"
                  (format "    auto lt_bc = torch::broadcast_tensors({~a});\n" detach-list)
                  (format "    auto lt_dtype = ~a.scalar_type();\n" (%c-var-ident (car vars)))
                  (if (string=? dtype-promo "") "" (string-append dtype-promo "\n"))
                  "    if (!c10::isFloatingType(lt_dtype)) lt_dtype = torch::kFloat32;\n"
                  (format "    if (~a && lt_dtype == torch::kFloat32) {\n" all-cpu-cond)
                  prep-f32 "\n"
                  (format "      int64_t N = t_~a.numel();\n" (car vars))
                  (format "      auto out = torch::empty_like(t_~a);\n" (car vars))
                  "      float* po = out.data_ptr<float>();\n"
                  "      #pragma omp parallel for schedule(static) if(N >= 4096)\n"
                  "      for (int64_t i = 0; i < N; ++i) {\n"
                  (format "        po[i] = (float)(~a);\n" f-cex)
                  "      }\n"
                  "      return out;\n"
                  (format "    } else if (~a && lt_dtype == torch::kFloat64) {\n" all-cpu-cond)
                  prep-f64 "\n"
                  (format "      int64_t N = t_~a.numel();\n" (car vars))
                  (format "      auto out = torch::empty_like(t_~a);\n" (car vars))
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
                                  (format "      auto g_~a = torch::empty_like(t_~a); float* pg_~a = g_~a.data_ptr<float>();"
                                          v v v v))
                                vars)
                           "\n"))
         (bwd-allocs-f64 (string-join
                           (map (lambda (v)
                                  (format "      auto g_~a = torch::empty_like(t_~a); double* pg_~a = g_~a.data_ptr<double>();"
                                          v v v v))
                                vars)
                           "\n"))
         (bwd-body-f32 (string-join
                         (map (lambda (v g)
                                (format "        pg_~a[i] = (float)((double)p_go[i] * (~a));"
                                        v (%sym->c-expr g vmap-cpu)))
                              vars grads)
                         "\n"))
         (bwd-body-f64 (string-join
                         (map (lambda (v g)
                                (format "        pg_~a[i] = (double)p_go[i] * (~a);"
                                        v (%sym->c-expr g vmap-cpu)))
                              vars grads)
                         "\n"))
         (bwd-ret-cpu (string-join
                        (map (lambda (v)
                               (format "(~a.requires_grad() ? lt_unbroadcast(g_~a, ~a.sizes()).to(~a.scalar_type()) : torch::Tensor())"
                                       (%c-var-ident v) v (%c-var-ident v) (%c-var-ident v)))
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
                                   (format "      torch::Tensor g_~a = ~a;" v gv)))
                               vars grads)
                          "\n"))
         (bwd-ret-dev (string-join (map (lambda (v) (format "g_~a" v)) vars) ", "))
         (bwd-c (string-append
                  "([&]() -> std::vector<torch::Tensor> {\n"
                  (%sym-unbroadcast-helper-cpp "    ")
                  (format "    auto lt_bc = torch::broadcast_tensors({~a});\n" detach-list)
                  (format "    auto lt_dtype = ~a.scalar_type();\n" (%c-var-ident (car vars)))
                  (if (string=? dtype-promo "") "" (string-append dtype-promo "\n"))
                  "    if (!c10::isFloatingType(lt_dtype)) lt_dtype = torch::kFloat32;\n"
                  (format "    if (v_grad_out.is_cpu() && ~a && lt_dtype == torch::kFloat32) {\n" all-cpu-cond)
                  "      auto t_go = v_grad_out.detach().to(torch::kFloat32).expand(lt_bc[0].sizes()).contiguous();\n"
                  "      const float* p_go = t_go.data_ptr<float>();\n"
                  prep-f32 "\n"
                  (format "      int64_t N = t_~a.numel();\n" (car vars))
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
                  (format "      int64_t N = t_~a.numel();\n" (car vars))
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
    (eval `(define-native-autograd ,sig
             (forward (c-inline ,fwd-c))
             (backward (grad_out) (c-inline ,bwd-c))))
    (eval name)))
