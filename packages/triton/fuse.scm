;; ============================================================================
;; packages/triton/fuse.scm — Homoiconic Elementwise GPU Fuser + Auto-Differentiator
;; ============================================================================
;;
;; Takes any plain LiTorch elementwise expression, e.g.:
;;   (define-triton-fused (fused-gate x y)
;;     (+ (* (nn-sigmoid (+ x y)) (tanh x)) (* 0.5 y)))
;;
;; And automatically:
;;   1. Lowers the S-expression AST into an SSA forward tape
;;   2. Synthesizes exact source-to-source reverse-mode AD (VJP) in registers
;;   3. Emits BOTH forward AND backward `@triton.jit` GPU kernels
;;   4. AOT-compiles them to SPIR-V (Intel Arc XPU) or CUBIN/PTX (CUDA) on first call
;;   5. Wraps them in PyTorch's native `autograd-function` (zero Python at runtime!)
;;   6. Automatically falls back to eager LiTorch execution on CPU tensors

(define (%triton-fuse-normalize-op op)
  (cond
    ((memq op '(nn-sigmoid sigmoid))   'sigmoid)
    ((memq op '(nn-relu relu))         'relu)
    ((memq op '(nn-silu silu))         'silu)
    ((memq op '(nn-gelu gelu))         'gelu)
    ((memq op '(nn-softplus softplus)) 'softplus)
    ((memq op '(expt pow **))          'pow)
    ((memq op '(maximum max))          'maximum)
    ((memq op '(minimum min))          'minimum)
    (else op)))

(define (%triton-fuse-build-tape expr params)
  ;; Lower `expr` into a reverse-ordered SSA tape of `(id op args...)` entries
  ;; plus the final expression's SSA variable string.
  ;; Each input parameter `p` maps to `in_<ident(p)>`.
  (let ((counter 0)
        (tape '()))
    (define (fresh)
      (set! counter (+ counter 1))
      (string-append "_v" (number->string counter)))
    (define (emit! op . args)
      (let ((id (fresh)))
        (set! tape (cons (cons id (cons op args)) tape))
        id))
    (define (lower e env)
      (cond
        ((number? e)
         (let ((s (number->string (if (integer? e) (* 1.0 e) e))))
           (emit! 'const s)))
        ((symbol? e)
         (let ((hit (assq e env)))
           (if hit
               (cdr hit)
               (error "define-triton-fused: unbound variable in expression" e))))
        ((not (pair? e))
         (error "define-triton-fused: unsupported expression" e))
        (else
         (let ((head (car e))
               (args (cdr e)))
           (cond
             ;; let / let*
             ((or (eq? head 'let) (eq? head 'let*))
              (let ((bindings (cadr e))
                    (body (cddr e)))
                (let loop ((bs bindings) (cur-env env))
                  (if (null? bs)
                      (let bloop ((fs body) (last-v #f))
                        (if (null? fs)
                            last-v
                            (bloop (cdr fs) (lower (car fs) cur-env))))
                      (let* ((b (car bs))
                             (val-v (lower (cadr b) (if (eq? head 'let*) cur-env env))))
                        (loop (cdr bs) (cons (cons (car b) val-v) cur-env)))))))
             (else
              (let ((op (%triton-fuse-normalize-op head)))
                (cond
                  ;; N-ary + and *
                  ((eq? op '+)
                   (cond
                     ((null? args) (emit! 'const "0.0"))
                     ((null? (cdr args)) (lower (car args) env))
                     (else
                      (let loop ((xs (cdr args)) (acc (lower (car args) env)))
                        (if (null? xs)
                            acc
                            (loop (cdr xs) (emit! '+ acc (lower (car xs) env))))))))
                  ((eq? op '*)
                   (cond
                     ((null? args) (emit! 'const "1.0"))
                     ((null? (cdr args)) (lower (car args) env))
                     (else
                      (let loop ((xs (cdr args)) (acc (lower (car args) env)))
                        (if (null? xs)
                            acc
                            (loop (cdr xs) (emit! '* acc (lower (car xs) env))))))))
                  ;; Unary/binary/n-ary -
                  ((eq? op '-)
                   (cond
                     ((null? (cdr args)) (emit! 'neg (lower (car args) env)))
                     (else
                      (let loop ((xs (cdr args)) (acc (lower (car args) env)))
                        (if (null? xs)
                            acc
                            (loop (cdr xs) (emit! '- acc (lower (car xs) env))))))))
                  ;; Binary /
                  ((eq? op '/)
                   (if (= (length args) 1)
                       (emit! '/ (emit! 'const "1.0") (lower (car args) env))
                       (let loop ((xs (cdr args)) (acc (lower (car args) env)))
                         (if (null? xs)
                             acc
                             (loop (cdr xs) (emit! '/ acc (lower (car xs) env)))))))
                  ;; Unary ops
                  ((memq op '(neg exp log sqrt abs sin cos tanh sigmoid relu silu gelu softplus square))
                   (emit! op (lower (car args) env)))
                  ;; Binary ops
                  ((memq op '(pow maximum minimum))
                   (if (and (eq? op 'pow) (number? (cadr args)))
                       ;; Specialize constant exponent for fast, exact backward
                       (emit! 'pow-const (lower (car args) env)
                              (number->string (* 1.0 (cadr args))))
                       (emit! op (lower (car args) env) (lower (cadr args) env))))
                  ;; Clamp: (clamp x lo hi)
                  ((eq? op 'clamp)
                   (emit! 'clamp (lower (car args) env)
                          (lower (cadr args) env)
                          (lower (caddr args) env)))
                  (else
                   (error "define-triton-fused: unsupported operator" head))))))))))
    (let* ((init-env (map (lambda (p) (cons p (string-append "_in_" (%triton-ident p)))) params))
           (out-var (lower expr init-env)))
      (list (reverse tape) out-var))))

(define (%triton-fuse-emit-fwd-step step)
  (let ((id (car step))
        (op (cadr step))
        (args (cddr step)))
    (string-append
      "    " id " = "
      (cond
        ((eq? op 'const)    (car args))
        ((eq? op '+)        (string-append "(" (car args) " + " (cadr args) ")"))
        ((eq? op '-)        (string-append "(" (car args) " - " (cadr args) ")"))
        ((eq? op '*)        (string-append "(" (car args) " * " (cadr args) ")"))
        ((eq? op '/)        (string-append "(" (car args) " / " (cadr args) ")"))
        ((eq? op 'neg)      (string-append "(-" (car args) ")"))
        ((eq? op 'square)   (string-append "(" (car args) " * " (car args) ")"))
        ((eq? op 'exp)      (string-append "tl.exp(" (car args) ")"))
        ((eq? op 'log)      (string-append "tl.log(" (car args) ")"))
        ((eq? op 'sqrt)     (string-append "tl.sqrt(" (car args) ")"))
        ((eq? op 'abs)      (string-append "tl.abs(" (car args) ")"))
        ((eq? op 'sin)      (string-append "tl.sin(" (car args) ")"))
        ((eq? op 'cos)      (string-append "tl.cos(" (car args) ")"))
        ((eq? op 'tanh)     (string-append "_lt_tanh(" (car args) ")"))
        ((eq? op 'sigmoid)  (string-append "tl.sigmoid(" (car args) ")"))
        ((eq? op 'relu)     (string-append "tl.maximum(" (car args) ", 0.0)"))
        ((eq? op 'silu)     (string-append "(" (car args) " * tl.sigmoid(" (car args) "))"))
        ((eq? op 'gelu)     (string-append "_lt_gelu(" (car args) ")"))
        ((eq? op 'softplus) (string-append "_lt_softplus(" (car args) ")"))
        ((eq? op 'pow-const)
         (let ((x (car args)) (p (cadr args)))
           (cond
             ((string=? p "2.0") (string-append "(" x " * " x ")"))
             ((string=? p "3.0") (string-append "(" x " * " x " * " x ")"))
             ((string=? p "0.5") (string-append "tl.sqrt(" x ")"))
             (else (string-append "tl.exp(" p " * tl.log(tl.abs(" x ") + 1e-30))")))))
        ((eq? op 'pow)
         (string-append "tl.exp(" (cadr args) " * tl.log(tl.abs(" (car args) ") + 1e-30))"))
        ((eq? op 'maximum)  (string-append "tl.maximum(" (car args) ", " (cadr args) ")"))
        ((eq? op 'minimum)  (string-append "tl.minimum(" (car args) ", " (cadr args) ")"))
        ((eq? op 'clamp)    (string-append "tl.minimum(tl.maximum(" (car args) ", " (cadr args) "), " (caddr args) ")"))
        (else (error "define-triton-fused: unknown SSA op" op))))))

(define (%triton-fuse-emit-bwd-step step)
  ;; Emit reverse-mode adjoint updates for one SSA step (assuming `_adj_<v>` variables exist).
  (let* ((id (car step))
         (op (cadr step))
         (args (cddr step))
         (g (string-append "_g" id)))
    (define (acc var expr)
      (string-append "    _g" var " = _g" var " + (" expr ")"))
    (cond
      ((eq? op 'const) '())
      ((eq? op '+)
       (list (acc (car args) g)
             (acc (cadr args) g)))
      ((eq? op '-)
       (list (acc (car args) g)
             (acc (cadr args) (string-append "(-" g ")"))))
      ((eq? op '*)
       (list (acc (car args) (string-append g " * " (cadr args)))
             (acc (cadr args) (string-append g " * " (car args)))))
      ((eq? op '/)
       (let ((a (car args)) (b (cadr args)))
         (list (acc a (string-append g " / " b))
               (acc b (string-append "(-" g " * " a " / (" b " * " b "))")))))
      ((eq? op 'neg)
       (list (acc (car args) (string-append "(-" g ")"))))
      ((eq? op 'square)
       (list (acc (car args) (string-append g " * 2.0 * " (car args)))))
      ((eq? op 'exp)
       (list (acc (car args) (string-append g " * " id))))
      ((eq? op 'log)
       (list (acc (car args) (string-append g " / " (car args)))))
      ((eq? op 'sqrt)
       (list (acc (car args) (string-append g " / (2.0 * " id ")"))))
      ((eq? op 'abs)
       (list (acc (car args) (string-append "tl.where(" (car args) " >= 0.0, " g ", -" g ")"))))
      ((eq? op 'sin)
       (list (acc (car args) (string-append g " * tl.cos(" (car args) ")"))))
      ((eq? op 'cos)
       (list (acc (car args) (string-append "(-" g " * tl.sin(" (car args) "))"))))
      ((eq? op 'tanh)
       (list (acc (car args) (string-append g " * (1.0 - " id " * " id ")"))))
      ((eq? op 'sigmoid)
       (list (acc (car args) (string-append g " * " id " * (1.0 - " id ")"))))
      ((eq? op 'relu)
       (list (acc (car args) (string-append "tl.where(" (car args) " > 0.0, " g ", 0.0)"))))
      ((eq? op 'silu)
       (let ((x (car args)))
         (list (string-append "    _sig_" id " = tl.sigmoid(" x ")")
               (acc x (string-append g " * _sig_" id " * (1.0 + " x " * (1.0 - _sig_" id "))")))))
      ((eq? op 'gelu)
       (let ((x (car args)))
         (list (string-append "    _cdf_" id " = 0.5 * (1.0 + tl.erf(" x " * 0.7071067811865475))")
               (string-append "    _pdf_" id " = 0.3989422804014327 * tl.exp(-0.5 * " x " * " x ")")
               (acc x (string-append g " * (_cdf_" id " + " x " * _pdf_" id ")")))))
      ((eq? op 'softplus)
       (list (acc (car args) (string-append g " * tl.sigmoid(" (car args) ")"))))
      ((eq? op 'pow-const)
       (let ((x (car args)) (p (cadr args)))
         (cond
           ((string=? p "2.0")
            (list (acc x (string-append g " * 2.0 * " x))))
           ((string=? p "3.0")
            (list (acc x (string-append g " * 3.0 * " x " * " x))))
           ((string=? p "0.5")
            (list (acc x (string-append g " / (2.0 * " id ")"))))
           (else
            (list (acc x (string-append g " * " p " * " id " / (" x " + 1e-30)")))))))
      ((eq? op 'pow)
       (let ((a (car args)) (b (cadr args)))
         (list (acc a (string-append g " * " b " * " id " / (" a " + 1e-30)"))
               (acc b (string-append g " * " id " * tl.log(tl.abs(" a ") + 1e-30)")))))
      ((eq? op 'maximum)
       (let ((a (car args)) (b (cadr args)))
         (list (acc a (string-append "tl.where(" a " >= " b ", " g ", 0.0)"))
               (acc b (string-append "tl.where(" b " > " a ", " g ", 0.0)")))))
      ((eq? op 'minimum)
       (let ((a (car args)) (b (cadr args)))
         (list (acc a (string-append "tl.where(" a " <= " b ", " g ", 0.0)"))
               (acc b (string-append "tl.where(" b " < " a ", " g ", 0.0)")))))
      ((eq? op 'clamp)
       (let ((x (car args)) (lo (cadr args)) (hi (caddr args)))
         (list (acc x (string-append "tl.where((" x " >= " lo ") & (" x " <= " hi "), " g ", 0.0)")))))
      (else
       (error "define-triton-fused: backward not implemented for op" op)))))

(define (triton-fused-source name params expr)
  "Generate `(list fwd-python-src bwd-python-src)` for a fused elementwise GPU op + exact reverse-mode AD."
  (let* ((built (%triton-fuse-build-tape expr params))
         (tape (car built))
         (out-var (cadr built))
         (base (%triton-ident name))
         (fwd-name (string-append base "_fwd"))
         (bwd-name (string-append base "_bwd"))
         (in-ptrs (map (lambda (p) (string-append (%triton-ident p) "_ptr")) params))
         (in-vars (map (lambda (p) (string-append "_in_" (%triton-ident p))) params))
         (grad-ptrs (map (lambda (p) (string-append "grad_" (%triton-ident p) "_ptr")) params))
         (load-lines
           (map (lambda (v ptr)
                  (string-append "    " v " = tl.load(" ptr " + offs, mask=mask, other=0.0).to(tl.float32)"))
                in-vars in-ptrs))
         (fwd-step-lines (map %triton-fuse-emit-fwd-step tape))
         ;; Forward kernel
         (fwd-py
           (string-join
             (append
               (list "import triton"
                     "import triton.language as tl"
                     ""
                     %triton-portable-helpers-py
                     "@triton.jit"
                     (string-append "def " fwd-name "("
                                    (string-join (append in-ptrs (list "out_ptr" "n_elements" "BLOCK: tl.constexpr")) ", ")
                                    "):")
                     "    pid = tl.program_id(0)"
                     "    offs = pid * BLOCK + tl.arange(0, BLOCK)"
                     "    mask = offs < n_elements")
               load-lines
               fwd-step-lines
               (list (string-append "    tl.store(out_ptr + offs, " out-var ".to(out_ptr.dtype.element_ty), mask=mask)")
                     ""))
             "\n"))
         ;; Backward kernel: recompute forward intermediates in registers + exact VJP
         (all-adj-vars (append in-vars (map car tape)))
         (adj-init-lines
           (map (lambda (v)
                  (if (string=? v out-var)
                      (string-append "    _g" v " = _g_out")
                      (string-append "    _g" v " = tl.zeros([BLOCK], dtype=tl.float32)")))
                all-adj-vars))
         (bwd-step-lines
           (let loop ((rs (reverse tape)) (acc '()))
             (if (null? rs)
                 acc
                 (loop (cdr rs) (append acc (%triton-fuse-emit-bwd-step (car rs)))))))
         (store-grad-lines
           (map (lambda (v gp)
                  (string-append "    tl.store(" gp " + offs, _g" v ".to(" gp ".dtype.element_ty), mask=mask)"))
                in-vars grad-ptrs))
         (bwd-py
           (string-join
             (append
               (list "import triton"
                     "import triton.language as tl"
                     ""
                     %triton-portable-helpers-py
                     "@triton.jit"
                     (string-append "def " bwd-name "("
                                    (string-join (append in-ptrs (list "grad_out_ptr") grad-ptrs
                                                         (list "n_elements" "BLOCK: tl.constexpr")) ", ")
                                    "):")
                     "    pid = tl.program_id(0)"
                     "    offs = pid * BLOCK + tl.arange(0, BLOCK)"
                     "    mask = offs < n_elements"
                     "    _g_out = tl.load(grad_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)")
               load-lines
               fwd-step-lines
               adj-init-lines
               bwd-step-lines
               store-grad-lines
               (list ""))
             "\n")))
    (list fwd-py bwd-py)))
