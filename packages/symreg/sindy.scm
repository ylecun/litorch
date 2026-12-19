;; ============================================================================
;; packages/symreg/sindy.scm — SINDy (STLSQ), ODE Discovery & EQL Neural-Symbolic
;; ============================================================================
;;
;; Implements:
;;   1. `symreg-sindy`      — Sparse Identification of Nonlinear Dynamics (Brunton et al. 2016)
;;                            via Sequential Thresholded Least Squares (STLSQ + Ridge)
;;   2. `sindy-finite-diff` — 2nd-order central + boundary finite-difference derivatives dX/dt
;;   3. `sindy-discover-ode`— Automatic discovery of governing ODE systems dx/dt = f(x)
;;   4. `EQLRegressor`      — Differentiable Equation Learner network (Martius & Lampert 2016)
;;                            with symbolic units (id, sin, cos, sq, u*v), L1 sparsity & extraction
;;   5. `symreg-auto`       — Unified hybrid SINDy + Evolutionary GP + Autograd Pareto search

;; ==================== 1. Nonlinear Basis Library Builder ====================

(define (%sr-poly-combos vars deg)
  "Generate all multiset combinations of `vars` of exact degree `deg` as S-expressions."
  (define (mul-chain vs)
    (cond
      ((null? vs) 1.0)
      ((null? (cdr vs)) (car vs))
      (else (simplify-expr (list '* (car vs) (mul-chain (cdr vs)))))))
  (let rec ((vs vars) (k deg))
    (cond
      ((= k 0) (list '()))
      ((null? vs) '())
      (else
       (append
         (map (lambda (c) (cons (car vs) c)) (rec vs (- k 1)))
         (rec (cdr vs) k))))))

(define (%sr-build-library vars var-env opts)
  "Build nonlinear feature library `(cons expr-list Theta-tensor[N, M])`."
  (let* ((cfg    (%sr-parse-kw opts))
         (deg    (dict-ref cfg 'poly-degree 3))
         (trig?  (dict-ref cfg 'include-trig? #t))
         (exp?   (dict-ref cfg 'include-exp? #f))
         (inv?   (dict-ref cfg 'include-inv? #f))
         (custom (dict-ref cfg 'custom-basis '()))
         (exprs  (list 1.0)))
    ;; Polynomial monomials degree 1..deg
    (for* (d 1 (+ deg 1))
      (for-each
        (lambda (combo)
          (let ((e (let lp ((cs combo))
                     (cond ((null? cs) 1.0)
                           ((null? (cdr cs)) (car cs))
                           (else (list '* (car cs) (lp (cdr cs))))))))
            (setq exprs (append exprs (list (simplify-expr e))))))
        (%sr-poly-combos vars d)))
    ;; Trigonometric basis sin(x), cos(x)
    (when trig?
      (for-each (lambda (v)
                  (setq exprs (append exprs (list (list 'sin v) (list 'cos v)))))
                vars))
    ;; Exponential / inverse basis if requested
    (when exp?
      (for-each (lambda (v) (setq exprs (append exprs (list (list 'exp v))))) vars))
    (when inv?
      (for-each (lambda (v) (setq exprs (append exprs (list (list 'inv v))))) vars))
    ;; User-provided custom basis S-expressions
    (when (pair? custom)
      (setq exprs (append exprs custom)))
    ;; Evaluate every basis column into [N, M] float64 matrix Theta
    (let* ((cols (map (lambda (e) (eval-expr e var-env #f #t)) exprs))
           (Theta (tensor-stack cols 1)))
      (cons exprs Theta))))

;; ==================== 2. STLSQ Core Solver & `symreg-sindy` ====================

(define (%sr-ridge-solve Theta y-col alpha)
  "Solve `(Theta^T Theta + alpha I) w = Theta^T y` returning `[M]` float64 tensor."
  (let* ((M   (cadr (Theta 'shape)))
         (Tt  (tensor-t Theta))
         (A   (+ (tensor-mm Tt Theta) (* (* 1.0 alpha) (tensor-eye M 'dtype 'float64))))
         (rhs (tensor-mm Tt y-col))
         (w2  (try (linalg-solve A rhs)
                   (catch _ (tensor-mm (linalg-pinv A) rhs)))))
    (w2 'reshape (list M))))

(define (%sr-stlsq Theta y-col threshold alpha max-iter)
  "Run Sequential Thresholded Least Squares (STLSQ) returning sparse `[M]` weight list."
  (let* ((M   (cadr (Theta 'shape)))
         (w   ((%sr-ridge-solve Theta y-col alpha) '->list))
         (wv  (list->vector w)))
    (let iter ((k 0))
      (when (< k max-iter)
        ;; Collect indices with |w_j| >= threshold
        (let ((active '()))
          (for* (j 0 M)
            (if (>= (abs (vector-ref wv j)) threshold)
                (setq active (cons j active))
                (vector-set! wv j 0.0)))
          (setq active (reverse active))
          (when (pair? active)
            (let* ((idx-t (tensor active 'dtype 'int64))
                   (Th-s  (tensor-index-select Theta 1 idx-t))
                   (ws    ((%sr-ridge-solve Th-s y-col alpha) '->list))
                   (changed? #f))
              (for* (a 0 (length active))
                (let ((j (list-ref active a)) (nv (list-ref ws a)))
                  (when (> (abs (- nv (vector-ref wv j))) 1e-10)
                    (setq changed? #t))
                  (vector-set! wv j nv)))
              (when changed? (iter (+ k 1))))))))
    ;; Final zeroing pass
    (for* (j 0 M)
      (when (< (abs (vector-ref wv j)) threshold)
        (vector-set! wv j 0.0)))
    (vector->list wv)))

(define (%sr-linear-comb->expr exprs weights)
  "Combine `sum_j weights[j] * exprs[j]` into a cleanly simplified symbolic S-expression."
  (let ((terms '()))
    (for* (j 0 (length exprs))
      (let ((w (list-ref weights j)) (e (list-ref exprs j)))
        (when (> (abs w) 1e-9)
          (setq terms (cons (simplify-expr (list '* w e)) terms)))))
    (if (null? terms)
        0.0
        (let lp ((ts (cdr (reverse terms))) (acc (car (reverse terms))))
          (if (null? ts)
              (simplify-expr acc)
              (lp (cdr ts) (list '+ acc (car ts))))))))

(define (symreg-sindy X y . opts)
  "Sparse Identification of Nonlinear Dynamics (SINDy via STLSQ) returning a sparse symbolic S-expression & Pareto frontier!
Options:
  - `'poly-degree 3`       — max polynomial degree in library
  - `'include-trig? #t`    — include `sin(x_i)`, `cos(x_i)` basis functions
  - `'include-exp? #f`     — include `exp(x_i)` basis functions
  - `'include-inv? #f`     — include `1/x_i` basis functions
  - `'custom-basis '()`    — extra candidate S-expressions to add to library
  - `'var-names #f`        — variable symbol list (default `'(x0 x1 ...)`)
  - `'threshold #f`        — fixed STLSQ threshold (if `#f`, sweeps a logarithmic grid for a Pareto front!)
  - `'thresholds '(...)`   — explicit list of thresholds to sweep
  - `'alpha 1e-6`          — Ridge regularization strength
  - `'max-size 30`         — max Pareto expression complexity
Returns dict: `'pareto-front`, `'best`, `'var-names`, `'basis`, `'weights`."
  (let* ((cfg      (%sr-parse-kw opts))
         (alpha    (* 1.0 (dict-ref cfg 'alpha 1e-6)))
         (max-size (dict-ref cfg 'max-size 35))
         (thr1     (dict-ref cfg 'threshold #f))
         (thrs     (cond (thr1 (list (* 1.0 thr1)))
                         ((dict-ref cfg 'thresholds #f) (dict-ref cfg 'thresholds))
                         (else '(0.0005 0.002 0.01 0.03 0.08 0.15 0.3 0.6 1.0 2.0))))
         (env-pair (%sr-make-var-env X (dict-ref cfg 'var-names #f)))
         (var-env  (car env-pair))
         (vars     (cdr env-pair))
         (yt       (let ((t (if (tensor? y) (tensor-to (y 'detach) 'float64) (tensor y 'dtype 'float64))))
                     (t 'reshape (list (t 'numel)))))
         (N        (car (yt 'shape)))
         (y-col    (yt 'view (list N 1)))
         (y-var    (max 1e-12 ((tensor-var yt) 'item)))
         (lib      (%sr-build-library vars var-env opts))
         (basis    (car lib))
         (Theta    (cdr lib))
         (hof      (make-dict))
         (best-w   #f))
    (for-each
      (lambda (th)
        (let* ((ws   (%sr-stlsq Theta y-col th alpha 10))
               (e0   (%sr-linear-comb->expr basis ws))
               (mr0  (eval-loss e0 var-env yt y-var))
               (es   (snap-constants e0 2e-3))
               (mrs  (eval-loss es var-env yt y-var)))
          (%sr-hof-update! hof e0 (car mr0) (cdr mr0) max-size)
          (when (<= (car mrs) (max 1e-10 (* 1.02 (car mr0))))
            (%sr-hof-update! hof es (car mrs) (cdr mrs) max-size))
          (setq best-w ws)))
      thrs)
    (let* ((front (%sr-build-pareto-front hof))
           (best  (symreg-best front))
           (out   (make-dict)))
      (dict-set! out 'pareto-front front)
      (dict-set! out 'best         best)
      (dict-set! out 'var-names    vars)
      (dict-set! out 'basis        basis)
      (dict-set! out 'weights      best-w)
      (dict-set! out 'history      (map (lambda (e) (dict-ref e 'mse)) front))
      out)))

;; ==================== 3. Time-Series Derivative & ODE Discovery (`sindy-discover-ode`) ====================

(define (sindy-finite-diff t-grid X)
  "Compute 2nd-order central-difference time derivative `dX/dt` (`[N, D]`) from time grid `t-grid` (`[N]`) and state trajectory `X` (`[N, D]` or `[N]`)."
  (let* ((tt  (let ((u (if (tensor? t-grid) (tensor-to (t-grid 'detach) 'float64) (tensor t-grid 'dtype 'float64))))
                (u 'reshape (list (u 'numel)))))
         (Xt0 (if (tensor? X) (tensor-to (X 'detach) 'float64) (tensor X 'dtype 'float64)))
         (Xt  (if (= (Xt0 'ndim) 1) (Xt0 'view (list (car (Xt0 'shape)) 1)) Xt0))
         (N   (car (Xt 'shape)))
         (D   (cadr (Xt 'shape)))
         (tv  (list->vector (tt '->list)))
         (rows (Xt '->list))
         (rv  (list->vector (map list->vector rows)))
         (dX  (tensor-zeros (list N D) 'dtype 'float64)))
    (for* (i 0 N)
      (for* (j 0 D)
        (let ((val
               (cond
                 ;; 2nd-order forward 3-point stencil at i=0
                 ((and (= i 0) (>= N 3))
                  (let* ((h0 (- (vector-ref tv 1) (vector-ref tv 0)))
                         (h1 (- (vector-ref tv 2) (vector-ref tv 1)))
                         (f0 (vector-ref (vector-ref rv 0) j))
                         (f1 (vector-ref (vector-ref rv 1) j))
                         (f2 (vector-ref (vector-ref rv 2) j)))
                    (/ (+ (* (- (+ (* 2.0 h0) h1)) f0)
                          (* (+ h0 h1) (+ h0 h1) (/ f1 (max 1e-12 h1)))
                          (* (- (* h0 h0)) (/ f2 (max 1e-12 h1))))
                       (max 1e-12 (* h0 (+ h0 h1))))))
                 ;; 2nd-order backward 3-point stencil at i=N-1
                 ((and (= i (- N 1)) (>= N 3))
                  (let* ((h0 (- (vector-ref tv (- N 2)) (vector-ref tv (- N 3))))
                         (h1 (- (vector-ref tv (- N 1)) (vector-ref tv (- N 2))))
                         (f0 (vector-ref (vector-ref rv (- N 3)) j))
                         (f1 (vector-ref (vector-ref rv (- N 2)) j))
                         (f2 (vector-ref (vector-ref rv (- N 1)) j)))
                    (/ (+ (* (* h1 h1) (/ f0 (max 1e-12 h0)))
                          (* (- (* (+ h0 h1) (+ h0 h1))) (/ f1 (max 1e-12 h0)))
                          (* (+ h0 (* 2.0 h1)) f2))
                       (max 1e-12 (* h1 (+ h0 h1))))))
                 ;; Central difference for interior points
                 ((and (> i 0) (< i (- N 1)))
                  (let ((dt (- (vector-ref tv (+ i 1)) (vector-ref tv (- i 1))))
                        (fp (vector-ref (vector-ref rv (+ i 1)) j))
                        (fm (vector-ref (vector-ref rv (- i 1)) j)))
                    (/ (- fp fm) (max 1e-12 dt))))
                 (else 0.0))))
          (tensor-set! dX i j val))))
    dX))

(define (sindy-discover-ode t-grid X . opts)
  "Discover an entire system of analytical ODEs `dx_i/dt = f_i(x)` directly from trajectory tensor `X` (`[N, D]`) and time vector `t-grid` (`[N]`)!
Options: same as `symreg-sindy` (`'var-names '(x y z)`, `'poly-degree 2`, `'include-trig? #f`, `'threshold 0.05`, `'dX-dt` optional exact derivative tensor).
Returns dict: `'equations` (list of `(cons var expr)`), `'infix-equations`, `'latex-equations`, `'r2s`, `'mses`, `'results`."
  (let* ((cfg    (%sr-parse-kw opts))
         (Xt0    (if (tensor? X) (tensor-to (X 'detach) 'float64) (tensor X 'dtype 'float64)))
         (Xt     (if (= (Xt0 'ndim) 1) (Xt0 'view (list (car (Xt0 'shape)) 1)) Xt0))
         (N      (car (Xt 'shape)))
         (D      (cadr (Xt 'shape)))
         (vars   (or (dict-ref cfg 'var-names #f)
                     (let lp ((i 0) (a '())) (if (>= i D) (reverse a) (lp (+ i 1) (cons (string->symbol (format "x~a" i)) a))))))
         (dX     (or (dict-ref cfg 'dX-dt #f) (sindy-finite-diff t-grid Xt)))
         (eqs    '()) (infxs '()) (latexs '()) (r2s '()) (mses '()) (ress '()))
    (for* (j 0 D)
      (let* ((vname (list-ref vars j))
             (dy    ((tensor-index-select dX 1 (tensor (list j) 'dtype 'int64)) 'reshape (list N)))
             (res   (apply symreg-sindy Xt dy 'var-names vars opts))
             (best  (dict-ref res 'best))
             (expr  (if best (dict-ref best 'expr) 0.0))
             (mse   (if best (dict-ref best 'mse) 1e30))
             (r2    (if best (dict-ref best 'r2) -1e30)))
        (setq eqs    (append eqs    (list (cons vname expr)))
              infxs  (append infxs  (list (format "d~a/dt = ~a" vname (expr->infix expr))))
              latexs (append latexs (list (format "\\frac{d~a}{dt} = ~a" vname (expr->latex expr))))
              mses   (append mses   (list mse))
              r2s    (append r2s    (list r2))
              ress   (append ress   (list res)))))
    (let ((out (make-dict)))
      (dict-set! out 'equations       eqs)
      (dict-set! out 'infix-equations infxs)
      (dict-set! out 'latex-equations latexs)
      (dict-set! out 'mses            mses)
      (dict-set! out 'r2s             r2s)
      (dict-set! out 'results         ress)
      (dict-set! out 'var-names       vars)
      out)))

;; ==================== 4. Differentiable Equation Learner (`EQLRegressor`) ====================

(define-class EQLRegressor ()
  "Differentiable Equation Learner (EQL) neural-symbolic regressor (Martius & Lampert 2016)!
Architecture:
  `X [N, D]` -> Linear `(W1, b1)` -> Symbolic Layer `[id, id, sin, sin, cos, sq, u*v]` -> Linear `(w2, b2)` -> `y_hat`
Trained end-to-end with PyTorch Autograd + L1 sparsity regularization, pruned, polished, and
extracted directly into a simplified symbolic S-expression!"
  (fields
    (vars '())
    (n-in 1)
    (W1 #f) (b1 #f) (w2 #f) (b2 #f)
    (extracted-expr 0.0)
    (final-mse 1e30)
    (final-r2 -1e30)
    (loss-hist '()))

  (constructor ()
    (setq extracted-expr 0.0))

  (method (%forward Xt W1t b1t w2t b2t)
    ;; Z has 8 pre-activation channels -> 7 symbolic basis outputs:
    ;;   phi0 = z0 (id), phi1 = z1 (id), phi2 = sin(z2), phi3 = sin(z3),
    ;;   phi4 = cos(z4), phi5 = z5^2, phi6 = z6 * z7 (bilinear multiplication unit!)
    (let* ((Z  (+ (tensor-mm Xt W1t) b1t))
           (N  (car (Z 'shape)))
           (ch (lambda (k) ((tensor-index-select Z 1 (tensor (list k) 'dtype 'int64)) 'reshape (list N))))
           (z0 (ch 0)) (z1 (ch 1)) (z2 (ch 2)) (z3 (ch 3))
           (z4 (ch 4)) (z5 (ch 5)) (z6 (ch 6)) (z7 (ch 7))
           (phi (tensor-stack (list z0 z1 (tensor-sin z2) (tensor-sin z3) (tensor-cos z4)
                                    (* z5 z5) (* z6 z7)) 1)))
      ((+ (tensor-mm phi w2t) b2t) 'reshape (list N))))

  (method (%extract-symbolic W1t b1t w2t b2t prune-tol)
    (let* ((W1l ((W1t 'detach) '->list))     ; [D, 8]
           (b1l ((b1t 'detach) '->list))     ; [8]
           (w2l (((w2t 'detach) 'reshape '(7)) '->list))
           (b2v (((b2t 'detach) 'reshape '(1)) '->list)))
      (define (chan-expr k)
        (let ((terms '())
              (bk (list-ref b1l k)))
          (when (>= (abs bk) prune-tol)
            (setq terms (cons bk terms)))
          (for* (d 0 n-in)
            (let ((w (list-ref (list-ref W1l d) k)))
              (when (>= (abs w) prune-tol)
                (setq terms (cons (list '* w (list-ref vars d)) terms)))))
          (if (null? terms) 0.0
              (let lp ((ts (cdr terms)) (acc (car terms)))
                (if (null? ts) (simplify-expr acc) (lp (cdr ts) (list '+ acc (car ts))))))))
      (let* ((u-exprs (list (chan-expr 0)
                            (chan-expr 1)
                            (list 'sin (chan-expr 2))
                            (list 'sin (chan-expr 3))
                            (list 'cos (chan-expr 4))
                            (list 'sq  (chan-expr 5))
                            (list '*   (chan-expr 6) (chan-expr 7))))
             (out-terms (if (>= (abs (car b2v)) prune-tol) (list (car b2v)) '())))
        (for* (k 0 7)
          (let ((wk (list-ref w2l k)))
            (when (>= (abs wk) prune-tol)
              (setq out-terms (cons (list '* wk (list-ref u-exprs k)) out-terms)))))
        (let ((raw (if (null? out-terms) 0.0
                       (let lp ((ts (cdr out-terms)) (acc (car out-terms)))
                         (if (null? ts) acc (lp (cdr ts) (list '+ acc (car ts))))))))
          (snap-constants (simplify-expr raw) 5e-3)))))

  (method (fit! X y . opts)
    "Train EQL network on `(X, y)` with L1 sparsity + threshold pruning + symbolic extraction!
Options: `'epochs 350`, `'polish-epochs 120`, `'lr 0.04`, `'lambda-l1 0.008`, `'prune-tol 0.05`, `'var-names #f`, `'seed #f`."
    (let* ((cfg    (%sr-parse-kw opts))
           (epochs (dict-ref cfg 'epochs 350))
           (polish (dict-ref cfg 'polish-epochs 120))
           (lr     (* 1.0 (dict-ref cfg 'lr 0.04)))
           (lam    (* 1.0 (dict-ref cfg 'lambda-l1 0.008)))
           (ptol   (* 1.0 (dict-ref cfg 'prune-tol 0.05)))
           (seed   (dict-ref cfg 'seed #f))
           (Xt0    (if (tensor? X) (tensor-to (X 'detach) 'float64) (tensor X 'dtype 'float64)))
           (Xt     (if (= (Xt0 'ndim) 1) (Xt0 'view (list (car (Xt0 'shape)) 1)) Xt0))
           (D      (cadr (Xt 'shape)))
           (env-p  (%sr-make-var-env Xt (dict-ref cfg 'var-names #f)))
           (var-env (car env-p))
           (yt     (let ((t (if (tensor? y) (tensor-to (y 'detach) 'float64) (tensor y 'dtype 'float64))))
                     (t 'reshape (list (t 'numel)))))
           (y-var  (max 1e-12 ((tensor-var yt) 'item))))
      (when seed (symreg-seed! seed))
      (setq vars (cdr env-p) n-in D loss-hist '())
      ;; Initialize trainable weights
      (let* ((W1-init (let lp ((i 0) (rows '()))
                        (if (>= i D) (reverse rows)
                            (lp (+ i 1) (cons (let lp2 ((j 0) (r '()))
                                                (if (>= j 8) (reverse r)
                                                    (lp2 (+ j 1) (cons (* 0.5 (%sr-randn)) r))))
                                              rows)))))
             (b1-init (let lp ((j 0) (r '())) (if (>= j 8) r (lp (+ j 1) (cons (* 0.1 (%sr-randn)) r)))))
             (w2-init (let lp ((j 0) (r '())) (if (>= j 7) r (lp (+ j 1) (cons (list (* 0.4 (%sr-randn))) r)))))
             (W1t (tensor W1-init 'dtype 'float64 'requires-grad #t))
             (b1t (tensor b1-init 'dtype 'float64 'requires-grad #t))
             (w2t (tensor w2-init 'dtype 'float64 'requires-grad #t))
             (b2t (tensor '(0.0)  'dtype 'float64 'requires-grad #t))
             (opt (optim-adam (list W1t b1t w2t b2t) lr)))
        ;; Stage 1: MSE + L1 sparsity training
        (for* (ep 0 epochs)
          (opt 'zero-grad!)
          (let* ((pred (self '%forward Xt W1t b1t w2t b2t))
                 (diff (- pred yt))
                 (mse  (tensor-mean (* diff diff)))
                 (l1   (+ (tensor-sum (tensor-abs W1t))
                          (tensor-sum (tensor-abs b1t))
                          (tensor-sum (tensor-abs w2t))))
                 (loss (+ mse (* lam l1))))
            (when (= (modulo ep 10) 0)
              (setq loss-hist (cons (mse 'item) loss-hist)))
            (loss 'backward!)
            (opt 'step!)))
        ;; Stage 2: Hard-mask pruned weights (< ptol) & polish active weights with pure MSE!
        (let* ((mk-mask (lambda (t)
                          (let ((td (t 'detach)))
                            (tensor-where (>= (tensor-abs td) ptol)
                                          (tensor-ones  (td 'shape) 'dtype 'float64)
                                          (tensor-zeros (td 'shape) 'dtype 'float64)))))
               (mW1 (mk-mask W1t))
               (mb1 (mk-mask b1t))
               (mw2 (mk-mask w2t))
               (W1p (tensor ((* (W1t 'detach) mW1) '->list) 'dtype 'float64 'requires-grad #t))
               (b1p (tensor ((* (b1t 'detach) mb1) '->list) 'dtype 'float64 'requires-grad #t))
               (w2p (tensor ((* (w2t 'detach) mw2) '->list) 'dtype 'float64 'requires-grad #t))
               (b2p (tensor ((b2t 'detach) '->list) 'dtype 'float64 'requires-grad #t))
               (opt2 (optim-adam (list W1p b1p w2p b2p) (* 0.5 lr))))
          (for* (ep 0 polish)
            (opt2 'zero-grad!)
            (let* ((pred (self '%forward Xt (* W1p mW1) (* b1p mb1) (* w2p mw2) b2p))
                   (diff (- pred yt))
                   (mse  (tensor-mean (* diff diff))))
              (mse 'backward!)
              (opt2 'step!)))
          (let* ((W1f (* (W1p 'detach) mW1))
                 (b1f (* (b1p 'detach) mb1))
                 (w2f (* (w2p 'detach) mw2))
                 (b2f (b2p 'detach))
                 (e0  (self '%extract-symbolic W1f b1f w2f b2f ptol))
                 ;; Final PyTorch constant polish on extracted S-expression
                 (pol (optimize-constants e0 var-env yt y-var 'steps 60 'lr 0.05))
                 (e1  (snap-constants (simplify-expr (car pol)) 3e-3))
                 (mr1 (eval-loss e1 var-env yt y-var))
                 (use-snap? (<= (car mr1) (max 1e-8 (* 1.05 (cadr pol))))))
            (setq W1 W1f b1 b1f w2 w2f b2 b2f
                  extracted-expr (if use-snap? e1 (simplify-expr (car pol)))
                  final-mse      (if use-snap? (car mr1) (cadr pol))
                  final-r2       (if use-snap? (cdr mr1) (caddr pol))
                  loss-hist      (reverse loss-hist))))))
    self)

  (method (best-expr)  extracted-expr)
  (method (equation)   (expr->infix extracted-expr))
  (method (to-latex)   (expr->latex extracted-expr))
  (method (to-pytorch) (expr->pytorch extracted-expr))
  (method (mse)        final-mse)
  (method (r2)         final-r2)
  (method (history)    loss-hist)
  (method (predict X)  ((expr->fn extracted-expr vars) X)))

;; ==================== 5. Hybrid Auto-Discovery (`symreg-auto`) ====================

(define (symreg-auto X y . opts)
  "Unified hybrid symbolic regression: runs fast SINDy STLSQ first, then (if not already exact)
runs Evolutionary GP + PyTorch Autograd and merges BOTH results into one unified Pareto frontier!"
  (let* ((cfg      (%sr-parse-kw opts))
         (tgt-mse  (* 1.0 (dict-ref cfg 'target-mse 1e-7)))
         (max-size (dict-ref cfg 'max-size 24))
         (s-res    (apply symreg-sindy X y opts))
         (s-best   (dict-ref s-res 'best #f)))
    (if (and s-best (<= (dict-ref s-best 'mse) tgt-mse))
        s-res
        (let* ((g-res (apply symreg-evolve X y opts))
               (hof   (make-dict)))
          (for-each (lambda (e) (%sr-hof-update! hof (dict-ref e 'expr) (dict-ref e 'mse) (dict-ref e 'r2) max-size))
                    (dict-ref s-res 'pareto-front '()))
          (for-each (lambda (e) (%sr-hof-update! hof (dict-ref e 'expr) (dict-ref e 'mse) (dict-ref e 'r2) max-size))
                    (dict-ref g-res 'pareto-front '()))
          (let* ((front (%sr-build-pareto-front hof))
                 (best  (symreg-best front))
                 (out   (make-dict)))
            (dict-set! out 'pareto-front front)
            (dict-set! out 'best         best)
            (dict-set! out 'var-names    (dict-ref g-res 'var-names))
            (dict-set! out 'history      (dict-ref g-res 'history '()))
            out)))))
