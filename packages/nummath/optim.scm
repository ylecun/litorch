;; lib/optim.scm — Numerical & Scientific Optimization Library for LiTorch
;;
;; Implements textbook first-order, conjugate gradient, quasi-Newton, Hessian-free
;; Newton, and derivative-free optimization algorithms built natively on PyTorch
;; tensors & autograd (Nocedal & Wright, "Numerical Optimization").
;;
;; Works seamlessly in TWO ways:
;;   1. Functional `minimize` API (like scipy.optimize.minimize, with automatic autograd):
;;        (minimize rosenbrock x0 'method 'lbfgs 'max-iter 200 'tol 1e-7)
;;   2. PyTorch/nnlib Optimizer classes over any `(model 'parameters)` list:
;;        (define opt (LBFGS (model 'parameters) 'history-size 10))
;;        (opt 'optimize! (lambda () (nn-mse-loss (model X) Y)) 50 1e-6)
;;
;; Provides:
;;   Line Searches:
;;     line-search-armijo, line-search-strong-wolfe
;;   Linear Solver:
;;     linear-cg                      ; SPD linear system solver Ax = b (matrix or matvec fn)
;;   Nonlinear Conjugate Gradient (`< NonlinearCG < Optimizer`):
;;     NonlinearCG, FletcherReevesCG, PolakRibiereCG, HestenesStiefelCG,
;;     DaiYuanCG, HagerZhangCG
;;   Quasi-Newton & Second-Order (`< Optimizer`):
;;     BFGS, LBFGS, NewtonCG
;;   First-Order & Derivative-Free:
;;     GradientDescent, BarzilaiBorwein, NelderMead
;;   Unified Driver:
;;     minimize

;; ============================================================================
;; 1. Internal Parameter Packing, Autograd Evaluation & Vector Utilities
;; ============================================================================

(define (%opt-parse-opts args defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs args))
      (when (not (null? xs))
        (when (null? (cdr xs))
          (error "optim: option missing value:" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (%opt-as-param-list params)
  (cond ((tensor? params) (list params))
        ((list? params)   params)
        (else (error "optim: expected Tensor or list of parameter Tensors, got" params))))

(define (%opt-pack params)
  "Flatten a list of parameter tensors into a single fresh detached 1D vector [N]."
  (no-grad
    (if (= (length params) 1)
        ((((car params) 'detach) 'clone) 'reshape (list ((car params) 'numel)))
        (tensor-cat (map (lambda (p) ((p 'detach) 'reshape (list (p 'numel)))) params) 0))))

(define (%opt-unpack! params x-flat)
  "Write 1D vector `x-flat` in-place into parameter tensors `params` (preserving leaf identity)."
  (no-grad
    (let loop ((ps params) (off 0))
      (when (pair? ps)
        (let* ((p (car ps))
               (n (p 'numel))
               (chunk ((x-flat 'narrow 0 off n) 'reshape (p 'shape))))
          (p 'copy! chunk)
          (loop (cdr ps) (+ off n)))))))

(define (%opt-dot a b)
  (((a 'mul b) 'sum) 'item))

(define (%opt-norm2 a)
  (sqrt (max 0.0 (%opt-dot a a))))

(define (%opt-inf-norm a)
  (((a 'abs) 'max) 'item))

(define (%opt-finite? x)
  (and (number? x) (= x x) (< (abs x) 1e300)))

(define (%opt-make-eval-fg params closure grad-fn)
  "Create an evaluator `(eval-fg x-flat) -> (list f-scalar g-flat)` using autograd or explicit `grad-fn`."
  (if grad-fn
      (lambda (x)
        (%opt-unpack! params x)
        (let* ((f-raw (no-grad (closure)))
               (f-val (if (tensor? f-raw) (f-raw 'item) f-raw))
               (g-raw (no-grad (grad-fn)))
               (g-vec (if (list? g-raw)
                          (%opt-pack g-raw)
                          ((g-raw 'detach) 'reshape (list (g-raw 'numel))))))
          (list f-val g-vec)))
      (lambda (x)
        (%opt-unpack! params x)
        (enable-grad
          (let* ((loss (closure))
                 (gs   (autograd-grad (list loss) params))
                 (g    (if (= (length gs) 1)
                           (((car gs) 'detach) 'reshape (list ((car gs) 'numel)))
                           (tensor-cat (map (lambda (gi) ((gi 'detach) 'reshape (list (gi 'numel)))) gs) 0))))
            (list (loss 'item) g))))))

;; ============================================================================
;; 2. Line Search Algorithms (Armijo Backtracking & Strong Wolfe Zoom)
;; ============================================================================

(define (line-search-armijo eval-fg x f0 g0 d . opts)
  "Backtracking Armijo sufficient-decrease line search:
  f(x + alpha*d) <= f0 + c1 * alpha * (g0 . d).
Options: `'alpha0 1.0`, `'c1 1e-4`, `'tau 0.5`, `'max-evals 25`.
Returns `(list alpha f-new g-new nfev)`."
  (let* ((cfg  (%opt-parse-opts opts '((alpha0 . 1.0) (c1 . 1e-4) (tau . 0.5) (max-evals . 25))))
         (a0   (dict-ref cfg 'alpha0 1.0))
         (c1   (dict-ref cfg 'c1 1e-4))
         (tau  (dict-ref cfg 'tau 0.5))
         (maxe (dict-ref cfg 'max-evals 25))
         (dg0  (%opt-dot g0 d)))
    (if (>= dg0 0.0)
        (list 0.0 f0 g0 0)
        (let loop ((a a0) (k 0))
          (let* ((xn (x 'add (d 'mul a)))
                 (fg (eval-fg xn))
                 (fn (car fg))
                 (gn (cadr fg))
                 (k1 (+ k 1)))
            (if (or (and (%opt-finite? fn) (<= fn (+ f0 (* c1 a dg0))))
                    (>= k1 maxe)
                    (< a 1e-14))
                (list a fn gn k1)
                (loop (* a tau) k1)))))))

(define (%opt-cubic-interp a1 f1 d1 a2 f2 d2)
  "Safeguarded cubic Hermite minimizer on interval [a1, a2] (falls back to midpoint)."
  (let* ((lo (min a1 a2))
         (hi (max a1 a2))
         (span (- hi lo)))
    (if (< span 1e-14)
        (* 0.5 (+ lo hi))
        (let* ((delta (- a2 a1))
               (b1 (- (+ d1 d2) (* 3.0 (/ (- f2 f1) delta))))
               (disc (- (* b1 b1) (* d1 d2))))
          (if (or (not (%opt-finite? disc)) (< disc 0.0))
              (* 0.5 (+ lo hi))
              (let* ((b2    (* (if (< delta 0.0) -1.0 1.0) (sqrt disc)))
                     (denom (+ (- d2 d1) (* 2.0 b2))))
                (if (< (abs denom) 1e-14)
                    (* 0.5 (+ lo hi))
                    (let* ((cand (- a2 (* delta (/ (- (+ d2 b2) b1) denom))))
                           (pad  (* 0.05 span)))
                      (if (and (%opt-finite? cand) (>= cand (+ lo pad)) (<= cand (- hi pad)))
                          cand
                          (* 0.5 (+ lo hi)))))))))))

(define (line-search-strong-wolfe eval-fg x f0 g0 d . opts)
  "Nocedal & Wright Strong Wolfe line search (Algorithms 3.5 & 3.6 — bracket + cubic zoom).
Satisfies BOTH:
  (1) Sufficient decrease: f(x + a*d) <= f0 + c1 * a * (g0 . d)
  (2) Strong curvature:    |g(x + a*d) . d| <= c2 * |g0 . d|
Options: `'alpha0 1.0`, `'alpha-max 50.0`, `'c1 1e-4`, `'c2 0.9`, `'max-evals 25`.
(Use `'c2 0.1` for Nonlinear CG, `'c2 0.9` for BFGS / L-BFGS / Newton-CG.)
Returns `(list alpha f-new g-new nfev)`."
  (let* ((cfg  (%opt-parse-opts opts '((alpha0 . 1.0) (alpha-max . 50.0)
                                       (c1 . 1e-4) (c2 . 0.9) (max-evals . 25))))
         (a0   (dict-ref cfg 'alpha0 1.0))
         (amax (dict-ref cfg 'alpha-max 50.0))
         (c1   (dict-ref cfg 'c1 1e-4))
         (c2   (dict-ref cfg 'c2 0.9))
         (maxe (dict-ref cfg 'max-evals 25))
         (dg0  (%opt-dot g0 d))
         (nfev 0))
    (define (eval-at a)
      (set! nfev (+ nfev 1))
      (let* ((fg (eval-fg (x 'add (d 'mul a))))
             (fa (car fg))
             (ga (cadr fg))
             (da (%opt-dot ga d)))
        (list fa ga da)))

    (define (zoom alo flo glo dlo ahi fhi dhi)
      (let loop ((lo alo) (fl flo) (gl glo) (dl dlo)
                 (hi ahi) (fh fhi) (dh dhi))
        (if (or (>= nfev maxe) (< (abs (- hi lo)) 1e-13))
            (list lo fl gl nfev)
            (let* ((aj  (%opt-cubic-interp lo fl dl hi fh dh))
                   (res (eval-at aj))
                   (fj  (car res))
                   (gj  (cadr res))
                   (dj  (caddr res)))
              (cond
                ((or (not (%opt-finite? fj))
                     (> fj (+ f0 (* c1 aj dg0)))
                     (>= fj fl))
                 (loop lo fl gl dl aj fj dj))
                ((<= (abs dj) (* (- c2) dg0))
                 (list aj fj gj nfev))
                ((>= (* dj (- hi lo)) 0.0)
                 (loop aj fj gj dj lo fl dl))
                (else
                 (loop aj fj gj dj hi fh dh)))))))

    (if (>= dg0 0.0)
        (list 0.0 f0 g0 0)
        (let loop ((i 1) (aprev 0.0) (fprev f0) (gprev g0) (dprev dg0) (acur (min a0 amax)))
          (if (>= nfev maxe)
              (list aprev fprev gprev nfev)
              (let* ((res (eval-at acur))
                     (fc  (car res))
                     (gc  (cadr res))
                     (dc  (caddr res)))
                (cond
                  ((or (not (%opt-finite? fc))
                       (> fc (+ f0 (* c1 acur dg0)))
                       (and (> i 1) (>= fc fprev)))
                   (zoom aprev fprev gprev dprev acur fc dc))
                  ((<= (abs dc) (* (- c2) dg0))
                   (list acur fc gc nfev))
                  ((>= dc 0.0)
                   (zoom acur fc gc dc aprev fprev dprev))
                  (else
                   (let ((anext (min amax (* 2.0 acur))))
                     (if (<= (- anext acur) 1e-12)
                         (list acur fc gc nfev)
                         (loop (+ i 1) acur fc gc dc anext)))))))))))

;; ============================================================================
;; 3. Exact Linear Conjugate Gradient Solver (SPD Systems Ax = b)
;; ============================================================================

(define (linear-cg A b . opts)
  "Solve symmetric positive-definite linear system A x = b via Conjugate Gradient.
`A` may be a square 2D Tensor [N, N] OR a matrix-vector closure `(lambda (v) -> Av)`.
Options: `'x0 #f`, `'tol 1e-8`, `'max-iter #f` (default `2 * N`).
Returns dict with `'x`, `'residual`, `'nit`, `'converged?`."
  (let* ((cfg    (%opt-parse-opts opts '((x0 . #f) (tol . 1e-8) (max-iter . #f))))
         (b1     (b 'reshape (list (b 'numel))))
         (n      (b1 'numel))
         (x0     (or (dict-ref cfg 'x0 #f) (tensor-zeros (list n) 'dtype (b1 'dtype) 'device (b1 'device))))
         (tol    (dict-ref cfg 'tol 1e-8))
         (max-it (or (dict-ref cfg 'max-iter #f) (max 10 (* 2 n))))
         (matvec (if (tensor? A)
                     (lambda (v) (tensor-matmul A v))
                     A))
         (b-norm (max 1.0 (%opt-norm2 b1)))
         (r0     (b1 'sub (matvec x0)))
         (rs0    (%opt-dot r0 r0)))
    (no-grad
      (let loop ((k 0) (x x0) (r r0) (p r0) (rsold rs0))
        (let ((rnorm (sqrt (max 0.0 rsold))))
          (if (or (<= rnorm (* tol b-norm)) (>= k max-it))
              (let ((res (make-dict)))
                (dict-set! res 'x (x 'reshape (b 'shape)))
                (dict-set! res 'residual rnorm)
                (dict-set! res 'nit k)
                (dict-set! res 'converged? (<= rnorm (* tol b-norm)))
                res)
              (let* ((Ap   (matvec p))
                     (pAp  (%opt-dot p Ap)))
                (if (<= pAp 1e-30)
                    (let ((res (make-dict)))
                      (dict-set! res 'x (x 'reshape (b 'shape)))
                      (dict-set! res 'residual rnorm)
                      (dict-set! res 'nit k)
                      (dict-set! res 'converged? #f)
                      res)
                    (let* ((alpha (/ rsold pAp))
                           (xn    (x 'add (p 'mul alpha)))
                           (rn    (r 'sub (Ap 'mul alpha)))
                           (rsnew (%opt-dot rn rn))
                           (beta  (/ rsnew rsold))
                           (pn    (rn 'add (p 'mul beta))))
                      (loop (+ k 1) xn rn pn rsnew))))))))))

;; ============================================================================
;; 4. Optimizer Base Class
;; ============================================================================

(define-class Optimizer ()
  "Base class for stateful LiTorch numerical optimizers over a Tensor or list of parameter Tensors.
Every subclass implements `(step! closure)` and inherits `(optimize! closure max-iter [tol])`."
  (fields params (grad-fn #f) (nit 0) (nfev 0) (last-loss #f) (last-grad-norm #f))
  (constructor (p . opts)
    (let ((cfg (%opt-parse-opts opts '((grad-fn . #f)))))
      (setq params  (%opt-as-param-list p)
            grad-fn (dict-ref cfg 'grad-fn #f))))
  (method (reset!)
    (setq nit 0 nfev 0 last-loss #f last-grad-norm #f)
    self)
  (method (zero-grad!)
    (for-each (lambda (p) (when (not (null? (p 'grad))) (p 'zero-grad!))) params)
    self)
  (method (step! closure)
    (error "Optimizer.step!: subclass must implement"))
  (method (optimize! closure max-iter . rest)
    "Run up to `max-iter` iterations until `||grad||_inf <= tol` (default `1e-6`).
Returns dict: `'fun`, `'grad-norm`, `'nit`, `'nfev`, `'converged?`, `'history`."
    (let ((tol (if (pair? rest) (car rest) 1e-6)))
      (let loop ((k 0) (hist '()))
        (let* ((f (self 'step! closure))
               (gn (or last-grad-norm 0.0))
               (h2 (cons f hist)))
          (if (or (<= gn tol) (>= (+ k 1) max-iter))
              (let ((res (make-dict)))
                (dict-set! res 'fun f)
                (dict-set! res 'grad-norm gn)
                (dict-set! res 'nit (+ k 1))
                (dict-set! res 'nfev nfev)
                (dict-set! res 'converged? (<= gn tol))
                (dict-set! res 'history (reverse h2))
                res)
              (loop (+ k 1) h2)))))))

;; ============================================================================
;; 5. Nonlinear Conjugate Gradient Family (FR, PR/PR+, HS, DY, HZ)
;; ============================================================================

(define-class NonlinearCG (Optimizer)
  "Nonlinear Conjugate Gradient optimizer with Strong Wolfe line search and Powell restart.
Supports beta formulas:
  - `'pr+` (default, Polak-Ribiere+ with max(0, beta) — globally convergent & fast!)
  - `'pr`  (classic Polak-Ribiere)
  - `'fr`  (Fletcher-Reeves)
  - `'hs`  (Hestenes-Stiefel+)
  - `'dy`  (Dai-Yuan)
  - `'hz`  (Hager-Zhang CG_DESCENT)
Usage:
  (NonlinearCG params ['variant 'pr+] ['line-search 'strong-wolfe]
               ['c1 1e-4] ['c2 0.1] ['restart-every #f] ['powell-restart 0.2] ['grad-fn #f])"
  (fields (variant 'pr+) (line-search 'strong-wolfe)
          (c1 1e-4) (c2 0.1) (max-ls-evals 25)
          (restart-every #f) (powell-restart #f)
          ;; Internal CG state
          (g-prev #f) (d-prev #f) (dg-prev #f) (alpha-prev 1.0) (cg-k 0))

  (constructor (p . opts)
    (let ((cfg (%opt-parse-opts opts '((variant . pr+) (line-search . strong-wolfe)
                                       (c1 . 1e-4) (c2 . 0.1) (max-ls-evals . 25)
                                       (restart-every . #f) (powell-restart . #f)
                                       (grad-fn . #f)))))
      (super 'init p 'grad-fn (dict-ref cfg 'grad-fn #f))
      (setq variant        (dict-ref cfg 'variant 'pr+)
            line-search    (dict-ref cfg 'line-search 'strong-wolfe)
            c1             (dict-ref cfg 'c1 1e-4)
            c2             (dict-ref cfg 'c2 0.1)
            max-ls-evals   (dict-ref cfg 'max-ls-evals 25)
            restart-every  (dict-ref cfg 'restart-every #f)
            powell-restart (dict-ref cfg 'powell-restart #f))))

  (method (reset!)
    (super 'reset!)
    (setq g-prev #f d-prev #f dg-prev #f alpha-prev 1.0 cg-k 0)
    self)

  (method (compute-beta g gp dp)
    (let* ((gg  (%opt-dot g g))
           (gpg (%opt-dot gp gp))
           (y   (g 'sub gp)))
      (cond
        ((<= gpg 1e-30) 0.0)
        ((eq? variant 'fr)
         (/ gg gpg))
        ((eq? variant 'pr)
         (/ (%opt-dot g y) gpg))
        ((eq? variant 'pr+)
         (max 0.0 (/ (%opt-dot g y) gpg)))
        ((eq? variant 'hs)
         (let ((dy (%opt-dot dp y)))
           (if (< (abs dy) 1e-30) 0.0 (max 0.0 (/ (%opt-dot g y) dy)))))
        ((eq? variant 'dy)
         (let ((dy (%opt-dot dp y)))
           (if (< (abs dy) 1e-30) 0.0 (/ gg dy))))
        ((eq? variant 'hz)
         (let ((dy (%opt-dot dp y)))
           (if (< (abs dy) 1e-30)
               0.0
               (let* ((yy   (%opt-dot y y))
                      (term (y 'sub (dp 'mul (* 2.0 (/ yy dy)))))
                      (bhz  (/ (%opt-dot term g) dy))
                      (eta  (/ -1.0 (* (max 1e-12 (%opt-norm2 dp)) (min 0.01 (sqrt gpg))))))
                 (max bhz eta)))))
        (else (error "NonlinearCG: unknown variant" variant)))))

  (method (step! closure)
    (let* ((eval-fg (%opt-make-eval-fg params closure grad-fn))
           (x       (%opt-pack params))
           (n       (x 'numel))
           (fg0     (eval-fg x))
           (f0      (car fg0))
           (g0      (cadr fg0))
           (gn      (%opt-inf-norm g0)))
      (setq nfev (+ nfev 1) last-loss f0 last-grad-norm gn)
      (if (<= gn 1e-14)
          f0
          (let* ((period (or restart-every (max 20 n)))
                 (gg0    (%opt-dot g0 g0))
                 (powell? (and g-prev powell-restart (> powell-restart 0.0) (> gg0 1e-30)
                               (>= (/ (abs (%opt-dot g0 g-prev)) gg0) powell-restart)))
                 (restart? (or (not g-prev) (not d-prev) (>= cg-k period) powell?))
                 (beta (if restart? 0.0 (self 'compute-beta g0 g-prev d-prev)))
                 (d-raw (if (= beta 0.0) (g0 'neg) ((g0 'neg) 'add (d-prev 'mul beta))))
                 (dg0-raw (%opt-dot g0 d-raw))
                 ;; Descent safeguard: if not a descent direction, reset to steepest descent
                 (d   (if (>= dg0-raw 0.0) (g0 'neg) d-raw))
                 (dg0 (if (>= dg0-raw 0.0) (- gg0) dg0-raw))
                 ;; Nocedal & Wright initial step estimate (eq. 3.60)
                 (a-init (if (and dg-prev (< dg-prev 0.0) (< dg0 0.0))
                             (min 10.0 (max 1e-12 (* alpha-prev (/ dg-prev dg0))))
                             (min 1.0 (/ 1.0 (+ 1.0 (sqrt gg0))))))
                 (ls-res (if (eq? line-search 'armijo)
                             (line-search-armijo eval-fg x f0 g0 d 'alpha0 a-init 'c1 c1 'max-evals max-ls-evals)
                             (line-search-strong-wolfe eval-fg x f0 g0 d 'alpha0 a-init 'c1 c1 'c2 c2 'max-evals max-ls-evals)))
                 (alpha (list-ref ls-res 0))
                 (fn    (list-ref ls-res 1))
                 (gn-v  (list-ref ls-res 2))
                 (ev    (list-ref ls-res 3)))
            (setq nfev (+ nfev ev))
            (%opt-unpack! params (x 'add (d 'mul alpha)))
            (setq g-prev g0
                  d-prev d
                  dg-prev dg0
                  alpha-prev (if (> alpha 1e-12) alpha 1.0)
                  cg-k (if (or restart? (>= dg0-raw 0.0)) 1 (+ cg-k 1))
                  nit (+ nit 1)
                  last-loss fn
                  last-grad-norm (%opt-inf-norm gn-v))
            fn)))))

(define-class FletcherReevesCG (NonlinearCG)
  "Fletcher-Reeves Nonlinear Conjugate Gradient (beta = ||g_k||^2 / ||g_{k-1}||^2).
Usage: (FletcherReevesCG params ['c1 1e-4] ['c2 0.1] ['powell-restart 0.2] ['grad-fn #f])"
  (constructor (p . opts)
    (apply super 'init p 'variant 'fr opts)))

(define-class PolakRibiereCG (NonlinearCG)
  "Polak-Ribiere(+) Nonlinear Conjugate Gradient (beta = max(0, g_k . (g_k - g_{k-1}) / ||g_{k-1}||^2)).
Pass `'positive? #f` for classic unconstrained Polak-Ribiere.
Usage: (PolakRibiereCG params ['positive? #t] ['c1 1e-4] ['c2 0.1] ['powell-restart 0.2] ['grad-fn #f])"
  (constructor (p . opts)
    (let* ((cfg (%opt-parse-opts opts '((positive? . #t))))
           (v   (if (dict-ref cfg 'positive? #t) 'pr+ 'pr))
           ;; Strip 'positive? before forwarding to NonlinearCG
           (clean (let loop ((xs opts) (acc '()))
                    (cond ((null? xs) (reverse acc))
                          ((eq? (car xs) 'positive?) (loop (cddr xs) acc))
                          (else (loop (cddr xs) (cons (cadr xs) (cons (car xs) acc))))))))
      (apply super 'init p 'variant v clean))))

(define-class HestenesStiefelCG (NonlinearCG)
  "Hestenes-Stiefel Nonlinear Conjugate Gradient (beta = max(0, g_k . y_k / (d_{k-1} . y_k))).
Usage: (HestenesStiefelCG params ['c1 1e-4] ['c2 0.1] ['grad-fn #f])"
  (constructor (p . opts)
    (apply super 'init p 'variant 'hs opts)))

(define-class DaiYuanCG (NonlinearCG)
  "Dai-Yuan Nonlinear Conjugate Gradient (beta = ||g_k||^2 / (d_{k-1} . y_k)).
Usage: (DaiYuanCG params ['c1 1e-4] ['c2 0.1] ['grad-fn #f])"
  (constructor (p . opts)
    (apply super 'init p 'variant 'dy opts)))

(define-class HagerZhangCG (NonlinearCG)
  "Hager-Zhang (CG_DESCENT) Nonlinear Conjugate Gradient with guaranteed descent property.
Usage: (HagerZhangCG params ['c1 1e-4] ['c2 0.1] ['grad-fn #f])"
  (constructor (p . opts)
    (apply super 'init p 'variant 'hz opts)))

;; ============================================================================
;; 6. Full BFGS Quasi-Newton Optimizer (Nocedal & Wright Algorithm 6.1)
;; ============================================================================

(define-class BFGS (Optimizer)
  "Full Inverse-Hessian BFGS Quasi-Newton optimizer (O(N^2) memory, superlinear convergence).
Maintains inverse Hessian H_k with Oren-Luenberger first-step scaling and curvature-guarded
Sherman-Morrison-Woodbury updates + Strong Wolfe line search.
Usage:
  (BFGS params ['line-search 'strong-wolfe] ['c1 1e-4] ['c2 0.9] ['max-ls-evals 25] ['grad-fn #f])"
  (fields (line-search 'strong-wolfe) (c1 1e-4) (c2 0.9) (max-ls-evals 25)
          (H #f) (has-scaled? #f))

  (constructor (p . opts)
    (let ((cfg (%opt-parse-opts opts '((line-search . strong-wolfe) (c1 . 1e-4) (c2 . 0.9)
                                       (max-ls-evals . 25) (grad-fn . #f)))))
      (super 'init p 'grad-fn (dict-ref cfg 'grad-fn #f))
      (setq line-search  (dict-ref cfg 'line-search 'strong-wolfe)
            c1           (dict-ref cfg 'c1 1e-4)
            c2           (dict-ref cfg 'c2 0.9)
            max-ls-evals (dict-ref cfg 'max-ls-evals 25))))

  (method (reset!)
    (super 'reset!)
    (setq H #f has-scaled? #f)
    self)

  (method (step! closure)
    (let* ((eval-fg (%opt-make-eval-fg params closure grad-fn))
           (x       (%opt-pack params))
           (n       (x 'numel))
           (dt      (x 'dtype))
           (dev     (x 'device))
           (fg0     (eval-fg x))
           (f0      (car fg0))
           (g0      (cadr fg0))
           (gn      (%opt-inf-norm g0)))
      (setq nfev (+ nfev 1) last-loss f0 last-grad-norm gn)
      (when (not H)
        (setq H (tensor-eye n 'dtype dt 'device dev)))
      (if (<= gn 1e-14)
          f0
          (let* ((d-raw ((tensor-matmul H g0) 'neg))
                 (dg0   (%opt-dot g0 d-raw))
                 ;; Reset H if non-descent
                 (d     (if (>= dg0 0.0)
                            (begin (setq H (tensor-eye n 'dtype dt 'device dev))
                                   (g0 'neg))
                            d-raw))
                 (a0    (if (not has-scaled?) (min 1.0 (/ 1.0 (+ 1.0 (%opt-norm2 g0)))) 1.0))
                 (ls    (if (eq? line-search 'armijo)
                            (line-search-armijo eval-fg x f0 g0 d 'alpha0 a0 'c1 c1 'max-evals max-ls-evals)
                            (line-search-strong-wolfe eval-fg x f0 g0 d 'alpha0 a0 'c1 c1 'c2 c2 'max-evals max-ls-evals)))
                 (alpha (list-ref ls 0))
                 (fn    (list-ref ls 1))
                 (gn-v  (list-ref ls 2))
                 (ev    (list-ref ls 3))
                 (s     (d 'mul alpha))
                 (y     (gn-v 'sub g0))
                 (ys    (%opt-dot y s))
                 (sn    (%opt-norm2 s))
                 (yn    (%opt-norm2 y)))
            (setq nfev (+ nfev ev))
            (%opt-unpack! params (x 'add s))
            ;; Curvature-guarded BFGS inverse-Hessian update
            (when (> ys (* 1e-10 sn yn))
              (no-grad
                (let* ((rho (/ 1.0 ys))
                       ;; First-step Oren-Luenberger scaling H_0 = (s.y / y.y) * I
                       (Hcur (if (not has-scaled?)
                                 (begin
                                   (setq has-scaled? #t)
                                   ((tensor-eye n 'dtype dt 'device dev) 'mul (/ ys (* yn yn))))
                                 H))
                       (I    (tensor-eye n 'dtype dt 'device dev))
                       (syT  (tensor-outer s y))
                       (ysT  (tensor-outer y s))
                       (ssT  (tensor-outer s s))
                       (V1   (I 'sub (syT 'mul rho)))
                       (V2   (I 'sub (ysT 'mul rho))))
                  (setq H ((tensor-matmul (tensor-matmul V1 Hcur) V2) 'add (ssT 'mul rho))))))
            (setq nit (+ nit 1)
                  last-loss fn
                  last-grad-norm (%opt-inf-norm gn-v))
            fn)))))

;; ============================================================================
;; 7. Limited-Memory BFGS (L-BFGS — Nocedal & Wright Algorithm 7.4 Two-Loop)
;; ============================================================================

(define-class LBFGS (Optimizer)
  "Limited-Memory BFGS (L-BFGS) Quasi-Newton optimizer (O(m*N) memory via Two-Loop Recursion).
Scales cleanly from small scientific functions to neural network `Module`s.
Usage:
  (LBFGS params ['history-size 10] ['line-search 'strong-wolfe]
                ['c1 1e-4] ['c2 0.9] ['max-ls-evals 25] ['grad-fn #f])"
  (fields (history-size 10) (line-search 'strong-wolfe)
          (c1 1e-4) (c2 0.9) (max-ls-evals 25)
          ;; Circular history (most recent at head): lists of (s y rho)
          (hist '()) (gamma 1.0))

  (constructor (p . opts)
    (let ((cfg (%opt-parse-opts opts '((history-size . 10) (line-search . strong-wolfe)
                                       (c1 . 1e-4) (c2 . 0.9) (max-ls-evals . 25) (grad-fn . #f)))))
      (super 'init p 'grad-fn (dict-ref cfg 'grad-fn #f))
      (setq history-size (max 1 (dict-ref cfg 'history-size 10))
            line-search  (dict-ref cfg 'line-search 'strong-wolfe)
            c1           (dict-ref cfg 'c1 1e-4)
            c2           (dict-ref cfg 'c2 0.9)
            max-ls-evals (dict-ref cfg 'max-ls-evals 25))))

  (method (reset!)
    (super 'reset!)
    (setq hist '() gamma 1.0)
    self)

  ;; Exact Nocedal & Wright Algorithm 7.4: compute d = -H_k g_k in O(m * N)
  (method (two-loop-direction g)
    (if (null? hist)
        (g 'neg)
        (no-grad
          (let* ((bwd (let loop ((hs hist) (q (g 'clone)) (alphas '()))
                        (if (null? hs)
                            (list q alphas) ; alphas ordered oldest -> newest!
                            (let* ((s   (list-ref (car hs) 0))
                                   (y   (list-ref (car hs) 1))
                                   (rho (list-ref (car hs) 2))
                                   (a   (* rho (%opt-dot s q)))
                                   (qn  (q 'sub (y 'mul a))))
                              (loop (cdr hs) qn (cons a alphas))))))
                 (q-end  (car bwd))
                 (alphas (cadr bwd))
                 (r0     (q-end 'mul gamma))
                 (r-fin  (let loop ((hs (reverse hist)) (as alphas) (r r0))
                           (if (null? hs)
                               r
                               (let* ((s   (list-ref (car hs) 0))
                                      (y   (list-ref (car hs) 1))
                                      (rho (list-ref (car hs) 2))
                                      (b   (* rho (%opt-dot y r)))
                                      (rn  (r 'add (s 'mul (- (car as) b)))))
                                 (loop (cdr hs) (cdr as) rn))))))
            (r-fin 'neg)))))

  (method (push-pair! s y rho)
    (let ((nh (cons (list s y rho) hist)))
      (if (> (length nh) history-size)
          (let take-m ((xs nh) (k history-size) (acc '()))
            (if (or (<= k 0) (null? xs))
                (setq hist (reverse acc))
                (take-m (cdr xs) (- k 1) (cons (car xs) acc))))
          (setq hist nh))))

  (method (step! closure)
    (let* ((eval-fg (%opt-make-eval-fg params closure grad-fn))
           (x       (%opt-pack params))
           (fg0     (eval-fg x))
           (f0      (car fg0))
           (g0      (cadr fg0))
           (gn      (%opt-inf-norm g0)))
      (setq nfev (+ nfev 1) last-loss f0 last-grad-norm gn)
      (if (<= gn 1e-14)
          f0
          (let* ((d-raw (self 'two-loop-direction g0))
                 (dg0   (%opt-dot g0 d-raw))
                 (d     (if (>= dg0 0.0)
                            (begin (setq hist '() gamma 1.0) (g0 'neg))
                            d-raw))
                 (a0    (if (null? hist) (min 1.0 (/ 1.0 (+ 1.0 (%opt-norm2 g0)))) 1.0))
                 (ls    (if (eq? line-search 'armijo)
                            (line-search-armijo eval-fg x f0 g0 d 'alpha0 a0 'c1 c1 'max-evals max-ls-evals)
                            (line-search-strong-wolfe eval-fg x f0 g0 d 'alpha0 a0 'c1 c1 'c2 c2 'max-evals max-ls-evals)))
                 (alpha (list-ref ls 0))
                 (fn    (list-ref ls 1))
                 (gn-v  (list-ref ls 2))
                 (ev    (list-ref ls 3))
                 (s     (d 'mul alpha))
                 (y     (gn-v 'sub g0))
                 (ys    (%opt-dot y s))
                 (sn    (%opt-norm2 s))
                 (yn    (%opt-norm2 y)))
            (setq nfev (+ nfev ev))
            (%opt-unpack! params (x 'add s))
            (when (> ys (* 1e-10 sn yn))
              (self 'push-pair! s y (/ 1.0 ys))
              (setq gamma (/ ys (* yn yn))))
            (setq nit (+ nit 1)
                  last-loss fn
                  last-grad-norm (%opt-inf-norm gn-v))
            fn)))))

;; ============================================================================
;; 8. Steepest Descent, Barzilai-Borwein & Hessian-Free Newton-CG
;; ============================================================================

(define-class GradientDescent (Optimizer)
  "Steepest Gradient Descent with Strong Wolfe / Armijo line search (or fixed `'lr` + Nesterov momentum).
Usage:
  (GradientDescent params ['line-search 'strong-wolfe] ['lr #f] ['momentum 0.0] ['nesterov? #t])"
  (fields (line-search 'strong-wolfe) (lr #f) (momentum 0.0) (nesterov? #t)
          (c1 1e-4) (c2 0.9) (vel #f))
  (constructor (p . opts)
    (let ((cfg (%opt-parse-opts opts '((line-search . strong-wolfe) (lr . #f)
                                       (momentum . 0.0) (nesterov? . #t)
                                       (c1 . 1e-4) (c2 . 0.9) (grad-fn . #f)))))
      (super 'init p 'grad-fn (dict-ref cfg 'grad-fn #f))
      (setq line-search (dict-ref cfg 'line-search 'strong-wolfe)
            lr          (dict-ref cfg 'lr #f)
            momentum    (dict-ref cfg 'momentum 0.0)
            nesterov?   (dict-ref cfg 'nesterov? #t)
            c1          (dict-ref cfg 'c1 1e-4)
            c2          (dict-ref cfg 'c2 0.9))))
  (method (reset!) (super 'reset!) (setq vel #f) self)
  (method (step! closure)
    (let* ((eval-fg (%opt-make-eval-fg params closure grad-fn))
           (x       (%opt-pack params))
           (fg0     (eval-fg x))
           (f0      (car fg0))
           (g0      (cadr fg0))
           (gn      (%opt-inf-norm g0)))
      (setq nfev (+ nfev 1) last-loss f0 last-grad-norm gn)
      (if (<= gn 1e-14)
          f0
          (if lr
              (let* ((v-new (if (> momentum 0.0)
                                (if vel ((vel 'mul momentum) 'add g0) g0)
                                g0))
                     (upd   (if (and (> momentum 0.0) nesterov?)
                                (g0 'add (v-new 'mul momentum))
                                v-new))
                     (xn    (x 'sub (upd 'mul lr)))
                     (fg1   (eval-fg xn)))
                (setq vel v-new nfev (+ nfev 1) nit (+ nit 1)
                      last-loss (car fg1) last-grad-norm (%opt-inf-norm (cadr fg1)))
                (car fg1))
              (let* ((d  (g0 'neg))
                     (ls (if (eq? line-search 'armijo)
                             (line-search-armijo eval-fg x f0 g0 d 'c1 c1)
                             (line-search-strong-wolfe eval-fg x f0 g0 d 'c1 c1 'c2 c2)))
                     (a  (list-ref ls 0))
                     (fn (list-ref ls 1))
                     (gv (list-ref ls 2))
                     (ev (list-ref ls 3)))
                (setq nfev (+ nfev ev) nit (+ nit 1) last-loss fn last-grad-norm (%opt-inf-norm gv))
                (%opt-unpack! params (x 'add (d 'mul a)))
                fn))))))

(define-class BarzilaiBorwein (Optimizer)
  "Barzilai-Borwein spectral gradient method (alternating BB1/BB2 step sizes with Armijo safeguard).
O(N) memory, often dramatically faster than steepest descent on smooth problems!
Usage: (BarzilaiBorwein params ['mode 'alt] ['c1 1e-4] ['grad-fn #f])  ; 'alt | 'bb1 | 'bb2"
  (fields (mode 'alt) (c1 1e-4) (x-prev #f) (g-prev #f))
  (constructor (p . opts)
    (let ((cfg (%opt-parse-opts opts '((mode . alt) (c1 . 1e-4) (grad-fn . #f)))))
      (super 'init p 'grad-fn (dict-ref cfg 'grad-fn #f))
      (setq mode (dict-ref cfg 'mode 'alt) c1 (dict-ref cfg 'c1 1e-4))))
  (method (reset!) (super 'reset!) (setq x-prev #f g-prev #f) self)
  (method (step! closure)
    (let* ((eval-fg (%opt-make-eval-fg params closure grad-fn))
           (x       (%opt-pack params))
           (fg0     (eval-fg x))
           (f0      (car fg0))
           (g0      (cadr fg0))
           (gn      (%opt-inf-norm g0)))
      (setq nfev (+ nfev 1) last-loss f0 last-grad-norm gn)
      (if (<= gn 1e-14)
          f0
          (let* ((d (g0 'neg))
                 (a-bb
                   (if (not x-prev)
                       (min 1.0 (/ 1.0 (+ 1.0 (%opt-norm2 g0))))
                       (let* ((s  (x 'sub x-prev))
                              (y  (g0 'sub g-prev))
                              (sy (%opt-dot s y))
                              (ss (%opt-dot s s))
                              (yy (%opt-dot y y))
                              (use-bb1 (or (eq? mode 'bb1) (and (eq? mode 'alt) (= (% nit 2) 0)))))
                         (cond
                           ((<= sy 1e-14) (min 1.0 (/ 1.0 (+ 1.0 (%opt-norm2 g0)))))
                           (use-bb1       (max 1e-8 (min 1e4 (/ ss sy))))
                           (else          (max 1e-8 (min 1e4 (/ sy (max 1e-30 yy)))))))))
                 (ls (line-search-armijo eval-fg x f0 g0 d 'alpha0 a-bb 'c1 c1 'max-evals 20))
                 (a  (list-ref ls 0))
                 (fn (list-ref ls 1))
                 (gv (list-ref ls 2))
                 (ev (list-ref ls 3)))
            (setq nfev (+ nfev ev) x-prev x g-prev g0
                  nit (+ nit 1) last-loss fn last-grad-norm (%opt-inf-norm gv))
            (%opt-unpack! params (x 'add (d 'mul a)))
            fn)))))

(define-class NewtonCG (Optimizer)
  "Hessian-Free Truncated Newton-CG optimizer (Nocedal & Wright Algorithm 7.1).
Computes exact Pearlmutter Hessian-vector products H*v via PyTorch double-backprop
without ever forming the dense N x N Hessian matrix, using Eisenstat-Walker CG
termination + negative-curvature safeguard + Strong Wolfe line search!
Usage: (NewtonCG params ['cg-max-iter 30] ['c1 1e-4] ['c2 0.9])"
  (fields (cg-max-iter 30) (c1 1e-4) (c2 0.9))
  (constructor (p . opts)
    (let ((cfg (%opt-parse-opts opts '((cg-max-iter . 30) (c1 . 1e-4) (c2 . 0.9)))))
      (super 'init p)
      (setq cg-max-iter (dict-ref cfg 'cg-max-iter 30)
            c1          (dict-ref cfg 'c1 1e-4)
            c2          (dict-ref cfg 'c2 0.9))))

  (method (step! closure)
    (let* ((eval-fg (%opt-make-eval-fg params closure #f))
           (x       (%opt-pack params))
           (n       (x 'numel))
           (dt      (x 'dtype))
           (dev     (x 'device)))
      ;; Compute loss & first gradient with graph kept for exact Pearlmutter H*v!
      (%opt-unpack! params x)
      (let* ((f-and-g
               (enable-grad
                 (let* ((loss  (closure))
                        (gs    (autograd-grad (list loss) params '() #t #t))
                        (g-gr  (if (= (length gs) 1)
                                   ((car gs) 'reshape (list n))
                                   (tensor-cat (map (lambda (gi) (gi 'reshape (list (gi 'numel)))) gs) 0))))
                   (list (loss 'item) (g-gr 'detach) g-gr))))
             (f0   (car f-and-g))
             (g0   (cadr f-and-g))
             (g-gr (caddr f-and-g))
             (gn   (%opt-inf-norm g0))
             (gn2  (%opt-norm2 g0)))
        (setq nfev (+ nfev 1) last-loss f0 last-grad-norm gn)
        (if (<= gn 1e-14)
            f0
            (let* ((hvp (lambda (v)
                          (enable-grad
                            (let* ((gv  ((g-gr 'mul v) 'sum))
                                   (hvs (autograd-grad (list gv) params '() #t #f)))
                              (if (= (length hvs) 1)
                                  (((car hvs) 'detach) 'reshape (list n))
                                  (tensor-cat (map (lambda (hi) ((hi 'detach) 'reshape (list (hi 'numel)))) hvs) 0))))))
                   ;; Eisenstat-Walker forcing tolerance: min(0.01, sqrt(||g||)) * ||g||
                   (eps-cg (* (min 0.01 (sqrt gn2)) gn2))
                   (z0     (tensor-zeros (list n) 'dtype dt 'device dev))
                   (r0     (g0 'clone))
                   (d-cg   (r0 'neg))
                   (rs0    (%opt-dot r0 r0))
                   ;; Truncated CG with negative-curvature exit
                   (p-dir
                     (let loop ((j 0) (z z0) (r r0) (dj d-cg) (rsold rs0))
                       (if (or (>= j cg-max-iter) (<= (sqrt (max 0.0 rsold)) eps-cg))
                           (if (= j 0) (g0 'neg) z)
                           (let* ((Hd  (hvp dj))
                                  (dHd (%opt-dot dj Hd)))
                             (if (<= dHd 1e-12)
                                 (if (= j 0) (g0 'neg) z)
                                 (let* ((a     (/ rsold dHd))
                                        (zn    (z 'add (dj 'mul a)))
                                        (rn    (r 'add (Hd 'mul a)))
                                        (rsnew (%opt-dot rn rn))
                                        (beta  (/ rsnew rsold))
                                        (dn    ((rn 'neg) 'add (dj 'mul beta))))
                                   (loop (+ j 1) zn rn dn rsnew)))))))
                   (dir (if (>= (%opt-dot g0 p-dir) 0.0) (g0 'neg) p-dir))
                   (ls  (line-search-strong-wolfe eval-fg x f0 g0 dir 'alpha0 1.0 'c1 c1 'c2 c2))
                   (a   (list-ref ls 0))
                   (fn  (list-ref ls 1))
                   (gv  (list-ref ls 2))
                   (ev  (list-ref ls 3)))
              (setq nfev (+ nfev ev) nit (+ nit 1) last-loss fn last-grad-norm (%opt-inf-norm gv))
              (%opt-unpack! params (x 'add (dir 'mul a)))
              fn))))))

;; ============================================================================
;; 9. Derivative-Free Nelder-Mead Simplex Optimizer
;; ============================================================================

(define-class NelderMead (Optimizer)
  "Derivative-free Nelder-Mead simplex optimizer for non-smooth or black-box objectives.
Usage: (NelderMead params ['init-step 0.1] ['alpha 1.0] ['gamma 2.0] ['rho 0.5] ['sigma 0.5])"
  (fields (init-step 0.1) (alpha 1.0) (gamma 2.0) (rho 0.5) (sigma 0.5)
          (simplex #f)) ; list of (f . x-vec) sorted ascending by f

  (constructor (p . opts)
    (let ((cfg (%opt-parse-opts opts '((init-step . 0.1) (alpha . 1.0) (gamma . 2.0)
                                       (rho . 0.5) (sigma . 0.5)))))
      (super 'init p)
      (setq init-step (dict-ref cfg 'init-step 0.1)
            alpha     (dict-ref cfg 'alpha 1.0)
            gamma     (dict-ref cfg 'gamma 2.0)
            rho       (dict-ref cfg 'rho 0.5)
            sigma     (dict-ref cfg 'sigma 0.5))))

  (method (reset!) (super 'reset!) (setq simplex #f) self)

  (method (sort-simplex sx)
    (letrec ((ins (lambda (item lst)
                    (cond ((null? lst) (list item))
                          ((<= (car item) (caar lst)) (cons item lst))
                          (else (cons (car lst) (ins item (cdr lst)))))))
             (isort (lambda (lst acc)
                      (if (null? lst) acc (isort (cdr lst) (ins (car lst) acc))))))
      (isort sx '())))

  (method (eval-f closure x)
    (%opt-unpack! params x)
    (setq nfev (+ nfev 1))
    (let ((v (no-grad (closure))))
      (if (tensor? v) (v 'item) v)))

  (method (init-simplex! closure)
    (let* ((x0  (%opt-pack params))
           (n   (x0 'numel))
           (dt  (x0 'dtype))
           (dev (x0 'device))
           (pts (let loop ((i 0) (acc (list (cons (self 'eval-f closure x0) x0))))
                  (if (>= i n)
                      acc
                      (let* ((ei   (tensor-zeros (list n) 'dtype dt 'device dev))
                             (xi   ((x0 'ref i) 'item))
                             (step (if (> (abs xi) 1e-4) (* init-step xi) (* 0.05 init-step))))
                        (no-grad ((ei 'narrow 0 i 1) 'copy! (tensor (list step) 'dtype dt 'device dev)))
                        (let ((xv (x0 'add ei)))
                          (loop (+ i 1) (cons (cons (self 'eval-f closure xv) xv) acc))))))))
      (setq simplex (self 'sort-simplex pts))))

  (method (step! closure)
    (when (not simplex) (self 'init-simplex! closure))
    (no-grad
      (let* ((n     (- (length simplex) 1))
             (best  (car simplex))
             (s-hi  (list-ref simplex (- n 1)))
             (worst (list-ref simplex n))
             ;; Centroid of best n vertices (excluding worst)
             (xc    (let loop ((i 0) (xs simplex) (acc #f))
                      (if (>= i n)
                          (acc 'div n)
                          (loop (+ i 1) (cdr xs)
                                (if acc (acc 'add (cdar xs)) ((cdar xs) 'clone))))))
             (xw    (cdr worst))
             (xr    (xc 'add ((xc 'sub xw) 'mul alpha)))
             (fr    (self 'eval-f closure xr))
             (replace-worst (lambda (pair)
                              (let loop ((i 0) (xs simplex) (acc '()))
                                (if (= i n)
                                    (reverse (cons pair acc))
                                    (loop (+ i 1) (cdr xs) (cons (car xs) acc)))))))
        (cond
          ;; Reflection accepted
          ((and (>= fr (car best)) (< fr (car s-hi)))
           (setq simplex (self 'sort-simplex (replace-worst (cons fr xr)))))
          ;; Expansion
          ((< fr (car best))
           (let* ((xe (xc 'add ((xr 'sub xc) 'mul gamma)))
                  (fe (self 'eval-f closure xe)))
             (setq simplex (self 'sort-simplex (replace-worst (if (< fe fr) (cons fe xe) (cons fr xr)))))))
          ;; Contraction
          (else
           (let* ((xk (if (< fr (car worst))
                          (xc 'add ((xr 'sub xc) 'mul rho))
                          (xc 'add ((xw 'sub xc) 'mul rho))))
                  (fk (self 'eval-f closure xk)))
             (if (< fk (min fr (car worst)))
                 (setq simplex (self 'sort-simplex (replace-worst (cons fk xk))))
                 ;; Shrink toward best vertex
                 (let ((x0 (cdr best)))
                   (setq simplex
                         (self 'sort-simplex
                               (cons best
                                     (map (lambda (v)
                                            (let ((xs (x0 'add (((cdr v) 'sub x0) 'mul sigma))))
                                              (cons (self 'eval-f closure xs) xs)))
                                          (cdr simplex))))))))))
        (let* ((b   (car simplex))
               (w   (list-ref simplex n))
               (spr (abs (- (car w) (car b)))))
          (%opt-unpack! params (cdr b))
          (setq nit (+ nit 1) last-loss (car b) last-grad-norm spr)
          (car b))))))

;; ============================================================================
;; 10. Unified High-Level Driver: `(minimize f x0 ['method 'lbfgs] ...)`
;; ============================================================================

(define (minimize f x0 . opts)
  "Minimize scalar objective `f(x)` starting from initial Tensor `x0` (uses PyTorch autograd automatically!).

Options:
  'method       : 'lbfgs (default) | 'bfgs | 'cg-pr / 'polak-ribiere | 'cg-pr+ |
                  'cg-fr / 'fletcher-reeves | 'cg-hs | 'cg-dy | 'cg-hz |
                  'gd | 'bb / 'barzilai-borwein | 'newton-cg | 'nelder-mead
  'grad         : optional analytical gradient `(lambda (x) -> grad-tensor)`
  'max-iter     : max iterations (default 200)
  'tol          : infinity-norm gradient tolerance (default 1e-6)
  'history-size : L-BFGS memory size (default 10)
  'line-search  : 'strong-wolfe (default) | 'armijo
  'c1 / 'c2     : Wolfe line-search constants

Returns dict: `'x`, `'fun`, `'grad-norm`, `'nit`, `'nfev`, `'converged?`, `'history`."
  (let* ((cfg    (%opt-parse-opts opts '((method . lbfgs) (grad . #f) (max-iter . 200)
                                         (tol . 1e-6) (history-size . 10)
                                         (line-search . strong-wolfe)
                                         (c1 . 1e-4) (c2 . #f) (init-step . 0.1))))
         (meth   (dict-ref cfg 'method 'lbfgs))
         (gfn    (dict-ref cfg 'grad #f))
         (max-it (dict-ref cfg 'max-iter 200))
         (tol    (dict-ref cfg 'tol 1e-6))
         (m-hist (dict-ref cfg 'history-size 10))
         (ls     (dict-ref cfg 'line-search 'strong-wolfe))
         (c1     (dict-ref cfg 'c1 1e-4))
         (c2-opt (dict-ref cfg 'c2 #f))
         ;; Create a fresh detached leaf tensor clone so x0 is not mutated
         (x      (tensor-requires-grad! ((x0 'detach) 'clone) #t))
         (clos   (lambda () (f x)))
         (gclos  (if gfn (lambda () (gfn x)) #f))
         (opt
           (cond
             ((eq? meth 'lbfgs)
              (LBFGS x 'history-size m-hist 'line-search ls 'c1 c1 'c2 (or c2-opt 0.9) 'grad-fn gclos))
             ((eq? meth 'bfgs)
              (BFGS x 'line-search ls 'c1 c1 'c2 (or c2-opt 0.9) 'grad-fn gclos))
             ((or (eq? meth 'cg-pr+) (eq? meth 'cg-pr) (eq? meth 'polak-ribiere))
              (PolakRibiereCG x 'positive? (not (eq? meth 'cg-pr)) 'line-search ls
                              'c1 c1 'c2 (or c2-opt 0.1) 'grad-fn gclos))
             ((or (eq? meth 'cg-fr) (eq? meth 'fletcher-reeves))
              (FletcherReevesCG x 'line-search ls 'c1 c1 'c2 (or c2-opt 0.1) 'grad-fn gclos))
             ((or (eq? meth 'cg-hs) (eq? meth 'hestenes-stiefel))
              (HestenesStiefelCG x 'line-search ls 'c1 c1 'c2 (or c2-opt 0.1) 'grad-fn gclos))
             ((or (eq? meth 'cg-dy) (eq? meth 'dai-yuan))
              (DaiYuanCG x 'line-search ls 'c1 c1 'c2 (or c2-opt 0.1) 'grad-fn gclos))
             ((or (eq? meth 'cg-hz) (eq? meth 'hager-zhang))
              (HagerZhangCG x 'line-search ls 'c1 c1 'c2 (or c2-opt 0.1) 'grad-fn gclos))
             ((or (eq? meth 'gd) (eq? meth 'steepest-descent))
              (GradientDescent x 'line-search ls 'c1 c1 'c2 (or c2-opt 0.9) 'grad-fn gclos))
             ((or (eq? meth 'bb) (eq? meth 'barzilai-borwein))
              (BarzilaiBorwein x 'c1 c1 'grad-fn gclos))
             ((eq? meth 'newton-cg)
              (NewtonCG x 'c1 c1 'c2 (or c2-opt 0.9)))
             ((eq? meth 'nelder-mead)
              (NelderMead x 'init-step (dict-ref cfg 'init-step 0.1)))
             (else
              (error "minimize: unknown method" meth))))
         (res (opt 'optimize! clos max-it tol)))
    (dict-set! res 'x (x 'detach))
    res))
