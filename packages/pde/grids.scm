;; ============================================================================
;; packages/pde/grids.scm — Structured Grids, Operators & Boundary Conditions
;; ============================================================================
;;
;; Provides:
;;   - Grid constructors: `grid-1d`, `grid-2d`, `meshgrid-2d`
;;   - Boundary condition helpers: `apply-bc-1d!`, `apply-bc-2d!`
;;     (Dirichlet, Neumann, Periodic, Robin)
;;   - Differentiable 1D & 2D PyTorch tensor differential operators:
;;     `grad-1d`, `laplacian-1d`, `grad-x-2d`, `grad-y-2d`,
;;     `laplacian-2d` (5-pt & 9-pt isotropic Mehrstellen),
;;     `biharmonic-2d`, `divergence-2d`, `curl-2d`
;;   - Norms & CFL helpers: `pde-l2-norm`, `pde-linf-norm`, `pde-cfl-dt`

;; ==================== 1. Structured Grid Constructors ====================

(define (grid-1d a b n . rest)
  "Create a 1D uniform grid on `[a, b]` with `n` points (or `'interior? #t` excluding endpoints).
Returns dict with `'x` (float64 tensor), `'dx`, `'n`, `'a`, `'b`."
  (let* ((interior? (and (pair? rest) (eq? (car rest) 'interior?) (cadr rest)))
         (aa (* 1.0 a)) (bb (* 1.0 b))
         (dx (if interior? (/ (- bb aa) (+ n 1.0)) (/ (- bb aa) (max 1.0 (- n 1.0)))))
         (x  (if interior?
                 (tensor-linspace (+ aa dx) (- bb dx) n 'dtype 'float64)
                 (tensor-linspace aa bb n 'dtype 'float64)))
         (d  (make-dict)))
    (dict-set! d 'x x) (dict-set! d 'dx dx) (dict-set! d 'n n)
    (dict-set! d 'a aa) (dict-set! d 'b bb)
    d))

(define (meshgrid-2d x y)
  "Return `(cons X Y)` 2D float64 tensors of shape `[Nx, Ny]` where `X[i,j]=x[i]`, `Y[i,j]=y[j]`."
  (let* ((xt (if (tensor? x) (tensor-to x 'float64) (tensor x 'dtype 'float64)))
         (yt (if (tensor? y) (tensor-to y 'float64) (tensor y 'dtype 'float64)))
         (nx (xt 'numel)) (ny (yt 'numel))
         (X  ((xt 'unsqueeze 1) 'expand (list nx ny)))
         (Y  ((yt 'unsqueeze 0) 'expand (list nx ny))))
    (cons (X 'contiguous) (Y 'contiguous))))

(define (grid-2d ax bx nx ay by ny . rest)
  "Create a 2D uniform grid on `[ax, bx] x [ay, by]` (`'interior? #t` excludes boundary nodes).
Returns dict with `'x`, `'y`, `'X`, `'Y`, `'dx`, `'dy`, `'nx`, `'ny`."
  (let* ((gx (apply grid-1d ax bx nx rest))
         (gy (apply grid-1d ay by ny rest))
         (mg (meshgrid-2d (dict-ref gx 'x) (dict-ref gy 'x)))
         (d  (make-dict)))
    (dict-set! d 'x  (dict-ref gx 'x))
    (dict-set! d 'y  (dict-ref gy 'x))
    (dict-set! d 'X  (car mg))
    (dict-set! d 'Y  (cdr mg))
    (dict-set! d 'dx (dict-ref gx 'dx))
    (dict-set! d 'dy (dict-ref gy 'dx))
    (dict-set! d 'nx nx)
    (dict-set! d 'ny ny)
    d))

;; ==================== 2. Boundary Conditions ====================

(define (apply-bc-1d! u bc-left bc-right dx)
  "Apply 1D boundary conditions in-place to tensor `u` (`[N]`):
Each BC spec is one of:
  - `'(dirichlet val)`
  - `'(neumann flux)` (du/dn = flux)
  - `'(robin alpha beta g)` (alpha*u + beta*du/dn = g)
  - `'periodic`"
  (let ((n (u 'numel)))
    (cond
      ((eq? bc-left 'periodic)
       (let ((avg (* 0.5 (+ ((u [0]) 'item) ((u [(- n 1)]) 'item)))))
         (tensor-set! u 0 avg)
         (tensor-set! u (- n 1) avg)))
      (else
       ;; Left boundary (outward normal = -x)
       (let ((kind (car bc-left)))
         (cond
           ((eq? kind 'dirichlet) (tensor-set! u 0 (* 1.0 (cadr bc-left))))
           ((eq? kind 'neumann)
            ;; (u[0] - u[1])/dx = flux -> u[0] = u[1] + dx * flux
            (tensor-set! u 0 (+ ((u [1]) 'item) (* dx (* 1.0 (cadr bc-left))))))
           ((eq? kind 'robin)
            ;; alpha*u[0] + beta*(u[0]-u[1])/dx = g
            (let ((al (* 1.0 (cadr bc-left))) (be (* 1.0 (caddr bc-left))) (g (* 1.0 (cadddr bc-left))))
              (tensor-set! u 0 (/ (+ (* dx g) (* be ((u [1]) 'item))) (+ (* dx al) be)))))))
       ;; Right boundary (outward normal = +x)
       (let ((kind (car bc-right)))
         (cond
           ((eq? kind 'dirichlet) (tensor-set! u (- n 1) (* 1.0 (cadr bc-right))))
           ((eq? kind 'neumann)
            (tensor-set! u (- n 1) (+ ((u [(- n 2)]) 'item) (* dx (* 1.0 (cadr bc-right))))))
           ((eq? kind 'robin)
            (let ((al (* 1.0 (cadr bc-right))) (be (* 1.0 (caddr bc-right))) (g (* 1.0 (cadddr bc-right))))
              (tensor-set! u (- n 1) (/ (+ (* dx g) (* be ((u [(- n 2)]) 'item))) (+ (* dx al) be)))))))))
    u))

(define (apply-bc-2d! u bc . rest)
  "Apply 2D boundary conditions in-place on `[Nx, Ny]` tensor `u`:
`bc` is `'dirichlet` (with optional value/fn, default 0.0), `'neumann` (zero normal derivative), or `'periodic`."
  (let* ((sh (u 'shape)) (nx (car sh)) (ny (cadr sh))
         (val (if (pair? rest) (car rest) 0.0)))
    (cond
      ((eq? bc 'dirichlet)
       (let ((v (* 1.0 val)))
         (tensor-set! u 0 v)
         (tensor-set! u (- nx 1) v)
         (for* (i 0 nx)
           (tensor-set! u i 0 v)
           (tensor-set! u i (- ny 1) v))))
      ((eq? bc 'neumann)
       (tensor-set! u 0 (u [1 :]))
       (tensor-set! u (- nx 1) (u [(- nx 2) :]))
       (for* (i 0 nx)
         (tensor-set! u i 0 ((u [i 1]) 'item))
         (tensor-set! u i (- ny 1) ((u [i (- ny 2)]) 'item))))
      ((eq? bc 'periodic)
       (tensor-set! u 0 (u [(- nx 2) :]))
       (tensor-set! u (- nx 1) (u [1 :]))
       (for* (i 0 nx)
         (tensor-set! u i 0 ((u [i (- ny 2)]) 'item))
         (tensor-set! u i (- ny 1) ((u [i 1]) 'item)))))
    u))

;; ==================== 3. Vectorized Differentiable 1D & 2D Operators ====================

(define (grad-1d u dx . rest)
  "2nd-order central 1D derivative `du/dx` (`'bc 'periodic` or `'dirichlet` default)."
  (let ((bc (if (and (pair? rest) (eq? (car rest) 'bc)) (cadr rest) 'periodic)))
    (if (eq? bc 'periodic)
        (/ (- (tensor-roll u -1 0) (tensor-roll u 1 0)) (* 2.0 dx))
        (let* ((n  (u 'numel))
               (c  (/ (- (u [2:n]) (u [0:(- n 2)])) (* 2.0 dx)))
               (l  (/ (- (u [1]) (u [0])) dx))
               (r  (/ (- (u [(- n 1)]) (u [(- n 2)])) dx)))
          (tensor-cat (list (l 'unsqueeze 0) c (r 'unsqueeze 0)) 0)))))

(define (laplacian-1d u dx . rest)
  "2nd-order 1D Laplacian `d^2u/dx^2` (`'bc 'periodic`, `'dirichlet`, or `'neumann`)."
  (let ((bc (if (and (pair? rest) (eq? (car rest) 'bc)) (cadr rest) 'periodic))
        (inv2 (/ 1.0 (* dx dx))))
    (cond
      ((eq? bc 'periodic)
       (* inv2 (+ (tensor-roll u -1 0) (* -2.0 u) (tensor-roll u 1 0))))
      ((eq? bc 'dirichlet)
       (let* ((n (u 'numel))
              (z (tensor-zeros '(1) 'dtype (u 'dtype) 'device (u 'device)))
              (l (tensor-cat (list z (u [0:(- n 1)])) 0))
              (r (tensor-cat (list (u [1:n]) z) 0)))
         (* inv2 (+ l (* -2.0 u) r))))
      (else
       ;; Neumann (ghost = mirror)
       (let* ((n (u 'numel))
              (l (tensor-cat (list ((u [0]) 'unsqueeze 0) (u [0:(- n 1)])) 0))
              (r (tensor-cat (list (u [1:n]) ((u [(- n 1)]) 'unsqueeze 0)) 0)))
         (* inv2 (+ l (* -2.0 u) r)))))))

(define (%pde-pad-2d u bc)
  "Pad `[Nx, Ny]` tensor by 1 ghost cell on all 4 sides according to `bc` (`'periodic`, `'dirichlet`, `'neumann`)."
  (let* ((sh (u 'shape)) (nx (car sh)) (ny (cadr sh)))
    (cond
      ((eq? bc 'periodic)
       (let* ((ux (tensor-cat (list (u [(- nx 1):nx :]) u (u [0:1 :])) 0)))
         (tensor-cat (list (ux [: (- ny 1):ny]) ux (ux [: 0:1])) 1)))
      ((eq? bc 'dirichlet)
       (let* ((zx (tensor-zeros (list 1 ny) 'dtype (u 'dtype) 'device (u 'device)))
              (ux (tensor-cat (list zx u zx) 0))
              (zy (tensor-zeros (list (+ nx 2) 1) 'dtype (u 'dtype) 'device (u 'device))))
         (tensor-cat (list zy ux zy) 1)))
      (else
       ;; Neumann mirror
       (let* ((ux (tensor-cat (list (u [0:1 :]) u (u [(- nx 1):nx :])) 0)))
         (tensor-cat (list (ux [: 0:1]) ux (ux [: (- ny 1):ny])) 1))))))

(define (grad-x-2d u dx . rest)
  "2nd-order central derivative `du/dx` (along axis 0) on `[Nx, Ny]` tensor (fully differentiable!)."
  (let* ((bc (if (and (pair? rest) (eq? (car rest) 'bc)) (cadr rest) 'periodic))
         (p  (%pde-pad-2d u bc))
         (sh (u 'shape)) (nx (car sh)) (ny (cadr sh)))
    (/ (- (p [2:(+ nx 2) 1:(+ ny 1)]) (p [0:nx 1:(+ ny 1)])) (* 2.0 dx))))

(define (grad-y-2d u dy . rest)
  "2nd-order central derivative `du/dy` (along axis 1) on `[Nx, Ny]` tensor (fully differentiable!)."
  (let* ((bc (if (and (pair? rest) (eq? (car rest) 'bc)) (cadr rest) 'periodic))
         (p  (%pde-pad-2d u bc))
         (sh (u 'shape)) (nx (car sh)) (ny (cadr sh)))
    (/ (- (p [1:(+ nx 1) 2:(+ ny 2)]) (p [1:(+ nx 1) 0:ny])) (* 2.0 dy))))

(define (laplacian-2d u dx dy . rest)
  "2D Laplacian `d^2u/dx^2 + d^2u/dy^2` on `[Nx, Ny]` tensor (fully differentiable!).
Options: `'bc 'periodic|'dirichlet|'neumann`, `'stencil 5|9` (9 = isotropic Mehrstellen stencil when dx=dy!)."
  (let ((bc 'periodic) (stencil 5))
    (let lp ((xs rest))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'bc)      (setq bc      (cadr xs)))
              ((eq? (car xs) 'stencil) (setq stencil (cadr xs))))
        (lp (cddr xs))))
    (let* ((p  (%pde-pad-2d u bc))
           (sh (u 'shape)) (nx (car sh)) (ny (cadr sh))
           (c  (p [1:(+ nx 1) 1:(+ ny 1)]))
           (xp (p [2:(+ nx 2) 1:(+ ny 1)]))
           (xm (p [0:nx       1:(+ ny 1)]))
           (yp (p [1:(+ nx 1) 2:(+ ny 2)]))
           (ym (p [1:(+ nx 1) 0:ny])))
      (if (= stencil 9)
          ;; 9-point isotropic Mehrstellen stencil: (4*(N+S+E+W) + (NE+NW+SE+SW) - 20*C) / (6*h^2)
          (let ((pp (p [2:(+ nx 2) 2:(+ ny 2)]))
                (pm (p [2:(+ nx 2) 0:ny]))
                (mp (p [0:nx       2:(+ ny 2)]))
                (mm (p [0:nx       0:ny])))
            (/ (+ (* 4.0 (+ xp xm yp ym)) (+ pp pm mp mm) (* -20.0 c))
               (* 6.0 dx dy)))
          (+ (/ (+ xp (* -2.0 c) xm) (* dx dx))
             (/ (+ yp (* -2.0 c) ym) (* dy dy)))))))

(define (biharmonic-2d u dx dy . rest)
  "2D Biharmonic operator `nabla^4 u = nabla^2(nabla^2 u)`."
  (apply laplacian-2d (apply laplacian-2d u dx dy rest) dx dy rest))

(define (divergence-2d ux uy dx dy . rest)
  "2D divergence `du_x/dx + du_y/dy`."
  (+ (apply grad-x-2d ux dx rest) (apply grad-y-2d uy dy rest)))

(define (curl-2d ux uy dx dy . rest)
  "2D scalar vorticity / curl `du_y/dx - du_x/dy`."
  (- (apply grad-x-2d uy dx rest) (apply grad-y-2d ux dy rest)))

;; ==================== 4. Norms & CFL Diagnostics ====================

(define (pde-l2-norm u cell-vol)
  "Discrete L2 norm `sqrt(cell-vol * sum(u^2))`."
  (sqrt (* (* 1.0 cell-vol) ((tensor-sum (* u u)) 'item))))

(define (pde-linf-norm u)
  "Discrete L-infinity (max) norm `max(|u|)`."
  (((tensor-abs u) 'max) 'item))

(define (pde-cfl-dt dx max-speed . rest)
  "Compute CFL-safe timestep `cfl * dx / max-speed` (default `cfl = 0.5`)."
  (let ((cfl (if (pair? rest) (* 1.0 (car rest)) 0.5)))
    (/ (* cfl dx) (max 1e-12 (* 1.0 max-speed)))))
