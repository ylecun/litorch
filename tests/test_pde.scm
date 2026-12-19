;; ============================================================================
;; tests/test_pde.scm — Comprehensive Test Suite for `packages/pde`
;; ============================================================================
;; Verifies every PDE paradigm against exact analytical benchmarks:
;;   1. Grids, BCs & differential operators (5-pt & 9-pt Mehrstellen Laplacian, div/curl)
;;   2. Spectral Elliptic: Inhomogeneous Dirichlet Poisson, Neumann DCT, Periodic FFT,
;;      Helmholtz, Biharmonic Navier Plate
;;   3. Optimal O(N) Geometric Multigrid V-Cycle & Variable-Coeff Elliptic PCG
;;   4. Peaceman-Rachford 2D ADI Heat vs exact exp(-2*pi^2*alpha*t)
;;   5. MUSCL-TVD Burgers shock capturing & HLL 1D Compressible Euler (Sod Shock Tube!)
;;   6. 2D Wave, Gray-Scott Turing patterns, & mass-conserving FFT Cahn-Hilliard
;;   7. 2D Incompressible Navier-Stokes: Pseudo-Spectral Taylor-Green Vortex exact decay
;;      & Chorin Projection Lid-Driven Cavity
;;   8. Unitary Split-Step Fourier Quantum Schrodinger (probability conservation ~1e-14!)
;;   9. 1D & 2D Unstructured Triangular P1 FEM + Circular Disk Drumhead Eigenmodes (j_{0,1}^2!)
;;  10. Physics-Informed Neural Network (PINN) with exact 2nd-order autograd +
;;      Differentiable Inverse PDE diffusivity recovery!

(import "pde")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))
(define (approx= a b tol) (< (abs (- (* 1.0 a) (* 1.0 b))) tol))

(println "=== Running test_pde.scm ===")
(torch-manual-seed! 7)

;; ==================== 1. Grids & Differential Operators ====================
(define g2 (grid-2d 0 (* 2.0 PI) 32 0 (* 2.0 PI) 32))
;; Periodic grid without duplicate endpoint
(define xp (tensor-linspace 0 (* 2.0 PI) 33 'dtype 'float64))
(define x32 (xp [0:32]))
(define dxp (/ (* 2.0 PI) 32.0))
(define mgp (meshgrid-2d x32 x32))
(define Xp (car mgp)) (define Yp (cdr mgp))
(define f-sin (* (sin Xp) (cos Yp)))
;; nabla^2 (sin x cos y) = -2 sin x cos y
(chk "5-pt periodic laplacian-2d matches -2*u"
     (< (pde-linf-norm (- (laplacian-2d f-sin dxp dxp 'bc 'periodic 'stencil 5) (* -2.0 f-sin))) 0.01))
(chk "9-pt isotropic Mehrstellen laplacian-2d matches -2*u"
     (< (pde-linf-norm (- (laplacian-2d f-sin dxp dxp 'bc 'periodic 'stencil 9) (* -2.0 f-sin))) 0.015))
;; Incompressible velocity field u = (-sin y, sin x) has div = 0 and curl = cos x + cos y
(define ux-f (- (sin Yp)))
(define uy-f (sin Xp))
(chk "divergence-2d of divergence-free field == 0 (< 1e-13)"
     (< (pde-linf-norm (divergence-2d ux-f uy-f dxp dxp 'bc 'periodic)) 1e-13))
(chk "curl-2d matches cos(x) + cos(y)"
     (< (pde-linf-norm (- (curl-2d ux-f uy-f dxp dxp 'bc 'periodic) (+ (cos Xp) (cos Yp)))) 0.015))

;; ==================== 2. Spectral Elliptic Solvers ====================
;; 2a. Inhomogeneous Dirichlet Laplace: nabla^2 u = 0 on [0,1]^2 with u=1 on all 4 boundaries -> u === 1!
(define gi (grid-2d 0 1 15 0 1 15 'interior? #t))
(define Xi (dict-ref gi 'X)) (define Yi (dict-ref gi 'Y))
(define dxi (dict-ref gi 'dx))
(define u-const (poisson-2d-dirichlet (tensor-zeros '(15 15) 'dtype 'float64) dxi dxi
                                      'bc-top 1.0 'bc-bottom 1.0 'bc-left 1.0 'bc-right 1.0))
(chk "Inhomogeneous Dirichlet Poisson with u=1 on boundary gives u === 1 (< 1e-12)"
     (< (pde-linf-norm (- u-const 1.0)) 1e-12))

;; 2b. Neumann DCT Poisson: u = cos(pi*x)*cos(pi*y) -> nabla^2 u = -2*pi^2 * u, du/dn = 0!
(define gn-x (tensor-linspace (/ 0.5 16.0) (- 1.0 (/ 0.5 16.0)) 16 'dtype 'float64))
(define mgn  (meshgrid-2d gn-x gn-x))
(define u-neu-ex (* (cos (* PI (car mgn))) (cos (* PI (cdr mgn)))))
(define u-neu (poisson-2d-neumann (* -2.0 PI PI u-neu-ex) (/ 1.0 16.0) (/ 1.0 16.0)))
(chk "Neumann 2D DCT Poisson matches cos(pi x)cos(pi y) (< 5e-3)"
     (< (pde-linf-norm (- u-neu u-neu-ex)) 5e-3))

;; 2c. Periodic FFT Poisson: u = sin(x)*cos(y) -> nabla^2 u = -2*u
(define u-per (poisson-2d-periodic (* -2.0 f-sin) dxp dxp))
(chk "Periodic 2D FFT Poisson matches sin(x)cos(y) (< 5e-3)"
     (< (pde-linf-norm (- u-per f-sin)) 5e-3))

;; 2d. Helmholtz: (nabla^2 + k^2) u = (-2*pi^2 + k^2) sin(pi x) sin(pi y)
(define u-dir-ex (* (sin (* PI Xi)) (sin (* PI Yi))))
(define u-helm (helmholtz-2d (* (+ (* -2.0 PI PI) 9.0) u-dir-ex) 3.0 dxi dxi))
(chk "Helmholtz 2D (nabla^2 + 9) u = f matches exact (< 1e-2)"
     (< (pde-linf-norm (- u-helm u-dir-ex)) 1e-2))

;; 2e. Biharmonic Navier plate: nabla^4 (sin(pi x) sin(pi y)) = 4*pi^4 * u
(define u-bih (biharmonic-2d-dirichlet (* 4.0 PI PI PI PI u-dir-ex) dxi dxi))
(chk "Biharmonic 2D Navier plate matches exact (< 1e-2)"
     (< (pde-linf-norm (- u-bih u-dir-ex)) 1e-2))

;; ==================== 3. Optimal O(N) Geometric Multigrid & Variable-Coeff Elliptic ====================
(define mg-res (multigrid-poisson-2d (* 2.0 PI PI u-dir-ex) dxi 'cycles 15 'tol 1e-11))
(println (format "  Geometric Multigrid (15x15): residual=~a in ~a V-cycles"
                 (dict-ref mg-res 'residual) (dict-ref mg-res 'cycles)))
(chk "Geometric Multigrid converges to < 1e-9 residual in <= 15 V-cycles"
     (< (dict-ref mg-res 'residual) 1e-9))
(chk "Geometric Multigrid solution matches exact sin(pi x)sin(pi y) (< 5e-3)"
     (< (pde-linf-norm (- (dict-ref mg-res 'u) u-dir-ex)) 5e-3))

;; Variable-coefficient elliptic: -div((1 + x) grad u) + 2*u = f
;; Exact u = sin(pi x) sin(pi y):
;;   -div((1+x) grad u) = -(1+x)(-2 pi^2 u) - pi cos(pi x) sin(pi y)
(define a-het (+ 1.0 Xi))
(define f-het (+ (* a-het (* 2.0 PI PI u-dir-ex))
                 (- (* PI (* (cos (* PI Xi)) (sin (* PI Yi)))))
                 (* 2.0 u-dir-ex)))
(define vc-res (solve-var-elliptic-2d a-het 2.0 f-het dxi dxi 'tol 1e-10))
(chk "Variable-coefficient elliptic PCG matches heterogeneous analytical u (< 1e-2)"
     (< (pde-linf-norm (- (dict-ref vc-res 'u) u-dir-ex)) 1e-2))

;; ==================== 4. Peaceman-Rachford 2D ADI Heat ====================
;; u(x,y,t) = exp(-2*pi^2*alpha*t) * sin(pi x) * sin(pi y), alpha=0.1, t=0.5 (dt=0.025 >> explicit CFL!)
(define u-adi (heat-2d-adi u-dir-ex 0.1 dxi dxi 0.025 20))
(define u-adi-ex (* (exp (* -2.0 PI PI 0.1 0.5)) u-dir-ex))
(chk "Peaceman-Rachford 2D ADI Heat stable & accurate past explicit CFL (< 3e-3)"
     (< (pde-linf-norm (- u-adi u-adi-ex)) 3e-3))

;; ==================== 5. MUSCL-TVD Burgers & HLL 1D Compressible Euler (Sod Shock Tube) ====================
(define bx (tensor-linspace 0 1 101 'dtype 'float64))
(define bu0 (sin (* 2.0 PI (bx [0:100]))))
(define bu1 (fvm-burgers-1d bu0 0.01 0.002 100 'limiter 'vanleer))
(chk "MUSCL-TVD Burgers conserves total mass & stays TVD-bounded (<= 1.0)"
     (and (< (abs ((tensor-mean bu1) 'item)) 1e-12)
          (<= (pde-linf-norm bu1) 1.0001)))

;; Classic Sod Shock Tube: x < 0.5 -> (rho=1, u=0, p=1), x >= 0.5 -> (rho=0.125, u=0, p=0.1), t=0.2
(define nsod 100)
(define sod-x (tensor-linspace 0.005 0.995 nsod 'dtype 'float64))
(define sod-rho0 (tensor-where (< sod-x 0.5) (tensor-ones '(100) 'dtype 'float64) (tensor-full '(100) 0.125 'dtype 'float64)))
(define sod-u0   (tensor-zeros '(100) 'dtype 'float64))
(define sod-p0   (tensor-where (< sod-x 0.5) (tensor-ones '(100) 'dtype 'float64) (tensor-full '(100) 0.1 'dtype 'float64)))
(define sod (fvm-euler-1d sod-rho0 sod-u0 sod-p0 0.01 0.2 'gamma 1.4 'cfl 0.4))
(define sod-rho (dict-ref sod 'rho))
(define sod-p   (dict-ref sod 'p))
(define sod-u   (dict-ref sod 'u))
;; Exact Sod star-region at t=0.2, x~0.60: p* = 0.30313, u* = 0.92745, shock front near x=0.85
(println (format "  Sod Shock Tube (HLL, ~a steps): p*(x=0.60)=~a (exact 0.303), u*(x=0.60)=~a (exact 0.927)"
                 (dict-ref sod 'steps) ((sod-p [60]) 'item) ((sod-u [60]) 'item)))
(chk "Sod Shock Tube HLL solver matches exact star pressure p* ~ 0.303"
     (approx= ((sod-p [60]) 'item) 0.30313 0.03))
(chk "Sod Shock Tube HLL solver matches exact star velocity u* ~ 0.927"
     (approx= ((sod-u [60]) 'item) 0.92745 0.06))
(chk "Sod Shock Tube preserves strict positivity of density & pressure"
     (and (> ((sod-rho 'min) 'item) 0.0) (> ((sod-p 'min) 'item) 0.0)))

;; ==================== 6. Gray-Scott & Cahn-Hilliard ====================
(define ch-init (* 0.1 (tensor-randn '(16 16) 'dtype 'float64)))
(define ch-mass0 ((tensor-mean ch-init) 'item))
(define ch-final (cahn-hilliard-2d ch-init 0.5 0.5 25))
(chk "Cahn-Hilliard FFT Eyre splitting conserves mass to machine precision (< 1e-13)"
     (approx= ((tensor-mean ch-final) 'item) ch-mass0 1e-13))
(chk "Cahn-Hilliard phase-separates (amplitude grows cleanly without blowup)"
     (and (> (pde-linf-norm ch-final) (pde-linf-norm ch-init))
          (< (pde-linf-norm ch-final) 1.5)))

;; ==================== 7. 2D Navier-Stokes (Taylor-Green Vortex & Lid-Driven Cavity) ====================
;; Exact 2D Taylor-Green vortex on [0, 2*pi]^2:
;;   omega(x, y, t) = 2 * cos(x) * cos(y) * exp(-2 * nu * t)
(define tg-om0 (* 2.0 (* (cos Xp) (cos Yp))))
(define tg-res (navier-stokes-2d-vorticity tg-om0 0.05 (* 2.0 PI) (* 2.0 PI) 0.02 25))
(define tg-ex  (* (exp (* -2.0 0.05 0.5)) tg-om0))
(chk "2D Pseudo-Spectral Navier-Stokes matches exact Taylor-Green vortex decay (< 1e-6)"
     (< (pde-linf-norm (- (dict-ref tg-res 'omega) tg-ex)) 1e-6))

(define cav (navier-stokes-2d-projection 16 16 1.0 1.0 0.05 0.005 30))
(chk "Chorin Projection Lid-Driven Cavity stays finite & produces circulation"
     (and (> (pde-linf-norm (dict-ref cav 'u)) 0.1)
          (< (pde-linf-norm (dict-ref cav 'u)) 2.0)))

;; ==================== 8. Unitary Split-Step Fourier Quantum Schrodinger ====================
(define qn 128) (define qL 20.0) (define qdx (/ qL qn))
(define qx (tensor-linspace (- (* 0.5 qL)) (- (* 0.5 qL) qdx) qn 'dtype 'float64))
;; Harmonic oscillator V(x) = 0.5*x^2, displaced Gaussian wavepacket psi0(x) = pi^(-1/4) exp(-0.5*(x-1)^2)
(define qV (* 0.5 (* qx qx)))
(define qpsi0 (* (expt PI -0.25) (exp (* -0.5 (* (- qx 1.0) (- qx 1.0))))))
(define qres (schrodinger-1d-splitstep qpsi0 qV qL 0.05 40))
(chk "Split-Step Schrodinger conserves total probability ||psi||^2 = 1.0 (< 1e-12)"
     (approx= (dict-ref qres 'norm) 1.0 1e-12))
;; Ehrenfest theorem: <x>(t) = cos(t) at t = 40*0.05 = 2.0!
(define qx-mean (* qdx ((tensor-sum (* qx (dict-ref qres 'prob))) 'item)))
(chk "Schrodinger harmonic oscillator obeys Ehrenfest theorem <x>(2.0) = cos(2.0) (< 1e-3)"
     (approx= qx-mean (cos 2.0) 1e-3))

;; ==================== 9. 1D & 2D Unstructured Triangular P1 FEM + Disk Eigenmodes ====================
;; 9a. 1D FEM: -u'' = pi^2 sin(pi x), u(0)=0, u(1)=0 -> u(x) = sin(pi x)
(define fem1 (fem-1d-solve (tensor-linspace 0 1 25 'dtype 'float64)
                           1.0 0.0 (lambda (x) (* PI PI (sin (* PI x))))
                           '(dirichlet 0.0) '(dirichlet 0.0)))
(chk "1D P1 FEM matches exact sin(pi x) (< 2e-3)"
     (< (pde-linf-norm (- (dict-ref fem1 'u) (sin (* PI (dict-ref fem1 'x))))) 2e-3))

;; 9b. 2D Triangular P1 FEM on unit square: -nabla^2 u = 2*pi^2 sin(pi x) sin(pi y)
(define m-rect (fem-2d-mesh-rect 0.0 1.0 11 0.0 1.0 11))
(define f2r (fem-2d-poisson m-rect 1.0 0.0 (lambda (x y) (* 2.0 PI PI (sin (* PI x)) (sin (* PI y))))))
(define f2r-ex (tensor (map (lambda (p) (* (sin (* PI (car p))) (sin (* PI (cadr p))))) (dict-ref m-rect 'nodes)) 'dtype 'float64))
(chk "2D Triangular P1 FEM Poisson matches sin(pi x)sin(pi y) (< 0.02)"
     (< (pde-linf-norm (- (dict-ref f2r 'u) f2r-ex)) 0.02))

;; 9c. 2D Circular Disk Drumhead Eigenmodes: fundamental eigenvalue = j_{0,1}^2 = (2.40482556)^2 = 5.783186!
(define m-disk (fem-2d-mesh-disk 1.0 6))
(define eig-d  (fem-2d-eigenmodes m-disk 3))
(define lam1   (((dict-ref eig-d 'evals) [0]) 'item))
(println (format "  2D Disk FEM fundamental eigenvalue: lambda_1 = ~a (exact j_0,1^2 = 5.7832)" lam1))
(chk "2D Disk Delaunay P1 FEM fundamental drumhead eigenvalue matches j_{0,1}^2 = 5.783 (< 0.35)"
     (approx= lam1 5.783186 0.35))

;; ==================== 10. PINN (Exact 2nd-Order Autograd) & Inverse PDE ====================
;; 10a. PINN solving 1D Poisson -u''(x) = pi^2 sin(pi x) on [0, 1], u(0)=u(1)=0!
(define pinn (PINN 1 20 1 2))
(define x-col (tensor-requires-grad! ((tensor-linspace 0.05 0.95 25 'dtype 'float32) 'unsqueeze 1) #t))
(define x-b0  (tensor '((0.0)) 'dtype 'float32))
(define x-b1  (tensor '((1.0)) 'dtype 'float32))
(define f-rhs (no-grad (* PI PI (sin (* PI x-col)))))
(define pinn-res
  (pinn 'train-pinn!
        (lambda (net)
          (let* ((u   (net x-col))
                 (uxx (pinn-deriv2 u x-col))
                 (res (+ uxx f-rhs))
                 (l-pde (tensor-mean (* res res)))
                 (l-bc  (+ (tensor-mean (* (net x-b0) (net x-b0)))
                           (tensor-mean (* (net x-b1) (net x-b1))))))
            (+ l-pde (* 20.0 l-bc))))
        'adam-steps 250 'lr 0.02))
(define x-test ((tensor-linspace 0.0 1.0 21 'dtype 'float32) 'unsqueeze 1))
(define pinn-err (pde-linf-norm (- (no-grad (pinn x-test)) (sin (* PI x-test)))))
(println (format "  PINN 1D Poisson: loss ~a -> ~a | max |u_pinn - sin(pi x)| = ~a"
                 (dict-ref pinn-res 'loss-init) (dict-ref pinn-res 'loss-final) pinn-err))
(chk "PINN (exact 2nd-order autograd) learns -u''=pi^2 sin(pi x) to < 0.05" (< pinn-err 0.05))

;; 10b. Differentiable Inverse PDE: recover unknown thermal diffusivity alpha_true = 0.25!
(define inv-x (tensor-linspace 0.05 0.95 19 'dtype 'float32))
(define inv-dx 0.05)
(define inv-u0 (sin (* PI inv-x)))
(define (fwd-heat alpha-t)
  ;; Explicit differentiable heat stepper (5 steps, dt=0.002 -> CFL = alpha*dt/dx^2 <= 0.25)
  (let loop ((k 0) (u inv-u0))
    (if (>= k 8) u (loop (+ k 1) (+ u (* (* 0.002 alpha-t) (laplacian-1d u inv-dx 'bc 'dirichlet)))))))
(define target-u (no-grad (fwd-heat (tensor 0.25 'dtype 'float32))))
(define inv-res (inverse-pde-fit fwd-heat target-u (tensor 0.05 'dtype 'float32) 'steps 80 'lr 0.02))
(define alpha-hat ((dict-ref inv-res 'params) 'item))
(println (format "  Differentiable Inverse Heat PDE: recovered alpha = ~a (true 0.25)" alpha-hat))
(chk "Differentiable Inverse PDE recovers true diffusivity alpha=0.25 (< 1e-2)"
     (approx= alpha-hat 0.25 1e-2))

(println (format "test_pde.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_pde.scm failed"))
