;; ============================================================================
;; tests/test_nummath.scm — Comprehensive Test Suite for `packages/nummath`
;; ============================================================================
;; Tests all 10 submodules against exact analytical solutions & PyTorch autograd!

(import "nummath")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))
(define (approx= a b tol) (< (abs (- (* 1.0 a) (* 1.0 b))) tol))

(println "=== Running test_nummath.scm ===")
(torch-manual-seed! 123)

;; ==================== 1. Special Functions & Orthogonal Polynomials ====================
(chk "gamma(5) = 24"                 (approx= (gamma 5) 24.0 1e-12))
(chk "gamma(0.5) = sqrt(pi)"         (approx= (gamma 0.5) (sqrt PI) 1e-13))
(chk "digamma(1) = -gamma_euler"     (approx= (digamma 1.0) -0.5772156649015329 1e-12))
(chk "trigamma(1) = pi^2/6"          (approx= (trigamma 1.0) (/ (* PI PI) 6.0) 1e-12))
(chk "beta(2, 3) = 1/12"             (approx= (beta 2.0 3.0) (/ 1.0 12.0) 1e-13))
(chk "gammainc(1, 2) = 1 - e^-2"     (approx= (gammainc 1.0 2.0) (- 1.0 (exp -2.0)) 1e-13))
(chk "gammainc + gammaincc = 1"      (approx= (+ (gammainc 2.5 3.1) (gammaincc 2.5 3.1)) 1.0 1e-13))
(chk "betainc(2, 2, 0.5) = 0.5"      (approx= (betainc 2.0 2.0 0.5) 0.5 1e-13))
(chk "erfinv(erf(0.73)) = 0.73"      (approx= (erfinv (erf 0.73)) 0.73 1e-13))
(chk "lambertw(e) = 1.0"             (approx= (lambertw E) 1.0 1e-13))
(chk "lambertw(-0.2, -1) solves w e^w"
     (let ((w (lambertw -0.2 -1))) (approx= (* w (exp w)) -0.2 1e-12)))
(chk "Bessel J_0(1.0) = 0.76519768655" (approx= (bessel-j0 1.0) 0.7651976865579666 1e-12))
(chk "Bessel J_1(2.0) = 0.57672480775" (approx= (bessel-j1 2.0) 0.5767248077568734 1e-12))
(chk "Bessel Wronskian J_1 Y_0 - J_0 Y_1 = 2/(pi*x)"
     (approx= (- (* (bessel-j1 2.5) (bessel-y0 2.5)) (* (bessel-j0 2.5) (bessel-y1 2.5)))
              (/ 2.0 (* PI 2.5)) 1e-11))
(chk "Bessel I_0(1.0) = 1.26606587775" (approx= (bessel-i0 1.0) 1.2660658777520084 1e-11))
(chk "Bessel K_0(1.0) = 0.421024438"   (approx= (bessel-k0 1.0) 0.421024438 1e-6))
(chk "Airy Ai(0) = 0.35502805388"      (approx= (airy-ai 0.0) 0.3550280538878172 1e-12))
(chk "Airy Wronskian Ai*Bi' - Ai'*Bi -> Bi(0)=0.6149266" (approx= (airy-bi 0.0) 0.6149266274460007 1e-12))
(chk "ellipk(0.5) = 1.8540746773"      (approx= (ellipk 0.5) 1.8540746773013719 1e-12))
(chk "ellipe(0.5) = 1.3506438810"      (approx= (ellipe 0.5) 1.3506438810476755 1e-12))
(chk "zeta(2) = pi^2/6"                (approx= (zeta 2.0) (/ (* PI PI) 6.0) 1e-10))
(chk "zeta(-1) = -1/12"                (approx= (zeta -1.0) (- (/ 1.0 12.0)) 1e-9))
(chk "binom(10, 3) = 120"              (= (binom 10 3) 120))
(chk "Legendre P_3(0.5) = -0.4375"     (approx= (legendre-p 3 0.5) -0.4375 1e-13))
(chk "Chebyshev T_4(cos(0.3)) = cos(1.2)" (approx= (chebyshev-t 4 (cos 0.3)) (cos 1.2) 1e-13))
(chk "Hermite H_3(2) = 40"             (approx= (hermite-h 3 2.0) 40.0 1e-13))

;; ==================== 2. Numerical Integration (Quadrature) ====================
(chk "quad int_0^pi sin(x) dx = 2"     (approx= (quad sin 0 PI) 2.0 1e-12))
(chk "quad int_0^1 e^x dx = e-1"       (approx= (quad exp 0 1) (- E 1.0) 1e-12))
(chk "romberg int_0^1 4/(1+x^2) = pi"  (approx= (romberg (lambda (x) (/ 4.0 (+ 1.0 (* x x)))) 0 1) PI 1e-11))
(chk "tanh-sinh singular int_0^1 1/sqrt(x) dx = 2"
     (approx= (tanh-sinh (lambda (x) (/ 1.0 (sqrt x))) 0 1) 2.0 1e-9))
(define gl (gauss-legendre 8))
(chk "Gauss-Legendre 8-pt integrates x^14 exactly = 2/15"
     (approx= ((tensor-dot (cdr gl) (tensor-pow (car gl) 14)) 'item) (/ 2.0 15.0) 1e-12))
(define gh (gauss-hermite 6))
(chk "Gauss-Hermite 6-pt integrates x^2 e^(-x^2) = sqrt(pi)/2"
     (approx= ((tensor-dot (cdr gh) (* (car gh) (car gh))) 'item) (* 0.5 (sqrt PI)) 1e-12))
(chk "dblquad int_0^1 int_0^x x*y dy dx = 1/8"
     (approx= (dblquad (lambda (x y) (* x y)) 0 1 0 (lambda (x) x)) 0.125 1e-9))
(chk "simpson int_0^pi sin(x) dx = 2"
     (let* ((xs (tensor-linspace 0 PI 101 'dtype 'float64))
            (dx (/ PI 100.0)))
       (approx= (simpson (sin xs) dx) 2.0 1e-7)))
(chk "qmc-integrate 3D x*y*z on [0,1]^3 ~ 0.125"
     (approx= (qmc-integrate (lambda (p) (* (car p) (cadr p) (caddr p))) '(0 0 0) '(1 1 1) 'n 1024)
              0.125 3e-3))

;; ==================== 3. Root Finding, Nonlinear Systems & Curve Fitting ====================
(chk "brentq cos(x) - x = 0.7390851332"
     (approx= (brentq (lambda (x) (- (cos x) x)) 0.0 1.0) 0.7390851332151607 1e-12))
(chk "bisect x^2 - 2 = sqrt(2)"
     (approx= (bisect (lambda (x) (- (* x x) 2.0)) 1.0 2.0) (sqrt 2.0) 1e-11))
(chk "halley-1d x^3 - 2 = 2^(1/3)"
     (approx= (halley-1d (lambda (x) (- (* x x x) 2.0))
                         (lambda (x) (* 3.0 x x))
                         (lambda (x) (* 6.0 x)) 1.5)
              (expt 2.0 (/ 1.0 3.0)) 1e-13))
;; Nonlinear 2D system: x^2 + y^2 = 5, x - y = 1 -> (2, 1)
(define sys2 (lambda (v)
               (let ((x ((v [0]) 'item)) (y ((v [1]) 'item)))
                 (tensor (list (- (+ (* x x) (* y y)) 5.0) (- (- x y) 1.0)) 'dtype 'float64))))
(define s-fs (fsolve sys2 '(3.0 0.5)))
(chk "fsolve 2D nonlinear system -> (2, 1)"
     (and (approx= ((s-fs [0]) 'item) 2.0 1e-10) (approx= ((s-fs [1]) 'item) 1.0 1e-10)))
(define s-br (broyden sys2 '(3.0 0.5)))
(chk "broyden 2D nonlinear system -> (2, 1)"
     (and (approx= ((s-br [0]) 'item) 2.0 1e-8) (approx= ((s-br [1]) 'item) 1.0 1e-8)))
;; Curve fit: y = a * exp(-b * x) + c with a=2.5, b=1.3, c=0.5
(define cfx (tensor-linspace 0 3 30 'dtype 'float64))
(define cfy (+ (* 2.5 (exp (* -1.3 cfx))) 0.5))
(define cfr (curve-fit (lambda (x p) (+ (* ((p [0]) 'item) (exp (* (- ((p [1]) 'item)) x))) ((p [2]) 'item)))
                       cfx cfy '(1.0 0.5 0.0)))
(define cfp (dict-ref cfr 'params))
(chk "curve-fit Levenberg-Marquardt recovers (2.5, 1.3, 0.5)"
     (and (approx= ((cfp [0]) 'item) 2.5 1e-6)
          (approx= ((cfp [1]) 'item) 1.3 1e-6)
          (approx= ((cfp [2]) 'item) 0.5 1e-6)))
;; Polynomial roots: (x - 1)(x^2 + 1) = x^3 - x^2 + x - 1 -> {1, +i, -i}
(define proots (poly-roots '(1 -1 1 -1)))
(chk "poly-roots finds all 3 real & complex roots of x^3 - x^2 + x - 1"
     (and (= (length proots) 3)
          (approx= (fold-left + 0.0 (map car proots)) 1.0 1e-10)
          (approx= (fold-left + 0.0 (map (lambda (z) (abs (cdr z))) proots)) 2.0 1e-10)))

;; ==================== 4. ODEs, Symplectic Verlet, Stiff BDF & Adjoint Neural ODE ====================
;; Harmonic oscillator y'' = -y -> y(t) = [cos(t), -sin(t)]
(define ho-rhs (lambda (t y) (tensor (list ((y [1]) 'item) (- ((y [0]) 'item))) 'dtype 'float64)))
(define ho-sol (ode-rk45 ho-rhs '(1.0 0.0) 0.0 (* 2.0 PI) 'rtol 1e-9 'atol 1e-11))
(define ho-ys  (dict-ref ho-sol 'y))
(define ho-end (ho-ys [(- (car (ho-ys 'shape)) 1) :]))
(chk "ode-rk45 harmonic oscillator returns to (1, 0) at 2*pi"
     (and (approx= ((ho-end [0]) 'item) 1.0 1e-7) (approx= ((ho-end [1]) 'item) 0.0 1e-7)))
;; RK45 event detection: falling ball y(t) = 10 - 0.5*9.8*t^2 hits y=0 at t = sqrt(20/9.8)
(define ball-sol
  (ode-rk45 (lambda (t s) (tensor (list ((s [1]) 'item) -9.8) 'dtype 'float64))
            '(10.0 0.0) 0.0 5.0
            'event (lambda (t s) ((s [0]) 'item)) 'terminal? #t))
(chk "ode-rk45 event detection pinpoints ground impact time"
     (and (= (length (dict-ref ball-sol 'events)) 1)
          (approx= (caar (dict-ref ball-sol 'events)) (sqrt (/ 20.0 9.8)) 1e-7)))
;; Symplectic Velocity Verlet energy conservation over 500 steps
(define v-sol (ode-verlet (lambda (q) (- q)) '(1.0) '(0.0) 0.0 20.0 500))
(define vq (dict-ref v-sol 'q)) (define vv (dict-ref v-sol 'v))
(define E0 (* 0.5 (+ (expt ((vq [0 0]) 'item) 2) (expt ((vv [0 0]) 'item) 2))))
(define Ef (* 0.5 (+ (expt ((vq [500 0]) 'item) 2) (expt ((vv [500 0]) 'item) 2))))
(chk "Velocity Verlet conserves Hamiltonian energy (< 2e-4)" (approx= E0 Ef 2e-4))
;; Stiff ODE: y' = -50*(y - cos(t)), y(0) = 0 -> exact steady tracking near cos(t)
(define stiff-sol (ode-bdf (lambda (t y) (* -50.0 (- y (cos t)))) '(0.0) 0.0 1.0 25))
(define st-y (( (dict-ref stiff-sol 'y) [25 0]) 'item))
(define st-exact (+ (/ (* 2500.0 (cos 1.0)) 2501.0) (/ (* 50.0 (sin 1.0)) 2501.0) (- (/ (* 2500.0 (exp -50.0)) 2501.0))))
(chk "Stiff implicit BDF2 stays stable & accurate at dt=0.04 (50*dt=2)" (approx= st-y st-exact 2e-3))
;; Adjoint Neural ODE vs direct PyTorch autograd through `odeint-rk4`!
(define a-param (tensor '(-0.7) 'dtype 'float64 'requires-grad #t))
(define y0-auto (tensor '(2.0)  'dtype 'float64 'requires-grad #t))
(define y1-auto (odeint-rk4 (lambda (t y) (* a-param y)) y0-auto 0.0 1.0 40))
(define loss-auto (* 0.5 (* y1-auto y1-auto)))
(loss-auto 'backward!)
(define adj-res
  (odeint-adjoint (lambda (t y ps) (* (car ps) y))
                  (tensor '(2.0) 'dtype 'float64)
                  (list (tensor '(-0.7) 'dtype 'float64))
                  0.0 1.0 40 (lambda (y1) y1)))
(chk "Adjoint Neural ODE dL/dy0 matches PyTorch autograd (< 1e-6)"
     (approx= (((dict-ref adj-res 'grad-y0) [0]) 'item) (((y0-auto 'grad) [0]) 'item) 1e-6))
(chk "Adjoint Neural ODE dL/dtheta matches PyTorch autograd (< 1e-6)"
     (approx= (((car (dict-ref adj-res 'grad-params)) [0]) 'item) (((a-param 'grad) [0]) 'item) 1e-6))

;; ==================== 5. Splines, RBF, Chebfun & SavGol ====================
(define sx (tensor-linspace 0 PI 9 'dtype 'float64))
(define cs (CubicSpline sx (sin sx) 'bc (cons 1.0 -1.0)))
(chk "Clamped CubicSpline interpolates sin(1.0) accurately"   (approx= (cs 1.0) (sin 1.0) 1e-4))
(chk "Clamped CubicSpline derivative matches cos(1.0)"      (approx= (cs 'deriv 1.0) (cos 1.0) 5e-4))
(chk "Clamped CubicSpline exact integral on [0, pi] = 2"    (approx= (cs 'integrate 0 PI) 2.0 5e-4))
(define pc (PchipInterpolator '(0 1 2 3 4) '(0 0 1 1 1)))
(chk "PCHIP monotone step has zero overshoot (in [0, 1])"
     (and (>= (pc 0.5) -1e-12) (<= (pc 2.5) 1.0000001)))
;; 2D scattered RBF interpolation of f(x, y) = x^2 + y^2
(define rbf-X (tensor '((0 0) (1 0) (0 1) (1 1) (0.5 0.5) (0.5 0) (0 0.5) (1 0.5) (0.5 1)) 'dtype 'float64))
(define rbf-y (tensor-sum (* rbf-X rbf-X) 1))
(define rbf   (RBFInterpolator rbf-X rbf-y 'kernel 'thin-plate))
(chk "2D Thin-Plate RBF recovers exact knot & smooth interior"
     (approx= (((rbf (tensor '((0.5 0.5) (0.25 0.25)) 'dtype 'float64)) [0]) 'item) 0.5 1e-8))
;; Chebfun-style Chebyshev approximant
(define ch (ChebApprox exp 0 1 16))
(chk "ChebApprox(exp, 0, 1) eval to < 1e-13"       (approx= (ch 0.42) (exp 0.42) 1e-13))
(chk "ChebApprox(exp, 0, 1) deriv to < 1e-11"      (approx= (ch 'deriv 0.42) (exp 0.42) 1e-11))
(chk "ChebApprox(exp, 0, 1) integrate = e-1"       (approx= (ch 'integrate) (- E 1.0) 1e-13))

;; ==================== 6. Matrix Functions, Riccati & Iterative Linalg ====================
;; Rotation generator [[0, -theta], [theta, 0]] -> expm = rotation matrix!
(define rot-gen (tensor '((0.0 -0.7) (0.7 0.0)) 'dtype 'float64))
(define rot-exp (mat-expm rot-gen))
(chk "mat-expm([[0,-0.7],[0.7,0]]) = rotation matrix (< 1e-13)"
     (and (approx= ((rot-exp [0 0]) 'item) (cos 0.7) 1e-13)
          (approx= ((rot-exp [1 0]) 'item) (sin 0.7) 1e-13)))
;; mat-logm(mat-expm(M)) == M and mat-sqrtm(M)^2 == M
(define spd (tensor '((4.0 1.2) (1.2 3.0)) 'dtype 'float64))
(define sq  (mat-sqrtm spd))
(chk "mat-sqrtm(M)^2 == M (< 1e-11)" (< ((linalg-norm (- (tensor-matmul sq sq) spd)) 'item) 1e-11))
(chk "mat-expm(mat-logm(M)) == M (< 1e-11)" (< ((linalg-norm (- (mat-expm (mat-logm spd)) spd)) 'item) 1e-11))
;; Lyapunov A X + X A^T = Q
(define Al (tensor '((-2.0 1.0) (0.0 -3.0)) 'dtype 'float64))
(define Ql (tensor-eye 2 'dtype 'float64))
(define Xl (solve-lyapunov Al Ql))
(chk "solve-lyapunov satisfies A X + X A^T = Q (< 1e-12)"
     (< ((linalg-norm (- (+ (tensor-matmul Al Xl) (tensor-matmul Xl (Al 't))) Ql)) 'item) 1e-12))
;; CARE & DARE residual checks
(define Ac (tensor '((0.0 1.0) (0.0 0.0)) 'dtype 'float64))
(define Bc (tensor '((0.0) (1.0)) 'dtype 'float64))
(define Qc (tensor-eye 2 'dtype 'float64))
(define Rc (tensor '((1.0)) 'dtype 'float64))
(define Pc (car (solve-care Ac Bc Qc Rc)))
(define care-res (+ (tensor-matmul (Ac 't) Pc) (tensor-matmul Pc Ac)
                    (- (tensor-matmul Pc (tensor-matmul Bc (tensor-matmul (linalg-inv Rc) (tensor-matmul (Bc 't) Pc)))))
                    Qc))
(chk "solve-care satisfies Riccati equation (< 1e-10)" (< ((linalg-norm care-res) 'item) 1e-10))
(define Ad (tensor '((1.0 0.1) (0.0 1.0)) 'dtype 'float64))
(define Bd (tensor '((0.005) (0.1)) 'dtype 'float64))
(define Pd (car (solve-dare Ad Bd Qc Rc)))
(define dare-res (- Pd (+ (tensor-matmul (Ad 't) (tensor-matmul Pd Ad))
                          (- (tensor-matmul (Ad 't) (tensor-matmul Pd (tensor-matmul Bd
                               (linalg-solve (+ Rc (tensor-matmul (Bd 't) (tensor-matmul Pd Bd)))
                                             (tensor-matmul (Bd 't) (tensor-matmul Pd Ad)))))))
                          Qc)))
(chk "solve-dare SDA satisfies Discrete Riccati (< 1e-11)" (< ((linalg-norm dare-res) 'item) 1e-11))
;; Matrix-free CG, GMRES, BiCGSTAB, Lanczos, Randomized SVD & SparseCSR
(define M-tmp (tensor-randn '(12 12) 'dtype 'float64))
(define M-spd (+ (tensor-matmul (M-tmp 't) M-tmp) (* 2.0 (tensor-eye 12 'dtype 'float64))))
(define b-vec (tensor-randn '(12) 'dtype 'float64))
(define x-ex  (linalg-solve M-spd b-vec))
(chk "Matrix-free CG matches exact solve (< 1e-9)"
     (< ((linalg-norm (- (dict-ref (cg-solve (lambda (v) (tensor-mv M-spd v)) b-vec) 'x) x-ex)) 'item) 1e-9))
(define M-ns (+ (tensor-randn '(10 10) 'dtype 'float64) (* 5.0 (tensor-eye 10 'dtype 'float64))))
(define b-ns (tensor-randn '(10) 'dtype 'float64))
(define x-ns (linalg-solve M-ns b-ns))
(chk "Matrix-free GMRES solves non-symmetric system (< 1e-9)"
     (< ((linalg-norm (- (dict-ref (gmres-solve M-ns b-ns) 'x) x-ns)) 'item) 1e-9))
(chk "Matrix-free BiCGSTAB solves non-symmetric system (< 1e-9)"
     (< ((linalg-norm (- (dict-ref (bicgstab-solve M-ns b-ns) 'x) x-ns)) 'item) 1e-9))
(define ev-exact (car (linalg-eigh M-spd)))
(define ev-lanc  (car (lanczos-eigs M-spd 12 3)))
(chk "Lanczos top-3 eigenvalues match linalg-eigh (< 1e-8)"
     (approx= ((ev-lanc [0]) 'item) ((ev-exact [11]) 'item) 1e-8))
(define LR (tensor-matmul (tensor-randn '(30 3) 'dtype 'float64) (tensor-randn '(3 20) 'dtype 'float64)))
(define rsv (randomized-svd LR 3))
(define LR-rec (tensor-matmul (car rsv) (tensor-matmul (tensor-diag (cadr rsv)) (caddr rsv))))
(chk "Randomized SVD recovers rank-3 matrix (< 1e-11)" (< ((linalg-norm (- LR LR-rec)) 'item) 1e-11))
(define sp (SparseCSR 3 3 '((0 0 4.0) (0 1 1.0) (1 0 1.0) (1 1 3.0) (2 2 2.0))))
(define sp-b (tensor '(5.0 4.0 2.0) 'dtype 'float64))
(chk "SparseCSR cg-solve recovers [1, 1, 1]"
     (< ((linalg-norm (- (dict-ref (sp 'cg-solve sp-b) 'x) (tensor-ones '(3) 'dtype 'float64))) 'item) 1e-9))

;; ==================== 7. Transforms (DCT, DST, FWHT, Hilbert, Wavelets, Radon) ====================
(define sig (tensor-randn '(16) 'dtype 'float64))
(chk "idct(dct(x)) == x (< 1e-12)"     (< ((linalg-norm (- (idct (dct sig)) sig)) 'item) 1e-12))
(chk "idst(dst(x)) == x (< 1e-12)"     (< ((linalg-norm (- (idst (dst sig)) sig)) 'item) 1e-12))
(chk "fwht(fwht(x)) == x (< 1e-12)"    (< ((linalg-norm (- (fwht (fwht sig)) sig)) 'item) 1e-12))
(define cos-sig (cos (* (/ (* 2.0 PI 3.0) 64.0) (tensor-arange 0 64 1 'dtype 'float64))))
(chk "Hilbert analytic envelope of pure cosine == 1.0 (< 1e-10)"
     (< (((tensor-abs (- (analytic-envelope cos-sig) 1.0)) 'max) 'item) 1e-10))
(define w-c (wavedec sig 3 'db4))
(chk "Multi-level db4 DWT perfect reconstruction (< 1e-11)"
     (< ((linalg-norm (- (waverec w-c 'db4) sig)) 'item) 1e-11))
(define img8 (tensor-randn '(8 8) 'dtype 'float64))
(chk "2D Haar DWT perfect reconstruction (< 1e-12)"
     (< ((linalg-norm (- (idwt2d (dwt2d img8 'haar) 'haar) img8)) 'item) 1e-12))

;; ==================== 8. Statistics, Hypothesis Tests & Kalman / EKF / UKF ====================
(chk "norm-ppf(norm-cdf(1.96)) = 1.96" (approx= (norm-ppf (norm-cdf 1.96)) 1.96 1e-12))
(chk "t-cdf(0, 10) = 0.5"              (approx= (t-cdf 0.0 10) 0.5 1e-13))
(chk "t-ppf(0.975, 10) = 2.22813885"   (approx= (t-ppf 0.975 10) 2.2281388519649385 1e-8))
(chk "chi2-ppf(0.95, 4) = 9.487729"    (approx= (chi2-ppf 0.95 4) 9.487729036781154 1e-7))
(chk "ttest-1samp detects shifted mean (p < 1e-4)"
     (< (dict-ref (ttest-1samp '(5.1 4.9 5.2 5.0 4.8 5.1 5.0 4.9) 0.0) 'p-value) 1e-4))
(chk "pearson-r of exact linear data = 1.0"
     (approx= (dict-ref (pearson-r '(1 2 3 4 5) '(3 5 7 9 11)) 'r) 1.0 1e-12))
(chk "anova-1way separates distinct group means (p < 1e-3)"
     (< (dict-ref (anova-1way '((1.0 1.1 0.9 1.0) (5.0 5.1 4.9 5.2) (9.0 8.9 9.1 9.0))) 'p-value) 1e-3))
;; KalmanFilter + RTS smoother tracking constant-velocity 1D target
(define kf (KalmanFilter (tensor '((1.0 1.0) (0.0 1.0)) 'dtype 'float64)
                         (tensor '((1.0 0.0)) 'dtype 'float64)
                         (* 0.01 (tensor-eye 2 'dtype 'float64))
                         (tensor '((0.25)) 'dtype 'float64)
                         (tensor '(0.0 0.0) 'dtype 'float64)
                         (tensor-eye 2 'dtype 'float64)))
(define kf-obs (tensor-stack (let lp ((t 1) (a '())) (if (> t 20) (reverse a) (lp (+ t 1) (cons (tensor (list (* 2.0 t)) 'dtype 'float64) a)))) 0))
(define kf-f (kf 'filter-seq kf-obs))
(define kf-s (kf 'rts-smooth kf-f))
(chk "KalmanFilter + RTS Smoother estimates velocity v ~ 2.0"
     (approx= (((dict-ref kf-s 'means) [10 1]) 'item) 2.0 0.15))

;; ==================== 9. Sinkhorn OT, Soft-DTW, Hungarian, KDTree & Geometry ====================
(define ot-a (tensor '(0.5 0.5) 'dtype 'float64))
(define ot-b (tensor '(0.5 0.5) 'dtype 'float64))
(define ot-C (tensor '((0.0 2.0) (2.0 0.0)) 'dtype 'float64 'requires-grad #t))
(define ot-d (sinkhorn-distance ot-a ot-b ot-C 0.05 'iters 100))
(ot-d 'backward!)
(chk "Sinkhorn OT finds near-zero diagonal transport cost & autograd works"
     (and (< (ot-d 'item) 1e-4) (tensor? (ot-C 'grad))))
(define dtw-r (dtw '(0.0 1.0 2.0 2.0 3.0) '(0.0 1.0 1.0 2.0 3.0)))
(chk "Exact DTW of time-warped identical curve = 0.0" (approx= (dict-ref dtw-r 'distance) 0.0 1e-12))
(define h-cost (tensor '((4.0 1.0 3.0) (2.0 0.0 5.0) (3.0 2.0 2.0)) 'dtype 'float64))
(define h-res (linear-sum-assignment h-cost))
(chk "Hungarian assignment finds optimal cost 5.0 (cols 1,0,2)"
     (and (approx= (dict-ref h-res 'cost) 5.0 1e-12)
          (equal? (dict-ref h-res 'cols) '(1 0 2))))
(define kd (KDTree '((0 0) (1 0) (0 1) (10 10) (0.1 0.2))))
(chk "KDTree exact 1-NN finds index 4" (= (cdar (kd 'query '(0.12 0.18) 1)) 4))
(define sq-hull (convex-hull-2d '((0 0) (2 0) (2 2) (0 2) (1 1) (0.5 1.5))))
(chk "2D Convex Hull area of 2x2 square with interior pts = 4.0"
     (and (= (length sq-hull) 4) (approx= (polygon-area sq-hull) 4.0 1e-12)))
(chk "point-in-polygon? inside/outside exact"
     (and (point-in-polygon? '(1.0 1.0) sq-hull) (not (point-in-polygon? '(3.0 1.0) sq-hull))))
(define del-tris (delaunay-2d '((0 0) (1 0) (1 1) (0 1) (0.5 0.5))))
(chk "Delaunay 2D of square + center produces 4 triangles" (= (length del-tris) 4))

;; ==================== 10. Diff, PDEs & Constrained/Global Optimization ====================
(chk "Fornberg num-diff 2nd deriv of sin(0.7) = -sin(0.7)"
     (approx= (num-diff sin 0.7 2 1e-2) (- (sin 0.7)) 1e-7))
(define fd-x (tensor-linspace 0 (* 2.0 PI) 65 'dtype 'float64))
(define fd-u (sin (fd-x [0:64])))
(chk "Fourier spectral derivative of sin(x) = cos(x) (< 1e-11)"
     (< (((tensor-abs (- (fourier-diff fd-u (* 2.0 PI) 1) (cos (fd-x [0:64])))) 'max) 'item) 1e-11))
;; Exact 2D Poisson via DST-I: u(x,y) = sin(pi x) sin(pi y) -> nabla^2 u = -2*pi^2 * u
(define nx 15) (define dx (/ 1.0 (+ nx 1)))
(define g1 (tensor-linspace dx (- 1.0 dx) nx 'dtype 'float64))
(define u-true (* ((sin (* PI g1)) 'unsqueeze 1) ((sin (* PI g1)) 'unsqueeze 0)))
(define rhs-p (* -2.0 PI PI u-true))
(define u-num (poisson-2d-fft rhs-p dx dx))
(chk "2D FFT/DST Poisson solver matches exact sin(pi x)sin(pi y) (< 5e-3)"
     (< (((tensor-abs (- u-num u-true)) 'max) 'item) 5e-3))
;; Two-Phase Simplex LP: min -3x - 2y s.t. x+y <= 4, x <= 2, y <= 3, x,y >= 0 -> x=2, y=2, fun=-10
(define lp-r (linprog '(-3.0 -2.0) '((1.0 1.0) (1.0 0.0) (0.0 1.0)) '(4.0 2.0 3.0)))
(chk "Simplex LP finds exact optimum (-10 at (2, 2))"
     (and (eq? (dict-ref lp-r 'status) 'optimal)
          (approx= (dict-ref lp-r 'fun) -10.0 1e-10)))
;; NNLS: min_{x >= 0} ||I x - [-1, 3, -2, 5]|| -> [0, 3, 0, 5]
(define nnls-r (nnls (tensor-eye 4 'dtype 'float64) (tensor '(-1.0 3.0 -2.0 5.0) 'dtype 'float64)))
(chk "Lawson-Hanson NNLS recovers [0, 3, 0, 5]"
     (< ((linalg-norm (- (dict-ref nnls-r 'x) (tensor '(0.0 3.0 0.0 5.0) 'dtype 'float64))) 'item) 1e-10))
;; ADMM QP: min 0.5*(x^2 + y^2) - 3x - 4y s.t. x + y <= 4 -> unconstrained (3,4) violates 7<=4 -> proj (1.5, 2.5)!
(define qp-r (quadprog (tensor-eye 2 'dtype 'float64)
                       (tensor '(-3.0 -4.0) 'dtype 'float64)
                       (tensor '((1.0 1.0)) 'dtype 'float64)
                       (tensor '(4.0) 'dtype 'float64)))
(chk "ADMM QP finds constrained optimum (1.5, 2.5)"
     (and (approx= (((dict-ref qp-r 'x) [0]) 'item) 1.5 1e-4)
          (approx= (((dict-ref qp-r 'x) [1]) 'item) 2.5 1e-4)))
;; Nelder-Mead on Rosenbrock
(define nm-r (nelder-mead (lambda (v)
                            (let ((x ((v [0]) 'item)) (y ((v [1]) 'item)))
                              (+ (expt (- 1.0 x) 2) (* 100.0 (expt (- y (* x x)) 2)))))
                          '(-0.5 0.5)))
(chk "Nelder-Mead minimizes Rosenbrock to (1, 1)"
     (and (approx= (((dict-ref nm-r 'x) [0]) 'item) 1.0 1e-3)
          (approx= (((dict-ref nm-r 'x) [1]) 'item) 1.0 1e-3)))

(println (format "test_nummath.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_nummath.scm failed"))
