;; ============================================================================
;; examples/applied-math/nummath_demo.scm — Applied Math & Numerical Methods Demo
;; ============================================================================
;; Run: ./litorch examples/applied-math/nummath_demo.scm

(import "nummath")
(torch-manual-seed! 42)

(println "========================================================================")
(println "  LiTorch Applied Mathematics & Numerical Methods (`packages/nummath`)")
(println "========================================================================\n")

;; 1. Special Functions & Singular Tanh-Sinh Quadrature
(println "--- [1] Special Functions & Quadrature ---")
(println (format "  zeta(2) = ~a (pi^2/6 = ~a)" (zeta 2.0) (/ (* PI PI) 6.0)))
(println (format "  Lambert W(e) = ~a | Elliptic K(0.5) = ~a | Bessel J_0(1) = ~a"
                 (lambertw E) (ellipk 0.5) (bessel-j0 1.0)))
(println (format "  Singular int_0^1 1/sqrt(x) dx (Tanh-Sinh) = ~a (exact: 2.0)"
                 (tanh-sinh (lambda (x) (/ 1.0 (sqrt x))) 0 1)))

;; 2. Adaptive RK45 with Zero-Crossing Event Detection & Adjoint Neural ODE
(println "\n--- [2] Adaptive RK45 (Event Detection) & Adjoint Neural ODE ---")
(define drop (ode-rk45 (lambda (t s) (tensor (list ((s [1]) 'item) -9.81) 'dtype 'float64))
                       '(20.0 0.0) 0.0 10.0
                       'event (lambda (t s) ((s [0]) 'item)) 'terminal? #t))
(println (format "  Free-fall from 20m: impact at t = ~a s (exact sqrt(40/9.81) = ~a s)"
                 (caar (dict-ref drop 'events)) (sqrt (/ 40.0 9.81))))

;; 3. Matrix Functions & Control Riccati (CARE/DARE)
(println "\n--- [3] Matrix Exponential & Riccati Equations ---")
(define R (mat-expm (tensor '((0.0 -1.0) (1.0 0.0)) 'dtype 'float64)))
(println (format "  expm([[0,-1],[1,0]])[0,0] = ~a (cos(1) = ~a)" ((R [0 0]) 'item) (cos 1.0)))
(define lqr (solve-care (tensor '((0.0 1.0) (0.0 0.0)) 'dtype 'float64)
                        (tensor '((0.0) (1.0)) 'dtype 'float64)
                        (tensor-eye 2 'dtype 'float64)
                        (tensor '((1.0)) 'dtype 'float64)))
(println (format "  Double-integrator LQR optimal gain K = ~a" ((cdr lqr) '->list)))

;; 4. Exact 2D FFT/DST Poisson PDE & Differentiable Sinkhorn Optimal Transport
(println "\n--- [4] 2D Spectral Poisson PDE & Differentiable Sinkhorn OT ---")
(define nx 31) (define dx (/ 1.0 (+ nx 1)))
(define g (tensor-linspace dx (- 1.0 dx) nx 'dtype 'float64))
(define u-ex (* ((sin (* PI g)) 'unsqueeze 1) ((sin (* PI g)) 'unsqueeze 0)))
(define u-sol (poisson-2d-fft (* -2.0 PI PI u-ex) dx dx))
(println (format "  2D DST-I Poisson (31x31) max error = ~a"
                 (((tensor-abs (- u-sol u-ex)) 'max) 'item)))
(define ot-d (sinkhorn-distance (tensor '(0.5 0.5) 'dtype 'float64)
                                (tensor '(0.5 0.5) 'dtype 'float64)
                                (tensor '((0.0 3.0) (3.0 0.0)) 'dtype 'float64)
                                0.05))
(println (format "  Sinkhorn OT distance = ~a" (ot-d 'item)))

;; 5. Simplex Linear Programming & Hungarian Assignment
(println "\n--- [5] Simplex LP & Hungarian Assignment ---")
(define lp (linprog '(-3.0 -2.0) '((1.0 1.0) (1.0 0.0) (0.0 1.0)) '(4.0 2.0 3.0)))
(println (format "  Simplex LP optimum: fun = ~a at x = ~a" (dict-ref lp 'fun) ((dict-ref lp 'x) '->list)))
(define ha (linear-sum-assignment (tensor '((4.0 1.0 3.0) (2.0 0.0 5.0) (3.0 2.0 2.0)) 'dtype 'float64)))
(println (format "  Hungarian assignment: cols = ~a, min cost = ~a" (dict-ref ha 'cols) (dict-ref ha 'cost)))

(println "\nDemo complete!")
