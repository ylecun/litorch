;; ============================================================================
;; examples/applied-math/pde_demo.scm — Multi-Paradigm PDE Solving Showcase
;; ============================================================================
;; Run: ./litorch examples/applied-math/pde_demo.scm

(import "pde")
(torch-manual-seed! 42)

(println "========================================================================")
(println "  LiTorch Multi-Paradigm PDE Solving Suite (`packages/pde`)")
(println "========================================================================\n")

;; 1. Optimal O(N) Geometric Multigrid vs Spectral Poisson
(println "--- [1] Geometric Multigrid V-Cycle & Spectral Poisson ---")
(define g (grid-2d 0 1 31 0 1 31 'interior? #t))
(define X (dict-ref g 'X)) (define Y (dict-ref g 'Y)) (define h (dict-ref g 'dx))
(define u-ex (* (sin (* PI X)) (sin (* PI Y))))
(define mg (multigrid-poisson-2d (* 2.0 PI PI u-ex) h 'cycles 12 'tol 1e-11))
(println (format "  Multigrid (31x31): ~a V-cycles, residual = ~a, max err = ~a"
                 (dict-ref mg 'cycles) (dict-ref mg 'residual)
                 (pde-linf-norm (- (dict-ref mg 'u) u-ex))))

;; 2. Sod Shock Tube (1D Compressible Euler, HLL Riemann Solver)
(println "\n--- [2] 1D Compressible Euler Sod Shock Tube (HLL + MUSCL-TVD) ---")
(define sx (tensor-linspace 0.005 0.995 100 'dtype 'float64))
(define r0 (tensor-where (< sx 0.5) (tensor-ones '(100) 'dtype 'float64) (tensor-full '(100) 0.125 'dtype 'float64)))
(define u0 (tensor-zeros '(100) 'dtype 'float64))
(define p0 (tensor-where (< sx 0.5) (tensor-ones '(100) 'dtype 'float64) (tensor-full '(100) 0.1 'dtype 'float64)))
(define sod (fvm-euler-1d r0 u0 p0 0.01 0.2))
(println (format "  Sod t=0.2 (~a CFL steps): p*(x=0.60) = ~a (exact 0.3031), u*(x=0.60) = ~a (exact 0.9275)"
                 (dict-ref sod 'steps)
                 (((dict-ref sod 'p) [60]) 'item)
                 (((dict-ref sod 'u) [60]) 'item)))

;; 3. 2D Pseudo-Spectral Incompressible Navier-Stokes (Taylor-Green Vortex)
(println "\n--- [3] 2D Pseudo-Spectral Navier-Stokes (Taylor-Green Vortex) ---")
(define x32 ((tensor-linspace 0 (* 2.0 PI) 33 'dtype 'float64) [0:32]))
(define mgp (meshgrid-2d x32 x32))
(define om0 (* 2.0 (* (cos (car mgp)) (cos (cdr mgp)))))
(define ns  (navier-stokes-2d-vorticity om0 0.05 (* 2.0 PI) (* 2.0 PI) 0.02 25))
(define tg-ex (* (exp (* -2.0 0.05 0.5)) om0))
(println (format "  Taylor-Green vortex at t=0.5 (nu=0.05): max error = ~a"
                 (pde-linf-norm (- (dict-ref ns 'omega) tg-ex))))

;; 4. 2D Unstructured Delaunay Disk FEM Drumhead Eigenmodes
(println "\n--- [4] 2D Delaunay Triangular P1 FEM Circular Drumhead Eigenmodes ---")
(define disk (fem-2d-mesh-disk 1.0 7))
(define eigs (fem-2d-eigenmodes disk 4))
(println (format "  Mesh: ~a nodes, ~a triangles | Lowest 4 eigenvalues: ~a (exact j_0,1^2 = 5.783)"
                 (length (dict-ref disk 'nodes))
                 (length (dict-ref disk 'triangles))
                 ((dict-ref eigs 'evals) '->list)))

;; 5. Unitary Split-Step Fourier Quantum Harmonic Oscillator
(println "\n--- [5] Split-Step Fourier Quantum Schrodinger Equation ---")
(define qx (tensor-linspace -10.0 (- 10.0 (/ 20.0 128.0)) 128 'dtype 'float64))
(define qpsi0 (* (expt PI -0.25) (exp (* -0.5 (* (- qx 1.5) (- qx 1.5))))))
(define qres (schrodinger-1d-splitstep qpsi0 (* 0.5 (* qx qx)) 20.0 0.05 30))
(println (format "  Quantum norm = ~a (exact 1.0), <x>(1.5) = ~a (Ehrenfest 1.5*cos(1.5) = ~a)"
                 (dict-ref qres 'norm)
                 (* (/ 20.0 128.0) ((tensor-sum (* qx (dict-ref qres 'prob))) 'item))
                 (* 1.5 (cos 1.5))))

(println "\nDemo complete!")
