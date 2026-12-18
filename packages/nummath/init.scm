;; ============================================================================
;; packages/nummath/init.scm — Applied Mathematics & Numerical Methods Suite
;; ============================================================================
;;
;; Load globally:       (import "nummath")
;; Load namespaced:     (import "nummath" as 'nm)
;; Load one submodule:  (import "nummath.ode" as 'ode)
;;
;; Included submodules:
;;   1. special.scm     — Gamma/Beta/Incomplete Gamma & Beta, erf/erfinv, Lambert W,
;;                        Bessel J/Y/I/K & spherical j_n, Airy Ai/Bi, Elliptic K/E,
;;                        Riemann Zeta, Orthogonal Polynomials & Spherical Harmonics
;;   2. quad.scm        — Adaptive Gauss-Kronrod (G7/K15), Gauss-Legendre/Laguerre/
;;                        Hermite/Chebyshev, Romberg, Tanh-Sinh, trapz/simpson/cumtrapz,
;;                        dblquad, Quasi-Monte Carlo (Halton)
;;   3. roots.scm       — Bisect, Secant, Brent (brentq), Newton/Halley, fsolve,
;;                        Broyden, Anderson acceleration, Levenberg-Marquardt / curve-fit,
;;                        polynomial eval/fit/Aberth-Ehrlich all-roots (real & complex)
;;   4. ode.scm         — Euler, RK4, Adaptive Dormand-Prince RK45 (with events!),
;;                        Velocity Verlet (symplectic), Stiff implicit BDF2,
;;                        Differentiable odeint-rk4 & O(1)-memory Adjoint Neural ODE,
;;                        BVP shooting, Ito SDE Euler-Maruyama & Milstein
;;   5. interp.scm      — Linear, Barycentric Lagrange, CubicSpline (natural/clamped),
;;                        Monotone PCHIP, B-Splines, Bezier, N-D RBFInterpolator,
;;                        Chebfun-style ChebApprox, Savitzky-Golay, Padé approximants
;;   6. linalg_ext.scm  — mat-expm (Padé [13/13]), mat-sqrtm, mat-logm, mat-pow,
;;                        Sylvester/Lyapunov/CARE/DARE, LU/Polar/Gen-Eigh,
;;                        Matrix-free CG/PCG/GMRES/BiCGSTAB/Power/Lanczos,
;;                        Randomized SVD, SparseCSR
;;   7. transforms.scm  — Orthonormal DCT/IDCT & DST/IDST, Fast Walsh-Hadamard (FWHT),
;;                        Hilbert analytic signal, 1D/2D Wavelets (Haar/db2/db4/db6),
;;                        Continuous Morlet CWT, 2D Radon & Filtered Backprojection CT
;;   8. stats.scm       — Exact Normal/t/Chi2/F/Gamma/Beta/Poisson/Binom PDF/CDF/PPF,
;;                        t-tests, Mann-Whitney U, Chi2 GOF, KS test, ANOVA, Pearson/Spearman,
;;                        KDE, Bootstrap CI, Kalman + RTS Smoother, EKF, UKF, Welch & Lomb-Scargle
;;   9. ot_geom.scm     — Differentiable Sinkhorn OT, 1D & Sliced Wasserstein,
;;                        Exact DTW & differentiable Soft-DTW, exact Hungarian O(N^3) assignment,
;;                        N-D KDTree, 2D Convex Hull, Polygon area/point-in-polygon, Delaunay 2D
;;  10. pde_lp.scm      — Fornberg finite-diff weights, Chebyshev & Fourier spectral diff,
;;                        2D FFT/DST Poisson, Crank-Nicolson Heat, 1D Wave, Method of Lines,
;;                        Two-Phase Simplex LP, Lawson-Hanson NNLS, ADMM QP & Lasso,
;;                        Nelder-Mead, and Differential Evolution
;;  11. optim.scm       — Unconstrained gradient & second-order optimization: Strong-Wolfe
;;                        line search, Polak-Ribiere/Fletcher-Reeves/Hestenes-Stiefel/Dai-Yuan CG,
;;                        BFGS, L-BFGS, Newton-CG, and `minimize`

(define __doc__ "Applied mathematics & numerical methods library for LiTorch (ODEs, quadrature, roots, splines, special functions, matrix functions, iterative linalg, wavelets/DCT, stats/Kalman, Sinkhorn OT, PDEs, LP/QP/ADMM, CG/BFGS/L-BFGS/Newton-CG).")

(load "special.scm")
(load "quad.scm")
(load "roots.scm")
(load "ode.scm")
(load "interp.scm")
(load "linalg_ext.scm")
(load "transforms.scm")
(load "stats.scm")
(load "ot_geom.scm")
(load "pde_lp.scm")
(load "optim.scm")
