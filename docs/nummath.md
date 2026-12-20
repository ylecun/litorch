# Applied Mathematics & Numerical Methods (`packages/nummath`)

`packages/nummath` is LiTorch's SciPy / GSL / Numerical Recipes / Diffrax-grade library of **applied mathematics and numerical methods**, combining exact float64 numerical algorithms with differentiable PyTorch tensor support across **10 modular submodules**.

```scheme
(import "nummath")              ; load globally
(import "nummath" as 'nm)       ; Python-style isolated namespace (nm.quad, nm.ode-rk45, ...)
```

Run the interactive showcase:
```bash
./litorch examples/applied-math/nummath_demo.scm
```

---

## Submodule Overview

### 1. Special Functions & Orthogonal Polynomials (`special.scm`)
- **Gamma / Beta**: `gamma`, `lgamma`, `digamma`, `trigamma`, `beta`, `betaln`, regularized incomplete gamma `gammainc` ($P(a,x)$) & `gammaincc` ($Q(a,x)$), regularized incomplete beta `betainc` ($I_x(a,b)$).
- **Error & Lambert**: `erf`, `erfc`, `erfinv`, `erfcinv`, `lambertw` (principal branch $k=0$ and branch $k=-1$).
- **Bessel & Airy**: `bessel-j0`, `bessel-j1`, `bessel-jn`, `bessel-y0`, `bessel-y1`, `bessel-yn`, `bessel-i0`, `bessel-i1`, `bessel-k0`, `bessel-k1`, `spherical-jn`, `airy-ai`, `airy-bi`.
- **Elliptic, Zeta & Combinatorics**: `ellipk`, `ellipe` (Gauss AGM), `zeta` (Euler-Knopp acceleration + reflection), `sinc`, `factorial`, `binom`, `perm`.
- **Orthogonal Polynomials**: `legendre-p`, `assoc-legendre`, `spherical-harmonic-real`, `chebyshev-t`, `chebyshev-u`, `hermite-h`, `laguerre-l`, `jacobi-p`.

### 2. Numerical Integration / Quadrature (`quad.scm`)
- **Adaptive**: `quad` (Gauss-Kronrod G7/K15 with error estimate), `dblquad` (2D adaptive), `romberg` (Richardson extrapolation), `tanh-sinh` (double-exponential quadrature for endpoint singularities like $1/\sqrt{x}$ or $\ln x$).
- **Gaussian Rules** (Golub-Welsch via `linalg-eigh`): `gauss-legendre`, `gauss-laguerre`, `gauss-hermite`, `gauss-chebyshev`.
- **Tabulated & QMC**: `trapz`, `simpson`, `cumtrapz` (differentiable), `qmc-halton`, `qmc-integrate`.

### 3. Root Finding, Nonlinear Systems & Curve Fitting (`roots.scm`)
- **1D**: `bisect`, `secant`, `brentq` (Brent's superlinear bracketed solver), `newton-1d`, `halley-1d`.
- **Multi-D & Fixed-Point**: `fsolve` (damped Newton + line search), `broyden` (quasi-Newton), `anderson-accel` (Anderson fixed-point acceleration).
- **Nonlinear Least Squares**: `levenberg-marquardt`, `curve-fit` (returns `'params`, `'cov`, `'std-err`, `'rmse`).
- **Polynomials**: `poly-eval`, `poly-deriv`, `poly-fit`, `poly-roots` (Aberth-Ehrlich simultaneous solver returning all real & complex `(re . im)` roots).

### 4. ODEs, Stiff BDF, Symplectic, SDEs & Neural ODEs (`ode.scm`)
- **Explicit**: `ode-euler`, `ode-rk4`, `ode-rk45` (Dormand-Prince 5(4) with adaptive error control & cubic-Hermite/Brent zero-crossing `'event` detection!), `ode-rk23`.
- **Symplectic**: `ode-verlet` (Velocity Verlet), `ode-leapfrog` (conserves Hamiltonian energy!).
- **Stiff / Implicit**: `ode-bdf` (BDF1/BDF2 with Newton-Raphson implicit solves).
- **Differentiable Neural ODEs**: `odeint-rk4` (autograd through solver) and `odeint-adjoint` ($O(1)$-memory continuous-time reverse adjoint sensitivity method!).
- **BVPs & SDEs**: `bvp-shoot`, `sde-euler-maruyama`, `sde-milstein`.

### 5. Splines, Scattered Interpolation & Function Approximation (`interp.scm`)
- `interp-linear`, `interp-barycentric` (Barycentric Lagrange).
- `CubicSpline` (natural & clamped BCs: `eval`, `deriv`, `integrate`), `PchipInterpolator` (monotone cubic Hermite — zero overshoot!).
- `bspline-basis`, `bspline-eval` (Cox-de Boor), `bezier-eval` (de Casteljau).
- `RBFInterpolator` (N-D scattered data: `'thin-plate`, `'multiquadric`, `'gaussian`, `'cubic`).
- `ChebApprox` (Chebfun-style Chebyshev interpolant: `eval`, `deriv`, `integrate`), `savgol-coeffs` / `savgol-filter`, `pade-approx`.

### 6. Advanced & Matrix-Free Linear Algebra (`linalg_ext.scm`)
- **Matrix Functions**: `mat-expm` (Higham Padé [13/13] scaling & squaring), `mat-sqrtm` (Denman-Beavers), `mat-logm`, `mat-pow`.
- **Control Matrix Equations**: `solve-sylvester` ($AX+XB=C$), `solve-lyapunov` ($AX+XA^T=Q$), `solve-care` (Continuous Algebraic Riccati), `solve-dare` (Discrete Algebraic Riccati via Structure-Preserving Doubling).
- **Decompositions**: `linalg-lu` ($PA=LU$), `linalg-polar` ($A=UP$), `linalg-gen-eigh` ($Av=\lambda Bv$).
- **Matrix-Free Iterative Solvers** (accept a tensor OR a closure `(lambda (v) ...)`): `cg-solve` (CG / Preconditioned CG), `gmres-solve`, `bicgstab-solve`, `power-iteration`, `lanczos-eigs`, `randomized-svd` (Halko-Martinsson-Tropp), and `SparseCSR`.

### 7. Spectral, Wavelet & Integral Transforms (`transforms.scm`)
- **Orthogonal**: `dct` / `idct` (orthonormal Type-II/III via FFT, differentiable), `dst` / `idst` (orthonormal Type-I, self-inverse), `fwht` (Fast Walsh-Hadamard $O(N \log N)$).
- **Analytic & Wavelets**: `hilbert`, `analytic-envelope`, 1D & 2D DWT (`dwt1d`, `idwt1d`, `wavedec`, `waverec`, `dwt2d`, `idwt2d` with `'haar`, `'db2`, `'db4`, `'db6`), continuous Morlet `cwt-morlet`.
- **Tomography**: `radon` (sinogram) & `iradon` (Filtered Backprojection CT reconstruction).

### 8. Statistics, Hypothesis Testing, KDE & State-Space Filters (`stats.scm`)
- **Distributions**: `norm-pdf/cdf/ppf`, `t-pdf/cdf/ppf`, `chi2-pdf/cdf/ppf`, `f-cdf`, `gamma-pdf/cdf`, `beta-pdf/cdf`, `poisson-pmf/cdf`, `binom-pmf/cdf`.
- **Hypothesis Tests & Correlation**: `ttest-1samp`, `ttest-ind` (Student & Welch), `mann-whitney-u`, `chi2-gof`, `ks-1samp`, `anova-1way`, `pearson-r`, `spearman-r`, `quantile`.
- **Nonparametric**: `kde-1d` (Silverman bandwidth), `bootstrap-ci`.
- **State-Space & Spectral**: `KalmanFilter` (`predict!`, `update!`, `filter-seq`, `rts-smooth`), `ExtendedKalmanFilter` (EKF), `UnscentedKalmanFilter` (UKF), `welch-psd`, `lomb-scargle`.

### 9. Optimal Transport, Distances & Computational Geometry (`ot_geom.scm`)
- **Differentiable OT**: `sinkhorn` (log-domain stabilized Sinkhorn-Knopp), `sinkhorn-distance`, `wasserstein-1d`, `sliced-wasserstein`.
- **DP & Assignment**: `dtw` (exact + path), `soft-dtw` (differentiable!), `linear-sum-assignment` (exact $O(N^3)$ Hungarian algorithm).
- **Spatial & 2D Geometry**: `KDTree` (exact $k$-NN & radius search), `convex-hull-2d` (Andrew's monotone chain), `polygon-area`, `point-in-polygon?`, `delaunay-2d` (Bowyer-Watson).

### 10. Numerical Differentiation, PDEs & Constrained/Global Optimization (`pde_lp.scm`)
- **Differentiation**: `finite-diff-weights` (Fornberg arbitrary order & grid), `num-diff`, `cheb-diff-matrix`, `fourier-diff`.
- **PDEs**: `poisson-2d-fft` (exact $O(N \log N)$ 2D DST-I Dirichlet Poisson), `heat-1d-cn` (Crank-Nicolson), `wave-1d`, `pde-mol` (Method of Lines).
- **Constrained / Convex / Derivative-Free / Global**: `linprog` (Two-Phase Revised Simplex), `nnls` (Lawson-Hanson), `quadprog` (ADMM QP), `admm-lasso`, `nelder-mead`, `differential-evolution`.

### 11. Unconstrained Gradient & Second-Order Optimization (`optim.scm`)
*(Full reference: [`docs/optim.md`](optim.md); load standalone via `(import "nummath.optim")`)*
- **Conjugate Gradient**: `PolakRibiereCG` (`'cg-pr+`/`'cg-pr`), `FletcherReevesCG` (`'cg-fr`), `HestenesStiefelCG` (`'cg-hs`), `DaiYuanCG` (`'cg-dy`), `HagerZhangCG` (`'cg-hz`), `NonlinearCG`, `linear-cg`.
- **Quasi-Newton & Hessian-Free**: `BFGS`, `LBFGS` (Two-Loop Recursion), `NewtonCG` (Pearlmutter Hessian-vector products via double-backprop).
- **First-Order, Line Search & Functional API**: `GradientDescent`, `BarzilaiBorwein`, `NelderMead`, `line-search-strong-wolfe`, `line-search-armijo`, and `(minimize f x0 ...)`.

---

## Automated Tests

```bash
./litorch tests/test_nummath.scm
```
