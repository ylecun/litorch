# Multi-Paradigm PDE Solving Suite (`packages/pde`)

`packages/pde` is a comprehensive Partial Differential Equation solving package for LiTorch spanning **all major numerical and neural PDE paradigms** — Spectral/FFT methods, Geometric Multigrid, Finite Differences & ADI, Shock-Capturing Finite Volumes, Unstructured Triangular Finite Elements (FEM), Quantum Split-Step Fourier, and Physics-Informed Neural Networks (PINNs).

```scheme
(import "pde")            ; load globally
(import "pde" as 'pde)    ; Python-style isolated namespace
```

Run the terminal or interactive animated Qt 6 GUI showcase:
```bash
./litorch examples/applied-math/pde_demo.scm       # terminal benchmark showcase
./litorch examples/applied-math/pde_gui_demo.scm   # interactive Qt 6 animated PDE Studio (7 PDEs!)
```

---

## Submodule Overview

### 1. Grids, Boundary Conditions & Differentiable Operators (`grids.scm`)
- **Grids**: `grid-1d`, `grid-2d`, `meshgrid-2d`.
- **Boundary Conditions**: `apply-bc-1d!` (`dirichlet`, `neumann`, `robin`, `periodic`), `apply-bc-2d!`.
- **Differentiable PyTorch Tensor Operators**: `grad-1d`, `laplacian-1d`, `grad-x-2d`, `grad-y-2d`, `laplacian-2d` (5-point and isotropic 9-point Mehrstellen stencil), `biharmonic-2d`, `divergence-2d`, `curl-2d`, `pde-l2-norm`, `pde-linf-norm`, `pde-cfl-dt`.

### 2. Elliptic PDE Solvers (`elliptic.scm`)
- **Direct $O(N \log N)$ Spectral Solvers**:
  - `poisson-2d-dirichlet` — exact 2D DST-I with automatic inhomogeneous Dirichlet boundary lifting (`'bc-top`, `'bc-bottom`, `'bc-left`, `'bc-right`).
  - `poisson-2d-neumann` — exact 2D DCT-II (zero-mean compatible).
  - `poisson-2d-periodic` — exact 2D FFT.
  - `helmholtz-2d` — solves $(\nabla^2 + k^2) u = f$ (or screened Poisson $(\nabla^2 - \sigma) u = f$ via `'sigma`).
  - `biharmonic-2d-dirichlet` — solves $\nabla^4 u = f$ (Navier plate bending).
- **Optimal $O(N)$ Geometric Multigrid**:
  - `multigrid-poisson-2d` — V-cycle multigrid (Red-Black Gauss-Seidel smoother + Full-Weighting 2D restriction + Bilinear prolongation) reaching $10^{-11}$ residual in ~10 V-cycles regardless of grid resolution.
- **Heterogeneous / Variable-Coefficient Elliptic**:
  - `solve-var-elliptic-2d` — matrix-free Jacobi-Preconditioned CG for $-\nabla \cdot (a(x,y)\nabla u) + c(x,y) u = f$.

### 3. Parabolic, Hyperbolic, Reaction-Diffusion, Fluid Dynamics & Quantum (`parabolic_hyperbolic.scm`)
- **Parabolic ADI**: `heat-2d-adi` — Peaceman-Rachford Alternating Direction Implicit 2D heat solver (unconditionally stable, 2nd-order, $O(N)$/step).
- **Shock-Capturing MUSCL-TVD Finite Volumes**:
  - `fvm-advection-1d` & `fvm-burgers-1d` — 2nd-order TVD MUSCL reconstruction (`'vanleer`, `'minmod`, `'superbee`) + Rusanov flux + SSP-RK2 (sharp shock capturing with zero Gibbs oscillations).
  - `fvm-euler-1d` — 1D Compressible Euler Equations ($\rho, \rho u, E$) with **HLL Riemann solver** and adaptive CFL SSP-RK2 (Sod Shock Tube benchmark).
- **Waves & Morphogenesis / Phase Separation**:
  - `wave-2d` — 2D wave equation.
  - `gray-scott-2d` — Gray-Scott reaction-diffusion Turing patterns.
  - `cahn-hilliard-2d` — 4th-order phase separation via semi-implicit FFT Eyre convex-splitting (unconditionally energy-stable & mass-conserving).
- **2D Incompressible Navier-Stokes**:
  - `navier-stokes-2d-vorticity` — Pseudo-spectral vorticity-streamfunction with 2/3-rule dealiasing + RK4 (matches exact Taylor-Green vortex decay!).
  - `navier-stokes-2d-projection` — Chorin fractional-step projection for Lid-Driven Cavity.
- **Quantum Mechanics**:
  - `schrodinger-1d-splitstep` — Unitary Strang Split-Step Fourier solver for 1D Time-Dependent Schrödinger & Gross-Pitaevskii Equations (conserves $\|\psi\|_2^2$ to $10^{-14}$).

### 4. Unstructured Finite Element Method (`fem.scm`)
- **1D P1 FEM**: `fem-1d-solve` for $-(a(x) u')' + c(x) u = f(x)$ on arbitrary uniform or non-uniform meshes with Dirichlet & Neumann BCs.
- **2D Unstructured Triangular P1 FEM**:
  - Mesh generators: `fem-2d-mesh-rect`, `fem-2d-mesh-disk` (Delaunay circular disk).
  - `fem-2d-assemble`, `fem-2d-poisson` (arbitrary 2D domains & heterogeneous coefficients), and `fem-2d-eigenmodes` (computes Dirichlet Laplacian vibration eigenmodes $-\nabla^2 u = \lambda u$ on rectangles and circular drumheads!).

### 5. Physics-Informed Neural Networks & Inverse PDEs (`pinn.scm`)
- **Exact Higher-Order PyTorch Autograd Derivatives**: `pinn-deriv`, `pinn-deriv2`, `pinn-laplacian` (built on `autograd-grad` with `create-graph? = #t`).
- **`PINN` class**: Smooth `Tanh` MLP with `train-pinn!` supporting Adam + `LBFGS` polishing.
- **`inverse-pde-fit`**: Recovers unknown physical parameters (diffusivity, wave speed, initial fields) from sparse observations by backpropagating PyTorch autograd directly through differentiable PDE time-steppers.

---

## Automated Tests

```bash
./litorch tests/test_pde.scm
```
