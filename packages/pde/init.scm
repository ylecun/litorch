;; ============================================================================
;; packages/pde/init.scm — Multi-Paradigm PDE Solving Suite for LiTorch
;; ============================================================================
;;
;; Load globally:       (import "pde")
;; Load namespaced:     (import "pde" as 'pde)
;; Load one submodule:  (import "pde.fem" as 'fem)
;;
;; Included submodules:
;;   1. grids.scm               — 1D/2D grids, Dirichlet/Neumann/Periodic/Robin BCs,
;;                                differentiable grad/laplacian(5/9-pt)/biharmonic/div/curl
;;   2. elliptic.scm            — Direct O(N log N) Spectral Poisson (Dirichlet w/ BC lifting,
;;                                Neumann DCT, Periodic FFT), Helmholtz, Biharmonic Navier Plate,
;;                                O(N) Geometric Multigrid V-Cycle, Variable-Coeff PCG Elliptic
;;   3. parabolic_hyperbolic.scm — Peaceman-Rachford 2D ADI Heat, MUSCL-TVD Finite Volume
;;                                (Advection, Burgers, 1D Compressible Euler w/ HLL Riemann Solver),
;;                                2D Wave, Gray-Scott Turing patterns, FFT Eyre Cahn-Hilliard,
;;                                2D Navier-Stokes (Pseudo-Spectral Vorticity & Chorin Projection),
;;                                Unitary Split-Step Fourier Quantum Schrodinger / Gross-Pitaevskii
;;   4. fem.scm                 — 1D P1 FEM & 2D Unstructured Triangular P1 FEM (rectangles,
;;                                Delaunay disks, heterogeneous elliptic, Laplacian eigenmodes!)
;;   5. pinn.scm                — Exact higher-order PyTorch autograd PINNs (Adam + L-BFGS) &
;;                                Differentiable Inverse PDE parameter recovery

(define __doc__ "Multi-paradigm PDE solving suite for LiTorch: Spectral/FFT & Multigrid elliptic solvers, ADI heat, MUSCL-TVD Finite Volume & HLL Compressible Euler, Gray-Scott, Cahn-Hilliard, 2D Navier-Stokes, Split-Step Schrodinger, 1D/2D P1 Finite Elements & eigenmodes, and Physics-Informed Neural Networks (PINNs).")

(import "nummath")

(load "grids.scm")
(load "elliptic.scm")
(load "parabolic_hyperbolic.scm")
(load "fem.scm")
(load "pinn.scm")
