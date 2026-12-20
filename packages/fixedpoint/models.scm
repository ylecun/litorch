;; ============================================================================
;; packages/fixedpoint/models.scm — Canonical Fixed-Point Neural Models & Bridges
;; ============================================================================
;;
;;   1. `AlmeidaPinedaRNN`  (< ContinuousFixedPoint) — Almeida (1987) / Pineda (1987) / LeCun (1988)
;;   2. `DEQLayer`          (< FixedPointSystem)     — Deep Equilibrium Model (Bai et al. 2019)
;;   3. `MonotoneDEQ`       (< FixedPointSystem)     — Provably unique global fixed point (Winston & Kolter 2020)
;;   4. `AttractorMemory`   (< FixedPointSystem)     — Non-conservative pattern/manifold attractor network
;;   5. `ImplicitOptLayer`  (< FixedPointSystem)     — Differentiable convex QP / proximal layer (Amos OptNet)
;;   6. `EnergyFixedPoint`  (< FixedPointSystem)     — Bridge: any scalar `EBM` -> implicit bilevel fixed-point layer

;; ---- Activation & Projection Helpers ----

(define (%fp-apply-act act x)
  (cond
    ((eq? act 'tanh)    (tensor-tanh x))
    ((eq? act 'sigmoid) (nn-sigmoid x))
    ((eq? act 'relu)    (nn-relu x))
    ((eq? act 'silu)    (nn-silu x))
    ((eq? act 'gelu)    (nn-gelu x))
    ((eq? act 'elu)     (nn-elu x))
    ((procedure? act)   (act x))
    (else               (tensor-tanh x))))

(define (%fp-project-simplex v)
  "Exact differentiable Euclidean projection onto the probability simplex `{z >= 0, sum(z) = 1}`
(Duchi et al. 2008). Preserves the exact Clarke Jacobian `diag(s) - (1/|S|) s s^T`."
  (let* ((d     (v 'size 1))
         (b     (v 'size 0))
         (dev   (v 'device))
         (dt    (v 'dtype))
         (u     (car (v 'sort 1 #t)))
         (cssv  ((tensor-cumsum u 1) 'sub 1.0))
         (ind   (((tensor-arange 1 (+ d 1) 1 'device dev) 'to dt) 'unsqueeze 0))
         (mask  ((u 'sub (cssv 'div ind)) 'gt 0.0))
         (rho   (((mask 'to dt) 'sum 1 #t) 'clamp 1.0 (* 1.0 d)))
         (r-idx (((rho 'sub 1.0) 'to 'int64) 'reshape '(-1)))
         (b-off (((tensor-arange 0 b 1 'device dev) 'to 'int64) 'mul d))
         (flat  (cssv 'reshape '(-1)))
         (c-rho ((flat 'index-select 0 ((b-off 'add r-idx) 'to 'int64)) 'reshape (list b 1)))
         (theta (c-rho 'div rho)))
    (nn-relu (v 'sub theta))))

;; ============================================================================
;; 1. AlmeidaPinedaRNN — Classic Recurrent Backpropagation (1987–1988)
;; ============================================================================

(define-class AlmeidaPinedaRNN (ContinuousFixedPoint)
  "Classic Almeida (1987) / Pineda (1987) / LeCun (1988) continuous-time recurrent attractor network:
  `tau * dz/dt = -z + act(W z + U x + b)`
with fixed point `z* = act(W z* + U x + b)` (and optional linear readout `y = C z* + d`).

Trained in O(1) memory WITHOUT backprop-through-time by solving the linear adjoint fixed-point
equation `(I - J_f^T) lam* = v` (default `'bwd-solver 'rbp`, switchable to `'anderson`, `'gmres`,
`'bicgstab`, `'exact`, `'jfb`, or `'phantom`). Notice `W` is completely unconstrained/asymmetric —
the dynamics are NOT the gradient of an energy function!"
  (fields in-dim hidden-dim out-dim act tau W-rec W-in bias readout)

  (constructor (in-d hid-d . opts)
    (let* ((cfg  (%nn-parse-opts opts '((out-dim . #f) (act . tanh) (tau . 1.0)
                                        (init-scale . 0.5) (dt . 0.25)
                                        (fwd-solver . anderson) (bwd-solver . rbp)
                                        (fwd-max-iter . 80) (bwd-max-iter . 60)
                                        (tol . 1e-5) (device . cpu))))
           (dev  (dict-ref cfg 'device 'cpu))
           (od   (dict-ref cfg 'out-dim #f))
           (sc   (* 1.0 (dict-ref cfg 'init-scale 0.5)))
           (wr   (Linear hid-d hid-d 'bias #f 'device dev))
           (wi   (if (> in-d 0) (Linear in-d hid-d 'bias #f 'device dev) #f))
           (bs   (tensor-zeros (list hid-d) 'device dev 'requires-grad #t))
           (ro   (if od (Linear hid-d od 'device dev) #f)))
      ;; Scale recurrent weights so initial dynamics are contractive (spectral radius < 1)
      (no-grad
        (let ((w (field wr 'weight)))
          (w 'mul! sc)))
      (super 'init #f
        'state-dim    hid-d
        'fwd-solver   (dict-ref cfg 'fwd-solver 'anderson)
        'bwd-solver   (dict-ref cfg 'bwd-solver 'rbp)
        'fwd-max-iter (dict-ref cfg 'fwd-max-iter 80)
        'bwd-max-iter (dict-ref cfg 'bwd-max-iter 60)
        'tol          (dict-ref cfg 'tol 1e-5)
        'dt           (dict-ref cfg 'dt 0.25)
        'device       dev)
      (setq in-dim     in-d
            hidden-dim hid-d
            out-dim    od
            act        (dict-ref cfg 'act 'tanh)
            tau        (* 1.0 (dict-ref cfg 'tau 1.0))
            W-rec      wr
            W-in       wi
            bias       bs
            readout    ro)))

  (method (own-parameters) (list bias))

  (method (submodules)
    (let ((mods (list W-rec)))
      (when W-in    (set! mods (cons W-in mods)))
      (when readout (set! mods (cons readout mods)))
      mods))

  (method (pre-activation z x)
    (let ((h ((W-rec z) 'add bias)))
      (if (and W-in x) (h 'add (W-in x)) h)))

  (method (drift z x)
    "Continuous-time dynamics `dz/dt = (-z + act(W z + U x + b)) / tau`."
    (let ((target (%fp-apply-act act (self 'pre-activation z x))))
      ((target 'sub z) 'div tau)))

  (method (step-fn z x)
    "Direct Almeida-Pineda equilibrium map `f(z, x) = act(W z + U x + b)` (exact fixed point of `drift = 0`)."
    (%fp-apply-act act (self 'pre-activation z x)))

  (method (forward . args)
    "Solve fixed point `z*(x)` with O(1)-memory implicit differentiation; applies `readout` if `out-dim` is set."
    (let ((z-star (apply super 'forward args)))
      (if readout (readout z-star) z-star))))

;; ============================================================================
;; 2. DEQLayer — Deep Equilibrium Model (Bai, Kolter & Koltun 2019)
;; ============================================================================

(define-class DEQLayer (FixedPointSystem)
  "Deep Equilibrium Model (`DEQ`, Bai, Kolter & Koltun 2019).
Represents an infinite-depth weight-tied residual network via its fixed point:
  `z* = f_theta(z*, x)`
Either wraps a custom equilibrium block `block` (`(block z x) -> z_next`), OR builds a
default pre-normalized residual MLP block `LayerNorm(alpha*z + W2(act(W1 z + U x + b1)) + b2)`.

Supports `'anderson` / `'broyden` / `'picard` forward solvers, `'anderson` / `'gmres` /
`'bicgstab` / `'rbp` / `'exact` / `'jfb` / `'phantom` backward solvers, and Jacobian regularization."
  (fields in-dim hidden-dim act alpha fc1 fc2 in-proj norm custom-block)

  (constructor (dim . opts)
    (let* ((cfg   (%nn-parse-opts opts '((in-dim . #f) (hidden . #f) (act . tanh)
                                         (alpha . 0.5) (block . #f) (use-norm? . #t)
                                         (fwd-solver . anderson) (bwd-solver . anderson)
                                         (fwd-max-iter . 50) (bwd-max-iter . 40)
                                         (tol . 1e-5) (m . 5) (device . cpu))))
           (dev   (dict-ref cfg 'device 'cpu))
           (id    (or (dict-ref cfg 'in-dim #f) dim))
           (hd    (or (dict-ref cfg 'hidden #f) (* 2 dim)))
           (blk   (dict-ref cfg 'block #f))
           (unorm (dict-ref cfg 'use-norm? #t))
           (l1    (if blk #f (Linear dim hd 'device dev)))
           (l2    (if blk #f (Linear hd dim 'device dev)))
           (ip    (if blk #f (Linear id hd 'bias #f 'device dev)))
           (nm    (if (and (not blk) unorm) (LayerNorm dim 'device dev) #f)))
      ;; Gentle initial scale on l2 for smooth initial contraction
      (when l2
        (no-grad ((field l2 'weight) 'mul! 0.35)))
      (super 'init blk
        'state-dim    dim
        'fwd-solver   (dict-ref cfg 'fwd-solver 'anderson)
        'bwd-solver   (dict-ref cfg 'bwd-solver 'anderson)
        'fwd-max-iter (dict-ref cfg 'fwd-max-iter 50)
        'bwd-max-iter (dict-ref cfg 'bwd-max-iter 40)
        'tol          (dict-ref cfg 'tol 1e-5)
        'm            (dict-ref cfg 'm 5)
        'device       dev)
      (setq in-dim       id
            hidden-dim   hd
            act          (dict-ref cfg 'act 'tanh)
            alpha        (* 1.0 (dict-ref cfg 'alpha 0.5))
            fc1          l1
            fc2          l2
            in-proj      ip
            norm         nm
            custom-block blk)))

  (method (submodules)
    (if custom-block
        (if (is-a? custom-block Module) (list custom-block) '())
        (let ((ms (list fc1 fc2 in-proj)))
          (if norm (cons norm ms) ms))))

  (method (step-fn z x)
    (if custom-block
        (if x (custom-block z x) (custom-block z))
        (let* ((h0  (if x ((fc1 z) 'add (in-proj x)) (fc1 z)))
               (h1  (fc2 (%fp-apply-act act h0)))
               (out (if (> alpha 0.0) ((z 'mul alpha) 'add (h1 'mul (- 1.0 alpha))) h1)))
          (if norm (norm out) out)))))

;; ============================================================================
;; 3. MonotoneDEQ — Provably Unique Global Fixed Point (Winston & Kolter 2020)
;; ============================================================================

(define-class MonotoneDEQ (FixedPointSystem)
  "Monotone Operator Equilibrium Network (`monDEQ`, Winston & Kolter 2020).
Parameterizes the recurrent operator as:
  `W = (1 - m) * I - A^T A + (B - B^T)`
with strong monotonicity margin `m > 0`! Because `I - W = m*I + A^T A - (B - B^T)` has
symmetric part `>= m*I`, the fixed-point equation
  `z* = ReLU(W z* + U x + b)`
is **provably guaranteed** to have a **UNIQUE, GLOBALLY ATTRACTING FIXED POINT** for every
input `x` and every parameter setting `(A, B, U, b)` — even though `W` is non-symmetric
(thanks to the skew-symmetric rotational term `B - B^T`, it is NOT the gradient of an energy!)."
  (fields in-dim m-margin alpha-step A-param B-param U-in bias)

  (constructor (in-d dim . opts)
    (let* ((cfg  (%nn-parse-opts opts '((m . 0.2) (alpha . 0.5) (init-scale . 0.25)
                                        (fwd-solver . anderson) (bwd-solver . anderson)
                                        (fwd-max-iter . 60) (bwd-max-iter . 40)
                                        (tol . 1e-5) (device . cpu))))
           (dev  (dict-ref cfg 'device 'cpu))
           (sc   (* 1.0 (dict-ref cfg 'init-scale 0.25)))
           (ap   (((tensor-randn (list dim dim) 'device dev) 'mul (/ sc (sqrt (* 1.0 dim)))) 'requires-grad! #t))
           (bp   (((tensor-randn (list dim dim) 'device dev) 'mul (/ sc (sqrt (* 1.0 dim)))) 'requires-grad! #t))
           (ui   (Linear in-d dim 'bias #f 'device dev))
           (bs   (tensor-zeros (list dim) 'device dev 'requires-grad #t)))
      (super 'init #f
        'state-dim    dim
        'fwd-solver   (dict-ref cfg 'fwd-solver 'anderson)
        'bwd-solver   (dict-ref cfg 'bwd-solver 'anderson)
        'fwd-max-iter (dict-ref cfg 'fwd-max-iter 60)
        'bwd-max-iter (dict-ref cfg 'bwd-max-iter 40)
        'tol          (dict-ref cfg 'tol 1e-5)
        'device       dev)
      (setq in-dim     in-d
            m-margin   (* 1.0 (dict-ref cfg 'm 0.2))
            alpha-step (* 1.0 (dict-ref cfg 'alpha 0.5))
            A-param    ap
            B-param    bp
            U-in       ui
            bias       bs)))

  (method (own-parameters) (list A-param B-param bias))
  (method (submodules)     (list U-in))

  (method (weight-matrix)
    "Construct the strongly-monotone recurrent matrix `W = (1 - m)*I - A^T A + (B - B^T)`."
    (let* ((d   state-dim)
           (eye (tensor-eye d 'device (A-param 'device) 'dtype (A-param 'dtype)))
           (ata ((A-param 'transpose 0 1) 'matmul A-param))
           (skw (B-param 'sub (B-param 'transpose 0 1))))
      (((eye 'mul (- 1.0 m-margin)) 'sub ata) 'add skw)))

  (method (step-fn z x)
    "Forward-backward splitting step `ReLU((1 - alpha)*z + alpha*(W z + U x + b))`
(has the exact same unique fixed point as `z* = ReLU(W z* + U x + b)` with guaranteed convergence!)."
    (let* ((W   (self 'weight-matrix))
           (wz  (z 'matmul (W 'transpose 0 1)))
           (inp (if x ((wz 'add (U-in x)) 'add bias) (wz 'add bias)))
           (mix ((z 'mul (- 1.0 alpha-step)) 'add (inp 'mul alpha-step))))
      (nn-relu mix))))

;; ============================================================================
;; 4. AttractorMemory — Non-Conservative Pattern & Manifold Attractor Network
;; ============================================================================

(define-class AttractorMemory (FixedPointSystem)
  "Non-conservative autonomous (or input-conditioned) dynamical system trained to place
**stable attracting fixed points** at arbitrary target patterns or curves — WITHOUT defining
a scalar energy function (unlike Hopfield/EBMs) and WITHOUT supervising a full vector field
(unlike diffusion/flow models)!

Dynamics: `z_{k+1} = (1 - step-size)*z_k + step-size * net(z_k, [x])`
Train via `(mem 'attractor-loss patterns)` and recall corrupted inputs via `(mem 'recall z-noisy)`."
  (fields cond-dim hidden-dim depth step-size bound act net)

  (constructor (dim . opts)
    (let* ((cfg  (%nn-parse-opts opts '((cond-dim . 0) (hidden . 64) (depth . 2)
                                        (step-size . 0.5) (bound . 3.0) (act . silu)
                                        (fwd-solver . picard) (bwd-solver . rbp)
                                        (fwd-max-iter . 60) (bwd-max-iter . 30)
                                        (tol . 1e-5) (device . cpu))))
           (dev  (dict-ref cfg 'device 'cpu))
           (cd   (dict-ref cfg 'cond-dim 0))
           (hd   (dict-ref cfg 'hidden 64))
           (dp   (max 1 (dict-ref cfg 'depth 2)))
           (bnd  (dict-ref cfg 'bound 3.0))
           (act-s (dict-ref cfg 'act 'silu))
           (mk-act (lambda ()
                     (cond ((eq? act-s 'tanh) (Tanh))
                           ((eq? act-s 'gelu) (GELU))
                           ((eq? act-s 'relu) (ReLU))
                           ((eq? act-s 'elu)  (ELU))
                           (else (SiLU)))))
           (layers (let loop ((k 0) (in-d (+ dim cd)) (acc '()))
                     (if (>= k dp)
                         (reverse (cons (Linear in-d dim 'device dev) acc))
                         (loop (+ k 1) hd (cons (mk-act) (cons (Linear in-d hd 'device dev) acc))))))
           (mlp  (apply Sequential layers)))
      ;; Small final-layer init so initial map starts near identity / gently contracting
      (no-grad
        (let* ((ms   (mlp 'submodules))
               (last (list-ref ms (- (length ms) 1))))
          ((field last 'weight) 'mul! 0.3)))
      (super 'init mlp
        'state-dim    dim
        'fwd-solver   (dict-ref cfg 'fwd-solver 'picard)
        'bwd-solver   (dict-ref cfg 'bwd-solver 'rbp)
        'fwd-max-iter (dict-ref cfg 'fwd-max-iter 60)
        'bwd-max-iter (dict-ref cfg 'bwd-max-iter 30)
        'tol          (dict-ref cfg 'tol 1e-5)
        'device       dev)
      (setq cond-dim   cd
            hidden-dim hd
            depth      dp
            step-size  (* 1.0 (dict-ref cfg 'step-size 0.35))
            bound      (if bnd (* 1.0 bnd) #f)
            act        act-s
            net        mlp)))

  (method (submodules) (list net))

  (method (step-fn z x)
    (let* ((inp (if (and x (> cond-dim 0)) (tensor-cat (list z x) 1) z))
           (raw (net inp))
           (tgt (if bound ((tensor-tanh (raw 'div bound)) 'mul bound) raw)))
      ((z 'mul (- 1.0 step-size)) 'add (tgt 'mul step-size))))

  (method (drift z . rest)
    "Effective continuous-time vector field `f(z, x) - z` (zero at every learned attractor)."
    (let ((x (if (pair? rest) (car rest) #f)))
      ((self 'step-fn z x) 'sub z)))

  (method (recall z-noisy . opts)
    "Run autonomous dynamics from corrupted state `z-noisy` to its converged attractor fixed point."
    (let* ((cfg (%nn-parse-opts opts '((cond . #f) (steps . #f) (return-trajectory . #f))))
           (x   (dict-ref cfg 'cond #f))
           (st  (or (dict-ref cfg 'steps #f) fwd-max-iter))
           (rt? (dict-ref cfg 'return-trajectory #f))
           (res (self 'solve x 'z0 z-noisy 'max-iter st 'return-trajectory rt?)))
      (if rt? res (dict-ref res 'z)))))

;; ============================================================================
;; 5. ImplicitOptLayer — Brandon Amos OptNet / Differentiable Convex QP Layer
;; ============================================================================

(define-class ImplicitOptLayer (FixedPointSystem)
  "Differentiable Convex Optimization Layer (Amos & Kolter 2017 'OptNet'; Amos 2022)
formulated directly as a fixed-point dynamical system!

Solves the constrained quadratic program:
  `z*(x) = argmin_{z in C}  0.5 * z^T Q z + q(x)^T z`
where `Q = L^T L + eps * I > 0` (learnable SPD matrix!) and `q(x)` is either the input `x`
directly or a learnable linear map `Linear(in-dim, dim)`.

Constraint sets `'constraint`:
  - `'unconstrained` : R^d
  - `'nonneg`        : {z >= 0}
  - `'box`           : {lo <= z <= hi} (set `'lo`, `'hi`, default `0.0` .. `1.0`)
  - `'simplex`       : Probability simplex `{z >= 0, sum(z) = 1}` (exact Duchi projection!)

Because `z*` satisfies the projected-gradient KKT fixed-point equation
  `z* = Proj_C(z* - eta * (Q z* + q(x)))`,
exact O(1)-memory implicit differentiation computes exact KKT gradients `dL/dQ` and `dL/dx`!"
  (fields in-dim constraint lo hi eps-reg L-param q-proj step-eta)

  (constructor (dim . opts)
    (let* ((cfg  (%nn-parse-opts opts '((in-dim . #f) (constraint . box)
                                        (lo . 0.0) (hi . 1.0) (eps . 0.1)
                                        (learn-q-proj? . #f) (eta . #f)
                                        (fwd-solver . anderson) (bwd-solver . anderson)
                                        (fwd-max-iter . 80) (bwd-max-iter . 60)
                                        (tol . 1e-6) (device . cpu))))
           (dev  (dict-ref cfg 'device 'cpu))
           (id   (dict-ref cfg 'in-dim #f))
           (lp   (((tensor-eye dim 'device dev) 'mul 0.7) 'requires-grad! #t))
           (qp   (if (or id (dict-ref cfg 'learn-q-proj? #f))
                     (let ((lin (Linear (or id dim) dim 'device dev)))
                       ;; Gentle init keeps initial QP solutions in the interior of box/simplex sets
                       (no-grad
                         ((field lin 'weight) 'mul! 0.2)
                         ((field lin 'bias)   'mul! 0.2))
                       lin)
                     #f)))
      (super 'init #f
        'state-dim    dim
        'fwd-solver   (dict-ref cfg 'fwd-solver 'anderson)
        'bwd-solver   (dict-ref cfg 'bwd-solver 'anderson)
        'fwd-max-iter (dict-ref cfg 'fwd-max-iter 80)
        'bwd-max-iter (dict-ref cfg 'bwd-max-iter 60)
        'tol          (dict-ref cfg 'tol 1e-6)
        'device       dev)
      (setq in-dim     (or id dim)
            constraint (dict-ref cfg 'constraint 'box)
            lo         (* 1.0 (dict-ref cfg 'lo 0.0))
            hi         (* 1.0 (dict-ref cfg 'hi 1.0))
            eps-reg    (* 1.0 (dict-ref cfg 'eps 0.1))
            L-param    lp
            q-proj     qp
            step-eta   (dict-ref cfg 'eta #f))))

  (method (own-parameters) (list L-param))
  (method (submodules)     (if q-proj (list q-proj) '()))

  (method (Q-matrix)
    "Return SPD quadratic cost matrix `Q = L^T L + eps * I`."
    (let ((eye (tensor-eye state-dim 'device (L-param 'device) 'dtype (L-param 'dtype))))
      (((L-param 'transpose 0 1) 'matmul L-param) 'add (eye 'mul eps-reg))))

  (method (project z)
    "Euclidean projection `Proj_C(z)` onto the configured constraint set."
    (cond
      ((eq? constraint 'unconstrained) z)
      ((eq? constraint 'nonneg)        (nn-relu z))
      ((eq? constraint 'box)           (z 'clamp lo hi))
      ((eq? constraint 'simplex)       (%fp-project-simplex z))
      (else (error "ImplicitOptLayer: unknown constraint" constraint))))

  (method (%safe-eta Q)
    "Choose contractive step size `eta < 2 / ||Q||_F` automatically if not overridden."
    (if step-eta
        (* 1.0 step-eta)
        (let ((qnorm (no-grad ((((Q 'mul Q) 'sum) 'sqrt) 'item))))
          (/ 1.0 (+ qnorm 1e-4)))))

  (method (default-init x)
    (let ((z0 (super 'default-init x)))
      (no-grad (self 'project z0))))

  (method (step-fn z x)
    "Projected-gradient KKT fixed-point map `Proj_C(z - eta * (Q z + q(x)))`."
    (let* ((Q    (self 'Q-matrix))
           (eta  (self '%safe-eta Q))
           (qv   (if q-proj (q-proj x) x))
           (grad ((z 'matmul Q) 'add qv)))
      (self 'project (z 'sub (grad 'mul eta))))))

;; ============================================================================
;; 6. EnergyFixedPoint — Unification Bridge: Any Scalar `EBM` -> `FixedPointSystem`
;; ============================================================================

(define-class EnergyFixedPoint (FixedPointSystem)
  "Completes the EBM <-> Diffusion <-> FixedPoint unification triangle!
Wraps ANY scalar `EBM` (`lib/nnlib/ebm.scm`) as a `FixedPointSystem` whose step is
damped gradient descent:
  `z_{k+1} = z_k - eta * grad_z E_theta(x, z_k)`
Fixed points satisfy `grad_z E_theta(x, z*) = 0`, and calling `(efp x)` differentiates
through `z*(x) = argmin_z E_theta(x, z)` in O(1) memory (implicit bilevel differentiation,
using higher-order Hessian-vector products via `create-graph? = #t` ONLY at `z*`)!"
  (fields scalar-ebm step-eta)

  (constructor (ebm . opts)
    (let* ((cfg (%nn-parse-opts opts '((state-dim . #f) (step-size . 0.1)
                                       (fwd-solver . picard) (bwd-solver . gmres)
                                       (fwd-max-iter . 80) (bwd-max-iter . 30)
                                       (tol . 1e-5) (device . cpu)))))
      (super 'init #f
        'state-dim    (dict-ref cfg 'state-dim #f)
        'fwd-solver   (dict-ref cfg 'fwd-solver 'picard)
        'bwd-solver   (dict-ref cfg 'bwd-solver 'gmres)
        'fwd-max-iter (dict-ref cfg 'fwd-max-iter 80)
        'bwd-max-iter (dict-ref cfg 'bwd-max-iter 30)
        'tol          (dict-ref cfg 'tol 1e-5)
        'device       (dict-ref cfg 'device 'cpu))
      (setq scalar-ebm ebm
            step-eta   (* 1.0 (dict-ref cfg 'step-size 0.1)))))

  (method (submodules)
    (if (and scalar-ebm (is-a? scalar-ebm Module)) (list scalar-ebm) '()))

  (method (own-parameters)
    ;; Support isolated `(import "nnlib" as 'nn)` EBM instances whose class is `nn.Module`
    (if (and scalar-ebm (not (is-a? scalar-ebm Module)) (responds-to? scalar-ebm 'parameters))
        (scalar-ebm 'parameters)
        '()))

  (method (step-fn z x)
    "One gradient-descent step `z - eta * grad_z E_theta(x, z)`.
Preserves higher-order graph (`create-graph? = #t`) ONLY when autograd is enabled (the single
implicit differentiation step at `z*`), keeping forward equilibrium solves strictly O(1) memory!"
    (let ((grad-on? (((tensor 0.0 'requires-grad #t) 'add 0.0) 'requires-grad?)))
      (enable-grad
        (let* ((zr (if (z 'requires-grad?) z (((z 'detach) 'clone) 'requires-grad! #t)))
               (en (if x (scalar-ebm 'energy x zr) (scalar-ebm 'energy zr)))
               (es (en 'sum))
               (gz (car (autograd-grad (list es) (list zr) '() grad-on? grad-on?)))
               (g1 (if grad-on? gz (gz 'detach))))
          (z 'sub (g1 'mul step-eta)))))))
