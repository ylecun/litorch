;; ============================================================================
;; packages/diffusion/core.scm — Unified EBM <-> Vector-Field Dynamics Hierarchy
;; ============================================================================
;;
;; Conceptual Foundation:
;;   - A scalar `EBM` (`lib/nnlib/ebm.scm`) learns an energy scalar `E_theta(x, t)`
;;     and drives inference/sampling via its negative gradient `-grad_x E_theta(x, t)`.
;;   - A `VectorFieldEBM` (`< EBM < Cost < Module`) generalizes `EBM` by learning
;;     the **gradient / dynamics vector field** `v_theta(x, t) ≈ -grad_x E(x, t)`
;;     (or score / denoiser / velocity field) **directly**, avoiding double-backprop
;;     at training time and enabling single-pass evaluation during sampling.
;;   - `EnergyGradientEBM` (`< VectorFieldEBM`) bridges the reverse direction: it
;;     wraps ANY scalar `EBM` so its exact `-grad_x E_theta(x, t)` works seamlessly
;;     with all Score Matching losses, Langevin samplers, and ODE integrators!

;; ---- Helper: Classifier-Free Guidance (CFG) ----

(define (%diff-cfg-eval eval-fn x t cond-v cfg-scale)
  "Evaluate `eval-fn(x, t, cond-v)` with Classifier-Free Guidance when `cond-v` is non-#f and `cfg-scale != 1.0`."
  (if (and cond-v cfg-scale (not (= cfg-scale 1.0)))
      (let ((v-uncond (eval-fn x t #f))
            (v-cond   (eval-fn x t cond-v)))
        (v-uncond 'add ((v-cond 'sub v-uncond) 'mul cfg-scale)))
      (eval-fn x t cond-v)))

(define (%diff-maybe-drop-cond cond-v drop-prob null-id)
  "Randomly replace conditioning entries with `null-id` (or zero vector) with probability `drop-prob` for CFG training."
  (if (or (not cond-v) (<= drop-prob 0.0))
      cond-v
      (let* ((dev  (cond-v 'device))
             (b    (cond-v 'size 0))
             (keep ((tensor-rand (list b) 'dtype 'float32 'device dev) 'gt drop-prob)))
        (if null-id
            (let ((null-t (tensor-full (list b) null-id 'dtype 'int64 'device dev)))
              (tensor-where keep (cond-v 'to 'int64) null-t))
            (let* ((kf   (%diff-broadcast-like (keep 'to 'float32) cond-v)))
              (cond-v 'mul kf))))))

;; ============================================================================
;; 1. VectorFieldEBM (< EBM < Cost < Module)
;; ============================================================================

(define-class VectorFieldEBM (EBM)
  "Base class for Energy-Based Models that parameterize the dynamics / negative-energy
gradient vector field directly (`v_theta(x, t) ≈ -grad_x E(x, t)`) rather than differentiating
a scalar energy network.

Unifies:
  - `EnergyGradientEBM`    (conservative scalar EBM adapter: `-grad_x E_theta(x, t)`)
  - `DenoisingAutoencoder` (single-scale DAE special case; score via Tweedie's formula)
  - `ScoreModel`           (NCSN / SMLD multi-scale score matching + Annealed Langevin)
  - `DDPM`                 (discrete/continuous VP diffusion: eps/x0/v-pred, DDPM/DDIM/CFG)
  - `EDMDiffusion`         (Karras et al. 2022 preconditioning + 2nd-order Heun sampler)
  - `FlowMatching`         (Rectified Flow, OT-CFM, Trig/VP Interpolants, Reflow, ODE solvers)
  - `ConsistencyModel`     (Song et al. 2023 1-step & multistep boundary-conditioned CT)

Core protocol:
  `(m 'vector-field x [t] [cond])`  -> vector field `[B, ...]`
  `(m 'score        x [t] [cond])`  -> score `grad_x log p_t(x)` `[B, ...]`
  `(m 'velocity     x  t  [cond])`  -> ODE velocity `dx/dt` `[B, ...]`
  `(m 'denoise      x [t] [cond])`  -> denoised `x_0` estimate `[B, ...]`
  `(m 'energy       x [t] [cond])`  -> per-sample pseudo-energy `[B]` (`0.5 * ||v||^2`)
  `(m 'loss         x [cond])`      -> scalar training loss
  `(m 'sample       shape [opts])`  -> generate samples via reverse dynamics / ODE"
  (fields (net #f)
          (cond-drop-prob 0.0))

  (constructor rest
    (let* ((has-net (and (pair? rest) (not (symbol? (car rest)))))
           (n       (if has-net (car rest) #f))
           (opts    (if has-net (cdr rest) rest))
           (cfg     (if (pair? opts)
                        (%nn-parse-opts opts '((cond-drop-prob . 0.0) (device . #f)))
                        (make-dict)))
           (dev     (or (dict-ref cfg 'device #f)
                        (and (is-a? n Module) (field n 'device))
                        'cpu)))
      (setq net            n
            cond-drop-prob (dict-ref cfg 'cond-drop-prob 0.0)
            device         dev)))

  (method (submodules) (if net (list net) '()))

  (method (null-cond-id)
    (if (and net (is-a? net Module))
        (try (net 'null-cond-id) (catch _ #f))
        #f))

  (method (vector-field x . rest)
    "Evaluate the learned vector field `v_theta(x, [t], [cond])`."
    (let ((t      (if (pair? rest) (car rest) 0.0))
          (cond-v (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f)))
      (if net
          (net x t cond-v)
          (error "VectorFieldEBM.vector-field: subclass must implement or supply `net`"))))

  (method (score x . rest)
    "Return score `grad_x log p_t(x) = -grad_x E_t(x)` (defaults to `vector-field`)."
    (apply send self 'vector-field x rest))

  (method (velocity x t . rest)
    "Return ODE velocity `dx/dt` (defaults to `vector-field`)."
    (let ((cond-v (if (pair? rest) (car rest) #f)))
      (self 'vector-field x t cond-v)))

  (method (denoise x . rest)
    "Return Tweedie denoised estimate `x_0 = x + sigma^2 * score(x, sigma)`."
    (let* ((sigma  (if (pair? rest) (car rest) 1.0))
           (cond-v (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f))
           (sc     (self 'score x sigma cond-v))
           (sb     (%diff-broadcast-like sigma x)))
      (x 'add ((sb 'mul sb) 'mul sc))))

  (method (energy . args)
    "Pseudo-energy `[B]`: `0.5 * sum_d ||vector-field(x)||^2` (vanishes at fixed points / data manifold)."
    (let* ((x    (car args))
           (rest (cdr args))
           (vf   (apply send self 'vector-field x rest)))
      ((%diff-sum-sample (vf 'mul vf)) 'mul 0.5)))

  (method (default-inferencer . opts)
    (VectorFieldInfer self))

  (method (loss x . rest)
    (error "VectorFieldEBM.loss: subclass must implement"))

  (method (sample shape . opts)
    (error "VectorFieldEBM.sample: subclass must implement")))

;; ============================================================================
;; 2. EnergyGradientEBM (< VectorFieldEBM) — Conservative Scalar EBM Adapter
;; ============================================================================

(define (%diff-is-ebm-like? obj)
  (or (is-a? obj Cost)
      (and (instance? obj)
           (memq 'energy (class-methods (class-of obj)))
           #t)))

(define-class EnergyGradientEBM (VectorFieldEBM)
  "Adapts ANY scalar `EBM` (`lib/nnlib/ebm.scm`) into a conservative `VectorFieldEBM`
whose vector field is the exact negative energy gradient:
  `v_theta(x, t, cond) = -grad_x E_theta(x, [t], [cond])`

Supports:
  - Training scalar `EBM`s directly via `DenoisingScoreMatchingLoss` or `SlicedScoreMatchingLoss`
    (using higher-order `autograd-grad` with `'create-graph? #t`).
  - Sampling scalar `EBM`s with `LangevinFieldInfer`, `VectorFieldInfer`, or `FlowODEInfer`!
Usage:
  (define ebm (MLPEBM 2 64))
  (define vf  (EnergyGradientEBM ebm))             ; unconditional E(x)
  (define vft (EnergyGradientEBM ebm-xt 'time-conditioned? #t)) ; E(x, t)"
  (fields scalar-ebm time-conditioned? create-graph-default?)

  (constructor (ebm . opts)
    (let* ((cfg (%nn-parse-opts opts '((time-conditioned? . #f) (create-graph? . #f))))
           (e   (if (%diff-is-ebm-like? ebm) ebm (FunctionalEBM ebm)))
           (dev (if (and (instance? e) (memq 'device (class-fields (class-of e)))) (field e 'device) 'cpu)))
      (super 'init #f 'device dev)
      (setq scalar-ebm            e
            time-conditioned?     (dict-ref cfg 'time-conditioned? #f)
            create-graph-default? (dict-ref cfg 'create-graph? #f))))

  (method (submodules) (list scalar-ebm))

  (method (energy x . rest)
    "Delegate directly to the wrapped scalar `EBM`'s true energy `E_theta(x, ...)`."
    (let ((t      (if (pair? rest) (car rest) #f))
          (cond-v (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f)))
      (cond
        ((and time-conditioned? cond-v) (scalar-ebm 'energy cond-v t x))
        (time-conditioned?              (scalar-ebm 'energy t x))
        (cond-v                         (scalar-ebm 'energy cond-v x))
        (else                           (scalar-ebm 'energy x)))))

  (method (vector-field x . rest)
    "Compute exact conservative vector field `-grad_x E_theta(x, ...)` via PyTorch autograd."
    (let* ((t      (if (and (pair? rest) (not (symbol? (car rest)))) (car rest) #f))
           (r1     (if (and (pair? rest) (not (symbol? (car rest)))) (cdr rest) rest))
           (cond-v (if (and (pair? r1) (not (symbol? (car r1)))) (car r1) #f))
           (opts   (if (and (pair? r1) (not (symbol? (car r1)))) (cdr r1) r1))
           (cfg    (if (pair? opts)
                       (%nn-parse-opts opts (list (cons 'create-graph? create-graph-default?)))
                       (make-dict)))
           (cg?    (dict-ref cfg 'create-graph? create-graph-default?)))
      (enable-grad
        (let* ((xg (if (x 'requires-grad?)
                       x
                       (tensor-requires-grad! ((x 'detach) 'clone) #t)))
               (ev (cond
                     ((and time-conditioned? cond-v) (scalar-ebm 'energy cond-v t xg))
                     (time-conditioned?              (scalar-ebm 'energy t xg))
                     (cond-v                         (scalar-ebm 'energy cond-v xg))
                     (else                           (scalar-ebm 'energy xg))))
               (g  (car (autograd-grad (list (ev 'sum)) (list xg) '() cg? cg?))))
          (if cg? (g 'neg) ((g 'neg) 'detach))))))

  (method (sample shape . opts)
    "Sample from the conservative EBM via `LangevinFieldInfer`."
    (let* ((inf (apply LangevinFieldInfer self opts)))
      (dict-ref (inf 'infer-multi-info '() 'y-shape shape) 'y))))

;; ============================================================================
;; 3. Vector-Field & Flow Inferencers (`< Inferencer < Module`)
;; ============================================================================

(define (%diff-ensure-vf e)
  (cond
    ((is-a? e VectorFieldEBM) e)
    ((%diff-is-ebm-like? e)   (EnergyGradientEBM e))
    (else                     (EnergyGradientEBM (FunctionalEBM e)))))

(define-class VectorFieldInfer (Inferencer)
  "Deterministic gradient-flow inferencer stepping along `(vf 'vector-field y t cond)`:
  `y_{k+1} = y_k + step-size * v(y_k, t_k, cond)`
Works on ANY `VectorFieldEBM` (direct vector field) or scalar `EBM` (auto-wrapped via `EnergyGradientEBM`)."
  (fields (steps 30) (step-size 0.05) (grad-clip #f)
          (y-shape #f) (init-y #f) (init-std 1.0)
          (y-min #f) (y-max #f) (project-y #f) (return-trajectory #f))

  (constructor args
    (let* ((sp   (%ebm-split-ebm-and-opts args))
           (e    (car sp))
           (opts (cdr sp))
           (cfg  (%nn-parse-opts opts '((steps . 30) (step-size . 0.05) (grad-clip . #f)
                                        (y-shape . #f) (init-y . #f) (init-std . 1.0)
                                        (y-min . #f) (y-max . #f) (project-y . #f)
                                        (return-trajectory . #f)))))
      (super 'init e)
      (setq steps             (dict-ref cfg 'steps 30)
            step-size         (dict-ref cfg 'step-size 0.05)
            grad-clip         (dict-ref cfg 'grad-clip #f)
            y-shape           (dict-ref cfg 'y-shape #f)
            init-y            (dict-ref cfg 'init-y #f)
            init-std          (dict-ref cfg 'init-std 1.0)
            y-min             (dict-ref cfg 'y-min #f)
            y-max             (dict-ref cfg 'y-max #f)
            project-y         (dict-ref cfg 'project-y #f)
            return-trajectory (dict-ref cfg 'return-trajectory #f))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg     (%nn-parse-opts opts
                      (list (cons 'steps steps) (cons 'step-size step-size)
                            (cons 'grad-clip grad-clip) (cons 'y-shape y-shape)
                            (cons 'init-y init-y) (cons 'init-std init-std)
                            (cons 'y-init #f) (cons 'y-min y-min) (cons 'y-max y-max)
                            (cons 'project-y project-y) (cons 't 0.0)
                            (cons 'return-trajectory return-trajectory))))
           (vf      (%diff-ensure-vf ebm))
           (n-steps (dict-ref cfg 'steps steps))
           (lr      (dict-ref cfg 'step-size step-size))
           (gclip   (dict-ref cfg 'grad-clip grad-clip))
           (ymin    (dict-ref cfg 'y-min y-min))
           (ymax    (dict-ref cfg 'y-max y-max))
           (proj    (dict-ref cfg 'project-y project-y))
           (tval    (dict-ref cfg 't 0.0))
           (rtraj?  (dict-ref cfg 'return-trajectory return-trajectory))
           (cond-v  (if (pair? obs-list) (car obs-list) #f))
           (y0      (or (dict-ref cfg 'y-init #f)
                        (%ebm-make-init obs-list (dict-ref cfg 'init-y init-y)
                                        (dict-ref cfg 'y-shape y-shape)
                                        (dict-ref cfg 'init-std init-std)
                                        device))))
      (no-grad
        (let loop ((k 0) (y (y0 'detach)) (traj (if rtraj? (list (y0 'detach)) '())))
          (if (>= k n-steps)
              (let ((res (make-dict)))
                (dict-set! res 'y y)
                (dict-set! res 'energy (vf 'energy y tval cond-v))
                (dict-set! res 'steps-run k)
                (when rtraj? (dict-set! res 'trajectory (reverse traj)))
                res)
              (let* ((v0   (vf 'vector-field y tval cond-v))
                     (vn   (if (and gclip (> gclip 0.0))
                               ((((v0 'mul v0) 'sum) 'sqrt) 'item)
                               0.0))
                     (v    (if (and gclip (> gclip 0.0) (> vn gclip))
                               (v0 'mul (/ gclip (+ vn 1e-8)))
                               v0))
                     (y1   (%ebm-clamp-and-project (y 'add (v 'mul lr)) ymin ymax proj)))
                (loop (+ k 1) y1 (if rtraj? (cons y1 traj) traj)))))))))

(define-class LangevinFieldInfer (Inferencer)
  "Langevin & Annealed Langevin Dynamics MCMC sampler operating directly on any
`VectorFieldEBM`'s score `s_theta(x, sigma)` (or any scalar `EBM` via `-grad_x E`):
  - Single-scale Langevin (`sigmas = #f`):
      `x_{k+1} = x_k + step-size * score(x_k) + sqrt(2 * step-size) * z`
  - Annealed Langevin Dynamics (`sigmas` = list or 1D Tensor of decreasing noise levels):
      For each `sigma_i` in `sigmas`, runs `steps-per-level` steps with
      `alpha_i = step-size * (sigma_i / sigma_min)^2`, optionally finishing with a Tweedie denoising step."
  (fields (steps 40) (step-size 0.01) (steps-per-level 10) (sigmas #f)
          (denoise-final? #t) (grad-clip #f) (cfg-scale 1.0)
          (y-shape #f) (init-y #f) (init-std 1.0)
          (y-min #f) (y-max #f) (project-y #f) (return-trajectory #f))

  (constructor args
    (let* ((sp   (%ebm-split-ebm-and-opts args))
           (e    (car sp))
           (opts (cdr sp))
           (cfg  (%nn-parse-opts opts '((steps . 40) (step-size . 0.01)
                                        (steps-per-level . 10) (sigmas . #f)
                                        (denoise-final? . #t) (grad-clip . #f) (cfg-scale . 1.0)
                                        (y-shape . #f) (init-y . #f) (init-std . 1.0)
                                        (y-min . #f) (y-max . #f) (project-y . #f)
                                        (return-trajectory . #f)))))
      (super 'init e)
      (setq steps             (dict-ref cfg 'steps 40)
            step-size         (dict-ref cfg 'step-size 0.01)
            steps-per-level   (dict-ref cfg 'steps-per-level 10)
            sigmas            (dict-ref cfg 'sigmas #f)
            denoise-final?    (dict-ref cfg 'denoise-final? #t)
            grad-clip         (dict-ref cfg 'grad-clip #f)
            cfg-scale         (dict-ref cfg 'cfg-scale 1.0)
            y-shape           (dict-ref cfg 'y-shape #f)
            init-y            (dict-ref cfg 'init-y #f)
            init-std          (dict-ref cfg 'init-std 1.0)
            y-min             (dict-ref cfg 'y-min #f)
            y-max             (dict-ref cfg 'y-max #f)
            project-y         (dict-ref cfg 'project-y #f)
            return-trajectory (dict-ref cfg 'return-trajectory #f))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg     (%nn-parse-opts opts
                      (list (cons 'steps steps) (cons 'step-size step-size)
                            (cons 'steps-per-level steps-per-level) (cons 'sigmas sigmas)
                            (cons 'denoise-final? denoise-final?) (cons 'grad-clip grad-clip)
                            (cons 'cfg-scale cfg-scale) (cons 'y-shape y-shape)
                            (cons 'init-y init-y) (cons 'init-std init-std)
                            (cons 'y-init #f) (cons 'y-min y-min) (cons 'y-max y-max)
                            (cons 'project-y project-y) (cons 'return-trajectory return-trajectory))))
           (vf      (%diff-ensure-vf ebm))
           (lr0     (dict-ref cfg 'step-size step-size))
           (spl     (dict-ref cfg 'steps-per-level steps-per-level))
           (sigs0   (dict-ref cfg 'sigmas sigmas))
           (slist   (cond ((not sigs0) #f)
                          ((tensor? sigs0) ((sigs0 'to 'cpu) '->list))
                          (else sigs0)))
           (den?    (dict-ref cfg 'denoise-final? denoise-final?))
           (gclip   (dict-ref cfg 'grad-clip grad-clip))
           (wcfg    (dict-ref cfg 'cfg-scale cfg-scale))
           (ymin    (dict-ref cfg 'y-min y-min))
           (ymax    (dict-ref cfg 'y-max y-max))
           (proj    (dict-ref cfg 'project-y project-y))
           (rtraj?  (dict-ref cfg 'return-trajectory return-trajectory))
           (cond-v  (if (pair? obs-list) (car obs-list) #f))
           (istd    (if slist (car slist) (dict-ref cfg 'init-std init-std)))
           (y0      (or (dict-ref cfg 'y-init #f)
                        (%ebm-make-init obs-list (dict-ref cfg 'init-y init-y)
                                        (dict-ref cfg 'y-shape y-shape)
                                        istd device)))
           (eval-sc (lambda (y s c) (vf 'score y s c))))
      (no-grad
        (if slist
            ;; Annealed Langevin Dynamics across decreasing sigma ladder
            (let* ((smin (list-ref slist (- (length slist) 1)))
                   (traj (if rtraj? (list (y0 'detach)) '()))
                   (y    (y0 'detach))
                   (tot  0))
              (for-each
                (lambda (sig)
                  (let* ((ratio (/ sig (max smin 1e-6)))
                         (alpha (* lr0 ratio ratio))
                         (nstd  (sqrt (max 0.0 (* 2.0 alpha)))))
                    (for (_k 1 spl)
                      (let* ((sc0 (%diff-cfg-eval eval-sc y sig cond-v wcfg))
                             (sn  (if (and gclip (> gclip 0.0))
                                      ((((sc0 'mul sc0) 'sum) 'sqrt) 'item)
                                      0.0))
                             (sc  (if (and gclip (> gclip 0.0) (> sn gclip))
                                      (sc0 'mul (/ gclip (+ sn 1e-8)))
                                      sc0))
                             (z   (tensor-randn (y 'shape) 'device (y 'device) 'dtype (y 'dtype)))
                             (y1  ((y 'add (sc 'mul alpha)) 'add (z 'mul nstd))))
                        (set! y (%ebm-clamp-and-project y1 ymin ymax proj))
                        (set! tot (+ tot 1))))
                    (when rtraj? (set! traj (cons y traj)))))
                slist)
              (when den?
                (let* ((sc-last (%diff-cfg-eval eval-sc y smin cond-v wcfg)))
                  (set! y (%ebm-clamp-and-project
                            (y 'add (sc-last 'mul (* smin smin)))
                            ymin ymax proj))
                  (when rtraj? (set! traj (cons y traj)))))
              (let ((res (make-dict)))
                (dict-set! res 'y y)
                (dict-set! res 'energy (vf 'energy y smin cond-v))
                (dict-set! res 'steps-run tot)
                (when rtraj? (dict-set! res 'trajectory (reverse traj)))
                res))
            ;; Single-scale Langevin MCMC
            (let* ((n-steps (dict-ref cfg 'steps steps))
                   (nstd    (sqrt (max 0.0 (* 2.0 lr0)))))
              (let loop ((k 0) (y (y0 'detach)) (traj (if rtraj? (list (y0 'detach)) '())))
                (if (>= k n-steps)
                    (let ((res (make-dict)))
                      (dict-set! res 'y y)
                      (dict-set! res 'energy (vf 'energy y 0.0 cond-v))
                      (dict-set! res 'steps-run k)
                      (when rtraj? (dict-set! res 'trajectory (reverse traj)))
                      res)
                    (let* ((sc0 (%diff-cfg-eval eval-sc y #f cond-v wcfg))
                           (sn  (if (and gclip (> gclip 0.0))
                                    ((((sc0 'mul sc0) 'sum) 'sqrt) 'item)
                                    0.0))
                           (sc  (if (and gclip (> gclip 0.0) (> sn gclip))
                                    (sc0 'mul (/ gclip (+ sn 1e-8)))
                                    sc0))
                           (z   (if (< (+ k 1) n-steps)
                                    (tensor-randn (y 'shape) 'device (y 'device) 'dtype (y 'dtype))
                                    (tensor-zeros (y 'shape) 'device (y 'device) 'dtype (y 'dtype))))
                           (y1  (%ebm-clamp-and-project
                                  ((y 'add (sc 'mul lr0)) 'add (z 'mul nstd))
                                  ymin ymax proj)))
                      (loop (+ k 1) y1 (if rtraj? (cons y1 traj) traj)))))))))))

(define-class FlowODEInfer (Inferencer)
  "ODE integrator (`'euler`, `'midpoint`, `'heun`, `'rk4`) for Flow Matching and
Probability Flow ODE sampling on any `VectorFieldEBM`:
  `dx/dt = velocity(x, t, cond)` integrated from `t-start` (default 0.0) to `t-end` (default 1.0)."
  (fields (steps 40) (solver 'heun) (t-start 0.0) (t-end 1.0)
          (cfg-scale 1.0) (y-shape #f) (init-y #f) (init-std 1.0)
          (y-min #f) (y-max #f) (project-y #f) (return-trajectory #f))

  (constructor args
    (let* ((sp   (%ebm-split-ebm-and-opts args))
           (e    (car sp))
           (opts (cdr sp))
           (cfg  (%nn-parse-opts opts '((steps . 40) (solver . heun) (t-start . 0.0) (t-end . 1.0)
                                        (cfg-scale . 1.0) (y-shape . #f) (init-y . #f) (init-std . 1.0)
                                        (y-min . #f) (y-max . #f) (project-y . #f)
                                        (return-trajectory . #f)))))
      (super 'init e)
      (setq steps             (dict-ref cfg 'steps 40)
            solver            (dict-ref cfg 'solver 'heun)
            t-start           (dict-ref cfg 't-start 0.0)
            t-end             (dict-ref cfg 't-end 1.0)
            cfg-scale         (dict-ref cfg 'cfg-scale 1.0)
            y-shape           (dict-ref cfg 'y-shape #f)
            init-y            (dict-ref cfg 'init-y #f)
            init-std          (dict-ref cfg 'init-std 1.0)
            y-min             (dict-ref cfg 'y-min #f)
            y-max             (dict-ref cfg 'y-max #f)
            project-y         (dict-ref cfg 'project-y #f)
            return-trajectory (dict-ref cfg 'return-trajectory #f))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg     (%nn-parse-opts opts
                      (list (cons 'steps steps) (cons 'solver solver)
                            (cons 't-start t-start) (cons 't-end t-end)
                            (cons 'cfg-scale cfg-scale) (cons 'y-shape y-shape)
                            (cons 'init-y init-y) (cons 'init-std init-std)
                            (cons 'y-init #f) (cons 'y-min y-min) (cons 'y-max y-max)
                            (cons 'project-y project-y) (cons 'return-trajectory return-trajectory))))
           (vf      (%diff-ensure-vf ebm))
           (n-steps (dict-ref cfg 'steps steps))
           (meth    (dict-ref cfg 'solver solver))
           (t0      (dict-ref cfg 't-start t-start))
           (t1      (dict-ref cfg 't-end t-end))
           (dt      (/ (- t1 t0) (* 1.0 n-steps)))
           (wcfg    (dict-ref cfg 'cfg-scale cfg-scale))
           (ymin    (dict-ref cfg 'y-min y-min))
           (ymax    (dict-ref cfg 'y-max y-max))
           (proj    (dict-ref cfg 'project-y project-y))
           (rtraj?  (dict-ref cfg 'return-trajectory return-trajectory))
           (cond-v  (if (pair? obs-list) (car obs-list) #f))
           (y0      (or (dict-ref cfg 'y-init #f)
                        (%ebm-make-init obs-list (dict-ref cfg 'init-y init-y)
                                        (dict-ref cfg 'y-shape y-shape)
                                        (dict-ref cfg 'init-std init-std)
                                        device)))
           (vel     (lambda (y t)
                      (%diff-cfg-eval (lambda (yy tt cc) (vf 'velocity yy tt cc))
                                      y t cond-v wcfg))))
      (no-grad
        (let loop ((k 0) (y (y0 'detach)) (traj (if rtraj? (list (y0 'detach)) '())))
          (if (>= k n-steps)
              (let ((res (make-dict)))
                (dict-set! res 'y y)
                (dict-set! res 'energy (vf 'energy y t1 cond-v))
                (dict-set! res 'steps-run k)
                (when rtraj? (dict-set! res 'trajectory (reverse traj)))
                res)
              (let* ((tk (+ t0 (* k dt)))
                     (y1
                      (cond
                        ((eq? meth 'euler)
                         (y 'add ((vel y tk) 'mul dt)))
                        ((eq? meth 'midpoint)
                         (let* ((k1   (vel y tk))
                                (ymid (y 'add (k1 'mul (* 0.5 dt))))
                                (k2   (vel ymid (+ tk (* 0.5 dt)))))
                           (y 'add (k2 'mul dt))))
                        ((eq? meth 'rk4)
                         (let* ((k1 (vel y tk))
                                (k2 (vel (y 'add (k1 'mul (* 0.5 dt))) (+ tk (* 0.5 dt))))
                                (k3 (vel (y 'add (k2 'mul (* 0.5 dt))) (+ tk (* 0.5 dt))))
                                (k4 (vel (y 'add (k3 'mul dt)) (+ tk dt))))
                           (y 'add ((((k1 'add (k2 'mul 2.0)) 'add (k3 'mul 2.0)) 'add k4) 'mul (/ dt 6.0)))))
                        (else ; 'heun (2nd-order trapezoidal predictor-corrector)
                         (let* ((k1    (vel y tk))
                                (y-eu  (y 'add (k1 'mul dt)))
                                (k2    (vel y-eu (+ tk dt))))
                           (y 'add ((k1 'add k2) 'mul (* 0.5 dt)))))))
                     (y2 (%ebm-clamp-and-project y1 ymin ymax proj)))
                (loop (+ k 1) y2 (if rtraj? (cons y2 traj) traj)))))))))

;; ============================================================================
;; 4. Score Matching & Vector-Field Training Losses (`< EBMLoss < Module`)
;; ============================================================================

(define-class DenoisingScoreMatchingLoss (EBMLoss)
  "Denoising Score Matching (Vincent 2011; Song & Ermon 2019) loss module (`< EBMLoss`).
Works uniformly on BOTH:
  - True scalar `EBM`s (auto-wrapped in `EnergyGradientEBM` with `'create-graph? #t` so
    exact gradients flow through `-grad_x E_theta(x_noisy)`!), AND
  - Direct `VectorFieldEBM` / `ScoreModel` / `DenoisingAutoencoder` models!
Options:
  'sigma        0.1      ; single sigma, `(list smin smax)` log-uniform, or 1D Tensor ladder
  'weighting    'sigma2  ; `'sigma2` (scale-invariant) or `'uniform`
  'reduction    'mean"
  (fields vf-model sigma weighting reduction)

  (constructor (model . opts)
    (let* ((cfg (%nn-parse-opts opts '((sigma . 0.1) (weighting . sigma2) (reduction . mean))))
           (vf  (if (is-a? model VectorFieldEBM)
                    model
                    (EnergyGradientEBM model 'create-graph? #t))))
      (super 'init vf)
      (setq vf-model  vf
            sigma     (dict-ref cfg 'sigma 0.1)
            weighting (dict-ref cfg 'weighting 'sigma2)
            reduction (dict-ref cfg 'reduction 'mean))))

  (method (%sample-sigmas b dev)
    (cond
      ((number? sigma)
       (tensor-full (list b) (* 1.0 sigma) 'dtype 'float32 'device dev))
      ((and (pair? sigma) (= (length sigma) 2))
       (let ((lo (log (car sigma))) (hi (log (cadr sigma))))
         (tensor-exp (%diff-rand-uniform (list b) lo hi dev))))
      ((tensor? sigma)
       (let* ((sdev (sigma 'to dev))
              (n    (sdev 'size 0))
              (idx  (tensor-randint 0 n (list b) 'device dev)))
         (sdev 'index-select 0 idx)))
      (else (error "DenoisingScoreMatchingLoss: invalid 'sigma spec" sigma))))

  (method (loss x . rest)
    (let* ((cond-v  (if (pair? rest) (car rest) #f))
           (b       (x 'size 0))
           (dev     (x 'device))
           (sig     (self '%sample-sigmas b dev))
           (sb      (%diff-broadcast-like sig x))
           (eps     (tensor-randn (x 'shape) 'device dev 'dtype (x 'dtype)))
           (x-noisy (x 'add (sb 'mul eps)))
           (sc      (if (is-a? vf-model EnergyGradientEBM)
                        (vf-model 'vector-field x-noisy sig cond-v 'create-graph? #t)
                        (vf-model 'score x-noisy sig cond-v)))
           (diff    (if (eq? weighting 'sigma2)
                        ;; sigma * s_theta(x + sigma*eps, sigma) + eps
                        ((sb 'mul sc) 'add eps)
                        ;; s_theta(x + sigma*eps, sigma) + eps / sigma
                        (sc 'add (eps 'div sb))))
           (per-ex  ((%diff-reduce-sample (diff 'mul diff)) 'mul 0.5)))
      (if (eq? reduction 'none) per-ex (per-ex 'mean)))))

(define-class SlicedScoreMatchingLoss (EBMLoss)
  "Sliced Score Matching (Song et al. 2019) using Hutchinson's trace estimator:
  `L_SSM = E_{x, v}[ v^T (grad_x s_theta(x)) v + 0.5 * ||s_theta(x)||^2 ]`
Trains EITHER a scalar `EBM` (`s = -grad_x E`) OR a direct `VectorFieldEBM` without adding noise!
Options: `'n-proj 1`, `'vr? #f` (variance-reduced analytic norm term), `'proj-dist 'rademacher | 'normal`."
  (fields vf-model n-proj proj-dist)

  (constructor (model . opts)
    (let* ((cfg (%nn-parse-opts opts '((n-proj . 1) (proj-dist . rademacher))))
           (vf  (if (is-a? model VectorFieldEBM)
                    model
                    (EnergyGradientEBM model 'create-graph? #t))))
      (super 'init vf)
      (setq vf-model  vf
            n-proj    (dict-ref cfg 'n-proj 1)
            proj-dist (dict-ref cfg 'proj-dist 'rademacher))))

  (method (loss x . rest)
    (let* ((cond-v (if (pair? rest) (car rest) #f))
           (dev    (x 'device))
           (dt     (x 'dtype))
           (xg     (tensor-requires-grad! ((x 'detach) 'clone) #t))
           (sc     (if (is-a? vf-model EnergyGradientEBM)
                       (vf-model 'vector-field xg 0.0 cond-v 'create-graph? #t)
                       (vf-model 'score xg 0.0 cond-v)))
           (norm2  ((%diff-sum-sample (sc 'mul sc)) 'mul 0.5))
           (tr-acc (tensor-zeros (list (x 'size 0)) 'device dev 'dtype dt)))
      (for (_p 1 n-proj)
        (let* ((v   (if (eq? proj-dist 'normal)
                        (tensor-randn (x 'shape) 'device dev 'dtype dt)
                        (((((tensor-rand (x 'shape) 'device dev 'dtype dt) 'gt 0.5) 'to dt) 'mul 2.0) 'sub 1.0)))
               (sv  ((sc 'mul v) 'sum))
               (g   (car (autograd-grad (list sv) (list xg) '() #t #t)))
               (vjv (%diff-sum-sample (g 'mul v))))
          (set! tr-acc (tr-acc 'add vjv))))
      (((tr-acc 'div (* 1.0 n-proj)) 'add norm2) 'mean))))

(define-class VectorFieldLoss (EBMLoss)
  "Thin `EBMLoss` wrapper around any `VectorFieldEBM`'s `(model 'loss x [cond])` so it plugs
directly into `lib/nnlib`'s `Trainer` (`'loss-fn 'model-loss`)."
  (constructor (vf-mod)
    (super 'init vf-mod))
  (method (loss x . rest)
    (if (pair? rest)
        (ebm 'loss x (car rest))
        (ebm 'loss x))))
