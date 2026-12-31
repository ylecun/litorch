;; ============================================================================
;; packages/diffusion/models.scm — DAE, ScoreModel, DDPM/DDIM, EDM, Flow Matching & Consistency
;; ============================================================================

;; ============================================================================
;; 1. Denoising Autoencoder (Special Case of Diffusion / Score EBM!)
;; ============================================================================

(define-class DenoisingAutoencoder (VectorFieldEBM)
  "Denoising Autoencoder (`< VectorFieldEBM < EBM`): the foundational special case of
diffusion & score-based EBMs at a single noise scale `sigma` (or range `(smin smax)`).

Corrupts `x_noisy = x + sigma * eps` and trains `D_theta(x_noisy) ≈ x` (either directly or
residually `x_noisy + net(x_noisy)`). By **Tweedie's formula** (Vincent 2011; Alain & Bengio 2014),
the denoising residual directly estimates the score / negative energy gradient:
  `score(x_noisy, sigma) = (D_theta(x_noisy) - x_noisy) / sigma^2 ≈ -grad_x E_sigma(x_noisy)`
and the denoising energy `E(x) = 0.5 * ||D_theta(x) - x||^2` vanishes on the data manifold!

Usage:
  (define dae (DenoisingAutoencoder (TimeCondMLP 2 'hidden 128) 'sigma 0.15 'residual? #t))
  (define loss (dae 'loss x))
  (define x-hat (dae 'denoise x-noisy))
  (define sc    (dae 'score x-noisy))
  (define samples (dae 'sample '(64 2) 'steps 50))"
  (fields sigma residual? time-conditioned?)

  (constructor (backbone . opts)
    (let* ((cfg (%nn-parse-opts opts '((sigma . 0.1) (residual? . #t) (time-conditioned? . #f)
                                       (cond-drop-prob . 0.0) (device . #f)))))
      (super 'init backbone
             'cond-drop-prob (dict-ref cfg 'cond-drop-prob 0.0)
             'device         (dict-ref cfg 'device #f))
      (setq sigma             (dict-ref cfg 'sigma 0.1)
            residual?         (dict-ref cfg 'residual? #t)
            time-conditioned? (dict-ref cfg 'time-conditioned? #f))))

  (method (%default-sigma)
    (if (pair? sigma) (car sigma) (* 1.0 sigma)))

  (method (%sample-sigma b dev)
    (if (pair? sigma)
        (tensor-exp (%diff-rand-uniform (list b) (log (car sigma)) (log (cadr sigma)) dev))
        (tensor-full (list b) (* 1.0 sigma) 'dtype 'float32 'device dev)))

  (method (denoise x . rest)
    "Denoise `x` -> `x_hat`. Optional `[sigma-val]` and `[cond]`."
    (let* ((sarg   (if (pair? rest) (car rest) #f))
           (sig    (if (and sarg (or (tensor? sarg) (> sarg 0.0))) sarg (self '%default-sigma)))
           (cond-v (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f))
           (raw    (if time-conditioned?
                       (net x sig cond-v)
                       (try (net x sig cond-v) (catch _ (net x))))))
      (if residual? (x 'add raw) raw)))

  (method (score x . rest)
    "Tweedie score: `(D_theta(x) - x) / sigma^2 ≈ -grad_x E_sigma(x)`."
    (let* ((sarg   (if (pair? rest) (car rest) #f))
           (sig    (if (and sarg (or (tensor? sarg) (> sarg 0.0))) sarg (self '%default-sigma)))
           (cond-v (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f))
           (xhat   (self 'denoise x sig cond-v))
           (sb     (%diff-broadcast-like sig x)))
      ((xhat 'sub x) 'div ((sb 'mul sb) 'clamp 1e-8 1e12))))

  (method (vector-field x . rest)
    "Vector field pointing toward the data manifold (`score` via Tweedie)."
    (apply send self 'score x rest))

  (method (energy x . rest)
    "Manifold energy `[B]`: `0.5 * ||D_theta(x) - x||^2` (zero on the data manifold)."
    (let* ((xhat (apply send self 'denoise x rest))
           (diff (xhat 'sub x)))
      ((%diff-sum-sample (diff 'mul diff)) 'mul 0.5)))

  (method (loss x . rest)
    "Denoising MSE loss `E[ ||D_theta(x + sigma*eps) - x||^2 ]`."
    (let* ((cond0   (if (pair? rest) (car rest) #f))
           (cond-v  (%diff-maybe-drop-cond cond0 cond-drop-prob (self 'null-cond-id)))
           (b       (x 'size 0))
           (dev     (x 'device))
           (sig     (self '%sample-sigma b dev))
           (sb      (%diff-broadcast-like sig x))
           (eps     (tensor-randn (x 'shape) 'device dev 'dtype (x 'dtype)))
           (x-noisy (x 'add (sb 'mul eps)))
           (x-hat   (self 'denoise x-noisy sig cond-v))
           (diff    (x-hat 'sub x)))
      ((%diff-reduce-sample (diff 'mul diff)) 'mean)))

  (method (sample shape . opts)
    "Sample from the DAE via walk-jump / Langevin dynamics (`'method 'langevin | 'walk-jump | 'denoise`)."
    (let* ((cfg    (%nn-parse-opts opts '((steps . 40) (step-size . #f) (method . walk-jump)
                                          (cond . #f) (init-std . 1.0) (return-trajectory . #f))))
           (meth   (dict-ref cfg 'method 'walk-jump))
           (nsteps (dict-ref cfg 'steps 40))
           (s0     (self '%default-sigma))
           (lr     (or (dict-ref cfg 'step-size #f) (* 0.25 s0 s0)))
           (cond-v (dict-ref cfg 'cond #f))
           (istd   (dict-ref cfg 'init-std 1.0))
           (rtraj? (dict-ref cfg 'return-trajectory #f)))
      (cond
        ((eq? meth 'denoise)
         ;; Iterated denoising + optional noise injection
         (no-grad
           (let ((x0 ((tensor-randn shape 'device device) 'mul istd)))
             (let loop ((k 0) (x x0) (traj (if rtraj? (list x0) '())))
               (if (>= k nsteps)
                   (if rtraj? (let ((d (make-dict))) (dict-set! d 'y x) (dict-set! d 'trajectory (reverse traj)) d) x)
                   (let ((x1 (self 'denoise x s0 cond-v)))
                     (loop (+ k 1) x1 (if rtraj? (cons x1 traj) traj))))))))
        (else
         ;; Langevin / Walk-Jump MCMC using Tweedie score
         (let* ((y0  ((tensor-randn shape 'device device) 'mul istd))
                (inf (LangevinFieldInfer self 'steps nsteps 'step-size lr 'init-std istd
                                         'return-trajectory rtraj?))
                (res (inf 'infer-multi-info (if cond-v (list cond-v) '()) 'y-init y0))
                ;; Walk-Jump (Saremi & Hyvarinen 2019): finish the smoothed Langevin walk
                ;; with a single empirical-Bayes denoising jump onto the clean data manifold.
                (y1  (if (eq? meth 'walk-jump)
                         (no-grad (self 'denoise (dict-ref res 'y) s0 cond-v))
                         (dict-ref res 'y))))
           (when (and rtraj? (eq? meth 'walk-jump))
             (dict-set! res 'y y1)
             (dict-set! res 'trajectory (append (dict-ref res 'trajectory) (list y1))))
           (if rtraj? res y1)))))))

;; ============================================================================
;; 2. ScoreModel (NCSN / SMLD — Multi-Scale Denoising Score Matching)
;; ============================================================================

(define-class ScoreModel (VectorFieldEBM)
  "Multi-Scale Noise-Conditional Score Network (`NCSN` / `SMLD`, Song & Ermon 2019).
Learns `s_theta(x, sigma) ≈ grad_x log p_sigma(x)` over a geometric noise ladder
`sigma_max -> sigma_min` using scale-invariant `sigma^2`-weighted Denoising Score Matching,
and generates samples via **Annealed Langevin Dynamics** (`LangevinFieldInfer`)."
  (fields sigmas sigma-min sigma-max num-levels)

  (constructor (backbone . opts)
    (let* ((cfg  (%nn-parse-opts opts '((sigma-max . 5.0) (sigma-min . 0.02) (num-levels . 10)
                                        (cond-drop-prob . 0.0) (device . #f))))
           (smax (dict-ref cfg 'sigma-max 5.0))
           (smin (dict-ref cfg 'sigma-min 0.02))
           (nl   (dict-ref cfg 'num-levels 10))
           (dev  (or (dict-ref cfg 'device #f)
                     (and (is-a? backbone Module) (field backbone 'device))
                     'cpu)))
      (super 'init backbone 'cond-drop-prob (dict-ref cfg 'cond-drop-prob 0.0) 'device dev)
      (setq sigma-max  smax
            sigma-min  smin
            num-levels nl
            sigmas     ((geometric-sigma-schedule nl 'sigma-max smax 'sigma-min smin) 'to dev))))

  (method (to! dev)
    (super 'to! dev)
    (setq sigmas (sigmas 'to dev))
    self)

  (method (score x sigma . rest)
    "Predict score `s_theta(x, sigma)` (feeds `log(sigma)` as time embedding to `net`)."
    (let* ((cond-v (if (pair? rest) (car rest) #f))
           (b      (x 'size 0))
           (dev    (x 'device))
           (sv     (%diff-batch-time sigma b dev))
           (lsig   (tensor-log (sv 'clamp 1e-6 1e6))))
      (net x lsig cond-v)))

  (method (vector-field x . rest)
    (let ((sig    (if (and (pair? rest) (car rest)) (car rest) sigma-min))
          (cond-v (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f)))
      (self 'score x sig cond-v)))

  (method (loss x . rest)
    "Multi-scale `sigma^2`-weighted Denoising Score Matching loss."
    (let* ((cond0   (if (pair? rest) (car rest) #f))
           (cond-v  (%diff-maybe-drop-cond cond0 cond-drop-prob (self 'null-cond-id)))
           (b       (x 'size 0))
           (dev     (x 'device))
           (idx     ((tensor-randint 0 num-levels (list b) 'device dev) 'to 'int64))
           (sig     (sigmas 'index-select 0 idx))
           (sb      (%diff-broadcast-like sig x))
           (eps     (tensor-randn (x 'shape) 'device dev 'dtype (x 'dtype)))
           (x-noisy (x 'add (sb 'mul eps)))
           (sc      (self 'score x-noisy sig cond-v))
           (resid   ((sb 'mul sc) 'add eps)))
      (((%diff-reduce-sample (resid 'mul resid)) 'mul 0.5) 'mean)))

  (method (sample shape . opts)
    "Sample via Annealed Langevin Dynamics across the geometric noise ladder."
    (let* ((cfg    (%nn-parse-opts opts '((steps-per-level . 15) (step-size . 2e-5)
                                          (denoise-final? . #t) (cfg-scale . 1.0)
                                          (cond . #f) (return-trajectory . #f))))
           (cond-v (dict-ref cfg 'cond #f))
           (rtraj? (dict-ref cfg 'return-trajectory #f))
           (inf    (LangevinFieldInfer self
                     'sigmas sigmas
                     'steps-per-level (dict-ref cfg 'steps-per-level 15)
                     'step-size       (dict-ref cfg 'step-size 2e-5)
                     'denoise-final?  (dict-ref cfg 'denoise-final? #t)
                     'cfg-scale       (dict-ref cfg 'cfg-scale 1.0)
                     'return-trajectory rtraj?))
           (y0     ((tensor-randn shape 'device device) 'mul sigma-max))
           (res    (inf 'infer-multi-info (if cond-v (list cond-v) '()) 'y-init y0)))
      (if rtraj? res (dict-ref res 'y)))))

;; ============================================================================
;; 3. DDPM & DDIM (`< VectorFieldEBM`) — Discrete VP Diffusion (eps / x0 / v-pred)
;; ============================================================================

(define-class DDPM (VectorFieldEBM)
  "Denoising Diffusion Probabilistic Model (`DDPM`, Ho et al. 2020) & `DDIM` (Song et al. 2020).
Supports:
  - Schedules: `'cosine` (default), `'linear`, `'quadratic`, `'sigmoid`
  - Parameterizations (`'pred-type`): `'eps` (noise), `'x0` (clean data), or `'v` (velocity, Salimans & Ho 2022)
  - Classifier-Free Guidance (`'cond-drop-prob` at train time, `'cfg-scale` at sample time)
  - Samplers: exact ancestral DDPM (`'sampler 'ddpm`) and accelerated DDIM (`'sampler 'ddim`, `'eta 0.0..1.0`)
  - Exact algebraic conversion between `(eps, x0, v, score)` so `(ddpm 'score x t)` works directly!"
  (fields schedule num-steps pred-type clip-x0)

  (constructor (backbone . opts)
    (let* ((cfg (%nn-parse-opts opts '((num-steps . 200) (schedule . cosine) (pred-type . eps)
                                       (beta-start . 1e-4) (beta-end . 0.02)
                                       (clip-x0 . #f) (cond-drop-prob . 0.0) (device . #f))))
           (ns  (dict-ref cfg 'num-steps 200))
           (dev (or (dict-ref cfg 'device #f)
                    (and (is-a? backbone Module) (field backbone 'device))
                    'cpu))
           (sch (if (is-a? (dict-ref cfg 'schedule 'cosine) NoiseSchedule)
                    (dict-ref cfg 'schedule 'cosine)
                    (NoiseSchedule ns
                      'kind       (dict-ref cfg 'schedule 'cosine)
                      'beta-start (dict-ref cfg 'beta-start 1e-4)
                      'beta-end   (dict-ref cfg 'beta-end 0.02)
                      'device     dev))))
      (super 'init backbone 'cond-drop-prob (dict-ref cfg 'cond-drop-prob 0.0) 'device dev)
      (setq schedule  sch
            num-steps (field sch 'num-steps)
            pred-type (dict-ref cfg 'pred-type 'eps)
            clip-x0   (dict-ref cfg 'clip-x0 #f))))

  (method (to! dev)
    (super 'to! dev)
    (schedule 'to! dev)
    self)

  (method (%norm-t t-idx dev)
    ((t-idx 'to 'float32) 'div (* 1.0 (max 1 (- num-steps 1)))))

  (method (q-sample x0 t-idx . rest)
    "Forward diffusion `q(x_t | x_0)`."
    (apply send schedule 'q-sample x0 t-idx rest))

  (method (%predict-eps-and-x0 x-t t-idx cond-v cfg-scale)
    "Predict both `(cons eps-hat x0-hat)` from `x_t` at discrete step `t-idx`, honoring `pred-type` & CFG."
    (let* ((dev   (x-t 'device))
           (tnorm (self '%norm-t t-idx dev))
           (raw   (%diff-cfg-eval (lambda (xx tt cc) (net xx tt cc))
                                  x-t tnorm cond-v cfg-scale))
           (sa    (%diff-extract (field schedule 'sqrt-alphas-cumprod) t-idx x-t))
           (s1m   (%diff-extract (field schedule 'sqrt-one-minus-alphas-cumprod) t-idx x-t)))
      (cond
        ((eq? pred-type 'x0)
         (let* ((x0h (if clip-x0 (raw 'clamp (- clip-x0) clip-x0) raw))
                (eph ((x-t 'sub (sa 'mul x0h)) 'div (s1m 'clamp 1e-6 1e6))))
           (cons eph x0h)))
        ((eq? pred-type 'v)
         ;; x0 = sqrt(ab)*x_t - sqrt(1-ab)*v ; eps = sqrt(ab)*v + sqrt(1-ab)*x_t
         (let* ((x0h0 ((sa 'mul x-t) 'sub (s1m 'mul raw)))
                (x0h  (if clip-x0 (x0h0 'clamp (- clip-x0) clip-x0) x0h0))
                (eph  ((sa 'mul raw) 'add (s1m 'mul x-t))))
           (cons eph x0h)))
        (else ; 'eps
         (let* ((x0h0 ((x-t 'sub (s1m 'mul raw)) 'div (sa 'clamp 1e-6 1e6)))
                (x0h  (if clip-x0 (x0h0 'clamp (- clip-x0) clip-x0) x0h0)))
           (cons raw x0h))))))

  (method (score x-t t-idx . rest)
    "Exact score `grad_{x_t} log p_t(x_t) = -eps_theta(x_t, t) / sqrt(1 - alpha_bar_t)`."
    (let* ((cond-v (if (pair? rest) (car rest) #f))
           (b      (x-t 'size 0))
           (dev    (x-t 'device))
           (ti     (if (tensor? t-idx) (t-idx 'to 'int64)
                       (tensor-full (list b) (inexact->exact (round t-idx)) 'dtype 'int64 'device dev)))
           (epx    (self '%predict-eps-and-x0 x-t ti cond-v 1.0))
           (s1m    (%diff-extract (field schedule 'sqrt-one-minus-alphas-cumprod) ti x-t)))
      (((car epx) 'neg) 'div (s1m 'clamp 1e-6 1e6))))

  (method (denoise x-t t-idx . rest)
    "Predict clean `x_0` from `x_t` at step `t-idx`."
    (let* ((cond-v (if (pair? rest) (car rest) #f))
           (b      (x-t 'size 0))
           (dev    (x-t 'device))
           (ti     (if (tensor? t-idx) (t-idx 'to 'int64)
                       (tensor-full (list b) (inexact->exact (round t-idx)) 'dtype 'int64 'device dev))))
      (cdr (self '%predict-eps-and-x0 x-t ti cond-v 1.0))))

  (method (vector-field x . rest)
    (let ((ti     (if (and (pair? rest) (car rest)) (car rest) 0))
          (cond-v (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f)))
      (self 'score x ti cond-v)))

  (method (loss x0 . rest)
    "DDPM training loss (MSE on `'eps`, `'x0`, or `'v` target)."
    (let* ((cond0  (if (pair? rest) (car rest) #f))
           (cond-v (%diff-maybe-drop-cond cond0 cond-drop-prob (self 'null-cond-id)))
           (b      (x0 'size 0))
           (dev    (x0 'device))
           (t-idx  (tensor-randint 0 num-steps (list b) 'device dev))
           (eps    (tensor-randn (x0 'shape) 'device dev 'dtype (x0 'dtype)))
           (x-t    (schedule 'q-sample x0 t-idx eps))
           (pred   (net x-t (self '%norm-t t-idx dev) cond-v))
           (target (cond
                     ((eq? pred-type 'x0) x0)
                     ((eq? pred-type 'v)
                      (let ((sa  (%diff-extract (field schedule 'sqrt-alphas-cumprod) t-idx x0))
                            (s1m (%diff-extract (field schedule 'sqrt-one-minus-alphas-cumprod) t-idx x0)))
                        ((sa 'mul eps) 'sub (s1m 'mul x0))))
                     (else eps)))
           (diff   (pred 'sub target)))
      ((%diff-reduce-sample (diff 'mul diff)) 'mean)))

  (method (sample-ddpm shape . opts)
    "Exact ancestral DDPM reverse sampling `x_T -> x_0`."
    (let* ((cfg    (%nn-parse-opts opts '((cond . #f) (cfg-scale . 1.0) (return-trajectory . #f))))
           (cond-v (dict-ref cfg 'cond #f))
           (wcfg   (dict-ref cfg 'cfg-scale 1.0))
           (rtraj? (dict-ref cfg 'return-trajectory #f))
           (b      (car shape)))
      (no-grad
        (let* ((x0   (tensor-randn shape 'device device))
               (traj (if rtraj? (list x0) '())))
          (let loop ((t (- num-steps 1)) (x x0))
            (if (< t 0)
                (if rtraj?
                    (let ((d (make-dict))) (dict-set! d 'y x) (dict-set! d 'trajectory (reverse traj)) d)
                    x)
                (let* ((ti   (tensor-full (list b) t 'dtype 'int64 'device device))
                       (epx  (self '%predict-eps-and-x0 x ti cond-v wcfg))
                       (x0h  (cdr epx))
                       (c1   (%diff-extract (field schedule 'posterior-mean-coef1) ti x))
                       (c2   (%diff-extract (field schedule 'posterior-mean-coef2) ti x))
                       (mean ((c1 'mul x0h) 'add (c2 'mul x)))
                       (x-prev
                        (if (= t 0)
                            mean
                            (let* ((logv (%diff-extract (field schedule 'posterior-log-variance-clipped) ti x))
                                   (z    (tensor-randn shape 'device device)))
                              (mean 'add ((tensor-exp (logv 'mul 0.5)) 'mul z))))))
                  (when rtraj? (set! traj (cons x-prev traj)))
                  (loop (- t 1) x-prev))))))))

  (method (sample-ddim shape . opts)
    "Accelerated DDIM sampling (Song et al. 2020) in `steps` evaluations (`eta = 0.0` deterministic ODE, `eta = 1.0` stochastic)."
    (let* ((cfg    (%nn-parse-opts opts '((steps . 40) (eta . 0.0) (cond . #f)
                                          (cfg-scale . 1.0) (return-trajectory . #f))))
           (n-sub  (min num-steps (dict-ref cfg 'steps 40)))
           (eta    (dict-ref cfg 'eta 0.0))
           (cond-v (dict-ref cfg 'cond #f))
           (wcfg   (dict-ref cfg 'cfg-scale 1.0))
           (rtraj? (dict-ref cfg 'return-trajectory #f))
           (b      (car shape))
           (ts-raw ((tensor-linspace (- num-steps 1.0) 0.0 n-sub 'dtype 'float64) '->list))
           (t-seq  (map (lambda (v) (inexact->exact (round v))) ts-raw))
           (ab-all (field schedule 'alphas-cumprod)))
      (no-grad
        (let* ((x0   (tensor-randn shape 'device device))
               (traj (if rtraj? (list x0) '())))
          (let loop ((xs t-seq) (x x0))
            (if (null? xs)
                (if rtraj?
                    (let ((d (make-dict))) (dict-set! d 'y x) (dict-set! d 'trajectory (reverse traj)) d)
                    x)
                (let* ((t      (car xs))
                       (t-prev (if (pair? (cdr xs)) (cadr xs) -1))
                       (ti     (tensor-full (list b) t 'dtype 'int64 'device device))
                       (epx    (self '%predict-eps-and-x0 x ti cond-v wcfg))
                       (eph    (car epx))
                       (x0h    (cdr epx))
                       (ab-t   ((ab-all 'select 0 t) 'item))
                       (ab-p   (if (>= t-prev 0) ((ab-all 'select 0 t-prev) 'item) 1.0))
                       (sig    (if (or (<= eta 0.0) (< t-prev 0))
                                   0.0
                                   (* eta (sqrt (max 0.0 (* (/ (- 1.0 ab-p) (max 1e-8 (- 1.0 ab-t)))
                                                            (- 1.0 (/ ab-t (max 1e-8 ab-p)))))))))
                       (dir-c  (sqrt (max 0.0 (- 1.0 ab-p (* sig sig)))))
                       (mean   ((x0h 'mul (sqrt ab-p)) 'add (eph 'mul dir-c)))
                       (x-next (if (> sig 0.0)
                                   (mean 'add ((tensor-randn shape 'device device) 'mul sig))
                                   mean)))
                  (when rtraj? (set! traj (cons x-next traj)))
                  (loop (cdr xs) x-next))))))))

  (method (sample shape . opts)
    "Sample from `DDPM` (defaults to `'sampler 'ddim` when `'steps` < `num-steps`, else `'ddpm`)."
    (let* ((cfg (%nn-parse-opts opts '((sampler . auto) (steps . #f) (eta . 0.0)
                                       (cond . #f) (cfg-scale . 1.0) (return-trajectory . #f))))
           (s   (dict-ref cfg 'sampler 'auto))
           (st  (dict-ref cfg 'steps #f)))
      (if (or (eq? s 'ddim) (and (eq? s 'auto) st (< st num-steps)))
          (self 'sample-ddim shape
                'steps             (or st (min 50 num-steps))
                'eta               (dict-ref cfg 'eta 0.0)
                'cond              (dict-ref cfg 'cond #f)
                'cfg-scale         (dict-ref cfg 'cfg-scale 1.0)
                'return-trajectory (dict-ref cfg 'return-trajectory #f))
          (self 'sample-ddpm shape
                'cond              (dict-ref cfg 'cond #f)
                'cfg-scale         (dict-ref cfg 'cfg-scale 1.0)
                'return-trajectory (dict-ref cfg 'return-trajectory #f))))))

(define-class DDIMInfer (Inferencer)
  "DDIM accelerated reverse-diffusion `Inferencer` wrapping any `DDPM` model."
  (fields (steps 40) (eta 0.0) (cfg-scale 1.0) (y-shape #f) (return-trajectory #f))

  (constructor args
    (let* ((sp   (%ebm-split-ebm-and-opts args))
           (e    (car sp))
           (opts (cdr sp))
           (cfg  (%nn-parse-opts opts '((steps . 40) (eta . 0.0) (cfg-scale . 1.0)
                                        (y-shape . #f) (return-trajectory . #f)))))
      (super 'init e)
      (setq steps             (dict-ref cfg 'steps 40)
            eta               (dict-ref cfg 'eta 0.0)
            cfg-scale         (dict-ref cfg 'cfg-scale 1.0)
            y-shape           (dict-ref cfg 'y-shape #f)
            return-trajectory (dict-ref cfg 'return-trajectory #f))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg    (%nn-parse-opts opts (list (cons 'steps steps) (cons 'eta eta)
                                              (cons 'cfg-scale cfg-scale) (cons 'y-shape y-shape)
                                              (cons 'return-trajectory return-trajectory))))
           (cond-v (if (pair? obs-list) (car obs-list) #f))
           (sh     (dict-ref cfg 'y-shape y-shape))
           (full   (if (and cond-v (tensor? cond-v)) (cons (cond-v 'size 0) sh) sh))
           (rtraj? (dict-ref cfg 'return-trajectory return-trajectory))
           (out    (ebm 'sample-ddim full
                        'steps             (dict-ref cfg 'steps steps)
                        'eta               (dict-ref cfg 'eta eta)
                        'cond              cond-v
                        'cfg-scale         (dict-ref cfg 'cfg-scale cfg-scale)
                        'return-trajectory rtraj?)))
      (if (dict? out)
          out
          (let ((d (make-dict)))
            (dict-set! d 'y out)
            (dict-set! d 'energy (ebm 'energy out 0 cond-v))
            d)))))

;; ============================================================================
;; 4. EDMDiffusion (`< VectorFieldEBM`) — Karras et al. (2022) Preconditioning + Heun
;; ============================================================================

(define-class EDMDiffusion (VectorFieldEBM)
  "Elucidating the Design Space of Diffusion Models (`EDM`, Karras et al. 2022).
Uses exact EDM preconditioning:
  `D_theta(x; sigma) = c_skip(sigma) * x + c_out(sigma) * F_theta(c_in(sigma) * x; c_noise(sigma))`
trained with log-normal noise distribution `ln(sigma) ~ N(P_mean, P_std^2)` and loss weight
`lambda(sigma) = (sigma^2 + sigma_data^2) / (sigma * sigma_data)^2`, sampled with the
2nd-order **Heun ODE / stochastic churn** solver over the Karras `rho`-schedule."
  (fields sigma-data sigma-min sigma-max rho p-mean p-std)

  (constructor (backbone . opts)
    (let* ((cfg (%nn-parse-opts opts '((sigma-data . 0.5) (sigma-min . 0.002) (sigma-max . 10.0)
                                       (rho . 7.0) (p-mean . -1.2) (p-std . 1.2)
                                       (cond-drop-prob . 0.0) (device . #f)))))
      (super 'init backbone 'cond-drop-prob (dict-ref cfg 'cond-drop-prob 0.0)
             'device (dict-ref cfg 'device #f))
      (setq sigma-data (dict-ref cfg 'sigma-data 0.5)
            sigma-min  (dict-ref cfg 'sigma-min 0.002)
            sigma-max  (dict-ref cfg 'sigma-max 10.0)
            rho        (dict-ref cfg 'rho 7.0)
            p-mean     (dict-ref cfg 'p-mean -1.2)
            p-std      (dict-ref cfg 'p-std 1.2))))

  (method (denoise x sigma . rest)
    "EDM preconditioned denoiser `D_theta(x; sigma)`."
    (let* ((cond-v (if (pair? rest) (car rest) #f))
           (b      (x 'size 0))
           (dev    (x 'device))
           (sv     (%diff-batch-time sigma b dev))
           (sb     (%diff-broadcast-like sv x))
           (sd2    (* sigma-data sigma-data))
           (s2     (sb 'mul sb))
           (denom  (s2 'add sd2))
           (c-skip ((tensor sd2 'device dev 'dtype (x 'dtype)) 'div denom))
           (c-out  ((sb 'mul sigma-data) 'div (tensor-sqrt denom)))
           (c-in   ((tensor 1.0 'device dev 'dtype (x 'dtype)) 'div (tensor-sqrt denom)))
           (c-noi  ((tensor-log (sv 'clamp 1e-6 1e6)) 'mul 0.25))
           (fx     (net (c-in 'mul x) c-noi cond-v)))
      ((c-skip 'mul x) 'add (c-out 'mul fx))))

  (method (score x sigma . rest)
    "Exact EDM score `(D_theta(x; sigma) - x) / sigma^2`."
    (let* ((cond-v (if (pair? rest) (car rest) #f))
           (d      (self 'denoise x sigma cond-v))
           (sb     (%diff-broadcast-like sigma x)))
      ((d 'sub x) 'div ((sb 'mul sb) 'clamp 1e-10 1e12))))

  (method (vector-field x . rest)
    (let ((sig    (if (and (pair? rest) (car rest)) (car rest) sigma-min))
          (cond-v (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f)))
      (self 'score x sig cond-v)))

  (method (loss x0 . rest)
    "EDM weighted denoising loss with log-normal noise distribution."
    (let* ((cond0   (if (pair? rest) (car rest) #f))
           (cond-v  (%diff-maybe-drop-cond cond0 cond-drop-prob (self 'null-cond-id)))
           (b       (x0 'size 0))
           (dev     (x0 'device))
           (sig     (tensor-exp (((tensor-randn (list b) 'device dev) 'mul p-std) 'add p-mean)))
           (sb      (%diff-broadcast-like sig x0))
           (eps     (tensor-randn (x0 'shape) 'device dev 'dtype (x0 'dtype)))
           (x-noisy (x0 'add (sb 'mul eps)))
           (d-hat   (self 'denoise x-noisy sig cond-v))
           (sd2     (* sigma-data sigma-data))
           (s2      (sig 'mul sig))
           (w       ((s2 'add sd2) 'div ((s2 'mul sd2) 'clamp 1e-8 1e12)))
           (diff    (d-hat 'sub x0))
           (mse     (%diff-reduce-sample (diff 'mul diff))))
      ((w 'mul mse) 'mean)))

  (method (sample shape . opts)
    "EDM 2nd-order Heun deterministic (or stochastic churn) sampler on Karras `rho`-schedule."
    (let* ((cfg    (%nn-parse-opts opts '((steps . 25) (s-churn . 0.0) (cond . #f)
                                          (cfg-scale . 1.0) (return-trajectory . #f))))
           (nsteps (dict-ref cfg 'steps 25))
           (schurn (dict-ref cfg 's-churn 0.0))
           (cond-v (dict-ref cfg 'cond #f))
           (wcfg   (dict-ref cfg 'cfg-scale 1.0))
           (rtraj? (dict-ref cfg 'return-trajectory #f))
           (sigs   (((karras-sigma-schedule nsteps 'sigma-min sigma-min 'sigma-max sigma-max 'rho rho 'append-zero? #t) 'to 'cpu) '->list))
           (den-fn (lambda (xx ss cc) (self 'denoise xx ss cc))))
      (no-grad
        (let* ((x0   ((tensor-randn shape 'device device) 'mul (car sigs)))
               (traj (if rtraj? (list x0) '())))
          (let loop ((i 0) (x x0))
            (if (>= i nsteps)
                (if rtraj? (let ((d (make-dict))) (dict-set! d 'y x) (dict-set! d 'trajectory (reverse traj)) d) x)
                (let* ((t-cur  (list-ref sigs i))
                       (t-next (list-ref sigs (+ i 1)))
                       (gamma  (if (> schurn 0.0) (min (/ schurn (* 1.0 nsteps)) (- (sqrt 2.0) 1.0)) 0.0))
                       (t-hat  (* t-cur (+ 1.0 gamma)))
                       (x-hat  (if (> gamma 0.0)
                                   (x 'add ((tensor-randn shape 'device device) 'mul (sqrt (max 0.0 (- (* t-hat t-hat) (* t-cur t-cur))))))
                                   x))
                       (d0     (%diff-cfg-eval den-fn x-hat t-hat cond-v wcfg))
                       (slope0 ((x-hat 'sub d0) 'div (max t-hat 1e-8)))
                       (x-eu   (x-hat 'add (slope0 'mul (- t-next t-hat))))
                       (x-next (if (> t-next 0.0)
                                   (let* ((d1     (%diff-cfg-eval den-fn x-eu t-next cond-v wcfg))
                                          (slope1 ((x-eu 'sub d1) 'div (max t-next 1e-8))))
                                     (x-hat 'add ((slope0 'add slope1) 'mul (* 0.5 (- t-next t-hat)))))
                                   x-eu)))
                  (when rtraj? (set! traj (cons x-next traj)))
                  (loop (+ i 1) x-next)))))))))

;; ============================================================================
;; 5. FlowMatching (`< VectorFieldEBM`) — Rectified Flow, OT-CFM & Interpolants
;; ============================================================================

(define (%diff-minibatch-ot-pair x0 x1)
  "Pair noise batch `x0` `[B, ...]` with data batch `x1` `[B, ...]` via greedy min-cost
Euclidean matching (fast minibatch Optimal Transport Coupling for OT-CFM straight paths!)."
  (let* ((b   (x0 'size 0))
         (dev (x0 'device))
         (f0  (x0 'reshape (list b -1)))
         (f1  (x1 'reshape (list b -1)))
         ;; Pairwise squared distance matrix [B, B]
         (n0  (((f0 'mul f0) 'sum 1) 'unsqueeze 1))
         (n1  (((f1 'mul f1) 'sum 1) 'unsqueeze 0))
         (cmat (((n0 'add n1) 'sub ((f0 'matmul (f1 't)) 'mul 2.0)) 'to 'cpu))
         (rows (cmat '->list))
         (used (make-vector b #f))
         (perm (make-vector b 0)))
    ;; Greedy lowest-cost assignment (for each x1[j], pick closest unused x0[i])
    (for (j 0 (- b 1))
      (let ((best-i -1) (best-c 1e30))
        (for (i 0 (- b 1))
          (unless (vector-ref used i)
            (let ((cij (list-ref (list-ref rows i) j)))
              (when (< cij best-c)
                (set! best-c cij)
                (set! best-i i)))))
        (vector-set! used best-i #t)
        (vector-set! perm j best-i)))
    (let* ((idx-lst (let loop ((k 0) (acc '()))
                      (if (>= k b) (reverse acc) (loop (+ k 1) (cons (vector-ref perm k) acc)))))
           (idx-t   (tensor idx-lst 'dtype 'int64 'device dev)))
      (x0 'index-select 0 idx-t))))

(define-class FlowMatching (VectorFieldEBM)
  "Conditional Flow Matching, Rectified Flow & Stochastic Interpolants (`< VectorFieldEBM < EBM`).
(Lipman et al. 2023; Liu et al. 2023; Albergo & Vanden-Eijnden 2023; Tong et al. 2023)

Learns the time-dependent velocity vector field `v_theta(x_t, t, cond) ≈ dx_t/dt` transporting
base noise `x_0 ~ N(0, I)` at `t = 0` to data `x_1 ~ p_data` at `t = 1`.

Supported paths (`'path`):
  - `'linear` / `'rectified` (default): `x_t = (1 - t) x_0 + t x_1`, target `u_t = x_1 - x_0`
  - `'ot-cfm`: Minibatch Optimal Transport coupling `(x_0*, x_1)` + linear straight paths!
  - `'trig` / `'cosine`: `x_t = cos(pi/2 t) x_0 + sin(pi/2 t) x_1`, `u_t = pi/2 (cos(pi/2 t) x_1 - sin(pi/2 t) x_0)`
  - `'vp`: Variance-Preserving trigonometric/Gaussian path `alpha_t = sin(pi/2 t), sigma_t = cos(pi/2 t)`

Also supports:
  - Classifier-Free Guidance (`'cond-drop-prob`, `'cfg-scale`)
  - **Reflow / Rectification** (`(fm 'reflow-pairs n shape)` + `(fm 'loss-paired z0 x1)`) for 1-4 step sampling!
  - ODE sampling via `FlowODEInfer` (`'euler`, `'midpoint`, `'heun`, `'rk4`)
  - Exact / Hutchinson divergence log-likelihood (`(fm 'log-prob x1 ['steps 20])`)!"
  (fields path sigma-min)

  (constructor (backbone . opts)
    (let* ((cfg (%nn-parse-opts opts '((path . linear) (sigma-min . 1e-4)
                                       (cond-drop-prob . 0.0) (device . #f)))))
      (super 'init backbone 'cond-drop-prob (dict-ref cfg 'cond-drop-prob 0.0)
             'device (dict-ref cfg 'device #f))
      (setq path      (dict-ref cfg 'path 'linear)
            sigma-min (dict-ref cfg 'sigma-min 1e-4))))

  (method (velocity x t . rest)
    "Predict ODE velocity field `v_theta(x, t, [cond])`."
    (let ((cond-v (if (pair? rest) (car rest) #f)))
      (net x t cond-v)))

  (method (vector-field x . rest)
    (let ((t      (if (and (pair? rest) (car rest)) (car rest) 0.5))
          (cond-v (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f)))
      (self 'velocity x t cond-v)))

  (method (score x t . rest)
    "Exact linear-path score conversion from velocity:
  `score(x_t, t) = (t * v_theta(x_t, t) - x_t) / (1 - t)` (for linear/rectified paths)."
    (let* ((cond-v (if (pair? rest) (car rest) #f))
           (v      (self 'velocity x t cond-v))
           (tb     (%diff-broadcast-like t x))
           (one    (tensor 1.0 'device (x 'device) 'dtype (x 'dtype)))
           (omt    ((one 'sub tb) 'clamp 1e-4 1.0)))
      (((tb 'mul v) 'sub x) 'div omt)))

  (method (denoise x t . rest)
    "One-step Euler projection to `t = 1`: `x_1_hat = x_t + (1 - t) * v_theta(x_t, t)`."
    (let* ((cond-v (if (pair? rest) (car rest) #f))
           (v      (self 'velocity x t cond-v))
           (tb     (%diff-broadcast-like t x))
           (one    (tensor 1.0 'device (x 'device) 'dtype (x 'dtype))))
      (x 'add ((one 'sub tb) 'mul v))))

  (method (%interpolate x0 x1 t)
    "Compute `(cons x_t target_u_t)` for the configured interpolant path."
    (let ((tb (%diff-broadcast-like t x1))
          (one (tensor 1.0 'device (x1 'device) 'dtype (x1 'dtype))))
      (cond
        ((or (eq? path 'trig) (eq? path 'cosine) (eq? path 'vp))
         (let* ((half-pi (* 0.5 3.141592653589793))
                (ang     (tb 'mul half-pi))
                (ca      (tensor-cos ang))
                (sa      (tensor-sin ang))
                (xt      ((ca 'mul x0) 'add (sa 'mul x1)))
                (ut      (((ca 'mul x1) 'sub (sa 'mul x0)) 'mul half-pi)))
           (cons xt ut)))
        (else
         ;; Linear / Rectified Flow / OT-CFM: x_t = (1 - (1 - sigma_min)*t)*x0 + t*x1
         (let* ((om  (one 'sub (tb 'mul (- 1.0 sigma-min))))
                (xt  ((om 'mul x0) 'add (tb 'mul x1)))
                (ut  (x1 'sub (x0 'mul (- 1.0 sigma-min)))))
           (cons xt ut))))))

  (method (loss-paired x0 x1 . rest)
    "Flow Matching MSE loss on explicit `(x0, x1)` pairs (used for standard CFM and Reflow!)."
    (let* ((cond0  (if (pair? rest) (car rest) #f))
           (cond-v (%diff-maybe-drop-cond cond0 cond-drop-prob (self 'null-cond-id)))
           (b      (x1 'size 0))
           (dev    (x1 'device))
           (t      (tensor-rand (list b) 'dtype 'float32 'device dev))
           (xu     (self '%interpolate x0 x1 t))
           (xt     (car xu))
           (ut     (cdr xu))
           (vt     (self 'velocity xt t cond-v))
           (diff   (vt 'sub ut)))
      ((%diff-reduce-sample (diff 'mul diff)) 'mean)))

  (method (loss x1 . rest)
    "Conditional Flow Matching loss (automatically applies minibatch OT coupling when `'path 'ot-cfm`)."
    (let* ((cond0 (if (pair? rest) (car rest) #f))
           (dev   (x1 'device))
           (x0raw (tensor-randn (x1 'shape) 'device dev 'dtype (x1 'dtype)))
           (x0    (if (eq? path 'ot-cfm)
                      (%diff-minibatch-ot-pair x0raw x1)
                      x0raw)))
      (self 'loss-paired x0 x1 cond0)))

  (method (sample shape . opts)
    "Sample `x_1` by integrating `dx/dt = v_theta(x, t)` from `t = 0` to `t = 1` via `FlowODEInfer`."
    (let* ((cfg    (%nn-parse-opts opts '((steps . 30) (solver . heun) (cond . #f)
                                          (cfg-scale . 1.0) (z0 . #f) (return-trajectory . #f))))
           (cond-v (dict-ref cfg 'cond #f))
           (rtraj? (dict-ref cfg 'return-trajectory #f))
           (z0     (dict-ref cfg 'z0 #f))
           (inf    (FlowODEInfer self
                     'steps             (dict-ref cfg 'steps 30)
                     'solver            (dict-ref cfg 'solver 'heun)
                     't-start           0.0
                     't-end             1.0
                     'cfg-scale         (dict-ref cfg 'cfg-scale 1.0)
                     'return-trajectory rtraj?))
           (y0     (or z0 (tensor-randn shape 'device device)))
           (res    (inf 'infer-multi-info (if cond-v (list cond-v) '()) 'y-init y0)))
      (if rtraj? res (dict-ref res 'y))))

  (method (reflow-pairs shape . opts)
    "Generate coupled `(cons z0 x1)` pairs from the current flow for 2-Rectified Flow (Reflow) straightening."
    (let* ((z0 (tensor-randn shape 'device device))
           (x1 (apply send self 'sample shape 'z0 z0 opts)))
      (cons z0 x1)))

  (method (log-prob x1 . opts)
    "Estimate exact/Hutchinson log-likelihood `log p_1(x_1)` `[B]` via Instantaneous Change of Variables
by integrating backward `t = 1 -> 0`."
    (let* ((cfg    (%nn-parse-opts opts '((steps . 20) (cond . #f) (n-proj . 1))))
           (nsteps (dict-ref cfg 'steps 20))
           (cond-v (dict-ref cfg 'cond #f))
           (nproj  (dict-ref cfg 'n-proj 1))
           (dt     (/ -1.0 (* 1.0 nsteps)))
           (b      (x1 'size 0))
           (dev    (x1 'device))
           (dtp    (x1 'dtype))
           (dim    (quotient (x1 'numel) b))
           (x      (x1 'detach))
           (dlogp  (tensor-zeros (list b) 'device dev 'dtype dtp)))
      (enable-grad
        (for (k 0 (- nsteps 1))
          (let* ((tk  (+ 1.0 (* k dt)))
                 (xg  (tensor-requires-grad! ((x 'detach) 'clone) #t))
                 (v   (self 'velocity xg tk cond-v))
                 (div-acc (tensor-zeros (list b) 'device dev 'dtype dtp)))
            (for (_p 1 nproj)
              (let* ((eps (tensor-randn (x 'shape) 'device dev 'dtype dtp))
                     (ev  ((v 'mul eps) 'sum))
                     (g   ((car (autograd-grad (list ev) (list xg) '() #t #f)) 'detach)))
                (set! div-acc (div-acc 'add (%diff-sum-sample (g 'mul eps))))))
            (let ((div (div-acc 'div (* 1.0 nproj))))
              (set! x     ((x 'detach) 'add ((v 'detach) 'mul dt)))
              (set! dlogp (dlogp 'sub (div 'mul dt)))))))
      ;; Base standard normal log p_0(x_0) = -0.5 * (||x_0||^2 + d * log(2*pi))
      (let* ((log2pi (log (* 2.0 3.141592653589793)))
             (logp0  (((%diff-sum-sample (x 'mul x)) 'add (* dim log2pi)) 'mul -0.5)))
        (logp0 'sub dlogp)))))

;; ============================================================================
;; 6. ConsistencyModel (`< VectorFieldEBM`) — 1-Step & Multistep Generation
;; ============================================================================

(define-class ConsistencyModel (VectorFieldEBM)
  "Consistency Model (`< VectorFieldEBM < EBM`, Song et al. 2023) enabling **1-step** and
few-step generation!

Enforces the exact boundary condition `f_theta(x, sigma_min) = x` via skip/out preconditioning:
  `f_theta(x, sigma) = c_skip(sigma) * x + c_out(sigma) * F_theta(x, c_noise(sigma))`
where `c_skip(sigma_min) = 1` and `c_out(sigma_min) = 0`.

Trains via **Consistency Training (CT)** without a pretrained teacher: minimizes the distance
between `f_theta(x + sigma_{n+1} * eps, sigma_{n+1})` and the stop-grad EMA target
`f_{theta^-}(x + sigma_n * eps, sigma_n)` across adjacent Karras noise levels."
  (fields sigma-min sigma-max sigma-data rho num-scales ema)

  (constructor (backbone . opts)
    (let* ((cfg (%nn-parse-opts opts '((sigma-min . 0.002) (sigma-max . 5.0) (sigma-data . 0.5)
                                       (rho . 7.0) (num-scales . 18) (ema-decay . 0.99)
                                       (cond-drop-prob . 0.0) (device . #f)))))
      (super 'init backbone 'cond-drop-prob (dict-ref cfg 'cond-drop-prob 0.0)
             'device (dict-ref cfg 'device #f))
      (setq sigma-min  (dict-ref cfg 'sigma-min 0.002)
            sigma-max  (dict-ref cfg 'sigma-max 5.0)
            sigma-data (dict-ref cfg 'sigma-data 0.5)
            rho        (dict-ref cfg 'rho 7.0)
            num-scales (dict-ref cfg 'num-scales 18)
            ema        (EMAWeights backbone 'decay (dict-ref cfg 'ema-decay 0.99)))))

  (method (update-target!)
    "Update EMA target parameters (call after each optimizer step during Consistency Training)."
    (ema 'update!)
    self)

  (method (to! dev)
    "Move the consistency network and its EMA shadow weights to `dev`."
    (super 'to! dev)
    (ema 'to! dev)
    self)

  (method (denoise x sigma . rest)
    "Boundary-conditioned consistency map `f_theta(x, sigma) -> x_0` with `f_theta(x, sigma_min) == x`."
    (let* ((cond-v (if (pair? rest) (car rest) #f))
           (b      (x 'size 0))
           (dev    (x 'device))
           (sv     (%diff-batch-time sigma b dev))
           (sb     (%diff-broadcast-like sv x))
           (sd2    (* sigma-data sigma-data))
           (ds     ((sb 'sub sigma-min) 'clamp 0.0 1e12))
           (denom  ((ds 'mul ds) 'add sd2))
           (c-skip ((tensor sd2 'device dev 'dtype (x 'dtype)) 'div denom))
           (c-out  ((ds 'mul sigma-data) 'div (tensor-sqrt denom)))
           (c-noi  ((tensor-log (sv 'clamp 1e-6 1e6)) 'mul 0.25))
           (fx     (net x c-noi cond-v)))
      ((c-skip 'mul x) 'add (c-out 'mul fx))))

  (method (score x sigma . rest)
    (let* ((cond-v (if (pair? rest) (car rest) #f))
           (d      (self 'denoise x sigma cond-v))
           (sb     (%diff-broadcast-like sigma x)))
      ((d 'sub x) 'div ((sb 'mul sb) 'clamp 1e-10 1e12))))

  (method (vector-field x . rest)
    (let ((sig    (if (and (pair? rest) (car rest)) (car rest) sigma-max))
          (cond-v (if (and (pair? rest) (pair? (cdr rest))) (cadr rest) #f)))
      (self 'score x sig cond-v)))

  (method (loss x0 . rest)
    "Consistency Training (CT) loss between adjacent Karras noise levels `(sigma_n, sigma_{n+1})`."
    (let* ((cond0  (if (pair? rest) (car rest) #f))
           (cond-v (%diff-maybe-drop-cond cond0 cond-drop-prob (self 'null-cond-id)))
           (b      (x0 'size 0))
           (dev    (x0 'device))
           (sigs   ((karras-sigma-schedule num-scales 'sigma-min sigma-min 'sigma-max sigma-max
                                           'rho rho 'append-zero? #f) 'to dev))
           ;; sigs is descending: sigs[0]=sigma_max .. sigs[N-1]=sigma_min
           (idx    ((tensor-randint 0 (- num-scales 1) (list b) 'device dev) 'to 'int64))
           (sig-hi (sigs 'index-select 0 idx))
           (sig-lo (sigs 'index-select 0 ((idx 'add 1) 'to 'int64)))
           (eps    (tensor-randn (x0 'shape) 'device dev 'dtype (x0 'dtype)))
           (x-hi   (x0 'add ((%diff-broadcast-like sig-hi x0) 'mul eps)))
           (x-lo   (x0 'add ((%diff-broadcast-like sig-lo x0) 'mul eps)))
           ;; Compute EMA target FIRST so `with-ema`'s in-place weight swap does not
           ;; bump version counters of parameters saved by `f-hi`'s autograd graph.
           (f-lo   (no-grad (ema 'with-ema (lambda () (self 'denoise x-lo sig-lo cond-v)))))
           (f-hi   (self 'denoise x-hi sig-hi cond-v))
           (diff   (f-hi 'sub (f-lo 'detach))))
      ;; Pseudo-Huber / MSE loss
      ((%diff-reduce-sample (diff 'mul diff)) 'mean)))

  (method (sample shape . opts)
    "1-step (`'steps 1`) or multistep (`'steps 2..8`) Consistency Sampling."
    (let* ((cfg    (%nn-parse-opts opts '((steps . 1) (cond . #f) (use-ema? . #t) (return-trajectory . #f))))
           (nsteps (max 1 (dict-ref cfg 'steps 1)))
           (cond-v (dict-ref cfg 'cond #f))
           (uema?  (dict-ref cfg 'use-ema? #t))
           (rtraj? (dict-ref cfg 'return-trajectory #f))
           (run-fn
            (lambda ()
              (no-grad
                (let* ((z0   ((tensor-randn shape 'device device) 'mul sigma-max))
                       (x    (self 'denoise z0 sigma-max cond-v))
                       (traj (if rtraj? (list z0 x) '())))
                  (when (> nsteps 1)
                    (let ((sigs (((karras-sigma-schedule nsteps 'sigma-min sigma-min 'sigma-max sigma-max
                                                         'rho rho 'append-zero? #f) 'to 'cpu) '->list)))
                      (for-each
                        (lambda (sig)
                          (when (> sig sigma-min)
                            (let* ((nstd (sqrt (max 0.0 (- (* sig sig) (* sigma-min sigma-min)))))
                                   (xn   (x 'add ((tensor-randn shape 'device device) 'mul nstd))))
                              (set! x (self 'denoise xn sig cond-v))
                              (when rtraj? (set! traj (cons x traj))))))
                        (cdr sigs))))
                  (if rtraj?
                      (let ((d (make-dict))) (dict-set! d 'y x) (dict-set! d 'trajectory (reverse traj)) d)
                      x))))))
      (if uema? (ema 'with-ema run-fn) (run-fn)))))
