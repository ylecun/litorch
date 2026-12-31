;; ============================================================================
;; packages/diffusion/schedules.scm — Noise Schedules, Broadcasting & EMA
;; ============================================================================

;; ---- Tensor Broadcasting & Math Helpers ----

(define (%diff-broadcast-like v target)
  "Reshape a 1D `[B]` (or scalar) tensor `v` to `[B, 1, 1, ...]` matching `target`'s ndim and device/dtype."
  (let* ((dev (target 'device))
         (dt  (target 'dtype))
         (nd  (target 'ndim))
         (t0  (cond ((tensor? v) ((v 'to dev) 'to dt))
                    ((number? v) (tensor v 'device dev 'dtype dt))
                    (else (error "%diff-broadcast-like: expected tensor or number, got" v)))))
    (cond
      ((= (t0 'ndim) 0) t0)
      ((= (t0 'ndim) nd) t0)
      ((= (t0 'ndim) 1)
       (let ((sh (cons (t0 'size 0)
                       (let loop ((k (- nd 1)) (acc '()))
                         (if (<= k 0) acc (loop (- k 1) (cons 1 acc)))))))
         (t0 'reshape sh)))
      (else t0))))

(define (%diff-batch-time t batch-size dev)
  "Normalize scalar or `[B]` time/sigma into a `[B]` float32 tensor on `dev`."
  (cond
    ((tensor? t)
     (let ((t1 ((t 'to dev) 'to 'float32)))
       (if (= (t1 'ndim) 0)
           (tensor-full (list batch-size) (t1 'item) 'dtype 'float32 'device dev)
           (t1 'reshape (list batch-size)))))
    ((number? t)
     (tensor-full (list batch-size) (* 1.0 t) 'dtype 'float32 'device dev))
    (else
     (error "%diff-batch-time: expected tensor or number, got" t))))

(define (%diff-reduce-sample t)
  "Mean-reduce all non-batch dimensions of `t` (`[B, ...]` -> `[B]`)."
  (let ((nd (t 'ndim)))
    (if (<= nd 1)
        t
        (let ((b (t 'size 0)))
          ((t 'reshape (list b -1)) 'mean 1)))))

(define (%diff-sum-sample t)
  "Sum-reduce all non-batch dimensions of `t` (`[B, ...]` -> `[B]`)."
  (let ((nd (t 'ndim)))
    (if (<= nd 1)
        t
        (let ((b (t 'size 0)))
          ((t 'reshape (list b -1)) 'sum 1)))))

(define (%diff-extract buf t-idx target)
  "Index 1D schedule tensor `buf` at integer indices `t-idx` (`[B]` int64) and broadcast to `target`."
  (let* ((dev (target 'device))
         (b   (if (eq? (buf 'device) dev) buf (buf 'to dev)))
         (idx (if (eq? (t-idx 'device) dev) t-idx (t-idx 'to dev)))
         (vals (b 'index-select 0 (idx 'to 'int64))))
    (%diff-broadcast-like vals target)))

(define (%diff-rand-uniform shape lo hi dev)
  "Sample uniform random float32 tensor in `[lo, hi]` on `dev`."
  (let ((u (tensor-rand shape 'dtype 'float32 'device dev)))
    ((u 'mul (- hi lo)) 'add lo)))

;; ---- Discrete Beta Schedules (DDPM / DDIM) ----

(define (linear-beta-schedule num-steps . opts)
  "Linear variance schedule from `beta-start` (default 1e-4) to `beta-end` (default 0.02)."
  (let* ((cfg (if (pair? opts) (%nn-parse-opts opts '((beta-start . 1e-4) (beta-end . 0.02))) (make-dict)))
         (b0  (dict-ref cfg 'beta-start 1e-4))
         (b1  (dict-ref cfg 'beta-end   0.02)))
    (tensor-linspace b0 b1 num-steps 'dtype 'float32)))

(define (quadratic-beta-schedule num-steps . opts)
  "Quadratic variance schedule (sqrt-linear in beta)."
  (let* ((cfg (if (pair? opts) (%nn-parse-opts opts '((beta-start . 1e-4) (beta-end . 0.02))) (make-dict)))
         (b0  (dict-ref cfg 'beta-start 1e-4))
         (b1  (dict-ref cfg 'beta-end   0.02))
         (s   (tensor-linspace (sqrt b0) (sqrt b1) num-steps 'dtype 'float32)))
    (s 'mul s)))

(define (sigmoid-beta-schedule num-steps . opts)
  "Sigmoid variance schedule for smooth early/late transitions."
  (let* ((cfg (if (pair? opts) (%nn-parse-opts opts '((beta-start . 1e-4) (beta-end . 0.02))) (make-dict)))
         (b0  (dict-ref cfg 'beta-start 1e-4))
         (b1  (dict-ref cfg 'beta-end   0.02))
         (xs  (tensor-linspace -6.0 6.0 num-steps 'dtype 'float32))
         (sig (nn-sigmoid xs)))
    ((sig 'mul (- b1 b0)) 'add b0)))

(define (cosine-beta-schedule num-steps . opts)
  "Cosine alpha-bar schedule from Nichol & Dhariwal (2021), 'Improved DDPM'."
  (let* ((cfg (if (pair? opts) (%nn-parse-opts opts '((s . 0.008) (max-beta . 0.999))) (make-dict)))
         (s   (dict-ref cfg 's 0.008))
         (mb  (dict-ref cfg 'max-beta 0.999))
         (ts  (tensor-linspace 0.0 (* 1.0 num-steps) (+ num-steps 1) 'dtype 'float64))
         (u   ((((ts 'div (* 1.0 num-steps)) 'add s) 'div (+ 1.0 s)) 'mul (* 0.5 3.141592653589793)))
         (c   (tensor-cos u))
         (ab0 (c 'mul c))
         (ab  (ab0 'div ((ab0 'select 0 0) 'item)))
         (ab-curr (ab 'narrow 0 1 num-steps))
         (ab-prev (ab 'narrow 0 0 num-steps))
         (betas   ((tensor-ones (list num-steps) 'dtype 'float64) 'sub (ab-curr 'div ab-prev))))
    ((betas 'clamp 1e-5 mb) 'to 'float32)))

;; ---- Continuous Sigma Schedules (NCSN / EDM / Consistency) ----

(define (geometric-sigma-schedule num-levels . opts)
  "Geometric noise ladder from `sigma-max` (default 10.0) down to `sigma-min` (default 0.01)."
  (let* ((cfg  (if (pair? opts) (%nn-parse-opts opts '((sigma-max . 10.0) (sigma-min . 0.01))) (make-dict)))
         (smax (dict-ref cfg 'sigma-max 10.0))
         (smin (dict-ref cfg 'sigma-min 0.01))
         (ls   (tensor-linspace (log smax) (log smin) num-levels 'dtype 'float32)))
    (tensor-exp ls)))

(define (karras-sigma-schedule num-steps . opts)
  "Karras et al. (2022) EDM rho-warped noise schedule from `sigma-max` down to `sigma-min` (optionally appending 0)."
  (let* ((cfg    (if (pair? opts)
                     (%nn-parse-opts opts '((sigma-min . 0.002) (sigma-max . 80.0) (rho . 7.0) (append-zero? . #t)))
                     (make-dict)))
         (smin   (dict-ref cfg 'sigma-min 0.002))
         (smax   (dict-ref cfg 'sigma-max 80.0))
         (rho    (dict-ref cfg 'rho 7.0))
         (az?    (dict-ref cfg 'append-zero? #t))
         (inv-r  (/ 1.0 rho))
         (hi     (expt smax inv-r))
         (lo     (expt smin inv-r))
         (ts     (if (<= num-steps 1)
                     (tensor (list smax) 'dtype 'float32)
                     (let* ((ramp (tensor-linspace 0.0 1.0 num-steps 'dtype 'float64))
                            (vals (((ramp 'mul (- lo hi)) 'add hi) 'pow rho)))
                       (vals 'to 'float32)))))
    (if az?
        (tensor-cat (list ts (tensor '(0.0) 'dtype 'float32)) 0)
        ts)))

;; ---- NoiseSchedule Container ----

(define-class NoiseSchedule ()
  "Precomputed discrete DDPM/DDIM variance schedule (`'linear`, `'cosine`, `'quadratic`, `'sigmoid`).
Stores `betas`, `alphas`, `alphas-cumprod`, `sqrt-alphas-cumprod`, `sqrt-one-minus-alphas-cumprod`,
and exact DDPM posterior coefficients on `device`."
  (fields num-steps kind device
          betas alphas alphas-cumprod alphas-cumprod-prev
          sqrt-alphas-cumprod sqrt-one-minus-alphas-cumprod
          sqrt-recip-alphas sqrt-recip-alphas-cumprod sqrt-recipm1-alphas-cumprod
          posterior-variance posterior-log-variance-clipped
          posterior-mean-coef1 posterior-mean-coef2)

  (constructor (n-steps . opts)
    (let* ((cfg  (%nn-parse-opts opts '((kind . cosine) (beta-start . 1e-4) (beta-end . 0.02)
                                        (s . 0.008) (device . cpu))))
           (k    (dict-ref cfg 'kind 'cosine))
           (dev  (dict-ref cfg 'device 'cpu))
           (b    (cond
                   ((tensor? k) ((k 'to 'float32) 'to dev))
                   ((eq? k 'linear)
                    ((linear-beta-schedule n-steps 'beta-start (dict-ref cfg 'beta-start 1e-4)
                                           'beta-end (dict-ref cfg 'beta-end 0.02)) 'to dev))
                   ((eq? k 'quadratic)
                    ((quadratic-beta-schedule n-steps 'beta-start (dict-ref cfg 'beta-start 1e-4)
                                              'beta-end (dict-ref cfg 'beta-end 0.02)) 'to dev))
                   ((eq? k 'sigmoid)
                    ((sigmoid-beta-schedule n-steps 'beta-start (dict-ref cfg 'beta-start 1e-4)
                                            'beta-end (dict-ref cfg 'beta-end 0.02)) 'to dev))
                   (else
                    ((cosine-beta-schedule n-steps 's (dict-ref cfg 's 0.008)) 'to dev))))
           (a    ((tensor-ones (list n-steps) 'dtype 'float32 'device dev) 'sub b))
           (ab   (tensor-exp (tensor-cumsum (tensor-log (a 'clamp 1e-7 1.0)) 0)))
           (one1 (tensor '(1.0) 'dtype 'float32 'device dev))
           (ab-p (if (> n-steps 1)
                     (tensor-cat (list one1 (ab 'narrow 0 0 (- n-steps 1))) 0)
                     one1))
           (s-ab   (tensor-sqrt ab))
           (s-1mab (tensor-sqrt (((tensor-ones (list n-steps) 'dtype 'float32 'device dev) 'sub ab) 'clamp 1e-12 1.0)))
           (sr-a   (tensor-sqrt ((tensor-ones (list n-steps) 'dtype 'float32 'device dev) 'div a)))
           (sr-ab  (tensor-sqrt ((tensor-ones (list n-steps) 'dtype 'float32 'device dev) 'div (ab 'clamp 1e-12 1.0))))
           (srm1   (tensor-sqrt ((((tensor-ones (list n-steps) 'dtype 'float32 'device dev) 'div (ab 'clamp 1e-12 1.0)) 'sub 1.0) 'clamp 0.0 1e12)))
           (denom  (((tensor-ones (list n-steps) 'dtype 'float32 'device dev) 'sub ab) 'clamp 1e-12 1.0))
           (pvar   ((b 'mul ((tensor-ones (list n-steps) 'dtype 'float32 'device dev) 'sub ab-p)) 'div denom))
           (plogv  (tensor-log (pvar 'clamp 1e-20 1.0)))
           (pmc1   ((b 'mul (tensor-sqrt ab-p)) 'div denom))
           (pmc2   ((((tensor-ones (list n-steps) 'dtype 'float32 'device dev) 'sub ab-p) 'mul (tensor-sqrt a)) 'div denom)))
      (setq num-steps n-steps kind k device dev
            betas b alphas a alphas-cumprod ab alphas-cumprod-prev ab-p
            sqrt-alphas-cumprod s-ab sqrt-one-minus-alphas-cumprod s-1mab
            sqrt-recip-alphas sr-a sqrt-recip-alphas-cumprod sr-ab sqrt-recipm1-alphas-cumprod srm1
            posterior-variance pvar posterior-log-variance-clipped plogv
            posterior-mean-coef1 pmc1 posterior-mean-coef2 pmc2)))

  (method (to! dev)
    (setq device dev
          betas (betas 'to dev)
          alphas (alphas 'to dev)
          alphas-cumprod (alphas-cumprod 'to dev)
          alphas-cumprod-prev (alphas-cumprod-prev 'to dev)
          sqrt-alphas-cumprod (sqrt-alphas-cumprod 'to dev)
          sqrt-one-minus-alphas-cumprod (sqrt-one-minus-alphas-cumprod 'to dev)
          sqrt-recip-alphas (sqrt-recip-alphas 'to dev)
          sqrt-recip-alphas-cumprod (sqrt-recip-alphas-cumprod 'to dev)
          sqrt-recipm1-alphas-cumprod (sqrt-recipm1-alphas-cumprod 'to dev)
          posterior-variance (posterior-variance 'to dev)
          posterior-log-variance-clipped (posterior-log-variance-clipped 'to dev)
          posterior-mean-coef1 (posterior-mean-coef1 'to dev)
          posterior-mean-coef2 (posterior-mean-coef2 'to dev))
    self)

  (method (q-sample x0 t-idx . rest)
    "Forward noising q(x_t | x_0): x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps."
    (let* ((eps (if (pair? rest) (car rest) (tensor-randn (x0 'shape) 'device (x0 'device) 'dtype (x0 'dtype))))
           (sa  (%diff-extract sqrt-alphas-cumprod t-idx x0))
           (s1m (%diff-extract sqrt-one-minus-alphas-cumprod t-idx x0)))
      ((sa 'mul x0) 'add (s1m 'mul eps))))

  (method (snr t-idx)
    "Signal-to-noise ratio alpha_bar_t / (1 - alpha_bar_t)."
    (let* ((ab (alphas-cumprod 'index-select 0 ((t-idx 'to device) 'to 'int64))))
      (ab 'div (((tensor-ones (ab 'shape) 'dtype 'float32 'device device) 'sub ab) 'clamp 1e-8 1.0)))))

;; ---- Exponential Moving Average (EMA) Shadow Weights ----

(define-class EMAWeights ()
  "Maintains an exponential moving average (shadow copy) of a Module's parameters for sharper sampling.
Usage:
  (define ema (EMAWeights model 'decay 0.995))
  ;; Inside training loop after (opt.step!):
  (ema 'update!)
  ;; During sampling:
  (ema 'with-ema (lambda () (model 'sample '(64 2))))"
  (fields model decay shadow (num-updates 0))

  (constructor (mod . opts)
    (let* ((cfg (%nn-parse-opts opts '((decay . 0.995))))
           (d   (dict-ref cfg 'decay 0.995))
           (sh  (no-grad (map (lambda (p) ((p 'detach) 'clone)) (mod 'parameters)))))
      (setq model mod decay d shadow sh num-updates 0)))

  (method (update!)
    "Update shadow parameters: shadow <- mu * shadow + (1 - mu) * param (with warmup)."
    (setq num-updates (+ num-updates 1))
    (let ((mu (min decay (/ (+ 1.0 num-updates) (+ 10.0 num-updates)))))
      (no-grad
        (let loop ((shs shadow) (ps (model 'parameters)))
          (when (and (pair? shs) (pair? ps))
            (let ((s (car shs)) (p (car ps)))
              (s 'mul! mu)
              (s 'add! ((p 'detach) 'mul (- 1.0 mu))))
            (loop (cdr shs) (cdr ps))))))
    self)

  (method (to! dev)
    "Move the EMA shadow tensors to `dev` (used when the parent model changes device)."
    (setq shadow (no-grad (map (lambda (s) (s 'to dev)) shadow)))
    self)

  (method (copy-to! target-mod)
    "Copy EMA shadow weights into `target-mod`."
    (no-grad
      (let loop ((shs shadow) (ps (target-mod 'parameters)))
        (when (and (pair? shs) (pair? ps))
          ((car ps) 'copy! (car shs))
          (loop (cdr shs) (cdr ps)))))
    target-mod)

  (method (with-ema thunk)
    "Temporarily swap EMA shadow weights into `model`, evaluate `(thunk)`, and restore live weights."
    (let ((backup (no-grad (map (lambda (p) ((p 'detach) 'clone)) (model 'parameters)))))
      (self 'copy-to! model)
      (try
        (let ((res (thunk)))
          (no-grad
            (let loop ((bks backup) (ps (model 'parameters)))
              (when (and (pair? bks) (pair? ps))
                ((car ps) 'copy! (car bks))
                (loop (cdr bks) (cdr ps)))))
          res)
        (catch err
          (no-grad
            (let loop ((bks backup) (ps (model 'parameters)))
              (when (and (pair? bks) (pair? ps))
                ((car ps) 'copy! (car bks))
                (loop (cdr bks) (cdr ps)))))
          (error err))))))
