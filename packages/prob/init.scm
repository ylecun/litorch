;; ============================================================================
;; lib/prob.scm — Differentiable Probabilistic Programming Language (PPL)
;; ============================================================================
;;
;; Load via: (import "prob")
;;
;; Pyro / Gen-inspired probabilistic programming built on PyTorch autograd:
;;   - Differentiable distributions: `Normal`, `HalfNormal`, `LogNormal`, `Laplace`,
;;     `Uniform`, `Exponential`, `Bernoulli`, `Categorical`, `MultivariateNormal`
;;   - Generative primitives: `(sample name dist)`, `(observe name dist val)`,
;;     `(factor name log-w)`, `(param name init)`
;;   - Inference engines:
;;       * `importance-sample` — Importance Sampling / posterior expectations & log-Z
;;       * `SVI`               — Stochastic Variational Inference (reparameterized ELBO + Adam)
;;       * `hmc-sample`        — Hamiltonian Monte Carlo (leapfrog + PyTorch autograd + MH)
;;       * `map-estimate`      — Maximum A Posteriori estimation

(define *prob-log-2pi* 1.8378770664093453)
(define *prob-pi*      3.141592653589793)

(define (%prob-t v)
  (if (tensor? v) v (tensor (* 1.0 v))))

;; ==================== 1. Differentiable Distributions ====================

(define-class Distribution ()
  "Base class for differentiable PyTorch probability distributions."
  (method (rsample . rest) (apply self 'sample rest))
  (method (log-prob x) (error "Distribution.log-prob not implemented")))

(define-class Normal (Distribution)
  "Gaussian distribution N(loc, scale^2) with reparameterized sampling."
  (fields loc scale)
  (constructor (mu sigma)
    (setq loc (%prob-t mu) scale (%prob-t sigma)))
  (method (mean) loc)
  (method (stddev) scale)
  (method (rsample . rest)
    (let ((sh (if (pair? rest) (car rest) (loc 'shape))))
      (+ loc (* scale (tensor-randn sh)))))
  (method (sample . rest) (apply self 'rsample rest))
  (method (log-prob x)
    (let* ((xt (%prob-t x))
           (z  (/ (- xt loc) scale)))
      (* -0.5 (+ *prob-log-2pi* (* 2.0 (log scale)) (* z z)))))
  (method (entropy)
    (+ 0.5 (* 0.5 *prob-log-2pi*) (log scale))))

(define-class HalfNormal (Distribution)
  "Half-Normal distribution on [0, inf) with scale `sigma`."
  (fields scale)
  (constructor (sigma) (setq scale (%prob-t sigma)))
  (method (rsample . rest)
    (let ((sh (if (pair? rest) (car rest) (scale 'shape))))
      (* scale (tensor-abs (tensor-randn sh)))))
  (method (sample . rest) (apply self 'rsample rest))
  (method (log-prob x)
    (let* ((xt (%prob-t x))
           (z  (/ xt scale)))
      (- (+ (log 2.0) (* -0.5 (+ *prob-log-2pi* (* 2.0 (log scale)) (* z z)))) 0.0))))

(define-class LogNormal (Distribution)
  "Log-Normal distribution: exp(N(loc, scale^2))."
  (fields loc scale)
  (constructor (mu sigma) (setq loc (%prob-t mu) scale (%prob-t sigma)))
  (method (rsample . rest)
    (let ((sh (if (pair? rest) (car rest) (loc 'shape))))
      (exp (+ loc (* scale (tensor-randn sh))))))
  (method (sample . rest) (apply self 'rsample rest))
  (method (log-prob x)
    (let* ((xt (%prob-t x))
           (lx (log (+ xt 1e-12)))
           (z  (/ (- lx loc) scale)))
      (- (* -0.5 (+ *prob-log-2pi* (* 2.0 (log scale)) (* z z))) lx))))

(define-class Laplace (Distribution)
  "Laplace(loc, scale) distribution with reparameterized sampling."
  (fields loc scale)
  (constructor (mu b) (setq loc (%prob-t mu) scale (%prob-t b)))
  (method (mean) loc)
  (method (rsample . rest)
    (let* ((sh (if (pair? rest) (car rest) (loc 'shape)))
           (u  (- (tensor-rand sh) 0.5)))
      (- loc (* scale (tensor-sign u) (log (- 1.0 (* 2.0 (tensor-abs u))))))))
  (method (sample . rest) (apply self 'rsample rest))
  (method (log-prob x)
    (let ((xt (%prob-t x)))
      (- (- (log (* 2.0 scale))) (/ (tensor-abs (- xt loc)) scale)))))

(define-class Uniform (Distribution)
  "Continuous Uniform(low, high) distribution."
  (fields low high)
  (constructor (a b) (setq low (%prob-t a) high (%prob-t b)))
  (method (mean) (* 0.5 (+ low high)))
  (method (rsample . rest)
    (let ((sh (if (pair? rest) (car rest) (low 'shape))))
      (+ low (* (- high low) (tensor-rand sh)))))
  (method (sample . rest) (apply self 'rsample rest))
  (method (log-prob x)
    (let ((xt (%prob-t x)))
      (+ (* 0.0 xt) (- (log (- high low)))))))

(define-class Exponential (Distribution)
  "Exponential(rate) distribution on (0, inf)."
  (fields rate)
  (constructor (r) (setq rate (%prob-t r)))
  (method (mean) (/ 1.0 rate))
  (method (rsample . rest)
    (let ((sh (if (pair? rest) (car rest) (rate 'shape))))
      (/ (- (log (+ (tensor-rand sh) 1e-12))) rate)))
  (method (sample . rest) (apply self 'rsample rest))
  (method (log-prob x)
    (let ((xt (%prob-t x)))
      (- (log rate) (* rate xt)))))

(define-class Bernoulli (Distribution)
  "Bernoulli(probs) distribution for binary outcomes in {0, 1}."
  (fields probs)
  (constructor (p) (setq probs (tensor-clamp (%prob-t p) 1e-7 (- 1.0 1e-7))))
  (method (mean) probs)
  (method (sample . rest)
    (let ((sh (if (pair? rest) (car rest) (probs 'shape))))
      ((< (tensor-rand sh) probs) 'to 'float32)))
  (method (log-prob x)
    (let ((xt (%prob-t x)))
      (+ (* xt (log probs)) (* (- 1.0 xt) (log (- 1.0 probs)))))))

(define-class Categorical (Distribution)
  "Categorical(probs) distribution over {0, ..., K-1}."
  (fields probs)
  (constructor (p)
    (let ((pt (%prob-t p)))
      (setq probs (/ pt (tensor-sum pt)))))
  (method (sample . rest)
    (let* ((u ((tensor-rand '(1)) 'item))
           (ps (probs 'to-list)))
      (let loop ((xs ps) (i 0) (acc 0.0))
        (if (or (null? (cdr xs)) (<= u (+ acc (car xs))))
            (tensor i)
            (loop (cdr xs) (+ i 1) (+ acc (car xs)))))))
  (method (log-prob idx)
    (let ((i (if (tensor? idx) (inexact->exact (idx 'item)) idx)))
      (log (+ (probs [i]) 1e-12)))))

(define-class MultivariateNormal (Distribution)
  "Multivariate Normal N(loc, cov) using Cholesky factor L (cov = L L^T)."
  (fields loc L dim)
  (constructor (mu cov)
    (setq loc (%prob-t mu)
          L   (linalg-cholesky (%prob-t cov))
          dim (loc 'numel)))
  (method (mean) loc)
  (method (rsample . rest)
    (let ((z (tensor-randn (list dim 1))))
      (+ loc ((tensor-matmul L z) 'squeeze 1))))
  (method (sample . rest) (apply self 'rsample rest))
  (method (log-prob x)
    (let* ((diff  (- (%prob-t x) loc))
           (Linv  (linalg-inv L))
           (w     ((tensor-matmul Linv (diff 'unsqueeze 1)) 'squeeze 1))
           (quad  (tensor-sum (* w w)))
           (ldet  (tensor-sum (log (tensor-abs (tensor-diag L))))))
      (* -0.5 (+ (* dim *prob-log-2pi*) (* 2.0 ldet) quad)))))

;; ==================== 2. Execution Context, Tracing & Param Store ====================

;; Active context dict (or #f when outside tracing):
;;   'sites      -> dict of name -> (dict 'val v 'log-prob lp 'dist d 'obs? b)
;;   'log-joint  -> scalar Tensor accumulating sum of all site log-probs + factors
;;   'replay     -> dict of name -> Tensor (fixed latent values to substitute on sample)
;;   'params     -> dict of name -> learnable Tensor (requires-grad #t)
(define *prob-ctx* #f)
(define *prob-param-store* (make-dict))

(define (prob-clear-params!)
  "Clear global variational parameter store."
  (setq *prob-param-store* (make-dict))
  #t)

(define (param name init)
  "Retrieve or register a learnable parameter `name` initialized to `init` (Tensor or number)."
  (let ((store (if (and *prob-ctx* (dict-has? *prob-ctx* 'params))
                   (dict-ref *prob-ctx* 'params)
                   *prob-param-store*)))
    (if (dict-has? store name)
        (dict-ref store name)
        (let ((t (((%prob-t init) 'clone) 'requires-grad! #t)))
          (dict-set! store name t)
          t))))

(define (%prob-add-lp! lp)
  (when *prob-ctx*
    (let ((s (if (> (lp 'numel) 1) (tensor-sum lp) lp)))
      (dict-set! *prob-ctx* 'log-joint (+ (dict-ref *prob-ctx* 'log-joint) s)))))

(define (sample name dist)
  "Draw a latent random variable `name` from `dist` (or substitute replayed value) and record its log-prob."
  (let* ((replay (and *prob-ctx* (dict-ref *prob-ctx* 'replay #f)))
         (val    (if (and replay (dict-has? replay name))
                     (dict-ref replay name)
                     (dist 'rsample)))
         (lp     (dist 'log-prob val)))
    (when *prob-ctx*
      (%prob-add-lp! lp)
      (let ((s (make-dict)))
        (dict-set! s 'val val)
        (dict-set! s 'log-prob lp)
        (dict-set! s 'dist dist)
        (dict-set! s 'obs? #f)
        (dict-set! (dict-ref *prob-ctx* 'sites) name s)))
    val))

(define (observe name dist value)
  "Condition probabilistic model on observed `value` under `dist`, accumulating its log-likelihood."
  (let* ((vt (%prob-t value))
         (lp (dist 'log-prob vt)))
    (when *prob-ctx*
      (%prob-add-lp! lp)
      (let ((s (make-dict)))
        (dict-set! s 'val vt)
        (dict-set! s 'log-prob lp)
        (dict-set! s 'dist dist)
        (dict-set! s 'obs? #t)
        (dict-set! (dict-ref *prob-ctx* 'sites) name s)))
    vt))

(define (factor name log-weight)
  "Add an arbitrary unnormalized log-probability factor (e.g. negative EBM energy `-E(x, z)`)."
  (let ((lw (%prob-t log-weight)))
    (%prob-add-lp! lw)
    lw))

(define (prob-trace model-thunk . rest)
  "Run zero-arg `model-thunk` under a probabilistic trace context.
Optional `[replay-dict=#f] [param-store=*prob-param-store*]`.
Returns dict with `'value`, `'log-joint`, `'sites`."
  (let* ((replay (if (>= (length rest) 1) (car rest) #f))
         (pstore (if (>= (length rest) 2) (cadr rest) *prob-param-store*))
         (prev   *prob-ctx*)
         (ctx    (make-dict)))
    (dict-set! ctx 'sites (make-dict))
    (dict-set! ctx 'log-joint (tensor 0.0))
    (dict-set! ctx 'replay replay)
    (dict-set! ctx 'params pstore)
    (setq *prob-ctx* ctx)
    (let ((res (try (let ((v (model-thunk)))
                      (setq *prob-ctx* prev)
                      (list #t v))
                    (catch e
                      (setq *prob-ctx* prev)
                      (list #f e)))))
      (unless (car res) (error (cadr res)))
      (let ((out (make-dict)))
        (dict-set! out 'value (cadr res))
        (dict-set! out 'log-joint (dict-ref ctx 'log-joint))
        (dict-set! out 'sites (dict-ref ctx 'sites))
        out))))

;; ==================== 3. Inference Engines ====================

(define (importance-sample model-thunk num-particles)
  "Run Importance Sampling over `model-thunk` with `num-particles` prior samples.
Returns dict with `'samples` (list of trace dicts), `'weights` (normalized tensor `[N]`), `'log-z`."
  (no-grad
    (let loop ((i 0) (traces '()) (lws '()))
      (if (>= i num-particles)
          (let* ((ts  (reverse traces))
                 (lw  (tensor (reverse lws)))
                 (mx  ((lw 'max) 'item))
                 (lse (+ mx (log ((tensor-sum (exp (- lw mx))) 'item))))
                 (w   (exp (- lw lse)))
                 (out (make-dict)))
            (dict-set! out 'samples ts)
            (dict-set! out 'weights w)
            (dict-set! out 'log-z (- lse (log (* 1.0 num-particles))))
            out)
          (let* ((tr (prob-trace model-thunk))
                 ;; Weight is sum of observed site log-probs (prior sites cancel proposal = prior)
                 (sites (dict-ref tr 'sites))
                 (obs-lp
                   (let lp ((ks (dict-keys sites)) (acc 0.0))
                     (if (null? ks)
                         acc
                         (let ((s (dict-ref sites (car ks))))
                           (if (dict-ref s 'obs? #f)
                               (let ((lpt (dict-ref s 'log-prob)))
                                 (lp (cdr ks) (+ acc ((tensor-sum lpt) 'item))))
                               (lp (cdr ks) acc)))))))
            (loop (+ i 1) (cons tr traces) (cons obs-lp lws)))))))

(define-class SVI ()
  "Stochastic Variational Inference (SVI): maximizes reparameterized ELBO `E_q[log p(x,z) - log q(z)]` with Adam."
  (fields model-thunk guide-thunk lr param-store opt)

  (constructor (model-fn guide-fn . rest)
    (let ((learning-rate (if (pair? rest) (car rest) 0.05)))
      (setq model-thunk model-fn
            guide-thunk guide-fn
            lr          learning-rate
            param-store (make-dict)
            opt         #f)
      ;; Trace guide once to initialize variational parameters in `param-store`
      (prob-trace guide-thunk #f param-store)
      (let ((ps (map (lambda (k) (dict-ref param-store k)) (dict-keys param-store))))
        (when (pair? ps)
          (setq opt (optim-adam ps lr))))))

  (method (params) param-store)

  (method (step! . rest)
    "Perform one SVI gradient step (optional `[num-samples=1]`), returning scalar negative ELBO loss."
    (let ((mc (if (pair? rest) (car rest) 1)))
      (when opt (optim-zero-grad! opt))
      (let ((loss-acc (tensor 0.0)))
        (for* (_k 0 mc)
          (let* ((gtr    (prob-trace guide-thunk #f param-store))
                 (gsites (dict-ref gtr 'sites))
                 (replay (make-dict)))
            (for-each (lambda (k) (dict-set! replay k (dict-ref (dict-ref gsites k) 'val)))
                      (dict-keys gsites))
            (let* ((mtr  (prob-trace model-thunk replay param-store))
                   (elbo (- (dict-ref mtr 'log-joint) (dict-ref gtr 'log-joint))))
              (setq loss-acc (+ loss-acc (/ (- elbo) (* 1.0 mc)))))))
        (loss-acc 'backward!)
        (when opt (optim-step! opt))
        (loss-acc 'item))))

  (method (fit! steps . rest)
    "Run `steps` SVI optimization steps (optional `[mc=1]`), returning final negative ELBO."
    (let ((mc (if (pair? rest) (car rest) 1))
          (last 0.0))
      (for* (_i 0 steps) (setq last (self 'step! mc)))
      last)))

(define (hmc-sample model-thunk init-latents . rest)
  "Hamiltonian Monte Carlo (HMC) using exact PyTorch autograd gradients of `log p(z, x)`.
`init-latents`: dict mapping latent site symbol -> initial Tensor.
Optional `[num-samples=200] [warmup=100] [step-size=0.05] [leapfrog-steps=8]`.
Returns dict with `'samples` (list of latent dicts) and `'accept-rate`."
  (let* ((n-samp  (if (>= (length rest) 1) (car rest) 200))
         (warmup  (if (>= (length rest) 2) (cadr rest) 100))
         (eps     (if (>= (length rest) 3) (caddr rest) 0.05))
         (L       (if (>= (length rest) 4) (cadddr rest) 8))
         (keys    (dict-keys init-latents))
         (eval-u-and-grad
           (lambda (q-dict)
             (let ((rep (make-dict)))
               (for-each (lambda (k)
                           (dict-set! rep k (((dict-ref q-dict k) 'detach) 'requires-grad! #t)))
                         keys)
               (let* ((tr (prob-trace model-thunk rep))
                      (u  (- (dict-ref tr 'log-joint))))
                 (u 'backward!)
                 (let ((gs (make-dict)))
                   (for-each (lambda (k) (dict-set! gs k (((dict-ref rep k) 'grad) 'detach))) keys)
                   (list (u 'item) gs))))))
         (cur-q   (make-dict)))
    (for-each (lambda (k) (dict-set! cur-q k ((%prob-t (dict-ref init-latents k)) 'detach))) keys)
    (let* ((ug0 (eval-u-and-grad cur-q))
           (cur-u (car ug0))
           (cur-g (cadr ug0))
           (samples '())
           (accepted 0)
           (total (+ warmup n-samp)))
      (for* (it 0 total)
        ;; Sample fresh momentum p ~ N(0, I)
        (let ((p   (make-dict))
              (q   (make-dict))
              (g   (make-dict))
              (k0  0.0))
          (for-each
            (lambda (k)
              (let* ((qk (dict-ref cur-q k))
                     (pk (tensor-randn (qk 'shape))))
                (dict-set! p k pk)
                (dict-set! q k (qk 'clone))
                (dict-set! g k ((dict-ref cur-g k) 'clone))
                (setq k0 (+ k0 (* 0.5 ((tensor-sum (* pk pk)) 'item))))))
            keys)
          ;; Leapfrog integration
          ;; Half-step momentum
          (for-each (lambda (k) (dict-set! p k (- (dict-ref p k) (* 0.5 eps (dict-ref g k))))) keys)
          (let ((prop-u cur-u) (prop-g cur-g))
            (for* (s 0 L)
              (for-each (lambda (k) (dict-set! q k (+ (dict-ref q k) (* eps (dict-ref p k))))) keys)
              (let ((ug (eval-u-and-grad q)))
                (setq prop-u (car ug) prop-g (cadr ug))
                (let ((mstep (if (= s (- L 1)) (* 0.5 eps) eps)))
                  (for-each (lambda (k) (dict-set! p k (- (dict-ref p k) (* mstep (dict-ref prop-g k))))) keys))))
            ;; Metropolis-Hastings accept/reject
            (let ((k1 0.0))
              (for-each (lambda (k)
                          (let ((pk (dict-ref p k)))
                            (setq k1 (+ k1 (* 0.5 ((tensor-sum (* pk pk)) 'item))))))
                        keys)
              (let ((log-acc (- (+ cur-u k0) (+ prop-u k1)))
                    (u-rand  ((tensor-rand '(1)) 'item)))
                (when (or (>= log-acc 0.0) (< (log (+ u-rand 1e-12)) log-acc))
                  (setq cur-q q cur-u prop-u cur-g prop-g)
                  (when (>= it warmup) (setq accepted (+ accepted 1)))))))
          (when (>= it warmup)
            (let ((snap (make-dict)))
              (for-each (lambda (k) (dict-set! snap k ((dict-ref cur-q k) 'clone))) keys)
              (setq samples (cons snap samples))))))
      (let ((out (make-dict)))
        (dict-set! out 'samples (reverse samples))
        (dict-set! out 'accept-rate (/ (* 1.0 accepted) (* 1.0 n-samp)))
        out))))

(define (map-estimate model-thunk init-latents . rest)
  "Find Maximum A Posteriori (MAP) latent values by minimizing `-log p(z, x)` with Adam.
Optional `[steps=200] [lr=0.05]`."
  (let* ((steps (if (>= (length rest) 1) (car rest) 200))
         (lr    (if (>= (length rest) 2) (cadr rest) 0.05))
         (keys  (dict-keys init-latents))
         (rep   (make-dict)))
    (for-each (lambda (k)
                (dict-set! rep k (((%prob-t (dict-ref init-latents k)) 'clone) 'requires-grad! #t)))
              keys)
    (let ((opt (optim-adam (map (lambda (k) (dict-ref rep k)) keys) lr)))
      (for* (_i 0 steps)
        (optim-zero-grad! opt)
        (let* ((tr   (prob-trace model-thunk rep))
               (loss (- (dict-ref tr 'log-joint))))
          (loss 'backward!)
          (optim-step! opt))))
    (let ((out (make-dict)))
      (for-each (lambda (k) (dict-set! out k ((dict-ref rep k) 'detach))) keys)
      out)))
