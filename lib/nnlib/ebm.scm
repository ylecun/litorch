;; lib/nnlib/ebm.scm — Generic Energy-Based Models (EBM, LatentEBM, JointEmbeddingEBM)
;;
;; Inspired by LeCun et al. (2006), "A Tutorial on Energy-Based Learning".
;;
;; An Energy-Based Model defines a scalar compatibility/energy function F(x, y)
;; (or more generally F(x1, ..., xk, y) / unconditional F(y)) where lower energy
;; means higher compatibility between observed input(s) x and target/inferred y.
;; Inference finds:
;;   y* = argmin_{y in Y} F(x, y)
;; via gradient-based minimization (GD / Momentum / Projected GD / Langevin),
;; discrete minimization over a candidate set Y, or a custom override.
;;
;; Provides:
;;   Energy Loss Functionals:
;;     ebm-energy-loss, ebm-perceptron-loss, ebm-hinge-loss (ebm-margin-loss),
;;     ebm-log-loss, ebm-contrastive-loss, ebm-nll-loss, ebm-cd-loss
;;   Classes (all inherit from `Module` and integrate with `Trainer`):
;;     EBM                — Generic EBM base class (wrap a Module/closure or subclass)
;;     LatentEBM          — Latent-variable EBM: F(x, y) = min_z E(x, y, z) (or soft free energy)
;;     JointEmbeddingEBM  — Siamese / JEPA-style architecture: F(x, y) = D(g_x(x), g_y(y))

;; ============================================================================
;; Internal Helpers
;; ============================================================================

(define (%ebm-scalar-energy e)
  "Normalize an energy tensor: squeeze a trailing singleton dim when ndim >= 2 (e.g. [B, 1] -> [B])."
  (let ((nd (e 'ndim)))
    (if (and (>= nd 2) (= (e 'size (- nd 1)) 1))
        (e 'squeeze (- nd 1))
        e)))

(define (%ebm-reduce t reduction)
  (cond ((eq? reduction 'none) t)
        ((eq? reduction 'sum)  (t 'sum))
        (else                  (t 'mean))))

(define (%ebm-align-pos-neg e-pos e-neg)
  "If e-pos is [B] and e-neg is [B, K], unsqueeze e-pos to [B, 1] for broadcasting."
  (if (and (= (e-pos 'ndim) 1) (= (e-neg 'ndim) 2))
      (e-pos 'unsqueeze 1)
      e-pos))

(define (%ebm-clamp-and-project y y-min y-max project-y)
  (let* ((y1 (cond ((and y-min y-max) (y 'clamp y-min y-max))
                   (y-min (tensor-maximum y (tensor y-min 'device (y 'device) 'dtype (y 'dtype))))
                   (y-max (tensor-minimum y (tensor y-max 'device (y 'device) 'dtype (y 'dtype))))
                   (else  y)))
         (y2 (if project-y (project-y y1) y1)))
    y2))

(define (%ebm-first-tensor obs-list)
  (let loop ((xs obs-list))
    (cond ((null? xs) #f)
          ((tensor? (car xs)) (car xs))
          (else (loop (cdr xs))))))

(define (%ebm-infer-batch-size obs-list)
  (let ((t (%ebm-first-tensor obs-list)))
    (if (and t (>= (t 'ndim) 1))
        (t 'size 0)
        #f)))

(define (%ebm-infer-device obs-list default-dev)
  (let ((t (%ebm-first-tensor obs-list)))
    (if t (t 'device) default-dev)))

(define (%ebm-make-init obs-list init-fn shape-spec init-std default-dev)
  (cond
    (init-fn
     (if (null? obs-list)
         (init-fn)
         (apply init-fn obs-list)))
    (shape-spec
     (let* ((dev   (%ebm-infer-device obs-list default-dev))
            (bs    (%ebm-infer-batch-size obs-list))
            (full  (if (and bs (not (null? obs-list)))
                       (cons bs shape-spec)
                       shape-spec)))
       (if (> init-std 0.0)
           ((tensor-randn full 'device dev) 'mul init-std)
           (tensor-zeros full 'device dev))))
    (else
     (error "EBM.infer: provide 'y-init, 'init-y, or 'y-shape (or 'candidates for discrete inference)"))))

(define (%ebm-broadcast-candidate cand obs-list dev)
  "Broadcast a single candidate y_k to match the batch size of obs-list when needed."
  (let ((bs (%ebm-infer-batch-size obs-list)))
    (cond
      ((tensor? cand)
       (let ((c (if (eq? (cand 'device) dev) cand (cand 'to dev))))
         (if (not bs)
             c
             (if (and (>= (c 'ndim) 1) (= (c 'size 0) bs))
                 c
                 ((c 'unsqueeze 0) 'expand (cons bs (c 'shape)))))))
      ((integer? cand)
       (if bs
           (tensor-full (list bs) cand 'dtype 'int64 'device dev)
           (tensor cand 'dtype 'int64 'device dev)))
      ((number? cand)
       (if bs
           (tensor-full (list bs) cand 'dtype 'float32 'device dev)
           (tensor cand 'dtype 'float32 'device dev)))
      (else cand))))

;; ============================================================================
;; Canonical Energy Loss Functionals (LeCun et al., 2006)
;; ============================================================================

(define (ebm-energy-loss e-pos . rest)
  "Direct/architectural energy loss: mean(F(x, y)).
Optional arg: `[reduction='mean]` ('mean | 'sum | 'none)."
  (let ((red (if (null? rest) 'mean (car rest))))
    (%ebm-reduce (%ebm-scalar-energy e-pos) red)))

(define (ebm-perceptron-loss e-pos e-neg . rest)
  "Perceptron EBM loss: mean(F(x, y) - F(x, y_neg)).
Optional arg: `[reduction='mean]`."
  (let* ((red (if (null? rest) 'mean (car rest)))
         (ep  (%ebm-scalar-energy e-pos))
         (en  (%ebm-scalar-energy e-neg))
         (ep2 (%ebm-align-pos-neg ep en)))
    (%ebm-reduce (ep2 'sub en) red)))

(define (ebm-hinge-loss e-pos e-neg . rest)
  "Generalized margin / hinge EBM loss: mean(max(0, margin + F(x, y) - F(x, y_neg))).
Optional args: `[margin=1.0] [reduction='mean]`.
Supports single negative [B] or multiple negatives [B, K]."
  (let* ((margin (if (>= (length rest) 1) (car rest) 1.0))
         (red    (if (>= (length rest) 2) (cadr rest) 'mean))
         (ep     (%ebm-scalar-energy e-pos))
         (en     (%ebm-scalar-energy e-neg))
         (ep2    (%ebm-align-pos-neg ep en))
         (diff   ((ep2 'sub en) 'add margin)))
    (%ebm-reduce (nn-relu diff) red)))

(define ebm-margin-loss ebm-hinge-loss
  "Alias for `ebm-hinge-loss`.")

(define (ebm-log-loss e-pos e-neg . rest)
  "Smooth log/softplus margin loss: mean((1/beta) * log(1 + exp(beta * (F(x, y) - F(x, y_neg))))).
Optional args: `[beta=1.0] [reduction='mean]`."
  (let* ((beta (if (>= (length rest) 1) (car rest) 1.0))
         (red  (if (>= (length rest) 2) (cadr rest) 'mean))
         (ep   (%ebm-scalar-energy e-pos))
         (en   (%ebm-scalar-energy e-neg))
         (ep2  (%ebm-align-pos-neg ep en))
         (val  ((nn-softplus ((ep2 'sub en) 'mul beta)) 'div beta)))
    (%ebm-reduce val red)))

(define (ebm-contrastive-loss e-pos e-neg . rest)
  "Hadsell-Chopra-LeCun contrastive loss: mean(E_pos + max(0, margin - E_neg)^p).
Optional args: `[margin=1.0] [squared?=#f] [reduction='mean]`."
  (let* ((margin   (if (>= (length rest) 1) (car rest) 1.0))
         (squared? (if (>= (length rest) 2) (cadr rest) #f))
         (red      (if (>= (length rest) 3) (caddr rest) 'mean))
         (ep       (%ebm-scalar-energy e-pos))
         (en       (%ebm-scalar-energy e-neg))
         (ep2      (%ebm-align-pos-neg ep en))
         (hinge    (nn-relu ((en 'neg) 'add margin)))
         (neg-term (if squared? (hinge 'mul hinge) hinge)))
    (%ebm-reduce (ep2 'add neg-term) red)))

(define (ebm-nll-loss energies target-idx . rest)
  "Gibbs/Boltzmann Negative Log-Likelihood over discrete candidates:
  L(x, y) = F(x, y) + (1/beta) * log sum_{y' in Y} exp(-beta * F(x, y')).
`energies` has shape [B, K] (energies for all K candidates); `target-idx` is int64 [B].
Optional arg: `[beta=1.0]`."
  (let* ((beta (if (null? rest) 1.0 (car rest)))
         (logits (energies 'mul (- beta)))
         (ce (nn-cross-entropy logits target-idx)))
    (if (= beta 1.0) ce (ce 'div beta))))

(define (ebm-cd-loss e-pos e-neg . rest)
  "Contrastive Divergence EBM loss with optional L2 energy regularization:
  L = mean(E_pos - E_neg) + reg * mean(E_pos^2 + E_neg^2).
Optional arg: `[reg=0.0]`."
  (let* ((reg (if (null? rest) 0.0 (car rest)))
         (ep  (%ebm-scalar-energy e-pos))
         (en  (%ebm-scalar-energy e-neg))
         (ep2 (%ebm-align-pos-neg ep en))
         (cd  ((ep2 'sub en) 'mean)))
    (if (> reg 0.0)
        (let ((l2 (((ep2 'mul ep2) 'add (en 'mul en)) 'mean)))
          (cd 'add (l2 'mul reg)))
        cd)))

;; ============================================================================
;; Generic EBM Base Class (inherits from Module)
;; ============================================================================

(define-class EBM (Module)
  "Generic Energy-Based Model class mapping observed input(s) x and candidate output y
to a scalar energy F(x, y), with generic inference y* = argmin_y F(x, y).

Two ways to use:
  1. Direct wrapping of any energy Module or closure (lambda (x y) -> [B] or [B 1]):
       (define ebm (EBM my-net 'steps 50 'step-size 0.1 'y-shape '(2)))
  2. Subclassing `EBM` and overriding `(energy x y)` (or `(energy x1 x2 ... y)`) and `(submodules)`:
       (define-class MyEBM (EBM)
         (fields net)
         (constructor (...) (super 'init 'steps 40 'step-size 0.05) (setq net ...))
         (method (submodules) (list net))
         (method (energy x y) ...))

Key methods:
  (ebm x y) / (ebm 'energy x y)               ; compute scalar energy F(x, y) (shape [B] or [])
  (ebm 'energy-multi obs-list y)              ; multi-input F(x1, ..., xk, y) or unconditional F(y)
  (ebm 'infer x ['y-init ...] ['steps ...])   ; infer y* = argmin_y F(x, y)
  (ebm 'infer-info x ...)                     ; infer and return dict: y, energy, steps-run, ...
  (ebm 'infer-multi obs-list ...)             ; inference for 0, 1, or N observed inputs
  (ebm 'energies-over-candidates x cands)     ; evaluate F(x, y_k) for all discrete candidates
  (ebm 'gibbs-probs x cands [beta=1.0])       ; Boltzmann probabilities P(y|x) = softmax(-beta*F)
  (ebm 'free-energy x cands [beta=#f])        ; min_y F(x, y) or soft -(1/beta) log sum exp(-beta*F)
  (ebm 'loss x y ...)                         ; configurable EBM training loss (compatible with Trainer)
  (ebm 'configure! 'key val ...)              ; update default inference/loss options"
  (fields (energy-fn #f)
          (infer-mode 'gd)       ; 'gd | 'discrete | 'custom
          (infer-fn #f)          ; optional custom (lambda (ebm obs-list cfg) -> dict or y)
          (steps 50)
          (step-size 0.1)
          (momentum 0.0)
          (noise-std 0.0)
          (grad-clip #f)
          (y-min #f)
          (y-max #f)
          (project-y #f)
          (init-y #f)
          (y-shape #f)
          (init-std 0.0)
          (candidates #f)
          (tol 1e-6)
          (loss-type 'cd)        ; 'cd | 'hinge | 'margin | 'log | 'contrastive | 'nll | 'perceptron | 'energy
          (margin 1.0)
          (beta 1.0)
          (energy-reg 0.0)
          (neg-from-pos? #f)     ; for CD: initialize negative inference near positive y
          (neg-noise-std 0.1))   ; perturbation std when neg-from-pos? is #t

  (constructor args
    "Construct `(EBM [energy-net-or-fn] ['key val ...])`."
    (let* ((has-fn (and (not (null? args)) (not (symbol? (car args)))))
           (efn    (if has-fn (car args) #f))
           (opts   (if has-fn (cdr args) args)))
      (when efn (setq energy-fn efn))
      (when (not (null? opts))
        (apply send self 'configure! opts))
      (when (and (not (eq? infer-mode 'custom)) candidates (not (eq? infer-mode 'gd)))
        (setq infer-mode 'discrete))))

  (method (configure! . opts)
    "Update one or more EBM configuration options:
'energy-fn, 'infer-mode, 'infer-fn, 'steps, 'step-size, 'momentum, 'noise-std,
'grad-clip, 'y-min, 'y-max, 'project-y, 'init-y, 'y-shape, 'init-std, 'candidates,
'tol, 'loss-type, 'margin, 'beta, 'energy-reg, 'neg-from-pos?, 'neg-noise-std, 'device."
    (let loop ((xs opts))
      (when (not (null? xs))
        (when (null? (cdr xs))
          (error "EBM.configure!: option missing value:" (car xs)))
        (let ((k (car xs)) (v (cadr xs)))
          (cond ((eq? k 'energy-fn)     (setq energy-fn v))
                ((eq? k 'infer-mode)    (setq infer-mode v))
                ((eq? k 'infer-fn)      (setq infer-fn v))
                ((eq? k 'steps)         (setq steps v))
                ((eq? k 'step-size)     (setq step-size v))
                ((eq? k 'momentum)      (setq momentum v))
                ((eq? k 'noise-std)     (setq noise-std v))
                ((eq? k 'grad-clip)     (setq grad-clip v))
                ((eq? k 'y-min)         (setq y-min v))
                ((eq? k 'y-max)         (setq y-max v))
                ((eq? k 'project-y)     (setq project-y v))
                ((eq? k 'init-y)        (setq init-y v))
                ((eq? k 'y-shape)       (setq y-shape v))
                ((eq? k 'init-std)      (setq init-std v))
                ((eq? k 'candidates)    (setq candidates v))
                ((eq? k 'tol)           (setq tol v))
                ((eq? k 'loss-type)     (setq loss-type v))
                ((eq? k 'margin)        (setq margin v))
                ((eq? k 'beta)          (setq beta v))
                ((eq? k 'energy-reg)    (setq energy-reg v))
                ((eq? k 'neg-from-pos?) (setq neg-from-pos? v))
                ((eq? k 'neg-noise-std) (setq neg-noise-std v))
                ((eq? k 'device)        (setq device v))
                (else (error "EBM.configure!: unknown option:" k))))
        (loop (cddr xs))))
    self)

  (method (submodules)
    (if (and energy-fn (is-a? energy-fn Module))
        (list energy-fn)
        '()))

  (method (forward . args)
    "Callable forward pass delegates directly to `(energy ...)`."
    (apply send self 'energy args))

  (method (energy . args)
    "Evaluate scalar energy F(x, y) (or F(x1, ..., xk, y) / F(y)).
Override in subclasses or pass an `energy-fn` Module/closure to `(EBM energy-fn ...)`."
    (if energy-fn
        (%ebm-scalar-energy (apply energy-fn args))
        (error "EBM.energy: override (method (energy x y) ...) in a subclass or pass an energy-fn to (EBM fn)")))

  (method (energy-multi obs-list y)
    "Evaluate scalar energy F(obs..., y) where `obs-list` is a list of 0, 1, or N observed inputs."
    (%ebm-scalar-energy (apply send self 'energy (append obs-list (list y)))))

  ;; ---- Discrete Candidate Utilities ----

  (method (energies-over-candidates x . rest)
    "Evaluate F(x, y_k) for every candidate y_k in `cands` (list of candidates or Tensor [K, ...]).
Optional args: `[cands=self.candidates] ['per-sample #f]`.
Returns energy tensor of shape `[B, K]` (or `[K]` if unbatched)."
    (let* ((cands-arg (if (and (not (null? rest)) (not (symbol? (car rest))))
                          (car rest)
                          candidates))
           (opts      (if (and (not (null? rest)) (not (symbol? (car rest))))
                          (cdr rest)
                          rest))
           (cfg       (%nn-parse-opts opts '((per-sample . #f))))
           (per-samp? (dict-ref cfg 'per-sample #f))
           (obs-list  (if (eq? x #f) '() (list x))))
      (self 'energies-over-candidates-multi obs-list cands-arg per-samp?)))

  (method (energies-over-candidates-multi obs-list cands per-samp?)
    (when (not cands)
      (error "EBM.energies-over-candidates: no candidates provided"))
    (let ((dev (%ebm-infer-device obs-list device)))
      (cond
        ((and per-samp? (tensor? cands))
         ;; cands has shape [B, K, ...]
         (let* ((k (cands 'size 1))
                (es (let loop ((i 0) (acc '()))
                      (if (= i k)
                          (reverse acc)
                          (let ((yk (cands 'select 1 i)))
                            (loop (+ i 1)
                                  (cons (self 'energy-multi obs-list
                                              (if (eq? (yk 'device) dev) yk (yk 'to dev)))
                                        acc)))))))
           (tensor-stack es -1)))
        ((tensor? cands)
         ;; Shared candidates tensor [K, ...]
         (let* ((k (cands 'size 0))
                (es (let loop ((i 0) (acc '()))
                      (if (= i k)
                          (reverse acc)
                          (let* ((yk-raw (cands 'select 0 i))
                                 (yk     (%ebm-broadcast-candidate yk-raw obs-list dev)))
                            (loop (+ i 1)
                                  (cons (self 'energy-multi obs-list yk) acc)))))))
           (tensor-stack es -1)))
        ((list? cands)
         (let ((es (map (lambda (c)
                          (self 'energy-multi obs-list (%ebm-broadcast-candidate c obs-list dev)))
                        cands)))
           (tensor-stack es -1)))
        (else
         (error "EBM.energies-over-candidates: candidates must be a list or Tensor")))))

  (method (gibbs-probs x . rest)
    "Compute Boltzmann/Gibbs distribution P(y_k | x) = exp(-beta * F(x, y_k)) / Z.
Usage: `(ebm 'gibbs-probs x [cands] [beta=self.beta])`."
    (let* ((cands (if (and (>= (length rest) 1) (car rest)) (car rest) candidates))
           (b     (if (>= (length rest) 2) (cadr rest) beta))
           (es    (self 'energies-over-candidates x cands)))
      ((es 'mul (- b)) 'softmax -1)))

  (method (free-energy x . rest)
    "Compute free energy over discrete candidates:
  beta = #f (zero-temperature): F(x) = min_y F(x, y)
  beta > 0  (soft free energy): F_beta(x) = -(1/beta) * log sum_y exp(-beta * F(x, y)).
Usage: `(ebm 'free-energy x [cands] [beta=#f])`."
    (let* ((cands (if (and (>= (length rest) 1) (car rest)) (car rest) candidates))
           (b     (if (>= (length rest) 2) (cadr rest) #f))
           (es    (self 'energies-over-candidates x cands)))
      (if (not b)
          (car (es 'min -1))
          (let* ((scaled (es 'mul (- b)))
                 (m      (car (scaled 'max -1 #t)))
                 (lse    ((m 'squeeze -1) 'add ((((scaled 'sub m) 'exp) 'sum -1) 'log))))
            (lse 'div (- b))))))

  ;; ---- Inference: y* = argmin_y F(x, y) ----

  (method (infer-discrete-multi obs-list cands per-samp?)
    (let* ((dev     (%ebm-infer-device obs-list device))
           (es      (self 'energies-over-candidates-multi obs-list cands per-samp?))
           (mres    (es 'min -1))
           (min-e   (car mres))
           (best-i  (cadr mres))
           (batched (>= (es 'ndim) 2))
           (y-star
            (cond
              ((and per-samp? (tensor? cands))
               (let ((b (cands 'size 0)))
                 (tensor-stack
                  (let loop ((i 0) (acc '()))
                    (if (= i b)
                        (reverse acc)
                        (let ((idx ((best-i 'select 0 i) 'item)))
                          (loop (+ i 1)
                                (cons ((cands 'select 0 i) 'select 0 idx) acc)))))
                  0)))
              ((tensor? cands)
               (let ((ct (if (eq? (cands 'device) dev) cands (cands 'to dev))))
                 (if batched
                     (ct 'index-select 0 best-i)
                     (ct 'select 0 (best-i 'item)))))
              ((list? cands)
               (cond
                 ((null? cands) (error "EBM.infer-discrete: empty candidate list"))
                 ((tensor? (car cands))
                  (let ((ct (tensor-stack
                             (map (lambda (t) (if (eq? (t 'device) dev) t (t 'to dev))) cands)
                             0)))
                    (if batched
                        (ct 'index-select 0 best-i)
                        (ct 'select 0 (best-i 'item)))))
                 ((integer? (car cands))
                  (let ((ct (tensor cands 'dtype 'int64 'device dev)))
                    (if batched
                        (ct 'index-select 0 best-i)
                        ((ct 'select 0 (best-i 'item)) 'item))))
                 (else
                  (if batched
                      (map (lambda (i) (list-ref cands ((best-i 'select 0 i) 'item)))
                           (iota (es 'size 0)))
                      (list-ref cands (best-i 'item))))))
              (else (error "EBM.infer-discrete: invalid candidates")))))
      (let ((info (make-dict)))
        (dict-set! info 'y y-star)
        (dict-set! info 'energy min-e)
        (dict-set! info 'energies es)
        (dict-set! info 'index best-i)
        info)))

  (method (infer-gd-multi obs-list cfg)
    (let* ((y0-opt   (dict-ref cfg 'y-init #f))
           (n-steps  (dict-ref cfg 'steps steps))
           (lr       (dict-ref cfg 'step-size step-size))
           (mom      (dict-ref cfg 'momentum momentum))
           (nstd     (dict-ref cfg 'noise-std noise-std))
           (gclip    (dict-ref cfg 'grad-clip grad-clip))
           (ymin     (dict-ref cfg 'y-min y-min))
           (ymax     (dict-ref cfg 'y-max y-max))
           (proj     (dict-ref cfg 'project-y project-y))
           (ifn      (dict-ref cfg 'init-y init-y))
           (ysh      (dict-ref cfg 'y-shape y-shape))
           (istd     (dict-ref cfg 'init-std init-std))
           (stop-tol (dict-ref cfg 'tol tol))
           (cgraph?  (dict-ref cfg 'create-graph? #f))
           (rec-tr?  (dict-ref cfg 'return-trajectory #f))
           (y0       (if y0-opt y0-opt (%ebm-make-init obs-list ifn ysh istd device)))
           (cur-obs  (if cgraph?
                         obs-list
                         (map (lambda (o) (if (tensor? o) (o 'detach) o)) obs-list))))
      (enable-grad
        (let* ((y-start (tensor-requires-grad! ((y0 'detach) 'clone) #t))
               (res
                (let loop ((t 0) (y y-start) (vel #f) (traj '()))
                  (if (>= t n-steps)
                      (list y t (reverse traj))
                      (let* ((e      (self 'energy-multi cur-obs y))
                             (e-sum  (if (= (e 'ndim) 0) e (e 'sum)))
                             (g-raw  (car (autograd-grad e-sum y #f cgraph? cgraph?)))
                             (g      (if (and gclip (> gclip 0.0))
                                         (g-raw 'clamp (- gclip) gclip)
                                         g-raw))
                             (new-tr (if rec-tr? (cons ((e 'detach) 'mean) traj) traj)))
                        (if (and (not cgraph?) (= nstd 0.0) stop-tol (> stop-tol 0.0)
                                 (< (((g 'abs) 'max) 'item) stop-tol))
                            (list y t (reverse new-tr))
                            (let* ((next-vel (if (> mom 0.0)
                                                 (if vel ((vel 'mul mom) 'add g) g)
                                                 #f))
                                   (dir      (if next-vel next-vel g))
                                   (y-step   (y 'sub (dir 'mul lr)))
                                   (y-noisy  (if (> nstd 0.0)
                                                 (y-step 'add ((tensor-randn-like y-step)
                                                               'mul (* nstd (sqrt (* 2.0 lr)))))
                                                 y-step))
                                   (y-proj   (%ebm-clamp-and-project y-noisy ymin ymax proj)))
                              (if cgraph?
                                  (loop (+ t 1) y-proj next-vel new-tr)
                                  (loop (+ t 1)
                                        (tensor-requires-grad! (y-proj 'detach) #t)
                                        (if next-vel (next-vel 'detach) #f)
                                        new-tr)))))))))
          (let* ((y-final (if cgraph? (car res) ((car res) 'detach)))
                 (t-run   (cadr res))
                 (traj    (caddr res))
                 (e-final (if cgraph?
                              (self 'energy-multi cur-obs y-final)
                              (no-grad (self 'energy-multi cur-obs y-final))))
                 (info    (make-dict)))
            (dict-set! info 'y y-final)
            (dict-set! info 'energy e-final)
            (dict-set! info 'steps-run t-run)
            (when rec-tr? (dict-set! info 'trajectory traj))
            info)))))

  (method (infer-multi-info obs-list . opts)
    "Run inference y* = argmin_y F(obs..., y) and return a diagnostic dict containing
at least `'y` and `'energy` (plus `'steps-run` / `'trajectory` for GD or `'energies` / `'index` for discrete)."
    (let* ((cfg   (%nn-parse-opts opts
                    (list (cons 'mode              #f)
                          (cons 'y-init            #f)
                          (cons 'steps             steps)
                          (cons 'step-size         step-size)
                          (cons 'momentum          momentum)
                          (cons 'noise-std         noise-std)
                          (cons 'grad-clip         grad-clip)
                          (cons 'y-min             y-min)
                          (cons 'y-max             y-max)
                          (cons 'project-y         project-y)
                          (cons 'init-y            init-y)
                          (cons 'y-shape           y-shape)
                          (cons 'init-std          init-std)
                          (cons 'candidates        candidates)
                          (cons 'per-sample        #f)
                          (cons 'tol               tol)
                          (cons 'create-graph?     #f)
                          (cons 'return-trajectory #f))))
           (cands (dict-ref cfg 'candidates #f))
           (m-opt (dict-ref cfg 'mode #f))
           (mode  (cond (m-opt m-opt)
                        ((eq? infer-mode 'custom) 'custom)
                        ((and cands (not (dict-ref cfg 'y-init #f))) 'discrete)
                        (else infer-mode))))
      (cond
        ((eq? mode 'custom)
         (when (not infer-fn)
           (error "EBM.infer: infer-mode is 'custom but no 'infer-fn was provided"))
         (let ((r (infer-fn self obs-list cfg)))
           (if (dict? r)
               r
               (let ((d (make-dict)))
                 (dict-set! d 'y r)
                 (dict-set! d 'energy (self 'energy-multi obs-list r))
                 d))))
        ((eq? mode 'discrete)
         (self 'infer-discrete-multi obs-list cands (dict-ref cfg 'per-sample #f)))
        (else
         (self 'infer-gd-multi obs-list cfg)))))

  (method (infer-info x . opts)
    "Run inference y* = argmin_y F(x, y) and return diagnostic dict (`'y`, `'energy`, ...).
Pass `x = #f` for unconditional EBMs F(y)."
    (let ((obs (if (eq? x #f) '() (list x))))
      (apply send self 'infer-multi-info obs opts)))

  (method (infer x . opts)
    "Infer y* = argmin_y F(x, y). Pass `x = #f` for unconditional EBMs F(y).
Options override defaults: 'mode, 'y-init, 'steps, 'step-size, 'momentum, 'noise-std,
'grad-clip, 'y-min, 'y-max, 'project-y, 'candidates, 'per-sample, 'tol, 'create-graph?."
    (dict-ref (apply send self 'infer-info x opts) 'y))

  (method (infer-multi obs-list . opts)
    "Infer y* = argmin_y F(x1, ..., xk, y) for 0, 1, or N observed inputs in `obs-list`."
    (dict-ref (apply send self 'infer-multi-info obs-list opts) 'y))

  ;; ---- Training Loss (Compatible with `Trainer` 'loss-fn 'model-loss) ----

  (method (sample-negative x y . opts)
    "Generate a contrastive negative sample y_neg by running inference from y (if `neg-from-pos?`)
or from default initialization. Returns detached `y_neg`."
    (if (and neg-from-pos? (tensor? y))
        (let* ((y0 (if (> neg-noise-std 0.0)
                       ((y 'detach) 'add ((tensor-randn-like y) 'mul neg-noise-std))
                       (y 'detach)))
               (y0c (%ebm-clamp-and-project y0 y-min y-max project-y)))
          (apply send self 'infer x 'y-init y0c opts))
        (apply send self 'infer x opts)))

  (method (loss x y . opts)
    "Compute EBM training loss for observed `x` and ground-truth `y`.
Controlled by `'loss-type` (or overridden in `opts`):
  'nll         — Gibbs NLL over `candidates` (`y` is int64 class index tensor [B])
  'cd          — Contrastive Divergence E(x, y) - E(x, y_neg) + reg*(E_+^2 + E_-^2)
  'hinge/'margin — Margin loss max(0, margin + E(x, y) - E(x, y_neg))
  'log         — Smooth log loss (1/beta)*log(1 + exp(beta*(E(x, y) - E(x, y_neg))))
  'contrastive — Hadsell-Chopra-LeCun loss E_+ + max(0, margin - E_-)
  'perceptron  — Perceptron loss E(x, y) - E(x, y_neg)
  'energy      — Direct energy minimization mean(E(x, y))
Pass `'y-neg <tensor>` in `opts` to supply explicit negatives instead of running inference."
    (let* ((cfg    (%nn-parse-opts opts
                     (list (cons 'loss-type  loss-type)
                           (cons 'y-neg      #f)
                           (cons 'candidates candidates)
                           (cons 'margin     margin)
                           (cons 'beta       beta)
                           (cons 'energy-reg energy-reg))))
           (ltype  (dict-ref cfg 'loss-type loss-type))
           (cands  (dict-ref cfg 'candidates candidates))
           (m      (dict-ref cfg 'margin margin))
           (b      (dict-ref cfg 'beta beta))
           (ereg   (dict-ref cfg 'energy-reg energy-reg))
           (y-neg  (dict-ref cfg 'y-neg #f)))
      (cond
        ((eq? ltype 'nll)
         (let ((es (self 'energies-over-candidates x cands)))
           (ebm-nll-loss es y b)))
        ((eq? ltype 'energy)
         (ebm-energy-loss (self 'energy x y)))
        (else
         (let* ((yn    (if y-neg y-neg (self 'sample-negative x y)))
                (e-pos (self 'energy x y))
                (e-neg (self 'energy x yn)))
           (cond ((or (eq? ltype 'hinge) (eq? ltype 'margin))
                  (ebm-hinge-loss e-pos e-neg m))
                 ((eq? ltype 'log)
                  (ebm-log-loss e-pos e-neg b))
                 ((eq? ltype 'contrastive)
                  (ebm-contrastive-loss e-pos e-neg m))
                 ((eq? ltype 'perceptron)
                  (ebm-perceptron-loss e-pos e-neg))
                 ((eq? ltype 'cd)
                  (ebm-cd-loss e-pos e-neg ereg))
                 ((procedure? ltype)
                  (ltype e-pos e-neg))
                 (else
                  (error "EBM.loss: unknown loss-type:" ltype)))))))))

;; ============================================================================
;; LatentEBM — Latent-Variable Energy-Based Model: F(x, y) = min_z E(x, y, z)
;; ============================================================================

(define-class LatentEBM (EBM)
  "Latent-Variable Energy-Based Model (LeCun et al., 2006) with energy E(x, y, z).
Computes the marginal/free energy by minimizing (or soft-marginalizing) over latent z:
  Zero-temperature (`z-beta = #f`):  F(x, y) = min_{z in Z} E(x, y, z)
  Soft free energy (`z-beta > 0`):   F_beta(x, y) = -(1/beta) log sum_{z in Z} exp(-beta E(x, y, z))

Because `LatentEBM` inherits from `EBM`, `(ebm 'infer x ...)`, `(ebm 'loss x y)`,
and `Trainer` all work automatically via the Envelope Theorem (or unrolled `z-create-graph?`).

Usage:
  (define l-ebm (LatentEBM joint-net 'z-shape '(4) 'z-steps 30 'z-step-size 0.1))
  ;; or discrete latent variable:
  (define l-ebm (LatentEBM joint-net 'z-candidates z-cands 'z-beta #f))
  ;; or subclass and override `(joint-energy x y z)`."
  (fields (joint-energy-fn #f)
          (z-infer-mode 'gd)    ; 'gd | 'discrete
          (z-steps 30)
          (z-step-size 0.1)
          (z-momentum 0.0)
          (z-shape #f)
          (z-init-std 0.0)
          (init-z #f)
          (z-candidates #f)
          (z-beta #f)           ; #f = min_z (zero-temp), number > 0 = soft free energy over discrete z
          (z-min #f)
          (z-max #f)
          (project-z #f)
          (z-tol 1e-6)
          (z-create-graph? #f))

  (constructor args
    "Construct `(LatentEBM [joint-energy-fn] ['z-shape ...] ['z-steps ...] [EBM opts...])`."
    (let* ((has-fn (and (not (null? args)) (not (symbol? (car args)))))
           (jfn    (if has-fn (car args) #f))
           (opts   (if has-fn (cdr args) args))
           (ebm-opts '()))
      (when jfn (setq joint-energy-fn jfn))
      (let loop ((xs opts))
        (when (not (null? xs))
          (when (null? (cdr xs))
            (error "LatentEBM: option missing value:" (car xs)))
          (let ((k (car xs)) (v (cadr xs)))
            (cond ((eq? k 'joint-energy-fn) (setq joint-energy-fn v))
                  ((eq? k 'z-infer-mode)    (setq z-infer-mode v))
                  ((eq? k 'z-steps)         (setq z-steps v))
                  ((eq? k 'z-step-size)     (setq z-step-size v))
                  ((eq? k 'z-momentum)      (setq z-momentum v))
                  ((eq? k 'z-shape)         (setq z-shape v))
                  ((eq? k 'z-init-std)      (setq z-init-std v))
                  ((eq? k 'init-z)          (setq init-z v))
                  ((eq? k 'z-candidates)    (setq z-candidates v) (setq z-infer-mode 'discrete))
                  ((eq? k 'z-beta)          (setq z-beta v))
                  ((eq? k 'z-min)           (setq z-min v))
                  ((eq? k 'z-max)           (setq z-max v))
                  ((eq? k 'project-z)       (setq project-z v))
                  ((eq? k 'z-tol)           (setq z-tol v))
                  ((eq? k 'z-create-graph?) (setq z-create-graph? v))
                  (else (set! ebm-opts (append ebm-opts (list k v))))))
          (loop (cddr xs))))
      (when (not (null? ebm-opts))
        (apply send self 'configure! ebm-opts))))

  (method (submodules)
    (if (and joint-energy-fn (is-a? joint-energy-fn Module))
        (list joint-energy-fn)
        '()))

  (method (joint-energy x y z)
    "Evaluate joint energy E(x, y, z). Override in subclasses or pass `joint-energy-fn`."
    (if joint-energy-fn
        (%ebm-scalar-energy (joint-energy-fn x y z))
        (error "LatentEBM.joint-energy: override (method (joint-energy x y z) ...) or pass joint-energy-fn")))

  (method (infer-latent x y . opts)
    "Find optimal latent variable z* = argmin_z E(x, y, z)."
    (let* ((cfg     (%nn-parse-opts opts
                      (list (cons 'z-init          #f)
                            (cons 'z-steps         z-steps)
                            (cons 'z-step-size     z-step-size)
                            (cons 'z-momentum      z-momentum)
                            (cons 'z-candidates    z-candidates)
                            (cons 'z-tol           z-tol)
                            (cons 'z-create-graph? z-create-graph?))))
           (zcands  (dict-ref cfg 'z-candidates z-candidates))
           (obs-xy  (list x y))
           (dev     (%ebm-infer-device obs-xy device)))
      (if (or (eq? z-infer-mode 'discrete) zcands)
          ;; Discrete latent minimization
          (let* ((c-list (if (tensor? zcands)
                             (map (lambda (i) (zcands 'select 0 i)) (iota (zcands 'size 0)))
                             zcands))
                 (es     (tensor-stack
                          (map (lambda (zk)
                                 (self 'joint-energy x y (%ebm-broadcast-candidate zk obs-xy dev)))
                               c-list)
                          -1))
                 (best-i (cadr (es 'min -1)))
                 (ct     (if (tensor? zcands)
                             (if (eq? (zcands 'device) dev) zcands (zcands 'to dev))
                             (tensor-stack
                              (map (lambda (t) (if (eq? (t 'device) dev) t (t 'to dev))) c-list)
                              0))))
            (if (>= (es 'ndim) 2)
                (ct 'index-select 0 best-i)
                (ct 'select 0 (best-i 'item))))
          ;; Continuous GD latent minimization
          (let* ((z0-opt  (dict-ref cfg 'z-init #f))
                 (ns      (dict-ref cfg 'z-steps z-steps))
                 (lr      (dict-ref cfg 'z-step-size z-step-size))
                 (mom     (dict-ref cfg 'z-momentum z-momentum))
                 (ztol    (dict-ref cfg 'z-tol z-tol))
                 (cgraph? (dict-ref cfg 'z-create-graph? z-create-graph?))
                 (z0      (if z0-opt z0-opt (%ebm-make-init obs-xy init-z z-shape z-init-std device)))
                 (xd      (if (and (not cgraph?) (tensor? x)) (x 'detach) x))
                 (yd      (if (and (not cgraph?) (tensor? y)) (y 'detach) y)))
            (enable-grad
              (let ((z-start (tensor-requires-grad! ((z0 'detach) 'clone) #t)))
                (let loop ((t 0) (z z-start) (vel #f))
                  (if (>= t ns)
                      (if cgraph? z (z 'detach))
                      (let* ((e     (self 'joint-energy xd yd z))
                             (e-sum (if (= (e 'ndim) 0) e (e 'sum)))
                             (g     (car (autograd-grad e-sum z #f cgraph? cgraph?))))
                        (if (and (not cgraph?) ztol (> ztol 0.0)
                                 (< (((g 'abs) 'max) 'item) ztol))
                            (z 'detach)
                            (let* ((nvel (if (> mom 0.0) (if vel ((vel 'mul mom) 'add g) g) #f))
                                   (dir  (if nvel nvel g))
                                   (zn   (%ebm-clamp-and-project (z 'sub (dir 'mul lr))
                                                                 z-min z-max project-z)))
                              (if cgraph?
                                  (loop (+ t 1) zn nvel)
                                  (loop (+ t 1)
                                        (tensor-requires-grad! (zn 'detach) #t)
                                        (if nvel (nvel 'detach) #f))))))))))))))

  (method (energy x y)
    "Compute free energy F(x, y) = min_z E(x, y, z) (or soft free energy when `z-beta` is set)."
    (if (and z-beta (or (eq? z-infer-mode 'discrete) z-candidates))
        ;; Soft log-sum-exp free energy over discrete latent candidates
        (let* ((obs-xy (list x y))
               (dev    (%ebm-infer-device obs-xy device))
               (c-list (if (tensor? z-candidates)
                           (map (lambda (i) (z-candidates 'select 0 i)) (iota (z-candidates 'size 0)))
                           z-candidates))
               (es     (tensor-stack
                        (map (lambda (zk)
                               (self 'joint-energy x y (%ebm-broadcast-candidate zk obs-xy dev)))
                             c-list)
                        -1))
               (scaled (es 'mul (- z-beta)))
               (m      (car (scaled 'max -1 #t)))
               (lse    ((m 'squeeze -1) 'add ((((scaled 'sub m) 'exp) 'sum -1) 'log))))
          (lse 'div (- z-beta)))
        ;; Zero-temperature free energy F(x, y) = E(x, y, z*)
        (let ((z-star (self 'infer-latent x y)))
          (self 'joint-energy x y z-star))))

  (method (infer-joint x . opts)
    "Jointly minimize E(x, y, z) simultaneously over continuous (y, z) via gradient descent.
Returns a dict with `'y`, `'z`, `'energy`, and `'steps-run`."
    (let* ((cfg     (%nn-parse-opts opts
                      (list (cons 'y-init      #f)
                            (cons 'z-init      #f)
                            (cons 'steps       steps)
                            (cons 'step-size   step-size)
                            (cons 'z-step-size z-step-size)
                            (cons 'tol         tol))))
           (ns      (dict-ref cfg 'steps steps))
           (lr-y    (dict-ref cfg 'step-size step-size))
           (lr-z    (dict-ref cfg 'z-step-size z-step-size))
           (stop-t  (dict-ref cfg 'tol tol))
           (obs     (list x))
           (y0      (let ((yi (dict-ref cfg 'y-init #f)))
                      (if yi yi (%ebm-make-init obs init-y y-shape init-std device))))
           (z0      (let ((zi (dict-ref cfg 'z-init #f)))
                      (if zi zi (%ebm-make-init obs init-z z-shape z-init-std device))))
           (xd      (if (tensor? x) (x 'detach) x)))
      (enable-grad
        (let ((ys (tensor-requires-grad! ((y0 'detach) 'clone) #t))
              (zs (tensor-requires-grad! ((z0 'detach) 'clone) #t)))
          (let loop ((t 0) (y ys) (z zs))
            (if (>= t ns)
                (let* ((yf (y 'detach))
                       (zf (z 'detach))
                       (ef (no-grad (self 'joint-energy xd yf zf)))
                       (d  (make-dict)))
                  (dict-set! d 'y yf)
                  (dict-set! d 'z zf)
                  (dict-set! d 'energy ef)
                  (dict-set! d 'steps-run t)
                  d)
                (let* ((e     (self 'joint-energy xd y z))
                       (e-sum (if (= (e 'ndim) 0) e (e 'sum)))
                       (grads (autograd-grad e-sum (list y z)))
                       (gy    (car grads))
                       (gz    (cadr grads)))
                  (if (and stop-t (> stop-t 0.0)
                           (< (max (((gy 'abs) 'max) 'item) (((gz 'abs) 'max) 'item)) stop-t))
                      (loop ns y z)
                      (let ((yn (%ebm-clamp-and-project (y 'sub (gy 'mul lr-y)) y-min y-max project-y))
                            (zn (%ebm-clamp-and-project (z 'sub (gz 'mul lr-z)) z-min z-max project-z)))
                        (loop (+ t 1)
                              (tensor-requires-grad! (yn 'detach) #t)
                              (tensor-requires-grad! (zn 'detach) #t))))))))))))

;; ============================================================================
;; JointEmbeddingEBM — Siamese / JEPA-Style Compatibility Energy Model
;; ============================================================================

(define (%ebm-embedding-distance u v dist-kind)
  "Compute pairwise distance/energy between embeddings u and v of shape [B, D...] -> [B] (or [])."
  (let* ((batched (>= (u 'ndim) 2))
         (u-flat  (if batched (u 'flatten 1) u))
         (v-flat  (if batched (v 'flatten 1) v))
         (rdim    (if batched 1 0)))
    (cond
      ((procedure? dist-kind)
       (%ebm-scalar-energy (dist-kind u v)))
      ((eq? dist-kind 'l1)
       (((u-flat 'sub v-flat) 'abs) 'sum rdim))
      ((eq? dist-kind 'dot)
       (((u-flat 'mul v-flat) 'sum rdim) 'neg))
      ((eq? dist-kind 'cosine)
       (let* ((un (((u-flat 'mul u-flat) 'sum rdim #t) 'add 1e-8))
              (vn (((v-flat 'mul v-flat) 'sum rdim #t) 'add 1e-8))
              (u-n (u-flat 'div (un 'sqrt)))
              (v-n (v-flat 'div (vn 'sqrt)))
              (cos ((u-n 'mul v-n) 'sum rdim)))
         ((cos 'neg) 'add 1.0)))
      (else
       ;; Default 'l2: 0.5 * ||u - v||_2^2
       (let ((d (u-flat 'sub v-flat)))
         (((d 'mul d) 'sum rdim) 'mul 0.5))))))

(define-class JointEmbeddingEBM (EBM)
  "Joint-Embedding / Siamese / JEPA-style Energy-Based Model:
  F(x, y) = D(predictor(x-encoder(x)), y-encoder(y))

Usage:
  ;; Separate encoders for x and y:
  (define ebm (JointEmbeddingEBM enc-x enc-y 'distance 'l2))
  ;; Siamese (shared encoder when y-encoder is omitted or 'shared):
  (define ebm (JointEmbeddingEBM shared-enc 'shared 'distance 'cosine))
  ;; JEPA-style with a predictor mapping s_x -> s_y_hat:
  (define ebm (JointEmbeddingEBM enc-x enc-y 'predictor pred 'distance 'l2))

Supported `'distance` values: `'l2` (0.5*||u-v||^2), `'l1`, `'cosine` (1 - cos), `'dot` (-u.v),
or a custom procedure `(lambda (hx hy) -> [B])`."
  (fields x-encoder y-encoder
          (predictor #f)
          (distance 'l2)
          (shared-encoder? #f))

  (constructor (x-enc . rest)
    (let* ((has-y  (and (not (null? rest))
                        (or (eq? (car rest) 'shared)
                            (eq? (car rest) #f)
                            (not (symbol? (car rest))))))
           (y-arg  (if has-y (car rest) 'shared))
           (opts   (if has-y (cdr rest) rest))
           (ebm-opts '()))
      (setq x-encoder x-enc)
      (cond ((eq? y-arg 'shared)
             (setq y-encoder x-enc shared-encoder? #t))
            ((eq? y-arg #f)
             (setq y-encoder (Identity) shared-encoder? #f))
            (else
             (setq y-encoder y-arg shared-encoder? #f)))
      (let loop ((xs opts))
        (when (not (null? xs))
          (when (null? (cdr xs))
            (error "JointEmbeddingEBM: option missing value:" (car xs)))
          (let ((k (car xs)) (v (cadr xs)))
            (cond ((eq? k 'predictor) (setq predictor v))
                  ((eq? k 'distance)  (setq distance v))
                  (else (set! ebm-opts (append ebm-opts (list k v))))))
          (loop (cddr xs))))
      (when (not (null? ebm-opts))
        (apply send self 'configure! ebm-opts))))

  (method (submodules)
    (let ((mods '()))
      (when (and x-encoder (is-a? x-encoder Module))
        (set! mods (append mods (list x-encoder))))
      (when (and (not shared-encoder?) y-encoder (is-a? y-encoder Module))
        (set! mods (append mods (list y-encoder))))
      (when (and predictor (is-a? predictor Module))
        (set! mods (append mods (list predictor))))
      mods))

  (method (encode-x x)
    (let ((hx (if x-encoder (x-encoder x) x)))
      (if predictor (predictor hx) hx)))

  (method (encode-y y)
    (if y-encoder (y-encoder y) y))

  (method (energy x y)
    (%ebm-embedding-distance (self 'encode-x x) (self 'encode-y y) distance)))
