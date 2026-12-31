;; lib/nnlib/ebm.scm — Modular Energy-Based Models (`EBM < Cost`), Inference & Losses
;;
;; Inspired by LeCun et al. (2006), "A Tutorial on Energy-Based Learning".
;;
;; Design Philosophy:
;;   1. `Cost` (`lib/nnlib/cost.scm`, `< Module`) is the scalar-valued cost contract
;;      with `(cost 'input-specs)` declaring whether each input is continuous/discrete
;;      and whether gradients are available (`'grad?`).
;;   2. An `EBM` IS a `Cost` (`EBM < Cost`) equipped with **inference-by-search**:
;;        (ebm x ... y) / (ebm 'energy x ... y)  -> per-sample scalar energy [B]
;;        (ebm 'infer x ... ['method 'auto ...]) -> y* = argmin_y E(x, y) [s.t. constraints]
;;      Inspecting `(ebm 'input-specs)` and optional safety `constraints`, `EBM` can
;;      automatically choose an admissible optimizer (`LBFGSInfer`, `CGInfer`, `AdamInfer`,
;;      `GDInfer`, `LangevinInfer`, `CEMInfer`, `NevergradInfer`, `DiscreteInfer`, or
;;      Augmented Lagrangian `ConstrainedInfer`).
;;   3. Standalone `Inferencer` containers wrap any `Cost` or `EBM` and compose cleanly.
;;   4. Latent-variable elimination is itself an `EBM` (`MinEBM`, `FreeEnergyEBM`).
;;   5. Training objectives are separate `EBMLoss` modules wrapping an `EBM` / `Cost`.
;;
;; Provides:
;;   Functional Losses:
;;     ebm-energy-loss, ebm-perceptron-loss, ebm-hinge-loss (ebm-margin-loss),
;;     ebm-log-loss, ebm-contrastive-loss, ebm-nll-loss, ebm-cd-loss
;;   EBM Base & Composite Architectures (`< EBM < Cost < Module`):
;;     EBM, FunctionalEBM, RegressorEBM (FeedforwardEBM), JointEmbeddingEBM,
;;     SiameseEBM, MLPEBM, BilinearEBM, SumEBM, MinEBM, FreeEnergyEBM
;;   Inference Containers (`< Inferencer < Module`):
;;     Inferencer, GDInfer, AdamInfer, LBFGSInfer, CGInfer, LangevinInfer,
;;     DiscreteInfer, CEMInfer, NevergradInfer, ConstrainedInfer
;;   Training Loss Modules (`< EBMLoss < Module`):
;;     EBMLoss, DirectEnergyLoss, PerceptronLoss, HingeLoss (MarginLoss),
;;     LogLoss, ContrastiveLoss, GibbsNLLLoss, ContrastiveDivergenceLoss

;; ============================================================================
;; 1. Internal Tensor & Batch Helpers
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
                   (else  y))))
    (if project-y (project-y y1) y1)))

(define (%ebm-first-tensor obs-list)
  (let loop ((xs obs-list))
    (cond ((null? xs) #f)
          ((tensor? (car xs)) (car xs))
          (else (loop (cdr xs))))))

(define (%ebm-infer-batch-size obs-list)
  (let ((t (%ebm-first-tensor obs-list)))
    (if (and t (>= (t 'ndim) 1)) (t 'size 0) #f)))

(define (%ebm-infer-device obs-list default-dev)
  (let ((t (%ebm-first-tensor obs-list)))
    (if t (t 'device) default-dev)))

(define (%ebm-make-init obs-list init-fn shape-spec init-std default-dev)
  (cond
    (init-fn
     (if (null? obs-list) (init-fn) (apply init-fn obs-list)))
    (shape-spec
     (let* ((dev  (%ebm-infer-device obs-list default-dev))
            (bs   (%ebm-infer-batch-size obs-list))
            (full (if (and bs (not (null? obs-list)))
                      (cons bs shape-spec)
                      shape-spec)))
       (if (> init-std 0.0)
           ((tensor-randn full 'device dev) 'mul init-std)
           (tensor-zeros full 'device dev))))
    (else
     (error "Inferencer: provide 'y-init, 'init-y, or 'y-shape"))))

(define (%ebm-broadcast-candidate cand obs-list dev)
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

(define (%ebm-candidates->list cands)
  (cond
    ((list? cands) cands)
    ((tensor? cands)
     (let ((k (cands 'size 0)))
       (let loop ((i 0) (acc '()))
         (if (>= i k)
             (reverse acc)
             (loop (+ i 1) (cons (cands 'select 0 i) acc))))))
    (else (error "DiscreteInfer: candidates must be a list or Tensor [K, ...], got" cands))))

(define (%ebm-parse-obs-and-opts args)
  "Split `(x ... 'key val ...)` into `(obs-list . opts-list)` where `#f` means unconditional (no x)."
  (let loop ((xs args) (obs '()))
    (cond
      ((null? xs) (cons (reverse obs) '()))
      ((symbol? (car xs)) (cons (reverse obs) xs))
      ((and (null? obs) (eq? (car xs) #f))
       (cons '() (cdr xs)))
      (else (loop (cdr xs) (cons (car xs) obs))))))

(define (%ebm-split-ebm-and-opts args)
  "Split optional leading Cost/EBM/fn from keyword options so every `Inferencer` can be
constructed either bound `(LBFGSInfer ebm 'steps 20)` or unbound `(LBFGSInfer 'steps 20)`."
  (cond
    ((null? args)        (cons #f '()))
    ((eq? (car args) #f) (cons #f (cdr args)))
    ((symbol? (car args)) (cons #f args))
    (else                (cons (car args) (cdr args)))))

(define (%ebm-strip-opts opts keys)
  "Remove keyword pairs whose key is in `keys` from flat option list `opts`."
  (let loop ((xs opts) (acc '()))
    (cond
      ((null? xs) (reverse acc))
      ((null? (cdr xs)) (reverse (cons (car xs) acc)))
      ((memq (car xs) keys) (loop (cddr xs) acc))
      (else (loop (cddr xs) (cons (cadr xs) (cons (car xs) acc)))))))

;; ============================================================================
;; 2. Canonical Energy Loss Functionals (LeCun et al., 2006)
;; ============================================================================

(define (ebm-energy-loss e-pos . rest)
  "Direct/architectural energy loss: mean(E(x, y)). Optional `[reduction='mean]`."
  (let ((red (if (null? rest) 'mean (car rest))))
    (%ebm-reduce (%ebm-scalar-energy e-pos) red)))

(define (ebm-perceptron-loss e-pos e-neg . rest)
  "Perceptron EBM loss: mean(E(x, y) - E(x, y_neg)). Optional `[reduction='mean]`."
  (let* ((red (if (null? rest) 'mean (car rest)))
         (ep  (%ebm-scalar-energy e-pos))
         (en  (%ebm-scalar-energy e-neg))
         (ep2 (%ebm-align-pos-neg ep en)))
    (%ebm-reduce (ep2 'sub en) red)))

(define (ebm-hinge-loss e-pos e-neg . rest)
  "Generalized margin/hinge loss: mean(max(0, margin + E_pos - E_neg)).
Optional args: `[margin=1.0] [reduction='mean]`."
  (let* ((margin (if (>= (length rest) 1) (car rest) 1.0))
         (red    (if (>= (length rest) 2) (cadr rest) 'mean))
         (ep     (%ebm-scalar-energy e-pos))
         (en     (%ebm-scalar-energy e-neg))
         (ep2    (%ebm-align-pos-neg ep en)))
    (%ebm-reduce (nn-relu ((ep2 'sub en) 'add margin)) red)))

(define ebm-margin-loss ebm-hinge-loss "Alias for `ebm-hinge-loss`.")

(define (ebm-log-loss e-pos e-neg . rest)
  "Smooth log/softplus margin loss: mean((1/beta) * log(1 + exp(beta * (E_pos - E_neg)))).
Optional args: `[beta=1.0] [reduction='mean]`."
  (let* ((beta (if (>= (length rest) 1) (car rest) 1.0))
         (red  (if (>= (length rest) 2) (cadr rest) 'mean))
         (ep   (%ebm-scalar-energy e-pos))
         (en   (%ebm-scalar-energy e-neg))
         (ep2  (%ebm-align-pos-neg ep en)))
    (%ebm-reduce ((nn-softplus ((ep2 'sub en) 'mul beta)) 'div beta) red)))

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
  L(x, y) = E(x, y) + (1/beta) * log sum_{y'} exp(-beta * E(x, y')).
`energies` has shape [B, K]; `target-idx` is int64 [B]. Optional `[beta=1.0]`."
  (let* ((beta   (if (null? rest) 1.0 (car rest)))
         (logits (energies 'mul (- beta)))
         (ce     (nn-cross-entropy logits target-idx)))
    (if (= beta 1.0) ce (ce 'div beta))))

(define (ebm-cd-loss e-pos e-neg . rest)
  "Contrastive Divergence loss with optional L2 energy regularization:
  L = mean(E_pos - E_neg) + reg * mean(E_pos^2 + E_neg^2). Optional `[reg=0.0]`."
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
;; 3. `EBM` Base Class (`< Cost`) — Cost + Inference-by-Search
;; ============================================================================

(define-class EBM (Cost)
  "Energy-Based Model (`< Cost < Module`): a scalar `Cost` equipped with inference-by-search!

Inherits `(energy ...)`, `(energy-multi obs-list y)`, `(forward ...)`, and `(input-specs)`
from `Cost`, and adds built-in inference-by-search over the target/action variable `y`:
  - `(ebm 'infer x ... ['method 'auto | 'lbfgs | 'cg | 'adam | 'gd | 'langevin | 'cem | 'nevergrad | 'discrete ...])`
  - `(ebm 'infer-info x ... [opts...])` -> `#dict('y, 'energy, 'method, ...)`
  - Optional `constraints` (`Constraints` module) automatically solved via Augmented Lagrangian (`ConstrainedInfer`).
  - Optional default `inferencer` container attached directly to the EBM.

When `'method 'auto` is used, `EBM` inspects `(self 'input-specs)` (continuous vs discrete,
gradient availability) and `constraints` to pick an admissible search strategy automatically!

Subclassing example:
  (define-class Regressor (EBM)
    (fields net1 net2 (cost (MSECost)))
    (constructor (n1 n2) (setq net1 n1 net2 n2))
    (method (submodules) (list net1 net2 cost))
    (method (energy x y) (cost (net1 x) (net2 y))))"
  (fields (inferencer #f)
          (constraints #f))

  (method (default-inferencer . opts)
    "Pick a default `Inferencer` instance from `(self 'input-specs)` and `constraints`:
  - discrete (or `'candidates` provided) -> `DiscreteInfer`
  - continuous + differentiable          -> `LBFGSInfer`
  - continuous + non-differentiable      -> `CEMInfer`"
    (let* ((cfg     (%nn-parse-opts opts '((candidates . #f) (var-index . -1))))
           (vspec   (self 'input-spec (dict-ref cfg 'var-index -1)))
           (cands   (or (dict-ref cfg 'candidates #f)
                        (and vspec (dict-ref vspec 'candidates #f))))
           (v-type  (if vspec (dict-ref vspec 'type 'continuous) 'continuous))
           (v-grad? (if vspec (dict-ref vspec 'grad? #t) #t))
           (c-grad? (if constraints (constraints 'differentiable?) #t)))
      (cond
        ((or cands (eq? v-type 'discrete))
         (unless cands
           (error "EBM.default-inferencer: discrete search requires 'candidates (or candidates in input-specs)"))
         (DiscreteInfer self cands))
        ((and v-grad? c-grad?) (LBFGSInfer self))
        (else                  (CEMInfer self)))))

  (method (infer-multi-info obs-list . opts)
    "Polymorphic inference-by-search `y* = argmin_y E(obs..., y)` (subject to `constraints` if attached).
Pass any `Inferencer` object via `'inferencer <Inferencer>` (or attach one to field `inferencer`),
otherwise `EBM` picks a default `Inferencer` from `(self 'input-specs)`!
If `constraints` is set and the chosen inferencer is not already a `ConstrainedInfer`, wraps it
in `ConstrainedInfer` (Augmented Lagrangian) automatically."
    (let* ((cfg    (%nn-parse-opts opts '((inferencer . #f) (candidates . #f)
                                          (outer-steps . 6) (rho . 2.0) (rho-mult . 2.5) (tol . 1e-3))))
           (cands  (dict-ref cfg 'candidates #f))
           (vspec  (self 'input-spec -1))
           (bnds   (and vspec (dict-ref vspec 'bounds #f)))
           (inf0   (or (dict-ref cfg 'inferencer #f)
                       inferencer
                       (self 'default-inferencer 'candidates cands)))
           (runner (if (and constraints (not (is-a? inf0 ConstrainedInfer)))
                       (ConstrainedInfer self constraints inf0
                         'outer-steps (dict-ref cfg 'outer-steps 6)
                         'rho         (dict-ref cfg 'rho 2.0)
                         'rho-mult    (dict-ref cfg 'rho-mult 2.5)
                         'tol         (dict-ref cfg 'tol 1e-3))
                       inf0))
           ;; Inject input-spec bounds only if caller did not pass explicit 'y-min / 'y-max
           (pass-opts (append (%ebm-strip-opts opts '(inferencer outer-steps rho rho-mult tol))
                              (if (and bnds (not (memq 'y-min opts))) (list 'y-min (car bnds)) '())
                              (if (and bnds (not (memq 'y-max opts))) (list 'y-max (cadr bnds)) '())))
           (res (apply send runner 'infer-ebm self obs-list pass-opts)))
      (dict-set! res 'inferencer runner)
      res))

  (method (infer-multi obs-list . opts)
    "Infer `y* = argmin_y E(obs..., y)` for 0, 1, or N observed inputs."
    (dict-ref (apply send self 'infer-multi-info obs-list opts) 'y))

  (method (infer-info . args)
    "Infer `y* = argmin_y E(x..., y)` and return diagnostic `#dict`. Pass `#f` for unconditional `E(y)`."
    (let ((parsed (%ebm-parse-obs-and-opts args)))
      (apply send self 'infer-multi-info (car parsed) (cdr parsed))))

  (method (infer . args)
    "Infer `y* = argmin_y E(x..., y)`. Pass `#f` for unconditional `E(y)`."
    (dict-ref (apply send self 'infer-info args) 'y)))

;; ============================================================================
;; 4. Functional EBM Wrapper (Subclass of `EBM` < `Cost`)
;; ============================================================================

(define-class FunctionalEBM (EBM)
  "Wrap any Scheme procedure or Module `(lambda (x... y) -> energy)` as an `EBM` (`< Cost`).
Supports optional `'input-specs`, `'constraints`, and `'inferencer`!
Usage:
  (FunctionalEBM fn-or-module ['input-specs ...] ['constraints ...] ['inferencer ...])"
  (fields fn)
  (constructor (f . opts)
    (let ((cfg (%nn-parse-opts opts '((input-specs . #f) (constraints . #f) (inferencer . #f)))))
      (setq fn          f
            specs       (dict-ref cfg 'input-specs #f)
            constraints (dict-ref cfg 'constraints #f)
            inferencer  (dict-ref cfg 'inferencer #f)))
    (when (is-a? f Module) (setq device (field f 'device))))
  (method (submodules)
    (let ((ms (if (is-a? fn Module) (list fn) '())))
      (if (is-a? constraints Module) (cons constraints ms) ms)))
  (method (energy . args)
    (%ebm-scalar-energy (apply fn args))))

;; ============================================================================
;; 5. Trainable & Composite EBM Architectures (Subclasses of `EBM`)
;; ============================================================================

(define-class RegressorEBM (EBM)
  "Feedforward predictor + cost EBM: E(x, y) = (cost (net x) y).
Aliased as `FeedforwardEBM`.
Examples:
  (RegressorEBM (MLP 8 32) (MSECost))
  (RegressorEBM (ResNet18 'num-classes 10) (CrossEntropyCost))
Usage: (RegressorEBM net [cost=(MSECost)])"
  (fields net cost)
  (constructor (n . rest)
    (setq net  n
          cost (if (pair? rest) (car rest) (MSECost)))
    (when (is-a? cost Cost) (setq specs (cost 'input-specs)))
    (when (is-a? n Module) (setq device (field n 'device))))
  (method (submodules) (list net cost))
  (method (energy x y)
    (cost (net x) y)))

(define FeedforwardEBM RegressorEBM "Alias for `RegressorEBM`.")

(define-class JointEmbeddingEBM (EBM)
  "Asymmetric Joint-Embedding EBM: E(x, y) = (cost (net-x x) (net-y y)).
Usage: (JointEmbeddingEBM net-x net-y [cost=(MSECost)])"
  (fields net-x net-y cost)
  (constructor (nx ny . rest)
    (setq net-x nx
          net-y ny
          cost  (if (pair? rest) (car rest) (MSECost)))
    (when (is-a? cost Cost) (setq specs (cost 'input-specs)))
    (when (is-a? nx Module) (setq device (field nx 'device))))
  (method (submodules) (list net-x net-y cost))
  (method (encode-x x) (net-x x))
  (method (encode-y y) (net-y y))
  (method (energy x y)
    (cost (net-x x) (net-y y))))

(define-class SiameseEBM (EBM)
  "Weight-shared Siamese EBM: E(x, y) = (cost (encoder x) (encoder y)).
Usage: (SiameseEBM encoder [cost=(MSECost)])"
  (fields encoder cost)
  (constructor (enc . rest)
    (setq encoder enc
          cost    (if (pair? rest) (car rest) (MSECost)))
    (when (is-a? cost Cost) (setq specs (cost 'input-specs)))
    (when (is-a? enc Module) (setq device (field enc 'device))))
  (method (submodules) (list encoder cost))
  (method (encode x) (encoder x))
  (method (energy x y)
    (cost (encoder x) (encoder y))))

(define-class MLPEBM (EBM)
  "Direct neural compatibility EBM concatenating inputs along the last dim:
  E(x1, ..., xk, y) = net(concat(x1, ..., xk, y)).
Usage: (MLPEBM net)"
  (fields net)
  (constructor (n)
    (setq net n)
    (when (is-a? n Module) (setq device (field n 'device))))
  (method (submodules) (list net))
  (method (energy . args)
    (%ebm-scalar-energy
      (net (if (= (length args) 1) (car args) (tensor-cat args -1))))))

(define-class BilinearEBM (EBM)
  "Bilinear compatibility EBM: E(x, y) = - <W(x), y>.
Usage: (BilinearEBM in-dim out-dim ['bias #t] ['device 'cpu])"
  (fields proj)
  (constructor (in-dim out-dim . opts)
    (setq proj (apply Linear in-dim out-dim opts)
          device (field proj 'device)))
  (method (submodules) (list proj))
  (method (energy x y)
    ((((proj x) 'mul y) 'sum -1) 'neg)))

(define-class SumEBM (EBM)
  "Additive / weighted composite EBM: E(x..., y) = sum_i w_i * E_i(x..., y).
Accepts EBM instances or `(weight ebm)` pairs!
Usage:
  (SumEBM e1 e2 ...)
  (SumEBM (list (list 1.0 e1) (list 0.1 e2)))"
  (fields (terms '()))  ; list of (weight . ebm)
  (constructor args
    (let* ((items (if (and (= (length args) 1) (list? (car args))
                           (not (and (pair? (car args)) (number? (caar args)))))
                      (car args)
                      args))
           (parsed (map (lambda (it)
                          (if (and (pair? it) (number? (car it)))
                              (cons (car it) (cadr it))
                              (cons 1.0 it)))
                        items))
           (all-g? (let lp ((ts parsed) (ok #t))
                     (if (null? ts) ok
                         (lp (cdr ts) (and ok ((cdar ts) 'differentiable? -1))))))
           (any-d? (let lp ((ts parsed) (d #f))
                     (if (null? ts) d
                         (lp (cdr ts) (or d (eq? ((cdar ts) 'input-type -1) 'discrete)))))))
      (setq terms parsed
            specs (list (make-input-spec 'obs    'continuous all-g?)
                        (make-input-spec 'target (if any-d? 'mixed 'continuous) all-g?)))))
  (method (submodules)
    (map cdr terms))
  (method (energy . args)
    (let loop ((ts terms) (acc #f))
      (if (null? ts)
          acc
          (let* ((w   (caar ts))
                 (mod (cdar ts))
                 (e   (%ebm-scalar-energy (apply send mod 'energy args)))
                 (we  (if (= w 1.0) e (e 'mul w))))
            (loop (cdr ts) (if acc (acc 'add we) we)))))))

;; ============================================================================
;; 6. Inference Containers (`Inferencer < Module`)
;; ============================================================================

(define-class Inferencer (Module)
  "Abstract inference container computing `y* = argmin_y E(x, y)` on any `Cost` or `EBM`.
Can be constructed either bound to a specific EBM `(LBFGSInfer ebm 'steps 20)` or unbound
`(LBFGSInfer 'steps 20)` and passed polymorphically into `EBM.infer`, `ConstrainedInfer`,
or `JEPAbase.infer`!
Subclasses implement `(infer-multi-info obs-list . opts)` returning a `#dict` with `'y` and `'energy`."
  (fields (ebm #f))
  (constructor rest
    (let ((e (if (pair? rest) (car rest) #f)))
      (self 'set-ebm! e)))
  (method (set-ebm! e)
    (cond
      ((not e) (setq ebm #f))
      ((or (is-a? e Cost)
           (and (instance? e) (memq 'energy (class-methods (class-of e)))))
       (setq ebm e))
      (else (setq ebm (FunctionalEBM e))))
    (when (and (instance? ebm) (memq 'device (class-fields (class-of ebm))))
      (setq device (field ebm 'device)))
    self)
  (method (submodules) (if ebm (list ebm) '()))
  (method (energy . args)
    "Passthrough to the wrapped EBM's energy function."
    (apply send ebm 'energy args))
  (method (infer-ebm target-ebm obs-list . opts)
    "Polymorphically run this inferencer against `target-ebm` (temporarily binding `ebm` and restoring)."
    (let ((prev ebm)
          (prev-dev device))
      (self 'set-ebm! target-ebm)
      (try
        (let ((res (apply send self 'infer-multi-info obs-list opts)))
          (setq ebm prev device prev-dev)
          res)
        (catch err
          (setq ebm prev device prev-dev)
          (error err)))))
  (method (infer-multi-info obs-list . opts)
    (error "Inferencer.infer-multi-info: subclass must implement"))
  (method (infer-multi obs-list . opts)
    "Infer y* = argmin_y E(x1, ..., xk, y) for 0, 1, or N observed inputs."
    (dict-ref (apply send self 'infer-multi-info obs-list opts) 'y))
  (method (infer-info . args)
    "Infer and return full diagnostic dict `(y, energy, ...)`. Pass `#f` for unconditional E(y)."
    (let ((parsed (%ebm-parse-obs-and-opts args)))
      (apply send self 'infer-multi-info (car parsed) (cdr parsed))))
  (method (infer . args)
    "Infer y* = argmin_y E(x..., y). Pass `#f` for unconditional E(y)."
    (dict-ref (apply send self 'infer-info args) 'y))
  (method (forward . args)
    "Calling an Inferencer directly runs inference: `(solver x)` -> `y*`."
    (apply send self 'infer args)))

;; ---- 6a. Gradient Descent / Momentum / Projected GD Inferencer ----

(define-class GDInfer (Inferencer)
  "Gradient-descent inference container: minimizes E(x, y) over continuous y via GD / Momentum / Projected GD.
Supports optional differentiable unrolling (`'create-graph? #t`) for bilevel / meta-learning!
Usage:
  (GDInfer ebm ['steps 50] ['step-size 0.1] ['momentum 0.0] ['grad-clip #f]
               ['y-shape #f] ['init-y #f] ['init-std 0.0]
               ['y-min #f] ['y-max #f] ['project-y #f] ['tol 1e-6])"
  (fields (steps 50) (step-size 0.1) (momentum 0.0) (grad-clip #f)
          (y-shape #f) (init-y #f) (init-std 0.0)
          (y-min #f) (y-max #f) (project-y #f) (tol 1e-6))
  (constructor args
    (let* ((sp   (%ebm-split-ebm-and-opts args))
           (e    (car sp))
           (opts (cdr sp))
           (cfg  (%nn-parse-opts opts '((steps . 50) (step-size . 0.1) (momentum . 0.0)
                                        (grad-clip . #f) (y-shape . #f) (init-y . #f)
                                        (init-std . 0.0) (y-min . #f) (y-max . #f)
                                        (project-y . #f) (tol . 1e-6)))))
      (super 'init e)
      (setq steps     (dict-ref cfg 'steps 50)
            step-size (dict-ref cfg 'step-size 0.1)
            momentum  (dict-ref cfg 'momentum 0.0)
            grad-clip (dict-ref cfg 'grad-clip #f)
            y-shape   (dict-ref cfg 'y-shape #f)
            init-y    (dict-ref cfg 'init-y #f)
            init-std  (dict-ref cfg 'init-std 0.0)
            y-min     (dict-ref cfg 'y-min #f)
            y-max     (dict-ref cfg 'y-max #f)
            project-y (dict-ref cfg 'project-y #f)
            tol       (dict-ref cfg 'tol 1e-6))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg     (%nn-parse-opts opts
                      (list (cons 'steps steps) (cons 'step-size step-size)
                            (cons 'momentum momentum) (cons 'grad-clip grad-clip)
                            (cons 'y-shape y-shape) (cons 'init-y init-y)
                            (cons 'init-std init-std) (cons 'y-init #f)
                            (cons 'y-min y-min) (cons 'y-max y-max)
                            (cons 'project-y project-y) (cons 'tol tol)
                            (cons 'create-graph? #f) (cons 'return-trajectory #f))))
           (n-steps (dict-ref cfg 'steps steps))
           (lr      (dict-ref cfg 'step-size step-size))
           (mom     (dict-ref cfg 'momentum momentum))
           (gclip   (dict-ref cfg 'grad-clip grad-clip))
           (ymin    (dict-ref cfg 'y-min y-min))
           (ymax    (dict-ref cfg 'y-max y-max))
           (proj    (dict-ref cfg 'project-y project-y))
           (t-tol   (dict-ref cfg 'tol tol))
           (cg?     (dict-ref cfg 'create-graph? #f))
           (ret-tr? (dict-ref cfg 'return-trajectory #f))
           (y0-raw  (or (dict-ref cfg 'y-init #f)
                        (%ebm-make-init obs-list (dict-ref cfg 'init-y init-y)
                                        (dict-ref cfg 'y-shape y-shape)
                                        (dict-ref cfg 'init-std init-std)
                                        device)))
           (obs-det (if cg? obs-list
                        (map (lambda (o) (if (tensor? o) (o 'detach) o)) obs-list)))
           (y0      (if cg?
                        (if (y0-raw 'requires-grad?) y0-raw (tensor-requires-grad! (y0-raw 'clone) #t))
                        (tensor-requires-grad! ((y0-raw 'detach) 'clone) #t))))
      (enable-grad
        (let loop ((k 0) (y y0) (vel #f) (traj '()))
          (let* ((e-vec (ebm 'energy-multi obs-det y))
                 (e-sum (e-vec 'sum))
                 (traj2 (if ret-tr? (cons ((e-vec 'mean) 'detach) traj) traj)))
            (if (>= k n-steps)
                (let ((res (make-dict)))
                  (dict-set! res 'y (if cg? y (y 'detach)))
                  (dict-set! res 'energy (if cg? e-vec (e-vec 'detach)))
                  (dict-set! res 'steps-run k)
                  (when ret-tr? (dict-set! res 'trajectory (reverse traj2)))
                  res)
                (let* ((g0   (car (autograd-grad (list e-sum) (list y) '() cg? cg?)))
                       (gnrm (if (and gclip (> gclip 0.0))
                                 ((((g0 'mul g0) 'sum) 'sqrt) 'item)
                                 0.0))
                       (g    (if (and gclip (> gclip 0.0) (> gnrm gclip))
                                 (g0 'mul (/ gclip (+ gnrm 1e-8)))
                                 g0)))
                  (if (and (not cg?) (> t-tol 0.0) (< (((g 'abs) 'max) 'item) t-tol))
                      (let ((res (make-dict)))
                        (dict-set! res 'y (y 'detach))
                        (dict-set! res 'energy (e-vec 'detach))
                        (dict-set! res 'steps-run k)
                        (when ret-tr? (dict-set! res 'trajectory (reverse traj2)))
                        res)
                      (let* ((new-vel (if (> mom 0.0)
                                          (if vel ((vel 'mul mom) 'add g) g)
                                          g))
                             (step-t  (new-vel 'mul lr))
                             (y-next  (%ebm-clamp-and-project (y 'sub step-t) ymin ymax proj))
                             (y-leaf  (if cg? y-next (tensor-requires-grad! (y-next 'detach) #t)))
                             (v-keep  (if (and (> mom 0.0) (not cg?)) (new-vel 'detach) new-vel)))
                        (loop (+ k 1) y-leaf v-keep traj2)))))))))))

;; ---- 6b. Adam Adaptive-Step Inferencer ----

(define-class AdamInfer (Inferencer)
  "Adam-based continuous inference container for stiff or ill-conditioned energy landscapes.
Usage:
  (AdamInfer ebm ['steps 50] ['lr 0.05] ['beta1 0.9] ['beta2 0.999] ['eps 1e-8]
                 ['y-shape #f] ['init-y #f] ['init-std 0.0] ['y-min #f] ['y-max #f] ['project-y #f])"
  (fields (steps 50) (lr 0.05) (beta1 0.9) (beta2 0.999) (eps 1e-8)
          (y-shape #f) (init-y #f) (init-std 0.0)
          (y-min #f) (y-max #f) (project-y #f))
  (constructor args
    (let* ((sp   (%ebm-split-ebm-and-opts args))
           (e    (car sp))
           (opts (cdr sp))
           (cfg  (%nn-parse-opts opts '((steps . 50) (lr . 0.05) (beta1 . 0.9) (beta2 . 0.999)
                                        (eps . 1e-8) (y-shape . #f) (init-y . #f) (init-std . 0.0)
                                        (y-min . #f) (y-max . #f) (project-y . #f)))))
      (super 'init e)
      (setq steps     (dict-ref cfg 'steps 50)
            lr        (dict-ref cfg 'lr 0.05)
            beta1     (dict-ref cfg 'beta1 0.9)
            beta2     (dict-ref cfg 'beta2 0.999)
            eps       (dict-ref cfg 'eps 1e-8)
            y-shape   (dict-ref cfg 'y-shape #f)
            init-y    (dict-ref cfg 'init-y #f)
            init-std  (dict-ref cfg 'init-std 0.0)
            y-min     (dict-ref cfg 'y-min #f)
            y-max     (dict-ref cfg 'y-max #f)
            project-y (dict-ref cfg 'project-y #f))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg     (%nn-parse-opts opts
                      (list (cons 'steps steps) (cons 'lr lr)
                            (cons 'y-shape y-shape) (cons 'init-y init-y)
                            (cons 'init-std init-std) (cons 'y-init #f)
                            (cons 'y-min y-min) (cons 'y-max y-max)
                            (cons 'project-y project-y))))
           (n-steps (dict-ref cfg 'steps steps))
           (alpha   (dict-ref cfg 'lr lr))
           (ymin    (dict-ref cfg 'y-min y-min))
           (ymax    (dict-ref cfg 'y-max y-max))
           (proj    (dict-ref cfg 'project-y project-y))
           (y0-raw  (or (dict-ref cfg 'y-init #f)
                        (%ebm-make-init obs-list (dict-ref cfg 'init-y init-y)
                                        (dict-ref cfg 'y-shape y-shape)
                                        (dict-ref cfg 'init-std init-std)
                                        device)))
           (obs-det (map (lambda (o) (if (tensor? o) (o 'detach) o)) obs-list))
           (y0      (tensor-requires-grad! ((y0-raw 'detach) 'clone) #t))
           (m0      (tensor-zeros (y0 'shape) 'device (y0 'device)))
           (v0      (tensor-zeros (y0 'shape) 'device (y0 'device))))
      (enable-grad
        (let loop ((k 0) (y y0) (m m0) (v v0) (b1t 1.0) (b2t 1.0))
          (let* ((e-vec (ebm 'energy-multi obs-det y))
                 (e-sum (e-vec 'sum)))
            (if (>= k n-steps)
                (let ((res (make-dict)))
                  (dict-set! res 'y (y 'detach))
                  (dict-set! res 'energy (e-vec 'detach))
                  (dict-set! res 'steps-run k)
                  res)
                (let* ((g   ((car (autograd-grad (list e-sum) (list y))) 'detach))
                       (nm  ((m 'mul beta1) 'add (g 'mul (- 1.0 beta1))))
                       (nv  ((v 'mul beta2) 'add ((g 'mul g) 'mul (- 1.0 beta2))))
                       (nb1 (* b1t beta1))
                       (nb2 (* b2t beta2))
                       (mh  (nm 'div (- 1.0 nb1)))
                       (vh  (nv 'div (- 1.0 nb2)))
                       (upd ((mh 'div ((vh 'sqrt) 'add eps)) 'mul alpha))
                       (yn  (%ebm-clamp-and-project ((y 'detach) 'sub upd) ymin ymax proj)))
                  (loop (+ k 1) (tensor-requires-grad! yn #t) nm nv nb1 nb2)))))))))

;; ---- 6c. Langevin MCMC (SGLD) Sampler Inferencer ----

(define-class LangevinInfer (Inferencer)
  "Stochastic Gradient Langevin Dynamics (SGLD) sampler for EBM inference and Contrastive Divergence:
  y_{t+1} = y_t - step-size * grad_y E(x, y_t) + noise-std * N(0, I).
Usage:
  (LangevinInfer ebm ['steps 20] ['step-size 0.1] ['noise-std 0.05] ['grad-clip #f]
                     ['y-shape #f] ['init-y #f] ['init-std 1.0]
                     ['y-min #f] ['y-max #f] ['project-y #f])"
  (fields (steps 20) (step-size 0.1) (noise-std 0.05) (grad-clip #f)
          (y-shape #f) (init-y #f) (init-std 1.0)
          (y-min #f) (y-max #f) (project-y #f))
  (constructor args
    (let* ((sp   (%ebm-split-ebm-and-opts args))
           (e    (car sp))
           (opts (cdr sp))
           (cfg  (%nn-parse-opts opts '((steps . 20) (step-size . 0.1) (noise-std . 0.05)
                                        (grad-clip . #f) (y-shape . #f) (init-y . #f)
                                        (init-std . 1.0) (y-min . #f) (y-max . #f) (project-y . #f)))))
      (super 'init e)
      (setq steps     (dict-ref cfg 'steps 20)
            step-size (dict-ref cfg 'step-size 0.1)
            noise-std (dict-ref cfg 'noise-std 0.05)
            grad-clip (dict-ref cfg 'grad-clip #f)
            y-shape   (dict-ref cfg 'y-shape #f)
            init-y    (dict-ref cfg 'init-y #f)
            init-std  (dict-ref cfg 'init-std 1.0)
            y-min     (dict-ref cfg 'y-min #f)
            y-max     (dict-ref cfg 'y-max #f)
            project-y (dict-ref cfg 'project-y #f))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg     (%nn-parse-opts opts
                      (list (cons 'steps steps) (cons 'step-size step-size)
                            (cons 'noise-std noise-std) (cons 'grad-clip grad-clip)
                            (cons 'y-shape y-shape) (cons 'init-y init-y)
                            (cons 'init-std init-std) (cons 'y-init #f)
                            (cons 'y-min y-min) (cons 'y-max y-max)
                            (cons 'project-y project-y))))
           (n-steps (dict-ref cfg 'steps steps))
           (lr      (dict-ref cfg 'step-size step-size))
           (nstd    (dict-ref cfg 'noise-std noise-std))
           (gclip   (dict-ref cfg 'grad-clip grad-clip))
           (ymin    (dict-ref cfg 'y-min y-min))
           (ymax    (dict-ref cfg 'y-max y-max))
           (proj    (dict-ref cfg 'project-y project-y))
           (y0-raw  (or (dict-ref cfg 'y-init #f)
                        (%ebm-make-init obs-list (dict-ref cfg 'init-y init-y)
                                        (dict-ref cfg 'y-shape y-shape)
                                        (dict-ref cfg 'init-std init-std)
                                        device)))
           (obs-det (map (lambda (o) (if (tensor? o) (o 'detach) o)) obs-list))
           (y0      (tensor-requires-grad! ((y0-raw 'detach) 'clone) #t)))
      (enable-grad
        (let loop ((k 0) (y y0))
          (let* ((e-vec (ebm 'energy-multi obs-det y))
                 (e-sum (e-vec 'sum)))
            (if (>= k n-steps)
                (let ((res (make-dict)))
                  (dict-set! res 'y (y 'detach))
                  (dict-set! res 'energy (e-vec 'detach))
                  (dict-set! res 'steps-run k)
                  res)
                (let* ((g0   ((car (autograd-grad (list e-sum) (list y))) 'detach))
                       (gnrm (if (and gclip (> gclip 0.0))
                                 ((((g0 'mul g0) 'sum) 'sqrt) 'item)
                                 0.0))
                       (g    (if (and gclip (> gclip 0.0) (> gnrm gclip))
                                 (g0 'mul (/ gclip (+ gnrm 1e-8)))
                                 g0))
                       (step (g 'mul lr))
                       (y1   ((y 'detach) 'sub step))
                       (y2   (if (> nstd 0.0)
                                 (y1 'add ((tensor-randn (y 'shape) 'device (y 'device)) 'mul nstd))
                                 y1))
                       (y3   (%ebm-clamp-and-project y2 ymin ymax proj)))
                  (loop (+ k 1) (tensor-requires-grad! y3 #t))))))))))

;; ---- 6d. Discrete Candidate-Set Inferencer (Argmin, Gibbs Probs, Free Energy) ----

(define-class DiscreteInfer (Inferencer)
  "Exact inference container over a finite candidate set Y = {y_1, ..., y_K}.
Provides exact argmin, Boltzmann/Gibbs probabilities, and zero-/finite-temperature free energy.
Usage:
  (DiscreteInfer ebm candidates ['beta 1.0])
Methods:
  (d 'energies x)            -> [B, K] energy table over all candidates
  (d 'infer x)               -> best candidate y* for each sample
  (d 'gibbs-probs x [beta])  -> P(y | x) = softmax(-beta * E(x, y))
  (d 'free-energy x [beta])  -> min_y E(x, y) (or soft -(1/beta) log sum exp(-beta * E))"
  (fields candidates (beta 1.0))
  (constructor args
    ;; Supports (DiscreteInfer ebm cands ['beta 1.0]) OR unbound (DiscreteInfer cands ['beta 1.0]) / (DiscreteInfer 'candidates cands)
    (let* ((a0   (if (pair? args) (car args) #f))
           (has-ebm? (and a0 (or (is-a? a0 Cost) (procedure? a0))))
           (e    (if has-ebm? a0 #f))
           (rest (if has-ebm? (cdr args) (if (eq? a0 #f) (if (pair? args) (cdr args) '()) args)))
           (c0   (if (and (pair? rest) (not (symbol? (car rest)))) (car rest) #f))
           (opts (if c0 (cdr rest) rest))
           (cfg  (%nn-parse-opts opts (list (cons 'candidates c0) '(beta . 1.0)))))
      (super 'init e)
      (setq candidates (dict-ref cfg 'candidates c0)
            beta       (dict-ref cfg 'beta 1.0))))

  (method (energies-multi obs-list . rest)
    "Evaluate E(x..., y_k) for all K candidates, returning [B, K] (or [K])."
    (let* ((cands (if (pair? rest) (car rest) candidates))
           (clist (%ebm-candidates->list cands))
           (dev   (%ebm-infer-device obs-list device))
           (es    (map (lambda (c)
                         (ebm 'energy-multi obs-list (%ebm-broadcast-candidate c obs-list dev)))
                       clist)))
      (tensor-stack es -1)))

  (method (energies . args)
    (let* ((parsed (%ebm-parse-obs-and-opts args))
           (obs    (car parsed)))
      (self 'energies-multi obs candidates)))

  (method (gibbs-probs x . rest)
    "Compute Boltzmann distribution P(y | x) = softmax(-beta * E(x, y)) [B, K]."
    (let* ((b   (if (pair? rest) (car rest) beta))
           (obs (if (eq? x #f) '() (list x)))
           (es  (self 'energies-multi obs candidates)))
      (nn-softmax (es 'mul (- b)) -1)))

  (method (free-energy x . rest)
    "Compute F(x) = min_y E(x, y) (no beta) or soft free energy -(1/beta)*logsumexp(-beta*E)."
    (let* ((b   (if (pair? rest) (car rest) #f))
           (obs (if (eq? x #f) '() (list x)))
           (es  (self 'energies-multi obs candidates)))
      (if (not b)
          (car (es 'min -1))
          (let* ((scaled (es 'mul (- b)))
                 (m      (car (scaled 'max -1 #t)))
                 (lse    (((((scaled 'sub m) 'exp) 'sum -1) 'log) 'add (m 'squeeze -1))))
            (lse 'div (- b))))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg    (%nn-parse-opts opts (list (cons 'candidates candidates))))
           (cands  (dict-ref cfg 'candidates candidates))
           (clist  (%ebm-candidates->list cands))
           (dev    (%ebm-infer-device obs-list device))
           (es     (no-grad (self 'energies-multi obs-list clist)))
           (best-i (es 'argmin -1))
           (best-e (car (es 'min -1)))
           (bs     (%ebm-infer-batch-size obs-list))
           (y-best (cond
                     ((tensor? cands)
                      (let ((c-dev (if (eq? (cands 'device) dev) cands (cands 'to dev))))
                        (c-dev 'index-select 0 best-i)))
                     ((and (pair? clist) (tensor? (car clist)))
                      (let ((stacked (tensor-stack (map (lambda (c)
                                                          (if (eq? (c 'device) dev) c (c 'to dev)))
                                                        clist)
                                                   0)))
                        (stacked 'index-select 0 best-i)))
                     ((and (pair? clist) (integer? (car clist)))
                      (let ((ct (tensor clist 'dtype 'int64 'device dev)))
                        (if bs (ct 'index-select 0 best-i) (ct 'ref (best-i 'item)))))
                     ((and (pair? clist) (number? (car clist)))
                      (let ((ct (tensor clist 'dtype 'float32 'device dev)))
                        (if bs (ct 'index-select 0 best-i) (ct 'ref (best-i 'item)))))
                     (else
                      (if bs
                          (map (lambda (idx) (list-ref clist idx)) (best-i '->list))
                          (list-ref clist (best-i 'item))))))
           (res (make-dict)))
      (dict-set! res 'y y-best)
      (dict-set! res 'energy best-e)
      (dict-set! res 'index best-i)
      (dict-set! res 'energies es)
      res)))

;; ---- 6e. Derivative-Free Cross-Entropy Method (CEM) Inferencer ----

(define-class CEMInfer (Inferencer)
  "Derivative-free Cross-Entropy Method (CEM) inference container.
Works with any continuous EBM — even non-differentiable energies or black-box simulators!
Usage:
  (CEMInfer ebm ['steps 8] ['pop-size 64] ['elite-frac 0.15] ['init-std 1.0]
                ['y-shape '(2)] ['y-min #f] ['y-max #f] ['project-y #f])"
  (fields (steps 8) (pop-size 64) (elite-frac 0.15) (init-std 1.0)
          (y-shape #f) (y-min #f) (y-max #f) (project-y #f))
  (constructor args
    (let* ((sp   (%ebm-split-ebm-and-opts args))
           (e    (car sp))
           (opts (cdr sp))
           (cfg  (%nn-parse-opts opts '((steps . 8) (pop-size . 64) (elite-frac . 0.15)
                                        (init-std . 1.0) (y-shape . #f)
                                        (y-min . #f) (y-max . #f) (project-y . #f)))))
      (super 'init e)
      (setq steps      (dict-ref cfg 'steps 8)
            pop-size   (dict-ref cfg 'pop-size 64)
            elite-frac (dict-ref cfg 'elite-frac 0.15)
            init-std   (dict-ref cfg 'init-std 1.0)
            y-shape    (dict-ref cfg 'y-shape #f)
            y-min      (dict-ref cfg 'y-min #f)
            y-max      (dict-ref cfg 'y-max #f)
            project-y  (dict-ref cfg 'project-y #f))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg    (%nn-parse-opts opts
                     (list (cons 'steps steps) (cons 'pop-size pop-size)
                           (cons 'elite-frac elite-frac) (cons 'init-std init-std)
                           (cons 'y-shape y-shape) (cons 'y-init #f)
                           (cons 'y-min y-min) (cons 'y-max y-max)
                           (cons 'project-y project-y))))
           (n-it   (dict-ref cfg 'steps steps))
           (P      (dict-ref cfg 'pop-size pop-size))
           (K      (max 2 (inexact->exact (round (* P (dict-ref cfg 'elite-frac elite-frac))))))
           (istd   (dict-ref cfg 'init-std init-std))
           (ymin   (dict-ref cfg 'y-min y-min))
           (ymax   (dict-ref cfg 'y-max y-max))
           (proj   (dict-ref cfg 'project-y project-y))
           (dev    (%ebm-infer-device obs-list device))
           (bs     (or (%ebm-infer-batch-size obs-list) 1))
           (y-sh   (or (dict-ref cfg 'y-shape y-shape)
                       (let ((yi (dict-ref cfg 'y-init #f)))
                         (if yi (cdr (yi 'shape)) (error "CEMInfer: provide 'y-shape or 'y-init")))))
           (mu0    (or (dict-ref cfg 'y-init #f)
                       (tensor-zeros (cons bs y-sh) 'device dev)))
           (sd0    (tensor-full (cons bs y-sh) istd 'device dev))
           ;; Repeat observed inputs [B, ...] -> [B*P, ...]
           (obs-rep
             (map (lambda (o)
                    (if (not (tensor? o))
                        o
                        (let* ((sh  (o 'shape))
                               (rem (cdr sh)))
                          (((o 'unsqueeze 1) 'expand (cons bs (cons P rem)))
                           'reshape (cons (* bs P) rem)))))
                  obs-list)))
      (no-grad
        (let loop ((it 0) (mu mu0) (sd sd0))
          (if (>= it n-it)
              (let* ((e-fin (ebm 'energy-multi obs-list mu))
                     (res   (make-dict)))
                (dict-set! res 'y mu)
                (dict-set! res 'energy e-fin)
                (dict-set! res 'steps-run it)
                res)
              (let* ((noise (tensor-randn (cons bs (cons P y-sh)) 'device dev))
                     (samps (%ebm-clamp-and-project
                              ((mu 'unsqueeze 1) 'add (noise 'mul (sd 'unsqueeze 1)))
                              ymin ymax proj))
                     (flat-y (samps 'reshape (cons (* bs P) y-sh)))
                     (e-flat (ebm 'energy-multi obs-rep flat-y))
                     (e-bp   (e-flat 'reshape (list bs P)))
                     ;; Select top-K lowest energy elites per batch item
                     (tk     ((e-bp 'neg) 'topk K 1))
                     (el-idx (cadr tk)) ; [B, K]
                     (elites
                       (tensor-stack
                         (let bl ((b 0) (acc '()))
                           (if (>= b bs)
                               (reverse acc)
                               (let* ((sb  (samps 'select 0 b))
                                      (ib  (el-idx 'select 0 b)))
                                 (bl (+ b 1) (cons (sb 'index-select 0 ib) acc)))))
                         0))
                     (n-mu (elites 'mean 1))
                     (diff (elites 'sub (n-mu 'unsqueeze 1)))
                     (n-sd ((((diff 'mul diff) 'mean 1) 'add 1e-4) 'sqrt)))
                 (loop (+ it 1) n-mu n-sd))))))))

;; ---- 6f. Quasi-Newton L-BFGS & Polak-Ribiere CG Inferencers ----

(define-class LBFGSInfer (Inferencer)
  "Limited-Memory BFGS (L-BFGS) continuous EBM inference container with Armijo backtracking line search.
Rapidly converges on smooth curved energy landscapes using second-order curvature approximation.
Usage:
  (LBFGSInfer ebm ['steps 25] ['history 8] ['step-size 1.0] ['tol 1e-6]
                  ['y-shape #f] ['init-y #f] ['init-std 0.0]
                  ['y-min #f] ['y-max #f] ['project-y #f])"
  (fields (steps 25) (history 8) (step-size 1.0) (tol 1e-6)
          (y-shape #f) (init-y #f) (init-std 0.0)
          (y-min #f) (y-max #f) (project-y #f))

  (constructor args
    (let* ((sp   (%ebm-split-ebm-and-opts args))
           (e    (car sp))
           (opts (cdr sp))
           (cfg  (%nn-parse-opts opts '((steps . 25) (history . 8) (step-size . 1.0) (tol . 1e-6)
                                        (y-shape . #f) (init-y . #f) (init-std . 0.0)
                                        (y-min . #f) (y-max . #f) (project-y . #f)))))
      (super 'init e)
      (setq steps     (dict-ref cfg 'steps 25)
            history   (max 1 (dict-ref cfg 'history 8))
            step-size (dict-ref cfg 'step-size 1.0)
            tol       (dict-ref cfg 'tol 1e-6)
            y-shape   (dict-ref cfg 'y-shape #f)
            init-y    (dict-ref cfg 'init-y #f)
            init-std  (dict-ref cfg 'init-std 0.0)
            y-min     (dict-ref cfg 'y-min #f)
            y-max     (dict-ref cfg 'y-max #f)
            project-y (dict-ref cfg 'project-y #f))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg     (%nn-parse-opts opts
                      (list (cons 'steps steps) (cons 'history history)
                            (cons 'step-size step-size) (cons 'tol tol)
                            (cons 'y-shape y-shape) (cons 'init-y init-y)
                            (cons 'init-std init-std) (cons 'y-init #f)
                            (cons 'y-min y-min) (cons 'y-max y-max)
                            (cons 'project-y project-y))))
           (n-steps (dict-ref cfg 'steps steps))
           (m-hist  (max 1 (dict-ref cfg 'history history)))
           (alpha0  (dict-ref cfg 'step-size step-size))
           (t-tol   (dict-ref cfg 'tol tol))
           (ymin    (dict-ref cfg 'y-min y-min))
           (ymax    (dict-ref cfg 'y-max y-max))
           (proj    (dict-ref cfg 'project-y project-y))
           (y0-raw  (or (dict-ref cfg 'y-init #f)
                        (%ebm-make-init obs-list (dict-ref cfg 'init-y init-y)
                                        (dict-ref cfg 'y-shape y-shape)
                                        (dict-ref cfg 'init-std init-std)
                                        device)))
           (obs-det (map (lambda (o) (if (tensor? o) (o 'detach) o)) obs-list))
           (eval-fg (lambda (y-val)
                      (let* ((yl (tensor-requires-grad! ((y-val 'detach) 'clone) #t))
                             (ev (ebm 'energy-multi obs-det yl))
                             (es (ev 'sum))
                             (g  ((car (autograd-grad (list es) (list yl))) 'detach)))
                        (list (es 'item) (ev 'detach) g))))
           (dot-t   (lambda (a b) (((a 'mul b) 'sum) 'item))))
      (enable-grad
        (let* ((y0   (%ebm-clamp-and-project (y0-raw 'detach) ymin ymax proj))
               (fg0  (eval-fg y0)))
          ;; Two-loop L-BFGS recursion with Armijo backtracking
          (let loop ((k 0) (y y0) (f (car fg0)) (ev (cadr fg0)) (g (caddr fg0))
                     (s-hist '()) (y-hist '()) (r-hist '()))
            (if (or (>= k n-steps)
                    (< (((g 'abs) 'max) 'item) t-tol))
                (let ((res (make-dict)))
                  (dict-set! res 'y y)
                  (dict-set! res 'energy ev)
                  (dict-set! res 'steps-run k)
                  res)
                ;; Compute search direction p = -H_k g via L-BFGS two-loop
                (let* ((q g)
                       (alphas '()))
                  (let bl ((ss s-hist) (ys y-hist) (rs r-hist))
                    (when (pair? ss)
                      (let ((ai (* (car rs) (dot-t (car ss) q))))
                        (set! alphas (cons ai alphas))
                        (set! q (q 'sub ((car ys) 'mul ai)))
                        (bl (cdr ss) (cdr ys) (cdr rs)))))
                  (let* ((gamma (if (pair? s-hist)
                                    (let ((yy (dot-t (car y-hist) (car y-hist))))
                                      (if (> yy 1e-12)
                                          (/ (dot-t (car s-hist) (car y-hist)) yy)
                                          1.0))
                                    1.0))
                         (r (q 'mul (max 1e-6 gamma))))
                    (let fl ((ss (reverse s-hist)) (ys (reverse y-hist))
                             (rs (reverse r-hist)) (as alphas))
                      (when (pair? ss)
                        (let ((beta (* (car rs) (dot-t (car ys) r))))
                          (set! r (r 'add ((car ss) 'mul (- (car as) beta))))
                          (fl (cdr ss) (cdr ys) (cdr rs) (cdr as)))))
                    (let* ((p0   (r 'neg))
                           (dir  (if (< (dot-t g p0) 0.0) p0 (g 'neg)))
                           (gdot (dot-t g dir))
                           ;; Armijo backtracking line search
                           (ls
                             (let lsl ((a alpha0) (tries 0))
                               (let* ((y-try (%ebm-clamp-and-project (y 'add (dir 'mul a)) ymin ymax proj))
                                      (ev-t  (no-grad (ebm 'energy-multi obs-det y-try)))
                                      (f-t   ((ev-t 'sum) 'item)))
                                 (if (or (<= f-t (+ f (* 1e-4 a gdot))) (>= tries 10))
                                     (list y-try f-t)
                                     (lsl (* 0.5 a) (+ tries 1))))))
                           (y-new (car ls))
                           (fg-n  (eval-fg y-new))
                           (f-new (car fg-n))
                           (ev-n  (cadr fg-n))
                           (g-new (caddr fg-n))
                           (sk    (y-new 'sub y))
                           (yk    (g-new 'sub g))
                           (sy    (dot-t sk yk))
                           (trim  (lambda (lst) (if (> (length lst) m-hist)
                                                    (let tl ((xs lst) (i 0) (acc '()))
                                                      (if (or (null? xs) (>= i m-hist))
                                                          (reverse acc)
                                                          (tl (cdr xs) (+ i 1) (cons (car xs) acc))))
                                                    lst))))
                      (if (> sy 1e-10)
                          (loop (+ k 1) y-new f-new ev-n g-new
                                (trim (cons sk s-hist))
                                (trim (cons yk y-hist))
                                (trim (cons (/ 1.0 sy) r-hist)))
                          (loop (+ k 1) y-new f-new ev-n g-new s-hist y-hist r-hist))))))))))))

(define-class CGInfer (Inferencer)
  "Nonlinear Conjugate Gradient (Polak-Ribiere+) continuous EBM inference container with line search.
Usage:
  (CGInfer ebm ['steps 30] ['step-size 0.5] ['tol 1e-6]
               ['y-shape #f] ['init-y #f] ['init-std 0.0] ['y-min #f] ['y-max #f] ['project-y #f])"
  (fields (steps 30) (step-size 0.5) (tol 1e-6)
          (y-shape #f) (init-y #f) (init-std 0.0)
          (y-min #f) (y-max #f) (project-y #f))

  (constructor args
    (let* ((sp   (%ebm-split-ebm-and-opts args))
           (e    (car sp))
           (opts (cdr sp))
           (cfg  (%nn-parse-opts opts '((steps . 30) (step-size . 0.5) (tol . 1e-6)
                                        (y-shape . #f) (init-y . #f) (init-std . 0.0)
                                        (y-min . #f) (y-max . #f) (project-y . #f)))))
      (super 'init e)
      (setq steps     (dict-ref cfg 'steps 30)
            step-size (dict-ref cfg 'step-size 0.5)
            tol       (dict-ref cfg 'tol 1e-6)
            y-shape   (dict-ref cfg 'y-shape #f)
            init-y    (dict-ref cfg 'init-y #f)
            init-std  (dict-ref cfg 'init-std 0.0)
            y-min     (dict-ref cfg 'y-min #f)
            y-max     (dict-ref cfg 'y-max #f)
            project-y (dict-ref cfg 'project-y #f))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg     (%nn-parse-opts opts
                      (list (cons 'steps steps) (cons 'step-size step-size) (cons 'tol tol)
                            (cons 'y-shape y-shape) (cons 'init-y init-y)
                            (cons 'init-std init-std) (cons 'y-init #f)
                            (cons 'y-min y-min) (cons 'y-max y-max)
                            (cons 'project-y project-y))))
           (n-steps (dict-ref cfg 'steps steps))
           (alpha0  (dict-ref cfg 'step-size step-size))
           (t-tol   (dict-ref cfg 'tol tol))
           (ymin    (dict-ref cfg 'y-min y-min))
           (ymax    (dict-ref cfg 'y-max y-max))
           (proj    (dict-ref cfg 'project-y project-y))
           (y0-raw  (or (dict-ref cfg 'y-init #f)
                        (%ebm-make-init obs-list (dict-ref cfg 'init-y init-y)
                                        (dict-ref cfg 'y-shape y-shape)
                                        (dict-ref cfg 'init-std init-std)
                                        device)))
           (obs-det (map (lambda (o) (if (tensor? o) (o 'detach) o)) obs-list))
           (eval-fg (lambda (y-val)
                      (let* ((yl (tensor-requires-grad! ((y-val 'detach) 'clone) #t))
                             (ev (ebm 'energy-multi obs-det yl))
                             (es (ev 'sum))
                             (g  ((car (autograd-grad (list es) (list yl))) 'detach)))
                        (list (es 'item) (ev 'detach) g))))
           (dot-t   (lambda (a b) (((a 'mul b) 'sum) 'item))))
      (enable-grad
        (let* ((y0  (%ebm-clamp-and-project (y0-raw 'detach) ymin ymax proj))
               (fg0 (eval-fg y0)))
          (let loop ((k 0) (y y0) (f (car fg0)) (ev (cadr fg0)) (g (caddr fg0)) (d ((caddr fg0) 'neg)))
            (if (or (>= k n-steps) (< (((g 'abs) 'max) 'item) t-tol))
                (let ((res (make-dict)))
                  (dict-set! res 'y y)
                  (dict-set! res 'energy ev)
                  (dict-set! res 'steps-run k)
                  res)
                (let* ((dir  (if (< (dot-t g d) 0.0) d (g 'neg)))
                       (gdot (dot-t g dir))
                       (y-new
                         (let lsl ((a alpha0) (tries 0))
                           (let* ((yt  (%ebm-clamp-and-project (y 'add (dir 'mul a)) ymin ymax proj))
                                  (evt (no-grad (ebm 'energy-multi obs-det yt)))
                                  (ft  ((evt 'sum) 'item)))
                             (if (or (<= ft (+ f (* 1e-4 a gdot))) (>= tries 10))
                                 yt
                                 (lsl (* 0.5 a) (+ tries 1))))))
                       (fg-n (eval-fg y-new))
                       (gn   (caddr fg-n))
                       ;; Polak-Ribiere+ beta = max(0, g_new . (g_new - g) / (g . g))
                       (gg   (max 1e-12 (dot-t g g)))
                       (beta (max 0.0 (/ (dot-t gn (gn 'sub g)) gg)))
                       (dn   ((gn 'neg) 'add (dir 'mul beta))))
                  (loop (+ k 1) y-new (car fg-n) (cadr fg-n) gn dn)))))))))

;; ---- 6g. Nevergrad Zeroth-Order EBM Inferencer (CMA, DE, PSO, NGOpt, Powell, ...) ----

(define-class NevergradInfer (Inferencer)
  "Zeroth-order (gradient-free) EBM inference container powered by `packages/nevergrad`.
Supports `'NGOpt`, `'CMA`, `'DiagonalCMA`, `'TwoPointsDE`, `'DE`, `'PSO`, `'OnePlusOne`,
`'SPSA`, `'Powell`, `'NelderMead`, etc. Ideal for non-differentiable or black-box EBM costs!
Usage:
  (NevergradInfer ebm ['solver 'CMA] ['budget 120] ['y-shape '(2)] ['y-min #f] ['y-max #f] ['init-std 1.0])"
  (fields (solver 'CMA) (budget 120) (y-shape #f) (y-min #f) (y-max #f) (init-std 1.0))

  (constructor args
    (let* ((sp   (%ebm-split-ebm-and-opts args))
           (e    (car sp))
           (opts (cdr sp))
           (cfg  (%nn-parse-opts opts '((solver . CMA) (budget . 120) (y-shape . #f)
                                        (y-min . #f) (y-max . #f) (init-std . 1.0)))))
      (super 'init e)
      (setq solver   (dict-ref cfg 'solver 'CMA)
            budget   (dict-ref cfg 'budget 120)
            y-shape  (dict-ref cfg 'y-shape #f)
            y-min    (dict-ref cfg 'y-min #f)
            y-max    (dict-ref cfg 'y-max #f)
            init-std (dict-ref cfg 'init-std 1.0))))

  (method (infer-multi-info obs-list . opts)
    (let* ((ng     (try (import-module "nevergrad")
                        (catch err
                          (error (format "NevergradInfer: requires the 'nevergrad' package (run `./lipip install nevergrad`): ~a" err)))))
           (cfg    (%nn-parse-opts opts
                     (list (cons 'solver solver) (cons 'budget budget)
                           (cons 'y-shape y-shape) (cons 'y-init #f)
                           (cons 'y-min y-min) (cons 'y-max y-max)
                           (cons 'init-std init-std))))
           (slv    (dict-ref cfg 'solver solver))
           (bud    (dict-ref cfg 'budget budget))
           (ymin   (dict-ref cfg 'y-min y-min))
           (ymax   (dict-ref cfg 'y-max y-max))
           (istd   (dict-ref cfg 'init-std init-std))
           (dev    (%ebm-infer-device obs-list device))
           (y-init (dict-ref cfg 'y-init #f))
           (bs     (or (%ebm-infer-batch-size obs-list) 1))
           (y-sh   (or (dict-ref cfg 'y-shape y-shape)
                       (if y-init (cdr (y-init 'shape))
                           (error "NevergradInfer: provide 'y-shape or 'y-init"))))
           (full-sh (cons bs y-sh))
           (dim     (apply * full-sh))
           (param-fn (module-ref ng 'Array))
           (mk-opt   (module-ref ng 'make-optimizer))
           (p-opts   (append (list 'shape (list dim) 'sigma istd)
                             (if ymin (list 'lower ymin) '())
                             (if ymax (list 'upper ymax) '())))
           (param    (apply param-fn p-opts))
           (opt      (mk-opt slv param 'budget bud))
           (obs-det  (map (lambda (o) (if (tensor? o) (o 'detach) o)) obs-list)))
      (no-grad
        (for* (it 0 bud)
          (let* ((cand (opt 'ask))
                 (v    (cand 'value))
                 (yt   (((if (tensor? v) v (tensor v 'dtype 'float32)) 'to dev) 'reshape full-sh))
                 (ev   (ebm 'energy-multi obs-det yt))
                 (loss ((ev 'sum) 'item)))
            (opt 'tell cand loss)))
        (let* ((rec  (opt 'provide-recommendation))
               (rv   (rec 'value))
               (y*   (((if (tensor? rv) rv (tensor rv 'dtype 'float32)) 'to dev) 'reshape full-sh))
               (e*   (ebm 'energy-multi obs-det y*))
               (res  (make-dict)))
          (dict-set! res 'y y*)
          (dict-set! res 'energy e*)
          (dict-set! res 'steps-run bud)
          res)))))

;; ---- 6h. Constrained EBM Inferencer (Augmented Lagrangian / Penalty Method) ----

(define-class ConstrainedInfer (Inferencer)
  "Constrained EBM inference container via Augmented Lagrangian Method (ALM):
  min_y  E(x, y)   subject to   g_i(x, y) <= 0  (inequalities)  and  h_j(x, y) = 0  (equalities).
Wraps ANY polymorphic `Inferencer` object (`inner`: `LBFGSInfer`, `AdamInfer`, `CGInfer`, `GDInfer`,
`CEMInfer`, `NevergradInfer`, or any user-defined `Inferencer` subclass) — ZERO symbol dispatch!
`constraints-or-fn`: either a `Constraints` module or `(lambda (obs-list y) -> #dict('ineq ... 'eq ...))`.

Usage:
  (ConstrainedInfer ebm constraints (LBFGSInfer 'steps 20) 'outer-steps 6 'rho 2.0)
  (ConstrainedInfer constraints (AdamInfer 'steps 40 'lr 0.08) 'outer-steps 7) ; unbound!"
  (fields constraint-fn inner (outer-steps 6) (rho 2.0) (rho-mult 2.5) (tol 1e-3))

  (constructor args
    ;; Supports:
    ;;   (ConstrainedInfer ebm cfn [inner-inf] 'outer-steps 6 ...)
    ;;   (ConstrainedInfer cfn [inner-inf] 'outer-steps 6 ...)
    (let* ((a0       (car args))
           (has-ebm? (or (not a0) (is-a? a0 Cost)))
           (e        (if has-ebm? a0 #f))
           (rest1    (if has-ebm? (cdr args) args))
           (cfn-raw  (car rest1))
           (rest2    (cdr rest1))
           (pos-inf  (if (and (pair? rest2) (is-a? (car rest2) Inferencer)) (car rest2) #f))
           (opts     (if pos-inf (cdr rest2) rest2))
           (cfg      (%nn-parse-opts opts (list (cons 'inner (or pos-inf (AdamInfer 'steps 35 'lr 0.08)))
                                                '(outer-steps . 6) '(rho . 2.0) '(rho-mult . 2.5) '(tol . 1e-3))))
           (cfn      (if (is-a? cfn-raw Constraints)
                         (lambda (_obs y) (cfn-raw 'evaluate y))
                         cfn-raw))
           (in-obj   (dict-ref cfg 'inner #f)))
      (unless (is-a? in-obj Inferencer)
        (error "ConstrainedInfer: 'inner must be an Inferencer instance, got" in-obj))
      (super 'init e)
      (setq constraint-fn cfn
            inner         in-obj
            outer-steps   (dict-ref cfg 'outer-steps 6)
            rho           (dict-ref cfg 'rho 2.0)
            rho-mult      (dict-ref cfg 'rho-mult 2.5)
            tol           (dict-ref cfg 'tol 1e-3))))

  (method (infer-multi-info obs-list . opts)
    (let* ((cfg     (%nn-parse-opts opts
                      (list (cons 'outer-steps outer-steps) (cons 'rho rho)
                            (cons 'rho-mult rho-mult) (cons 'tol tol)
                            '(y-shape . #f) '(y-init . #f))))
           (n-out   (dict-ref cfg 'outer-steps outer-steps))
           (rho0    (dict-ref cfg 'rho rho))
           (rmult   (dict-ref cfg 'rho-mult rho-mult))
           (ctol    (dict-ref cfg 'tol tol))
           (y-sh    (dict-ref cfg 'y-shape #f))
           (y-cur   (or (dict-ref cfg 'y-init #f)
                        (if y-sh
                            (let* ((dev (%ebm-infer-device obs-list device))
                                   (bs  (or (%ebm-infer-batch-size obs-list) 1)))
                              (tensor-zeros (cons bs y-sh) 'device dev))
                            (error "ConstrainedInfer: provide 'y-init or 'y-shape"))))
           ;; Forward remaining options (e.g. 'y-min, 'y-max, 'y-shape, ...) straight to `inner`!
           (pass-opts (%ebm-strip-opts opts '(outer-steps rho rho-mult tol y-init)))
           (c0      (no-grad (constraint-fn obs-list y-cur)))
           (ineq0   (dict-ref c0 'ineq '()))
           (eq0     (dict-ref c0 'eq   '()))
           (lams    (map (lambda (g) (tensor-zeros (g 'shape) 'device (g 'device) 'dtype (g 'dtype))) ineq0))
           (mus     (map (lambda (h) (tensor-zeros (h 'shape) 'device (h 'device) 'dtype (h 'dtype))) eq0)))
      (let loop ((out 0) (y y-cur) (cur-rho rho0) (cur-lam lams) (cur-mu mus))
        ;; Build Augmented Lagrangian EBM for current (cur-lam, cur-mu, cur-rho):
        ;;   L_rho(y) = E(x, y)
        ;;            + (1 / (2*rho)) * sum_i (max(0, lam_i + rho * g_i)^2 - lam_i^2)
        ;;            + sum_j (mu_j * h_j + 0.5 * rho * h_j^2)
        (let* ((aug-ebm
                 (FunctionalEBM
                   (lambda args
                     (let* ((n-a   (length args))
                            (y-arg (list-ref args (- n-a 1)))
                            (obs-a (let lp ((i 0) (xs args) (acc '()))
                                     (if (>= i (- n-a 1)) (reverse acc)
                                         (lp (+ i 1) (cdr xs) (cons (car xs) acc)))))
                            (base  (ebm 'energy-multi obs-a y-arg))
                            (cd    (constraint-fn obs-a y-arg))
                            (gs    (dict-ref cd 'ineq '()))
                            (hs    (dict-ref cd 'eq   '()))
                            (pen   base))
                       (let lp-g ((g-l gs) (l-l cur-lam))
                         (when (and (pair? g-l) (pair? l-l))
                           (let* ((g   (car g-l))
                                  (la  (car l-l))
                                  (la2 (if (= (g 'size 0) (la 'size 0)) la (tensor-zeros (g 'shape) 'device (g 'device))))
                                  (sh  (nn-relu (la2 'add (g 'mul cur-rho))))
                                  (tm  (((sh 'mul sh) 'sub (la2 'mul la2)) 'div (* 2.0 cur-rho)))
                                  (red (if (> (tm 'ndim) 1) ((tm 'flatten 1) 'sum -1) tm)))
                             (set! pen (pen 'add red)))
                           (lp-g (cdr g-l) (cdr l-l))))
                       (let lp-h ((h-l hs) (m-l cur-mu))
                         (when (and (pair? h-l) (pair? m-l))
                           (let* ((h   (car h-l))
                                  (mu  (car m-l))
                                  (mu2 (if (= (h 'size 0) (mu 'size 0)) mu (tensor-zeros (h 'shape) 'device (h 'device))))
                                  (tm  ((mu2 'mul h) 'add ((h 'mul h) 'mul (* 0.5 cur-rho))))
                                  (red (if (> (tm 'ndim) 1) ((tm 'flatten 1) 'sum -1) tm)))
                             (set! pen (pen 'add red)))
                           (lp-h (cdr h-l) (cdr m-l))))
                       pen))))
               ;; Polymorphic call to ANY inner Inferencer — zero cond dispatch!
               (info   (apply send inner 'infer-ebm aug-ebm obs-list 'y-init y pass-opts))
               (y-next (dict-ref info 'y))
               (cd-n   (no-grad (constraint-fn obs-list y-next)))
               (gs-n   (dict-ref cd-n 'ineq '()))
               (hs-n   (dict-ref cd-n 'eq   '()))
               (max-v  0.0)
               (new-lam
                 (let lp ((g-l gs-n) (l-l cur-lam) (acc '()))
                   (if (null? g-l) (reverse acc)
                       (let* ((g   (car g-l))
                              (la  (car l-l))
                              (vio (((nn-relu g) 'max) 'item))
                              (nl  (nn-relu (la 'add (g 'mul cur-rho)))))
                         (when (> vio max-v) (set! max-v vio))
                         (lp (cdr g-l) (cdr l-l) (cons nl acc))))))
               (new-mu
                 (let lp ((h-l hs-n) (m-l cur-mu) (acc '()))
                   (if (null? h-l) (reverse acc)
                       (let* ((h   (car h-l))
                              (mu  (car m-l))
                              (vio (((h 'abs) 'max) 'item))
                              (nm  (mu 'add (h 'mul cur-rho))))
                         (when (> vio max-v) (set! max-v vio))
                         (lp (cdr h-l) (cdr m-l) (cons nm acc)))))))
          (if (or (>= (+ out 1) n-out) (<= max-v ctol))
              (let ((res   (make-dict))
                    (e-fin (no-grad (ebm 'energy-multi obs-list y-next))))
                (dict-set! res 'y           y-next)
                (dict-set! res 'energy      e-fin)
                (dict-set! res 'violation   max-v)
                (dict-set! res 'feasible?   (<= max-v ctol))
                (dict-set! res 'outer-steps (+ out 1))
                (dict-set! res 'multipliers (list new-lam new-mu))
                res)
              (loop (+ out 1) y-next (min 1e5 (* cur-rho rmult)) new-lam new-mu)))))))

;; ============================================================================
;; 7. Composable Latent-Variable EBMs (Subclasses of `EBM`!)
;; ============================================================================

(define-class MinEBM (EBM)
  "Latent-variable minimization EBM: F(x, y) = min_z E(x, y, z).
Wraps an inner 3-arg `EBM` E(x, y, z) and ANY `Inferencer` over z (`GDInfer`, `DiscreteInfer`, `CEMInfer`, ...).
Because `MinEBM` is itself an `EBM`, it plugs directly into any outer `Inferencer`, `SumEBM`, or `EBMLoss`!
Usage:
  (MinEBM inner-ebm z-infer)"
  (fields inner-ebm z-infer)
  (constructor (inner zinf)
    (setq inner-ebm (if (is-a? inner Cost) inner (FunctionalEBM inner))
          z-infer   zinf)
    (when (is-a? inner-ebm Module) (setq device (field inner-ebm 'device))))
  (method (submodules) (list inner-ebm))
  (method (infer-latent x y . opts)
    "Find optimal latent variable z* = argmin_z E(x, y, z)."
    (let ((obs (if (eq? x #f) (list y) (list x y))))
      (apply send z-infer 'infer-multi obs opts)))
  (method (energy x y)
    "Compute minimized energy F(x, y) = E(x, y, z*) with z* detached (envelope theorem)."
    (let ((z* (self 'infer-latent x y)))
      (if (eq? x #f)
          (inner-ebm 'energy y z*)
          (inner-ebm 'energy x y z*)))))

(define-class FreeEnergyEBM (EBM)
  "Soft-marginalized latent-variable EBM over discrete latents Z:
  F_beta(x, y) = -(1 / beta) * log sum_{z in Z} exp(-beta * E(x, y, z)).
Usage: (FreeEnergyEBM inner-ebm z-candidates ['beta 1.0])"
  (fields inner-ebm z-infer (beta 1.0))
  (constructor (inner z-cands . opts)
    (let ((cfg (%nn-parse-opts opts '((beta . 1.0)))))
      (setq inner-ebm (if (is-a? inner EBM) inner (FunctionalEBM inner))
            beta      (dict-ref cfg 'beta 1.0)
            z-infer   (DiscreteInfer inner-ebm z-cands 'beta beta))
      (when (is-a? inner-ebm Module) (setq device (field inner-ebm 'device)))))
  (method (submodules) (list inner-ebm))
  (method (infer-latent x y)
    (let ((obs (if (eq? x #f) (list y) (list x y))))
      (z-infer 'infer-multi obs)))
  (method (energy x y)
    (let* ((obs    (if (eq? x #f) (list y) (list x y)))
           (es     (z-infer 'energies-multi obs))
           (scaled (es 'mul (- beta)))
           (m      (car (scaled 'max -1 #t)))
           (lse    (((((scaled 'sub m) 'exp) 'sum -1) 'log) 'add (m 'squeeze -1))))
      (lse 'div (- beta)))))

;; ============================================================================
;; 8. Modular EBM Training Loss Classes (`EBMLoss < Module`)
;; ============================================================================
;; Every `EBMLoss` wraps an `EBM` (tracked in `submodules`), so you can pass an
;; `EBMLoss` directly to `(Trainer loss-mod 'loss-fn 'model-loss ...)`!

(define-class EBMLoss (Module)
  "Base class for EBM training loss modules. Exposes `ebm` in `submodules` for `Trainer` integration."
  (fields ebm)
  (constructor (e)
    (setq ebm (if (is-a? e Cost) e (FunctionalEBM e)))
    (when (is-a? ebm Module) (setq device (field ebm 'device))))
  (method (submodules) (list ebm))
  (method (loss . args)
    (error "EBMLoss.loss: subclass must implement"))
  (method (forward . args)
    (apply send self 'loss args)))

(define-class DirectEnergyLoss (EBMLoss)
  "Direct/architectural energy loss: L(x, y) = mean(E(x, y)).
Usage: (DirectEnergyLoss ebm)"
  (method (loss x y)
    (ebm-energy-loss (ebm 'energy x y))))

(define-class PerceptronLoss (EBMLoss)
  "Perceptron EBM loss: L = mean(E(x, y_pos) - E(x, y_neg)).
Pass explicit `(x y-pos y-neg)` or attach a `neg-infer` container to mine `y_neg` automatically!
Usage: (PerceptronLoss ebm ['neg-infer #f])"
  (fields (neg-infer #f))
  (constructor (e . opts)
    (super 'init e)
    (let ((cfg (%nn-parse-opts opts '((neg-infer . #f)))))
      (setq neg-infer (dict-ref cfg 'neg-infer #f))))
  (method (loss x y-pos . rest)
    (let* ((y-neg (if (pair? rest)
                      (car rest)
                      (if neg-infer (neg-infer 'infer x)
                          (error "PerceptronLoss: provide y-neg or attach 'neg-infer"))))
           (e-pos (ebm 'energy x y-pos))
           (e-neg (ebm 'energy x (if (tensor? y-neg) (y-neg 'detach) y-neg))))
      (ebm-perceptron-loss e-pos e-neg))))

(define-class HingeLoss (EBMLoss)
  "Margin / Hinge EBM loss: L = mean(max(0, margin + E(x, y_pos) - E(x, y_neg))).
Usage: (HingeLoss ebm ['margin 1.0] ['neg-infer #f])"
  (fields (margin 1.0) (neg-infer #f))
  (constructor (e . opts)
    (super 'init e)
    (let ((cfg (%nn-parse-opts opts '((margin . 1.0) (neg-infer . #f)))))
      (setq margin    (dict-ref cfg 'margin 1.0)
            neg-infer (dict-ref cfg 'neg-infer #f))))
  (method (loss x y-pos . rest)
    (let* ((y-neg (if (pair? rest)
                      (car rest)
                      (if neg-infer (neg-infer 'infer x)
                          (error "HingeLoss: provide y-neg or attach 'neg-infer"))))
           (e-pos (ebm 'energy x y-pos))
           (e-neg (ebm 'energy x (if (tensor? y-neg) (y-neg 'detach) y-neg))))
      (ebm-hinge-loss e-pos e-neg margin))))

(define MarginLoss HingeLoss "Alias for `HingeLoss`.")

(define-class LogLoss (EBMLoss)
  "Smooth softplus/log margin loss: L = mean((1/beta)*log(1 + exp(beta*(E_pos - E_neg)))).
Usage: (LogLoss ebm ['beta 1.0] ['neg-infer #f])"
  (fields (beta 1.0) (neg-infer #f))
  (constructor (e . opts)
    (super 'init e)
    (let ((cfg (%nn-parse-opts opts '((beta . 1.0) (neg-infer . #f)))))
      (setq beta      (dict-ref cfg 'beta 1.0)
            neg-infer (dict-ref cfg 'neg-infer #f))))
  (method (loss x y-pos . rest)
    (let* ((y-neg (if (pair? rest)
                      (car rest)
                      (if neg-infer (neg-infer 'infer x)
                          (error "LogLoss: provide y-neg or attach 'neg-infer"))))
           (e-pos (ebm 'energy x y-pos))
           (e-neg (ebm 'energy x (if (tensor? y-neg) (y-neg 'detach) y-neg))))
      (ebm-log-loss e-pos e-neg beta))))

(define-class ContrastiveLoss (EBMLoss)
  "Hadsell-Chopra-LeCun contrastive loss: L = mean(E_pos + max(0, margin - E_neg)^p).
Usage: (ContrastiveLoss ebm ['margin 1.0] ['squared? #f] ['neg-infer #f])"
  (fields (margin 1.0) (squared? #f) (neg-infer #f))
  (constructor (e . opts)
    (super 'init e)
    (let ((cfg (%nn-parse-opts opts '((margin . 1.0) (squared? . #f) (neg-infer . #f)))))
      (setq margin    (dict-ref cfg 'margin 1.0)
            squared?  (dict-ref cfg 'squared? #f)
            neg-infer (dict-ref cfg 'neg-infer #f))))
  (method (loss x y-pos . rest)
    (let* ((y-neg (if (pair? rest)
                      (car rest)
                      (if neg-infer (neg-infer 'infer x)
                          (error "ContrastiveLoss: provide y-neg or attach 'neg-infer"))))
           (e-pos (ebm 'energy x y-pos))
           (e-neg (ebm 'energy x (if (tensor? y-neg) (y-neg 'detach) y-neg))))
      (ebm-contrastive-loss e-pos e-neg margin squared?))))

(define-class GibbsNLLLoss (EBMLoss)
  "Exact Gibbs/Boltzmann NLL loss over a finite candidate set (wraps a `DiscreteInfer` or `(ebm candidates)`).
Usage:
  (GibbsNLLLoss discrete-infer ['beta #f])
  (GibbsNLLLoss ebm candidates ['beta 1.0])"
  (fields disc-infer (beta 1.0))
  (constructor (first . rest)
    (if (is-a? first DiscreteInfer)
        (let* ((cfg (%nn-parse-opts rest (list (cons 'beta (field first 'beta))))))
          (super 'init (field first 'ebm))
          (setq disc-infer first
                beta (dict-ref cfg 'beta (field first 'beta))))
        (let* ((cands (car rest))
               (cfg   (%nn-parse-opts (cdr rest) '((beta . 1.0)))))
          (super 'init first)
          (setq beta       (dict-ref cfg 'beta 1.0)
                disc-infer (DiscreteInfer ebm cands 'beta beta)))))
  (method (loss x target-idx)
    (let ((es (disc-infer 'energies x)))
      (ebm-nll-loss es target-idx beta))))

(define-class ContrastiveDivergenceLoss (EBMLoss)
  "Contrastive Divergence loss: samples `y_neg` via `sampler` (e.g. `LangevinInfer` or `GDInfer`),
optionally initialized near `y_pos + N(0, init-noise^2)`, and computes:
  L = mean(E(x, y_pos) - E(x, y_neg)) + reg * mean(E_pos^2 + E_neg^2).
Usage:
  (ContrastiveDivergenceLoss ebm sampler ['from-pos? #t] ['init-noise 0.5] ['reg 0.01])"
  (fields sampler (from-pos? #t) (init-noise 0.5) (reg 0.0))
  (constructor (e samp . opts)
    (super 'init e)
    (let ((cfg (%nn-parse-opts opts '((from-pos? . #t) (init-noise . 0.5) (reg . 0.0)))))
      (setq sampler    samp
            from-pos?  (dict-ref cfg 'from-pos? #t)
            init-noise (dict-ref cfg 'init-noise 0.5)
            reg        (dict-ref cfg 'reg 0.0))))
  (method (loss x y-pos)
    (let* ((e-pos  (ebm 'energy x y-pos))
           (y-neg  (if from-pos?
                       (let* ((yp-d (y-pos 'detach))
                              (y0   (if (> init-noise 0.0)
                                        (yp-d 'add ((tensor-randn (yp-d 'shape) 'device (yp-d 'device))
                                                    'mul init-noise))
                                        yp-d)))
                         (sampler 'infer x 'y-init y0))
                       (sampler 'infer x)))
           (e-neg  (ebm 'energy x (y-neg 'detach))))
      (ebm-cd-loss e-pos e-neg reg))))
