;; lib/nnlib/ebm.scm — Modular Energy-Based Models, Inference Containers & Loss Modules
;;
;; Inspired by LeCun et al. (2006), "A Tutorial on Energy-Based Learning".
;;
;; Design Philosophy:
;;   1. An `EBM` is simply a (possibly trainable) scalar cost `Module`:
;;        (ebm x ... y) / (ebm 'energy x ... y) -> scalar energy [B] (or [])
;;      Lower energy means higher compatibility between observed x and inferred y.
;;   2. Inference procedures are separate container `Module`s (`Inferencer`) that
;;      hold an `EBM` as a member (`ebm`) and implement y* = argmin_y E(x, y):
;;        GDInfer, AdamInfer, LangevinInfer, DiscreteInfer, CEMInfer
;;   3. Latent-variable elimination is itself an `EBM` (`MinEBM`, `FreeEnergyEBM`),
;;      so latent EBMs compose recursively inside any outer `Inferencer` or `SumEBM`.
;;   4. Training objectives are separate `EBMLoss` modules wrapping an `EBM`
;;      (and optional negative-sampling `Inferencer`), plugging directly into `Trainer`.
;;
;; Provides:
;;   Functional Losses:
;;     ebm-energy-loss, ebm-perceptron-loss, ebm-hinge-loss (ebm-margin-loss),
;;     ebm-log-loss, ebm-contrastive-loss, ebm-nll-loss, ebm-cd-loss
;;   Abstract Base & Primitive Cost EBMs (`< EBM < Module`):
;;     EBM, FunctionalEBM, MSECost, L1Cost, CosineCost, CrossEntropyCost
;;   Trainable & Composite EBMs (`< EBM`):
;;     RegressorEBM (FeedforwardEBM), JointEmbeddingEBM, SiameseEBM,
;;     MLPEBM, BilinearEBM, SumEBM, MinEBM, FreeEnergyEBM
;;   Inference Containers (`< Inferencer < Module`):
;;     Inferencer, GDInfer, AdamInfer, LangevinInfer, DiscreteInfer, CEMInfer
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
;; 3. Abstract EBM Base Class (Minimal Trainable Cost Contract)
;; ============================================================================

(define-class EBM (Module)
  "Minimal abstract base class for Energy-Based Models (trainable or stateless scalar costs).

An `EBM` satisfies one contract for `Inferencer` containers and `EBMLoss` modules:
  - `(ebm x ... y)` / `(ebm 'energy x ... y)` -> per-sample scalar energy tensor `[B]` (or `[]`)
  - `(ebm 'energy-multi obs-list y)` -> multi-input helper evaluating `E(x1, ..., xk, y)`

Subclassing example:
  (define-class Regressor (EBM)
    (fields net1 net2 (cost (MSECost)))
    (constructor (n1 n2) (setq net1 n1 net2 n2))
    (method (submodules) (list net1 net2 cost))
    (method (energy x y) (cost (net1 x) (net2 y))))"
  (method (energy . args)
    "Compute per-sample scalar energy E(x..., y). Override in subclasses."
    (error "EBM.energy: subclass must implement (method (energy ...) ...)"))
  (method (energy-multi obs-list y)
    "Evaluate energy E(x1, ..., xk, y) for a list of 0, 1, or N observed inputs `obs-list`."
    (%ebm-scalar-energy (apply send self 'energy (append obs-list (list y)))))
  (method (forward . args)
    "Calling an EBM directly evaluates its scalar energy."
    (%ebm-scalar-energy (apply send self 'energy args))))

;; ============================================================================
;; 4. Primitive / Stateless Cost EBMs (Subclasses of `EBM`)
;; ============================================================================

(define-class FunctionalEBM (EBM)
  "Wrap any Scheme procedure or Module `(lambda (x... y) -> energy)` as an `EBM`.
Usage: (FunctionalEBM fn-or-module)"
  (fields fn)
  (constructor (f)
    (setq fn f)
    (when (is-a? f Module) (setq device (field f 'device))))
  (method (submodules)
    (if (is-a? fn Module) (list fn) '()))
  (method (energy . args)
    (%ebm-scalar-energy (apply fn args))))

(define-class MSECost (EBM)
  "Squared Euclidean distance energy: E(a, b) = 0.5 * sum((a - b)^2) (or mean when `'reduction 'mean`).
Usage: (MSECost ['reduction 'half-sum])  ; 'half-sum (default) | 'sum | 'mean"
  (fields (reduction 'half-sum))
  (constructor opts
    (when (pair? opts)
      (if (and (= (length opts) 1) (symbol? (car opts)))
          (setq reduction (car opts))
          (let ((cfg (%nn-parse-opts opts '((reduction . half-sum)))))
            (setq reduction (dict-ref cfg 'reduction 'half-sum))))))
  (method (energy a b)
    (let* ((diff (a 'sub b))
           (sq   (diff 'mul diff))
           (nd   (sq 'ndim)))
      (cond
        ((<= nd 1)
         (cond ((eq? reduction 'mean) (sq 'mean))
               ((eq? reduction 'sum)  (sq 'sum))
               (else                  ((sq 'sum) 'mul 0.5))))
        (else
         (let ((flat (sq 'flatten 1)))
           (cond ((eq? reduction 'mean) (flat 'mean -1))
                 ((eq? reduction 'sum)  (flat 'sum -1))
                 (else                  ((flat 'sum -1) 'mul 0.5)))))))))

(define-class L1Cost (EBM)
  "L1 (Manhattan) distance energy: E(a, b) = sum(|a - b|) (or mean when `'reduction 'mean`).
Usage: (L1Cost ['reduction 'sum])  ; 'sum (default) | 'mean"
  (fields (reduction 'sum))
  (constructor opts
    (when (pair? opts)
      (if (and (= (length opts) 1) (symbol? (car opts)))
          (setq reduction (car opts))
          (let ((cfg (%nn-parse-opts opts '((reduction . sum)))))
            (setq reduction (dict-ref cfg 'reduction 'sum))))))
  (method (energy a b)
    (let* ((ad ((a 'sub b) 'abs))
           (nd (ad 'ndim)))
      (if (<= nd 1)
          (if (eq? reduction 'mean) (ad 'mean) (ad 'sum))
          (let ((flat (ad 'flatten 1)))
            (if (eq? reduction 'mean) (flat 'mean -1) (flat 'sum -1)))))))

(define-class CosineCost (EBM)
  "Cosine dissimilarity energy: E(a, b) = 1 - <a, b> / (||a|| * ||b|| + eps).
Usage: (CosineCost ['eps 1e-8])"
  (fields (eps 1e-8))
  (constructor opts
    (let ((cfg (%nn-parse-opts opts '((eps . 1e-8)))))
      (setq eps (dict-ref cfg 'eps 1e-8))))
  (method (energy a b)
    (let* ((fa  (if (> (a 'ndim) 1) (a 'flatten 1) a))
           (fb  (if (> (b 'ndim) 1) (b 'flatten 1) b))
           (dot ((fa 'mul fb) 'sum -1))
           (na  ((((fa 'mul fa) 'sum -1) 'add eps) 'sqrt))
           (nb  ((((fb 'mul fb) 'sum -1) 'add eps) 'sqrt))
           (cos (dot 'div (na 'mul nb))))
      ((cos 'neg) 'add 1.0))))

(define-class CrossEntropyCost (EBM)
  "Per-sample Cross-Entropy energy: E(logits, target-idx) = -log softmax(logits)[target-idx].
Interprets standard multi-class classification logits [B, C] and int64 labels [B] as an EBM.
Usage: (CrossEntropyCost)"
  (method (energy logits target)
    (let* ((logp (nn-log-softmax logits -1))
           (B    (logits 'size 0))
           (idx  (if (= (target 'ndim) 1) (target 'unsqueeze 1) target))
           (picked (logp 'gather 1 idx)))
      ((picked 'squeeze 1) 'neg))))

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
    (let ((items (if (and (= (length args) 1) (list? (car args))
                          (not (and (pair? (car args)) (number? (caar args)))))
                     (car args)
                     args)))
      (setq terms
            (map (lambda (it)
                   (if (and (pair? it) (number? (car it)))
                       (cons (car it) (cadr it))
                       (cons 1.0 it)))
                 items))))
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
  "Abstract inference container holding an `EBM` member and computing y* = argmin_y E(x, y).
Subclasses implement `(infer-multi-info obs-list . opts)` returning a dict with `'y` and `'energy`."
  (fields ebm)
  (constructor (e)
    (setq ebm (if (is-a? e EBM) e (FunctionalEBM e)))
    (when (is-a? ebm Module) (setq device (field ebm 'device))))
  (method (submodules) (list ebm))
  (method (energy . args)
    "Passthrough to the wrapped EBM's energy function."
    (apply send ebm 'energy args))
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
  (constructor (e . opts)
    (super 'init e)
    (let ((cfg (%nn-parse-opts opts '((steps . 50) (step-size . 0.1) (momentum . 0.0)
                                      (grad-clip . #f) (y-shape . #f) (init-y . #f)
                                      (init-std . 0.0) (y-min . #f) (y-max . #f)
                                      (project-y . #f) (tol . 1e-6)))))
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
  (constructor (e . opts)
    (super 'init e)
    (let ((cfg (%nn-parse-opts opts '((steps . 50) (lr . 0.05) (beta1 . 0.9) (beta2 . 0.999)
                                      (eps . 1e-8) (y-shape . #f) (init-y . #f) (init-std . 0.0)
                                      (y-min . #f) (y-max . #f) (project-y . #f)))))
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
  (constructor (e . opts)
    (super 'init e)
    (let ((cfg (%nn-parse-opts opts '((steps . 20) (step-size . 0.1) (noise-std . 0.05)
                                      (grad-clip . #f) (y-shape . #f) (init-y . #f)
                                      (init-std . 1.0) (y-min . #f) (y-max . #f) (project-y . #f)))))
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
  (constructor (e cands . opts)
    (super 'init e)
    (let ((cfg (%nn-parse-opts opts '((beta . 1.0)))))
      (setq candidates cands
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
  (constructor (e . opts)
    (super 'init e)
    (let ((cfg (%nn-parse-opts opts '((steps . 8) (pop-size . 64) (elite-frac . 0.15)
                                      (init-std . 1.0) (y-shape . #f)
                                      (y-min . #f) (y-max . #f) (project-y . #f)))))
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
    (setq inner-ebm (if (is-a? inner EBM) inner (FunctionalEBM inner))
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
    (setq ebm (if (is-a? e EBM) e (FunctionalEBM e)))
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
