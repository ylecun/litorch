;; ============================================================================
;; lib/nnlib/cost.scm — Unified `Cost` & Safety `Constraints` Modules (`lib/nnlib`)
;; ============================================================================
;;
;; Fundamental scalar-valued Cost & safety-guardrail Constraints hierarchy for
;; `lib/nnlib` (used directly by `EBM` in `lib/nnlib/ebm.scm` and by `packages/jepa`):
;;
;;   1. `Cost` (< Module):
;;        Scalar-valued module `(cost a b)` / `(cost 'energy a b)` -> `[B]` (or `[]`).
;;        Declares `(cost 'input-specs)` specifying for each input:
;;          - `'type`       : `'continuous` | `'discrete` | `'mixed`
;;          - `'grad?`      : `#t` | `#f` (whether gradient is available)
;;          - `'bounds`     : optional `(lo hi)`
;;          - `'candidates` : optional finite set (for discrete inputs)
;;        This informs any containing `EBM` or `JEPAbase` which inference-by-search
;;        procedure can be used (`'lbfgs`, `'cg`, `'adam`, `'gd`, `'cem`, `'nevergrad`, `'discrete`).
;;
;;        Works seamlessly on BOTH raw PyTorch `Tensor`s AND multi-modal 5D `State`
;;        objects (duck-typed via `(has-method? x 'modalities)` with zero circular deps).
;;
;;        Concrete Costs:
;;          - `FunctionalCost`   : wraps any `(lambda (...) -> scalar)` with explicit `input-specs`
;;          - `MSECost`          : squared L2 distance (raw Tensor OR multi-modal State)
;;          - `L1Cost`           : L1 / Manhattan distance (raw Tensor OR multi-modal State)
;;          - `SmoothL1Cost`     : Huber / Smooth-L1 loss (raw Tensor OR multi-modal State)
;;          - `CosineCost`       : cosine dissimilarity `1 - cos(a, b)`
;;          - `CrossEntropyCost` : per-sample NLL `-log softmax(logits)[target]` (discrete target!)
;;          - `DiscreteCost`     : non-differentiable discrete-input cost (`'type 'discrete`, `'grad? #f`)
;;          - `CompositeCost` (`SumCost`): weighted sum of `Cost` modules (auto-merges `input-specs`)
;;
;;   2. `Constraints` (< Module):
;;        Safety guardrails evaluated on predicted state / candidate `y` (and optional action `u`):
;;          `(constraints 'evaluate y [u])` -> `#dict('ineq ... 'eq ... 'violation ... 'max-violation ... 'feasible? ...)`
;;        Concrete Guardrails:
;;          - `BoxConstraint`, `NormConstraint`, `ForbiddenZoneConstraint`,
;;            `FunctionalConstraint`, `CompositeConstraints`

;; ==================== 1. Internal Helpers & Input Specs ====================

(define (%cost-scalar e)
  "Normalize a scalar energy/cost tensor: squeeze trailing singleton dim when ndim >= 2."
  (let ((nd (e 'ndim)))
    (if (and (>= nd 2) (= (e 'size (- nd 1)) 1))
        (e 'squeeze (- nd 1))
        e)))

(define (%cost-is-state? x)
  "Duck-type check for a multi-modal `State` container (avoids coupling `nnlib` to `packages/jepa`)."
  (and (not (tensor? x))
       (not (number? x))
       (not (symbol? x))
       (not (string? x))
       (not (pair? x))
       (not (null? x))
       (not (boolean? x))
       (not (dict? x))
       (try (and (list? (x 'modalities)) #t)
            (catch _ #f))))

(define (make-input-spec name type grad? . opts)
  "Create an input specification `#dict` describing an input to a `Cost`, `Constraints`, or `EBM`.
`type`: `'continuous` | `'discrete` | `'mixed`; `grad?`: `#t` | `#f`.
Optional keys: `'bounds '(lo hi)`, `'candidates <list-or-tensor>`."
  (let* ((cfg (%nn-parse-opts opts '((bounds . #f) (candidates . #f))))
         (d   (make-dict)))
    (dict-set! d 'name       name)
    (dict-set! d 'type       type)
    (dict-set! d 'grad?      (and grad? #t))
    (dict-set! d 'bounds     (dict-ref cfg 'bounds #f))
    (dict-set! d 'candidates (dict-ref cfg 'candidates #f))
    d))

;; ==================== 2. `Cost` Base Class (`< Module`) ====================

(define-class Cost (Module)
  "Abstract base class for scalar Cost modules (subclass of `Module`, parent of `EBM`).
Evaluates a per-sample scalar tensor `[B]` (or scalar `[]`) via `(cost args...)` or `(cost 'energy args...)`.

Declares `(cost 'input-specs)` specifying for each input whether it is `'continuous` or `'discrete`
and whether gradients are available (`'grad?`), informing any containing `EBM` or `JEPA` what
inference-by-search procedure can be used!

Supports both raw PyTorch `Tensor`s and multi-modal 5D `State` objects transparently."
  (fields (specs #f)
          (modality-weights #f)
          (time-weights 'uniform))

  (constructor opts
    (let ((cfg (%nn-parse-opts opts '((input-specs . #f)
                                      (modality-weights . #f)
                                      (time-weights . uniform)))))
      (setq specs            (dict-ref cfg 'input-specs #f)
            modality-weights (dict-ref cfg 'modality-weights #f)
            time-weights     (dict-ref cfg 'time-weights 'uniform))))

  (method (input-specs)
    "Return list of input specification `#dict`s describing `(name, type, grad?, bounds, candidates)`."
    (or specs
        (list (make-input-spec 'input-0 'continuous #t)
              (make-input-spec 'input-1 'continuous #t))))

  (method (input-spec idx-or-name)
    "Return input spec by integer index (supports negative index e.g. `-1` for last input) or symbol name."
    (let ((ss (self 'input-specs)))
      (cond
        ((integer? idx-or-name)
         (let* ((n (length ss))
                (i (if (< idx-or-name 0) (+ n idx-or-name) idx-or-name)))
           (if (and (>= i 0) (< i n)) (list-ref ss i) #f)))
        (else
         (let loop ((xs ss))
           (cond ((null? xs) #f)
                 ((eq? (dict-ref (car xs) 'name) idx-or-name) (car xs))
                 (else (loop (cdr xs)))))))))

  (method (differentiable? . rest)
    "Check whether gradient is available w.r.t. input `idx-or-name` (default 0)."
    (let ((sp (self 'input-spec (if (pair? rest) (car rest) 0))))
      (and sp (dict-ref sp 'grad? #f))))

  (method (input-type . rest)
    "Return `'continuous`, `'discrete`, or `'mixed` for input `idx-or-name` (default 0)."
    (let ((sp (self 'input-spec (if (pair? rest) (car rest) 0))))
      (if sp (dict-ref sp 'type 'continuous) 'continuous)))

  (method (recommended-inferencer . rest)
    "Inform the containing `EBM` / `JEPAbase` which inference strategy is compatible with this `Cost`
(and optional search-variable spec): `'lbfgs` (continuous+grad), `'cem` (continuous+no-grad), or `'discrete`."
    (let* ((var-spec (if (pair? rest) (car rest) #f))
           (v-type   (if var-spec (dict-ref var-spec 'type 'continuous) (self 'input-type 0)))
           (v-grad?  (if var-spec (and (dict-ref var-spec 'grad? #t) (self 'differentiable? 0))
                                  (self 'differentiable? 0))))
      (cond
        ((eq? v-type 'discrete) 'discrete)
        (v-grad?                'lbfgs)
        (else                   'cem))))

  ;; ---- State-Aware Temporal & Modality Helpers ----

  (method (%align-state-tensor t1 t2)
    ;; Broadcast t2 [B, 1, C, H, W] -> [B, T, C, H, W] when t1 has T > 1 and t2 has T = 1
    (let ((T1 (t1 'size 1))
          (T2 (t2 'size 1)))
      (cond
        ((= T1 T2) t2)
        ((= T2 1)  (t2 'expand (t1 'shape)))
        ((> T2 T1) (t2 'slice 1 (- T2 T1) T2))
        (else (error (format "Cost: incompatible time lengths ~a vs ~a" T1 T2))))))

  (method (%reduce-time per-step)
    ;; per-step: [B, T] -> [B] using `time-weights` ('uniform | 'final | 'exp-weighted | list)
    (let ((T   (per-step 'size 1))
          (dev (per-step 'device))
          (dt  (per-step 'dtype)))
      (cond
        ((= T 1) (per-step 'select 1 0))
        ((eq? time-weights 'final) (per-step 'select 1 (- T 1)))
        ((eq? time-weights 'exp-weighted)
         (let* ((raw (let lp ((t 0) (acc '()))
                       (if (>= t T) (reverse acc) (lp (+ t 1) (cons (expt 2.0 t) acc)))))
                (tot (apply + raw))
                (ws  ((tensor (map (lambda (v) (/ v tot)) raw) 'dtype dt 'device dev) 'reshape (list 1 T))))
           ((per-step 'mul ws) 'sum 1)))
        ((list? time-weights)
         (let* ((tot (apply + time-weights))
                (ws  ((tensor (map (lambda (v) (/ (exact->inexact v) tot)) time-weights)
                              'dtype dt 'device dev) 'reshape (list 1 T))))
           ((per-step 'mul ws) 'sum 1)))
        (else (per-step 'mean 1)))))

  (method (%modality-weight mod-sym)
    (if (not modality-weights)
        1.0
        (let ((k (symbol->string mod-sym)))
          (if (dict-has? modality-weights k)
              (dict-ref modality-weights k)
              (dict-ref modality-weights mod-sym 1.0)))))

  (method (%state-pair-cost s1 s2 step-fn)
    ;; Apply `step-fn(t1, t2) -> [B, T]` across all shared modalities of two `State`s -> `[B]`
    (let ((tot #f))
      (for-each
        (lambda (m)
          (when (s2 'has? m)
            (let* ((w  (self '%modality-weight m))
                   (t1 (s1 'get m))
                   (t2 (self '%align-state-tensor t1 (s2 'get m)))
                   (ps (step-fn t1 t2))
                   (c  ((self '%reduce-time ps) 'mul w)))
              (set! tot (if tot (tot 'add c) c)))))
        (s1 'modalities))
      (unless tot
        (error (format "Cost: no shared modalities between ~a and ~a"
                       (s1 'modalities) (s2 'modalities))))
      tot))

  ;; ---- Core Scalar Cost Evaluation Contract ----

  (method (energy . args)
    "Compute per-sample scalar cost/energy `[B]` (or `[]`). Override in subclasses."
    (error "Cost.energy: subclass must implement (method (energy ...) ...)"))

  (method (energy-multi obs-list y)
    "Evaluate scalar cost/energy for a list of 0, 1, or N observed inputs `obs-list` and variable `y`."
    (%cost-scalar (apply send self 'energy (append obs-list (list y)))))

  (method (forward . args)
    "Calling a `Cost` (or `EBM`) directly evaluates its scalar value."
    (%cost-scalar (apply send self 'energy args))))

;; ==================== 3. Primitive & Composite Cost Modules ====================

(define-class FunctionalCost (Cost)
  "Wrap any Scheme procedure or Module `(lambda (args...) -> scalar)` as a `Cost` with optional `input-specs`.
Usage:
  (FunctionalCost fn ['input-specs (list (make-input-spec 'predicted 'continuous #f) ...)])"
  (fields fn)
  (constructor (f . opts)
    (apply super 'init opts)
    (setq fn f)
    (when (is-a? f Module) (setq device (field f 'device))))
  (method (submodules) (if (is-a? fn Module) (list fn) '()))
  (method (energy . args) (%cost-scalar (apply fn args))))

(define-class MSECost (Cost)
  "Differentiable continuous squared Euclidean cost working on BOTH raw Tensors and multi-modal `State`s:
  - On raw Tensors: `0.5 * sum((a - b)^2)` (default `'reduction 'half-sum`, or `'sum` / `'mean`)
  - On `State`s: per-timestep mean squared error over `(C, H, W)` reduced over time via `'time-weights`
    (`'uniform`, `'final`, `'exp-weighted`) and `'modality-weights`.
Usage:
  (MSECost ['reduction 'half-sum] ['time-weights 'uniform] ['modality-weights #f])"
  (fields (reduction 'half-sum))
  (constructor opts
    (let* ((norm-opts (if (and (= (length opts) 1) (symbol? (car opts)))
                          (list 'reduction (car opts))
                          opts))
           (cfg (%nn-parse-opts norm-opts '((reduction . half-sum) (time-weights . uniform) (modality-weights . #f)))))
      (super 'init
             'input-specs      (list (make-input-spec 'predicted 'continuous #t)
                                     (make-input-spec 'target    'continuous #t))
             'time-weights     (dict-ref cfg 'time-weights 'uniform)
             'modality-weights (dict-ref cfg 'modality-weights #f))
      (setq reduction (dict-ref cfg 'reduction 'half-sum))))
  (method (energy a b)
    (if (or (%cost-is-state? a) (%cost-is-state? b))
        (self '%state-pair-cost a b
              (lambda (t1 t2)
                (let* ((d (t1 'sub t2)) (sq (d 'mul d)))
                  ((sq 'reshape (list (sq 'size 0) (sq 'size 1) -1)) 'mean 2))))
        (let* ((diff (a 'sub b))
               (sq   (diff 'mul diff))
               (nd   (sq 'ndim)))
          (if (<= nd 1)
              (cond ((eq? reduction 'mean) (sq 'mean))
                    ((eq? reduction 'sum)  (sq 'sum))
                    (else                  ((sq 'sum) 'mul 0.5)))
              (let ((flat (sq 'flatten 1)))
                (cond ((eq? reduction 'mean) (flat 'mean -1))
                      ((eq? reduction 'sum)  (flat 'sum -1))
                      (else                  ((flat 'sum -1) 'mul 0.5)))))))))

(define-class L1Cost (Cost)
  "Differentiable continuous L1 (Manhattan) cost working on BOTH raw Tensors and multi-modal `State`s."
  (fields (reduction 'sum))
  (constructor opts
    (let* ((norm-opts (if (and (= (length opts) 1) (symbol? (car opts)))
                          (list 'reduction (car opts))
                          opts))
           (cfg (%nn-parse-opts norm-opts '((reduction . sum) (time-weights . uniform) (modality-weights . #f)))))
      (super 'init
             'input-specs      (list (make-input-spec 'predicted 'continuous #t)
                                     (make-input-spec 'target    'continuous #t))
             'time-weights     (dict-ref cfg 'time-weights 'uniform)
             'modality-weights (dict-ref cfg 'modality-weights #f))
      (setq reduction (dict-ref cfg 'reduction 'sum))))
  (method (energy a b)
    (if (or (%cost-is-state? a) (%cost-is-state? b))
        (self '%state-pair-cost a b
              (lambda (t1 t2)
                (let ((ad ((t1 'sub t2) 'abs)))
                  ((ad 'reshape (list (ad 'size 0) (ad 'size 1) -1)) 'mean 2))))
        (let* ((ad ((a 'sub b) 'abs))
               (nd (ad 'ndim)))
          (if (<= nd 1)
              (if (eq? reduction 'mean) (ad 'mean) (ad 'sum))
              (let ((flat (ad 'flatten 1)))
                (if (eq? reduction 'mean) (flat 'mean -1) (flat 'sum -1))))))))

(define-class SmoothL1Cost (Cost)
  "Differentiable Huber / Smooth-L1 cost working on BOTH raw Tensors and multi-modal `State`s."
  (fields (beta 1.0))
  (constructor opts
    (let ((cfg (%nn-parse-opts opts '((beta . 1.0) (time-weights . uniform) (modality-weights . #f)))))
      (super 'init
             'input-specs      (list (make-input-spec 'predicted 'continuous #t)
                                     (make-input-spec 'target    'continuous #t))
             'time-weights     (dict-ref cfg 'time-weights 'uniform)
             'modality-weights (dict-ref cfg 'modality-weights #f))
      (setq beta (dict-ref cfg 'beta 1.0))))
  (method (%huber t1 t2)
    (let* ((d   ((t1 'sub t2) 'abs))
           (sq  (((d 'mul d) 'mul 0.5) 'div beta))
           (lin (d 'sub (* 0.5 beta)))
           (m   ((< d beta) 'to (d 'dtype))))
      ((m 'mul sq) 'add (((m 'neg) 'add 1.0) 'mul lin))))
  (method (energy a b)
    (if (or (%cost-is-state? a) (%cost-is-state? b))
        (self '%state-pair-cost a b
              (lambda (t1 t2)
                (let ((h (self '%huber t1 t2)))
                  ((h 'reshape (list (h 'size 0) (h 'size 1) -1)) 'mean 2))))
        (let ((h (self '%huber a b)))
          (if (<= (h 'ndim) 1) (h 'mean) ((h 'flatten 1) 'mean -1))))))

(define-class CosineCost (Cost)
  "Differentiable cosine dissimilarity cost `1 - <a, b> / (||a|| ||b|| + eps)` on Tensors or `State`s."
  (fields (eps 1e-8))
  (constructor opts
    (let ((cfg (%nn-parse-opts opts '((eps . 1e-8) (time-weights . uniform) (modality-weights . #f)))))
      (super 'init
             'input-specs      (list (make-input-spec 'predicted 'continuous #t)
                                     (make-input-spec 'target    'continuous #t))
             'time-weights     (dict-ref cfg 'time-weights 'uniform)
             'modality-weights (dict-ref cfg 'modality-weights #f))
      (setq eps (dict-ref cfg 'eps 1e-8))))
  (method (energy a b)
    (if (or (%cost-is-state? a) (%cost-is-state? b))
        (self '%state-pair-cost a b
              (lambda (t1 t2)
                (let* ((B  (t1 'size 0)) (T (t1 'size 1))
                       (f1 (t1 'reshape (list B T -1)))
                       (f2 (t2 'reshape (list B T -1)))
                       (n1 ((((f1 'mul f1) 'sum 2 #t) 'add eps) 'sqrt))
                       (n2 ((((f2 'mul f2) 'sum 2 #t) 'add eps) 'sqrt))
                       (cs (((f1 'div n1) 'mul (f2 'div n2)) 'sum 2)))
                  ((cs 'neg) 'add 1.0))))
        (let* ((fa  (if (> (a 'ndim) 1) (a 'flatten 1) a))
               (fb  (if (> (b 'ndim) 1) (b 'flatten 1) b))
               (dot ((fa 'mul fb) 'sum -1))
               (na  ((((fa 'mul fa) 'sum -1) 'add eps) 'sqrt))
               (nb  ((((fb 'mul fb) 'sum -1) 'add eps) 'sqrt))
               (cos (dot 'div (na 'mul nb))))
          ((cos 'neg) 'add 1.0)))))

(define-class CrossEntropyCost (Cost)
  "Per-sample Cross-Entropy cost: `E(logits, target-idx) = -log softmax(logits)[target-idx]`.
Explicitly declares continuous differentiable logits (input 0) and discrete non-differentiable target (input 1)."
  (constructor opts
    (super 'init 'input-specs
           (list (make-input-spec 'logits 'continuous #t)
                 (make-input-spec 'target 'discrete   #f))))
  (method (energy logits target)
    (let* ((logp   (nn-log-softmax logits -1))
           (idx    (if (= (target 'ndim) 1) (target 'unsqueeze 1) target))
           (picked (logp 'gather 1 idx)))
      ((picked 'squeeze 1) 'neg))))

(define-class DiscreteCost (Cost)
  "Non-differentiable / discrete-input Cost module (`'type 'discrete`, `'grad? #f`).
Informs any containing `EBM` or `JEPAbase` to use `DiscreteInfer` or zeroth-order optimization!"
  (fields fn (threshold 0.25))
  (constructor opts
    (let* ((cfg (%nn-parse-opts opts '((fn . #f) (threshold . 0.25) (candidates . #f))))
           (cnd (dict-ref cfg 'candidates #f)))
      (super 'init 'input-specs
             (list (make-input-spec 'predicted 'discrete #f 'candidates cnd)
                   (make-input-spec 'target    'discrete #f)))
      (setq fn        (dict-ref cfg 'fn #f)
            threshold (dict-ref cfg 'threshold 0.25))))
  (method (energy a b)
    (if fn
        (%cost-scalar (fn a b))
        (let* ((mse  ((MSECost 'time-weights 'final) a b))
               (dist ((mse 'add 1e-12) 'sqrt))
               (out  ((> dist threshold) 'to (dist 'dtype))))
          (dist 'mul out)))))

(define-class CompositeCost (Cost)
  "Weighted sum of multiple `Cost` modules: `sum_i w_i * cost_i(args...)`.
Automatically derives combined `input-specs`: `grad?` is `#t` iff EVERY term is differentiable!
Usage:
  (CompositeCost c1 c2 ...)
  (CompositeCost (list 1.0 c1) (list 0.25 c2))"
  (fields (terms '()))
  (constructor args
    (let* ((items (if (and (= (length args) 1) (list? (car args))
                           (not (and (pair? (car args)) (number? (caar args)))))
                      (car args)
                      args))
           (parsed (map (lambda (it)
                          (if (and (pair? it) (number? (car it)))
                              (cons (exact->inexact (car it)) (cadr it))
                              (cons 1.0 it)))
                        items))
           (all-g? (let lp ((ts parsed) (ok #t))
                     (if (null? ts) ok
                         (lp (cdr ts) (and ok ((cdar ts) 'differentiable? 0))))))
           (any-d? (let lp ((ts parsed) (d #f))
                     (if (null? ts) d
                         (lp (cdr ts) (or d (eq? ((cdar ts) 'input-type 0) 'discrete)))))))
      (super 'init 'input-specs
             (list (make-input-spec 'predicted (if any-d? 'mixed 'continuous) all-g?)
                   (make-input-spec 'target    'continuous all-g?)))
      (setq terms parsed)))
  (method (submodules) (map cdr terms))
  (method (energy . args)
    (let loop ((ts terms) (acc #f))
      (if (null? ts)
          acc
          (let* ((w   (caar ts))
                 (mod (cdar ts))
                 (e   (%cost-scalar (apply send mod 'energy args)))
                 (we  (if (= w 1.0) e (e 'mul w))))
            (loop (cdr ts) (if acc (acc 'add we) we)))))))

(define SumCost CompositeCost "Alias for `CompositeCost`.")

;; ==================== 4. Safety Guardrail `Constraints` Modules ====================

(define-class Constraints (Module)
  "Safety guardrails module evaluated on candidate/predicted State or Tensor `sp` (and optional action `u`).
`(constraints 'evaluate sp [u])` returns `#dict`:
  - `'ineq`          : list of inequality tensors g_i(sp, u) <= 0 (feasible when <= 0)
  - `'eq`            : list of equality tensors   h_j(sp, u) = 0
  - `'violation`     : per-sample total violation `[B]`
  - `'max-violation` : scalar float max violation across batch
  - `'feasible?`     : boolean (`max-violation <= tol`)
Declares `'input-specs` (`grad?` available or black-box)."
  (fields (specs #f) (tol 1e-3))

  (constructor opts
    (let ((cfg (%nn-parse-opts opts '((input-specs . #f) (tol . 1e-3)))))
      (setq specs (or (dict-ref cfg 'input-specs #f)
                      (list (make-input-spec 'predicted 'continuous #t)
                            (make-input-spec 'action    'continuous #t)))
            tol   (dict-ref cfg 'tol 1e-3))))

  (method (input-specs) specs)
  (method (differentiable?)
    (let ((sp (car specs)))
      (and sp (dict-ref sp 'grad? #f))))

  (method (%extract-tensor st modality)
    (cond
      ((%cost-is-state? st) (st 'get modality))
      ((tensor? st) st)
      (else (error "Constraints: expected State or Tensor, got" st))))

  (method (%pack-result ineq-list eq-list)
    (let ((max-v 0.0) (tot #f))
      (for-each
        (lambda (g)
          (let* ((pos (nn-relu g))
                 (v   ((pos 'max) 'item))
                 (ps  (if (> (pos 'ndim) 1) ((pos 'flatten 1) 'sum -1) pos)))
            (when (> v max-v) (set! max-v v))
            (set! tot (if tot (tot 'add ps) ps))))
        ineq-list)
      (for-each
        (lambda (h)
          (let* ((ab (h 'abs))
                 (v  ((ab 'max) 'item))
                 (ps (if (> (ab 'ndim) 1) ((ab 'flatten 1) 'sum -1) ab)))
            (when (> v max-v) (set! max-v v))
            (set! tot (if tot (tot 'add ps) ps))))
        eq-list)
      (let ((d (make-dict)))
        (dict-set! d 'ineq          ineq-list)
        (dict-set! d 'eq            eq-list)
        (dict-set! d 'violation     (or tot (tensor 0.0)))
        (dict-set! d 'max-violation max-v)
        (dict-set! d 'feasible?     (<= max-v tol))
        d)))

  (method (evaluate sp . rest) (self '%pack-result '() '()))
  (method (forward sp . rest)  (dict-ref (apply send self 'evaluate sp rest) 'violation)))

(define-class BoxConstraint (Constraints)
  "Safety box guardrail `lo <= x <= hi` on a `State` modality or raw `Tensor`."
  (fields modality lower upper (target 'state))
  (constructor (mod lo hi . opts)
    (let ((cfg (%nn-parse-opts opts '((target . state) (tol . 1e-3)))))
      (super 'init 'tol (dict-ref cfg 'tol 1e-3))
      (setq modality mod lower lo upper hi target (dict-ref cfg 'target 'state))))
  (method (evaluate sp . rest)
    (let* ((u  (if (pair? rest) (car rest) #f))
           (st (if (eq? target 'action) u sp))
           (t  (self '%extract-tensor st modality))
           (gs '()))
      (when upper (set! gs (cons (t 'sub upper) gs)))
      (when lower (set! gs (cons ((t 'neg) 'add lower) gs)))
      (self '%pack-result (reverse gs) '()))))

(define-class NormConstraint (Constraints)
  "Safety L2-norm guardrail `||x||_2 <= max-norm` on a `State` modality or raw `Tensor`."
  (fields modality max-norm (target 'state))
  (constructor (mod max-n . opts)
    (let ((cfg (%nn-parse-opts opts '((target . state) (tol . 1e-3)))))
      (super 'init 'tol (dict-ref cfg 'tol 1e-3))
      (setq modality mod max-norm max-n target (dict-ref cfg 'target 'state))))
  (method (evaluate sp . rest)
    (let* ((u   (if (pair? rest) (car rest) #f))
           (st  (if (eq? target 'action) u sp))
           (t   (self '%extract-tensor st modality))
           (nrm (if (>= (t 'ndim) 3)
                    (let ((f (t 'reshape (list (t 'size 0) (t 'size 1) -1))))
                      ((((f 'mul f) 'sum 2) 'add 1e-8) 'sqrt))
                    ((((t 'mul t) 'sum -1) 'add 1e-8) 'sqrt)))
           (g   (nrm 'sub max-norm)))
      (self '%pack-result (list g) '()))))

(define-class ForbiddenZoneConstraint (Constraints)
  "Keep-out obstacle guardrail `||x - center||_2 >= radius` (`radius - ||x - center||_2 <= 0`)."
  (fields modality center radius)
  (constructor (mod ctr rad . opts)
    (apply super 'init opts)
    (setq modality mod
          center   (if (tensor? ctr) ctr (tensor ctr 'dtype 'float32))
          radius   (exact->inexact rad)))
  (method (evaluate sp . rest)
    (let* ((t    (self '%extract-tensor sp modality))
           (dist (if (>= (t 'ndim) 3)
                     (let* ((f    (t 'reshape (list (t 'size 0) (t 'size 1) -1)))
                            (c    ((center 'to (f 'device)) 'reshape (list 1 1 -1)))
                            (diff (f 'sub c)))
                       ((((diff 'mul diff) 'sum 2) 'add 1e-8) 'sqrt))
                     (let* ((c    ((center 'to (t 'device)) 'reshape (list 1 -1)))
                            (diff (t 'sub c)))
                       ((((diff 'mul diff) 'sum -1) 'add 1e-8) 'sqrt))))
           (g    ((dist 'neg) 'add radius)))
      (self '%pack-result (list g) '()))))

(define-class FunctionalConstraint (Constraints)
  "Wrap custom `(lambda (sp u) -> #dict('ineq ... 'eq ...))` as a `Constraints` module."
  (fields fn)
  (constructor (f . opts)
    (apply super 'init opts)
    (setq fn f))
  (method (evaluate sp . rest)
    (let* ((u  (if (pair? rest) (car rest) #f))
           (cd (fn sp u)))
      (self '%pack-result (dict-ref cd 'ineq '()) (dict-ref cd 'eq '())))))

(define-class CompositeConstraints (Constraints)
  "Combine multiple `Constraints` guardrails (logical AND of all constraints)."
  (fields items)
  (constructor cs
    (let ((all-g? (let lp ((xs cs) (ok #t))
                    (if (null? xs) ok (lp (cdr xs) (and ok ((car xs) 'differentiable?)))))))
      (super 'init 'input-specs (list (make-input-spec 'predicted 'continuous all-g?)
                                      (make-input-spec 'action    'continuous all-g?)))
      (setq items cs)))
  (method (submodules) items)
  (method (evaluate sp . rest)
    (let ((all-in '()) (all-eq '()))
      (for-each
        (lambda (c)
          (let ((cd (apply send c 'evaluate sp rest)))
            (set! all-in (append all-in (dict-ref cd 'ineq '())))
            (set! all-eq (append all-eq (dict-ref cd 'eq   '())))))
        items)
      (self '%pack-result all-in all-eq))))
