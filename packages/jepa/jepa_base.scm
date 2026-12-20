;; ============================================================================
;; packages/jepa/jepa_base.scm — Inference-Only `JEPAbase` & `RolloutJEPA` (< EBM)
;; ============================================================================
;;
;; Clean, conceptually minimal polymorphic inference hierarchy:
;;
;;   EBM (< Cost < Module)
;;   └── JEPAbase  — Single-step / general cross-space JEPA inference:
;;                     x  --[encoder]--------> s
;;                     a  --[action-encoder]-> u    (optional / empty)
;;                    (s, u) --[predictor]---> sp   (arbitrary output space!)
;;                    (sp, goal) --[cost]----> scalar energy [B]
;;                    (sp, u)    --[constraints] -> optional safety guardrails
;;                    u* --[action-decoder]--> a*   (optional)
;;                    infer(x, goal) -> argmin_u cost(sp, goal) s.t. constraints(sp, u)
;;                    using ANY polymorphic `Inferencer` object (`LBFGSInfer`, `CGInfer`,
;;                    `AdamInfer`, `GDInfer`, `CEMInfer`, `NevergradInfer`, `DiscreteInfer`,
;;                    `ConstrainedInfer`, or user-defined subclass) — ZERO symbol dispatch!
;;       │
;;       └── RolloutJEPA — Multistep auto-regressive inference:
;;                           Assumes predictor output State is in the same space as `s`,
;;                           rolls out `sp_{1..H}` auto-regressively for horizon H,
;;                           and evaluates `cost` and `constraints` over the ENTIRE trajectory!

(define-class JEPAbase (EBM)
  "Inference-only Joint-Embedding Predictive Architecture (subclass of `EBM` < `Cost`).
Combines:
  - `encoder`        : `StateEncoder` mapping input State `x` -> latent State `s`
  - `action-encoder` : optional `StateEncoder` (or `#f`) mapping raw action `a` -> latent action `u`
  - `predictor`      : `StatePredictor` mapping `(s, u)` -> predicted State `sp`
                       (makes NO assumption that `sp` lives in the same space as `s` or `x`!)
  - `cost`           : `Cost` module mapping `(sp, goal)` -> per-sample scalar energy `[B]`
                       with `(cost 'input-specs)` informing default inference selection
  - `constraints`    : optional `Constraints` module for safety guardrails (inherited from `EBM`)
  - `inferencer`     : optional `Inferencer` instance (inherited from `EBM`; defaults from `input-specs`)
  - `action-decoder` : optional `StateDecoder` mapping optimal `u*` -> raw action `a*`

Usage:
  (define jepa
    (JEPAbase encoder predictor (MSECost)
      'action-encoder act-enc
      'constraints    guardrails
      'inferencer     (LBFGSInfer 'steps 20)
      'action-decoder act-dec
      'action-spec    (make-input-spec 'action 'continuous #t 'bounds '(-1.0 1.0))))"
  (fields encoder
          action-encoder
          predictor
          cost
          action-decoder
          (action-modality 'u)
          (action-spec #f))

  (constructor (enc pred cst . opts)
    (let* ((cfg (%nn-parse-opts opts '((action-encoder  . #f)
                                       (constraints     . #f)
                                       (inferencer      . #f)
                                       (action-decoder  . #f)
                                       (action-modality . u)
                                       (action-spec     . #f))))
           (c-mod (if (is-a? cst Cost) cst (FunctionalCost cst))))
      (setq encoder         enc
            action-encoder  (dict-ref cfg 'action-encoder #f)
            predictor       pred
            cost            c-mod
            constraints     (dict-ref cfg 'constraints #f)
            inferencer      (dict-ref cfg 'inferencer #f)
            action-decoder  (dict-ref cfg 'action-decoder #f)
            action-modality (dict-ref cfg 'action-modality 'u)
            action-spec     (dict-ref cfg 'action-spec #f)
            specs           (c-mod 'input-specs)
            device          (if (is-a? enc Module) (field enc 'device) 'cpu))))

  (method (submodules)
    (let ((ms (list encoder predictor cost)))
      (when (is-a? action-encoder Module) (set! ms (cons action-encoder ms)))
      (when (is-a? constraints Module)    (set! ms (cons constraints ms)))
      (when (is-a? action-decoder Module) (set! ms (cons action-decoder ms)))
      ms))

  ;; ---- Temporal / Spatial Window Metadata ----

  (method (min-window)
    "Minimum temporal sequence length required for input `x` (derived from encoder & predictor)."
    (let ((ew (if (is-a? encoder StateEncoder) (field encoder 'min-window) 1))
          (es (if (is-a? encoder StateEncoder) (field encoder 'temporal-stride) 1))
          (pb (if (is-a? predictor StatePredictor) (field predictor 'min-context) 1)))
      (max ew (* es pb))))

  (method (max-window)
    "Maximum temporal sequence length accepted for input `x` (`#f` = unbounded)."
    (let ((ew (if (is-a? encoder StateEncoder) (field encoder 'max-window) #f))
          (es (if (is-a? encoder StateEncoder) (field encoder 'temporal-stride) 1))
          (pm (if (is-a? predictor StatePredictor) (field predictor 'max-context) #f)))
      (let ((pm-in (if pm (* es pm) #f)))
        (cond ((and ew pm-in) (min ew pm-in))
              (ew ew)
              (else pm-in)))))

  ;; ---- Forward Building Blocks ----

  (method (encode x)
    "Encode input `State` `x` -> latent `State` `s`."
    (encoder (ensure-state x)))

  (method (encode-action a)
    "Encode raw action `State` `a` -> `u` (identity if `action-encoder` is `#f`)."
    (cond
      ((not a) #f)
      (action-encoder (action-encoder (ensure-state a action-modality)))
      (else (ensure-state a action-modality))))

  (method (predict s . rest)
    "Predict output `State` `sp` from latent `State` `s` and optional encoded action `u`."
    (let ((u (if (and (pair? rest) (car rest)) (car rest) #f)))
      (if u (predictor s u) (predictor s))))

  (method (decode-action u)
    "Decode optimal latent action `u*` -> raw action `a*` (identity if `action-decoder` is `#f`)."
    (cond
      ((not u) #f)
      (action-decoder (action-decoder (ensure-state u action-modality)))
      (else (ensure-state u action-modality))))

  ;; ---- EBM Energy Contract ----

  (method (energy x goal . rest)
    "Evaluate scalar energy `[B]` = `cost(predictor(encoder(x), u), goal)` (implements `EBM`)."
    (let* ((u  (if (and (pair? rest) (car rest)) (ensure-state (car rest) action-modality) #f))
           (s  (self 'encode x))
           (sp (self 'predict s u)))
      (cost sp (ensure-state goal))))

  (method (%effective-action-spec cands umin umax)
    ;; Combine `action-spec`, `cost`'s predicted-state spec, and call-site overrides into one spec
    (let* ((c-spec (cost 'input-spec 0))
           (a-type (if action-spec
                       (dict-ref action-spec 'type 'continuous)
                       (if c-spec (dict-ref c-spec 'type 'continuous) 'continuous)))
           (c-grad (if c-spec (dict-ref c-spec 'grad? #t) #t))
           (a-grad (if action-spec (and c-grad (dict-ref action-spec 'grad? #t)) c-grad))
           (b0     (and action-spec (dict-ref action-spec 'bounds #f)))
           (lo     (or umin (and b0 (car b0))))
           (hi     (or umax (and b0 (cadr b0))))
           (bnds   (if (or lo hi) (list lo hi) #f)))
      (make-input-spec 'action a-type a-grad 'bounds bnds 'candidates cands)))

  (method (%build-action-template s u-init u-shape dev)
    (cond
      ((is-a? u-init State) u-init)
      ((tensor? u-init) (State action-modality u-init 'period (field s 'period)))
      (u-shape
       (let ((B (field s 'batch-size)))
         (State action-modality (tensor-zeros (cons B u-shape) 'device dev)
                'period (field s 'period))))
      (else
       (let* ((B  (field s 'batch-size))
              (T  (field s 'seq-len))
              (ad (if (and (is-a? predictor StatePredictor) (has-field? predictor 'action-dim))
                      (field predictor 'action-dim)
                      1)))
         (State action-modality (tensor-zeros (list B T (max 1 ad) 1 1) 'device dev)
                'period (field s 'period))))))

  ;; ---- Polymorphic Inference Entry Point (Delegates Directly to `EBM` + `Inferencer`!) ----

  (method (infer x goal . opts)
    "Search for optimal action `u*` (and decoded `a*`) minimizing `cost(sp, goal)`
subject to optional safety `constraints(sp, u)`.

Pass any `Inferencer` object via `'inferencer <Inferencer>` (e.g. `(LBFGSInfer 'steps 20)`,
`(AdamInfer 'steps 40 'lr 0.08)`, `(CGInfer 'steps 25)`, `(CEMInfer 'pop-size 64)`,
`(NevergradInfer 'solver 'CMA 'budget 120)`, `(DiscreteInfer cands)`, or a `ConstrainedInfer`
wrapping any inner `Inferencer`). When omitted, automatically picks a compatible `Inferencer`
from `(cost 'input-specs)` and `action-spec`!

Options:
  'inferencer  : `Inferencer` instance (overrides attached field `inferencer`)
  'u-init      : initial action `State` or `Tensor`
  'u-shape     : action shape without batch dim (e.g. `(T A)` or `(1 A 1 1)`)
  'u-min / 'u-max : box bounds on action `u`
  'candidates  : list/Tensor of discrete candidate action `State`s or `Tensor`s
  'outer-steps / 'rho / 'rho-mult / 'tol : Augmented Lagrangian options when `constraints` is set
  (plus any extra keyword options forwarded directly to the `Inferencer`!)

Returns `#dict` with `'u` (`State`), `'action` (decoded `a*` `State`), `'predicted` (`sp*`),
`'energy` (`[B]`), `'inferencer`, and (when constrained) `'feasible?` & `'violation`."
    (let* ((cfg    (%nn-parse-opts opts '((inferencer . #f)
                                          (u-init     . #f)
                                          (u-shape    . #f)
                                          (u-min      . #f)
                                          (u-max      . #f)
                                          (candidates . #f))))
           (x-st   (ensure-state x))
           (g-st   (ensure-state goal))
           (dev    (x-st 'device))
           (s-ctx  (no-grad ((self 'encode x-st) 'detach)))
           (g-det  (no-grad (g-st 'detach)))
           (inf    (or (dict-ref cfg 'inferencer #f) inferencer))
           (cands  (or (dict-ref cfg 'candidates #f)
                       (and (is-a? inf DiscreteInfer) (field inf 'candidates))
                       (and action-spec (dict-ref action-spec 'candidates #f))
                       (let ((sp0 (cost 'input-spec 0)))
                         (and sp0 (dict-ref sp0 'candidates #f)))))
           (aspec  (self '%effective-action-spec cands (dict-ref cfg 'u-min #f) (dict-ref cfg 'u-max #f)))
           (is-disc? (or (is-a? inf DiscreteInfer)
                         (and (not inf) (or cands (eq? (dict-ref aspec 'type 'continuous) 'discrete))))))
      (if is-disc?
          ;; Discrete search over candidate action `State`s / `Tensor`s (with constraint feasibility!)
          (let* ((clist  (if (list? cands) cands
                             (let lp ((i 0) (acc '()))
                               (if (>= i (cands 'size 0)) (reverse acc)
                                   (lp (+ i 1) (cons (cands 'select 0 i) acc))))))
                 (runner (or (and (is-a? inf DiscreteInfer) inf) (DiscreteInfer self clist)))
                 (best-u #f) (best-sp #f) (best-e #f) (best-sc 1e30) (best-feas? #t) (best-vio 0.0))
            (no-grad
              (for-each
                (lambda (cand)
                  (let* ((u-st (ensure-state cand action-modality))
                         (sp   (self 'predict s-ctx u-st))
                         (ev   (cost sp g-det))
                         (cd   (if constraints (constraints 'evaluate sp u-st) #f))
                         (vio  (if cd (dict-ref cd 'max-violation 0.0) 0.0))
                         (feas (if cd (dict-ref cd 'feasible? #t) #t))
                         (sc   (+ ((ev 'mean) 'item) (if feas 0.0 (+ 1e6 (* 1e3 vio))))))
                    (when (< sc best-sc)
                      (set! best-sc sc) (set! best-u u-st) (set! best-sp sp)
                      (set! best-e ev) (set! best-feas? feas) (set! best-vio vio))))
                clist))
            (let ((res (make-dict)))
              (dict-set! res 'u          best-u)
              (dict-set! res 'action     (no-grad (self 'decode-action best-u)))
              (dict-set! res 'predicted  best-sp)
              (dict-set! res 'energy     best-e)
              (dict-set! res 'inferencer runner)
              (dict-set! res 'feasible?  best-feas?)
              (dict-set! res 'violation  best-vio)
              res))
          ;; Continuous (and optionally constrained) optimization — delegated directly to `EBM`!
          (let* ((u-tmpl  (self '%build-action-template s-ctx
                                (dict-ref cfg 'u-init #f)
                                (dict-ref cfg 'u-shape #f)
                                dev))
                 (u0-vec  ((u-tmpl 'flatten-vector) 'detach))
                 (u-dim   (u0-vec 'size 1))
                 (B0      (field s-ctx 'batch-size))
                 (eval-sp (lambda (u-flat)
                            (let* ((Bu  (u-flat 'size 0))
                                   (s-b (if (= Bu B0) s-ctx (s-ctx 'repeat-batch (// Bu B0))))
                                   (u-s (state-from-flat u-tmpl u-flat)))
                              (list (self 'predict s-b u-s) u-s))))
                 ;; Wrap state+action Constraints so EBM's ConstrainedInfer evaluates on (sp, u)!
                 (con-wrap
                   (if constraints
                       (FunctionalConstraint
                         (lambda (u-flat _unused)
                           (let ((res (eval-sp u-flat)))
                             (constraints 'evaluate (car res) (cadr res))))
                         'input-specs (list (make-input-spec 'action 'continuous (constraints 'differentiable?))
                                            (make-input-spec 'unused 'continuous #t)))
                       #f))
                 (obj-ebm
                   (FunctionalEBM
                     (lambda (u-flat)
                       (let* ((Bu  (u-flat 'size 0))
                              (g-b (if (= Bu B0) g-det (g-det 'repeat-batch (// Bu B0))))
                              (res (eval-sp u-flat)))
                         (cost (car res) g-b)))
                     'input-specs (list aspec)
                     'constraints con-wrap))
                 (bnds      (dict-ref aspec 'bounds #f))
                 (fwd-opts  (append (%ebm-strip-opts opts '(inferencer u-init u-shape u-min u-max candidates))
                                    (if inf  (list 'inferencer inf) '())
                                    (if (and bnds (car bnds))  (list 'y-min (car bnds))  '())
                                    (if (and bnds (cadr bnds)) (list 'y-max (cadr bnds)) '())))
                 (info      (apply send obj-ebm 'infer-multi-info '()
                                   'y-init u0-vec 'y-shape (list u-dim) fwd-opts))
                 (u-opt     (state-from-flat u-tmpl (dict-ref info 'y)))
                 (sp-opt    (no-grad (self 'predict s-ctx u-opt)))
                 (a-opt     (no-grad (self 'decode-action u-opt)))
                 (res       (make-dict)))
            (dict-set! res 'u          u-opt)
            (dict-set! res 'action     a-opt)
            (dict-set! res 'predicted  sp-opt)
            (dict-set! res 'energy     (dict-ref info 'energy))
            (dict-set! res 'inferencer (dict-ref info 'inferencer))
            (when constraints
              (dict-set! res 'feasible? (dict-ref info 'feasible? #f))
              (dict-set! res 'violation (dict-ref info 'violation 0.0)))
            res)))))

;; ==================== 2. `RolloutJEPA` (< JEPAbase) — Multistep Auto-Regressive Inference ====================

(define-class RolloutJEPA (JEPAbase)
  "Multistep auto-regressive JEPA inference class (subclass of `JEPAbase`).
Assumes the predictor's output `State` lives in the same representation space as its input `State` `s`,
allowing the predictor to be applied auto-regressively for `horizon` steps.
Both `cost` and `constraints` are applied to the ENTIRE predicted state trajectory `sp_{1..H}`!

Usage:
  (define rjepa (RolloutJEPA encoder causal-predictor (MSECost 'time-weights 'final)
                  'constraints guardrails
                  'inferencer  (AdamInfer 'steps 45 'lr 0.08)))
  (define plan  (rjepa 'infer x-ctx goal 6 'u-min -1.0 'u-max 1.0))"

  (constructor (enc pred cst . opts)
    (apply super 'init enc pred cst opts))

  (method (rollout s-context horizon . opts)
    "Auto-regressively roll out `horizon` future latent States from `s-context` (`State` [B, T_ctx, ...]).
Options:
  'u      : optional action sequence `State` or `Tensor` of length `horizon` or `T_ctx + horizon - 1`
  'latent : optional exogenous latent `State` or `Tensor` (merged into conditioning under `'z`)
Returns a `State` of sequence length `horizon` containing the full predicted trajectory."
    (let* ((cfg    (%nn-parse-opts opts '((u . #f) (latent . #f))))
           (u0     (dict-ref cfg 'u #f))
           (z0     (dict-ref cfg 'latent #f))
           (u-only (if u0 (ensure-state u0 action-modality) #f))
           (z-only (if z0 (ensure-state z0 'z) #f))
           (u-st   (cond
                     ((and u-only z-only)
                      (let ((comb (u-only 'clone)))
                        (comb 'set! 'z (z-only 'get (if (z-only 'has? 'z) 'z (car (z-only 'modalities)))))
                        comb))
                     (u-only u-only)
                     (z-only z-only)
                     (else #f)))
           (t-ctx  (field s-context 'seq-len))
           (mctx   (if (is-a? predictor StatePredictor) (field predictor 'max-context) #f))
           (full-u
             (if (and u-st (= (field u-st 'seq-len) horizon) (> t-ctx 1))
                 (let ((pad (u-st 'map-tensors
                              (lambda (_ t)
                                (let ((sh (t 'shape)))
                                  (tensor-zeros (list (car sh) (- t-ctx 1) (caddr sh) (cadddr sh) (list-ref sh 4))
                                                'device (t 'device) 'dtype (t 'dtype)))))))
                   (pad 'cat-time u-st))
                 u-st)))
      (let loop ((h 0) (seq s-context) (preds '()))
        (if (>= h horizon)
            (state-cat-time (reverse preds))
            (let* ((cur-len (field seq 'seq-len))
                   (start   (if mctx (max 0 (- cur-len mctx)) 0))
                   (s-win   (if (> start 0) (seq 'slice-time start cur-len) seq))
                   (w-len   (field s-win 'seq-len))
                   (u-win   (if full-u
                                (let* ((u-len (field full-u 'seq-len))
                                       (u-end (min u-len cur-len)))
                                  (full-u 'slice-time (max 0 (- u-end w-len)) u-end))
                                #f))
                   (p-all   (self 'predict s-win u-win))
                   (next-s  (p-all 'last-step)))
              (loop (+ h 1) (seq 'cat-time next-s) (cons next-s preds)))))))

  (method (energy x-ctx goal u-seq)
    "Evaluate trajectory energy `[B]` by rolling out `horizon = seq-len(u-seq)` steps and applying `cost`
to the ENTIRE predicted state trajectory `sp_{1..H}`."
    (let* ((u-st (ensure-state u-seq action-modality))
           (H    (field u-st 'seq-len))
           (s    (self 'encode x-ctx))
           (traj (self 'rollout s H 'u u-st)))
      (cost traj (ensure-state goal))))

  (method (infer x-ctx goal horizon . opts)
    "Search for an optimal `horizon`-step action sequence `u*` (and decoded `a*`) minimizing
`cost(sp_{1..H}, goal)` subject to `constraints(sp_{1..H}, u_{0..H-1})` across the ENTIRE trajectory!
Accepts any polymorphic `Inferencer` via `'inferencer <Inferencer>` (or attached field `inferencer`),
and optional `'latent z-seq` for exogenous-conditioned rollouts."
    (let* ((cfg    (%nn-parse-opts opts '((u-shape . #f) (action-dim . #f) (latent . #f))))
           (ad     (or (dict-ref cfg 'action-dim #f)
                       (and (is-a? predictor StatePredictor) (has-field? predictor 'action-dim)
                            (max 1 (field predictor 'action-dim)))
                       1))
           (u-sh   (or (dict-ref cfg 'u-shape #f) (list horizon ad 1 1)))
           (lat    (dict-ref cfg 'latent #f))
           (runner (RolloutTrajectoryProxy self horizon lat))
           (tmp    (JEPAbase encoder runner cost
                             'action-encoder  action-encoder
                             'constraints     constraints
                             'inferencer      inferencer
                             'action-decoder  action-decoder
                             'action-modality action-modality
                             'action-spec     action-spec))
           (fwd-opts (%ebm-strip-opts opts '(latent))))
      (apply send tmp 'infer x-ctx goal 'u-shape u-sh fwd-opts))))

(define-class RolloutTrajectoryProxy (StatePredictor)
  "Internal helper wrapping `(rollout-jepa 'rollout s horizon 'u u ['latent z])` as a `StatePredictor`
so `RolloutJEPA.infer` reuses 100% of `JEPAbase.infer` polymorphically."
  (fields parent horizon latent)
  (constructor (p h . rest)
    (setq parent p horizon h latent (if (pair? rest) (car rest) #f)))
  (method (forward s . rest)
    (let* ((u  (if (pair? rest) (car rest) #f))
           (z0 (if latent (ensure-state latent 'z) #f))
           (z  (if (and z0 (not (= (field z0 'batch-size) (field s 'batch-size))))
                   (z0 'repeat-batch (// (field s 'batch-size) (field z0 'batch-size)))
                   z0)))
      (parent 'rollout s horizon 'u u 'latent z))))
