;; ============================================================================
;; packages/jepa/ego_exo.scm — Ego/Exo Factorized World-Model Predictor
;; ============================================================================
;;
;; Implements Agent-Environment (Ego/Exo) Factorization for JEPA World Models
;; (cf. Goswami, Krishnamurthy, Rabbat, Khorrami & LeCun, EgoExoWM):
;;
;; The world state `s` is divided into two components:
;;   - `ego` : the agent state  (`s_ego`, modality `'ego` by default)
;;   - `exo` : the environment state (`s_exo`, modality `'exo` by default)
;;   (also supports `'state-layout 'split` to slice a single combined modality `'s`!)
;;
;; `EgoExoStatePredictor` (< `StatePredictor`) factorizes dynamics into three modules:
;;   1. `ego-model`         : `(s_ego, u)       -> s_ego_free`
;;        Predicts the next agent state in the ABSENCE of environment interaction.
;;        Can be an analytical kinematics model (`AnalyticalEgoModel`, 0 params,
;;        enabling zero-shot test-time adaptation to actuator gain/frequency shifts),
;;        a neural `StatePredictor`, or any differentiable Scheme procedure.
;;   2. `exo-model`         : `(s_exo, [z])     -> s_exo_free`
;;        Predicts the next environment state in the ABSENCE of agent interaction,
;;        optionally conditioned on an exogenous latent variable `z` (`ExoStatePredictor`,
;;        identity persistence, custom `StatePredictor`, or procedure).
;;   3. `interaction-model` : `(s_ego_free, s_exo_free) -> (s_ego_next, s_exo_next)`
;;        Corrects the free-space ego & exo predictions to account for agent-environment
;;        interactions (contact, pushing, collision, grasping) via gated residual
;;        correction (`EgoExoInteractionModel`, `'mlp` or `'cross-attention`, or custom).
;;
;; Integrates seamlessly with `State`, `MultiModalStateEncoder`, `JEPAbase`,
;; `RolloutJEPA`, `CTPJEPA`, `HierarchicalJEPA`, `Constraints`, and all `EBM` inferencers!

;; ==================== 0. Internal Alignment & Parameter Utilities ====================

(define (%ego-exo-align-time t5 target-T)
  "Align 5D tensor `[B, T_in, C, H, W]` along time dim 1 to length `target-T`."
  (let ((Tin (t5 'size 1)))
    (cond
      ((= Tin target-T) t5)
      ((= Tin 1)
       (t5 'expand (list (t5 'size 0) target-T (t5 'size 2) (t5 'size 3) (t5 'size 4))))
      ((> Tin target-T)
       (t5 'slice 1 0 target-T))
      (else
       (error (format "EgoExoStatePredictor: conditioning seq length ~a < state seq length ~a"
                      Tin target-T))))))

(define (%ego-exo-module-param-count m)
  "Count total scalar parameters inside a `Module` (0 for non-Modules / analytical functions)."
  (if (is-a? m Module)
      (let ((acc 0))
        (for-each (lambda (p) (set! acc (+ acc (p 'numel)))) (m 'parameters))
        acc)
      0))

(define (%ego-exo-build-seq-core sdim cond-dim backbone cfg dev)
  "Build a strictly causal sequence core (`%CausalBackbone` or `Sequential`) for ego or exo dynamics."
  (let ((hd  (dict-ref cfg 'hidden-dim 48))
        (nl  (dict-ref cfg 'n-layers 2))
        (tl  (dict-ref cfg 'n-layer 2))
        (nh  (dict-ref cfg 'n-head 4))
        (gi  (dict-ref cfg 'gate-init 0.1))
        (ml  (dict-ref cfg 'max-len 256))
        (sb  (dict-ref cfg 'sub-backbone 'mlp))
        (ad  (dict-ref cfg 'as-action-dim 0))
        (ld  (dict-ref cfg 'as-latent-dim 0)))
    (cond
      ((eq? backbone 'gated-residual)
       (%GatedResidualCore sdim
                           'backbone sb 'gate-init gi 'hidden-dim hd
                           'n-layers nl 'n-layer tl 'n-head nh
                           'action-dim ad 'latent-dim ld 'max-len ml 'device dev))
      ((eq? backbone 'transformer)
       (%CausalTransformerCore sdim
                               'pred-dim hd 'n-layer tl 'n-head nh
                               'max-len ml 'action-dim ad 'latent-dim ld
                               'residual? (dict-ref cfg 'residual? #t) 'device dev))
      ((eq? backbone 'gru)
       (%CausalGRUCore sdim
                       'hidden-dim hd 'action-dim ad 'latent-dim ld
                       'residual? (dict-ref cfg 'residual? #t) 'device dev))
      ((eq? backbone 'conv)
       (%CausalConvCore sdim
                        'hidden-dim hd 'action-dim ad 'latent-dim ld
                        'residual? (dict-ref cfg 'residual? #t) 'device dev))
      (else ;; 'mlp
       (let ((layers '())
             (prev (+ sdim cond-dim)))
         (for* (i 0 nl)
           (set! layers (append layers (list (Linear prev hd 'device dev) (GELU))))
           (set! prev hd))
         (set! layers (append layers (list (Linear prev sdim 'device dev))))
         (apply Sequential layers))))))

;; ==================== 1. Analytical Ego Model (< StatePredictor) ====================

(define-class AnalyticalEgoModel (StatePredictor)
  "Zero-parameter (or configurable-gain) analytical free-space Ego dynamics predictor:
  `(s_ego, u) -> s_ego_free`.

Supports:
  - `'mode 'integrator` (default): `s_{t+1} = s_t + (gain * dt) * u_t`
      (if `action-dim < ego-dim`, applies to first `action-dim` channels; supports matrix gain!)
  - `'mode 'double-integrator`: for `s_ego = [pos, vel]` (dim `2*d`):
      `v_{t+1} = (1 - damping * dt) * v_t + (gain * dt) * u_t`
      `p_{t+1} = p_t + dt * v_{t+1}`
  - `'mode 'custom` with `'step-fn (lambda (s3 u3 dt) -> s3-next)`

Supports zero-shot test-time adaptation via `(ego 'set-gain! new-gain)` and `(ego 'set-dt! new-dt)`!

Usage:
  (AnalyticalEgoModel 2 'action-dim 2 'mode 'integrator 'gain 0.25 'dt 1.0)"
  (fields ego-dim action-dim mode gain dt damping use-state-period? step-fn)

  (constructor (edim . opts)
    (let* ((cfg (%nn-parse-opts opts '((action-dim        . #f)
                                       (mode              . integrator)
                                       (gain              . 1.0)
                                       (dt                . 1.0)
                                       (damping           . 0.0)
                                       (use-state-period? . #f)
                                       (step-fn           . #f)
                                       (state-modality    . ego)
                                       (action-modality   . u)
                                       (out-modality      . ego)
                                       (device            . cpu))))
           (md  (dict-ref cfg 'mode 'integrator))
           (ad  (or (dict-ref cfg 'action-dim #f)
                    (if (eq? md 'double-integrator) (// edim 2) edim))))
      (setq ego-dim           edim
            action-dim        ad
            mode              md
            gain              (dict-ref cfg 'gain 1.0)
            dt                (exact->inexact (dict-ref cfg 'dt 1.0))
            damping           (exact->inexact (dict-ref cfg 'damping 0.0))
            use-state-period? (dict-ref cfg 'use-state-period? #f)
            step-fn           (dict-ref cfg 'step-fn #f)
            min-context       1
            max-context       #f
            strictly-causal?  #t
            state-modality    (dict-ref cfg 'state-modality 'ego)
            action-modality   (dict-ref cfg 'action-modality 'u)
            out-modality      (dict-ref cfg 'out-modality 'ego)
            device            (dict-ref cfg 'device 'cpu))))

  (method (set-gain! g)
    "Update actuator gain in-place (enables zero-shot test-time adaptation without retraining!)."
    (setq gain g)
    self)

  (method (set-dt! new-dt)
    "Update integration timestep `dt` in-place (enables zero-shot control-frequency adaptation!)."
    (setq dt (exact->inexact new-dt))
    self)

  (method (forward s . rest)
    (let* ((u-raw (if (and (pair? rest) (car rest)) (ensure-state (car rest) action-modality) #f))
           (s-st  (ensure-state s state-modality))
           (info  (%state-extract-seq s-st state-modality))
           (s3    (car info)) ;; [B, T, D_ego]
           (chw   (cadr info))
           (B     (s3 'size 0))
           (T     (s3 'size 1))
           (D     (s3 'size 2))
           (eff-dt (if use-state-period? (field s-st 'period) dt))
           (u3    (if u-raw
                      (let ((u5 (%ego-exo-align-time (u-raw 'get action-modality) T)))
                        (u5 'reshape (list B T -1)))
                      (tensor-zeros (list B T (max 1 action-dim))
                                    'device (s3 'device) 'dtype (s3 'dtype))))
           (next3
             (cond
               (step-fn
                (step-fn s3 u3 eff-dt))
               ((eq? mode 'double-integrator)
                (let* ((d   (// D 2))
                       (pos (s3 'slice 2 0 d))
                       (vel (s3 'slice 2 d (* 2 d)))
                       (du  (if (tensor? gain)
                                ((u3 'matmul gain) 'mul eff-dt)
                                (u3 'mul (* (exact->inexact gain) eff-dt))))
                       (vn  ((vel 'mul (- 1.0 (* damping eff-dt))) 'add du))
                       (pn  (pos 'add (vn 'mul eff-dt))))
                  (tensor-cat (list pn vn) 2)))
               (else ;; 'integrator
                (let* ((du (if (tensor? gain)
                               ((u3 'matmul gain) 'mul eff-dt)
                               (u3 'mul (* (exact->inexact gain) eff-dt))))
                       (du-d (du 'size 2)))
                  (if (= du-d D)
                      (s3 'add du)
                      (let ((pad (tensor-zeros (list B T (- D du-d))
                                               'device (s3 'device) 'dtype (s3 'dtype))))
                        (s3 'add (tensor-cat (list du pad) 2)))))))))
      (State out-modality
             (next3 'reshape (list B T (car chw) (cadr chw) (caddr chw)))
             'period (field s-st 'period)))))

;; ==================== 2. Free-Space Exo Model (< StatePredictor) ====================

(define-class ExoStatePredictor (StatePredictor)
  "Environment (Exo) free-space dynamics predictor: `(s_exo, [z]) -> s_exo_free`.
Predicts the next environment state in the ABSENCE of interaction with the agent,
optionally conditioned on an exogenous latent variable `z` (for unobserved environment
forces, stochastic drift, or multi-modal environment futures).

Supports `'backbone`:
  - `'identity`       : zero-parameter persistence `s_exo_free = s_exo`
  - `'gated-residual` : Slow-SVReg LayerScale gated residual (`'sub-backbone 'mlp | 'transformer | 'gru | 'conv`)
  - `'mlp`            : MLP predictor (optional `'residual? #t`)
  - `'transformer`    : strictly causal Transformer (`%CausalTransformerCore`)
  - `'gru`            : strictly causal GRU (`%CausalGRUCore`)
  - `'conv`           : strictly causal dilated 1D ConvNet (`%CausalConvCore`)

Usage:
  (ExoStatePredictor 8 'latent-dim 2 'backbone 'gated-residual 'hidden-dim 48)"
  (fields exo-dim latent-dim backbone residual? core latent-modality)

  (constructor (xdim . opts)
    (let* ((cfg (%nn-parse-opts opts '((latent-dim      . 0)
                                       (backbone        . gated-residual)
                                       (sub-backbone    . mlp)
                                       (hidden-dim      . 48)
                                       (n-layers        . 2)
                                       (n-layer         . 2)
                                       (n-head          . 4)
                                       (gate-init       . 0.1)
                                       (residual?       . #t)
                                       (min-context     . 1)
                                       (max-len         . 256)
                                       (state-modality  . exo)
                                       (latent-modality . z)
                                       (out-modality    . exo)
                                       (device          . cpu))))
           (ld  (dict-ref cfg 'latent-dim 0))
           (bk  (dict-ref cfg 'backbone 'gated-residual))
           (dev (dict-ref cfg 'device 'cpu))
           (ccfg (make-dict)))
      (dict-set! ccfg 'hidden-dim    (dict-ref cfg 'hidden-dim 48))
      (dict-set! ccfg 'n-layers      (dict-ref cfg 'n-layers 2))
      (dict-set! ccfg 'n-layer       (dict-ref cfg 'n-layer 2))
      (dict-set! ccfg 'n-head        (dict-ref cfg 'n-head 4))
      (dict-set! ccfg 'gate-init     (dict-ref cfg 'gate-init 0.1))
      (dict-set! ccfg 'max-len       (dict-ref cfg 'max-len 256))
      (dict-set! ccfg 'sub-backbone  (dict-ref cfg 'sub-backbone 'mlp))
      (dict-set! ccfg 'residual?     (dict-ref cfg 'residual? #t))
      (dict-set! ccfg 'as-action-dim 0)
      (dict-set! ccfg 'as-latent-dim ld)
      (setq exo-dim          xdim
            latent-dim       ld
            backbone         bk
            residual?        (dict-ref cfg 'residual? #t)
            min-context      (max 1 (dict-ref cfg 'min-context 1))
            max-context      (if (or (eq? bk 'transformer)
                                     (and (eq? bk 'gated-residual)
                                          (eq? (dict-ref cfg 'sub-backbone 'mlp) 'transformer)))
                                 (dict-ref cfg 'max-len 256)
                                 #f)
            strictly-causal? #t
            state-modality   (dict-ref cfg 'state-modality 'exo)
            action-modality  (dict-ref cfg 'latent-modality 'z)
            latent-modality  (dict-ref cfg 'latent-modality 'z)
            out-modality     (dict-ref cfg 'out-modality 'exo)
            device           dev
            core             (if (eq? bk 'identity)
                                 #f
                                 (%ego-exo-build-seq-core xdim ld bk ccfg dev)))))

  (method (submodules) (if core (list core) '()))

  (method (forward s . rest)
    (let* ((z-raw (if (and (pair? rest) (car rest)) (ensure-state (car rest) latent-modality) #f))
           (s-st  (ensure-state s state-modality))
           (per   (field s-st 'period)))
      (if (eq? backbone 'identity)
          (State out-modality (s-st 'get state-modality) 'period per)
          (let* ((info (%state-extract-seq s-st state-modality))
                 (s3   (car info))
                 (chw  (cadr info))
                 (B    (s3 'size 0))
                 (T    (s3 'size 1))
                 (z3   (cond
                         ((<= latent-dim 0) #f)
                         ((and z-raw (z-raw 'has? latent-modality))
                          (let ((z5 (%ego-exo-align-time (z-raw 'get latent-modality) T)))
                            (z5 'reshape (list B T -1))))
                         (else
                          ;; Default zero exogenous latent when `z` is omitted
                          (tensor-zeros (list B T latent-dim)
                                        'device (s3 'device) 'dtype (s3 'dtype)))))
                 (y3   (cond
                         ((is-a? core %CausalBackbone)
                          (core s3 #f z3))
                         (else ;; MLP core
                          (let* ((xin (if z3 (tensor-cat (list s3 z3) 2) s3))
                                 (raw (core xin)))
                            (if residual? (s3 'add raw) raw))))))
            (State out-modality
                   (y3 'reshape (list B T (car chw) (cadr chw) (caddr chw)))
                   'period per))))))

;; ==================== 3. Agent–Environment Interaction Model (< Module) ====================

(define-class EgoExoInteractionModel (Module)
  "Agent-Environment Interaction Model correcting free-space predictions:
  `(s_ego_free, s_exo_free) -> (s_ego_next, s_exo_next)`

Computes gated residual interaction corrections:
  `s_ego_next = s_ego_free + c_ego * delta_ego(s_ego_free, s_exo_free)`  (when `correct-ego?`)
  `s_exo_next = s_exo_free + c_exo * delta_exo(s_ego_free, s_exo_free)`  (when `correct-exo?`)

When agent and environment do not interact, the gated residual correction stays near zero,
preserving exact free-space ego/exo predictions.

Supports two architectures via `'arch`:
  - `'mlp` (default)       : Joint interaction MLP over `[s_ego_free, s_exo_free]`
  - `'cross-attention`     : Bidirectional scaled dot-product cross-attention between
                             ego tokens `[B*T, N_ego, C_ego]` and exo tokens `[B*T, N_exo, C_exo]`
                             (supports spatial 5D exo feature maps `[B, T, C_exo, H, W]`!)

Usage:
  (EgoExoInteractionModel ego-dim exo-dim ['arch 'mlp] ['hidden-dim 64] ['n-layers 2]
                          ['gate-init 0.1] ['correct-ego? #t] ['correct-exo? #t])"
  (fields ego-dim exo-dim arch relative-mode hidden-dim residual? correct-ego? correct-exo?
          gate-ego gate-exo
          ;; MLP fields
          trunk ego-head exo-head
          ;; Cross-attention fields
          ego-in exo-in ego-q exo-k exo-v exo-q ego-k ego-v
          ego-ffn exo-ffn ego-out exo-out)

  (constructor (edim xdim . opts)
    (let* ((cfg (%nn-parse-opts opts '((arch          . mlp)
                                       (relative-mode . concat)
                                       (hidden-dim    . 64)
                                       (n-layers      . 2)
                                       (gate-init     . 0.1)
                                       (residual?     . #t)
                                       (correct-ego?  . #t)
                                       (correct-exo?  . #t)
                                       (device        . cpu))))
           (ar  (dict-ref cfg 'arch 'mlp))
           (rm0 (dict-ref cfg 'relative-mode 'concat))
           (rm  (if (= edim xdim) rm0 'concat))
           (hd  (dict-ref cfg 'hidden-dim 64))
           (nl  (dict-ref cfg 'n-layers 2))
           (gi  (dict-ref cfg 'gate-init 0.1))
           (rs  (dict-ref cfg 'residual? #t))
           (ce? (dict-ref cfg 'correct-ego? #t))
           (cx? (dict-ref cfg 'correct-exo? #t))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq ego-dim       edim
            exo-dim       xdim
            arch          ar
            relative-mode rm
            hidden-dim    hd
            residual?     rs
            correct-ego?  ce?
            correct-exo?  cx?
            device        dev
            gate-ego      (if (and rs ce?) (%nn-leaf-tensor (tensor-full (list edim) gi) dev) #f)
            gate-exo      (if (and rs cx?) (%nn-leaf-tensor (tensor-full (list xdim) gi) dev) #f)
            trunk #f ego-head #f exo-head #f
            ego-in #f exo-in #f ego-q #f exo-k #f exo-v #f
            exo-q #f ego-k #f ego-v #f ego-ffn #f exo-ffn #f ego-out #f exo-out #f)
      (if (eq? ar 'cross-attention)
          (begin
            (setq ego-in  (Linear edim hd 'device dev)
                  exo-in  (Linear xdim hd 'device dev)
                  ego-q   (Linear hd hd 'device dev)
                  exo-k   (Linear hd hd 'device dev)
                  exo-v   (Linear hd hd 'device dev)
                  exo-q   (Linear hd hd 'device dev)
                  ego-k   (Linear hd hd 'device dev)
                  ego-v   (Linear hd hd 'device dev)
                  ego-ffn (Sequential (Linear (* 2 hd) hd 'device dev) (GELU) (Linear hd hd 'device dev))
                  exo-ffn (Sequential (Linear (* 2 hd) hd 'device dev) (GELU) (Linear hd hd 'device dev))
                  ego-out (if ce? (Linear hd edim 'device dev) #f)
                  exo-out (if cx? (Linear hd xdim 'device dev) #f)))
          ;; Default 'mlp: supports 'concat ([e, x]), 'concat-diff ([e, x, x-e]), or 'relative ([x-e])
          (let* ((in-d (cond ((eq? rm 'relative)    edim)
                             ((eq? rm 'concat-diff) (+ edim xdim edim))
                             (else                  (+ edim xdim))))
                 (layers '())
                 (prev in-d))
            (for* (i 0 nl)
              (set! layers (append layers (list (Linear prev hd 'device dev) (GELU))))
              (set! prev hd))
            (setq trunk    (apply Sequential layers)
                  ego-head (if ce? (Linear prev edim 'device dev) #f)
                  exo-head (if cx? (Linear prev xdim 'device dev) #f))))))

  (method (own-parameters)
    (let ((ps '()))
      (when gate-ego (set! ps (cons gate-ego ps)))
      (when gate-exo (set! ps (cons gate-exo ps)))
      ps))

  (method (move-own-parameters! dev)
    (when gate-ego (setq gate-ego (%nn-leaf-tensor gate-ego dev)))
    (when gate-exo (setq gate-exo (%nn-leaf-tensor gate-exo dev)))
    self)

  (method (submodules)
    (let ((ms '()))
      (for-each
        (lambda (m) (when (is-a? m Module) (set! ms (cons m ms))))
        (list trunk ego-head exo-head
              ego-in exo-in ego-q exo-k exo-v exo-q ego-k ego-v
              ego-ffn exo-ffn ego-out exo-out))
      ms))

  (method (%cross-attn-tokens t-ego5 t-exo5)
    ;; t-ego5: [B, T, C_e, H_e, W_e], t-exo5: [B, T, C_x, H_x, W_x]
    (let* ((B  (t-ego5 'size 0)) (T  (t-ego5 'size 1))
           (Ce (t-ego5 'size 2)) (He (t-ego5 'size 3)) (We (t-ego5 'size 4))
           (Cx (t-exo5 'size 2)) (Hx (t-exo5 'size 3)) (Wx (t-exo5 'size 4))
           (BT (* B T))
           (Ne (* He We))
           (Nx (* Hx Wx))
           (scale (/ 1.0 (sqrt (exact->inexact hidden-dim))))
           ;; Permute to tokens: [B*T, N, C]
           (e-tok ((((t-ego5 'transpose 2 3) 'transpose 3 4) 'contiguous) 'reshape (list BT Ne Ce)))
           (x-tok ((((t-exo5 'transpose 2 3) 'transpose 3 4) 'contiguous) 'reshape (list BT Nx Cx)))
           (he    (ego-in e-tok)) ;; [BT, Ne, hd]
           (hx    (exo-in x-tok)) ;; [BT, Nx, hd]
           ;; Ego attends to Exo
           (att-ex (nn-softmax (((ego-q he) 'matmul ((exo-k hx) 'transpose 1 2)) 'mul scale) 2))
           (ctx-e  (att-ex 'matmul (exo-v hx))) ;; [BT, Ne, hd]
           (he2    (ego-ffn (tensor-cat (list he ctx-e) 2)))
           ;; Exo attends to Ego
           (att-xe (nn-softmax (((exo-q hx) 'matmul ((ego-k he) 'transpose 1 2)) 'mul scale) 2))
           (ctx-x  (att-xe 'matmul (ego-v he))) ;; [BT, Nx, hd]
           (hx2    (exo-ffn (tensor-cat (list hx ctx-x) 2)))
           (de5    (if ego-out
                       (let* ((de  (ego-out he2)) ;; [BT, Ne, Ce]
                              (de-g (if gate-ego (de 'mul gate-ego) de))
                              (de-r (de-g 'reshape (list B T He We Ce))))
                         (((de-r 'transpose 3 4) 'transpose 2 3) 'contiguous))
                       (tensor-zeros (t-ego5 'shape) 'device (t-ego5 'device) 'dtype (t-ego5 'dtype))))
           (dx5    (if exo-out
                       (let* ((dx  (exo-out hx2)) ;; [BT, Nx, Cx]
                              (dx-g (if gate-exo (dx 'mul gate-exo) dx))
                              (dx-r (dx-g 'reshape (list B T Hx Wx Cx))))
                         (((dx-r 'transpose 3 4) 'transpose 2 3) 'contiguous))
                       (tensor-zeros (t-exo5 'shape) 'device (t-exo5 'device) 'dtype (t-exo5 'dtype)))))
      (list de5 dx5)))

  (method (corrections t-ego5 t-exo5)
    "Compute interaction correction tensors `(list delta-ego5 delta-exo5)` in `[B, T, C, H, W]`."
    (if (eq? arch 'cross-attention)
        (self '%cross-attn-tokens t-ego5 t-exo5)
        (let* ((B   (t-ego5 'size 0)) (T   (t-ego5 'size 1))
               (sh-e (t-ego5 'shape)) (sh-x (t-exo5 'shape))
               (e3  (t-ego5 'reshape (list B T -1)))
               (x3  (t-exo5 'reshape (list B T -1)))
               (inp (cond ((eq? relative-mode 'relative)    (x3 'sub e3))
                          ((eq? relative-mode 'concat-diff) (tensor-cat (list e3 x3 (x3 'sub e3)) 2))
                          (else                             (tensor-cat (list e3 x3) 2))))
               (h   (trunk inp))
               (de3 (if ego-head
                        (let ((r (ego-head h)))
                          (if gate-ego (r 'mul gate-ego) r))
                        (tensor-zeros (e3 'shape) 'device (e3 'device) 'dtype (e3 'dtype))))
               (dx3 (if exo-head
                        (let ((r (exo-head h)))
                          (if gate-exo (r 'mul gate-exo) r))
                        (tensor-zeros (x3 'shape) 'device (x3 'device) 'dtype (x3 'dtype)))))
          (list (de3 'reshape sh-e) (dx3 'reshape sh-x)))))

  (method (forward t-ego5 t-exo5)
    "Correct free-space predictions `(t-ego5, t-exo5)` -> `(list t-ego-corr5 t-exo-corr5)`."
    (let* ((ds  (self 'corrections t-ego5 t-exo5))
           (de5 (car ds))
           (dx5 (cadr ds))
           (e-out (if (and correct-ego? residual?)
                      (t-ego5 'add de5)
                      (if correct-ego? de5 t-ego5)))
           (x-out (if (and correct-exo? residual?)
                      (t-exo5 'add dx5)
                      (if correct-exo? dx5 t-exo5))))
      (list e-out x-out))))

;; ==================== 4. Factorized `EgoExoStatePredictor` (< StatePredictor) ====================

(define-class EgoExoStatePredictor (StatePredictor)
  "Ego/Exo Factorized `StatePredictor` implementing Agent-Environment Factorization:
  1. `ego-model`         : `(s_ego, u)             -> s_ego_free`
  2. `exo-model`         : `(s_exo, [z])           -> s_exo_free`
  3. `interaction-model` : `(s_ego_free, s_exo_free) -> (s_ego_next, s_exo_next)`

State Layouts (`'state-layout`):
  - `'modalities` (default): `State` holds separate `'ego` and `'exo` modalities
    (customizable via `'ego-modality` and `'exo-modality`), preserving independent
    dimensionalities and spatial resolutions (e.g., vector ego + spatial map exo).
  - `'split`               : single modality `'s` of channel size `ego-dim + exo-dim`
    is sliced into `[0..ego-dim)` (ego) and `[ego-dim..ego-dim+exo-dim)` (exo)
    and concatenated back on output.

Conditioning `(pred s [u] [z])`:
  - Action `u` can be passed as a `State` (`'u` modality) or `Tensor`.
  - Optional exogenous latent `z` can be passed EITHER as the 3rd argument `(pred s u z)`
    OR inside the conditioning `State` `u` under `'z` (`(State 'u a 'z z)`), allowing
    `CTPJEPA`, `RolloutJEPA`, and `JEPAbase` to pass both `u` and `z` seamlessly!

Usage:
  (define pred
    (EgoExoStatePredictor 2 8 'action-dim 2 'latent-dim 2
      'ego-model (AnalyticalEgoModel 2 'action-dim 2 'gain 0.25)
      'exo-backbone 'gated-residual 'exo-hidden-dim 32
      'interaction-arch 'mlp 'interaction-hidden-dim 48))"
  (fields ego-dim exo-dim action-dim latent-dim
          ego-model exo-model interaction-model
          state-layout ego-modality exo-modality latent-modality
          ego-is-custom-fn? exo-is-custom-fn? inter-is-custom-fn?)

  (constructor (edim xdim . opts)
    (let* ((cfg (%nn-parse-opts opts '((action-dim             . 0)
                                       (latent-dim             . 0)
                                       ;; Component 1: Ego model
                                       (ego-model              . #f)
                                       (ego-backbone           . gated-residual)
                                       (ego-sub-backbone       . mlp)
                                       (ego-hidden-dim         . 48)
                                       (ego-n-layers           . 2)
                                       (ego-n-layer            . 2)
                                       (ego-n-head             . 4)
                                       (ego-gate-init          . 0.1)
                                       (ego-gain               . 1.0)
                                       (ego-dt                 . 1.0)
                                       (ego-damping            . 0.0)
                                       (ego-step-fn            . #f)
                                       ;; Component 2: Exo model
                                       (exo-model              . #f)
                                       (exo-backbone           . gated-residual)
                                       (exo-sub-backbone       . mlp)
                                       (exo-hidden-dim         . 48)
                                       (exo-n-layers           . 2)
                                       (exo-n-layer            . 2)
                                       (exo-n-head             . 4)
                                       (exo-gate-init          . 0.1)
                                       ;; Component 3: Interaction model
                                       (interaction-model         . #f)
                                       (interaction-arch          . mlp)
                                       (interaction-relative-mode . concat)
                                       (interaction-hidden-dim    . 64)
                                       (interaction-n-layers   . 2)
                                       (interaction-gate-init  . 0.1)
                                       (interaction-residual?  . #t)
                                       (correct-ego?           . #t)
                                       (correct-exo?           . #t)
                                       ;; Layout & modalities
                                       (state-layout           . modalities)
                                       (ego-modality           . ego)
                                       (exo-modality           . exo)
                                       (state-modality         . s)
                                       (action-modality        . u)
                                       (latent-modality        . z)
                                       (min-context            . #f)
                                       (max-context            . #f)
                                       (max-len                . 256)
                                       (device                 . cpu))))
           (ad   (dict-ref cfg 'action-dim 0))
           (ld   (dict-ref cfg 'latent-dim 0))
           (lay  (dict-ref cfg 'state-layout 'modalities))
           (em   (dict-ref cfg 'ego-modality 'ego))
           (xm   (dict-ref cfg 'exo-modality 'exo))
           (sm   (dict-ref cfg 'state-modality 's))
           (am   (dict-ref cfg 'action-modality 'u))
           (zm   (dict-ref cfg 'latent-modality 'z))
           (ml   (dict-ref cfg 'max-len 256))
           (dev  (dict-ref cfg 'device 'cpu))
           ;; Build Component 1: Ego Model
           (ego-m
             (let ((custom (dict-ref cfg 'ego-model #f))
                   (ebk    (dict-ref cfg 'ego-backbone 'gated-residual)))
               (cond
                 (custom custom)
                 ((memq ebk '(analytical integrator double-integrator))
                  (AnalyticalEgoModel edim
                                      'action-dim ad
                                      'mode (if (eq? ebk 'double-integrator) 'double-integrator 'integrator)
                                      'gain (dict-ref cfg 'ego-gain 1.0)
                                      'dt (dict-ref cfg 'ego-dt 1.0)
                                      'damping (dict-ref cfg 'ego-damping 0.0)
                                      'step-fn (dict-ref cfg 'ego-step-fn #f)
                                      'state-modality em 'action-modality am 'out-modality em
                                      'device dev))
                 ((eq? ebk 'mlp)
                  (MLPStatePredictor edim edim
                                     'action-dim ad
                                     'hidden-dim (dict-ref cfg 'ego-hidden-dim 48)
                                     'n-layers (dict-ref cfg 'ego-n-layers 2)
                                     'residual? #t
                                     'state-modality em 'action-modality am 'out-modality em
                                     'device dev))
                 ((eq? ebk 'transformer)
                  (CausalTransformerStatePredictor edim
                                                   'pred-dim (dict-ref cfg 'ego-hidden-dim 48)
                                                   'n-layer (dict-ref cfg 'ego-n-layer 2)
                                                   'n-head (dict-ref cfg 'ego-n-head 4)
                                                   'action-dim ad 'max-len ml
                                                   'state-modality em 'action-modality am
                                                   'device dev))
                 ((eq? ebk 'gru)
                  (CausalGRUStatePredictor edim
                                           'hidden-dim (dict-ref cfg 'ego-hidden-dim 48)
                                           'action-dim ad
                                           'state-modality em 'action-modality am
                                           'device dev))
                 ((eq? ebk 'conv)
                  (CausalConvStatePredictor edim
                                            'hidden-dim (dict-ref cfg 'ego-hidden-dim 48)
                                            'action-dim ad
                                            'state-modality em 'action-modality am
                                            'device dev))
                 (else ;; 'gated-residual
                  (GatedResidualStatePredictor edim
                                               'action-dim ad
                                               'backbone (dict-ref cfg 'ego-sub-backbone 'mlp)
                                               'gate-init (dict-ref cfg 'ego-gate-init 0.1)
                                               'hidden-dim (dict-ref cfg 'ego-hidden-dim 48)
                                               'n-layers (dict-ref cfg 'ego-n-layers 2)
                                               'n-layer (dict-ref cfg 'ego-n-layer 2)
                                               'n-head (dict-ref cfg 'ego-n-head 4)
                                               'max-len ml
                                               'state-modality em 'action-modality am
                                               'device dev)))))
           ;; Build Component 2: Exo Model
           (exo-m
             (or (dict-ref cfg 'exo-model #f)
                 (ExoStatePredictor xdim
                                    'latent-dim ld
                                    'backbone (dict-ref cfg 'exo-backbone 'gated-residual)
                                    'sub-backbone (dict-ref cfg 'exo-sub-backbone 'mlp)
                                    'hidden-dim (dict-ref cfg 'exo-hidden-dim 48)
                                    'n-layers (dict-ref cfg 'exo-n-layers 2)
                                    'n-layer (dict-ref cfg 'exo-n-layer 2)
                                    'n-head (dict-ref cfg 'exo-n-head 4)
                                    'gate-init (dict-ref cfg 'exo-gate-init 0.1)
                                    'max-len ml
                                    'state-modality xm 'latent-modality zm 'out-modality xm
                                    'device dev)))
           ;; Build Component 3: Interaction Model
           (int-m
             (or (dict-ref cfg 'interaction-model #f)
                 (EgoExoInteractionModel edim xdim
                                         'arch (dict-ref cfg 'interaction-arch 'mlp)
                                         'relative-mode (dict-ref cfg 'interaction-relative-mode 'concat)
                                         'hidden-dim (dict-ref cfg 'interaction-hidden-dim 64)
                                         'n-layers (dict-ref cfg 'interaction-n-layers 2)
                                         'gate-init (dict-ref cfg 'interaction-gate-init 0.1)
                                         'residual? (dict-ref cfg 'interaction-residual? #t)
                                         'correct-ego? (dict-ref cfg 'correct-ego? #t)
                                         'correct-exo? (dict-ref cfg 'correct-exo? #t)
                                         'device dev)))
           ;; Infer causality & context bounds from sub-predictors
           (e-min (if (is-a? ego-m StatePredictor) (field ego-m 'min-context) 1))
           (x-min (if (is-a? exo-m StatePredictor) (field exo-m 'min-context) 1))
           (e-max (if (is-a? ego-m StatePredictor) (field ego-m 'max-context) #f))
           (x-max (if (is-a? exo-m StatePredictor) (field exo-m 'max-context) #f))
           (inferred-max (cond ((and e-max x-max) (min e-max x-max))
                               (e-max e-max)
                               (else x-max)))
           (e-cau (if (is-a? ego-m StatePredictor) (field ego-m 'strictly-causal?) #t))
           (x-cau (if (is-a? exo-m StatePredictor) (field exo-m 'strictly-causal?) #t)))
      (setq ego-dim            edim
            exo-dim            xdim
            action-dim         ad
            latent-dim         ld
            ego-model          ego-m
            exo-model          exo-m
            interaction-model  int-m
            state-layout       lay
            ego-modality       em
            exo-modality       xm
            state-modality     sm
            action-modality    am
            latent-modality    zm
            out-modality       sm
            min-context        (or (dict-ref cfg 'min-context #f) (max e-min x-min))
            max-context        (or (dict-ref cfg 'max-context #f) inferred-max)
            strictly-causal?   (and e-cau x-cau)
            ego-is-custom-fn?  (and (procedure? ego-m) (not (is-a? ego-m Module)))
            exo-is-custom-fn?  (and (procedure? exo-m) (not (is-a? exo-m Module)))
            inter-is-custom-fn? (and (procedure? int-m) (not (is-a? int-m Module)))
            device             dev)))

  (method (submodules)
    (let ((ms '()))
      (when (is-a? ego-model Module)         (set! ms (cons ego-model ms)))
      (when (is-a? exo-model Module)         (set! ms (cons exo-model ms)))
      (when (is-a? interaction-model Module) (set! ms (cons interaction-model ms)))
      ms))

  (method (param-counts)
    "Return `#dict` breaking down trainable scalar parameter counts by component:
`'ego`, `'exo`, `'interaction`, and `'total`."
    (let* ((pe (%ego-exo-module-param-count ego-model))
           (px (%ego-exo-module-param-count exo-model))
           (pi (%ego-exo-module-param-count interaction-model))
           (d  (make-dict)))
      (dict-set! d 'ego         pe)
      (dict-set! d 'exo         px)
      (dict-set! d 'interaction pi)
      (dict-set! d 'total       (+ pe px pi))
      d))

  (method (%split-state s)
    ;; Returns `(list s-ego-State s-exo-State period)`
    (let* ((st  (ensure-state s (if (eq? state-layout 'split) state-modality ego-modality)))
           (per (field st 'period)))
      (if (eq? state-layout 'split)
          (let* ((t5    (st 'get state-modality))
                 (t-ego (t5 'slice 2 0 ego-dim))
                 (t-exo (t5 'slice 2 ego-dim (+ ego-dim exo-dim))))
            (list (State ego-modality t-ego 'period per)
                  (State exo-modality t-exo 'period per)
                  per))
          (list (State ego-modality (st 'get ego-modality) 'period per)
                (State exo-modality (st 'get exo-modality) 'period per)
                per))))

  (method (%extract-conditioning u-arg z-arg B T per dev dt)
    ;; Extract `(list u-state-or-#f z-state-or-#f)` from `(u-arg, z-arg)`.
    ;; Supports passing `z` either as 3rd arg OR embedded inside State `u-arg` under `latent-modality`!
    (let* ((u-t5
             (cond
               ((not u-arg) #f)
               ((is-a? u-arg State)
                (if (u-arg 'has? action-modality)
                    (%ego-exo-align-time (u-arg 'get action-modality) T)
                    #f))
               ((tensor? u-arg)
                (%ego-exo-align-time (%state-to-5d u-arg) T))
               (else #f)))
           (z-t5
             (cond
               (z-arg
                (let ((zs (ensure-state z-arg latent-modality)))
                  (%ego-exo-align-time (zs 'get latent-modality) T)))
               ((and (is-a? u-arg State) (u-arg 'has? latent-modality))
                (%ego-exo-align-time (u-arg 'get latent-modality) T))
               (else #f)))
           (u-st (cond
                   (u-t5 (State action-modality u-t5 'period per))
                   ((> action-dim 0)
                    (State action-modality
                           (tensor-zeros (list B T action-dim 1 1) 'device dev 'dtype dt)
                           'period per))
                   (else #f)))
           (z-st (cond
                   (z-t5 (State latent-modality z-t5 'period per))
                   ((> latent-dim 0)
                    (State latent-modality
                           (tensor-zeros (list B T latent-dim 1 1) 'device dev 'dtype dt)
                           'period per))
                   (else #f))))
      (list u-st z-st)))

  (method (%run-ego s-ego u-st per)
    (let ((res (if u-st (ego-model s-ego u-st) (ego-model s-ego))))
      (cond
        ((is-a? res State)
         (if (res 'has? ego-modality)
             res
             (State ego-modality (res 'get (car (res 'modalities))) 'period per)))
        ((tensor? res) (State ego-modality res 'period per))
        (else (error "EgoExoStatePredictor: ego-model must return State or Tensor, got" res)))))

  (method (%run-exo s-exo z-st per)
    (let ((res (if z-st (exo-model s-exo z-st) (exo-model s-exo))))
      (cond
        ((is-a? res State)
         (if (res 'has? exo-modality)
             res
             (State exo-modality (res 'get (car (res 'modalities))) 'period per)))
        ((tensor? res) (State exo-modality res 'period per))
        (else (error "EgoExoStatePredictor: exo-model must return State or Tensor, got" res)))))

  (method (%run-interaction s-ego-free s-exo-free per)
    (let* ((te5 (s-ego-free 'get ego-modality))
           (tx5 (s-exo-free 'get exo-modality))
           (res (if (is-a? interaction-model EgoExoInteractionModel)
                    (interaction-model te5 tx5)
                    (interaction-model s-ego-free s-exo-free))))
      (cond
        ((is-a? res State)
         (list (res 'get ego-modality) (res 'get exo-modality)))
        ((and (pair? res) (pair? (cdr res)))
         (let ((e-part (car res)) (x-part (cadr res)))
           (list (if (is-a? e-part State) (e-part 'get ego-modality) (%state-to-5d e-part))
                 (if (is-a? x-part State) (x-part 'get exo-modality) (%state-to-5d x-part)))))
        (else
         (error "EgoExoStatePredictor: interaction-model must return (list ego-corr exo-corr) or State, got" res)))))

  (method (predict-decomposed s . rest)
    "Run all three Ego/Exo components and return a diagnostic `#dict`:
  - `'ego-free`  : free-space predicted agent `State` (without environment interaction)
  - `'exo-free`  : free-space predicted environment `State` (without agent interaction)
  - `'ego-delta` : interaction correction tensor `[B, T, C_ego, H, W]` applied to ego
  - `'exo-delta` : interaction correction tensor `[B, T, C_exo, H, W]` applied to exo
  - `'predicted` : final interaction-corrected `State` (matches `(predictor s u z)`)"
    (let* ((u-arg (if (>= (length rest) 1) (car rest) #f))
           (z-arg (if (>= (length rest) 2) (cadr rest) #f))
           (parts (self '%split-state s))
           (s-ego (car parts))
           (s-exo (cadr parts))
           (per   (caddr parts))
           (te-in (s-ego 'get ego-modality))
           (B     (te-in 'size 0))
           (T     (te-in 'size 1))
           (dev   (te-in 'device))
           (dt    (te-in 'dtype))
           (conds (self '%extract-conditioning u-arg z-arg B T per dev dt))
           (u-st  (car conds))
           (z-st  (cadr conds))
           ;; 1. Free-space Ego prediction: (s_ego, u) -> s_ego_free
           (s-ego-free (self '%run-ego s-ego u-st per))
           ;; 2. Free-space Exo prediction: (s_exo, [z]) -> s_exo_free
           (s-exo-free (self '%run-exo s-exo z-st per))
           ;; 3. Interaction correction: (s_ego_free, s_exo_free) -> (s_ego_corr, s_exo_corr)
           (corr       (self '%run-interaction s-ego-free s-exo-free per))
           (te-corr    (car corr))
           (tx-corr    (cadr corr))
           (de-t       (te-corr 'sub (s-ego-free 'get ego-modality)))
           (dx-t       (tx-corr 'sub (s-exo-free 'get exo-modality)))
           (out-state
             (if (eq? state-layout 'split)
                 (State out-modality (tensor-cat (list te-corr tx-corr) 2) 'period per)
                 (State ego-modality te-corr exo-modality tx-corr 'period per)))
           (d (make-dict)))
      (dict-set! d 'ego-free  s-ego-free)
      (dict-set! d 'exo-free  s-exo-free)
      (dict-set! d 'ego-delta de-t)
      (dict-set! d 'exo-delta dx-t)
      (dict-set! d 'predicted out-state)
      d))

  (method (forward s . rest)
    (dict-ref (apply send self 'predict-decomposed s rest) 'predicted)))
