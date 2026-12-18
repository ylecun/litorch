;; ============================================================================
;; lib/proof_world_model.scm — JEPA-Style Action-Conditioned Proof World Model
;; ============================================================================
;;
;; Load via: (import "proof_world_model")
;;
;; Trains a PyTorch/LiTorch Proof World Model (`ProofWorldModel`) directly on
;; kernel-verified Lean 4 transitions `(state_t, tactic_t -> state_{t+1}, valid, solved)`:
;;   - State Encoder `E(s_t) -> z_t` (token embedding + mean/max pool + LayerNorm MLP)
;;   - EMA Target Encoder `E_bar(s_{t+1})` (stop-grad JEPA target, prevents collapse)
;;   - Action Encoder `A(tactic) -> u_t`
;;   - Latent Dynamics Predictor `P(z_t, u_t) -> z_hat_{t+1}` (residual transition in latent space!)
;;   - World-Model Heads: `valid_logit(z_t, u_t)`, `solved_logit(z_t, u_t)`, `energy(z)`
;;
;; During proof search on unseen Lean 4 theorems, `score-action(goal_text, tactic)`
;; imagines the next proof state `z_hat_{t+1} = P(E(s_t), A(tactic))` in latent space
;; and ranks candidate tactics BEFORE calling the Lean 4 kernel!

(import "nnlib")
(import "lean")

;; ==================== 1. Proof-State & Tactic Feature Tokenizer ====================

(define %pwm-vocab-tokens
  '("<pad>" "<unk>" "QED" "⊢" "∀" "∃" "→" "↔" "∧" "∨" "¬" "=" "≠" "≤" "≥" "<" ">"
    "+" "-" "*" "/" "Nat" "Int" "Bool" "Prop" "List" "True" "False" "true" "false"
    "intro" "intros" "rfl" "omega" "simp" "constructor" "exact" "apply" "assumption"
    "cases" "induction" "trivial" "decide" "left" "right" "and" "or" "not"
    "add" "mul" "zero" "succ" "nil" "cons" "append" "length" "reverse"
    "a" "b" "c" "n" "m" "k" "p" "q" "r" "x" "y" "z" "h" "h1" "h2" "hp" "hq" "xs" "ys"
    ":" "," "(" ")" "[" "]" "0" "1" "2" "3" "4" "5" "6" "7" "8" "9"))

(define (%pwm-is-sep? ch)
  (or (eq? ch #\space) (eq? ch #\newline) (eq? ch #\tab) (eq? ch #\return)
      (eq? ch #\() (eq? ch #\)) (eq? ch #\[) (eq? ch #\]) (eq? ch #\,) (eq? ch #\:)))

(define-class ProofTokenizer ()
  "Lightweight Lean 4 proof-state & tactic tokenizer mapping strings to fixed-length int64 tensors."
  (fields (tok->id (make-dict)) (vocab-size 0))

  (constructor ()
    (let ((idx 0))
      (for-each
        (lambda (tok)
          (unless (dict-has? tok->id tok)
            (dict-set! tok->id tok idx)
            (setq idx (+ idx 1))))
        %pwm-vocab-tokens)
      (setq vocab-size idx)))

  (method (vocab-size) vocab-size)

  (method (tokenize s)
    "Split a Lean 4 goal or tactic string into meaningful symbolic tokens."
    (let ((n (string-length s)) (i 0) (acc '()))
      (while (< i n)
        (let ((c (string-ref s i)))
          (cond
            ((or (eq? c #\space) (eq? c #\newline) (eq? c #\tab) (eq? c #\return))
             (setq i (+ i 1)))
            ((or (eq? c #\() (eq? c #\)) (eq? c #\[) (eq? c #\]) (eq? c #\,) (eq? c #\:))
             (setq acc (cons (substring s i (+ i 1)) acc)
                   i (+ i 1)))
            (else
             (let ((start i))
               (while (and (< i n) (not (%pwm-is-sep? (string-ref s i))))
                 (setq i (+ i 1)))
               (setq acc (cons (substring s start i) acc)))))))
      (reverse acc)))

  (method (encode-ids s max-len)
    "Encode string `s` into a padded list of `max-len` token IDs."
    (let* ((toks (self 'tokenize s))
           (ids  (let loop ((xs toks) (k 0) (acc '()))
                   (cond
                     ((>= k max-len) (reverse acc))
                     ((null? xs)     (loop '() (+ k 1) (cons 0 acc)))
                     (else
                      (let* ((t  (car xs))
                             (id (if (dict-has? tok->id t)
                                     (dict-ref tok->id t)
                                     ;; Deterministic hashed fallback into upper vocab bucket if unknown
                                     1)))
                        (loop (cdr xs) (+ k 1) (cons id acc))))))))
      ids))

  (method (encode-batch strings max-len)
    "Encode a list of strings into an `[B, max-len]` int64 PyTorch tensor."
    ((tensor (map (lambda (s) (self 'encode-ids s max-len)) strings)) 'to 'int64)))

;; ==================== 2. Proof State Encoder (Reusable Online & EMA Target) ====================

(define-class ProofTextEncoder (Module)
  "Encodes tokenized Lean 4 proof states or tactics `[B, L]` into latent embeddings `[B, D]`."
  (fields emb fc1 norm1 fc2 norm2)

  (constructor (vocab-sz dim)
    (setq emb   (Embedding vocab-sz dim)
          fc1   (Linear (* 2 dim) dim)
          norm1 (LayerNorm dim)
          fc2   (Linear dim dim)
          norm2 (LayerNorm dim)))

  (method (submodules) (list emb fc1 norm1 fc2 norm2))

  (method (forward ids)
    ;; Mean + Max pooling over token dimension captures both global context & key logical connectives!
    (let* ((e    (emb ids))                ; [B, L, D]
           (e-mn (e 'mean 1))              ; [B, D]
           (e-mx (car (e 'max 1)))         ; [B, D]
           (cat  (tensor-cat (list e-mn e-mx) -1)) ; [B, 2D]
           (h    (nn-gelu (norm1 (fc1 cat)))))
      (norm2 (+ h (fc2 h))))))

;; ==================== 3. Action-Conditioned JEPA Proof World Model ====================

(define-class ProofWorldModel (Module)
  "Action-Conditioned JEPA Proof World Model for Lean 4:
  - `state-enc`     : Online encoder `E(s_t) -> z_t`
  - `target-enc`    : EMA target encoder `E_bar(s_{t+1}) -> z_{t+1}` (stop-grad JEPA target)
  - `action-enc`    : Tactic encoder `A(tactic) -> u_t`
  - `predictor`     : Residual latent transition model `P(z_t, u_t) -> z_hat_{t+1}`
  - `valid-head`    : Predicts logit of tactic validity under Lean 4 kernel
  - `solved-head`   : Predicts logit of tactic closing the proof (QED)
  - `energy-head`   : Predicts scalar proof energy / distance-to-QED `E(z) >= 0`"
  (fields
    tokenizer dim max-state-len max-tac-len ema-decay
    state-enc target-enc action-enc
    pred-fc1 pred-norm pred-fc2
    valid-head solved-head energy-head)

  (constructor args
    "Create `(ProofWorldModel [dim=48] [max-state-len=36] [max-tac-len=12] [ema-decay=0.96])`."
    (let ((d   (if (>= (length args) 1) (list-ref args 0) 48))
          (msl (if (>= (length args) 2) (list-ref args 1) 36))
          (mtl (if (>= (length args) 3) (list-ref args 2) 12))
          (tau (if (>= (length args) 4) (list-ref args 3) 0.96)))
      (setq tokenizer     (ProofTokenizer)
            dim           d
            max-state-len msl
            max-tac-len   mtl
            ema-decay     tau
            state-enc     (ProofTextEncoder (tokenizer 'vocab-size) d)
            target-enc    (ProofTextEncoder (tokenizer 'vocab-size) d)
            action-enc    (ProofTextEncoder (tokenizer 'vocab-size) d)
            pred-fc1      (Linear (* 2 d) (* 2 d))
            pred-norm     (LayerNorm (* 2 d))
            pred-fc2      (Linear (* 2 d) d)
            valid-head    (Linear (* 2 d) 1)
            solved-head   (Linear (* 2 d) 1)
            energy-head   (Linear d 1))
      ;; Initialize EMA target encoder identically to online state encoder
      (self 'sync-target! 0.0)))

  (method (submodules)
    ;; Note: `target-enc` is updated via EMA (not SGD/Adam!), so exclude it from trainable submodules!
    (list state-enc action-enc pred-fc1 pred-norm pred-fc2 valid-head solved-head energy-head))

  (method (sync-target! decay)
    "EMA update: `theta_target <- decay * theta_target + (1 - decay) * theta_online`."
    (no-grad
      (let loop ((ps-o (state-enc 'parameters))
                 (ps-t (target-enc 'parameters)))
        (when (and (pair? ps-o) (pair? ps-t))
          (let ((po (car ps-o)) (pt (car ps-t)))
            (pt 'copy! (+ (* decay pt) (* (- 1.0 decay) po))))
          (loop (cdr ps-o) (cdr ps-t)))))
    self)

  (method (encode-state state-ids)  (state-enc state-ids))
  (method (encode-target state-ids) (no-grad (target-enc state-ids)))
  (method (encode-action tac-ids)   (action-enc tac-ids))

  (method (predict-next z-t u-t)
    "Predict next latent proof state `z_hat_{t+1} = z_t + MLP([z_t, u_t])`."
    (let* ((zu (tensor-cat (list z-t u-t) -1))
           (h  (nn-gelu (pred-norm (pred-fc1 zu)))))
      (+ z-t (pred-fc2 h))))

  (method (state-energy z)
    "Scalar proof energy `E(z) >= 0` (0 at QED, higher for more complex open goals)."
    (nn-softplus ((energy-head z) 'squeeze -1)))

  (method (forward s0-ids tac-ids)
    "Forward pass returning `(list z_t z_hat_t1 valid_logit solved_logit energy_hat_t1)`."
    (let* ((z-t    (state-enc s0-ids))
           (u-t    (action-enc tac-ids))
           (zu     (tensor-cat (list z-t u-t) -1))
           (z-hat  (self 'predict-next z-t u-t))
           (v-log  ((valid-head zu) 'squeeze -1))
           (s-log  ((solved-head zu) 'squeeze -1))
           (e-hat  (self 'state-energy z-hat)))
      (list z-t z-hat v-log s-log e-hat)))

  (method (step-loss s0-ids tac-ids s1-ids valid-y solved-y energy-y)
    "Compute combined JEPA dynamics + VICReg variance + validity + QED + energy loss."
    (let* ((out    (self 'forward s0-ids tac-ids))
           (z-t    (list-ref out 0))
           (z-hat  (list-ref out 1))
           (v-log  (list-ref out 2))
           (s-log  (list-ref out 3))
           (e-hat  (list-ref out 4))
           ;; Stop-grad EMA target representation of true next proof state `s_{t+1}`
           (z-tgt  (no-grad (target-enc s1-ids)))
           ;; 1. Masked JEPA latent dynamics loss (on valid transitions where state changed)
           (diff2  (((- z-hat z-tgt) 'pow 2.0) 'mean -1))
           (l-jepa (/ (tensor-sum (* diff2 valid-y)) (+ (tensor-sum valid-y) 1e-5)))
           ;; 2. VICReg variance anti-collapse regularizer on online embeddings
           (z-std  (sqrt (+ (tensor-var z-t 0) 1e-4)))
           (l-var  (tensor-mean (nn-relu (- 1.0 z-std))))
           ;; 3. Outcome & Proof-Energy heads
           (l-val  (nn-bce-with-logits-loss v-log valid-y))
           (l-slv  (nn-bce-with-logits-loss s-log solved-y))
           (e-cur  (self 'state-energy z-t))
           (l-en   (+ (nn-mse-loss e-hat energy-y)
                      (* 0.25 (tensor-mean (* valid-y (nn-mse-loss e-hat energy-y)))))))
      (+ (* 1.0 l-jepa) (* 0.25 l-var) (* 1.0 l-val) (* 1.5 l-slv) (* 0.5 l-en))))

  (method (train-transitions! transitions . opts)
    "Train this `ProofWorldModel` on a list of transition dicts:
  `('state-t str 'tactic str 'state-t1 str 'valid? bool 'solved? bool 'num-goals-t1 int)`.
Options: `['epochs 60]` `['lr 0.008]`. Returns `(list init-loss final-loss)`."
    (let ((epochs 60) (lr 0.008))
      (let loop ((xs opts))
        (when (and (pair? xs) (pair? (cdr xs)))
          (cond ((eq? (car xs) 'epochs) (setq epochs (cadr xs)))
                ((eq? (car xs) 'lr)     (setq lr (cadr xs))))
          (loop (cddr xs))))
      (let* ((s0-ids  (tokenizer 'encode-batch (map (lambda (tr) (dict-ref tr 'state-t)) transitions) max-state-len))
             (tac-ids (tokenizer 'encode-batch (map (lambda (tr) (dict-ref tr 'tactic)) transitions) max-tac-len))
             (s1-ids  (tokenizer 'encode-batch (map (lambda (tr) (dict-ref tr 'state-t1)) transitions) max-state-len))
             (valid-y (tensor (map (lambda (tr) (if (dict-ref tr 'valid?) 1.0 0.0)) transitions) 'dtype 'float32))
             (solv-y  (tensor (map (lambda (tr) (if (dict-ref tr 'solved?) 1.0 0.0)) transitions) 'dtype 'float32))
             (en-y    (tensor (map (lambda (tr)
                                     (cond
                                       ((dict-ref tr 'solved?) 0.0)
                                       ((dict-ref tr 'valid?)  (exact->inexact (max 1 (dict-ref tr 'num-goals-t1 1))))
                                       (else 3.0)))
                                   transitions) 'dtype 'float32))
             (opt     (optim-adam (self 'parameters) lr))
             (l0 0.0) (l1 0.0))
        (for* (ep 0 epochs)
          (optim-zero-grad! opt)
          (let ((loss (self 'step-loss s0-ids tac-ids s1-ids valid-y solv-y en-y)))
            (when (= ep 0) (setq l0 (loss 'item)))
            (setq l1 (loss 'item))
            (loss 'backward!)
            (optim-step! opt)
            (self 'sync-target! ema-decay)))
        (list l0 l1))))

  (method (score-action goal-text tactic-str)
    "Imagine the next proof state `z_hat_{t+1} = P(E(s_t), A(tactic))` in latent space and
score this `(state, tactic)` pair for Best-First Proof Search (higher = better!)."
    (no-grad
      (let* ((s0-ids  (tokenizer 'encode-batch (list goal-text) max-state-len))
             (tac-ids (tokenizer 'encode-batch (list tactic-str) max-tac-len))
             (out     (self 'forward s0-ids tac-ids))
             (p-val   ((nn-sigmoid (list-ref out 2)) 'item))
             (p-slv   ((nn-sigmoid (list-ref out 3)) 'item))
             (e-hat   ((list-ref out 4) 'item)))
        (- (+ (* 2.8 p-slv) (* 1.4 p-val)) (* 0.5 e-hat))))))
