;; lib/nnlib/train.scm — Training Utilities, DataLoader & Generic Trainer
;;
;; Provides:
;;   CosineLRScheduler, clip-grad-norm!, classification-accuracy,
;;   evaluate-classifier, DataLoader, Trainer

(define-class CosineLRScheduler ()
  "Linear warmup + cosine annealing learning-rate scheduler.
Usage:
  (define sched (CosineLRScheduler max-lr min-lr warmup-steps total-steps))
  (sched 'lr-at step)          ; compute LR for step
  (sched 'step! opt step)      ; update optimizer LR in place and return new LR"
  (fields max-lr min-lr warmup-steps total-steps)
  (constructor (hi lo warmup total)
    (setq max-lr hi min-lr lo warmup-steps warmup total-steps total))
  (method (lr-at step)
    (cond ((and (> warmup-steps 0) (< step warmup-steps))
           (* max-lr (/ (+ step 1.0) warmup-steps)))
          ((>= step total-steps)
           min-lr)
          (else
           (let* ((denom (max 1.0 (- total-steps warmup-steps)))
                  (progress (/ (- step warmup-steps) denom))
                  (coeff (* 0.5 (+ 1.0 (cos (* 3.141592653589793 progress))))))
             (+ min-lr (* coeff (- max-lr min-lr)))))))
  (method (step! opt step)
    (let ((lr (self 'lr-at step)))
      (opt 'set-lr! lr)
      lr)))

(define (clip-grad-norm! params max-norm)
  "Clip global L2 gradient norm across `params` list to `max-norm` in place; returns original total norm."
  (no-grad
    (let ((sq-sum 0.0))
      (for-each (lambda (p)
                  (let ((g (p 'grad)))
                    (when (not (null? g))
                      (let ((n ((g 'norm) 'item)))
                        (set! sq-sum (+ sq-sum (* n n)))))))
                params)
      (let ((total-norm (sqrt sq-sum)))
        (when (> total-norm max-norm)
          (let ((scale (/ max-norm (+ total-norm 1e-6))))
            (for-each (lambda (p)
                        (let ((g (p 'grad)))
                          (when (not (null? g))
                            (g 'mul! scale))))
                      params)))
        total-norm))))

(define (classification-accuracy logits targets)
  "Compute top-1 classification accuracy percentage [0.0..100.0] from logits [B, C] and int64 targets [B]."
  (no-grad
    (let* ((preds (logits 'argmax -1))
           (corr  (((preds 'eq targets) 'to 'float32) 'mean)))
      (* 100.0 (corr 'item)))))

(define (classification-error logits targets)
  "Compute top-1 classification error rate percentage [0.0..100.0] from logits [B, C] and int64 targets [B]."
  (- 100.0 (classification-accuracy logits targets)))

(define (evaluate-classifier model x-data y-data . rest)
  "Evaluate a classification `model` on `(x-data, y-data)` in mini-batches.
Optional args: `[batch-size=256] [device='cpu]`. Returns `(list avg-loss accuracy-pct)`."
  (let* ((bs     (if (>= (length rest) 1) (car rest) 256))
         (dev    (if (>= (length rest) 2) (cadr rest) (field model 'device)))
         (n      (x-data 'size 0))
         (was-tr (field model 'training?)))
    (model 'eval!)
    (let ((res
           (no-grad
             (let loop ((i 0) (tot-loss 0.0) (tot-corr 0.0))
               (if (>= i n)
                   (list (/ tot-loss n) (* 100.0 (/ tot-corr n)))
                   (let* ((sz (min bs (- n i)))
                          (bx-cpu (x-data 'narrow 0 i sz))
                          (by-cpu (y-data 'narrow 0 i sz))
                          (bx (if (eq? dev 'cpu) bx-cpu (bx-cpu 'to dev)))
                          (by (if (eq? dev 'cpu) by-cpu (by-cpu 'to dev)))
                          (logits (model bx))
                          (loss   ((nn-cross-entropy logits by) 'item))
                          (preds  (logits 'argmax 1))
                          (corr   (((preds 'eq by) 'to 'float32) 'sum)))
                     (loop (+ i sz)
                           (+ tot-loss (* loss sz))
                           (+ tot-corr (corr 'item)))))))))
      (when was-tr (model 'train!))
      res)))

;; ============================================================================
;; DataLoader (Pure-Scheme or Automatic Zero-GIL C++ PrefetchDataLoader)
;; ============================================================================

(define %nn-data-mod #f)
(define %nn-data-checked? #f)

(define (%nn-try-prefetch-class!)
  (cond
    (%nn-data-mod (module-ref %nn-data-mod 'PrefetchDataLoader))
    (%nn-data-checked? #f)
    (else
     (set! %nn-data-checked? #t)
     (let ((m (try (import-module "data") (catch _ #f))))
       (if m
           (begin (set! %nn-data-mod m) (module-ref m 'PrefetchDataLoader))
           #f)))))

(define-class DataLoader ()
  "Mini-batch iterator over paired `(x-tensor, y-tensor)` datasets with optional shuffling.
Pass `'num-workers N` (with `N > 0`) to transparently accelerate shuffling, augmentation
(`'hflip-prob`, `'noise-std`, `'norm-mean`, `'norm-std`), and GPU prefetching via LiTorch's
zero-GIL C++17 `PrefetchDataLoader` (`build/liblitorch_data.so`).
Usage:
  (define loader (DataLoader X Y 'batch-size 64 'shuffle #t 'drop-last #f))
  (define fast   (DataLoader X Y 'batch-size 64 'num-workers 4 'prefetch 8 'device 'xpu))
  (loader 'reset!)
  (loader 'next-batch!)                  ; => (list bx by) or #f at end of epoch
  (loader 'for-each-batch (lambda (bx by) ...))
  (loader 'close!)"
  (fields x-data y-data n-samples
          (batch-size 32)
          (shuffle? #t)
          (drop-last? #f)
          (num-workers 0)
          (native-loader #f)
          perm (cursor 0))
  (constructor (x y . opts)
    (let* ((cfg (%nn-parse-opts opts
                  '((batch-size . 32) (shuffle . #t) (shuffle? . #f)
                    (drop-last . #f) (drop-last? . #f)
                    (num-workers . 0) (prefetch . 8) (device . cpu)
                    (hflip-prob . 0.0) (noise-std . 0.0)
                    (norm-mean . #f) (norm-std . #f) (seed . 42))))
           (shuf (if (memq 'shuffle? opts) (dict-ref cfg 'shuffle? #t) (dict-ref cfg 'shuffle #t)))
           (dlst (if (memq 'drop-last? opts) (dict-ref cfg 'drop-last? #f) (dict-ref cfg 'drop-last #f)))
           (nw   (dict-ref cfg 'num-workers 0)))
      (setq x-data      x
            y-data      y
            n-samples   (x 'size 0)
            batch-size  (dict-ref cfg 'batch-size 32)
            shuffle?    shuf
            drop-last?  dlst
            num-workers nw)
      (when (> nw 0)
        (let ((pcls (%nn-try-prefetch-class!)))
          (when pcls
            (setq native-loader
                  (pcls x y
                        'batch-size  batch-size
                        'shuffle?    shuffle?
                        'num-workers nw
                        'prefetch    (dict-ref cfg 'prefetch 8)
                        'drop-last?  drop-last?
                        'device      (dict-ref cfg 'device 'cpu)
                        'hflip-prob  (dict-ref cfg 'hflip-prob 0.0)
                        'noise-std   (dict-ref cfg 'noise-std 0.0)
                        'norm-mean   (dict-ref cfg 'norm-mean #f)
                        'norm-std    (dict-ref cfg 'norm-std #f)
                        'seed        (dict-ref cfg 'seed 42))))))
      (unless native-loader
        (self 'reset!))))
  (method (native?) "Return `#t` if backed by zero-GIL C++17 `PrefetchDataLoader`." (not (not native-loader)))
  (method (length) n-samples)
  (method (num-batches)
    (if native-loader
        (native-loader 'num-batches)
        (if drop-last?
            (quotient n-samples batch-size)
            (quotient (+ n-samples (- batch-size 1)) batch-size))))
  (method (set-batch-size! bs)
    (setq batch-size bs) self)
  (method (reset! . rest)
    "Reset cursor to 0 and reshuffle indices if `shuffle?` is #t."
    (if native-loader
        (apply send native-loader 'reset! rest)
        (setq cursor 0
              perm   (if shuffle? (tensor-randperm n-samples) #f)))
    self)
  (method (next-batch!)
    "Return next `(list bx by)` mini-batch, or `#f` when the epoch is exhausted."
    (if native-loader
        (native-loader 'next-batch!)
        (let ((rem (- n-samples cursor)))
          (if (or (<= rem 0) (and drop-last? (< rem batch-size)))
              #f
              (let* ((sz (min batch-size rem))
                     (bx (if shuffle?
                             (x-data 'index-select 0 (perm 'narrow 0 cursor sz))
                             (x-data 'narrow 0 cursor sz)))
                     (by (if shuffle?
                             (y-data 'index-select 0 (perm 'narrow 0 cursor sz))
                             (y-data 'narrow 0 cursor sz))))
                (setq cursor (+ cursor sz))
                (list bx by))))))
  (method (for-each-batch fn)
    "Reset loader and invoke `(fn bx by)` for every mini-batch in one epoch."
    (if native-loader
        (native-loader 'for-each-batch fn)
        (begin
          (self 'reset!)
          (let loop ()
            (let ((b (self 'next-batch!)))
              (when b
                (fn (car b) (cadr b))
                (loop)))))))
  (method (close!)
    "Release background C++ prefetch workers if active (no-op for single-threaded mode)."
    (when native-loader
      (native-loader 'close!))
    self))

;; ============================================================================
;; Generic Trainer
;; ============================================================================

(define (%nn-sync-device dev)
  (let* ((s (if (symbol? dev) (symbol->string dev) (format "~a" dev)))
         (n (string-length s)))
    (cond ((and (>= n 3) (string=? (substring s 0 3) "xpu"))  (torch-xpu-synchronize!))
          ((and (>= n 4) (string=? (substring s 0 4) "cuda")) (torch-cuda-synchronize!))
          ((and (>= n 3) (string=? (substring s 0 3) "mps"))  (torch-mps-synchronize!)))))

(define (%nn-round-digits x d)
  (let ((s (expt 10.0 d)))
    (/ (round (* x s)) s)))

(define (%nn-normalize-amp-dtype amp)
  (cond
    ((not amp) #f)
    ((eq? amp #t) 'bfloat16)
    ((or (eq? amp 'bf16) (eq? amp 'bfloat16)) 'bfloat16)
    ((or (eq? amp 'fp16) (eq? amp 'float16))  'float16)
    (else amp)))

(define (%nn-autocast-device dev)
  (let* ((s (if (symbol? dev) (symbol->string dev) (format "~a" dev)))
         (n (string-length s)))
    (cond ((and (>= n 3) (string=? (substring s 0 3) "xpu"))  'xpu)
          ((and (>= n 4) (string=? (substring s 0 4) "cuda")) 'cuda)
          ((and (>= n 3) (string=? (substring s 0 3) "mps"))  'mps)
          (else 'cpu))))

(define (%nn-loader-like? obj)
  (and (instance? obj)
       (let ((ms (class-methods (class-of obj))))
         (and (memq 'next-batch! ms)
              (memq 'reset! ms)
              (memq 'for-each-batch ms)))))

(define-class Trainer ()
  "Generic, hardware-aware training & evaluation engine for any `lib/nnlib` `Module`.
Supports classification, regression, and language modeling across CPU, Intel Arc `xpu`, and `cuda`,
with Automatic Mixed Precision (`'amp`), gradient accumulation (`'grad-accum`), zero-GIL C++17
`PrefetchDataLoader` compatibility, single-file `.safetensors` checkpoints with trainer metadata,
blocking loops (`fit!`, `fit-steps!`), and interactive step-by-step control (`train-step!`).

Usage:
  (define tr
    (Trainer model
      'loss-fn        nn-cross-entropy     ; or nn-mse-loss, or 'model-loss (calls (model 'loss bx by))
      'step-fn        #f                   ; optional custom (lambda (model bx by) -> loss-tensor)
      'metric-fn      #f                   ; optional (lambda (logits targets) -> number), e.g. classification-accuracy
      'optimizer      \"AdamW\"              ; \"Adam\", \"AdamW\", or \"SGD\"
      'lr             1e-3
      'weight-decay   1e-4
      'momentum       0.9
      'betas          '(0.9 0.999)
      'device         (torch-default-device)
      'amp            #f                   ; #f, #t ('bfloat16), 'bfloat16, or 'float16
      'grad-accum     1                    ; gradient accumulation micro-steps (>= 1)
      'grad-clip      #f                   ; max global L2 grad norm, or #f
      'scheduler      #f                   ; CosineLRScheduler or (lambda (opt step) -> lr)
      'log-every      50                   ; print every N steps (#f = quiet)
      'eval-every     #f                   ; validate every N steps (#f = epoch-end only)
      'on-step        #f                   ; callback (lambda (trainer stats-dict) ...)
      'on-epoch       #f                   ; callback (lambda (trainer stats-dict) ...)
      'checkpoint-dir #f))                 ; auto-save best checkpoint (dir or .safetensors path)

Methods:
  (tr 'train-step! bx by)                  ; execute 1 mini-batch step, return stats dict
  (tr 'flush-grad!)                        ; apply accumulated gradients if partial window remains
  (tr 'evaluate! val-data [max-batches])   ; evaluate on DataLoader/PrefetchDataLoader/(list X Y)
  (tr 'fit! train-data epochs [val-data])  ; epoch-based training loop
  (tr 'fit-steps! batch-fn steps [val-fn]) ; step-based training loop (ideal for LLMs / streaming)
  (tr 'set-lr! lr) / (tr 'set-weight-decay! wd) / (tr 'set-momentum! m)
  (tr 'set-optimizer! name) / (tr 'set-device! dev) / (tr 'set-grad-clip! norm)
  (tr 'set-amp! dtype-or-#f) / (tr 'set-grad-accum! k)
  (tr 'history) / (tr 'reset!) / (tr 'save-checkpoint! path) / (tr 'load-checkpoint! path)"

  (fields model opt
          (loss-fn nn-cross-entropy)
          (step-fn #f)
          (metric-fn #f)
          (opt-name "AdamW")
          (lr 1e-3)
          (weight-decay 1e-4)
          (momentum 0.9)
          (betas '(0.9 0.999))
          (device 'cpu)
          (amp-dtype #f)
          (grad-accum 1)
          (accum-counter 0)
          (grad-clip #f)
          (scheduler #f)
          (log-every 50)
          (eval-every #f)
          (on-step #f)
          (on-epoch #f)
          (checkpoint-dir #f)
          ;; Live training state & history
          (epoch 0)
          (step 0)
          (last-train-loss 0.0)
          (last-train-metric #f)
          (last-val-loss #f)
          (last-val-metric #f)
          (best-val-loss 1e30)
          (best-val-metric -1e30)
          (samples-per-sec 0.0)
          (train-loss-hist '())
          (train-metric-hist '())
          (val-loss-hist '())
          (val-metric-hist '())
          (lr-hist '()))

  (constructor (mod . opts)
    (let ((cfg (%nn-parse-opts opts
                 '((loss-fn . #f)
                   (step-fn . #f)
                   (metric-fn . #f)
                   (optimizer . "AdamW")
                   (lr . 1e-3)
                   (weight-decay . 1e-4)
                   (momentum . 0.9)
                   (betas . (0.9 0.999))
                   (device . #f)
                   (amp . #f)
                   (grad-accum . 1)
                   (grad-clip . #f)
                   (scheduler . #f)
                   (log-every . 50)
                   (eval-every . #f)
                   (on-step . #f)
                   (on-epoch . #f)
                   (checkpoint-dir . #f)))))
      (let ((lf  (dict-ref cfg 'loss-fn #f))
            (dev (dict-ref cfg 'device #f))
            (ga  (max 1 (dict-ref cfg 'grad-accum 1))))
        (setq model          mod
              loss-fn        (if lf lf nn-cross-entropy)
              step-fn        (dict-ref cfg 'step-fn #f)
              metric-fn      (dict-ref cfg 'metric-fn #f)
              opt-name       (dict-ref cfg 'optimizer "AdamW")
              lr             (dict-ref cfg 'lr 1e-3)
              weight-decay   (dict-ref cfg 'weight-decay 1e-4)
              momentum       (dict-ref cfg 'momentum 0.9)
              betas          (dict-ref cfg 'betas '(0.9 0.999))
              device         (if dev dev (torch-default-device))
              amp-dtype      (%nn-normalize-amp-dtype (dict-ref cfg 'amp #f))
              grad-accum     ga
              accum-counter  0
              grad-clip      (dict-ref cfg 'grad-clip #f)
              scheduler      (dict-ref cfg 'scheduler #f)
              log-every      (dict-ref cfg 'log-every 50)
              eval-every     (dict-ref cfg 'eval-every #f)
              on-step        (dict-ref cfg 'on-step #f)
              on-epoch       (dict-ref cfg 'on-epoch #f)
              checkpoint-dir (dict-ref cfg 'checkpoint-dir #f)))
      (when (not (eq? (field model 'device) device))
        (model 'to! device))
      (self 'rebuild-optimizer!)))

  ;; ---- Optimizer & Hyperparameter Controls ----

  (method (rebuild-optimizer!)
    "Construct the PyTorch optimizer matching `opt-name`, `lr`, `weight-decay`, `momentum`, and `betas`."
    (let ((params (model 'parameters))
          (b1 (car betas))
          (b2 (cadr betas)))
      (setq opt
            (cond ((equal? opt-name "Adam")
                   (optim-adam params lr b1 b2 1e-8 weight-decay))
                  ((equal? opt-name "SGD")
                   (optim-sgd params lr momentum weight-decay))
                  (else
                   (optim-adamw params lr b1 b2 1e-8 weight-decay)))))
    opt)

  (method (set-lr! new-lr)
    "Update learning rate live while preserving optimizer moment/momentum buffers."
    (setq lr new-lr)
    (opt 'set-lr! new-lr)
    self)

  (method (set-weight-decay! new-wd)
    "Update weight decay live while preserving optimizer state."
    (setq weight-decay new-wd)
    (opt 'set-weight-decay! new-wd)
    self)

  (method (set-momentum! new-m)
    "Update SGD momentum live."
    (setq momentum new-m)
    (opt 'set-momentum! new-m)
    self)

  (method (set-optimizer! name)
    "Switch optimizer live (\"Adam\", \"AdamW\", or \"SGD\")."
    (setq opt-name name)
    (self 'rebuild-optimizer!)
    self)

  (method (set-device! dev)
    "Move model parameters & buffers to `dev` ('cpu, 'xpu, 'cuda) and rebuild optimizer live."
    (setq device dev)
    (model 'to! dev)
    (self 'rebuild-optimizer!)
    self)

  (method (set-grad-clip! max-norm)
    "Set global gradient L2 clip threshold (or #f to disable)."
    (setq grad-clip max-norm)
    self)

  (method (set-scheduler! sched)
    "Attach or replace learning-rate scheduler (or #f to disable)."
    (setq scheduler sched)
    self)

  (method (set-amp! dtype-or-flag)
    "Enable or disable Automatic Mixed Precision (`#f`, `#t`/'bfloat16, or `'float16`)."
    (setq amp-dtype (%nn-normalize-amp-dtype dtype-or-flag))
    self)

  (method (set-grad-accum! k)
    "Set gradient accumulation micro-steps (`k >= 1`)."
    (setq grad-accum (max 1 k)
          accum-counter 0)
    self)

  (method (save-checkpoint! path)
    "Save model weights (parameters & buffers) plus trainer state (`epoch`, `step`, `lr`,
`weight-decay`, `momentum`, `opt-name`, `best-val-loss`, `best-val-metric`) to a single
`.safetensors` file (or `<path>/model.safetensors` if `path` is a directory)."
    (let ((meta (make-dict)))
      (dict-set! meta "format" "litorch-checkpoint-v1")
      (dict-set! meta "epoch" (number->string epoch))
      (dict-set! meta "step" (number->string step))
      (dict-set! meta "lr" (number->string lr))
      (dict-set! meta "weight_decay" (number->string weight-decay))
      (dict-set! meta "momentum" (number->string momentum))
      (dict-set! meta "optimizer" opt-name)
      (dict-set! meta "best_val_loss" (number->string best-val-loss))
      (dict-set! meta "best_val_metric" (number->string best-val-metric))
      (model 'save-weights! path meta)))

  (method (load-checkpoint! path)
    "Restore model weights and trainer metadata (`epoch`, `step`, `lr`, `weight-decay`,
`momentum`, `best-val-loss`, `best-val-metric`) from a `.safetensors` file or checkpoint directory."
    (model 'load-weights! path)
    (let ((st-path (cond
                     ((%path-ends-with? path ".safetensors") path)
                     ((regular-file? (%path-join path "model.safetensors"))
                      (%path-join path "model.safetensors"))
                     (else #f))))
      (when (and st-path (regular-file? st-path))
        (let ((meta (safetensors-metadata st-path)))
          (when (dict-has? meta "epoch")
            (let ((v (string->number (dict-ref meta "epoch"))))
              (when v (setq epoch (inexact->exact v)))))
          (when (dict-has? meta "step")
            (let ((v (string->number (dict-ref meta "step"))))
              (when v (setq step (inexact->exact v)))))
          (when (dict-has? meta "lr")
            (let ((v (string->number (dict-ref meta "lr"))))
              (when v (setq lr v) (opt 'set-lr! v))))
          (when (dict-has? meta "weight_decay")
            (let ((v (string->number (dict-ref meta "weight_decay"))))
              (when v (setq weight-decay v) (opt 'set-weight-decay! v))))
          (when (dict-has? meta "momentum")
            (let ((v (string->number (dict-ref meta "momentum"))))
              (when v (setq momentum v))))
          (when (dict-has? meta "best_val_loss")
            (let ((v (string->number (dict-ref meta "best_val_loss"))))
              (when v (setq best-val-loss v))))
          (when (dict-has? meta "best_val_metric")
            (let ((v (string->number (dict-ref meta "best_val_metric"))))
              (when v (setq best-val-metric v)))))))
    self)

  (method (history)
    "Return a dict of recorded histories: train-loss, train-metric, val-loss, val-metric, lr."
    (let ((h (make-dict)))
      (dict-set! h 'train-loss   train-loss-hist)
      (dict-set! h 'train-metric train-metric-hist)
      (dict-set! h 'val-loss     val-loss-hist)
      (dict-set! h 'val-metric   val-metric-hist)
      (dict-set! h 'lr           lr-hist)
      h))

  (method (reset!)
    "Reset model parameters, rebuild optimizer, and clear counters & metric histories."
    (model 'reset-parameters!)
    (self 'rebuild-optimizer!)
    (setq epoch 0
          step 0
          accum-counter 0
          last-train-loss 0.0
          last-train-metric #f
          last-val-loss #f
          last-val-metric #f
          best-val-loss 1e30
          best-val-metric -1e30
          samples-per-sec 0.0
          train-loss-hist '()
          train-metric-hist '()
          val-loss-hist '()
          val-metric-hist '()
          lr-hist '())
    self)

  ;; ---- Internal Batch Helpers ----

  (method (move-batch bx by)
    (let ((mx (if (eq? (bx 'device) device) bx (bx 'to device)))
          (my (if (eq? (by 'device) device) by (by 'to device))))
      (list mx my)))

  (method (compute-loss-and-metric bx by)
    ;; Returns (list loss-tensor metric-or-#f), running inside AMP autocast when `amp-dtype` is set.
    (let ((run (lambda ()
                 (cond
                   (step-fn
                    (let ((res (step-fn model bx by)))
                      (if (pair? res) res (list res #f))))
                   ((eq? loss-fn 'model-loss)
                    (list (model 'loss bx by) #f))
                   (else
                    (let* ((logits (model bx))
                           (loss   (loss-fn logits by))
                           (met    (if metric-fn (metric-fn logits by) #f)))
                      (list loss met)))))))
      (if amp-dtype
          (torch-autocast-call (%nn-autocast-device device) amp-dtype run)
          (run))))

  (method (ensure-loader data default-bs shuffle?)
    (if (%nn-loader-like? data)
        data
        (DataLoader (car data) (cadr data) 'batch-size default-bs 'shuffle shuffle?)))

  (method (flush-grad!)
    "Apply any pending accumulated gradients (when `grad-accum > 1` and a partial window remains)."
    (when (> accum-counter 0)
      (when grad-clip (clip-grad-norm! (model 'parameters) grad-clip))
      (opt 'step!)
      (opt 'zero-grad!)
      (setq accum-counter 0)
      (%nn-sync-device device))
    self)

  ;; ---- Core Step, Evaluate & Fit Loops ----

  (method (train-step! bx-in by-in)
    "Run a single mini-batch forward/backward step (with optional AMP autocast and `grad-accum`
gradient accumulation). Returns a stats dict."
    (let* ((t0     (time-ms))
           (moved  (self 'move-batch bx-in by-in))
           (bx     (car moved))
           (by     (cadr moved))
           (bs     (bx 'size 0)))
      (model 'train!)
      (when (= accum-counter 0)
        (opt 'zero-grad!))
      (let* ((lm        (self 'compute-loss-and-metric bx by))
             (loss      (car lm))
             (met       (cadr lm))
             (scaled    (if (> grad-accum 1) (loss 'div (* 1.0 grad-accum)) loss)))
        (scaled 'backward!)
        (setq accum-counter (+ accum-counter 1))
        (let* ((should-step? (>= accum-counter grad-accum))
               (cur-lr       (if (and should-step? scheduler)
                                 (if (is-a? scheduler CosineLRScheduler)
                                     (scheduler 'step! opt step)
                                     (let ((v (scheduler opt step)))
                                       (opt 'set-lr! v) v))
                                 (opt 'lr)))
               (gnorm        #f))
          (setq lr cur-lr)
          (when should-step?
            (when grad-clip
              (set! gnorm (clip-grad-norm! (model 'parameters) grad-clip)))
            (opt 'step!)
            (setq accum-counter 0))
          (%nn-sync-device device)
          (let* ((dt   (max 1e-6 (/ (- (time-ms) t0) 1000.0)))
                 (sps  (/ bs dt))
                 (lval (loss 'item)))
            (setq step (+ step 1)
                  last-train-loss lval
                  last-train-metric met
                  samples-per-sec (if (= samples-per-sec 0.0)
                                      sps
                                      (+ (* 0.85 samples-per-sec) (* 0.15 sps)))
                  train-loss-hist (append train-loss-hist (list lval))
                  lr-hist         (append lr-hist (list cur-lr)))
            (when met
              (setq train-metric-hist (append train-metric-hist (list met))))
            (let ((stats (make-dict)))
              (dict-set! stats 'step step)
              (dict-set! stats 'epoch epoch)
              (dict-set! stats 'loss lval)
              (dict-set! stats 'metric met)
              (dict-set! stats 'lr cur-lr)
              (dict-set! stats 'grad-norm gnorm)
              (dict-set! stats 'optimizer-stepped? should-step?)
              (dict-set! stats 'samples-per-sec samples-per-sec)
              (when on-step (on-step self stats))
              stats))))))

  (method (evaluate! val-data . rest)
    "Evaluate `model` on `val-data` (a `DataLoader` or `(list X Y)` pair), optional `[max-batches]`.
Returns `(list avg-loss avg-metric-or-#f)` and auto-saves best checkpoint if `checkpoint-dir` is set."
    (let* ((max-batches (if (pair? rest) (car rest) #f))
           (loader (self 'ensure-loader val-data 256 #f))
           (was-tr (field model 'training?)))
      (model 'eval!)
      (loader 'reset!)
      (let ((res
             (no-grad
               (let loop ((b-idx 0) (n-tot 0) (loss-sum 0.0) (met-sum 0.0) (has-met #f))
                 (let ((batch (if (and max-batches (>= b-idx max-batches))
                                  #f
                                  (loader 'next-batch!))))
                   (if (not batch)
                       (let ((avg-l (if (> n-tot 0) (/ loss-sum n-tot) 0.0))
                             (avg-m (if (and has-met (> n-tot 0)) (/ met-sum n-tot) #f)))
                         (list avg-l avg-m))
                       (let* ((moved (self 'move-batch (car batch) (cadr batch)))
                              (bx (car moved))
                              (by (cadr moved))
                              (bs (bx 'size 0))
                              (lm (self 'compute-loss-and-metric bx by))
                              (lv ((car lm) 'item))
                              (mv (cadr lm)))
                         (loop (+ b-idx 1)
                               (+ n-tot bs)
                               (+ loss-sum (* lv bs))
                               (if mv (+ met-sum (* mv bs)) met-sum)
                               (or has-met (not (not mv)))))))))))
        (when was-tr (model 'train!))
        (let ((vl (car res))
              (vm (cadr res)))
          (setq last-val-loss vl
                last-val-metric vm
                val-loss-hist (append val-loss-hist (list vl)))
          (when vm
            (setq val-metric-hist (append val-metric-hist (list vm)))
            (when (> vm best-val-metric) (setq best-val-metric vm)))
          (when (< vl best-val-loss)
            (setq best-val-loss vl)
            (when checkpoint-dir
              (self 'save-checkpoint! checkpoint-dir)))
          res))))

  (method (fit! train-data num-epochs . rest)
    "Train for `num-epochs` full epochs over `train-data` (`DataLoader` or `(list X Y)`).
Optional arg: `[val-data]`. Returns `(self 'history)`."
    (let* ((val-data (if (pair? rest) (car rest) #f))
           (loader   (self 'ensure-loader train-data 64 #t))
           (t-start  (time-ms)))
      (let ep-loop ((e 1))
        (when (<= e num-epochs)
          (setq epoch (+ epoch 1))
          (let ((ep-loss 0.0) (ep-met 0.0) (ep-n 0) (has-met #f))
            (loader 'for-each-batch
              (lambda (bx by)
                (let* ((bs (bx 'size 0))
                       (st (self 'train-step! bx by))
                       (lv (dict-ref st 'loss 0.0))
                       (mv (dict-ref st 'metric #f)))
                  (set! ep-n (+ ep-n bs))
                  (set! ep-loss (+ ep-loss (* lv bs)))
                  (when mv
                    (set! has-met #t)
                    (set! ep-met (+ ep-met (* mv bs))))
                  (when (and eval-every val-data (= (modulo step eval-every) 0))
                    (self 'evaluate! val-data))
                  (when (and log-every (> log-every 0) (= (modulo step log-every) 0))
                    (println (format "  [ep ~a | step ~a] loss=~a~a | lr=~a"
                                     epoch step
                                     (%nn-round-digits lv 4)
                                     (if mv (format " | metric=~a" (%nn-round-digits mv 2)) "")
                                     (%nn-round-digits (dict-ref st 'lr 0.0) 5)))))))
            (self 'flush-grad!)
            (let* ((avg-tr-l (if (> ep-n 0) (/ ep-loss ep-n) 0.0))
                   (avg-tr-m (if (and has-met (> ep-n 0)) (/ ep-met ep-n) #f))
                   (val-res  (if val-data (self 'evaluate! val-data) #f))
                   (elapsed  (/ (- (time-ms) t-start) 1000.0))
                   (ep-stats (make-dict)))
              (dict-set! ep-stats 'epoch epoch)
              (dict-set! ep-stats 'train-loss avg-tr-l)
              (dict-set! ep-stats 'train-metric avg-tr-m)
              (dict-set! ep-stats 'val-loss (if val-res (car val-res) #f))
              (dict-set! ep-stats 'val-metric (if val-res (cadr val-res) #f))
              (dict-set! ep-stats 'elapsed elapsed)
              (when log-every
                (println (format "Epoch ~a/~a | train-loss=~a~a~a | elapsed=~as"
                                 e num-epochs
                                 (%nn-round-digits avg-tr-l 4)
                                 (if avg-tr-m (format " train-met=~a" (%nn-round-digits avg-tr-m 2)) "")
                                 (if val-res
                                     (format " | val-loss=~a~a"
                                             (%nn-round-digits (car val-res) 4)
                                             (if (cadr val-res)
                                                 (format " val-met=~a" (%nn-round-digits (cadr val-res) 2))
                                                 ""))
                                     "")
                                 (%nn-round-digits elapsed 1))))
              (when on-epoch (on-epoch self ep-stats))))
          (ep-loop (+ e 1))))
      (self 'history)))

  (method (fit-steps! batch-fn num-steps . rest)
    "Train for `num-steps` mini-batch steps using 0-arg `batch-fn` returning `(list bx by)`.
Ideal for language models (`GPT`) and streaming datasets. Optional arg: `[val-data]`. Returns `(self 'history)`."
    (let ((val-data (if (pair? rest) (car rest) #f))
          (t-start  (time-ms)))
      (let loop ((i 0))
        (when (< i num-steps)
          (let* ((batch (batch-fn))
                 (st    (self 'train-step! (car batch) (cadr batch)))
                 (lv    (dict-ref st 'loss 0.0))
                 (mv    (dict-ref st 'metric #f)))
            (when (and eval-every val-data (= (modulo (+ i 1) eval-every) 0))
              (self 'evaluate! val-data))
            (when (and log-every (> log-every 0)
                       (or (= i 0) (= (modulo (+ i 1) log-every) 0) (= (+ i 1) num-steps)))
              (let ((elapsed (/ (- (time-ms) t-start) 1000.0)))
                (println (format "step ~a/~a | loss = ~a~a | lr = ~a | elapsed = ~as"
                                 (+ i 1) num-steps
                                 (%nn-round-digits lv 4)
                                 (if mv (format " | metric = ~a" (%nn-round-digits mv 2)) "")
                                 (%nn-round-digits (dict-ref st 'lr 0.0) 5)
                                 (%nn-round-digits elapsed 1))))))
          (loop (+ i 1))))
      (self 'history))))
