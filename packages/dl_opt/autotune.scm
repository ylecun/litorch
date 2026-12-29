;; ============================================================================
;; packages/dl_opt/autotune.scm — Hardware-Aware Model Auto-Tuner
;; ============================================================================
;;
;; Automatically discovers available hardware backends (CPU/oneDNN/OpenMP,
;; Intel Arc XPU, NVIDIA CUDA, Apple Silicon MPS, AOT Triton GPU kernels,
;; OpenXLA / PJRT whole-graph compilation, and OpenVINO NPU/GPU/CPU), benchmarks
;; safe candidate execution plans for training and/or inference, verifies
;; numerical accuracy against an FP32 reference, caches the winning plans on
;; disk (`build/autotune_cache/`), and returns drop-in optimized callable
;; wrappers (`AutoTunedTrain` & `AutoTunedInfer`).
;;
;; Usage:
;;   (import "nnlib")
;;   (import "dl_opt")
;;   (define tuned (auto-tune-model model sample-x 'mode 'both))
;;   (tuned 'report)
;;   (define train-mod (tuned 'train-model))
;;   (define infer-mod (tuned 'infer-model))
;;   (define y (infer-mod x))

(define *autotune-cache-dir* "build/autotune_cache"
  "Directory where `(auto-tune-model ...)` caches winning hardware plans per model signature.")

;; ==================== Hardware Introspection & Utilities ====================

(define (%at-parse-opts opts defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs opts))
      (when (pair? xs)
        (when (null? (cdr xs))
          (error "auto-tune-model: option missing value:" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define (%at-sync! dev)
  (cond ((eq? dev 'xpu)  (try (torch-xpu-synchronize!)  (catch _ #f)))
        ((eq? dev 'cuda) (try (torch-cuda-synchronize!) (catch _ #f)))
        ((eq? dev 'mps)  (try (torch-mps-synchronize!)  (catch _ #f)))
        (else #f)))

(define (%at-try-load-triton!)
  (try
    (begin
      (import "triton")
      (if (triton-available?) (triton-backend) #f))
    (catch _ #f)))

(define (%at-try-load-openvino!)
  (try
    (begin
      (import "openvino")
      (if (openvino-available?) (ov-devices) '()))
    (catch _ '())))

(define (%at-try-load-xla!)
  (try
    (begin
      (import "xla")
      (if (xla-available?) (xla-backend) #f))
    (catch _ #f)))

(define (autotune-hw-info)
  "Return a dict describing the host hardware & acceleration capabilities detected by `auto-tune-model`."
  (let* ((devs      (torch-devices))
         (def-dev   (torch-default-device))
         (tr-back   (%at-try-load-triton!))
         (ov-devs   (%at-try-load-openvino!))
         (xla-back  (%at-try-load-xla!))
         (d         (make-dict)))
    (dict-set! d 'platform   (os-platform))
    (dict-set! d 'torch      (torch-version))
    (dict-set! d 'devices    devs)
    (dict-set! d 'gpu-device (if (eq? def-dev 'cpu) #f def-dev))
    (dict-set! d 'threads    (torch-num-threads))
    (dict-set! d 'mkldnn?    (torch-mkldnn-available?))
    (dict-set! d 'openmp?    (torch-openmp-available?))
    (dict-set! d 'triton     tr-back)
    (dict-set! d 'fp8?       (try (torch-fp8-available?) (catch _ #f)))
    (dict-set! d 'cuda-cap   (try (torch-cuda-capability) (catch _ '())))
    (dict-set! d 'ov-devices ov-devs)
    (dict-set! d 'xla        xla-back)
    (when (eq? def-dev 'cuda)
      (try (torch-enable-hopper-sdp! #t) (catch _ #f)))
    d))

(define (%at-fmt2 x) (/ (round (* x 100.0)) 100.0))
(define (%at-fmt1 x) (/ (round (* x 10.0)) 10.0))

(define (%at-sort-nums xs)
  ;; Insertion sort for small timing lists
  (let loop ((rem xs) (sorted '()))
    (if (null? rem)
        sorted
        (let ((v (car rem)))
          (let ins ((s sorted) (acc '()))
            (cond ((null? s) (loop (cdr rem) (reverse (cons v acc))))
                  ((<= v (car s)) (loop (cdr rem) (append (reverse acc) (cons v s))))
                  (else (ins (cdr s) (cons (car s) acc)))))))))

(define (%at-median xs)
  (let* ((s (if (null? xs) '(0.0) (%at-sort-nums xs)))
         (n (length s))
         (m (quotient n 2)))
    (if (= (modulo n 2) 1)
        (list-ref s m)
        (* 0.5 (+ (list-ref s (- m 1)) (list-ref s m))))))

(define (%at-bench-median-ms dev warmup iters thunk)
  (for (_ 0 warmup) (thunk))
  (%at-sync! dev)
  (let ((samples '()))
    (for (_ 0 iters)
      (let ((t0 (time-ms)))
        (thunk)
        (%at-sync! dev)
        (set! samples (cons (- (time-ms) t0) samples))))
    (%at-median samples)))

(define (%at-snapshot-state model)
  "Snapshot all parameters and buffers of `model` as cloned CPU tensors."
  (let ((sd  (model 'state-dict))
        (out (make-dict)))
    (for-each (lambda (k)
                (let ((t (dict-ref sd k)))
                  (dict-set! out k (((t 'detach) 'to 'cpu) 'clone))))
              (dict-keys sd))
    out))

(define (%at-restore-state! model snap)
  (try (nn-enable-fp8! #f) (catch _ #f))
  (when (and (instance? model)
             (any (lambda (p) (not (eq? (p 'dtype) 'float32))) (model 'parameters))
             (every (lambda (k) (not (memq ((dict-ref snap k) 'dtype) '(bfloat16 float16))))
                    (dict-keys snap)))
    (try (model 'to-dtype! 'float32) (catch _ #f)))
  (model 'load-state-dict! snap 'strict #f)
  (model 'zero-grad!)
  model)

(define (%at-model-signature model sample-x)
  "Compute a deterministic structural signature string for `(model, sample-x)`."
  (let* ((cname (if (instance? model) (symbol->string (class-name (class-of model))) "fn"))
         (sd    (if (instance? model) (model 'state-dict) (make-dict)))
         (keys  (let loop ((ks (dict-keys sd)) (acc '()))
                  (if (null? ks)
                      acc
                      (let ((k (car ks)))
                        (let ins ((s acc) (pre '()))
                          (cond ((null? s) (loop (cdr ks) (reverse (cons k pre))))
                                ((string<? k (car s)) (loop (cdr ks) (append (reverse pre) (cons k s))))
                                (else (ins (cdr s) (cons (car s) pre)))))))))
         (parts (map (lambda (k)
                       (let ((t (dict-ref sd k)))
                         (format "~a:~a" k (t 'shape))))
                     keys)))
    (format "~a|in=~a:~a|~a"
            cname (sample-x 'shape) (sample-x 'dtype)
            (string-join parts ";"))))

(define (%at-hw-fingerprint hw)
  (format "~a|~a|~a|thr=~a|tr=~a|fp8=~a|cap=~a|ov=~a|xla=~a"
          (dict-ref hw 'platform)
          (dict-ref hw 'torch)
          (dict-ref hw 'devices)
          (dict-ref hw 'threads)
          (dict-ref hw 'triton)
          (dict-ref hw 'fp8? #f)
          (dict-ref hw 'cuda-cap '())
          (dict-ref hw 'ov-devices)
          (dict-ref hw 'xla #f)))

(define (%at-tensor-max-abs-err ref cand)
  "Compute scale-normalized max error `max(|ref - cand|) / max(1.0, max(|ref|))` so deep
networks whose output logits exceed 1.0 are judged consistently across scales."
  (no-grad
    (let* ((a     ((ref  'detach) 'to 'cpu 'float32))
           (b     ((cand 'detach) 'to 'cpu 'float32))
           (scale (max 1.0 (((abs a) 'max) 'item)))
           (diff  (/ (abs (- a b)) scale))
           (mx    ((diff 'max) 'item))
           ;; NaN check: NaN != NaN
           (finite? (and (= mx mx) (< mx 1e30))))
      (if finite? mx 1e30))))

(define (%at-move-input x dev . rest)
  (let* ((live-dt (if (pair? rest) (car rest) #f))
         (x1      (if (eq? (x 'device) dev) x (x 'to dev))))
    (if (and live-dt
             (memq (x1 'dtype) '(float32 float64 float16 bfloat16))
             (not (eq? (x1 'dtype) live-dt)))
        (x1 'to live-dt)
        x1)))

;; ==================== Recursive Inference Graph Folding ====================

(define (fold-model-for-inference model)
  "Return an inference-optimized copy/view of `model` when foldable (e.g. `Sequential` with
adjacent `Conv2d` + `BatchNorm2d` folded and `Dropout`/`Identity` stripped). For non-`Sequential`
modules, returns `model` unchanged (in `eval!` mode)."
  (model 'eval!)
  (if (and (instance? model) (eq? (class-name (class-of model)) 'Sequential))
      (let ((folded (optimize-sequential model)))
        (folded 'eval!)
        folded)
      model))

;; ==================== Persistent Plan Cache ====================

(define (%at-cache-path cache-dir cache-key)
  (format "~a/plan_~a.scm" cache-dir cache-key))

(define (%at-plan->alist p)
  (if (not p)
      #f
      (list (cons 'name        (dict-ref p 'name ""))
            (cons 'backend     (dict-ref p 'backend 'torch))
            (cons 'device      (dict-ref p 'device 'cpu))
            (cons 'amp-dtype   (dict-ref p 'amp-dtype #f))
            (cons 'live-dtype  (dict-ref p 'live-dtype #f))
            (cons 'fp8?        (dict-ref p 'fp8? #f))
            (cons 'triton?     (dict-ref p 'triton? #f))
            (cons 'fold?       (dict-ref p 'fold? #f))
            (cons 'cuda-graph? (dict-ref p 'cuda-graph? #f))
            (cons 'ov-device   (dict-ref p 'ov-device #f))
            (cons 'ov-fp16?    (dict-ref p 'ov-fp16? #f))
            (cons 'xla-backend (dict-ref p 'xla-backend #f))
            (cons 'ms          (dict-ref p 'ms 0.0))
            (cons 'speedup     (dict-ref p 'speedup 1.0))
            (cons 'max-err     (dict-ref p 'max-err 0.0))
            (cons 'status      (dict-ref p 'status 'ok)))))

(define (%at-alist->plan al)
  (if (not al)
      #f
      (let ((d (make-dict)))
        (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) al)
        d)))

(define (%at-save-cache! cache-dir cache-key train-plan infer-plan train-cands infer-cands)
  (try
    (begin
      (mkdir-p cache-dir)
      (let ((data (list (cons 'version 1)
                        (cons 'train-plan (%at-plan->alist train-plan))
                        (cons 'infer-plan (%at-plan->alist infer-plan))
                        (cons 'train-candidates (map %at-plan->alist train-cands))
                        (cons 'infer-candidates (map %at-plan->alist infer-cands)))))
        (write-file (%at-cache-path cache-dir cache-key)
                    (format "~s\n" data))))
    (catch _ #f)))

(define (%at-load-cache cache-dir cache-key)
  (let ((path (%at-cache-path cache-dir cache-key)))
    (if (not (file-exists? path))
        #f
        (try
          (let ((forms (read-all-string (read-file path))))
            (if (and (pair? forms) (list? (car forms)))
                (car forms)
                #f))
          (catch _ #f)))))

(define (autotune-clear-cache! . rest)
  "Remove all cached model auto-tune plans in `*autotune-cache-dir*` (or optional `dir`)."
  (let ((dir (if (pair? rest) (car rest) *autotune-cache-dir*)))
    (when (file-exists? dir)
      (remove-path! dir))
    #t))

;; ==================== Optimized Callable Model Wrappers ====================

(define-class AutoTunedTrain ()
  "Drop-in hardware-optimized training wrapper produced by `(auto-tune-model ...)`.
Automatically manages device placement, Automatic Mixed Precision (`with-autocast`),
AOT Triton GPU dispatch (`nn-enable-triton!`), CUDA Graphs, or whole-graph OpenXLA / PJRT
compilation (`xla-compile-module`).

Usage:
  (define tm (tuned 'train-model))
  (define opt (tm 'make-optimizer 'type 'adamw 'lr 3e-4))
  (tm 'step! opt x y (lambda (out tgt) (nn-cross-entropy out tgt)))
  ;; Or when XLA backend wins, run 100% fused on-device XLA SGD steps:
  (tm 'xla-step! x y 1e-3)"
  (fields model plan-dict backend device amp-dtype live-dtype fp8? triton? cuda-graph?
          xla-mod xla-ag
          step-graph-fn step-graph-opt step-graph-clip step-graph-loss)

  (constructor (mod plan)
    (let ((bk  (dict-ref plan 'backend 'torch))
          (dev (dict-ref plan 'device 'cpu))
          (amp (dict-ref plan 'amp-dtype #f))
          (ldt (dict-ref plan 'live-dtype #f))
          (fp8 (dict-ref plan 'fp8? #f))
          (tri (dict-ref plan 'triton? #f))
          (cg  (dict-ref plan 'cuda-graph? #f)))
      (setq model           mod
            plan-dict       plan
            backend         bk
            device          dev
            amp-dtype       amp
            live-dtype      ldt
            fp8?            fp8
            triton?         tri
            cuda-graph?     cg
            xla-mod         #f
            xla-ag          #f
            step-graph-fn   #f
            step-graph-opt  #f
            step-graph-clip #f
            step-graph-loss #f)
      (if (eq? bk 'xla)
          (begin
            (import "xla")
            (model 'train!)
            (model 'to! 'cpu)
            (when ldt
              (try (model 'to-dtype! ldt) (catch _ #f)))
            (setq xla-mod (xla-compile-module model 'name "autotuned_xla_train"))
            (xla-mod 'ensure-buffers!))
          (begin
            (when (eq? dev 'cuda)
              (try (torch-enable-hopper-sdp! #t) (catch _ #f)))
            (model 'train!)
            (model 'to! dev)
            (when ldt
              (try (model 'to-dtype! ldt) (catch _ #f)))
            (try (nn-enable-triton! (if tri #t #f)) (catch _ #f))
            (try (nn-enable-fp8! (if fp8 #t #f)) (catch _ #f))))))

  (method (model)       "Return underlying `nnlib` `Module` (on winning device)." model)
  (method (plan)        "Return winning training plan dict." plan-dict)
  (method (backend)     "Return winning training backend (`'torch` or `'xla`)." backend)
  (method (xla-module)  "Return compiled `XlaModule` when `backend` is `'xla` (or `#f`)." xla-mod)
  (method (device)      "Return winning training device symbol." device)
  (method (amp-dtype)   "Return winning AMP dtype (`'bfloat16`, `'float16`, or `#f`)." amp-dtype)
  (method (live-dtype)  "Return live parameter dtype (`'bfloat16` with C++ FP32 master weights, or `#f`)." live-dtype)
  (method (fp8?)        "Return `#t` if Hopper/Ada FP8 Tensor-Core `Linear` GEMMs are enabled." fp8?)
  (method (triton?)     "Return `#t` if AOT Triton dispatch is enabled for this plan." triton?)
  (method (cuda-graph?) "Return `#t` if CUDA Graph capture/replay is enabled for this plan." cuda-graph?)
  (method (parameters) "Return trainable parameter list of underlying model." (model 'parameters))
  (method (train!)    (model 'train!) self)
  (method (eval!)     (model 'eval!) self)

  (method (sync-weights!)
    "Upload current `model` PyTorch parameters to persistent PJRT buffers (when `backend` is `'xla`)."
    (when xla-mod (xla-mod 'sync-weights!))
    self)

  (method (push-weights!)
    "Copy persistent PJRT buffers back into `model`'s live PyTorch parameters (when `backend` is `'xla`)."
    (when xla-mod (xla-mod 'push-weights!))
    model)

  (method (make-optimizer . opts)
    "Create an optimizer bound to `(model 'parameters)` on the winning device.
Options: `'type 'adamw|'adam|'sgd` (default `'adamw`), `'lr 1e-3`, `'weight-decay 0.01`, `'momentum 0.9`."
    (let* ((cfg (%at-parse-opts opts '((type . adamw) (lr . 1e-3) (weight-decay . 0.01) (momentum . 0.9))))
           (typ (dict-ref cfg 'type 'adamw))
           (lr  (dict-ref cfg 'lr 1e-3))
           (wd  (dict-ref cfg 'weight-decay 0.01))
           (mom (dict-ref cfg 'momentum 0.9))
           (ps  (model 'parameters)))
      (cond ((eq? typ 'sgd)  (optim-sgd ps lr mom wd))
            ((eq? typ 'adam) (optim-adam ps lr 0.9 0.999 1e-8 wd))
            (else            (optim-adamw ps lr 0.9 0.999 1e-8 wd)))))

  (method (forward x)
    "Run forward pass using winning backend, device, Triton/FP8 mode, and AMP precision."
    (if (eq? backend 'xla)
        (if (integer? x)
            (xla-mod x)
            (begin
              (unless xla-ag (setq xla-ag (xla-mod 'autograd)))
              (xla-ag (%at-move-input x 'cpu live-dtype))))
        (begin
          (model 'train!)
          (when (and (has-field? model 'device) (not (eq? (field model 'device) device)))
            (model 'to! device))
          (try (nn-enable-triton! (if triton? #t #f)) (catch _ #f))
          (try (nn-enable-fp8! (if fp8? #t #f)) (catch _ #f))
          (let ((xd (%at-move-input x device live-dtype)))
            (if amp-dtype
                (with-autocast device amp-dtype (model 'forward xd))
                (model 'forward xd))))))

  (method (call x)
    "Callable shorthand for `(tm 'forward x)`."
    (self 'forward x))

  (method (xla-step! x target lr . rest)
    "Run a 100% on-device fused XLA forward + loss + reverse-mode AD + SGD step (requires `'xla` backend)."
    (unless xla-mod
      (error "AutoTunedTrain.xla-step!: winning training plan is not XLA (backend is" backend ")"))
    (let ((xi (if (integer? x) x (%at-move-input x 'cpu live-dtype)))
          (yi (if (integer? target) target (%at-move-input target 'cpu live-dtype))))
      (if (pair? rest)
          (xla-mod 'train-step! xi yi lr (car rest))
          (xla-mod 'train-step! xi yi lr))))

  (method (step-tensor! opt x y loss-fn . opts)
    "Execute one complete optimized training step and return the loss Tensor without host sync
(capturing and replaying a full `at::cuda::CUDAGraph` when `cuda-graph?` is active, or
running compiled whole-graph OpenXLA when `backend` is `'xla`!).
Pass `'loss` as `loss-fn` to invoke `(model 'loss x y)` directly (e.g. chunked `GPT.loss` without
materializing full `[B*T, V]` logits!)."
    (let* ((cfg  (%at-parse-opts opts '((grad-clip . #f))))
           (clip (dict-ref cfg 'grad-clip #f)))
      (if (eq? backend 'xla)
          (if (number? opt)
              ;; Numeric `opt` = learning rate for 100% fused on-device XLA SGD step
              (let* ((xi   (if (integer? x) x (%at-move-input x 'cpu live-dtype)))
                     (yi   (if (integer? y) y (%at-move-input y 'cpu live-dtype)))
                     (lval (if (and loss-fn (procedure? loss-fn))
                               (xla-mod 'train-step! xi yi opt loss-fn)
                               (xla-mod 'train-step! xi yi opt))))
                (tensor lval 'dtype 'float32))
              ;; Standard PyTorch optimizer + arbitrary PyTorch loss-fn via XLA autograd bridge
              (let* ((xd (%at-move-input x 'cpu live-dtype))
                     (yd (if (tensor? y) (%at-move-input y 'cpu) y)))
                (unless xla-ag (setq xla-ag (xla-mod 'autograd)))
                (opt 'zero-grad!)
                (let ((loss (if (eq? loss-fn 'loss)
                                (model 'loss xd yd)
                                (loss-fn (xla-ag xd) yd))))
                  (loss 'backward!)
                  (when clip
                    (clip-grad-norm! (model 'parameters) clip #f))
                  (opt 'step!)
                  (xla-mod 'sync-weights!)
                  loss)))
          (let* ((xd   (%at-move-input x device live-dtype))
                 (yd   (if (tensor? y) (%at-move-input y device) y))
                 (eval-loss (lambda (bx by)
                              (if (eq? loss-fn 'loss)
                                  (model 'loss bx by)
                                  (loss-fn (model 'forward bx) by)))))
            (model 'train!)
            (when (and (has-field? model 'device) (not (eq? (field model 'device) device)))
              (model 'to! device))
            (try (nn-enable-triton! (if triton? #t #f)) (catch _ #f))
            (try (nn-enable-fp8! (if fp8? #t #f)) (catch _ #f))
            (if (and cuda-graph? (tensor? yd))
                (begin
                  (unless (and step-graph-fn
                               (eq? step-graph-opt opt)
                               (equal? step-graph-clip clip)
                               (eq? step-graph-loss loss-fn))
                    (let ((ps (model 'parameters)))
                      (setq step-graph-opt  opt
                            step-graph-clip clip
                            step-graph-loss loss-fn
                            step-graph-fn
                            (torch-make-cuda-graph
                              (lambda (bx by)
                                (opt 'zero-grad!)
                                (let ((loss (if amp-dtype
                                                (with-autocast device amp-dtype
                                                  (eval-loss bx by))
                                                (eval-loss bx by))))
                                  (loss 'backward!)
                                  (when clip
                                    (clip-grad-norm! ps clip #f))
                                  (opt 'step!)
                                  loss))
                              'warmup 2
                              'params ps
                              'optimizer opt))))
                  (step-graph-fn xd yd))
                (begin
                  (opt 'zero-grad!)
                  (let ((loss (if amp-dtype
                                  (with-autocast device amp-dtype
                                    (eval-loss xd yd))
                                  (eval-loss xd yd))))
                    (loss 'backward!)
                    (when clip
                      (clip-grad-norm! (model 'parameters) clip #f))
                    (opt 'step!)
                    loss)))))))

  (method (step! opt x y loss-fn . opts)
    "Execute one complete optimized training step (`zero-grad!`, AMP+Triton+FP8 or XLA forward & loss,
`backward!`, optional `'grad-clip`, `opt 'step!`) and return the scalar float loss."
    ((apply send self 'step-tensor! opt x y loss-fn opts) 'item))

  (method (summary)
    (format "AutoTunedTrain[~a | backend=~a | dev=~a | amp=~a~a~a | triton=~a | graph=~a | ~a ms (~ax)]"
            (dict-ref plan-dict 'name) backend device amp-dtype
            (if live-dtype (format "/live:~a" live-dtype) "")
            (if fp8? "/fp8" "")
            triton? cuda-graph?
            (%at-fmt2 (dict-ref plan-dict 'ms 0.0))
            (%at-fmt2 (dict-ref plan-dict 'speedup 1.0)))))

(define-class AutoTunedInfer ()
  "Drop-in hardware-optimized inference wrapper produced by `(auto-tune-model ...)`.
Transparently dispatches to:
  - an ahead-of-time compiled OpenXLA / PJRT `XlaModule` (persistent device weight buffers),
  - an ahead-of-time compiled OpenVINO `OVModel` (`\"NPU\"` / `\"GPU\"` / `\"CPU\"`), or
  - an eval-mode (optionally Conv+BN folded) PyTorch `Module` under `(no-grad ...)`
    with winning device, AMP precision, CUDA Graphs, and AOT Triton dispatch.

Usage:
  (define im (tuned 'infer-model))
  (define out (im x))"
  (fields runner graph-runner plan-dict backend device amp-dtype live-dtype fp8?
          triton? cuda-graph? ov-device sample-shape allow-live-cast?)

  (constructor (mod plan in-shape . rest)
    (let ((allow-cast? (if (pair? rest) (car rest) #t)))
      (setq plan-dict        plan
            backend          (dict-ref plan 'backend 'torch)
            device           (dict-ref plan 'device 'cpu)
            amp-dtype        (dict-ref plan 'amp-dtype #f)
            live-dtype       (dict-ref plan 'live-dtype #f)
            fp8?             (dict-ref plan 'fp8? #f)
            triton?          (dict-ref plan 'triton? #f)
            cuda-graph?      (dict-ref plan 'cuda-graph? #f)
            ov-device        (dict-ref plan 'ov-device #f)
            sample-shape     in-shape
            allow-live-cast? allow-cast?
            graph-runner     #f)
      (when (eq? device 'cuda)
        (try (torch-enable-hopper-sdp! #t) (catch _ #f)))
      (self 'sync-weights! mod)))

  (method (sync-weights! mod)
    "Rebuild/refresh the inference runner from `mod`'s current trained weights (useful after training
when deploying a folded `Sequential` or compiled OpenVINO `OVModel`)."
    (let ((fld  (dict-ref plan-dict 'fold? #f))
          (ov16 (dict-ref plan-dict 'ov-fp16? #f)))
      (cond
        ((eq? backend 'openvino)
         (import "openvino")
         (let* ((orig-dev (if (has-field? mod 'device) (field mod 'device) 'cpu))
                (orig-tr? (if (has-field? mod 'training?) (field mod 'training?) #f))
                (m0       (if fld (fold-model-for-inference mod) (begin (mod 'eval!) mod))))
           (m0 'to! 'cpu)
           (setq runner (ov-export-module m0 sample-shape
                                          'device ov-device
                                          'fp16?  ov16
                                          'name   "autotuned_infer")
                 graph-runner #f)
           (when (eq? m0 mod)
             (mod 'to! orig-dev)
             (if orig-tr? (mod 'train!) (mod 'eval!)))))
        ((eq? backend 'xla)
         (import "xla")
         (let* ((orig-dev (if (has-field? mod 'device) (field mod 'device) 'cpu))
                (orig-tr? (if (has-field? mod 'training?) (field mod 'training?) #f))
                (snap0    (if (and live-dtype (not fld)) (%at-snapshot-state mod) #f))
                (m0       (if fld (fold-model-for-inference mod) (begin (mod 'eval!) mod))))
           (m0 'to! 'cpu)
           (when live-dtype
             (try (m0 'to-dtype! live-dtype) (catch _ #f)))
           (let ((xm (xla-compile-module m0 'name "autotuned_xla_infer")))
             (xm 'ensure-buffers!)
             (setq runner xm
                   graph-runner #f))
           (when (eq? m0 mod)
             (when snap0 (%at-restore-state! mod snap0))
             (mod 'to! orig-dev)
             (if orig-tr? (mod 'train!) (mod 'eval!)))))
        (else
         (let ((m0 (if fld (fold-model-for-inference mod) (begin (mod 'eval!) mod))))
           (m0 'to! device)
           (when (and live-dtype (or allow-live-cast? (not (eq? m0 mod))))
             (try (m0 'to-dtype! live-dtype) (catch _ #f)))
           (m0 'eval!)
           (setq runner m0
                 graph-runner
                 (if cuda-graph?
                     (torch-make-cuda-graph
                       (lambda (bx)
                         (m0 'eval!)
                         (try (nn-enable-triton! (if triton? #t #f)) (catch _ #f))
                         (try (nn-enable-fp8! (if fp8? #t #f)) (catch _ #f))
                         (no-grad
                           (if amp-dtype
                               (with-autocast device amp-dtype (m0 'forward bx))
                               (m0 'forward bx))))
                       'warmup 2)
                     #f))))))
    self)

  (method (model)       "Return underlying compiled `XlaModule`, `OVModel`, or eval-mode `Module`." runner)
  (method (plan)        "Return winning inference plan dict." plan-dict)
  (method (backend)     "Return `'xla`, `'openvino`, or `'torch`." backend)
  (method (device)      "Return target device symbol/string." (if (eq? backend 'openvino) ov-device device))
  (method (amp-dtype)   "Return inference AMP dtype (`'bfloat16`, `'float16`, or `#f`)." amp-dtype)
  (method (live-dtype)  "Return live inference weight dtype (`'bfloat16` or `#f`)." live-dtype)
  (method (fp8?)        "Return `#t` if Hopper/Ada FP8 Tensor-Core `Linear` GEMMs are enabled." fp8?)
  (method (triton?)     "Return `#t` if AOT Triton dispatch is enabled." triton?)
  (method (cuda-graph?) "Return `#t` if CUDA Graph replay is enabled." cuda-graph?)

  (method (forward x)
    "Run optimized inference under `(no-grad ...)` on input tensor `x` (or persistent PJRT buffer handle when `backend` is `'xla`)."
    (cond
      ((eq? backend 'openvino)
       (runner (%at-move-input x 'cpu)))
      ((eq? backend 'xla)
       (if (integer? x)
           (runner x)
           (runner (%at-move-input x 'cpu live-dtype))))
      (else
       (let* ((eff-live (and live-dtype (or allow-live-cast? (not (eq? runner #f))) live-dtype))
              (xd       (%at-move-input x device (and allow-live-cast? eff-live))))
         (if graph-runner
             (graph-runner xd)
             (begin
               (runner 'eval!)
               (when (and (has-field? runner 'device) (not (eq? (field runner 'device) device)))
                 (runner 'to! device))
               (try (nn-enable-triton! (if triton? #t #f)) (catch _ #f))
               (try (nn-enable-fp8! (if fp8? #t #f)) (catch _ #f))
               (no-grad
                 (if amp-dtype
                     (with-autocast device amp-dtype (runner 'forward xd))
                     (runner 'forward xd)))))))))

  (method (call x)
    "Callable shorthand: `(infer-mod x)` runs `(infer-mod 'forward x)`."
    (self 'forward x))

  (method (summary)
    (format "AutoTunedInfer[~a | backend=~a | dev=~a | amp=~a~a~a | triton=~a | graph=~a | ~a ms (~ax)]"
            (dict-ref plan-dict 'name) backend (self 'device) amp-dtype
            (if live-dtype (format "/live:~a" live-dtype) "")
            (if fp8? "/fp8" "")
            triton? cuda-graph?
            (%at-fmt2 (dict-ref plan-dict 'ms 0.0))
            (%at-fmt2 (dict-ref plan-dict 'speedup 1.0)))))

;; ==================== AutoTuneResult Container & Report ====================

(define-class AutoTuneResult ()
  "Result bundle returned by `(auto-tune-model ...)`, holding optimized training and/or
inference wrappers plus the full ranked benchmark leaderboard."
  (fields train-wrap infer-wrap train-plan-dict infer-plan-dict
          train-cands infer-cands hw-dict cache-hit? cache-key model-sig)

  (constructor (tw iw tp ip tc ic hw hit? ckey msig)
    (setq train-wrap      tw
          infer-wrap      iw
          train-plan-dict tp
          infer-plan-dict ip
          train-cands     tc
          infer-cands     ic
          hw-dict         hw
          cache-hit?      hit?
          cache-key       ckey
          model-sig       msig))

  (method (train-model)      "Return `AutoTunedTrain` wrapper (or `#f` if `'mode 'infer`)." train-wrap)
  (method (infer-model)      "Return `AutoTunedInfer` wrapper (or `#f` if `'mode 'train`)." infer-wrap)
  (method (train-plan)       "Return winning training plan dict (or `#f`)." train-plan-dict)
  (method (infer-plan)       "Return winning inference plan dict (or `#f`)." infer-plan-dict)
  (method (train-candidates) "Return ranked list of all training candidate dicts." train-cands)
  (method (infer-candidates) "Return ranked list of all inference candidate dicts." infer-cands)
  (method (hw-info)          "Return detected hardware info dict." hw-dict)
  (method (cache-hit?)       "Return `#t` if loaded from disk cache." cache-hit?)
  (method (cache-key)        "Return content-hashed cache key string." cache-key)

  (method (report)
    "Print a formatted leaderboard table of all benchmarked training and inference plans."
    (println "================================================================================")
    (println (format "LiTorch Model Auto-Tune Report~a" (if cache-hit? " [CACHE HIT]" "")))
    (println (format "Hardware: ~a | PyTorch ~a | Devices: ~a | Triton: ~a | OpenVINO: ~a | XLA: ~a"
                     (dict-ref hw-dict 'platform)
                     (dict-ref hw-dict 'torch)
                     (dict-ref hw-dict 'devices)
                     (dict-ref hw-dict 'triton)
                     (dict-ref hw-dict 'ov-devices)
                     (dict-ref hw-dict 'xla #f)))
    (println "================================================================================")
    (define (pad-right s w)
      (let loop ((cur s))
        (if (>= (string-length cur) w) (substring cur 0 w) (loop (string-append cur " ")))))
    (define (pad-left s w)
      (let loop ((cur s))
        (if (>= (string-length cur) w) cur (loop (string-append " " cur)))))
    (define (print-table title cands winner)
      (when (pair? cands)
        (println (format "\n[~a]" title))
        (println "  Candidate                     |   Latency  | Speedup |  MaxErr  | Status")
        (println "  ------------------------------+------------+---------+----------+-----------")
        (let ((wname (if winner (dict-ref winner 'name "") "")))
          (for-each
            (lambda (c)
              (let* ((nm   (pad-right (dict-ref c 'name "") 29))
                     (st   (dict-ref c 'status 'ok))
                     (ms   (dict-ref c 'ms 0.0))
                     (sp   (dict-ref c 'speedup 0.0))
                     (err  (dict-ref c 'max-err 0.0))
                     (tag  (cond ((string=? (dict-ref c 'name "") wname) "WINNER")
                                 ((eq? st 'ok) "ok")
                                 (else (format "~a" st)))))
                (if (eq? st 'ok)
                    (println (format "  ~a | ~a | ~a | ~a | ~a"
                                     nm
                                     (pad-left (format "~a ms" (%at-fmt2 ms)) 10)
                                     (pad-left (format "~ax" (%at-fmt2 sp)) 7)
                                     (pad-left (if (< err 1e-5) "0.0" (format "~a" (%at-fmt2 err))) 8)
                                     tag))
                    (println (format "  ~a |     --     |   --    |    --    | ~a" nm tag)))))
            cands))))
    (print-table "TRAINING PLANS"  train-cands train-plan-dict)
    (print-table "INFERENCE PLANS" infer-cands infer-plan-dict)
    (when train-wrap (println (format "\nSelected Train : ~a" (train-wrap 'summary))))
    (when infer-wrap (println (format "Selected Infer : ~a" (infer-wrap 'summary))))
    (println "================================================================================")
    self))

;; ==================== Candidate Benchmarking Engine ====================

(define (%at-sort-candidates cands)
  ;; Sort ok candidates by ascending `ms`, followed by non-ok candidates
  (let* ((oks  (filter (lambda (c) (eq? (dict-ref c 'status) 'ok)) cands))
         (bads (filter (lambda (c) (not (eq? (dict-ref c 'status) 'ok))) cands))
         (sorted-oks
           (let loop ((rem oks) (acc '()))
             (if (null? rem)
                 acc
                 (let* ((c  (car rem))
                        (ms (dict-ref c 'ms 1e30)))
                   (let ins ((s acc) (pre '()))
                     (cond ((null? s) (loop (cdr rem) (reverse (cons c pre))))
                           ((<= ms (dict-ref (car s) 'ms 1e30))
                            (loop (cdr rem) (append (reverse pre) (cons c s))))
                           (else (ins (cdr s) (cons (car s) pre))))))))))
    (append sorted-oks bads)))

(define (%at-make-cand name backend device amp-dtype triton? fold? ov-device ov-fp16? . rest)
  (let ((d    (make-dict))
        (cg?  (if (>= (length rest) 1) (car rest) #f))
        (ldt  (if (>= (length rest) 2) (cadr rest) #f))
        (fp8? (if (>= (length rest) 3) (caddr rest) #f)))
    (dict-set! d 'name        name)
    (dict-set! d 'backend     backend)
    (dict-set! d 'device      device)
    (dict-set! d 'amp-dtype   amp-dtype)
    (dict-set! d 'live-dtype  ldt)
    (dict-set! d 'fp8?        fp8?)
    (dict-set! d 'triton?     triton?)
    (dict-set! d 'fold?       fold?)
    (dict-set! d 'cuda-graph? cg?)
    (dict-set! d 'ov-device   ov-device)
    (dict-set! d 'ov-fp16?    ov-fp16?)
    (dict-set! d 'xla-backend (if (eq? backend 'xla) device #f))
    (dict-set! d 'ms          0.0)
    (dict-set! d 'speedup     1.0)
    (dict-set! d 'max-err     0.0)
    (dict-set! d 'status      'pending)
    d))

(define (%at-build-train-candidates hw use-triton? use-fp16? use-cuda-graph? use-fp8? use-xla?)
  (let* ((gpu  (dict-ref hw 'gpu-device #f))
         (tri  (and use-triton? (dict-ref hw 'triton #f)))
         (cg   (and use-cuda-graph? (eq? gpu 'cuda)
                    (try (torch-cuda-graphs-available?) (catch _ #f))))
         (fp8  (and use-fp8? tri (eq? gpu 'cuda) (dict-ref hw 'fp8? #f)))
         (xlab (and (not (eq? use-xla? #f)) (dict-ref hw 'xla #f)))
         (cands (list (%at-make-cand "cpu-fp32" 'torch 'cpu #f #f #f #f #f #f))))
    (when gpu
      (let ((gs (symbol->string gpu)))
        (set! cands (append cands (list (%at-make-cand (string-append gs "-fp32") 'torch gpu #f #f #f #f #f #f))))
        (when cg
          (set! cands (append cands (list (%at-make-cand (string-append gs "-fp32-graph") 'torch gpu #f #f #f #f #f #t)))))
        (when tri
          (set! cands (append cands (list (%at-make-cand (string-append gs "-fp32-triton") 'torch gpu #f #t #f #f #f #f))))
          (when cg
            (set! cands (append cands (list (%at-make-cand (string-append gs "-fp32-triton-graph") 'torch gpu #f #t #f #f #f #t))))))
        ;; AMP bfloat16 (FP32 module weights + autocast)
        (set! cands (append cands (list (%at-make-cand (string-append gs "-amp-bf16") 'torch gpu 'bfloat16 #f #f #f #f #f))))
        (when cg
          (set! cands (append cands (list (%at-make-cand (string-append gs "-amp-bf16-graph") 'torch gpu 'bfloat16 #f #f #f #f #t)))))
        (when tri
          (set! cands (append cands (list (%at-make-cand (string-append gs "-amp-bf16-triton") 'torch gpu 'bfloat16 #t #f #f #f #f))))
          (when cg
            (set! cands (append cands (list (%at-make-cand (string-append gs "-amp-bf16-triton-graph") 'torch gpu 'bfloat16 #t #f #f #f #t))))))
        ;; Stage 2: Native BF16 live weights + C++ FP32 master-weight AdamW (zero per-step weight casts!)
        (set! cands (append cands (list (%at-make-cand (string-append gs "-bf16" (if tri "-triton" ""))
                                                       'torch gpu 'bfloat16 (not (not tri)) #f #f #f #f 'bfloat16 #f))))
        (when cg
          (set! cands (append cands (list (%at-make-cand (string-append gs "-bf16" (if tri "-triton" "") "-graph")
                                                         'torch gpu 'bfloat16 (not (not tri)) #f #f #f #t 'bfloat16 #f)))))
        ;; Stage 2: Hopper/Ada FP8 (`e4m3fn` `at::_scaled_mm`) + BF16 live weights + FP32 master weights
        (when fp8
          (set! cands (append cands (list (%at-make-cand (string-append gs "-fp8-triton")
                                                         'torch gpu 'bfloat16 #t #f #f #f #f 'bfloat16 #t))))
          (when cg
            (set! cands (append cands (list (%at-make-cand (string-append gs "-fp8-triton-graph")
                                                           'torch gpu 'bfloat16 #t #f #f #f #t 'bfloat16 #t))))))
        ;; Optional AMP float16 (useful on Apple M1/M2 or older NVIDIA GPUs)
        (when (or (eq? use-fp16? #t)
                  (and (eq? use-fp16? 'auto) (or (eq? gpu 'mps) (eq? gpu 'cuda))))
          (set! cands (append cands (list (%at-make-cand (string-append gs "-amp-fp16" (if tri "-triton" ""))
                                                         'torch gpu 'float16 (not (not tri)) #f #f #f #f)))))))
    ;; OpenXLA / PJRT whole-graph compiled training candidates
    (when xlab
      (let ((xs (symbol->string xlab)))
        (set! cands (append cands (list (%at-make-cand (string-append "xla-" xs "-fp32")
                                                       'xla xlab #f #f #f #f #f #f #f #f))))
        (when (memq xlab '(cuda tpu rocm))
          (set! cands (append cands (list (%at-make-cand (string-append "xla-" xs "-bf16")
                                                         'xla xlab #f #f #f #f #f #f 'bfloat16 #f)))))))
    cands))

(define (%at-build-infer-candidates model hw use-triton? use-fp16? use-fold? use-ov? use-cuda-graph? use-fp8? use-xla?)
  (let* ((gpu   (dict-ref hw 'gpu-device #f))
         (tri   (and use-triton? (dict-ref hw 'triton #f)))
         (cg    (and use-cuda-graph? (eq? gpu 'cuda)
                     (try (torch-cuda-graphs-available?) (catch _ #f))))
         (fp8   (and use-fp8? tri (eq? gpu 'cuda) (dict-ref hw 'fp8? #f)))
         (ovds  (if use-ov? (dict-ref hw 'ov-devices '()) '()))
         (xlab  (and (not (eq? use-xla? #f)) (dict-ref hw 'xla #f)))
         (seq?  (and use-fold? (instance? model) (eq? (class-name (class-of model)) 'Sequential)))
         (cands (list (%at-make-cand "cpu-fp32" 'torch 'cpu #f #f #f #f #f #f))))
    (when seq?
      (set! cands (append cands (list (%at-make-cand "cpu-fp32-folded" 'torch 'cpu #f #f #t #f #f #f)))))
    (when gpu
      (let ((gs (symbol->string gpu)))
        (set! cands (append cands (list (%at-make-cand (string-append gs "-fp32" (if seq? "-folded" ""))
                                                       'torch gpu #f #f seq? #f #f #f))))
        (when cg
          (set! cands (append cands (list (%at-make-cand (string-append gs "-fp32" (if seq? "-folded" "") "-graph")
                                                         'torch gpu #f #f seq? #f #f #t)))))
        (when tri
          (set! cands (append cands (list (%at-make-cand (string-append gs "-fp32-triton")
                                                         'torch gpu #f #t seq? #f #f #f))))
          (when cg
            (set! cands (append cands (list (%at-make-cand (string-append gs "-fp32-triton-graph")
                                                           'torch gpu #f #t seq? #f #f #t))))))
        (set! cands (append cands (list (%at-make-cand (string-append gs "-amp-bf16" (if tri "-triton" ""))
                                                       'torch gpu 'bfloat16 (not (not tri)) seq? #f #f #f))))
        (when cg
          (set! cands (append cands (list (%at-make-cand (string-append gs "-amp-bf16" (if tri "-triton" "") "-graph")
                                                         'torch gpu 'bfloat16 (not (not tri)) seq? #f #f #t)))))
        ;; Stage 2: Native BF16 inference weights (zero runtime weight casts, 4x less weight HBM traffic!)
        (set! cands (append cands (list (%at-make-cand (string-append gs "-bf16" (if tri "-triton" ""))
                                                       'torch gpu 'bfloat16 (not (not tri)) seq? #f #f #f 'bfloat16 #f))))
        (when cg
          (set! cands (append cands (list (%at-make-cand (string-append gs "-bf16" (if tri "-triton" "") "-graph")
                                                         'torch gpu 'bfloat16 (not (not tri)) seq? #f #f #t 'bfloat16 #f)))))
        ;; Stage 2: Hopper/Ada FP8 (`e4m3fn` `at::_scaled_mm` with cached pre-quantized FP8 weights!)
        (when fp8
          (set! cands (append cands (list (%at-make-cand (string-append gs "-fp8-triton")
                                                         'torch gpu 'bfloat16 #t seq? #f #f #f 'bfloat16 #t))))
          (when cg
            (set! cands (append cands (list (%at-make-cand (string-append gs "-fp8-triton-graph")
                                                           'torch gpu 'bfloat16 #t seq? #f #f #t 'bfloat16 #t))))))
        (when (or (eq? use-fp16? #t)
                  (and (eq? use-fp16? 'auto) (or (eq? gpu 'mps) (eq? gpu 'cuda))))
          (set! cands (append cands (list (%at-make-cand (string-append gs "-amp-fp16" (if tri "-triton" ""))
                                                         'torch gpu 'float16 (not (not tri)) seq? #f #f #f)))))))
    ;; OpenVINO candidates (NPU / GPU / CPU)
    (for-each (lambda (ovd)
                (set! cands (append cands
                                    (list (%at-make-cand (string-append "openvino-" ovd "-fp32")
                                                         'openvino 'cpu #f #f seq? ovd #f #f))))
                (when (not (string=? ovd "CPU"))
                  (set! cands (append cands
                                      (list (%at-make-cand (string-append "openvino-" ovd "-fp16")
                                                           'openvino 'cpu #f #f seq? ovd #t #f))))))
              ovds)
    ;; OpenXLA / PJRT whole-graph compiled inference candidates
    (when xlab
      (let ((xs (symbol->string xlab)))
        (set! cands (append cands (list (%at-make-cand (string-append "xla-" xs "-fp32")
                                                       'xla xlab #f #f seq? #f #f #f #f #f))))
        (when (memq xlab '(cuda tpu rocm))
          (set! cands (append cands (list (%at-make-cand (string-append "xla-" xs "-bf16")
                                                         'xla xlab #f #f seq? #f #f #f 'bfloat16 #f)))))))
    cands))

(define (%at-eval-train-candidates model sample-x sample-y loss-fn snap cands ref-out warmup iters atol)
  (let ((base-ms #f))
    (for-each
      (lambda (c)
        (let ((bk   (dict-ref c 'backend 'torch))
              (dev  (dict-ref c 'device 'cpu))
              (amp  (dict-ref c 'amp-dtype #f))
              (ldt  (dict-ref c 'live-dtype #f))
              (fp8? (dict-ref c 'fp8? #f))
              (tri  (dict-ref c 'triton? #f))
              (cg?  (dict-ref c 'cuda-graph? #f)))
          (try
            (begin
              (%at-restore-state! model snap)
              (if (eq? bk 'xla)
                  (begin
                    (import "xla")
                    (model 'eval!)
                    (model 'to! 'cpu)
                    (when ldt (model 'to-dtype! ldt))
                    (let* ((xc  (%at-move-input sample-x 'cpu ldt))
                           (xm  (xla-compile-module model 'name "at_train_probe"))
                           (chk-out (xm xc))
                           (err (%at-tensor-max-abs-err ref-out chk-out))
                           (tol (if ldt atol (min 1e-2 atol))))
                      (if (> err tol)
                          (begin
                            (xm 'free!)
                            (dict-set! c 'max-err err)
                            (dict-set! c 'status 'rejected-accuracy))
                          (let* ((yc (if (and (tensor? sample-y)
                                              (equal? (sample-y 'shape) (ref-out 'shape)))
                                         (%at-move-input sample-y 'cpu ldt)
                                         (tensor-zeros-like (%at-move-input ref-out 'cpu ldt))))
                                 (bx (xla-device-put xc))
                                 (by (xla-device-put yc))
                                 (ms (try
                                       (%at-bench-median-ms 'cpu warmup iters
                                                            (lambda () (xm 'train-step! bx by 1e-4)))
                                       (catch err2
                                         (xla-device-free! bx)
                                         (xla-device-free! by)
                                         (xm 'free!)
                                         (error err2)))))
                            (xla-device-free! bx)
                            (xla-device-free! by)
                            (xm 'free!)
                            (when (not base-ms) (set! base-ms ms))
                            (dict-set! c 'ms ms)
                            (dict-set! c 'max-err err)
                            (dict-set! c 'speedup (if (> ms 0.0) (/ base-ms ms) 1.0))
                            (dict-set! c 'status 'ok)))))
                  (begin
                    (model 'to! dev)
                    (when ldt (model 'to-dtype! ldt))
                    (try (nn-enable-triton! (if tri #t #f)) (catch _ #f))
                    (try (nn-enable-fp8! (if fp8? #t #f)) (catch _ #f))
                    (let* ((xd  (%at-move-input sample-x dev ldt))
                           (yd  (and (tensor? sample-y) (%at-move-input sample-y dev)))
                           (_ev (model 'eval!))
                           (chk-out (no-grad
                                      (if amp
                                          (with-autocast dev amp (model 'forward xd))
                                          (model 'forward xd))))
                           (err (%at-tensor-max-abs-err ref-out chk-out))
                           (tol (cond ((or amp ldt fp8?) atol)
                                      ((eq? dev 'cuda) (min 0.06 atol))
                                      (else (min 1e-2 atol)))))
                      (if (> err tol)
                          (begin
                            (dict-set! c 'max-err err)
                            (dict-set! c 'status 'rejected-accuracy))
                          (begin
                            (model 'train!)
                            (let* ((opt (optim-adamw (model 'parameters) 1e-4))
                                   (has-loss-m? (and (instance? model)
                                                     (memq 'loss (class-methods (class-of model)))))
                                   (run-loss (lambda (bx)
                                               (cond
                                                 ((and yd has-loss-m?) (model 'loss bx yd))
                                                 ((and yd (equal? (yd 'shape) (ref-out 'shape)))
                                                  (tensor-mean (** (- ((model 'forward bx) 'to 'float32)
                                                                      (yd 'to 'float32)) 2)))
                                                 (else (loss-fn (model 'forward bx))))))
                                   (step-thunk
                                     (if cg?
                                         (let ((gfn (torch-make-cuda-graph
                                                      (lambda (bx)
                                                        (opt 'zero-grad!)
                                                        (let ((l (if amp
                                                                     (with-autocast dev amp (run-loss bx))
                                                                     (run-loss bx))))
                                                          (l 'backward!)
                                                          (opt 'step!)
                                                          l))
                                                      'warmup 2)))
                                           (lambda () (gfn xd)))
                                         (lambda ()
                                           (opt 'zero-grad!)
                                           (let ((l (if amp
                                                        (with-autocast dev amp (run-loss xd))
                                                        (run-loss xd))))
                                             (l 'backward!)
                                             (opt 'step!)))))
                                   (ms (%at-bench-median-ms dev warmup iters step-thunk)))
                              (when (not base-ms) (set! base-ms ms))
                              (dict-set! c 'ms ms)
                              (dict-set! c 'max-err err)
                              (dict-set! c 'speedup (if (> ms 0.0) (/ base-ms ms) 1.0))
                              (dict-set! c 'status 'ok))))))))
            (catch _
              (dict-set! c 'status 'unsupported)))))
      cands)
    (%at-restore-state! model snap)
    (%at-sort-candidates cands)))

(define (%at-eval-infer-candidates model sample-x snap cands ref-out warmup iters atol)
  (let ((base-ms #f)
        (in-shape (sample-x 'shape)))
    (for-each
      (lambda (c)
        (let ((bk   (dict-ref c 'backend 'torch))
              (dev  (dict-ref c 'device 'cpu))
              (amp  (dict-ref c 'amp-dtype #f))
              (ldt  (dict-ref c 'live-dtype #f))
              (fp8? (dict-ref c 'fp8? #f))
              (tri  (dict-ref c 'triton? #f))
              (fld  (dict-ref c 'fold? #f))
              (cg?  (dict-ref c 'cuda-graph? #f))
              (ovd  (dict-ref c 'ov-device #f))
              (ov16 (dict-ref c 'ov-fp16? #f)))
          (try
            (begin
              (%at-restore-state! model snap)
              (model 'eval!)
              (cond
                ((eq? bk 'openvino)
                 (import "openvino")
                 (model 'to! 'cpu)
                 (let* ((m0  (if fld (fold-model-for-inference model) model))
                        (ovm (ov-export-module m0 in-shape 'device ovd 'fp16? ov16 'name "at_probe"))
                        (xc  (%at-move-input sample-x 'cpu))
                        (out (ovm xc))
                        (err (%at-tensor-max-abs-err ref-out out))
                        (tol (if ov16 atol (min 1e-2 atol))))
                   (if (> err tol)
                       (begin
                         (dict-set! c 'max-err err)
                         (dict-set! c 'status 'rejected-accuracy))
                       (let ((ms (%at-bench-median-ms 'cpu warmup iters (lambda () (ovm xc)))))
                         (when (not base-ms) (set! base-ms ms))
                         (dict-set! c 'ms ms)
                         (dict-set! c 'max-err err)
                         (dict-set! c 'speedup (if (> ms 0.0) (/ base-ms ms) 1.0))
                         (dict-set! c 'status 'ok)))))
                ((eq? bk 'xla)
                 (import "xla")
                 (model 'to! 'cpu)
                 (let ((m0 (if fld (fold-model-for-inference model) model)))
                   (when ldt (m0 'to-dtype! ldt))
                   (let* ((xc  (%at-move-input sample-x 'cpu ldt))
                          (xm  (xla-compile-module m0 'name "at_infer_probe"))
                          (out (xm xc))
                          (err (%at-tensor-max-abs-err ref-out out))
                          (tol (if ldt atol (min 1e-2 atol))))
                     (if (> err tol)
                         (begin
                           (xm 'free!)
                           (dict-set! c 'max-err err)
                           (dict-set! c 'status 'rejected-accuracy))
                         (let* ((bx (xla-device-put xc))
                                (ms (try
                                      (%at-bench-median-ms 'cpu warmup iters
                                                           (lambda ()
                                                             (let ((bout (xm bx)))
                                                               (xla-device-free! bout))))
                                      (catch err2
                                        (xla-device-free! bx)
                                        (xm 'free!)
                                        (error err2)))))
                           (xla-device-free! bx)
                           (xm 'free!)
                           (when (not base-ms) (set! base-ms ms))
                           (dict-set! c 'ms ms)
                           (dict-set! c 'max-err err)
                           (dict-set! c 'speedup (if (> ms 0.0) (/ base-ms ms) 1.0))
                           (dict-set! c 'status 'ok))))))
                (else
                 (let* ((m0  (if fld (fold-model-for-inference model) model)))
                   (m0 'to! dev)
                   (when ldt (m0 'to-dtype! ldt))
                   (m0 'eval!)
                   (try (nn-enable-triton! (if tri #t #f)) (catch _ #f))
                   (try (nn-enable-fp8! (if fp8? #t #f)) (catch _ #f))
                   (let* ((xd  (%at-move-input sample-x dev ldt))
                          (out (no-grad
                                 (if amp
                                     (with-autocast dev amp (m0 'forward xd))
                                     (m0 'forward xd))))
                          (err (%at-tensor-max-abs-err ref-out out))
                          (tol (cond ((or amp ldt fp8?) atol)
                                     ((eq? dev 'cuda) (min 0.06 atol))
                                     (else (min 1e-2 atol)))))
                     (if (> err tol)
                         (begin
                           (dict-set! c 'max-err err)
                           (dict-set! c 'status 'rejected-accuracy))
                         (let* ((infer-thunk
                                  (if cg?
                                      (let ((gfn (torch-make-cuda-graph
                                                   (lambda (bx)
                                                     (no-grad
                                                       (if amp
                                                           (with-autocast dev amp (m0 'forward bx))
                                                           (m0 'forward bx))))
                                                   'warmup 2)))
                                        (lambda () (gfn xd)))
                                      (lambda ()
                                        (no-grad
                                          (if amp
                                              (with-autocast dev amp (m0 'forward xd))
                                              (m0 'forward xd))))))
                                (ms (%at-bench-median-ms dev warmup iters infer-thunk)))
                           (when (not base-ms) (set! base-ms ms))
                           (dict-set! c 'ms ms)
                           (dict-set! c 'max-err err)
                           (dict-set! c 'speedup (if (> ms 0.0) (/ base-ms ms) 1.0))
                           (dict-set! c 'status 'ok))))))))
            (catch _
              (dict-set! c 'status 'unsupported)))))
      cands)
    (%at-restore-state! model snap)
    (%at-sort-candidates cands)))

;; ==================== Public `auto-tune-model` Entry Point ====================

(define (auto-tune-model model sample-x . opts)
  "Automatically benchmark, verify, cache, and construct hardware-optimized training and/or
inference wrappers for an `nnlib` `Module` on the current machine!

Options:
  'mode          'both | 'train | 'infer      (default: 'both)
  'loss-fn       (lambda (out) scalar-loss)   (default: mean(out^2) for training probe)
  'warmup        integer                      (default: 2)
  'iters         integer                      (default: 5)
  'atol          number                       (default: 0.15 for reduced-precision tolerance)
  'cache?        #t | #f                      (default: #t; cached in `build/autotune_cache/`)
  'cache-dir     string                       (default: `*autotune-cache-dir*`)
  'openvino?     #t | #f                      (default: #t)
  'triton?       #t | #f                      (default: #t)
  'xla?          'auto | #t | #f              (default: 'auto; benchmarks OpenXLA/PJRT via `xla-compile-module`)
  'fold?         #t | #f                      (default: #t; Conv2d+BN folding for Sequential)
  'include-fp16? 'auto | #t | #f              (default: 'auto)
  'verbose?      #t | #f                      (default: #t)

Returns an `AutoTuneResult` supporting:
  (res 'train-model)       -> `AutoTunedTrain` wrapper
  (res 'infer-model)       -> `AutoTunedInfer` wrapper
  (res 'train-plan)        -> winning training plan dict
  (res 'infer-plan)        -> winning inference plan dict
  (res 'train-candidates)  -> ranked list of tested training plans
  (res 'infer-candidates)  -> ranked list of tested inference plans
  (res 'report)            -> print ranked benchmark table"
  (let* ((cfg         (%at-parse-opts opts
                        `((mode . both)
                          (loss-fn . #f)
                          (targets . #f)
                          (warmup . 2)
                          (iters . 5)
                          (atol . 0.15)
                          (cache? . #t)
                          (cache-dir . ,*autotune-cache-dir*)
                          (openvino? . #t)
                          (triton? . #t)
                          (xla? . auto)
                          (fp8? . #t)
                          (fold? . #t)
                          (cuda-graph? . #t)
                          (include-fp16? . auto)
                          (verbose? . #t))))
         (mode        (dict-ref cfg 'mode 'both))
         (want-train? (or (eq? mode 'both) (eq? mode 'train)))
         (want-infer? (or (eq? mode 'both) (eq? mode 'infer)))
         (sample-y    (dict-ref cfg 'targets #f))
         (loss-fn     (or (dict-ref cfg 'loss-fn #f)
                          (lambda (out) (tensor-mean (** (out 'to 'float32) 2)))))
         (warmup      (dict-ref cfg 'warmup 2))
         (iters       (dict-ref cfg 'iters 5))
         (atol        (dict-ref cfg 'atol 0.15))
         (use-cache?  (dict-ref cfg 'cache? #t))
         (cache-dir   (dict-ref cfg 'cache-dir *autotune-cache-dir*))
         (use-ov?     (dict-ref cfg 'openvino? #t))
         (use-tri?    (dict-ref cfg 'triton? #t))
         (use-xla?    (dict-ref cfg 'xla? 'auto))
         (use-fp8?    (dict-ref cfg 'fp8? #t))
         (use-fold?   (dict-ref cfg 'fold? #t))
         (use-cg?     (dict-ref cfg 'cuda-graph? #t))
         (use-fp16?   (dict-ref cfg 'include-fp16? 'auto))
         (verbose?    (dict-ref cfg 'verbose? #t))
         (hw          (autotune-hw-info))
         (msig        (%at-model-signature model sample-x))
         (hwfp        (%at-hw-fingerprint hw))
         (ckey        (hash-string (format "v4|~a|~a|mode=~a|ov=~a|tr=~a|xla=~a|fp8=~a|fld=~a|cg=~a|fp16=~a|y=~a"
                                           hwfp msig mode use-ov? use-tri? use-xla? use-fp8? use-fold? use-cg? use-fp16?
                                           (if (tensor? sample-y) (sample-y 'shape) #f))))
         (cached      (if use-cache? (%at-load-cache cache-dir ckey) #f))
         (orig-dev    (if (has-field? model 'device) (field model 'device) 'cpu))
         (orig-train? (if (has-field? model 'training?) (field model 'training?) #t))
         (snap        (%at-snapshot-state model))
         (train-cands '())
         (infer-cands '())
         (train-plan  #f)
         (infer-plan  #f)
         (hit?        #f))

    (if cached
        (begin
          (set! hit? #t)
          (set! train-plan  (%at-alist->plan (cdr (assq 'train-plan cached))))
          (set! infer-plan  (%at-alist->plan (cdr (assq 'infer-plan cached))))
          (set! train-cands (map %at-alist->plan (cdr (assq 'train-candidates cached))))
          (set! infer-cands (map %at-alist->plan (cdr (assq 'infer-candidates cached)))))
        (begin
          ;; Compute exact FP32 CPU reference output on original restored weights
          (model 'eval!)
          (model 'to! 'cpu)
          (when (any (lambda (p) (not (eq? (p 'dtype) 'float32))) (model 'parameters))
            (try (model 'to-dtype! 'float32) (catch _ #f)))
          (let* ((xc      (%at-move-input sample-x 'cpu 'float32))
                 (ref-out (no-grad (((model 'forward xc) 'detach) 'clone))))
            (when want-train?
              (let ((tc (%at-build-train-candidates hw use-tri? use-fp16? use-cg? use-fp8? use-xla?)))
                (set! train-cands (%at-eval-train-candidates model sample-x sample-y loss-fn snap tc ref-out warmup iters atol))
                (when (and (pair? train-cands) (eq? (dict-ref (car train-cands) 'status) 'ok))
                  (set! train-plan (car train-cands)))))
            (when want-infer?
              (let ((ic (%at-build-infer-candidates model hw use-tri? use-fp16? use-fold? use-ov? use-cg? use-fp8? use-xla?)))
                (set! infer-cands (%at-eval-infer-candidates model sample-x snap ic ref-out warmup iters atol))
                (when (and (pair? infer-cands) (eq? (dict-ref (car infer-cands) 'status) 'ok))
                  (set! infer-plan (car infer-cands))))))
          (when use-cache?
            (%at-save-cache! cache-dir ckey train-plan infer-plan train-cands infer-cands))))

    ;; Restore exact original model state before instantiating wrappers
    (%at-restore-state! model snap)
    ;; Build optimized inference wrapper first (if OpenVINO/folded, copies weights cleanly)
    (let* ((train-ldt  (and want-train? train-plan (dict-ref train-plan 'live-dtype #f)))
           (infer-ldt  (and want-infer? infer-plan (dict-ref infer-plan 'live-dtype #f)))
           (allow-inf-cast? (or (not (and want-train? train-plan))
                                (equal? train-ldt infer-ldt)))
           (infer-wrap (if (and want-infer? infer-plan)
                           (AutoTunedInfer model infer-plan (sample-x 'shape) allow-inf-cast?)
                           #f))
           (train-wrap (if (and want-train? train-plan)
                           (AutoTunedTrain model train-plan)
                           #f)))
      ;; If infer-only mode with torch backend, leave model on infer device; otherwise restore if neither
      (when (and (not train-wrap) (not infer-wrap))
        (model 'to! orig-dev)
        (if orig-train? (model 'train!) (model 'eval!)))
      (let ((res (AutoTuneResult train-wrap infer-wrap train-plan infer-plan
                                 train-cands infer-cands hw hit? ckey msig)))
        (when verbose? (res 'report))
        res))))
