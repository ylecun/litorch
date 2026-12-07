;; lib/nnlib/models.scm — Standard Deep Learning Architectures
;;
;; Provides: LeNet5, ResBlock2d, GPT (aliased as GPT2)

;; ============================================================================
;; LeNet-5 Convolutional Neural Network (LeCun et al., 1998)
;; ============================================================================

(define-class LeNet5 (Module)
  "Classic LeNet-5 Convolutional Network (LeCun et al., 1998) adapted for 28x28 images (61,706 params).
Architecture:
  C1: Conv2d(in-ch -> 6, 5x5, pad=2) -> 28x28x6
  S2: Pool2d(2x2)                    -> 14x14x6
  C3: Conv2d(6 -> 16, 5x5)           -> 10x10x16
  S4: Pool2d(2x2)                    -> 5x5x16 = 400
  F5: Linear(400 -> 120)
  F6: Linear(120 -> 84)
  Out: Linear(84 -> num-classes)
Supports live activation ('relu/'tanh/'gelu), pooling ('max/'avg), dropout, device (`to!`),
and direct OpenVINO graph export (`export-openvino`) when `lib/openvino.scm` is loaded.
Usage: (LeNet5 ['in-ch 1] ['num-classes 10] ['activation 'relu] ['pooling 'max] ['dropout 0.0] ['device 'cpu])"
  (fields c1 c3 f5 f6 out
          (activation 'relu)
          (pooling 'max)
          (dropout-p 0.0))
  (constructor opts
    (let* ((cfg  (%nn-parse-opts opts '((in-ch . 1) (num-classes . 10) (activation . relu)
                                        (pooling . max) (dropout . 0.0) (device . cpu))))
           (ic   (dict-ref cfg 'in-ch 1))
           (nc   (dict-ref cfg 'num-classes 10))
           (dev  (dict-ref cfg 'device 'cpu)))
      (setq device     dev
            activation (dict-ref cfg 'activation 'relu)
            pooling    (dict-ref cfg 'pooling 'max)
            dropout-p  (dict-ref cfg 'dropout 0.0)
            c1  (Conv2d ic 6 5 1 2 'device dev)
            c3  (Conv2d 6 16 5 1 0 'device dev)
            f5  (Linear 400 120 'device dev)
            f6  (Linear 120 84 'device dev)
            out (Linear 84 nc 'device dev))))
  (method (submodules)
    (list c1 c3 f5 f6 out))
  (method (reset!)
    "Alias for `reset-parameters!` — re-initialize all LeNet-5 layers."
    (self 'reset-parameters!))
  (method (set-activation! act)
    "Set nonlinearity symbol: 'relu, 'tanh, or 'gelu."
    (setq activation act) self)
  (method (set-pooling! p)
    "Set subsampling mode: 'max (MaxPool2d) or 'avg (classic LeNet AvgPool2d)."
    (setq pooling p) self)
  (method (set-dropout! p)
    "Set dropout probability in [0.0, 0.9] applied on F5 and F6 during training."
    (setq dropout-p p) self)
  (method (apply-act x)
    (cond ((eq? activation 'tanh) (nn-tanh x))
          ((eq? activation 'gelu) (nn-gelu x))
          (else                   (nn-relu x))))
  (method (apply-pool x)
    (if (eq? pooling 'avg)
        (nn-avg-pool2d x 2 2)
        (nn-max-pool2d x 2 2)))
  (method (forward x)
    (let* ((h1   (self 'apply-pool (self 'apply-act (c1 x))))
           (h2   (self 'apply-pool (self 'apply-act (c3 h1))))
           (flat (h2 'flatten 1))
           (h3   (self 'apply-act (f5 flat)))
           (h3d  (if (and training? (> dropout-p 0.0)) (nn-dropout h3 dropout-p #t) h3))
           (h4   (self 'apply-act (f6 h3d)))
           (h4d  (if (and training? (> dropout-p 0.0)) (nn-dropout h4 dropout-p #t) h4)))
      (out h4d)))
  (method (export-openvino batch-size)
    "Build an OpenVINO `ov::Model` graph directly from current trained LeNet-5 weights (static batch-size)."
    (let* ((ov-act (lambda (n)
                     (cond ((eq? activation 'tanh) (ov-tanh n))
                           ((eq? activation 'gelu) (ov-gelu n))
                           (else                   (ov-relu n)))))
           (ov-pool (lambda (n)
                      (if (eq? pooling 'avg)
                          (ov-avg-pool2d n 2 2)
                          (ov-max-pool2d n 2 2))))
           (x  (ov-param (list batch-size (field c1 'in-ch) 28 28) 'float32 "input"))
           (h1 (ov-pool (ov-act (ov-conv2d x (field c1 'weight) (field c1 'bias) 1 2))))
           (h2 (ov-pool (ov-act (ov-conv2d h1 (field c3 'weight) (field c3 'bias) 1 0))))
           (fl (ov-flatten h2 1))
           (h3 (ov-act (ov-linear fl (field f5 'weight) (field f5 'bias))))
           (h4 (ov-act (ov-linear h3 (field f6 'weight) (field f6 'bias))))
           (y  (ov-linear h4 (field out 'weight) (field out 'bias))))
      (ov-build-model x y "lenet5"))))

;; ============================================================================
;; ResNet 2D Basic Residual Block
;; ============================================================================

(define-class ResBlock2d (Module)
  "ResNet-style 2D basic residual block:
  Conv2d(3x3, stride) -> BatchNorm2d -> ReLU -> Conv2d(3x3) -> BatchNorm2d + skip -> ReLU.
Automatically adds a 1x1 Conv2d + BatchNorm2d projection shortcut when channels or stride differ.
Usage: (ResBlock2d in-ch out-ch [stride=1] ['device 'cpu])"
  (fields conv1 bn1 conv2 bn2 shortcut)
  (constructor (ic oc . rest)
    (let ((st 1) (opts rest))
      (when (and (pair? opts) (not (symbol? (car opts))))
        (set! st (car opts))
        (set! opts (cdr opts)))
      (let* ((cfg (%nn-parse-opts opts '((device . cpu))))
             (dev (dict-ref cfg 'device 'cpu)))
        (setq device dev
              conv1 (Conv2d ic oc 3 st 1 'bias #f 'device dev)
              bn1   (BatchNorm2d oc 'device dev)
              conv2 (Conv2d oc oc 3 1 1 'bias #f 'device dev)
              bn2   (BatchNorm2d oc 'device dev)
              shortcut (if (or (not (= ic oc)) (not (= st 1)))
                           (Sequential (Conv2d ic oc 1 st 0 'bias #f 'device dev)
                                       (BatchNorm2d oc 'device dev))
                           (Identity))))))
  (method (submodules)
    (list conv1 bn1 conv2 bn2 shortcut))
  (method (forward x)
    (let* ((h (nn-relu (bn1 (conv1 x))))
           (h2 (bn2 (conv2 h)))
           (s  (shortcut x)))
      (nn-relu (h2 'add s)))))

;; ============================================================================
;; GPT / GPT-2 Causal Transformer Language Model
;; ============================================================================

(define-class GPT (Module)
  "GPT-2 style Decoder-Only Causal Transformer Language Model with weight-tied LM head.
Supports both GPT-2 (LayerNorm + GELU) and modern LLaMA-style (RMSNorm + SwiGLU) blocks.
Usage:
  (GPT vocab-size block-size n-layer n-head n-embd
       ['dropout 0.0] ['norm 'layernorm] ['mlp 'gelu] ['device 'cpu])
Methods:
  (gpt idx)                                       -> logits [B, T, vocab-size]
  (gpt 'loss idx targets)                         -> scalar cross-entropy loss
  (gpt 'generate prompt-ids max-tokens temp topk) -> list of generated token IDs"
  (fields vocab-size block-size n-layer n-head n-embd
          wte wpe drop blocks ln-f pos-ids)
  (constructor (vocab ctx-len layers heads embd . opts)
    (let* ((cfg  (%nn-parse-opts opts '((dropout . 0.0) (norm . layernorm) (mlp . gelu) (device . cpu))))
           (dp   (dict-ref cfg 'dropout 0.0))
           (nk   (dict-ref cfg 'norm 'layernorm))
           (mk   (dict-ref cfg 'mlp 'gelu))
           (dev  (dict-ref cfg 'device 'cpu)))
      (setq vocab-size vocab
            block-size ctx-len
            n-layer    layers
            n-head     heads
            n-embd     embd
            device     dev
            wte    (Embedding vocab embd 'init-std 0.02 'device dev)
            wpe    (Embedding ctx-len embd 'init-std 0.02 'device dev)
            drop   (Dropout dp)
            blocks (ModuleList
                     (let loop ((i 0) (acc '()))
                       (if (>= i layers)
                           (reverse acc)
                           (loop (+ i 1)
                                 (cons (TransformerBlock embd heads 'n-layer layers 'dropout dp
                                                         'norm nk 'mlp mk 'device dev)
                                       acc)))))
            ln-f   (if (eq? nk 'rmsnorm)
                       (RMSNorm embd 'device dev)
                       (LayerNorm embd 'device dev))
            pos-ids (tensor-arange ctx-len 'dtype 'int64 'device dev))))

  (method (submodules)
    (list wte wpe drop blocks ln-f))

  (method (move-buffers! dev)
    (setq pos-ids (pos-ids 'to dev))
    self)

  (method (forward idx)
    "Compute next-token logits [B, T, vocab-size] for token ID tensor `idx` [B, T]."
    (let* ((T (idx 'size 1))
           (tok-emb (wte idx))
           (pos-emb (wpe (pos-ids 'narrow 0 0 T)))
           (x0 (drop (tok-emb 'add pos-emb)))
           (x  (fold-left (lambda (h blk) (blk h)) x0 (field blocks 'modules)))
           (xf (ln-f x)))
      ;; Weight-tied LM head sharing `wte` weights
      (nn-linear xf (field wte 'weight))))

  (method (loss idx targets)
    "Compute mean cross-entropy language modeling loss over [B, T] token targets."
    (let* ((logits (self 'forward idx))
           (B (logits 'size 0))
           (T (logits 'size 1))
           (V (logits 'size 2)))
      (nn-cross-entropy (logits 'reshape (list (* B T) V))
                        (targets 'reshape (list (* B T))))))

  (method (generate prompt-ids max-new-tokens . rest)
    "Autoregressively sample `max-new-tokens` IDs from `prompt-ids` with optional `[temperature=0.8] [top-k=20]`."
    (let ((temperature (if (>= (length rest) 1) (car rest) 0.8))
          (top-k       (if (>= (length rest) 2) (cadr rest) 20))
          (was-tr      training?))
      (self 'eval!)
      (let ((result
             (no-grad
               (let ((k (min top-k vocab-size))
                     (seq (tensor (list prompt-ids) 'dtype 'int64 'device device)))
                 (let loop ((step 0) (cur seq))
                   (if (>= step max-new-tokens)
                       ((cur 'squeeze 0) '->list)
                       (let* ((T (cur 'size 1))
                              (ctx (if (> T block-size)
                                       (cur 'narrow 1 (- T block-size) block-size)
                                       cur))
                              (logits (self 'forward ctx))
                              (last-logits (((logits 'select 1 (- (ctx 'size 1) 1)) 'squeeze 0) 'div temperature))
                              (next-id
                               (if (<= temperature 1e-4)
                                   ((last-logits 'argmax) 'item)
                                   (let* ((tk   (last-logits 'topk k))
                                          (vals (car tk))
                                          (idxs (cadr tk))
                                          (u    ((tensor-rand (list k) 'device device) 'clamp 1e-6 (- 1.0 1e-6)))
                                          (gumbel ((((u 'log) 'neg) 'log) 'neg))
                                          (pick ((vals 'add gumbel) 'argmax)))
                                     ((idxs 'ref (pick 'item)) 'item))))
                              (next-t (tensor (list (list next-id)) 'dtype 'int64 'device device)))
                         (loop (+ step 1) (tensor-cat (list cur next-t) 1)))))))))
        (when was-tr (self 'train!))
        result))))

(define GPT2 GPT "Alias for `GPT` (GPT-2 causal Transformer language model).")
