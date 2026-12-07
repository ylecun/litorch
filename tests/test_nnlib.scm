;; Automated test suite for `lib/nnlib` standard deep learning module library

(load "lib/nnlib/nnlib.scm")

(println "=== Running test_nnlib.scm ===")
(torch-manual-seed! 123)

;; 1. Core Containers: Sequential, ModuleList, Residual, Identity, Flatten
(let* ((seq (Sequential (Linear 4 8) (ReLU) (Linear 8 2)))
       (x   (tensor-randn '(3 4)))
       (y   (seq x)))
  (assert (equal? (y 'shape) '(3 2)) "Sequential output shape")
  (assert (= (seq 'num-parameters) (+ (* 8 4) 8 (* 2 8) 2)) "Sequential param count")
  (assert (= (seq 'length) 3) "Sequential length")
  (seq 'eval!)
  (assert (not (field (seq 'ref 0) 'training?)) "eval! propagates recursively")
  (seq 'train!)
  (assert (field (seq 'ref 0) 'training?) "train! propagates recursively"))

(let* ((res (Residual (Sequential (Linear 6 6) (GELU) (Linear 6 6))))
       (x   (tensor-randn '(2 6)))
       (y   (res x)))
  (assert (equal? (y 'shape) '(2 6)) "Residual preserves shape"))

(let* ((id (Identity))
       (fl (Flatten 1))
       (x  (tensor-randn '(2 3 4 5))))
  (assert (tensor-equal? (id x) x) "Identity")
  (assert (equal? ((fl x) 'shape) '(2 60)) "Flatten"))

;; 2. Convolutions: Conv1d, Conv2d / Conv2D, Conv3d / Conv3D, ConvTranspose2d
(let* ((c1 (Conv1d 3 8 5 1 2))
       (x1 (tensor-randn '(2 3 16)))
       (y1 (c1 x1)))
  (assert (equal? (y1 'shape) '(2 8 16)) "Conv1d shape")
  ((y1 'sum) 'backward!)
  (assert (not (null? ((field c1 'weight) 'grad))) "Conv1d backward"))

(let* ((c2 (Conv2D 3 6 3 1 1))
       (x2 (tensor-randn '(2 3 12 12)))
       (y2 (c2 x2)))
  (assert (equal? (y2 'shape) '(2 6 12 12)) "Conv2D shape")
  ((y2 'sum) 'backward!)
  (assert (not (null? ((field c2 'weight) 'grad))) "Conv2D backward"))

(let* ((c3 (Conv3D 2 4 3 1 1))
       (x3 (tensor-randn '(2 2 6 8 8)))
       (y3 (c3 x3)))
  (assert (equal? (y3 'shape) '(2 4 6 8 8)) "Conv3D shape")
  ((y3 'sum) 'backward!)
  (assert (not (null? ((field c3 'weight) 'grad))) "Conv3D backward"))

(let* ((ct (ConvTranspose2d 4 2 4 2 1))
       (xt (tensor-randn '(2 4 8 8)))
       (yt (ct xt)))
  (assert (equal? (yt 'shape) '(2 2 16 16)) "ConvTranspose2d 2x upsample shape"))

;; 3. Pooling: 1D, 2D, 3D, AdaptiveAvgPool2d
(assert (equal? (((MaxPool1d 2) (tensor-randn '(2 4 10))) 'shape) '(2 4 5)) "MaxPool1d")
(assert (equal? (((AvgPool1d 2) (tensor-randn '(2 4 10))) 'shape) '(2 4 5)) "AvgPool1d")
(assert (equal? (((MaxPool2d 2) (tensor-randn '(2 4 10 10))) 'shape) '(2 4 5 5)) "MaxPool2d")
(assert (equal? (((AvgPool2d 2) (tensor-randn '(2 4 10 10))) 'shape) '(2 4 5 5)) "AvgPool2d")
(assert (equal? (((AdaptiveAvgPool2d '(1 1)) (tensor-randn '(2 4 7 9))) 'shape) '(2 4 1 1)) "AdaptiveAvgPool2d")
(assert (equal? (((MaxPool3d 2) (tensor-randn '(1 3 6 8 8))) 'shape) '(1 3 3 4 4)) "MaxPool3d")
(assert (equal? (((AvgPool3d 2) (tensor-randn '(1 3 6 8 8))) 'shape) '(1 3 3 4 4)) "AvgPool3d")

;; 4. Activations & Dropout
(let ((x (tensor-randn '(2 5))))
  (for-each (lambda (act)
              (assert (equal? ((act x) 'shape) '(2 5)) "Activation preserves shape"))
            (list (ReLU) (LeakyReLU 0.1) (GELU) (SiLU) (ELU) (Tanh) (Sigmoid)
                  (Softmax -1) (LogSoftmax -1) (Softplus))))

(let* ((dp (Dropout 0.5))
       (x  (tensor-ones '(4 8))))
  (dp 'eval!)
  (assert (tensor-equal? (dp x) x) "Dropout is identity in eval! mode"))

;; 5. Normalization: LayerNorm, RMSNorm, BatchNorm1d/2d, GroupNorm
(assert (equal? (((LayerNorm 16) (tensor-randn '(2 5 16))) 'shape) '(2 5 16)) "LayerNorm")
(assert (equal? (((RMSNorm 16) (tensor-randn '(2 5 16))) 'shape) '(2 5 16)) "RMSNorm")
(let* ((bn2 (BatchNorm2d 8))
       (x   (tensor-randn '(4 8 6 6))))
  (assert (equal? ((bn2 x) 'shape) '(4 8 6 6)) "BatchNorm2d train")
  (bn2 'eval!)
  (assert (equal? ((bn2 x) 'shape) '(4 8 6 6)) "BatchNorm2d eval"))
(assert (equal? (((BatchNorm1d 8) (tensor-randn '(4 8 10))) 'shape) '(4 8 10)) "BatchNorm1d")
(assert (equal? (((GroupNorm 4 8) (tensor-randn '(2 8 6 6))) 'shape) '(2 8 6 6)) "GroupNorm")

;; 6. Attention, MLP, SwiGLUMLP, TransformerBlock, TransformerEncoderBlock
(let* ((mha  (MultiHeadAttention 32 4))
       (csa  (CausalSelfAttention 32 4 'n-layer 2))
       (mlp  (MLP 32))
       (sg   (SwiGLUMLP 32))
       (dec  (TransformerBlock 32 4 'n-layer 2))
       (dec2 (TransformerBlock 32 4 'n-layer 2 'norm 'rmsnorm 'mlp 'swiglu))
       (enc  (TransformerEncoderBlock 32 4))
       (x    (tensor-randn '(2 10 32))))
  (assert (equal? ((mha x) 'shape) '(2 10 32)) "MultiHeadAttention self-attn")
  (assert (equal? ((mha x (tensor-randn '(2 6 32)) (tensor-randn '(2 6 32))) 'shape) '(2 10 32)) "MultiHeadAttention cross-attn")
  (assert (equal? ((csa x) 'shape) '(2 10 32)) "CausalSelfAttention")
  (assert (equal? ((mlp x) 'shape) '(2 10 32)) "MLP")
  (assert (equal? ((sg x) 'shape) '(2 10 32)) "SwiGLUMLP")
  (assert (equal? ((dec x) 'shape) '(2 10 32)) "TransformerBlock (GPT-2)")
  (assert (equal? ((dec2 x) 'shape) '(2 10 32)) "TransformerBlock (RMSNorm+SwiGLU)")
  (assert (equal? ((enc x) 'shape) '(2 10 32)) "TransformerEncoderBlock"))

;; 7. Tokenizers: CharTokenizer & WordTokenizer
(let* ((ct  (CharTokenizer "hello world!"))
       (ids (ct 'encode "hello!")))
  (assert (equal? (ct 'decode ids) "hello!") "CharTokenizer round-trip"))

(let* ((wt  (WordTokenizer "to be or not to be"))
       (ids (wt 'encode "to be unknown")))
  (assert (= (list-ref ids 2) (field wt 'unk-id)) "WordTokenizer maps unknown to <unk>")
  (assert (equal? (wt 'decode (wt 'encode "not to be")) "not to be") "WordTokenizer round-trip"))

;; 8. Standard Models: LeNet5, ResBlock2d, GPT (+ device transfer & weight save/load)
(let* ((ln  (LeNet5))
       (out (ln (tensor-randn '(2 1 28 28)))))
  (assert (= (ln 'num-parameters) 61706) "LeNet5 has 61,706 params")
  (assert (equal? (out 'shape) '(2 10)) "LeNet5 output shape"))

(let* ((rb1 (ResBlock2d 8 8 1))
       (rb2 (ResBlock2d 8 16 2))
       (x   (tensor-randn '(2 8 16 16))))
  (assert (equal? ((rb1 x) 'shape) '(2 8 16 16)) "ResBlock2d identity shortcut")
  (assert (equal? ((rb2 x) 'shape) '(2 16 8 8)) "ResBlock2d stride-2 projection shortcut"))

(let* ((dev  (torch-default-device))
       (gpt  (GPT 20 16 2 2 32 'device dev))
       (idx  (tensor-randint 0 20 '(2 10) 'dtype 'int64 'device dev))
       (tgt  (tensor-randint 0 20 '(2 10) 'dtype 'int64 'device dev))
       (opt  (optim-adamw (gpt 'parameters) 1e-3))
       (sch  (CosineLRScheduler 1e-3 1e-4 5 50)))
  (sch 'step! opt 0)
  (opt 'zero-grad!)
  (let ((loss (gpt 'loss idx tgt)))
    (loss 'backward!)
    (let ((gn (clip-grad-norm! (gpt 'parameters) 1.0)))
      (assert (> gn 0.0) "clip-grad-norm! returns positive gradient norm"))
    (opt 'step!))
  (let ((gen (gpt 'generate '(1 2 3) 5 0.8 10)))
    (assert (= (length gen) 8) "GPT.generate produces prompt + max-new-tokens"))
  ;; Verify save-weights! / load-weights! round-trip
  (let ((wdir "/tmp/litorch_test_nnlib_weights")
        (gpt2 (GPT 20 16 2 2 32 'device dev)))
    (gpt 'save-weights! wdir)
    (gpt2 'load-weights! wdir)
    (gpt 'eval!)
    (gpt2 'eval!)
    (no-grad
      (let* ((a (gpt idx))
             (b (gpt2 idx))
             (diff (((a 'sub b) 'abs) 'max)))
        (assert (< (diff 'item) 1e-6) "save-weights!/load-weights! exact round-trip")))
    (shell-exec "rm -rf /tmp/litorch_test_nnlib_weights")))

;; 9. DataLoader & Generic Trainer (Classification, Regression, and GPT Language Modeling)
(let* ((X (tensor-randn '(50 4)))
       (Y (tensor-randint 0 3 '(50) 'dtype 'int64))
       (dl (DataLoader X Y 'batch-size 16 'shuffle #t)))
  (assert (= (dl 'length) 50) "DataLoader length")
  (assert (= (dl 'num-batches) 4) "DataLoader num-batches")
  (let ((seen 0))
    (dl 'for-each-batch (lambda (bx by) (set! seen (+ seen (bx 'size 0)))))
    (assert (= seen 50) "DataLoader iterates all 50 samples")))

;; 9a. Trainer on Regression (XOR) via fit!
(let* ((xor-x (tensor '((0.0 0.0) (0.0 1.0) (1.0 0.0) (1.0 1.0))))
       (xor-y (tensor '((0.0) (1.0) (1.0) (0.0))))
       (mlp   (Sequential (Linear 2 8) (Tanh) (Linear 8 1) (Sigmoid)))
       (tr    (Trainer mlp
                       'loss-fn nn-mse-loss
                       'optimizer "Adam"
                       'lr 0.05
                       'device 'cpu
                       'log-every #f)))
  (tr 'fit! (DataLoader xor-x xor-y 'batch-size 4 'shuffle #f) 300)
  (assert (< (field tr 'last-train-loss) 0.02) "Trainer fits XOR regression cleanly"))

;; 9b. Trainer on Classification + validation + callbacks + best checkpoint + live hyperparam switches
(let* ((n 96)
       (c0 (tensor-sub (tensor-randn '(48 4)) 2.0))
       (c1 (tensor-add (tensor-randn '(48 4)) 2.0))
       (X  (tensor-cat (list c0 c1) 0))
       (Y  (tensor-cat (list (tensor-zeros '(48) 'dtype 'int64)
                             (tensor-ones  '(48) 'dtype 'int64)) 0))
       (train-dl (DataLoader X Y 'batch-size 24 'shuffle #t))
       (val-dl   (DataLoader X Y 'batch-size 48 'shuffle #f))
       (clf      (Sequential (Linear 4 16) (ReLU) (Linear 16 2)))
       (ckpt-dir "/tmp/litorch_test_trainer_ckpt")
       (ep-calls 0)
       (tr (Trainer clf
                    'loss-fn nn-cross-entropy
                    'metric-fn classification-accuracy
                    'optimizer "AdamW"
                    'lr 0.02
                    'weight-decay 1e-4
                    'device (torch-default-device)
                    'grad-clip 2.0
                    'checkpoint-dir ckpt-dir
                    'log-every #f
                    'on-epoch (lambda (_ stats) (set! ep-calls (+ ep-calls 1))))))
  (tr 'fit! train-dl 6 val-dl)
  (assert (= ep-calls 6) "on-epoch callback invoked 6 times")
  (assert (> (field tr 'best-val-metric) 95.0) "Trainer achieves >95% accuracy on separable data")
  (assert (file-exists? (string-append ckpt-dir "/param_0.pt")) "Trainer auto-saved best checkpoint")
  ;; Test live hyperparameter & optimizer switches
  (tr 'set-lr! 0.005)
  (tr 'set-weight-decay! 0.001)
  (tr 'set-optimizer! "SGD")
  (tr 'set-momentum! 0.85)
  (let ((st (tr 'train-step! (X 'narrow 0 0 16) (Y 'narrow 0 0 16))))
    (assert (number? (dict-ref st 'loss #f)) "train-step! returns stats dict"))
  ;; Verify history dict & reset!
  (assert (> (length (dict-ref (tr 'history) 'train-loss)) 0) "history tracks train-loss")
  (shell-exec "rm -rf /tmp/litorch_test_trainer_ckpt"))

;; 9c. Trainer on GPT language modeling via fit-steps! + 'model-loss + CosineLRScheduler
(let* ((dev (torch-default-device))
       (gpt (GPT 16 12 2 2 32 'device dev))
       (sch (CosineLRScheduler 5e-3 5e-4 3 12))
       (tr  (Trainer gpt
                     'loss-fn 'model-loss
                     'optimizer "AdamW"
                     'lr 5e-3
                     'device dev
                     'grad-clip 1.0
                     'scheduler sch
                     'log-every #f))
       (fixed-x (tensor-randint 0 16 '(4 12) 'dtype 'int64))
       (fixed-y (tensor-randint 0 16 '(4 12) 'dtype 'int64))
       (h (tr 'fit-steps! (lambda () (list fixed-x fixed-y)) 12)))
  (let ((losses (dict-ref h 'train-loss)))
    (assert (= (length losses) 12) "fit-steps! ran 12 steps")
    (assert (< (list-ref losses 11) (car losses)) "GPT loss decreases under Trainer fit-steps!")))

(println "PASS: test_nnlib.scm")
