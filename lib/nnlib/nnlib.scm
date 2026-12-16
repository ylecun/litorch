;; ============================================================================
;; LiTorch Neural Network Module Library (`lib/nnlib`)
;; ============================================================================
;;
;; Load the entire standard deep learning module library with:
;;   (load "lib/nnlib/nnlib.scm")
;;
;; Included submodules:
;;   core.scm        — Module, Sequential, ModuleList, Residual, Identity, Flatten
;;   layers.scm      — Linear, Conv1d, Conv2d (Conv2D), Conv3d (Conv3D),
;;                     ConvTranspose2d, Embedding, Dropout
;;   activations.scm — ReLU, LeakyReLU, GELU, SiLU, ELU, Tanh, Sigmoid,
;;                     Softmax, LogSoftmax, Softplus
;;   pooling.scm     — MaxPool1d/2d/3d, AvgPool1d/2d/3d, AdaptiveAvgPool2d
;;   norm.scm        — LayerNorm, RMSNorm, BatchNorm1d, BatchNorm2d, GroupNorm
;;   attention.scm   — MultiHeadAttention, CausalSelfAttention, MLP, SwiGLUMLP,
;;                     TransformerBlock, TransformerEncoderBlock
;;   tokenizer.scm   — Tokenizer, CharTokenizer, WordTokenizer
;;   models.scm      — LeNet5, ResBlock2d, GPT (GPT2)
;;   ebm.scm         — EBM, LatentEBM, JointEmbeddingEBM, and canonical energy losses
;;   jepa.scm        — CTP-JEPA hierarchy (JEPAEncoder, MLPEncoder, Conv2DEncoder, PatchViTEncoder,
;;                     CausalPredictor, CausalTransformer/GRU/ConvPredictor, CTPJEPA,
;;                     ActionConditionedCTPJepa, LatentCTPJepa, HierarchicalCTPJepa, VICReg/SIGReg)
;;   memory.scm      — Differentiable Key-Value Associative Memory (`AssociativeMemory`, `KeyValueMemory`,
;;                     configurable similarity & normalization, optional FAISS top-m retrieval)
;;   train.scm       — DataLoader, Trainer, CosineLRScheduler, clip-grad-norm!,
;;                     classification-accuracy, evaluate-classifier

(load "lib/nnlib/core.scm")
(load "lib/nnlib/activations.scm")
(load "lib/nnlib/layers.scm")
(load "lib/nnlib/pooling.scm")
(load "lib/nnlib/norm.scm")
(load "lib/nnlib/attention.scm")
(load "lib/nnlib/tokenizer.scm")
(load "lib/nnlib/models.scm")
(load "lib/nnlib/ebm.scm")
(load "lib/nnlib/jepa.scm")
(load "lib/nnlib/memory.scm")
(load "lib/nnlib/hub.scm")
(load "lib/nnlib/train.scm")

;; When imported as a namespaced module (e.g. `(import "nnlib" as 'nn)`), also expose
;; all PyTorch `nn-*` functional primitives without the `nn-` prefix so callers can
;; write `(nn.linear x w b)`, `(nn.conv2d ...)`, `(nn.relu x)`, `(nn.mse-loss ...)`
;; right alongside `(nn.Linear ...)`, `(nn.Conv2d ...)`, `(nn.Sequential ...)`!
(let ((mod (current-module)))
  (when mod
    (for-each
      (lambda (kv)
        (unless (module-has? mod (car kv))
          (module-set! mod (car kv) (cdr kv))))
      (%global-symbols-with-prefix "nn-"))))
