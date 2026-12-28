;; lib/nnlib/attention.scm — Attention & Transformer Building Blocks
;;
;; Provides: MultiHeadAttention, CausalSelfAttention, MLP, SwiGLUMLP,
;;           TransformerBlock (decoder), TransformerEncoderBlock (encoder)

(define-class MultiHeadAttention (Module)
  "General Multi-Head Scaled Dot-Product Attention supporting both self-attention `(mha x)`
and cross-attention `(mha q k v [attn-mask=#f] [is-causal?=#f])`.
Usage: (MultiHeadAttention embed-dim num-heads ['dropout 0.0] ['bias #t] ['device 'cpu])"
  (fields n-embd n-head head-dim q-proj k-proj v-proj out-proj drop)
  (constructor (embd heads . opts)
    (assert (= (modulo embd heads) 0) "MultiHeadAttention: embed-dim must be divisible by num-heads")
    (let* ((cfg  (%nn-parse-opts opts '((dropout . 0.0) (bias . #t) (device . cpu))))
           (dev  (dict-ref cfg 'device 'cpu))
           (ub   (dict-ref cfg 'bias #t))
           (dp   (dict-ref cfg 'dropout 0.0)))
      (setq n-embd   embd
            n-head   heads
            head-dim (quotient embd heads)
            device   dev
            q-proj   (Linear embd embd 'bias ub 'device dev 'init-std 0.02)
            k-proj   (Linear embd embd 'bias ub 'device dev 'init-std 0.02)
            v-proj   (Linear embd embd 'bias ub 'device dev 'init-std 0.02)
            out-proj (Linear embd embd 'bias ub 'device dev 'init-std 0.02)
            drop     (Dropout dp))))
  (method (submodules)
    (list q-proj k-proj v-proj out-proj drop))
  (method (forward q-in . rest)
    ;; Supports (mha x) for self-attention or (mha q k v [attn-mask] [is-causal?])
    (let* ((k-in    (if (>= (length rest) 1) (car rest) q-in))
           (v-in    (if (>= (length rest) 2) (cadr rest) k-in))
           (mask    (if (>= (length rest) 3) (caddr rest) #f))
           (causal? (if (>= (length rest) 4) (cadddr rest) #f))
           (merged  (nn-mha-sdpa (q-proj q-in) (k-proj k-in) (v-proj v-in) n-head mask causal?)))
      (drop (out-proj merged)))))

(define-class CausalSelfAttention (Module)
  "GPT-2 Multi-Head Causal Self-Attention with fused QKV projection, causal SDPA,
and GPT-2 scaled residual projection init (`0.02 / sqrt(2 * n-layer)`).
Usage: (CausalSelfAttention embed-dim num-heads ['n-layer 1] ['dropout 0.0] ['bias #t] ['device 'cpu])"
  (fields n-embd n-head head-dim c-attn c-proj drop)
  (constructor (embd heads . opts)
    (assert (= (modulo embd heads) 0) "CausalSelfAttention: embed-dim must be divisible by num-heads")
    (let* ((cfg    (%nn-parse-opts opts '((n-layer . 1) (dropout . 0.0) (bias . #t) (device . cpu))))
           (nl     (dict-ref cfg 'n-layer 1))
           (dp     (dict-ref cfg 'dropout 0.0))
           (ub     (dict-ref cfg 'bias #t))
           (dev    (dict-ref cfg 'device 'cpu))
           (r-std  (/ 0.02 (sqrt (* 2.0 nl)))))
      (setq n-embd   embd
            n-head   heads
            head-dim (quotient embd heads)
            device   dev
            c-attn   (Linear embd (* 3 embd) 'bias ub 'device dev 'init-std 0.02)
            c-proj   (Linear embd embd 'bias ub 'device dev 'init-std r-std)
            drop     (Dropout dp))))
  (method (submodules)
    (list c-attn c-proj drop))
  (method (forward x)
    (drop (c-proj (nn-qkv-sdpa (c-attn x) n-head #f #t)))))

(define-class MLP (Module)
  "GPT-2 position-wise feed-forward network: `Linear(C -> hidden) -> GELU -> Linear(hidden -> C) -> Dropout`.
Usage: (MLP embed-dim ['hidden-dim (* 4 embed-dim)] ['n-layer 1] ['dropout 0.0] ['bias #t] ['device 'cpu])"
  (fields c-fc act c-proj drop)
  (constructor (embd . opts)
    (let* ((cfg   (%nn-parse-opts opts '((hidden-dim . #f) (n-layer . 1) (dropout . 0.0) (bias . #t) (device . cpu))))
           (hid   (let ((h (dict-ref cfg 'hidden-dim #f))) (if h h (* 4 embd))))
           (nl    (dict-ref cfg 'n-layer 1))
           (dp    (dict-ref cfg 'dropout 0.0))
           (ub    (dict-ref cfg 'bias #t))
           (dev   (dict-ref cfg 'device 'cpu))
           (r-std (/ 0.02 (sqrt (* 2.0 nl)))))
      (setq device dev
            c-fc   (Linear embd hid 'bias ub 'device dev 'init-std 0.02)
            act    (GELU)
            c-proj (Linear hid embd 'bias ub 'device dev 'init-std r-std)
            drop   (Dropout dp))))
  (method (submodules)
    (list c-fc act c-proj drop))
  (method (forward x)
    (drop (c-proj (act (c-fc x))))))

(define-class SwiGLUMLP (Module)
  "Modern gated feed-forward MLP (LLaMA / Gemma / Mistral): `down(SiLU(gate(x)) * up(x))`
with fused single-GEMM `w-gate-up` projection (`D -> 2*hidden`) and packed C++/Triton SwiGLU.
Usage: (SwiGLUMLP embed-dim ['hidden-dim ...] ['n-layer 1] ['dropout 0.0] ['device 'cpu])"
  (fields w-gate-up w-down drop)
  (constructor (embd . opts)
    (let* ((raw-hid     (inexact->exact (floor (* (/ 8.0 3.0) embd))))
           (align       (if (>= embd 128) 64 16))
           (default-hid (* align (quotient (+ raw-hid (- align 1)) align)))
           (cfg   (%nn-parse-opts opts '((hidden-dim . #f) (n-layer . 1) (dropout . 0.0) (device . cpu))))
           (hid   (let ((h (dict-ref cfg 'hidden-dim #f))) (if h h default-hid)))
           (nl    (dict-ref cfg 'n-layer 1))
           (dp    (dict-ref cfg 'dropout 0.0))
           (dev   (dict-ref cfg 'device 'cpu))
           (r-std (/ 0.02 (sqrt (* 2.0 nl)))))
      (setq device    dev
            w-gate-up (Linear embd (* 2 hid) 'bias #f 'device dev 'init-std 0.02)
            w-down    (Linear hid embd 'bias #f 'device dev 'init-std r-std)
            drop      (Dropout dp))))
  (method (submodules)
    (list w-gate-up w-down drop))
  (method (forward x)
    (let* ((gu    (w-gate-up x))
           (gated (if (and *nn-use-triton* (%nn-gpu-tensor? gu) (%nn-ensure-triton!))
                      (%nn-triton-swiglu-packed-fn gu)
                      (let ((parts (gu 'chunk 2 -1)))
                        ((nn-silu (car parts)) 'mul (cadr parts))))))
      (drop (w-down gated)))))

(define-class TransformerBlock (Module)
  "Pre-LayerNorm / Pre-RMSNorm causal decoder block:
  x = x + CausalSelfAttention(Norm1(x))
  x = x + MLP(Norm2(x))
Automatically fuses `Residual-Add + RMSNorm` across sublayers and adjacent blocks when `'norm 'rmsnorm`!
Usage: (TransformerBlock embed-dim num-heads ['n-layer 1] ['dropout 0.0] ['norm 'layernorm] ['mlp 'gelu] ['device 'cpu])"
  (fields ln1 attn ln2 mlp rmsnorm?)
  (constructor (embd heads . opts)
    (let* ((cfg    (%nn-parse-opts opts '((n-layer . 1) (dropout . 0.0) (norm . layernorm) (mlp . gelu) (device . cpu))))
           (nl     (dict-ref cfg 'n-layer 1))
           (dp     (dict-ref cfg 'dropout 0.0))
           (nk     (dict-ref cfg 'norm 'layernorm))
           (mk     (dict-ref cfg 'mlp 'gelu))
           (dev    (dict-ref cfg 'device 'cpu))
           (is-rms (eq? nk 'rmsnorm))
           (mk-norm (lambda () (if is-rms (RMSNorm embd 'device dev) (LayerNorm embd 'device dev))))
           (mk-mlp  (lambda () (if (eq? mk 'swiglu)
                                   (SwiGLUMLP embd 'n-layer nl 'dropout dp 'device dev)
                                   (MLP embd 'n-layer nl 'dropout dp 'device dev)))))
      (setq device   dev
            rmsnorm? is-rms
            ln1      (mk-norm)
            attn     (CausalSelfAttention embd heads 'n-layer nl 'dropout dp 'device dev)
            ln2      (mk-norm)
            mlp      (mk-mlp))))
  (method (submodules)
    (list ln1 attn ln2 mlp))
  (method (forward x)
    (let* ((d  (x 'device))
           (x0 (if (and (torch-autocast-enabled? d)
                        (not (eq? (x 'dtype) (torch-autocast-dtype d))))
                   (x 'to (torch-autocast-dtype d))
                   x))
           (a  (attn (ln1 x0)))
           (p2 (ln2 'forward-add a x0)))
      ((cadr p2) 'add (mlp (car p2)))))
  (method (forward-stream prev-delta prev-res)
    "Chained residual-stream step for multi-layer Transformer stacks: fuses `prev-res + prev-delta`
into `ln1` (`RMSNorm` or `LayerNorm`), and `res1 + attn` into `ln2`, returning `(list mlp-delta res2)`."
    (let* ((p1 (if prev-delta
                   (ln1 'forward-add prev-delta prev-res)
                   (list (ln1 prev-res) prev-res)))
           (a  (attn (car p1)))
           (p2 (ln2 'forward-add a (cadr p1))))
      (list (mlp (car p2)) (cadr p2)))))

(define-class TransformerEncoderBlock (Module)
  "Pre-LayerNorm bidirectional Transformer encoder block (BERT / ViT style):
  x = x + MultiHeadAttention(LayerNorm(x))
  x = x + MLP(LayerNorm(x))
Usage: (TransformerEncoderBlock embed-dim num-heads ['n-layer 1] ['dropout 0.0] ['device 'cpu])"
  (fields ln1 attn ln2 mlp)
  (constructor (embd heads . opts)
    (let* ((cfg (%nn-parse-opts opts '((n-layer . 1) (dropout . 0.0) (device . cpu))))
           (nl  (dict-ref cfg 'n-layer 1))
           (dp  (dict-ref cfg 'dropout 0.0))
           (dev (dict-ref cfg 'device 'cpu)))
      (setq device dev
            ln1  (LayerNorm embd 'device dev)
            attn (MultiHeadAttention embd heads 'dropout dp 'device dev)
            ln2  (LayerNorm embd 'device dev)
            mlp  (MLP embd 'n-layer nl 'dropout dp 'device dev))))
  (method (submodules)
    (list ln1 attn ln2 mlp))
  (method (forward x . rest)
    (let* ((mask (if (pair? rest) (car rest) #f))
           (d    (x 'device))
           (x0   (if (and (torch-autocast-enabled? d)
                          (not (eq? (x 'dtype) (torch-autocast-dtype d))))
                     (x 'to (torch-autocast-dtype d))
                     x))
           (h    (ln1 x0))
           (a    (attn h h h mask #f))
           (p2   (ln2 'forward-add a x0)))
      ((cadr p2) 'add (mlp (car p2))))))
