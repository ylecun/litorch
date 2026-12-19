;; ============================================================================
;; packages/llm/model.scm — Modern Decoder-Only LLM Architecture in LiTorch
;; ============================================================================
;;
;; Implements the unified Llama / Qwen2 / Qwen3 / Mistral / Ministral 3 decoder
;; Transformer architecture as standard `lib/nnlib` `Module` subclasses:
;;   - `LLMRMSNorm`       : FP32-upcast RMSNorm (numerically exact in BF16/FP16/FP32)
;;   - `LLMLinear`        : Linear with optional `'lazy? #t` (zero-waste weight loading)
;;   - `LLMEmbedding`     : Embedding with optional `'lazy? #t`
;;   - `RoPECache`        : Precomputed Rotary Position Embeddings (Llama3/Qwen/Mistral)
;;   - `GQAAttention`     : Grouped-Query Attention + optional QK-RMSNorm (Qwen3),
;;                          optional QKV bias (Qwen2), sliding window, and KV-cache
;;   - `LLMSwiGLU`        : Gated SwiGLU MLP (`down(silu(gate(x)) * up(x))`)
;;   - `LLMDecoderBlock`  : Pre-RMSNorm Transformer decoder block
;;   - `CausalLM`         : Full autoregressive LLM with cached generation, top-k/top-p
;;                          sampling, repetition penalty, streaming callback, and chat!

;; -------------------- 1. Precision-Safe & Lazy-Allocating Base Layers --------------------

(define-class LLMRMSNorm (Module)
  "HF-exact RMSNorm computing variance in float32 before casting back to input dtype.
Usage: (LLMRMSNorm dim ['eps 1e-6] ['device 'cpu] ['dtype 'float32] ['lazy? #f])"
  (fields dim (eps 1e-6) dtype (weight #f))
  (constructor (d . opts)
    (let ((cfg (%nn-parse-opts opts '((eps . 1e-6) (device . cpu) (dtype . float32) (lazy? . #f)))))
      (setq dim    d
            eps    (* 1.0 (dict-ref cfg 'eps 1e-6))
            device (dict-ref cfg 'device 'cpu)
            dtype  (dict-ref cfg 'dtype 'float32))
      (unless (dict-ref cfg 'lazy? #f)
        (self 'reset-parameters!))))
  (method (reset-parameters!)
    (setq weight (tensor-ones (list dim) 'dtype dtype 'device device 'requires-grad #t))
    self)
  (method (set-weight! t)
    (setq weight t device (t 'device) dtype (t 'dtype))
    self)
  (method (move-own-parameters! dev)
    (when (tensor? weight) (setq weight (%nn-leaf-tensor weight dev)))
    self)
  (method (own-parameters) (if (tensor? weight) (list weight) '()))
  (method (forward x)
    (let* ((orig-dt (x 'dtype))
           (x32     (if (eq? orig-dt 'float32) x (x 'to 'float32)))
           (ms      ((x32 'pow 2.0) 'mean -1 #t))
           (normed  ((x32 'mul ((ms 'add eps) 'rsqrt)) 'to orig-dt)))
      (normed 'mul weight))))

(define-class LLMLinear (Module)
  "Linear layer `y = x W^T [+ b]` supporting `'lazy? #t` for zero-overhead checkpoint loading.
Usage: (LLMLinear in-f out-f ['bias #f] ['device 'cpu] ['dtype 'float32] ['lazy? #f])"
  (fields in-features out-features (use-bias #f) dtype (weight #f) (bias #f))
  (constructor (in-f out-f . opts)
    (let ((cfg (%nn-parse-opts opts '((bias . #f) (device . cpu) (dtype . float32) (lazy? . #f)))))
      (setq in-features  in-f
            out-features out-f
            use-bias     (dict-ref cfg 'bias #f)
            device       (dict-ref cfg 'device 'cpu)
            dtype        (dict-ref cfg 'dtype 'float32))
      (unless (dict-ref cfg 'lazy? #f)
        (self 'reset-parameters!))))
  (method (reset-parameters!)
    (let ((std (/ 1.0 (sqrt (* 1.0 in-features)))))
      (setq weight (((tensor-mul (tensor-randn (list out-features in-features)) std) 'to dtype device) 'requires-grad! #t)
            bias   (if use-bias
                       (tensor-zeros (list out-features) 'dtype dtype 'device device 'requires-grad #t)
                       #f)))
    self)
  (method (set-weight! t)
    (setq weight t device (t 'device) dtype (t 'dtype))
    self)
  (method (set-bias! t)
    (setq bias t use-bias (not (not t)))
    self)
  (method (move-own-parameters! dev)
    (when weight (setq weight (%nn-leaf-tensor weight dev)))
    (when bias   (setq bias   (%nn-leaf-tensor bias dev)))
    self)
  (method (own-parameters)
    (cond ((and (tensor? weight) (tensor? bias)) (list weight bias))
          ((tensor? weight) (list weight))
          (else '())))
  (method (forward x)
    (if (tensor? bias)
        (nn-linear x weight bias)
        (nn-linear x weight))))

(define-class LLMEmbedding (Module)
  "Token embedding table `[vocab-size, embed-dim]` supporting `'lazy? #t` checkpoint loading."
  (fields num-embeddings embedding-dim dtype (weight #f))
  (constructor (v d . opts)
    (let ((cfg (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f)))))
      (setq num-embeddings v
            embedding-dim  d
            device         (dict-ref cfg 'device 'cpu)
            dtype          (dict-ref cfg 'dtype 'float32))
      (unless (dict-ref cfg 'lazy? #f)
        (self 'reset-parameters!))))
  (method (reset-parameters!)
    (setq weight (((tensor-mul (tensor-randn (list num-embeddings embedding-dim)) 0.02) 'to dtype device) 'requires-grad! #t))
    self)
  (method (set-weight! t)
    (setq weight t device (t 'device) dtype (t 'dtype))
    self)
  (method (move-own-parameters! dev)
    (when (tensor? weight) (setq weight (%nn-leaf-tensor weight dev)))
    self)
  (method (own-parameters) (if (tensor? weight) (list weight) '()))
  (method (forward idx)
    (nn-embedding idx weight)))

;; -------------------- 2. Rotary Position Embeddings (RoPE) --------------------

(define (%llm-rotate-half x)
  (let* ((d  (quotient (x 'size -1) 2))
         (x1 (x 'narrow -1 0 d))
         (x2 (x 'narrow -1 d d)))
    (tensor-cat (list (- x2) x1) -1)))

(define (%llm-apply-rope x cos-t sin-t)
  ;; x: [B, n_heads, T, head_dim], cos-t/sin-t: [1, 1, T, head_dim]
  (+ (* x cos-t) (* (%llm-rotate-half x) sin-t)))

(define-class RoPECache ()
  "Precomputed Rotary Position Embedding (cos, sin) cache supporting standard RoPE,
Llama 3 smooth frequency scaling, and linear position scaling."
  (fields max-len head-dim theta device dtype cos-cache sin-cache)
  (constructor (mlen hdim th . opts)
    (let* ((cfg     (%nn-parse-opts opts '((device . cpu) (dtype . float32) (rope-scaling . #f))))
           (dev     (dict-ref cfg 'device 'cpu))
           (dt      (dict-ref cfg 'dtype 'float32))
           (scaling (dict-ref cfg 'rope-scaling #f)))
      (setq max-len  mlen
            head-dim hdim
            theta    (* 1.0 th)
            device   dev
            dtype    dt)
      (self '%build! scaling)))
  (method (%build! scaling)
    (no-grad
      (let* ((idx      (tensor-arange 0 head-dim 2 'dtype 'float32 'device device))
             (inv-freq (exp (* (- (/ idx (* 1.0 head-dim))) (log theta))))
             ;; Optional Llama 3 frequency scaling (`rope_type = "llama3"`)
             (inv-f2   (if (and (dict? scaling)
                                (let ((rt (or (dict-ref scaling "rope_type" #f)
                                              (dict-ref scaling "type" #f))))
                                  (and (string? rt) (string=? rt "llama3"))))
                           (let* ((factor  (* 1.0 (dict-ref scaling "factor" 8.0)))
                                  (lo-fac  (* 1.0 (dict-ref scaling "low_freq_factor" 1.0)))
                                  (hi-fac  (* 1.0 (dict-ref scaling "high_freq_factor" 4.0)))
                                  (old-ctx (* 1.0 (dict-ref scaling "original_max_position_embeddings" 8192.0)))
                                  (lo-wl   (/ old-ctx lo-fac))
                                  (hi-wl   (/ old-ctx hi-fac))
                                  (pi2     6.283185307179586)
                                  (vals    ((inv-freq 'to 'cpu) '->list))
                                  (scaled  (map (lambda (f)
                                                  (let ((wl (/ pi2 f)))
                                                    (cond
                                                      ((< wl hi-wl) f)
                                                      ((> wl lo-wl) (/ f factor))
                                                      (else
                                                       (let ((sm (/ (- (/ old-ctx wl) lo-fac) (- hi-fac lo-fac))))
                                                         (+ (* (- 1.0 sm) (/ f factor)) (* sm f)))))))
                                                vals)))
                             (tensor scaled 'dtype 'float32 'device device))
                           inv-freq))
             (pos-raw  (tensor-arange 0 max-len 'dtype 'float32 'device device))
             (pos      (if (and (dict? scaling)
                                (let ((rt (or (dict-ref scaling "rope_type" #f)
                                              (dict-ref scaling "type" #f))))
                                  (and (string? rt) (string=? rt "linear"))))
                           (/ pos-raw (* 1.0 (dict-ref scaling "factor" 1.0)))
                           pos-raw))
             (freqs    (tensor-outer pos inv-f2))
             (emb      (tensor-cat (list freqs freqs) -1)))
        (setq cos-cache (((cos emb) 'to dtype) 'reshape (list 1 1 max-len head-dim))
              sin-cache (((sin emb) 'to dtype) 'reshape (list 1 1 max-len head-dim)))))
    self)
  (method (slice start-pos seq-len)
    "Return `(cons cos sin)` slices of shape `[1, 1, seq-len, head-dim]`."
    (when (> (+ start-pos seq-len) max-len)
      (error (format "RoPECache: position ~a exceeds max-len ~a (pass larger 'max-seq-len)"
                     (+ start-pos seq-len) max-len)))
    (cons (cos-cache 'narrow 2 start-pos seq-len)
          (sin-cache 'narrow 2 start-pos seq-len)))
  (method (to! dev . rest)
    (let ((dt (if (pair? rest) (car rest) dtype)))
      (setq device dev dtype dt
            cos-cache (cos-cache 'to dt dev)
            sin-cache (sin-cache 'to dt dev)))
    self))

;; -------------------- 3. Grouped-Query Attention (GQA) + KV-Cache --------------------

(define (%llm-repeat-kv x n-rep)
  (if (= n-rep 1)
      x
      (let* ((B  (x 'size 0))
             (kv (x 'size 1))
             (S  (x 'size 2))
             (D  (x 'size 3)))
        ((((x 'unsqueeze 2) 'expand (list B kv n-rep S D)) 'contiguous)
         'reshape (list B (* kv n-rep) S D)))))

(define (%llm-make-causal-mask T S start-pos sliding-window dev dtype)
  ;; Additive attention mask [1, 1, T, S] with 0.0 for allowed and -1e9 for masked.
  (let* ((rows  (tensor-arange start-pos (+ start-pos T) 'dtype 'int64 'device dev))
         (cols  (tensor-arange 0 S 'dtype 'int64 'device dev))
         (r2    (rows 'reshape (list T 1)))
         (c2    (cols 'reshape (list 1 S)))
         (allow (tensor-le c2 r2))
         (allow2 (if (and sliding-window (> sliding-window 0))
                     (tensor-logical-and allow (tensor-gt c2 (- r2 sliding-window)))
                     allow))
         (zeros (tensor-zeros (list T S) 'dtype dtype 'device dev))
         (neginf (tensor-full (list T S) -1e9 'dtype dtype 'device dev)))
    ((tensor-where allow2 zeros neginf) 'reshape (list 1 1 T S))))

(define-class GQAAttention (Module)
  "Grouped-Query Self-Attention with RoPE, optional QK-RMSNorm (Qwen3), optional QKV bias (Qwen2),
optional sliding window (Mistral), and incremental KV-cache."
  (fields hidden-size n-heads n-kv-heads head-dim qkv-bias? qk-norm? sliding-window
          q-proj k-proj v-proj o-proj q-norm k-norm)
  (constructor (hsize nh nkv hdim . opts)
    (assert (= (modulo nh nkv) 0) "GQAAttention: num-heads must be divisible by num-kv-heads")
    (let* ((cfg    (%nn-parse-opts opts '((qkv-bias? . #f) (qk-norm? . #f) (rms-eps . 1e-6)
                                          (sliding-window . #f) (device . cpu) (dtype . float32)
                                          (lazy? . #f))))
           (dev    (dict-ref cfg 'device 'cpu))
           (dt     (dict-ref cfg 'dtype 'float32))
           (lazy?  (dict-ref cfg 'lazy? #f))
           (qbias  (dict-ref cfg 'qkv-bias? #f))
           (qkn    (dict-ref cfg 'qk-norm? #f))
           (eps    (dict-ref cfg 'rms-eps 1e-6))
           (sw     (dict-ref cfg 'sliding-window #f)))
      (setq hidden-size    hsize
            n-heads        nh
            n-kv-heads     nkv
            head-dim       hdim
            qkv-bias?      qbias
            qk-norm?       qkn
            sliding-window sw
            device         dev
            q-proj (LLMLinear hsize (* nh hdim)  'bias qbias 'device dev 'dtype dt 'lazy? lazy?)
            k-proj (LLMLinear hsize (* nkv hdim) 'bias qbias 'device dev 'dtype dt 'lazy? lazy?)
            v-proj (LLMLinear hsize (* nkv hdim) 'bias qbias 'device dev 'dtype dt 'lazy? lazy?)
            o-proj (LLMLinear (* nh hdim) hsize  'bias #f    'device dev 'dtype dt 'lazy? lazy?)
            q-norm (if qkn (LLMRMSNorm hdim 'eps eps 'device dev 'dtype dt 'lazy? lazy?) #f)
            k-norm (if qkn (LLMRMSNorm hdim 'eps eps 'device dev 'dtype dt 'lazy? lazy?) #f))))
  (method (submodules)
    (let ((base (list q-proj k-proj v-proj o-proj)))
      (if qk-norm? (append base (list q-norm k-norm)) base)))
  (method (forward x cos-t sin-t . rest)
    (let* ((kv-cache  (if (>= (length rest) 1) (car rest) #f))
           (start-pos (if (>= (length rest) 2) (cadr rest) 0))
           (B (x 'size 0))
           (T (x 'size 1))
           (q-raw ((q-proj x) 'reshape (list B T n-heads head-dim)))
           (k-raw ((k-proj x) 'reshape (list B T n-kv-heads head-dim)))
           (v     (((v-proj x) 'reshape (list B T n-kv-heads head-dim)) 'transpose 1 2))
           ;; Qwen3 per-head QK-RMSNorm applied over head_dim before RoPE
           (q-n   (if q-norm (q-norm q-raw) q-raw))
           (k-n   (if k-norm (k-norm k-raw) k-raw))
           (q     (%llm-apply-rope (q-n 'transpose 1 2) cos-t sin-t))
           (k     (%llm-apply-rope (k-n 'transpose 1 2) cos-t sin-t)))
      ;; Update per-layer KV-cache (pair `(k . v)` mutated in place)
      (when kv-cache
        (let ((prev-k (car kv-cache))
              (prev-v (cdr kv-cache)))
          (when prev-k
            (setq k (tensor-cat (list prev-k k) 2)
                  v (tensor-cat (list prev-v v) 2)))
          (set-car! kv-cache k)
          (set-cdr! kv-cache v)))
      (let* ((S      (k 'size 2))
             (n-rep  (quotient n-heads n-kv-heads))
             (k-full (%llm-repeat-kv k n-rep))
             (v-full (%llm-repeat-kv v n-rep))
             (use-fast-causal? (and (> T 1) (= start-pos 0) (not sliding-window)))
             (use-decode-fast? (and (= T 1) (or (not sliding-window) (<= S sliding-window))))
             (y (cond
                  (use-fast-causal?
                   (nn-scaled-dot-product-attention q k-full v-full #f #t))
                  (use-decode-fast?
                   (nn-scaled-dot-product-attention q k-full v-full #f #f))
                  (else
                   (let ((mask (%llm-make-causal-mask T S start-pos sliding-window (q 'device) (q 'dtype))))
                     (nn-scaled-dot-product-attention q k-full v-full mask #f)))))
             (merged (((y 'transpose 1 2) 'contiguous) 'reshape (list B T (* n-heads head-dim)))))
        (o-proj merged)))))

;; -------------------- 4. SwiGLU MLP & Decoder Block --------------------

(define-class LLMSwiGLU (Module)
  "Gated SwiGLU feed-forward network: `down(silu(gate(x)) * up(x))`."
  (fields hidden-size intermediate-size w-gate w-up w-down)
  (constructor (hsize inter . opts)
    (let* ((cfg   (%nn-parse-opts opts '((device . cpu) (dtype . float32) (lazy? . #f))))
           (dev   (dict-ref cfg 'device 'cpu))
           (dt    (dict-ref cfg 'dtype 'float32))
           (lazy? (dict-ref cfg 'lazy? #f)))
      (setq hidden-size       hsize
            intermediate-size inter
            device            dev
            w-gate (LLMLinear hsize inter 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            w-up   (LLMLinear hsize inter 'bias #f 'device dev 'dtype dt 'lazy? lazy?)
            w-down (LLMLinear inter hsize 'bias #f 'device dev 'dtype dt 'lazy? lazy?))))
  (method (submodules) (list w-gate w-up w-down))
  (method (forward x)
    (w-down (* (nn-silu (w-gate x)) (w-up x)))))

(define-class LLMDecoderBlock (Module)
  "Pre-RMSNorm Transformer decoder block (`RMSNorm -> GQA -> + -> RMSNorm -> SwiGLU -> +`)."
  (fields ln1 attn ln2 mlp)
  (constructor (hsize nh nkv hdim inter . opts)
    (let* ((cfg   (%nn-parse-opts opts '((rms-eps . 1e-6) (qkv-bias? . #f) (qk-norm? . #f)
                                         (sliding-window . #f) (device . cpu) (dtype . float32)
                                         (lazy? . #f))))
           (dev   (dict-ref cfg 'device 'cpu))
           (dt    (dict-ref cfg 'dtype 'float32))
           (lazy? (dict-ref cfg 'lazy? #f))
           (eps   (dict-ref cfg 'rms-eps 1e-6)))
      (setq device dev
            ln1  (LLMRMSNorm hsize 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            attn (GQAAttention hsize nh nkv hdim
                               'qkv-bias? (dict-ref cfg 'qkv-bias? #f)
                               'qk-norm?  (dict-ref cfg 'qk-norm? #f)
                               'rms-eps   eps
                               'sliding-window (dict-ref cfg 'sliding-window #f)
                               'device dev 'dtype dt 'lazy? lazy?)
            ln2  (LLMRMSNorm hsize 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            mlp  (LLMSwiGLU hsize inter 'device dev 'dtype dt 'lazy? lazy?))))
  (method (submodules) (list ln1 attn ln2 mlp))
  (method (forward x cos-t sin-t . rest)
    (let* ((kv-cache  (if (>= (length rest) 1) (car rest) #f))
           (start-pos (if (>= (length rest) 2) (cadr rest) 0))
           (h (+ x (attn (ln1 x) cos-t sin-t kv-cache start-pos))))
      (+ h (mlp (ln2 h))))))

;; -------------------- 5. Sampling Helpers --------------------

(define (%llm-sample-next-token logits-1d temperature top-k top-p rep-penalty seen-ids)
  ;; logits-1d: 1D tensor of shape [V]
  (let* ((l32 ((logits-1d 'detach) 'to 'float32 'cpu)))
    ;; Optional repetition penalty (Keskar et al. / HF standard)
    (when (and (> rep-penalty 1.0) (pair? seen-ids))
      (let ((uniq '()))
        (for-each (lambda (id) (unless (member id uniq) (set! uniq (cons id uniq)))) seen-ids)
        (for-each
          (lambda (id)
            (let ((v ((l32 'ref id) 'item)))
              (l32 'set! id (if (< v 0.0) (* v rep-penalty) (/ v rep-penalty)))))
          uniq)))
    (if (<= temperature 1e-5)
        ;; Greedy argmax
        ((l32 'argmax) 'item)
        (let* ((scaled (/ l32 (* 1.0 temperature)))
               (V      (scaled 'size 0))
               (k      (if (and top-k (> top-k 0) (< top-k V)) top-k V))
               (tk     (scaled 'topk k))
               (vals   (car tk))
               (idxs   (cadr tk))
               (probs  (nn-softmax vals 0))
               (p-list (probs '->list))
               (i-list (idxs '->list)))
          ;; Top-p (nucleus) filtering
          (let* ((filtered
                  (if (and top-p (> top-p 0.0) (< top-p 1.0))
                      (let lp ((ps p-list) (is i-list) (cum 0.0) (ap '()) (ai '()))
                        (if (null? ps)
                            (cons (reverse ap) (reverse ai))
                            (let ((p (car ps)) (id (car is)))
                              (if (and (> cum top-p) (pair? ap))
                                  (cons (reverse ap) (reverse ai))
                                  (lp (cdr ps) (cdr is) (+ cum p) (cons p ap) (cons id ai))))))
                      (cons p-list i-list)))
                 (fps   (car filtered))
                 (fis   (cdr filtered))
                 (total (fold-left + 0.0 fps))
                 (u     (* ((tensor-rand '(1)) 'item) total)))
            (let lp ((ps fps) (is fis) (acc 0.0))
              (cond ((null? (cdr ps)) (car is))
                    ((<= u (+ acc (car ps))) (car is))
                    (else (lp (cdr ps) (cdr is) (+ acc (car ps)))))))))))

;; -------------------- 6. Full CausalLM Class --------------------

(define-class CausalLM (Module)
  "Unified modern decoder-only Causal Language Model (`Llama 3`, `Qwen2/2.5`, `Qwen3`, `Mistral`, `Ministral 3`).
Supports full PyTorch autograd (training/fine-tuning) AND fast KV-cached autoregressive generation."
  (fields config arch vocab-size hidden-size num-layers num-heads num-kv-heads
          head-dim intermediate-size rms-eps rope-theta max-seq-len
          tie-embeddings? qkv-bias? qk-norm? sliding-window dtype
          tok-emb layers ln-f lm-head rope)
  (constructor (cfg-dict . opts)
    (let* ((ocfg  (%nn-parse-opts opts '((device . cpu) (dtype . float32) (max-seq-len . #f) (lazy? . #f))))
           (dev   (dict-ref ocfg 'device 'cpu))
           (dt    (dict-ref ocfg 'dtype 'float32))
           (lazy? (dict-ref ocfg 'lazy? #f))
           (mtype (dict-ref cfg-dict "model_type" "llama"))
           (vs    (dict-ref cfg-dict "vocab_size" 32000))
           (hs    (dict-ref cfg-dict "hidden_size" 512))
           (nl    (dict-ref cfg-dict "num_hidden_layers" 4))
           (nh    (dict-ref cfg-dict "num_attention_heads" 8))
           (nkv   (dict-ref cfg-dict "num_key_value_heads" nh))
           (hdim  (dict-ref cfg-dict "head_dim" (quotient hs nh)))
           (inter (dict-ref cfg-dict "intermediate_size" (* 4 hs)))
           (eps   (* 1.0 (dict-ref cfg-dict "rms_norm_eps" 1e-6)))
           (rth   (* 1.0 (dict-ref cfg-dict "rope_theta" 10000.0)))
           (tie?  (dict-ref cfg-dict "tie_word_embeddings" #f))
           (qbias (dict-ref cfg-dict "attention_bias" (string=? mtype "qwen2")))
           (qkn?  (or (dict-ref cfg-dict "qk_norm" #f) (string=? mtype "qwen3")))
           (sw    (let ((w (dict-ref cfg-dict "sliding_window" #f)))
                    (if (and (integer? w) (> w 0)) w #f)))
           (mpos  (or (dict-ref ocfg 'max-seq-len #f)
                      (min 8192 (dict-ref cfg-dict "max_position_embeddings" 4096))))
           (rscal (dict-ref cfg-dict "rope_scaling" #f)))
      (setq config            cfg-dict
            arch              mtype
            vocab-size        vs
            hidden-size       hs
            num-layers        nl
            num-heads         nh
            num-kv-heads      nkv
            head-dim          hdim
            intermediate-size inter
            rms-eps           eps
            rope-theta        rth
            max-seq-len       mpos
            tie-embeddings?   (not (not tie?))
            qkv-bias?         (not (not qbias))
            qk-norm?          (not (not qkn?))
            sliding-window    sw
            device            dev
            dtype             dt
            tok-emb (LLMEmbedding vs hs 'device dev 'dtype dt 'lazy? lazy?)
            layers  (let lp ((i 0) (acc '()))
                      (if (>= i nl)
                          (reverse acc)
                          (lp (+ i 1)
                              (cons (LLMDecoderBlock hs nh nkv hdim inter
                                                     'rms-eps eps
                                                     'qkv-bias? qkv-bias?
                                                     'qk-norm?  qk-norm?
                                                     'sliding-window sw
                                                     'device dev 'dtype dt 'lazy? lazy?)
                                    acc))))
            ln-f    (LLMRMSNorm hs 'eps eps 'device dev 'dtype dt 'lazy? lazy?)
            lm-head (if tie-embeddings?
                        #f
                        (LLMLinear hs vs 'bias #f 'device dev 'dtype dt 'lazy? lazy?))
            rope    (RoPECache mpos hdim rth 'device dev 'dtype dt 'rope-scaling rscal))))

  (method (submodules)
    (let ((base (cons tok-emb (append layers (list ln-f)))))
      (if lm-head (append base (list lm-head)) base)))

  (method (make-kv-cache)
    "Allocate a fresh empty per-layer KV-cache list for incremental generation."
    (let lp ((i 0) (acc '()))
      (if (>= i num-layers) acc (lp (+ i 1) (cons (cons #f #f) acc)))))

  (method (forward-cached input-ids kv-caches start-pos)
    "Run forward pass on `[B, T]` integer token tensor with optional per-layer `kv-caches` and `start-pos`.
Returns logits `[B, T, vocab-size]`."
    (let* ((T    (input-ids 'size 1))
           (cs   (rope 'slice start-pos T))
           (cos-t (car cs))
           (sin-t (cdr cs))
           (h    (tok-emb input-ids)))
      (let lp ((ls layers) (cs-list (or kv-caches '())))
        (when (pair? ls)
          (let ((kvc (if (pair? cs-list) (car cs-list) #f)))
            (setq h ((car ls) h cos-t sin-t kvc start-pos))
            (lp (cdr ls) (if (pair? cs-list) (cdr cs-list) '())))))
      (setq h (ln-f h))
      (if lm-head
          (lm-head h)
          (nn-linear h (field tok-emb 'weight)))))

  (method (forward input-ids)
    "Full sequence forward pass (no KV-cache, autograd-compatible): `[B, T] -> [B, T, vocab-size]`."
    (self 'forward-cached input-ids #f 0))

  (method (generate prompt-ids . opts)
    "Autoregressively generate tokens using the incremental KV-cache.
`prompt-ids` may be a list of ints or a 1D/2D Tensor.
Options:
  `'max-new-tokens 64`   `'temperature 0.7`   `'top-k 40`   `'top-p 0.9`
  `'repetition-penalty 1.0`   `'eos-ids '()`   `'on-token #f` (called with `(on-token token-id)` per step)
Returns the full list of `(append prompt-ids generated-ids)`."
    (let* ((cfg    (%nn-parse-opts opts '((max-new-tokens . 64) (temperature . 0.7)
                                          (top-k . 40) (top-p . 0.9) (repetition-penalty . 1.0)
                                          (eos-ids . ()) (on-token . #f))))
           (max-nt (dict-ref cfg 'max-new-tokens 64))
           (temp   (* 1.0 (dict-ref cfg 'temperature 0.7)))
           (topk   (dict-ref cfg 'top-k 40))
           (topp   (* 1.0 (dict-ref cfg 'top-p 0.9)))
           (rpen   (* 1.0 (dict-ref cfg 'repetition-penalty 1.0)))
           (eoses  (dict-ref cfg 'eos-ids '()))
           (on-tok (dict-ref cfg 'on-token #f))
           (p-list (if (tensor? prompt-ids)
                       ((prompt-ids 'flatten) '->list)
                       prompt-ids))
           (n-p    (length p-list))
           (kvc    (self 'make-kv-cache)))
      (assert (> n-p 0) "CausalLM.generate: prompt-ids must be non-empty")
      (no-grad
        ;; 1. Prefill full prompt in one parallel forward pass
        (let* ((p-t    ((tensor p-list 'dtype 'int64 'device device) 'reshape (list 1 n-p)))
               (logits (self 'forward-cached p-t kvc 0))
               (last-l ((logits 'select 0 0) 'select 0 (- n-p 1)))
               (next   (%llm-sample-next-token last-l temp topk topp rpen p-list))
               (gen    '())
               (all    p-list))
          ;; 2. Incremental 1-token KV-cached decode loop
          (let lp ((step 0) (pos n-p) (tok next))
            (cond
              ((or (>= step max-nt) (member tok eoses))
               (append p-list (reverse gen)))
              (else
               (set! gen (cons tok gen))
               (set! all (cons tok all))
               (when (procedure? on-tok) (on-tok tok))
               (if (>= (+ step 1) max-nt)
                   (append p-list (reverse gen))
                   (let* ((in-t  ((tensor (list tok) 'dtype 'int64 'device device) 'reshape '(1 1)))
                          (lg    (self 'forward-cached in-t kvc pos))
                          (l1    ((lg 'select 0 0) 'select 0 0))
                          (nxt   (%llm-sample-next-token l1 temp topk topp rpen all)))
                     (lp (+ step 1) (+ pos 1) nxt))))))))))

  (method (chat tokenizer messages . opts)
    "High-level chat helper: formats `messages` (list of `(role . content)` pairs),
encodes with `tokenizer`, runs KV-cached generation, and returns the decoded assistant reply string.
Pass `'stream? #t` to print tokens live as they are generated, `'template 'chatml/'llama3/'mistral`,
plus any `generate` options (`'max-new-tokens`, `'temperature`, `'top-k`, `'top-p`, `'thinking?`)."
    (let* ((cfg     (%nn-parse-opts opts '((template . #f) (thinking? . #t) (stream? . #f)
                                           (max-new-tokens . 128) (temperature . 0.7)
                                           (top-k . 40) (top-p . 0.9) (repetition-penalty . 1.0))))
           (tmpl    (or (dict-ref cfg 'template #f)
                        (cond ((string=? arch "llama") 'llama3)
                              ((or (string=? arch "mistral") (string=? arch "mistral3")) 'mistral)
                              (else 'chatml))))
           (prompt  (llm-format-chat messages 'template tmpl 'thinking? (dict-ref cfg 'thinking? #t)))
           (p-ids   (tokenizer 'encode prompt))
           (n-p     (length p-ids))
           (stream? (dict-ref cfg 'stream? #f))
           (eoses   (tokenizer 'eos-ids))
           (out-ids (self 'generate p-ids
                          'max-new-tokens (dict-ref cfg 'max-new-tokens 128)
                          'temperature    (dict-ref cfg 'temperature 0.7)
                          'top-k          (dict-ref cfg 'top-k 40)
                          'top-p          (dict-ref cfg 'top-p 0.9)
                          'repetition-penalty (dict-ref cfg 'repetition-penalty 1.0)
                          'eos-ids        eoses
                          'on-token       (if stream?
                                              (lambda (tid)
                                                (display (tokenizer 'decode (list tid) #f)))
                                              #f))))
      (when stream? (newline))
      ;; Slice out only the newly generated portion
      (let lp ((xs out-ids) (skip n-p))
        (if (or (<= skip 0) (null? xs))
            (tokenizer 'decode xs #t)
            (lp (cdr xs) (- skip 1))))))

  (method (summary)
    (format "CausalLM(arch=~a, layers=~a, hidden=~a, heads=~a/~a, head_dim=~a, vocab=~a, tie=~a, qk_norm=~a, dtype=~a, device=~a, params=~a)"
            arch num-layers hidden-size num-heads num-kv-heads head-dim vocab-size
            tie-embeddings? qk-norm? dtype device (self 'num-parameters))))
