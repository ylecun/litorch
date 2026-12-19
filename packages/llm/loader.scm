;; ============================================================================
;; packages/llm/loader.scm — Hugging Face Sharded .safetensors Loader & Saver
;; ============================================================================
;;
;; Supports:
;;   - Local Hugging Face directories (`llm-load-local dir [opts...]`)
;;   - Direct Hugging Face Hub repo IDs (`llm-load "Qwen/Qwen3-4B" [opts...]`)
;;   - Both single `model.safetensors` and multi-shard `model.safetensors.index.json`
;;   - Standard decoder checkpoints (`model.*`) AND multimodal wrappers
;;     (`text_config` + `language_model.model.*`, used by Ministral 3 / Mistral Small 3.x)
;;   - Saving fine-tuned LiTorch `CausalLM` checkpoints back to HF format (`llm-save-checkpoint`)

(define (%llm-dict-has-str? d key)
  (not (eq? (dict-ref d key '__missing__) '__missing__)))

(define (%llm-build-weight-map dir)
  "Return `(cons weight-map-dict shard-count)` for HF model directory `dir`."
  (let ((idx-path (string-append dir "/model.safetensors.index.json"))
        (one-path (string-append dir "/model.safetensors")))
    (cond
      ((file-exists? idx-path)
       (let* ((idx-json (llm-json-parse-file idx-path))
              (wmap-raw (dict-ref idx-json "weight_map" #f))
              (wmap     (make-dict))
              (shards   '()))
         (unless (dict? wmap-raw)
           (error (format "llm-load: invalid model.safetensors.index.json in ~a" dir)))
         (for-each
           (lambda (k)
             (let ((sh (dict-ref wmap-raw k)))
               (dict-set! wmap k (string-append dir "/" sh))
               (unless (member sh shards) (set! shards (cons sh shards)))))
           (dict-keys wmap-raw))
         (cons wmap (length shards))))
      ((file-exists? one-path)
       (let ((wmap (make-dict)))
         (for-each (lambda (k) (dict-set! wmap k one-path))
                   (safetensors-keys one-path))
         (cons wmap 1)))
      (else
       (error (format "llm-load: neither model.safetensors nor model.safetensors.index.json found in ~a" dir))))))

(define (%llm-detect-prefix wmap)
  "Detect whether checkpoint uses `language_model.model.` (multimodal wrapper) or `model.`."
  (cond
    ((%llm-dict-has-str? wmap "language_model.model.embed_tokens.weight")
     (cons "language_model.model." "language_model."))
    ((%llm-dict-has-str? wmap "model.embed_tokens.weight")
     (cons "model." ""))
    (else
     (error "llm-load: could not find embed_tokens.weight in checkpoint weight map"))))

(define (%llm-read-w wmap key dev dtype)
  (let ((shard (dict-ref wmap key #f)))
    (unless shard
      (error (format "llm-load: missing weight key '~a' in checkpoint" key)))
    (let ((t (safetensors-load-tensor shard key)))
      (if (and (eq? (t 'dtype) dtype) (eq? (t 'device) dev))
          t
          (t 'to dtype dev)))))

(define (%llm-load-weights-into! model wmap dev dtype verbose?)
  (let* ((pfxs   (%llm-detect-prefix wmap))
         (mpfx   (car pfxs))
         (hpfx   (cdr pfxs))
         (nl     (field model 'num-layers))
         (layers (field model 'layers))
         (tok-e  (field model 'tok-emb))
         (ln-f   (field model 'ln-f))
         (lm-h   (field model 'lm-head)))
    (no-grad
      (tok-e 'set-weight! (%llm-read-w wmap (string-append mpfx "embed_tokens.weight") dev dtype))
      (let lp ((i 0) (ls layers))
        (when (pair? ls)
          (let* ((blk  (car ls))
                 (lpfx (format "~alayers.~a." mpfx i))
                 (ln1  (field blk 'ln1))
                 (attn (field blk 'attn))
                 (ln2  (field blk 'ln2))
                 (mlp  (field blk 'mlp)))
            (ln1 'set-weight! (%llm-read-w wmap (string-append lpfx "input_layernorm.weight") dev dtype))
            ((field attn 'q-proj) 'set-weight! (%llm-read-w wmap (string-append lpfx "self_attn.q_proj.weight") dev dtype))
            ((field attn 'k-proj) 'set-weight! (%llm-read-w wmap (string-append lpfx "self_attn.k_proj.weight") dev dtype))
            ((field attn 'v-proj) 'set-weight! (%llm-read-w wmap (string-append lpfx "self_attn.v_proj.weight") dev dtype))
            ((field attn 'o-proj) 'set-weight! (%llm-read-w wmap (string-append lpfx "self_attn.o_proj.weight") dev dtype))
            ;; Optional QKV biases (Qwen2 / Qwen2.5)
            (when (field attn 'qkv-bias?)
              (let ((qb (string-append lpfx "self_attn.q_proj.bias"))
                    (kb (string-append lpfx "self_attn.k_proj.bias"))
                    (vb (string-append lpfx "self_attn.v_proj.bias")))
                (when (%llm-dict-has-str? wmap qb) ((field attn 'q-proj) 'set-bias! (%llm-read-w wmap qb dev dtype)))
                (when (%llm-dict-has-str? wmap kb) ((field attn 'k-proj) 'set-bias! (%llm-read-w wmap kb dev dtype)))
                (when (%llm-dict-has-str? wmap vb) ((field attn 'v-proj) 'set-bias! (%llm-read-w wmap vb dev dtype)))))
            ;; Optional per-head QK-RMSNorm (Qwen3)
            (when (field attn 'qk-norm?)
              ((field attn 'q-norm) 'set-weight! (%llm-read-w wmap (string-append lpfx "self_attn.q_norm.weight") dev dtype))
              ((field attn 'k-norm) 'set-weight! (%llm-read-w wmap (string-append lpfx "self_attn.k_norm.weight") dev dtype)))
            (ln2 'set-weight! (%llm-read-w wmap (string-append lpfx "post_attention_layernorm.weight") dev dtype))
            ((field mlp 'w-gate) 'set-weight! (%llm-read-w wmap (string-append lpfx "mlp.gate_proj.weight") dev dtype))
            ((field mlp 'w-up)   'set-weight! (%llm-read-w wmap (string-append lpfx "mlp.up_proj.weight") dev dtype))
            ((field mlp 'w-down) 'set-weight! (%llm-read-w wmap (string-append lpfx "mlp.down_proj.weight") dev dtype)))
          (when (and verbose? (= (modulo (+ i 1) 8) 0))
            (println (format "[llm] Loaded layer ~a/~a ..." (+ i 1) nl)))
          (lp (+ i 1) (cdr ls))))
      (ln-f 'set-weight! (%llm-read-w wmap (string-append mpfx "norm.weight") dev dtype))
      (when lm-h
        (let ((lm-key (string-append hpfx "lm_head.weight")))
          (if (%llm-dict-has-str? wmap lm-key)
              (lm-h 'set-weight! (%llm-read-w wmap lm-key dev dtype))
              ;; Fallback to tied embeddings if lm_head.weight is absent
              (lm-h 'set-weight! (field tok-e 'weight))))))
    model))

(define (llm-load-local dir . opts)
  "Load a Hugging Face LLM checkpoint (`config.json` + `.safetensors` + optional `tokenizer.json`)
from local directory `dir`.
Options:
  `'device (torch-default-device)`   `'dtype 'bfloat16`   `'max-seq-len #f`   `'verbose? #t`
Returns a dict `#dict((model . <CausalLM>) (tokenizer . <BPETokenizer|#f>) (config . <dict>))`."
  (%llm-ensure-native!)
  (let* ((ocfg     (%nn-parse-opts opts `((device . ,(torch-default-device))
                                          (dtype . bfloat16)
                                          (max-seq-len . #f)
                                          (verbose? . #t))))
         (dev      (dict-ref ocfg 'device (torch-default-device)))
         (dt       (dict-ref ocfg 'dtype 'bfloat16))
         (mseq     (dict-ref ocfg 'max-seq-len #f))
         (verbose? (dict-ref ocfg 'verbose? #t))
         (cfg-path (string-append dir "/config.json"))
         (tok-path (string-append dir "/tokenizer.json"))
         (raw-cfg  (llm-json-parse-file cfg-path))
         ;; Unwrap multimodal `text_config` if present (Ministral 3 / Mistral Small 3.x)
         (cfg      (let ((tc (dict-ref raw-cfg "text_config" #f)))
                     (if (dict? tc) tc raw-cfg)))
         (wm-pair  (%llm-build-weight-map dir))
         (wmap     (car wm-pair))
         (n-shards (cdr wm-pair))
         (pfxs     (%llm-detect-prefix wmap))
         (mpfx     (car pfxs))
         (hpfx     (cdr pfxs)))
    ;; Auto-detect QK-norm, QKV bias, and tied embeddings directly from checkpoint keys
    (when (%llm-dict-has-str? wmap (string-append mpfx "layers.0.self_attn.q_norm.weight"))
      (dict-set! cfg "qk_norm" #t))
    (when (%llm-dict-has-str? wmap (string-append mpfx "layers.0.self_attn.q_proj.bias"))
      (dict-set! cfg "attention_bias" #t))
    (unless (%llm-dict-has-str? wmap (string-append hpfx "lm_head.weight"))
      (dict-set! cfg "tie_word_embeddings" #t))

    (when verbose?
      (println (format "[llm] Loading ~a (~a, ~a layers, ~a shard(s)) -> ~a / ~a ..."
                       dir
                       (dict-ref cfg "model_type" "llama")
                       (dict-ref cfg "num_hidden_layers" "?")
                       n-shards dev dt)))

    (let* ((model (CausalLM cfg 'device dev 'dtype dt 'max-seq-len mseq 'lazy? #t))
           (_     (%llm-load-weights-into! model wmap dev dt verbose?))
           (tok   (if (file-exists? tok-path)
                      (BPETokenizer tok-path
                                    'bos-id (dict-ref cfg "bos_token_id" #f)
                                    'eos-id (let ((e (dict-ref cfg "eos_token_id" #f)))
                                              (if (pair? e) (car e) e)))
                      #f))
           (res   (make-dict)))
      (model 'eval!)
      (when verbose?
        (println (format "[llm] Ready: ~a" (model 'summary))))
      (dict-set! res 'model model)
      (dict-set! res 'tokenizer tok)
      (dict-set! res 'config cfg)
      res)))

(define (%llm-dirname path)
  (let ((n (string-length path)))
    (let lp ((i (- n 1)))
      (cond ((< i 0) ".")
            ((eq? (string-ref path i) #\/) (if (= i 0) "/" (substring path 0 i)))
            (else (lp (- i 1)))))))

(define (llm-load repo-id . opts)
  "Download (or reuse cached) Hugging Face LLM checkpoint `repo-id` (e.g. \"Qwen/Qwen3-0.6B\",
\"Qwen/Qwen3-4B\", \"meta-llama/Llama-3.2-3B-Instruct\", \"mistralai/Ministral-3-8B-Instruct-2512\")
and load it natively into LiTorch via `llm-load-local`.
Returns `#dict((model . <CausalLM>) (tokenizer . <BPETokenizer>) (config . <dict>))`."
  (%llm-ensure-native!)
  (let ((repo-id (llm-resolve-alias repo-id)))
  (if (file-exists? (string-append repo-id "/config.json"))
      (apply llm-load-local repo-id opts)
      (let* ((cfg-file (hf-download repo-id "config.json"))
             (dir      (%llm-dirname cfg-file)))
        ;; Download tokenizer.json (optional if model has another format)
        (try (hf-download repo-id "tokenizer.json") (catch _ #f))
        ;; Reuse already-present single model.safetensors without probing index.json
        (unless (file-exists? (string-append dir "/model.safetensors"))
          (let ((idx-file (try (hf-download repo-id "model.safetensors.index.json") (catch _ #f))))
            (if idx-file
                (let* ((idx-json (llm-json-parse-file idx-file))
                       (wmap     (dict-ref idx-json "weight_map" (make-dict)))
                       (shards   '()))
                  (for-each (lambda (k)
                              (let ((sh (dict-ref wmap k)))
                                (unless (member sh shards) (set! shards (cons sh shards)))))
                            (dict-keys wmap))
                  (for-each (lambda (sh) (hf-download repo-id sh)) (reverse shards)))
                (hf-download repo-id "model.safetensors"))))
        (apply llm-load-local dir opts)))))

;; -------------------- Save LiTorch CausalLM back to HF Checkpoint --------------------

(define (%llm-json-val v)
  (cond
    ((eq? v #t) "true")
    ((eq? v #f) "false")
    ((null? v)  "null")
    ((integer? v) (format "~a" v))
    ((number? v)  (format "~a" v))
    ((string? v)  (format "~s" v))
    ((symbol? v)  (format "~s" (symbol->string v)))
    ((pair? v)
     (string-append "[" (string-join (map %llm-json-val v) ", ") "]"))
    ((dict? v)
     (string-append "{"
       (string-join
         (map (lambda (k)
                (format "~s: ~a" (if (symbol? k) (symbol->string k) k) (%llm-json-val (dict-ref v k))))
              (dict-keys v))
         ", ")
       "}"))
    (else "null")))

(define (llm-save-checkpoint model dir . opts)
  "Save a LiTorch `CausalLM` to directory `dir` in Hugging Face format (`config.json` +
single or sharded `.safetensors` + `model.safetensors.index.json`).
Options: `'num-shards 1` (if > 1, splits layers across multiple shards)."
  (%llm-ensure-native!)
  (let* ((ocfg   (%nn-parse-opts opts '((num-shards . 1))))
         (nsh    (max 1 (dict-ref ocfg 'num-shards 1)))
         (cfg    (field model 'config))
         (layers (field model 'layers))
         (nl     (length layers))
         (sd     (make-dict)))
    (mkdir-p dir)
    ;; Write config.json
    (write-file (string-append dir "/config.json") (string-append (%llm-json-val cfg) "\n"))
    ;; Collect all weights in HF key naming
    (dict-set! sd "model.embed_tokens.weight" (field (field model 'tok-emb) 'weight))
    (let lp ((i 0) (ls layers))
      (when (pair? ls)
        (let* ((blk  (car ls))
               (lpfx (format "model.layers.~a." i))
               (ln1  (field blk 'ln1))
               (attn (field blk 'attn))
               (ln2  (field blk 'ln2))
               (mlp  (field blk 'mlp)))
          (dict-set! sd (string-append lpfx "input_layernorm.weight") (field ln1 'weight))
          (dict-set! sd (string-append lpfx "self_attn.q_proj.weight") (field (field attn 'q-proj) 'weight))
          (dict-set! sd (string-append lpfx "self_attn.k_proj.weight") (field (field attn 'k-proj) 'weight))
          (dict-set! sd (string-append lpfx "self_attn.v_proj.weight") (field (field attn 'v-proj) 'weight))
          (dict-set! sd (string-append lpfx "self_attn.o_proj.weight") (field (field attn 'o-proj) 'weight))
          (when (field (field attn 'q-proj) 'bias)
            (dict-set! sd (string-append lpfx "self_attn.q_proj.bias") (field (field attn 'q-proj) 'bias)))
          (when (field (field attn 'k-proj) 'bias)
            (dict-set! sd (string-append lpfx "self_attn.k_proj.bias") (field (field attn 'k-proj) 'bias)))
          (when (field (field attn 'v-proj) 'bias)
            (dict-set! sd (string-append lpfx "self_attn.v_proj.bias") (field (field attn 'v-proj) 'bias)))
          (when (field attn 'qk-norm?)
            (dict-set! sd (string-append lpfx "self_attn.q_norm.weight") (field (field attn 'q-norm) 'weight))
            (dict-set! sd (string-append lpfx "self_attn.k_norm.weight") (field (field attn 'k-norm) 'weight)))
          (dict-set! sd (string-append lpfx "post_attention_layernorm.weight") (field ln2 'weight))
          (dict-set! sd (string-append lpfx "mlp.gate_proj.weight") (field (field mlp 'w-gate) 'weight))
          (dict-set! sd (string-append lpfx "mlp.up_proj.weight")   (field (field mlp 'w-up) 'weight))
          (dict-set! sd (string-append lpfx "mlp.down_proj.weight") (field (field mlp 'w-down) 'weight)))
        (lp (+ i 1) (cdr ls))))
    (dict-set! sd "model.norm.weight" (field (field model 'ln-f) 'weight))
    (when (field model 'lm-head)
      (dict-set! sd "lm_head.weight" (field (field model 'lm-head) 'weight)))

    (if (= nsh 1)
        (llm-safetensors-save (string-append dir "/model.safetensors") sd)
        ;; Multi-shard save + model.safetensors.index.json
        (let* ((all-keys (dict-keys sd))
               (nk       (length all-keys))
               (per      (max 1 (quotient (+ nk nsh -1) nsh)))
               (wmap     (make-dict)))
          (let slp ((s 0) (ks all-keys))
            (when (and (< s nsh) (pair? ks))
              (let ((sh-name (format "model-~a-of-~a.safetensors" (+ s 1) nsh))
                    (sh-dict (make-dict)))
                (let klp ((c 0) (cur ks))
                  (if (or (null? cur) (and (< (+ s 1) nsh) (>= c per)))
                      (begin
                        (llm-safetensors-save (string-append dir "/" sh-name) sh-dict)
                        (slp (+ s 1) cur))
                      (begin
                        (dict-set! sh-dict (car cur) (dict-ref sd (car cur)))
                        (dict-set! wmap (car cur) sh-name)
                        (klp (+ c 1) (cdr cur))))))))
          (let ((idx (make-dict)))
            (dict-set! idx "weight_map" wmap)
            (write-file (string-append dir "/model.safetensors.index.json")
                        (string-append (%llm-json-val idx) "\n")))))
    dir))
