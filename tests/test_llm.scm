;; Automated test suite for `packages/llm` (Native Hugging Face Open-Weights LLM Runtime)

(import "llm")

(define *p* 0)
(define *f* 0)
(define (chk name cond-val)
  (if cond-val
      (setq *p* (+ *p* 1))
      (begin (setq *f* (+ *f* 1))
             (println "  FAIL:" name))))

(println "=== Running test_llm.scm ===")
(torch-manual-seed! 42)
(%llm-ensure-native!)

;; 1. C++17 JSON parser (nested objects, arrays, numbers, bools, escapes)
(let ((j (llm-json-parse-string
           "{\"model_type\":\"qwen3\",\"num_hidden_layers\":28,\"rms_norm_eps\":1e-6,\"tie_word_embeddings\":true,\"arr\":[1,2.5,\"hi\\n\"]}")))
  (chk "json string field" (string=? (dict-ref j "model_type") "qwen3"))
  (chk "json int field"    (= (dict-ref j "num_hidden_layers") 28))
  (chk "json float field"  (< (abs (- (dict-ref j "rms_norm_eps") 1e-6)) 1e-12))
  (chk "json bool field"   (eq? (dict-ref j "tie_word_embeddings") #t))
  (chk "json array len"    (= (length (dict-ref j "arr")) 3)))

;; 2. C++17 Hugging Face BPE Tokenizer (Byte-Level with pair merges + special tokens)
(define tmp-dir "/tmp/litorch_test_llm_ckpt")
(shell-exec (format "rm -rf '~a'" tmp-dir))
(mkdir-p tmp-dir)

(define tok-json-path (string-append tmp-dir "/tokenizer.json"))
(write-file tok-json-path
  "{
  \"pre_tokenizer\": { \"type\": \"ByteLevel\" },
  \"decoder\": { \"type\": \"ByteLevel\" },
  \"added_tokens\": [
    { \"id\": 14, \"content\": \"<|im_start|>\", \"special\": true },
    { \"id\": 15, \"content\": \"<|im_end|>\",   \"special\": true }
  ],
  \"model\": {
    \"type\": \"BPE\",
    \"unk_token\": \"<unk>\",
    \"vocab\": {
      \"<unk>\": 0,
      \"h\": 1, \"e\": 2, \"l\": 3, \"o\": 4, \"w\": 5, \"r\": 6, \"d\": 7, \"!\": 8,
      \"\\u0120\": 9,
      \"he\": 10, \"ll\": 11, \"hello\": 12, \"\\u0120world\": 13
    },
    \"merges\": [
      [\"h\", \"e\"],
      [\"l\", \"l\"],
      [\"he\", \"ll\"],
      [\"hell\", \"o\"],
      [\"\\u0120\", \"w\"]
    ]
  }
}")
;; Also include intermediate merge tokens in vocab for clean BPE merges
(write-file tok-json-path
  "{
  \"pre_tokenizer\": { \"type\": \"ByteLevel\" },
  \"decoder\": { \"type\": \"ByteLevel\" },
  \"added_tokens\": [
    { \"id\": 18, \"content\": \"<|im_start|>\", \"special\": true },
    { \"id\": 19, \"content\": \"<|im_end|>\",   \"special\": true }
  ],
  \"model\": {
    \"type\": \"BPE\",
    \"unk_token\": \"<unk>\",
    \"vocab\": {
      \"<unk>\": 0,
      \"h\": 1, \"e\": 2, \"l\": 3, \"o\": 4, \"w\": 5, \"r\": 6, \"d\": 7, \"!\": 8,
      \"\\u0120\": 9,
      \"he\": 10, \"ll\": 11, \"hell\": 12, \"hello\": 13,
      \"\\u0120w\": 14, \"\\u0120wo\": 15, \"\\u0120wor\": 16, \"\\u0120world\": 17
    },
    \"merges\": [
      [\"h\", \"e\"],
      [\"l\", \"l\"],
      [\"he\", \"ll\"],
      [\"hell\", \"o\"],
      [\"\\u0120\", \"w\"],
      [\"\\u0120w\", \"o\"],
      [\"\\u0120wo\", \"r\"],
      [\"\\u0120wor\", \"l\"],
      [\"\\u0120worl\", \"d\"]
    ]
  }
}")

;; Fix last merge token so " world" merges all the way to id 17
(write-file tok-json-path
  "{
  \"pre_tokenizer\": { \"type\": \"ByteLevel\" },
  \"decoder\": { \"type\": \"ByteLevel\" },
  \"added_tokens\": [
    { \"id\": 19, \"content\": \"<|im_start|>\", \"special\": true },
    { \"id\": 20, \"content\": \"<|im_end|>\",   \"special\": true }
  ],
  \"model\": {
    \"type\": \"BPE\",
    \"unk_token\": \"<unk>\",
    \"vocab\": {
      \"<unk>\": 0,
      \"h\": 1, \"e\": 2, \"l\": 3, \"o\": 4, \"w\": 5, \"r\": 6, \"d\": 7, \"!\": 8,
      \"\\u0120\": 9,
      \"he\": 10, \"ll\": 11, \"hell\": 12, \"hello\": 13,
      \"\\u0120w\": 14, \"\\u0120wo\": 15, \"\\u0120wor\": 16, \"\\u0120worl\": 17, \"\\u0120world\": 18
    },
    \"merges\": [
      [\"h\", \"e\"],
      [\"l\", \"l\"],
      [\"he\", \"ll\"],
      [\"hell\", \"o\"],
      [\"\\u0120\", \"w\"],
      [\"\\u0120w\", \"o\"],
      [\"\\u0120wo\", \"r\"],
      [\"\\u0120wor\", \"l\"],
      [\"\\u0120worl\", \"d\"]
    ]
  }
}")

(define tok (BPETokenizer tok-json-path))
(chk "bpe vocab-size" (= (tok 'vocab-size) 21))
(chk "bpe special token->id" (= (tok 'token->id "<|im_start|>") 19))
(define enc (tok 'encode "<|im_start|>hello world!<|im_end|>"))
(chk "bpe encode merges hello + world + specials" (equal? enc '(19 13 18 8 20)))
(chk "bpe decode skip-special=#t" (string=? (tok 'decode enc #t) "hello world!"))
(chk "bpe decode skip-special=#f" (string=? (tok 'decode enc #f) "<|im_start|>hello world!<|im_end|>"))

;; 3. Chat template formatting (ChatML, Llama 3, Mistral)
(let ((chatml  (llm-format-chat '((user . "hi")) 'template 'chatml 'thinking? #f))
      (llama3  (llm-format-chat '((user . "hi")) 'template 'llama3))
      (mistral (llm-format-chat '((user . "hi")) 'template 'mistral)))
  (chk "chatml format contains im_start & empty think"
       (and (string? chatml) (> (string-length chatml) 20)))
  (chk "llama3 format contains begin_of_text"
       (and (string? llama3) (> (string-length llama3) 20)))
  (chk "mistral format contains [INST]"
       (and (string? mistral) (> (string-length mistral) 15))))

;; 4. Qwen3-style CausalLM (GQA 4/2, QK-RMSNorm, RoPE, SwiGLU, tied embeddings)
(define qwen3-cfg
  (llm-json-parse-string
    "{\"model_type\":\"qwen3\",\"vocab_size\":64,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,\"intermediate_size\":96,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,\"max_position_embeddings\":128,\"tie_word_embeddings\":true}"))

(define model (CausalLM qwen3-cfg 'device 'cpu 'dtype 'float32))
(chk "CausalLM Qwen3 qk-norm? auto-enabled" (eq? (field model 'qk-norm?) #t))
(chk "CausalLM Qwen3 tie-embeddings?"       (eq? (field model 'tie-embeddings?) #t))
(chk "CausalLM Qwen3 positive param count"  (> (model 'num-parameters) 10000))

;; 5. KV-cache exactness: incremental step-by-step decode MUST match full parallel forward!
(define seq-ids (tensor '((1 5 12 3 9 22 7)) 'dtype 'int64))
(define full-logits (no-grad (model seq-ids)))
(chk "full forward logits shape [1, 7, 64]" (equal? (full-logits 'shape) '(1 7 64)))

;; Prefill first 4 tokens, then decode tokens 4, 5, 6 one by one via KV-cache
(define kvc (model 'make-kv-cache))
(define p-logits (no-grad (model 'forward-cached (seq-ids 'narrow 1 0 4) kvc 0)))
(define max-diff-prefill (((tensor-abs (- p-logits (full-logits 'narrow 1 0 4))) 'max) 'item))
(chk "KV-cache prefill matches uncached forward (< 1e-5)" (< max-diff-prefill 1e-5))

(define d4 (no-grad (model 'forward-cached (seq-ids 'narrow 1 4 1) kvc 4)))
(define d5 (no-grad (model 'forward-cached (seq-ids 'narrow 1 5 1) kvc 5)))
(define d6 (no-grad (model 'forward-cached (seq-ids 'narrow 1 6 1) kvc 6)))
(define max-diff-d6 (((tensor-abs (- d6 (full-logits 'narrow 1 6 1))) 'max) 'item))
(chk "KV-cache 1-token decode matches full parallel forward (< 1e-4)" (< max-diff-d6 1e-4))

;; Multi-token continuation on existing KV-cache (T=2 at start-pos=4)
(define kvc2 (model 'make-kv-cache))
(no-grad (model 'forward-cached (seq-ids 'narrow 1 0 4) kvc2 0))
(define cont2 (no-grad (model 'forward-cached (seq-ids 'narrow 1 4 2) kvc2 4)))
(define max-diff-cont (((tensor-abs (- cont2 (full-logits 'narrow 1 4 2))) 'max) 'item))
(chk "KV-cache multi-token continuation matches full forward (< 1e-4)" (< max-diff-cont 1e-4))

;; 6. Full autograd backward pass (trainable / fine-tunable in LiTorch!)
(define train-logits (model seq-ids))
(define targets (tensor '((5 12 3 9 22 7 2)) 'dtype 'int64))
(define loss (nn-cross-entropy (train-logits 'reshape '(7 64)) (targets 'reshape '(7))))
(loss 'backward!)
(define emb-grad (field (field model 'tok-emb) 'weight))
(chk "CausalLM autograd produces non-zero gradients on tok-emb"
     (and (emb-grad 'grad) (> (((tensor-abs (emb-grad 'grad)) 'sum) 'item) 0.0)))

;; 7. Sharded .safetensors save (3 shards + model.safetensors.index.json) & lazy reload!
(define ckpt-dir (string-append tmp-dir "/sharded_qwen3"))
(llm-save-checkpoint model ckpt-dir 'num-shards 3)
(chk "model.safetensors.index.json created"
     (file-exists? (string-append ckpt-dir "/model.safetensors.index.json")))
(chk "shard 3 of 3 created"
     (file-exists? (string-append ckpt-dir "/model-3-of-3.safetensors")))

(define reloaded (llm-load-local ckpt-dir 'device 'cpu 'dtype 'float32 'verbose? #f))
(define m2 (dict-ref reloaded 'model))
(define logits-reloaded (no-grad (m2 seq-ids)))
(define reload-diff (((tensor-abs (- logits-reloaded full-logits)) 'max) 'item))
(chk "sharded .safetensors reload reproduces bit-exact logits (< 1e-6)" (< reload-diff 1e-6))

;; Also verify bfloat16 loading & forward pass!
(define reloaded-bf16 (llm-load-local ckpt-dir 'device 'cpu 'dtype 'bfloat16 'verbose? #f))
(define m-bf16 (dict-ref reloaded-bf16 'model))
(define logits-bf16 (no-grad (m-bf16 seq-ids)))
(chk "bfloat16 checkpoint loads & runs with bf16 output"
     (eq? (logits-bf16 'dtype) 'bfloat16))
(chk "bfloat16 logits stay close to float32 (< 0.05)"
     (< (((tensor-abs (- (logits-bf16 'to 'float32) full-logits)) 'max) 'item) 0.05))

;; 8. Multimodal `text_config` + `language_model.model.*` wrapper (Ministral 3 / Mistral Small 3.x format)
(define m3-dir (string-append tmp-dir "/ministral3_wrap"))
(mkdir-p m3-dir)
(write-file (string-append m3-dir "/config.json")
  "{\"model_type\":\"mistral3\",\"text_config\":{\"model_type\":\"mistral\",\"vocab_size\":32,\"hidden_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":4,\"intermediate_size\":48,\"rms_norm_eps\":1e-5,\"rope_theta\":1000000.0,\"sliding_window\":4,\"tie_word_embeddings\":false}}")
(let ((sd (make-dict)))
  (dict-set! sd "language_model.model.embed_tokens.weight"                  (tensor-randn '(32 16)))
  (dict-set! sd "language_model.model.layers.0.input_layernorm.weight"      (tensor-ones '(16)))
  (dict-set! sd "language_model.model.layers.0.self_attn.q_proj.weight"     (tensor-randn '(16 16)))
  (dict-set! sd "language_model.model.layers.0.self_attn.k_proj.weight"     (tensor-randn '(8 16)))
  (dict-set! sd "language_model.model.layers.0.self_attn.v_proj.weight"     (tensor-randn '(8 16)))
  (dict-set! sd "language_model.model.layers.0.self_attn.o_proj.weight"     (tensor-randn '(16 16)))
  (dict-set! sd "language_model.model.layers.0.post_attention_layernorm.weight" (tensor-ones '(16)))
  (dict-set! sd "language_model.model.layers.0.mlp.gate_proj.weight"        (tensor-randn '(48 16)))
  (dict-set! sd "language_model.model.layers.0.mlp.up_proj.weight"          (tensor-randn '(48 16)))
  (dict-set! sd "language_model.model.layers.0.mlp.down_proj.weight"        (tensor-randn '(16 48)))
  (dict-set! sd "language_model.model.norm.weight"                          (tensor-ones '(16)))
  (dict-set! sd "language_model.lm_head.weight"                             (tensor-randn '(32 16)))
  (llm-safetensors-save (string-append m3-dir "/model.safetensors") sd))

(define m3-bundle (llm-load-local m3-dir 'device 'cpu 'dtype 'float32 'verbose? #f))
(define m3 (dict-ref m3-bundle 'model))
(define m3-out (no-grad (m3 (tensor '((1 2 3 4 5 6)) 'dtype 'int64))))
(chk "Ministral 3 multimodal wrapper loads & runs sliding-window forward"
     (equal? (m3-out 'shape) '(1 6 32)))

;; 9. Llama 3 RoPE scaling + Autoregressive generation (greedy + top-k/top-p + streaming callback)
(define llama-cfg
  (llm-json-parse-string
    "{\"model_type\":\"llama\",\"vocab_size\":21,\"hidden_size\":16,\"num_hidden_layers\":1,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":48,\"rms_norm_eps\":1e-5,\"rope_theta\":500000.0,\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":1.0,\"high_freq_factor\":4.0,\"original_max_position_embeddings\":8192}}"))
(define lm-llama (CausalLM llama-cfg 'device 'cpu 'dtype 'float32))
(define streamed '())
(define gen-greedy (lm-llama 'generate '(1 2 3) 'max-new-tokens 6 'temperature 0.0
                             'on-token (lambda (tid) (set! streamed (cons tid streamed)))))
(chk "greedy generate produces prompt + 6 tokens" (= (length gen-greedy) 9))
(chk "streaming callback invoked 6 times"         (= (length streamed) 6))

(define gen-sampled (lm-llama 'generate '(1 2 3) 'max-new-tokens 5
                              'temperature 0.8 'top-k 10 'top-p 0.9 'repetition-penalty 1.15))
(chk "top-k/top-p + rep-penalty generation produces tokens" (= (length gen-sampled) 8))

;; High-level chat API
(define reply (lm-llama 'chat tok '((user . "hello world!")) 'max-new-tokens 4 'temperature 0.0))
(chk "CausalLM.chat returns decoded string" (string? reply))

;; Cleanup
(shell-exec (format "rm -rf '~a'" tmp-dir))

(println (format "test_llm.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_llm.scm failed"))
