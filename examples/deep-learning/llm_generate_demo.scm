;; ============================================================================
;; examples/deep-learning/llm_generate_demo.scm — Native Hugging Face LLM Demo
;; ============================================================================
;;
;; Usage:
;;   ./litorch examples/deep-learning/llm_generate_demo.scm                    # Offline mini Qwen3 demo
;;   ./litorch examples/deep-learning/llm_generate_demo.scm Qwen/Qwen3-0.6B    # Real Hugging Face LLM!
;;   ./litorch examples/deep-learning/llm_generate_demo.scm /path/to/local/llm # Local HF directory

(import "llm")

(if (pair? *args*)
    (let* ((repo   (car *args*))
           (dev    (torch-default-device))
           (dtype  (if (eq? dev 'cpu) 'float32 'bfloat16))
           (bundle (llm-load repo 'device dev 'dtype dtype))
           (model  (dict-ref bundle 'model))
           (tok    (dict-ref bundle 'tokenizer)))
      (println "\n--- Generating with" repo "on" dev "(" dtype ") ---")
      (model 'chat tok
             '((system . "You are a concise, helpful assistant.")
               (user   . "Explain Lisp homoiconicity in two sentences."))
             'max-new-tokens 96
             'temperature 0.7
             'thinking? #f
             'stream? #t))
    (begin
      (println "=== Offline Mini Qwen3 Architecture + KV-Cache + Autograd Demo ===")
      (println "(Pass a Hugging Face repo ID like `Qwen/Qwen3-0.6B` to load a real checkpoint!)\n")
      (torch-manual-seed! 7)
      (define cfg (llm-json-parse-string
                    "{\"model_type\":\"qwen3\",\"vocab_size\":128,\"hidden_size\":64,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":16,\"intermediate_size\":192,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,\"tie_word_embeddings\":true}"))
      (define model (CausalLM cfg 'device 'cpu 'dtype 'float32))
      (println "Model:" (model 'summary))
      (define prompt '(1 14 27 42 5))
      (define generated (model 'generate prompt 'max-new-tokens 12 'temperature 0.8 'top-k 20 'top-p 0.9))
      (println "Prompt tokens:   " prompt)
      (println "Generated tokens:" generated)))
