;; ============================================================================
;; packages/llm/init.scm — Native Hugging Face Open-Weights LLM Runtime
;; ============================================================================
;;
;; Load via:
;;   (import "llm")
;;   ;; or namespaced:
;;   (import "llm" as 'llm)
;;
;; Quick start (any Llama 3, Qwen2/2.5, Qwen3, Mistral, or Ministral 3 checkpoint):
;;   (define bundle (llm-load "Qwen/Qwen3-0.6B" 'device (torch-default-device) 'dtype 'bfloat16))
;;   (define model  (dict-ref bundle 'model))
;;   (define tok    (dict-ref bundle 'tokenizer))
;;   (model 'chat tok '((user . "Explain homoiconicity in two sentences."))
;;          'max-new-tokens 128 'temperature 0.7 'stream? #t)

(define __doc__
  "Native Hugging Face Open-Weights LLM runtime for LiTorch (Qwen3, Qwen2.5, Llama 3, Mistral, Ministral 3): RoPE, GQA, QK-RMSNorm, SwiGLU, KV-cache, sharded .safetensors loader/saver, C++17 BPE tokenizer, and streaming generation.")

(import "nnlib")

(load "bpe.scm")
(load "model.scm")
(load "loader.scm")

(define *llm-recommended-models*
  '(("qwen3-0.6b"       . "Qwen/Qwen3-0.6B")
    ("qwen3-1.7b"       . "Qwen/Qwen3-1.7B")
    ("qwen3-4b"         . "Qwen/Qwen3-4B")
    ("qwen3-8b"         . "Qwen/Qwen3-8B")
    ("qwen3-14b"        . "Qwen/Qwen3-14B")
    ("llama-3.2-1b"     . "meta-llama/Llama-3.2-1B-Instruct")
    ("llama-3.2-3b"     . "meta-llama/Llama-3.2-3B-Instruct")
    ("ministral-3-3b"   . "mistralai/Ministral-3-3B-Instruct-2512")
    ("ministral-3-8b"   . "mistralai/Ministral-3-8B-Instruct-2512")
    ("ministral-3-14b"  . "mistralai/Ministral-3-14B-Instruct-2512")
    ("smollm2-135m"     . "HuggingFaceTB/SmolLM2-135M-Instruct")
    ("smollm2-360m"     . "HuggingFaceTB/SmolLM2-360M-Instruct"))
  "Curated short aliases for popular small open-weights Hugging Face LLMs.")

(define (llm-resolve-alias name-or-repo)
  "Resolve a short alias like \"qwen3-4b\" or \"ministral-3-8b\" to its Hugging Face repo ID."
  (let ((hit (assoc name-or-repo *llm-recommended-models*)))
    (if hit (cdr hit) name-or-repo)))
