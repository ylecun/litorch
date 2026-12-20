# Native Hugging Face Open-Weights LLM Runtime (`packages/llm`)

`packages/llm` runs modern open-weights LLMs — **Qwen3**, **Qwen2/2.5**, **Llama 3 / 3.1 / 3.2**, **Mistral**, **Ministral 3 (text backbone)**, and **SmolLM2** — **natively inside LiTorch** by reconstructing the exact Transformer architecture as `lib/nnlib` `Module`s and streaming Hugging Face `.safetensors` weights straight onto CPU, Intel Arc `xpu`, NVIDIA `cuda`, or Apple Silicon `mps`.

```scheme
(import "llm")
```

---

## Quick Start

### 1. Load Directly from Hugging Face Hub (or Local Cache)

```scheme
(import "llm")

;; Download (or reuse ~/.cache/huggingface/hub) and load directly in bfloat16:
(define bundle (llm-load "Qwen/Qwen3-0.6B"
                         'device (torch-default-device)
                         'dtype  'bfloat16))
(define model  (dict-ref bundle 'model))
(define tok    (dict-ref bundle 'tokenizer))

;; Interactive chat with live token streaming:
(model 'chat tok
       '((system . "You are a concise assistant.")
         (user   . "Explain homoiconicity in two sentences."))
       'max-new-tokens 128
       'temperature    0.7
       'thinking?      #f
       'stream?        #t)
```

Built-in short aliases (`*llm-recommended-models*`) also work with `llm-load`:
- `"qwen3-0.6b"`, `"qwen3-1.7b"`, `"qwen3-4b"`, `"qwen3-8b"`, `"qwen3-14b"`
- `"llama-3.2-1b"`, `"llama-3.2-3b"`
- `"ministral-3-3b"`, `"ministral-3-8b"`, `"ministral-3-14b"`
- `"smollm2-135m"`, `"smollm2-360m"`

### 2. Load from Any Local Hugging Face Directory

```scheme
(define bundle (llm-load-local "/path/to/Qwen3-4B"
                               'device 'xpu
                               'dtype  'bfloat16
                               'max-seq-len 4096))
```

Both single-file (`model.safetensors`) and multi-shard (`model.safetensors.index.json` + `model-00001-of-0000N.safetensors`) checkpoints are supported automatically, as well as multimodal wrapper checkpoints (`text_config` + `language_model.model.*` keys used by Ministral 3 / Mistral Small 3.x).

### Model Download & Local Cache Locations

`llm-load` delegates file fetching to `hf-download` ([`lib/nnlib/hub.scm`](../lib/nnlib/hub.scm)) so models are downloaded **once** and reused across runs:

1. **Primary cache (`~/.cache/huggingface/hub/`):** Checked first (`models--<org>--<repo>/snapshots/*/`). If the Hugging Face `hf` CLI is installed, `hf-download` populates this standard cache — so weights already downloaded by Python `transformers` / `hf` are reused automatically with zero duplication.
2. **Fallback cache (`~/.cache/litorch/hub/<org>/<repo>/`):** Checked second; used if the `hf` CLI is not installed and `curl` fetches the files directly from `huggingface.co`.
3. **Offline / custom directory:** Use `(llm-load-local "/path/to/dir")` to load from any directory without touching the network or caches.

To inspect or reclaim disk space:
```bash
du -sh ~/.cache/huggingface/hub ~/.cache/litorch/hub 2>/dev/null
rm -rf ~/.cache/litorch/hub/Qwen/Qwen3-0.6B   # remove a specific fallback-cached model
```

---

## Architecture Components (`packages/llm/model.scm`)

Every layer is a standard `lib/nnlib` `Module` supporting both **inference (zero-waste `'lazy? #t` loading + KV-cache)** and **full PyTorch autograd (training / fine-tuning)**:

| Class | Description |
| :--- | :--- |
| `LLMRMSNorm` | Hugging Face–exact RMSNorm (computes variance in `float32`, casts back to input dtype for BF16/FP16 stability) |
| `LLMLinear` / `LLMEmbedding` | Parametric layers with `'lazy? #t` (avoids allocating dummy FP32 weights before loading BF16 checkpoints) |
| `RoPECache` | Precomputed Rotary Position Embeddings supporting standard RoPE, Llama 3 smooth frequency scaling (`rope_type="llama3"`), and linear scaling |
| `GQAAttention` | Grouped-Query Attention (`nn-scaled-dot-product-attention`), optional per-head QK-RMSNorm (Qwen3), optional QKV bias (Qwen2), optional sliding window (Mistral), and incremental per-layer KV-cache |
| `LLMSwiGLU` | Gated MLP: `down(silu(gate(x)) * up(x))` |
| `LLMDecoderBlock` | Pre-RMSNorm Transformer block (`ln1 -> attn -> + -> ln2 -> mlp -> +`) |
| `CausalLM` | Complete autoregressive decoder with `forward`, `forward-cached`, `make-kv-cache`, `generate`, and `chat` |

---

## Native C++17 BPE Tokenizer & Checkpoint Utilities (`packages/llm/bpe.scm`)

- **`BPETokenizer`**: Fast zero-dependency C++17 Hugging Face `tokenizer.json` tokenizer supporting Byte-Level BPE (GPT-2 / Qwen2 / Qwen3 / Llama 3 / Mistral Tekken), Metaspace/SentencePiece (`▁`), both string `"a b"` and array `["a","b"]` merge tables, and atomic special tokens (`<|im_start|>`, `<|im_end|>`, `<|begin_of_text|>`, `<s>`, `</s>`).
- **`llm-format-chat`**: Formats `(role . content)` message lists for `'chatml`, `'llama3`, or `'mistral` templates (with `'thinking? #f` support for Qwen3).
- **`llm-json-parse-file` / `llm-json-parse-string`**: Native C++17 JSON parser returning LiTorch dicts, lists, strings, numbers, and booleans.
- **`llm-safetensors-save` / `llm-save-checkpoint`**: Save fine-tuned `CausalLM` models back to single or multi-shard Hugging Face `.safetensors` checkpoints.

---

## Generation & Fine-Tuning

```scheme
;; Low-level KV-cached token generation:
(define ids (tok 'encode "Once upon a time"))
(define out (model 'generate ids
                   'max-new-tokens 100
                   'temperature 0.7
                   'top-k 40
                   'top-p 0.9
                   'repetition-penalty 1.1
                   'eos-ids (tok 'eos-ids)
                   'on-token (lambda (tid) (display (tok 'decode (list tid) #f)))))

;; Save a fine-tuned model in sharded Hugging Face format:
(llm-save-checkpoint model "./my_finetuned_llm" 'num-shards 2)
```

---

## Memory Footprint Guidelines

| Model Size | `bfloat16` / `float16` Weights | `float32` Weights |
| :--- | ---: | ---: |
| 0.6B – 1.7B | ~1.2 – 3.4 GB | ~2.4 – 6.8 GB |
| 3B – 4B | ~6 – 8 GB | ~12 – 16 GB |
| 8B – 9B | ~16 – 18 GB | ~32 – 36 GB |

---

## Demo & Automated Tests

```bash
# Run offline architecture, KV-cache, BPE, autograd, and sharded .safetensors tests:
./litorch tests/test_llm.scm

# Run interactive Qwen/Qwen3-0.6B chatbot (terminal or Qt 6 GUI):
./litorch examples/deep-learning/llm_chatbot_demo.scm
./litorch examples/deep-learning/llm_chatbot_demo.scm --gui
./litorch examples/deep-learning/llm_chatbot_demo.scm --once "What is a tensor?"

# Run minimal generation demo:
./litorch examples/deep-learning/llm_generate_demo.scm
./litorch examples/deep-learning/llm_generate_demo.scm Qwen/Qwen3-0.6B
```

<!-- doc-nav -->
---

← Previous: [`lib/nnlib` Neural Networks](nnlib.md) · [Documentation Index](README.md) · Next: [Hardware Acceleration & OpenVINO](accelerators.md) →
