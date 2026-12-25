---
language:
- ur
license: cc-by-sa-4.0
library_name: transformers
datasets:
- qmmughal/urdu-wikipedia-2026-rag-sum
- qmmughal/urdu-open-literature
tags:
- urdu
- tokenizer
- bpe
- byte-level-bpe
- nlp
- llm
- south-asian-languages
---

# Urdu Byte-Level BPE Tokenizer (48K Vocab)

A dedicated, lossless **48,000-vocabulary Byte-Level BPE tokenizer** for **Urdu (اردو)** trained from scratch on **61.84 million words** of clean, Unicode-normalized Urdu text combining:
- [`qmmughal/urdu-wikipedia-2026-rag-sum`](https://huggingface.co/datasets/qmmughal/urdu-wikipedia-2026-rag-sum) (177,483 clean articles, 55.36M words)
- [`qmmughal/urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature) (12,929 classical works, 6.48M words)

Compatible out-of-the-box with Hugging Face `AutoTokenizer.from_pretrained("qmmughal/urdu-bpe-tokenizer")` and `tokenizers`.

## Token Fertility Benchmark (Lower Tokens/Word = Better)

Evaluated on 1,000 held-out **Urdu Wikipedia 2026** test summaries and 500 held-out **Classical Urdu Literature** test works:

| Tokenizer | Vocab Size | Wikipedia 2026 (tok/word ↓) | Chars / Token (↑) | Classical Lit (tok/word ↓) | Reduction vs. Ours |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`qmmughal/urdu-bpe-tokenizer`** | **48,000** | **1.221** | **3.98** | **1.269** | **1.00× (baseline)** |
| `xlm-roberta-base` | 250,002 | 1.399 | 3.47 | 1.347 | 1.15× more tokens (5.2× larger vocab) |
| `bert-base-multilingual-cased` | 119,547 | 1.750 | 2.77 | 1.685 | 1.43× more tokens |
| `Qwen/Qwen2.5-7B` | 151,643 | 3.121 | 1.56 | 2.939 | **2.56× more tokens** |
| `gpt2` | 50,257 | 5.976 | 0.81 | 5.519 | **4.89× more tokens** |

### Why This Matters for Urdu LLMs
Standard multilingual tokenizers suffer severe Urdu token fertility bloat — consuming **2.5× to 4.9× more tokens per word** than a dedicated Urdu tokenizer, shrinking effective context windows and multiplying training/inference compute costs. `qmmughal/urdu-bpe-tokenizer` achieves **1.221 tokens/word** (3.98 chars/token) with a compact 48K vocabulary and 100% lossless byte-level round-trip decoding (including Urdu ZWNJ, diacritics/Aerab, punctuation, and mixed Latin/numbers).

## Quick Start

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("qmmughal/urdu-bpe-tokenizer")
text = "خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے، خدا بندے سے خود پوچھے بتا تیری رضا کیا ہے"

ids = tok.encode(text, add_special_tokens=False)
print(f"{len(text.split())} words -> {len(ids)} tokens")  # 20 words -> 21 tokens
assert tok.decode(ids) == text
```

## Special Tokens
- `<|endoftext|>` (0), `<|pad|>` (1), `<|bos|>` (2), `<|eos|>` (3), `<|unk|>` (4)

## Licensing & Attribution

Trained on CC BY-SA 4.0 / Public Domain Urdu Wikimedia corpora curated in `qmmughal/urdu-wikipedia-2026-rag-sum` and `qmmughal/urdu-open-literature`. Released under **CC BY-SA 4.0** (training script `train_tokenizer.py` additionally MIT).
