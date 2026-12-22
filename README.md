# Urdu NLP Evaluation Harness (`urdu-nlp-eval`)

Reproducible evaluation scripts and verified baseline leaderboards for the **Urdu Open NLP Suite** published on Hugging Face Hub by [`qmmughal`](https://huggingface.co/qmmughal).

## Verified Baseline Leaderboard

| Benchmark Task | Dataset & Split | Samples | Baseline Model | Primary Metric | Secondary Metrics |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **Classical Author Attribution (151 classes)** | [`urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature) (`author_attribution/test`) | 958 | [`qmmughal/urdu-author-attribution`](https://huggingface.co/qmmughal/urdu-author-attribution) | **Top-1: 87.68%** | Top-3: 93.53% · Top-5: 94.89% · Macro-F1: 0.8269 |
| **Urdu Etymology & Origin (4 strata)** | [`urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon) (`etymology`, test) | 529 | [`qmmughal/urdu-etymology-classifier`](https://huggingface.co/qmmughal/urdu-etymology-classifier) | **Acc: 71.83%** | Macro-F1: 0.6886 · Weighted-F1: 0.7172 |
| **Urdu Wikipedia 2026 RAG Retrieval** | [`urdu-wikipedia-2026-rag-sum`](https://huggingface.co/datasets/qmmughal/urdu-wikipedia-2026-rag-sum) (`retrieval_passages/test`) | 1,000 queries / 20,859 passages | TF-IDF (`char_wb` 2–4) Cosine | **MRR@10: 0.3648** | R@1: 26.9% · R@5: 50.2% · R@10: 59.2% |
| **Urdu Diacritization (Aerab)** | [`urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon) (`diacritization/test`) | 3,014 | No-Diacritic Identity (lower bound) | **CER: 0.2029** | Exact Match: 0.0% |
| **Urdu → Roman Transliteration** | [`urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon) (`transliteration/test`) | 4,046 | Rule-based Orthographic Mapper | **CER: 0.3330** | Exact Match: 2.1% |
| **Urdu G2P (IPA)** | [`urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon) (`g2p/test`) | 859 | Rule-based Orthographic Mapper | **PER: 0.5023** | Exact Match: 1.75% |

> **v1.1 Author Attribution Highlight:** Added 103 deduplicated *Hadaiq-e-Bakhshish* works of Imam Ahmed Raza Khan Barelvi (`احمد رضا خان بریلوی`, standalone corpus at [`qmmughal/ahmed-raza-khan-urdu-corpus`](https://huggingface.co/datasets/qmmughal/ahmed-raza-khan-urdu-corpus)); held-out test F1 for `احمد رضا خان بریلوی` is **0.9412** (Precision: 88.89%, Recall: 100.00%).

### Token Fertility Benchmark ([`qmmughal/urdu-bpe-tokenizer`](https://huggingface.co/qmmughal/urdu-bpe-tokenizer))

| Tokenizer | Vocab | Urdu Wiki 2026 (tok/word ↓) | Chars / Token (↑) | Classical Lit (tok/word ↓) |
| :--- | ---: | ---: | ---: | ---: |
| **`qmmughal/urdu-bpe-tokenizer`** | **48,000** | **1.221** | **3.98** | **1.269** |
| `xlm-roberta-base` | 250,002 | 1.399 | 3.47 | 1.347 |
| `bert-base-multilingual-cased` | 119,547 | 1.750 | 2.77 | 1.685 |
| `Qwen/Qwen2.5-7B` | 151,643 | 3.121 | 1.56 | 2.939 |
| `gpt2` | 50,257 | 5.976 | 0.81 | 5.519 |

## Usage

```bash
pip install -r requirements.txt
python evaluate_all.py
```

Raw JSON results are persisted in [`leaderboard.json`](leaderboard.json).

## Live Explorer & Collection
- **Live Explorer (Hugging Face Space):** https://huggingface.co/spaces/qmmughal/urdu-open-suite
- **Full Suite Collection (8 resources):** https://huggingface.co/collections/qmmughal/urdu-open-nlp-suite-6b29fd1ddb19b86952673e0f
