---
pretty_name: Urdu Wikipedia 2026 Retrieval & Summarization Dataset
language:
- ur
license: cc-by-sa-4.0
size_categories:
- 100K<n<1M
task_categories:
- text-retrieval
- summarization
- text-generation
tags:
- urdu
- wikipedia
- rag
- retrieval
- summarization
- embeddings
- pretraining
- south-asian-languages
configs:
- config_name: articles
  default: true
  data_files:
  - split: train
    path: data/articles/train-00000-of-00001.parquet
- config_name: summarization
  data_files:
  - split: train
    path: data/summarization/train-00000-of-00001.parquet
  - split: validation
    path: data/summarization/validation-00000-of-00001.parquet
  - split: test
    path: data/summarization/test-00000-of-00001.parquet
- config_name: retrieval_passages
  data_files:
  - split: train
    path: data/retrieval_passages/train-00000-of-00001.parquet
  - split: validation
    path: data/retrieval_passages/validation-00000-of-00001.parquet
  - split: test
    path: data/retrieval_passages/test-00000-of-00001.parquet
---

# Urdu Wikipedia 2026 Retrieval & Summarization Dataset

A fresh (**December 2026**), strictly cleaned, Unicode-normalized, deduplicated **55.36-million-word** Urdu Wikipedia dataset designed specifically to fill the **Urdu dense retrieval / RAG** and **Urdu abstractive summarization** gaps on Hugging Face Hub.

Compiled reproducibly from all **736,158** main-namespace pages in the December 2026 Urdu Wikipedia dump (`urwiki-latest-pages-articles.xml.bz2`), filtering out redirects, disambiguation pages, boilerplate sections, and tiny bot-generated stubs to produce **419,039 high-signal rows** across **3 Apache Parquet configurations** (**CC BY-SA 4.0**).

> **Companion Releases by `qmmughal`:**
> - [`qmmughal/urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon) — 190,548 structured Urdu lexical, diacritization (Aerab), G2P (IPA), transliteration, inflection & dictionary rows
> - [`qmmughal/urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature) — 6.48M words of classical Urdu poetry, prose, quotes & 150-author benchmark
> - [`qmmughal/urdu-author-attribution`](https://huggingface.co/qmmughal/urdu-author-attribution) — 150-class Classical Urdu Author Attribution model
> - [`qmmughal/urdu-open-suite`](https://huggingface.co/spaces/qmmughal/urdu-open-suite) — Live interactive Gradio explorer

## Dataset Overview (3 Configurations)

| Config | Description | Rows | Splits |
| :--- | :--- | ---: | :--- |
| **`articles`** *(default)* | Substantive, cleaned, deduplicated Urdu Wikipedia articles (`≥60` words, `≥65%` Urdu script, **55,363,347 total words**) | 177,483 | `train` |
| **`summarization`** | Abstractive summarization pairs mapping full article section bodies (`≥80` words) → encyclopedia lead summaries (`25–250` words) | 43,521 | `train` (34,801) / `validation` (4,243) / `test` (4,477) |
| **`retrieval_passages`** | Section-level RAG & dense retrieval pairs mapping `query = "<title> — <section_heading>"` → cleaned section passage (`40–600` words) | 198,035 | `train` (157,737) / `validation` (19,439) / `test` (20,859) |
| **Total** | | **419,039** | |

## Quick Start

```python
from datasets import load_dataset

# 1. Section-level Urdu RAG / dense retrieval pairs
rag = load_dataset("qmmughal/urdu-wikipedia-2026-rag-sum", "retrieval_passages")
print(rag["test"][0]["query"])
print(rag["test"][0]["passage"][:250])

# 2. Urdu abstractive summarization pairs (article_body -> lead_summary)
summ = load_dataset("qmmughal/urdu-wikipedia-2026-rag-sum", "summarization")
print(summ["test"][0]["title"], summ["test"][0]["lead_summary"])

# 3. Full cleaned Urdu Wikipedia 2026 articles (55.36M words)
articles = load_dataset("qmmughal/urdu-wikipedia-2026-rag-sum", "articles", split="train")
```

## Cleaning & Quality Guarantees

- **Strict Urdu Unicode Normalization:** NFC normalization converting stray Arabic Kaf (`ك` → `ک`), Arabic Yeh / Alef Maksura (`ي`/`ى` → `ی`), and Arabic Heh (`ه` → `ہ`), removing Tatweel (`ـ`) and invisible BiDi/BOM control characters while preserving ZWNJ (`\u200C`) and Alef Madda (`آ`).
- **Stub, Redirect & Disambiguation Filtering:** Removed ~558K tiny stubs, redirects, and disambiguation pages out of 736,158 scanned pages, keeping only substantive articles with `≥60` words and `≥65%` Urdu script ratio.
- **Boilerplate Section Removal:** Automatically strips references (`حوالہ جات`), external links (`بیرونی روابط`), see also (`مزید دیکھیے`), galleries (`نگارخانہ`), wikitables, infoboxes, and `<ref>` tags (`0` residual wikitext artifacts verified across all 419,039 rows).
- **Zero-Leakage Deterministic Splits:** Both `summarization` and `retrieval_passages` split deterministically by `SHA-256(page_id)` (`80%` train / `10%` validation / `10%` test), guaranteeing **0 overlapping articles** across splits.

## Schema Reference

### `articles`
- `page_id` (`int64`), `title` (`string`), `lead_summary` (`string`), `text` (`string`), `section_headings` (`list[string]`), `categories` (`list[string]`), `word_count` (`int32`), `url` (`string`)

### `summarization`
- `page_id` (`int64`), `title` (`string`), `article_body` (`string`), `lead_summary` (`string`), `body_word_count` (`int32`), `summary_word_count` (`int32`), `categories` (`list[string]`), `url` (`string`)

### `retrieval_passages`
- `page_id` (`int64`), `title` (`string`), `section_heading` (`string`), `query` (`string`), `passage` (`string`), `word_count` (`int32`), `categories` (`list[string]`), `url` (`string`)

## Reproducibility

```bash
pip install -r requirements.txt
python scripts/download_sources.py
python scripts/build_dataset.py
pytest -v tests/test_pipeline.py
python scripts/validate_dataset.py
```

## Licensing & Attribution

Released under **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**, derived from **Urdu Wikipedia** (`ur.wikipedia.org`) contributors. Processing scripts under `scripts/` and `tests/` are additionally available under the **MIT License**.

## Citation

```bibtex
@dataset{urdu_wikipedia_2026_rag_sum,
  title        = {Urdu Wikipedia 2026 Retrieval \& Summarization Dataset},
  year         = {2026},
  publisher    = {Hugging Face},
  license      = {CC-BY-SA-4.0},
  note         = {Derived from December 2026 Urdu Wikipedia dump (urwiki-latest-pages-articles.xml.bz2)}
}
```
