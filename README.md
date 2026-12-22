---
pretty_name: Urdu Open Literature & Humanities Corpus
language:
- ur
license: cc-by-sa-4.0
size_categories:
- 10K<n<100K
task_categories:
- text-generation
- text-classification
tags:
- urdu
- literature
- poetry
- ghazal
- prose
- humanities
- quotes
- proverbs
- author-attribution
- wikisource
- wikiquote
- wikibooks
- public-domain
- south-asian-languages
configs:
- config_name: all
  default: true
  data_files:
  - split: train
    path: data/all/train-00000-of-00001.parquet
- config_name: poetry
  data_files:
  - split: train
    path: data/poetry/train-00000-of-00001.parquet
- config_name: prose
  data_files:
  - split: train
    path: data/prose/train-00000-of-00001.parquet
- config_name: quotes
  data_files:
  - split: train
    path: data/quotes/train-00000-of-00001.parquet
- config_name: books
  data_files:
  - split: train
    path: data/books/train-00000-of-00001.parquet
- config_name: author_attribution
  data_files:
  - split: train
    path: data/author_attribution/train-00000-of-00001.parquet
  - split: validation
    path: data/author_attribution/validation-00000-of-00001.parquet
  - split: test
    path: data/author_attribution/test-00000-of-00001.parquet
---

# Urdu Open Literature & Humanities Corpus

A clean, deduplicated, Unicode-normalized, metadata-rich corpus of **6.48 million words** of classical and openly licensed **Urdu (اردو)** literature, poetry, prose, quotes, proverbs, and books across **6 Apache Parquet configurations**.

Built reproducibly from **Urdu Wikisource**, **Urdu Wikiquote**, and **Urdu Wikibooks** (all three previously absent from Hugging Face Hub), this dataset directly addresses the severe shortage of open Urdu humanities and classical literary corpora — an area where recent multilingual benchmarks (e.g., UrduMMLU) show LLMs trailing STEM accuracy by 25–40 points.

> **Companion Dataset:** See [`qmmughal/urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon) for 190,548 structured Urdu lexical, diacritization (Aerab), G2P (IPA), transliteration, inflection, etymology, and dictionary entries.

## Dataset Overview (6 Configurations)

| Config | Description | Rows | Splits |
| :--- | :--- | ---: | :--- |
| **`all`** *(default)* | Unified deduplicated Urdu literary corpus (**6,484,963 words** across **1,037 unique authors** from Wikisource, Wikiquote & Wikibooks) | 12,929 | `train` |
| **`poetry`** | Classical Urdu poetry (ghazals, nazms, rubaiyat, qasidas, masnavis) preserving stanza & line breaks | 10,635 | `train` |
| **`prose`** | Classical Urdu short stories, novels, historical essays & literary criticism (*Aab-e-Hayat*, *Fasana-e-Ajaib*, Manto, etc.) | 1,355 | `train` |
| **`quotes`** | Individual Urdu quotes, aphorisms & proverbs (`220` proverbs across `706` attributed figures/topics) | 3,186 | `train` |
| **`books`** | Literary and educational chapters from Urdu Wikibooks (including *Diwan-e-Nasir Kazmi* & science chapters) | 326 | `train` |
| **`author_attribution`** | Ready-to-use **150-class** Classical Urdu Literary Author Attribution benchmark (authors with ≥20 works, deterministic zero-overlap splits) | 9,443 | `train` (7,508) / `validation` (985) / `test` (950) |

## Featured Classical Authors (Top 15 in Corpus)

| Author (Urdu) | Author (English) | Clean Works |
| :--- | :--- | ---: |
| محمد اقبال | Allama Muhammad Iqbal | 639 |
| میر تقی میر | Mir Taqi Mir | 589 |
| مرزا غالب | Mirza Ghalib | 342 |
| نظیر اکبر آبادی | Nazeer Akbarabadi | 279 |
| غلام علی ہمدانی مصحفی | Ghulam Ali Hamdani Mushafi | 273 |
| سعادت حسن منٹو | Saadat Hasan Manto | 196 |
| داغ دہلوی | Daagh Dehlvi | 179 |
| اسماعیل میرٹھی | Ismail Meeruthi | 154 |
| اکبر الہ آبادی | Akbar Allahabadi | 148 |
| ریاض خیرآبادی | Riaz Khairabadi | 133 |
| سراج اورنگ آبادی | Siraj Aurangabadi | 126 |
| قلق میرٹھی | Qalaq Meeruthi | 110 |
| شیخ ظہور الدین حاتم | Shaikh Zahoor-ud-Din Hatim | 109 |
| مجاز لکھنوی | Majaz Lakhnawi | 107 |
| حیدر علی آتش | Haidar Ali Aatish | 104 |

## Quick Start

```python
from datasets import load_dataset

# 1. Unified 6.48M-word Urdu literature & humanities corpus
corpus = load_dataset("qmmughal/urdu-open-literature", "all", split="train")
print(corpus[0]["author"], corpus[0]["title"], corpus[0]["word_count"])

# 2. Classical Urdu poetry with preserved line breaks
poetry = load_dataset("qmmughal/urdu-open-literature", "poetry", split="train")
print(poetry[0]["text"][:300])

# 3. Classical Urdu prose (short stories, novels, historical texts)
prose = load_dataset("qmmughal/urdu-open-literature", "prose", split="train")

# 4. Urdu quotes & proverbs
quotes = load_dataset("qmmughal/urdu-open-literature", "quotes", split="train")
proverbs = quotes.filter(lambda x: x["is_proverb"])

# 5. 150-class Classical Urdu Author Attribution benchmark
bench = load_dataset("qmmughal/urdu-open-literature", "author_attribution")
print(bench)
```

## Cleaning & Quality Guarantees

- **Strict Urdu Unicode Normalization:** NFC normalization converting stray Arabic Kaf (`ك` → `ک`), Arabic Yeh / Alef Maksura (`ي`/`ى` → `ی`), and Arabic Heh (`ه` → `ہ`), removing Tatweel (`ـ`) and invisible BiDi/BOM controls while preserving ZWNJ (`\u200C`), Alef Madda (`آ`), diacritics, and poetic line/stanza breaks.
- **Zero Wikitext / HTML Leakage:** Templates (`{{header}}`, `{{PD-old}}`, navboxes), `<poem>` / `<div>` / `<ref>` tags, categories, and table-of-contents index pages are stripped and verified by an automated validator (`0` residual markup hits across all 37,874 rows).
- **Deduplication & Split Isolation:** Exact text SHA-256 deduplication across documents; `author_attribution` uses deterministic SHA-256 splitting with **0 overlapping texts** between `train`, `validation`, and `test`.
- **Canonicalized Author Metadata:** Common author name variants (e.g., `مرزا اسد اللہ خان غالب` → `مرزا غالب`, `علامہ محمد اقبال` → `محمد اقبال`) are normalized for cleaner analysis and benchmarking.

## Schema Reference

### `all`, `poetry`, `prose`, `books`
- `title` (`string`): Normalized Wikimedia page title
- `work_title` (`string`): Parent book/collection title
- `section` (`string`): Chapter or subpage title (if applicable)
- `author` (`string`): Canonicalized author/poet name (empty if unattributed)
- `genre` (`string`): `"poetry"`, `"prose"`, `"quotes"`, `"proverb"`, or `"book"`
- `text` (`string`): Cleaned, Unicode-normalized Urdu text preserving line/paragraph breaks
- `word_count`, `char_count`, `line_count` (`int32`): Length statistics
- `license_tag` (`string`): Extracted Wikimedia public-domain template (e.g. `Public Domain (PD-old)`) or `CC-BY-SA-4.0`
- `categories` (`list[string]`): Wikimedia categories
- `source_project` (`string`): `"urwikisource"`, `"urwikiquote"`, or `"urwikibooks"`
- `url` (`string`): Canonical source page URL

### `quotes`
- `attribution` (`string`), `quote` (`string`), `section` (`string`), `is_proverb` (`bool`), `word_count` (`int32`), `categories` (`list[string]`), `source_project` (`string`), `url` (`string`)

### `author_attribution`
- `text` (`string`), `author` (`string`), `genre` (`string`), `title` (`string`), `work_title` (`string`), `word_count` (`int32`), `source_project` (`string`)

## Reproducibility

```bash
pip install -r requirements.txt
python scripts/download_sources.py
python scripts/build_dataset.py
pytest -v tests/test_pipeline.py
python scripts/validate_dataset.py
```

## Licensing & Attribution

Distributed under **CC BY-SA 4.0** (works tagged with Public Domain templates in `license_tag` remain in the Public Domain):
- **Urdu Wikisource** (`ur.wikisource.org`) contributors
- **Urdu Wikiquote** (`ur.wikiquote.org`) contributors
- **Urdu Wikibooks** (`ur.wikibooks.org`) contributors
- Pipeline code under `scripts/` and `tests/` is additionally available under the **MIT License**.

## Citation

```bibtex
@dataset{urdu_open_literature_2026,
  title        = {Urdu Open Literature \& Humanities Corpus},
  year         = {2026},
  publisher    = {Hugging Face},
  license      = {CC-BY-SA-4.0},
  note         = {Compiled from Urdu Wikisource, Urdu Wikiquote, and Urdu Wikibooks}
}
```
