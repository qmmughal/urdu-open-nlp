---
pretty_name: Urdu Open Lexicon & Multi-Task Linguistic Suite
language:
- ur
- en
license: cc-by-sa-4.0
size_categories:
- 100K<n<1M
task_categories:
- text-generation
- translation
- text-classification
- token-classification
tags:
- urdu
- lexicon
- dictionary
- diacritization
- aerab
- transliteration
- roman-urdu
- g2p
- ipa
- phonetics
- morphology
- inflections
- etymology
- wiktionary
- south-asian-languages
configs:
- config_name: lexicon
  default: true
  data_files:
  - split: train
    path: data/lexicon/train-00000-of-00001.parquet
- config_name: diacritization
  data_files:
  - split: train
    path: data/diacritization/train-00000-of-00001.parquet
  - split: validation
    path: data/diacritization/validation-00000-of-00001.parquet
  - split: test
    path: data/diacritization/test-00000-of-00001.parquet
- config_name: transliteration
  data_files:
  - split: train
    path: data/transliteration/train-00000-of-00001.parquet
  - split: validation
    path: data/transliteration/validation-00000-of-00001.parquet
  - split: test
    path: data/transliteration/test-00000-of-00001.parquet
- config_name: g2p
  data_files:
  - split: train
    path: data/g2p/train-00000-of-00001.parquet
  - split: validation
    path: data/g2p/validation-00000-of-00001.parquet
  - split: test
    path: data/g2p/test-00000-of-00001.parquet
- config_name: inflections
  data_files:
  - split: train
    path: data/inflections/train-00000-of-00001.parquet
  - split: validation
    path: data/inflections/validation-00000-of-00001.parquet
  - split: test
    path: data/inflections/test-00000-of-00001.parquet
- config_name: etymology
  data_files:
  - split: train
    path: data/etymology/train-00000-of-00001.parquet
- config_name: en_ur_dictionary
  data_files:
  - split: train
    path: data/en_ur_dictionary/train-00000-of-00001.parquet
- config_name: ur_ur_dictionary
  data_files:
  - split: train
    path: data/ur_ur_dictionary/train-00000-of-00001.parquet
---

# Urdu Open Lexicon & Multi-Task Linguistic Suite

A clean, strictly-typed, Unicode-normalized, openly licensed (**CC BY-SA 4.0**) multi-task linguistic dataset for **Urdu (اردو)** containing **190,548 rows** across **8 Apache Parquet configurations**.

Built reproducibly from **English Wiktionary** (via [Kaikki.org / wiktextract](https://kaikki.org/dictionary/Urdu/)) and **Urdu Wiktionary** (`urwiktionary`), this dataset addresses several major open-data gaps in Urdu NLP — including **Aerab (diacritic) restoration**, **Grapheme-to-Phoneme (IPA)** for TTS/ASR, **multi-script Urdu ↔ Roman Urdu ↔ Devanagari transliteration**, **morphological inflection paradigms**, **loanword etymology**, and **bilingual/native Urdu dictionaries**.

> **Urdu Open NLP Suite by `qmmughal`:**
> - 📜 [`qmmughal/urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature) — 6.48M words of classical Urdu poetry, prose, quotes & 150-author benchmark
> - 🌐 [`qmmughal/urdu-wikipedia-2026-rag-sum`](https://huggingface.co/datasets/qmmughal/urdu-wikipedia-2026-rag-sum) — 55.36M words of Dec 2026 Urdu Wikipedia RAG & summarization pairs
> - 🎭 [`qmmughal/urdu-author-attribution`](https://huggingface.co/qmmughal/urdu-author-attribution) — 150-class Classical Urdu Author Attribution model (87.68% Top-1 / 94.84% Top-5)
> - 🧬 [`qmmughal/urdu-etymology-classifier`](https://huggingface.co/qmmughal/urdu-etymology-classifier) — 4-stratum Urdu Etymology & Loanword Origin Classifier (71.83% acc)
> - 🔤 [`qmmughal/urdu-bpe-tokenizer`](https://huggingface.co/qmmughal/urdu-bpe-tokenizer) — 48K Urdu Byte-Level BPE Tokenizer (1.221 tok/word)
> - 🌙 [`qmmughal/urdu-open-suite`](https://huggingface.co/spaces/qmmughal/urdu-open-suite) — Live interactive web explorer & in-browser AI demo
> - 📊 [`urdu-nlp-eval`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-nlp-eval) — Reproducible 6-task evaluation harness & baseline leaderboard

## Dataset Overview (8 Configurations)

| Config | Description | Rows | Splits |
| :--- | :--- | ---: | :--- |
| **`lexicon`** *(default)* | Comprehensive structured Urdu dictionary entries (headword, diacritics, Romanization, Devanagari cognate, POS, IPA, English definitions, examples, synonyms, antonyms, etymology) | 10,490 | `train` |
| **`diacritization`** | Undiacritized Urdu → Diacritized Urdu (اعراب / Aerab) pairs with POS, Romanization, and homograph ambiguity flag (`5,418` ambiguous rows across `28,226` unique surface forms) | 31,026 | `train` (24,857) / `validation` (3,155) / `test` (3,014) |
| **`transliteration`** | Multi-script Urdu ↔ Roman Urdu pairs (`9,012` also paired with Hindi/Devanagari cognates) | 41,364 | `train` (33,182) / `validation` (4,136) / `test` (4,046) |
| **`g2p`** | Urdu Grapheme-to-Phoneme (Urdu + diacritized Urdu → IPA pronunciation & dialect tags across `7,357` unique words) | 8,602 | `train` (6,842) / `validation` (901) / `test` (859) |
| **`inflections`** | Urdu morphological paradigms (`2,649` unique lemmas → inflected forms with grammatical feature tags such as gender, number, case, tense, mood, and person) | 60,725 | `train` (48,100) / `validation` (5,659) / `test` (6,966) |
| **`etymology`** | Urdu etymology and loanword origins with normalized language codes and macro-families (`Persian`, `Indo-Aryan`, `Arabic`, `European`, `Turkic`, etc.) | 7,443 | `train` |
| **`en_ur_dictionary`** | Bilingual English → Urdu dictionary entries parsed and cleaned from Urdu Wiktionary | 24,990 | `train` |
| **`ur_ur_dictionary`** | Native Urdu → Urdu dictionary entries parsed and cleaned from Urdu Wiktionary | 5,908 | `train` |
| **Total** | | **190,548** | |

## Quick Start

```python
from datasets import load_dataset

# 1. Default config: full structured Urdu lexicon
lex = load_dataset("qmmughal/urdu-open-lexicon", "lexicon", split="train")
print(lex[0])

# 2. Urdu Aerab / diacritization restoration (zero-leakage train/val/test splits)
diac = load_dataset("qmmughal/urdu-open-lexicon", "diacritization")
print(diac["test"][0])

# 3. Urdu Grapheme-to-Phoneme (IPA) for TTS / ASR
g2p = load_dataset("qmmughal/urdu-open-lexicon", "g2p")
print(g2p["train"][0])

# 4. Urdu <-> Roman Urdu <-> Devanagari transliteration
trans = load_dataset("qmmughal/urdu-open-lexicon", "transliteration")
print(trans["train"][0])

# 5. Morphological inflection paradigms
infl = load_dataset("qmmughal/urdu-open-lexicon", "inflections")
print(infl["train"][0])

# 6. Etymology, English->Urdu, and Native Urdu->Urdu dictionaries
etym = load_dataset("qmmughal/urdu-open-lexicon", "etymology", split="train")
en_ur = load_dataset("qmmughal/urdu-open-lexicon", "en_ur_dictionary", split="train")
ur_ur = load_dataset("qmmughal/urdu-open-lexicon", "ur_ur_dictionary", split="train")
```

## Key Linguistic Highlights

- **Strict Urdu Unicode Normalization:** All Urdu strings are normalized to NFC, converting stray Arabic Kaf (`ك` → `ک`) and Arabic Yeh / Alef Maksura (`ي`/`ى` → `ی`), stripping Tatweel (`ـ`) and invisible BiDi/BOM control characters, while preserving orthographically essential **ZWNJ (`\u200C`)**, **Alef Madda (`آ`)**, **Bari Yeh (`ے`)**, **Noon Ghunna (`ں`)**, **Heh Goal (`ہ`)**, and **Doachashmee Heh (`ھ`)**.
- **Zero-Leakage Deterministic Splits:** All supervised task configs (`diacritization`, `transliteration`, `g2p`, `inflections`) use deterministic SHA-256 hash splitting grouped by surface form / lemma (`80%` train / `10%` validation / `10%` test), verified to have **0 overlapping keys** between splits.
- **Homograph Ambiguity Annotations:** In `diacritization`, words with multiple valid vowelizations (e.g., `کیا` → `کْیا` *kyā* "what" vs. `کِیا` *kiyā* "did") are explicitly flagged with `is_ambiguous = True` (`5,418` rows).
- **Rich Etymology Breakdown:** Primary etymological families across the `7,443` entries include Persian (`2,796`), Indo-Aryan (`2,226`), Arabic (`688`), European (`370`), Iranian (`35`), Turkic (`15`), Semitic (`12`), Dravidian (`7`), and Sino-Tibetan (`5`).

## Schema Reference

### `lexicon`
- `word` (`string`): Normalized undiacritized Urdu headword
- `diacritized_word` (`string`): Canonical Urdu form with Aerab (empty string if unavailable)
- `romanization` (`string`): Primary Roman Urdu transliteration
- `romanizations` (`list[string]`): All Roman transliterations
- `devanagari` (`string`): Hindi/Devanagari cognate (if present)
- `pos` (`string`): Part of speech (`noun`, `adj`, `verb`, `adv`, `name`, `pron`, etc.)
- `ipa` (`list[string]`): IPA phonetic transcription(s)
- `definitions` (`list[string]`): English glosses
- `examples` (`list[struct{urdu, roman, english}]`): Usage examples
- `synonyms`, `antonyms` (`list[string]`): Urdu lexical relations
- `etymology_text` (`string`): Free-text etymology
- `origin_codes`, `origin_languages`, `origin_families` (`list[string]`): Structured etymological origins
- `categories` (`list[string]`): Wiktionary semantic/grammatical categories
- `source` (`string`): Source provenance tag

### `diacritization`
- `undiacritized` (`string`), `diacritized` (`string`), `pos` (`string`), `romanization` (`string`), `source_type` (`"headword"` | `"inflection"`), `lemma` (`string`), `is_ambiguous` (`bool`)

### `transliteration`
- `urdu` (`string`), `urdu_diacritized` (`string`), `roman_urdu` (`string`), `devanagari` (`string`), `pos` (`string`), `source_type` (`"headword"` | `"inflection"`)

### `g2p`
- `word` (`string`), `diacritized_word` (`string`), `romanization` (`string`), `ipa` (`string`), `pos` (`string`), `dialect_tags` (`list[string]`)

### `inflections`
- `lemma` (`string`), `lemma_diacritized` (`string`), `pos` (`string`), `inflected_form` (`string`), `inflected_diacritized` (`string`), `romanization` (`string`), `tags` (`list[string]`)

### `etymology`
- `word` (`string`), `diacritized_word` (`string`), `romanization` (`string`), `pos` (`string`), `primary_origin_code` (`string`), `primary_origin_language` (`string`), `primary_origin_family` (`string`), `all_origin_codes` (`list[string]`), `all_origin_languages` (`list[string]`), `all_origin_families` (`list[string]`), `etymology_relations` (`list[string]`), `etymology_text` (`string`)

### `en_ur_dictionary` & `ur_ur_dictionary`
- `en_ur_dictionary`: `english_word` (`string`), `pos` (`string`), `urdu_definitions` (`list[string]`), `source` (`string`)
- `ur_ur_dictionary`: `word` (`string`), `pos` (`string`), `romanization` (`string`), `urdu_definitions` (`list[string]`), `source` (`string`)

## Reproducibility

The complete ETL, normalization, validation, and test pipeline is included in this repository under `scripts/` and `tests/`:

```bash
pip install -r requirements.txt
python scripts/download_sources.py
python scripts/build_dataset.py
pytest -v tests/test_pipeline.py
python scripts/validate_dataset.py
```

## Licensing & Attribution

This dataset is released under **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**.

- **English Wiktionary** contributors (CC BY-SA 4.0), extracted via [Kaikki.org / wiktextract](https://kaikki.org/dictionary/Urdu/) by Tatu Ylonen.
- **Urdu Wiktionary** (`ur.wiktionary.org`) contributors (CC BY-SA 4.0), extracted from the Wikimedia XML dump (`urwiktionary-latest-pages-articles.xml.bz2`).
- Processing scripts under `scripts/` and `tests/` are additionally available under the **MIT License**.

## Limitations & Biases

- Coverage reflects community-edited Wiktionary entries and therefore has higher coverage of formal, literary, and standard Pakistani/Indian Urdu than colloquial regional slang.
- Diacritization (`Aerab`) in Wiktionary follows scholarly orthographic conventions; in ambiguous homographs (`is_ambiguous = True`), selecting the right reading requires sentence-level context.
- Some `ur_ur_dictionary` and `en_ur_dictionary` definitions inherit historical phrasing from legacy Urdu lexicographical sources contributed to Urdu Wiktionary.

## Citation

```bibtex
@dataset{urdu_open_lexicon_2026,
  title        = {Urdu Open Lexicon \& Multi-Task Linguistic Suite},
  year         = {2026},
  publisher    = {Hugging Face},
  license      = {CC-BY-SA-4.0},
  note         = {Derived from English Wiktionary (via Kaikki.org) and Urdu Wiktionary under CC BY-SA 4.0}
}
```
