# Building the Urdu Open NLP Suite: 62M+ Words of Clean Datasets, a 48K Urdu Tokenizer, Zero-Pickle Models, and a Free In-Browser AI Playground

![Urdu Open NLP Suite](banner.jpg)

> **Collection:** https://huggingface.co/collections/qmmughal/urdu-open-nlp-suite-6b29fd1ddb19b86952673e0f · **Live demo:** https://huggingface.co/spaces/qmmughal/urdu-open-suite

---

## Why We Built This

Despite being spoken by over **230 million people** worldwide, **Urdu (اردو)** remains severely underserved in open-source NLP tooling and benchmarks. When working on Urdu models today, practitioners repeatedly hit the same bottlenecks:

1. **Severe tokenization bloat in multilingual LLMs:** Popular tokenizers fragment Urdu script into 2.5× to 4.9× more tokens per word than English (`3.12` tokens/word in Qwen2.5-7B, `5.98` in GPT-2), shrinking effective context windows and multiplying compute costs.
2. **Missing structured linguistic datasets:** Clean, zero-leakage benchmarks for **Aerab (diacritic) restoration**, **Grapheme-to-Phoneme (IPA)** for TTS/ASR, **multi-script Urdu ↔ Roman Urdu ↔ Devanagari transliteration**, **morphological inflection paradigms**, and **etymology** are scattered, unnormalized, or locked behind restrictive licenses.
3. **Humanities and classical literature blind spots:** Multilingual benchmarks consistently show LLMs lagging sharply on Urdu humanities, classical poetry (*ghazal*, *naat*, *nazm*), and literary prose compared to STEM tasks — largely because clean, deduplicated classical Urdu corpora are scarce.
4. **Stale encyclopedic corpora and messy wikitext:** Existing Wikipedia dumps are outdated or still contain broken templates, `<ref>` tags, and hundreds of thousands of one-line bot stubs.

To address these gaps in one cohesive, reproducible effort, we built and open-sourced the **Urdu Open NLP Suite** under [`qmmughal`](https://huggingface.co/qmmughal): **4 strictly cleaned Apache Parquet datasets (62M+ Urdu words across 21 configs)**, **1 dedicated 48K Byte-Level BPE tokenizer**, **2 zero-pickle classical & linguistic classifiers**, **1 live static Hugging Face Space with in-browser JS ML inference**, and **1 reproducible 6-task evaluation harness**.

---

## Suite At a Glance

Everything is bundled in our official Hugging Face Collection: **[Urdu Open NLP Suite](https://huggingface.co/collections/qmmughal/urdu-open-nlp-suite-6b29fd1ddb19b86952673e0f)**.

| Resource | Type | Scale / Highlights | Hugging Face Hub |
| :--- | :--- | :--- | :--- |
| **`urdu-open-lexicon`** | Dataset | 190,548 rows · 8 Parquet configs (Lexicon, Aerab, G2P, Transliteration, Inflections, Etymology, EN↔UR & UR→UR Dicts) | [`qmmughal/urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon) |
| **`urdu-open-literature`** *(v1.1)* | Dataset | 6.52M words · 13,030 deduplicated works · 1,038 authors · 6 configs (incl. 151-author benchmark) | [`qmmughal/urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature) |
| **`ahmed-raza-khan-urdu-corpus`** | Dataset | 199,436 primary Urdu words · 103 *Hadaiq-e-Bakhshish* poems + 6,236 trilingual *Kanz-ul-Iman* verses | [`qmmughal/ahmed-raza-khan-urdu-corpus`](https://huggingface.co/datasets/qmmughal/ahmed-raza-khan-urdu-corpus) |
| **`urdu-wikipedia-2026-rag-sum`** | Dataset | 55.36M words · 419,039 rows · 3 configs (177K Dec 2026 articles, 43.5K summaries, 198K RAG passages) | [`qmmughal/urdu-wikipedia-2026-rag-sum`](https://huggingface.co/datasets/qmmughal/urdu-wikipedia-2026-rag-sum) |
| **`urdu-bpe-tokenizer`** | Tokenizer | 48,000-vocab Byte-Level BPE · **1.221 tok/word** (2.56× fewer tokens than Qwen2.5-7B) | [`qmmughal/urdu-bpe-tokenizer`](https://huggingface.co/qmmughal/urdu-bpe-tokenizer) |
| **`urdu-author-attribution`** *(v1.1)* | Model | 151-class zero-pickle classifier · **87.68% Top-1 / 94.89% Top-5** test accuracy (23.2 MB) | [`qmmughal/urdu-author-attribution`](https://huggingface.co/qmmughal/urdu-author-attribution) |
| **`urdu-etymology-classifier`** | Model | 4-stratum loanword origin classifier (Arabic/Persian/Indo-Aryan/European) · **71.83% acc / 0.6886 Macro-F1** | [`qmmughal/urdu-etymology-classifier`](https://huggingface.co/qmmughal/urdu-etymology-classifier) |
| **`urdu-open-suite`** | Space | Free Static Space (`sdk: static`) · Live client-side int8 JS ML inference + Unicode-safe dataset explorer | [`qmmughal/urdu-open-suite`](https://huggingface.co/spaces/qmmughal/urdu-open-suite) |
| **`urdu-nlp-eval`** | Eval Harness | Reproducible 6-task benchmark suite & verified `leaderboard.json` | [GitHub: `urdu-nlp-eval`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-nlp-eval) |

---

## 1. Four Clean, Strictly Validated Urdu Datasets

Every dataset in the suite shares the same engineering contract:
- **Strict Urdu Unicode Normalization:** NFC normalization converting stray Arabic codepoints into standard Urdu equivalents (`ك` → `ک`, `ي`/`ى` → `ی`, `ه` → `ہ`), stripping Tatweel (`ـ`) and invisible BiDi/BOM control characters while preserving **ZWNJ (`\u200C`)** and **Alef Madda (`آ`)**.
- **Deterministic Zero-Leakage Splits:** Train/validation/test splits are assigned via deterministic SHA-256 hashing on the canonical entity (word/lemma, work, or `page_id`) — guaranteeing **0 overlapping entities** across splits.
- **Automated Quality Audits:** Every release passes `pytest` unit tests and a full-Parquet validator checking for 0 null primary fields, 0 residual wikitext/HTML artifacts, and valid Hugging Face dataset cards.

### 1.1 `qmmughal/urdu-open-lexicon` (190,548 Rows, 8 Configs)

Built reproducibly from English Wiktionary (via Kaikki.org / `wiktextract`) and Urdu Wiktionary (`urwiktionary`), [`qmmughal/urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon) packs eight distinct linguistic tasks into one unified dataset:

| Config | Description | Rows | Splits |
| :--- | :--- | ---: | :--- |
| **`lexicon`** *(default)* | Full structured entries (headword, diacritics, Romanization, Devanagari cognate, POS, IPA, definitions, synonyms/antonyms, etymology) | 10,490 | `train` |
| **`diacritization`** | Undiacritized → Diacritized (*Aerab* / اعراب) pairs with POS & homograph ambiguity flag (`5,418` ambiguous rows) | 31,026 | `train` (24,857) / `val` (3,155) / `test` (3,014) |
| **`transliteration`** | Multi-script Urdu ↔ Roman Urdu pairs (`9,012` also aligned with Devanagari cognates) | 41,364 | `train` (33,182) / `val` (4,136) / `test` (4,046) |
| **`g2p`** | Urdu + diacritized Urdu → IPA pronunciation across `7,357` unique words for TTS/ASR | 8,602 | `train` (6,842) / `val` (901) / `test` (859) |
| **`inflections`** | Morphological paradigms across `2,649` lemmas with grammatical feature tags | 60,725 | `train` (48,100) / `val` (5,659) / `test` (6,966) |
| **`etymology`** | Loanword origins with normalized language codes and macro-families | 7,443 | `train` |
| **`en_ur_dictionary`** | Bilingual English → Urdu dictionary | 24,990 | `train` |
| **`ur_ur_dictionary`** | Native Urdu → Urdu dictionary | 5,908 | `train` |

```python
from datasets import load_dataset

# Load zero-leakage Urdu Aerab (diacritization) splits
diac = load_dataset("qmmughal/urdu-open-lexicon", "diacritization")
print(diac["test"][0])

# Load Urdu Grapheme-to-Phoneme (IPA) pairs for TTS/ASR
g2p = load_dataset("qmmughal/urdu-open-lexicon", "g2p", split="test")
```

---

### 1.2 `qmmughal/urdu-open-literature` v1.1 (6.52M Words, 1,038 Authors)

Compiled from Urdu Wikisource, Urdu Wikiquote, Urdu Wikibooks, and the public-domain *Hadaiq-e-Bakhshish* diwan, [`qmmughal/urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature) preserves poetic line breaks, stanza structure, and author attribution across **6 Parquet configs**:

- **`all` (13,030 rows, 6,524,297 words, 1,038 authors):** Unified deduplicated corpus.
- **`poetry` (10,736 rows):** Ghazals, naats, salams, nazms, rubaiyat, qasidas, and masnavis.
- **`prose` (1,355 rows):** Classical short stories, novels, essays, and literary criticism (*Aab-e-Hayat*, *Fasana-e-Ajaib*, Saadat Hasan Manto, etc.).
- **`quotes` (3,186 rows):** Attributed aphorisms and `220` Urdu proverbs (*ضرب الامثال*) across `706` figures and topics.
- **`books` (326 rows):** Literary and educational chapters from Urdu Wikibooks.
- **`author_attribution` (9,546 rows, 151 classes):** Deterministic zero-overlap benchmark (`train`: 7,596 / `val`: 992 / `test`: 958) covering every classical author with ≥20 works — led by Allama Muhammad Iqbal (639), Mir Taqi Mir (589), Mirza Ghalib (342), Nazeer Akbarabadi (279), Mushafi (273), Saadat Hasan Manto (196), Daagh Dehlvi (179), Akbar Allahabadi (148), and Imam Ahmed Raza Khan Barelvi (103, #16 in the corpus).

---

### 1.3 `qmmughal/ahmed-raza-khan-urdu-corpus` (Public Domain, 199K Primary Urdu Words)

Imam Ahmed Raza Khan Barelvi (`احمد رضا خان بریلوی`, 1856–1921) made a monumental contribution to classical Urdu poetry and translational prose. [`qmmughal/ahmed-raza-khan-urdu-corpus`](https://huggingface.co/datasets/qmmughal/ahmed-raza-khan-urdu-corpus) curates his authentic **public-domain** Urdu works into **4 clean Apache Parquet configurations (6,349 total rows)**:

| Config | Description | Rows | Primary Urdu Words |
| :--- | :--- | ---: | ---: |
| **`poetry`** *(default)* | Deduplicated *Hadaiq-e-Bakhshish* (`حدائق بخشش`) — *Naats*, *Salams*, *Hamds*, *Manqabats*, *Qasidas* (**2,306 couplets**), with both original diacritized and undiacritized text | 103 | 39,677 |
| **`kanz_ul_iman`** | Complete ***Kanz-ul-Iman*** (`کنز الایمان`, 1911) — all **114 Surahs / 6,236 Ayahs** aligned verse-for-verse across **Arabic (Uthmani)**, **Urdu (*Kanz-ul-Iman*)**, and **English** | 6,236 | 159,685 |
| **`quotes_and_malfuzat`** | Cleaned Urdu sayings & *Malfuzat* excerpts from Urdu Wikiquote | 3 | 74 |
| **`encyclopedia_reference`** | Biographical & bibliographical reference articles from December 2026 Urdu Wikipedia | 7 | — |

> **Data-Quality Note:** While building this corpus, we deliberately rejected garbled Nastaliq OCR scans from archival dumps and caught a mislabeled upstream Quran API edition (`ur.ahmedraza` returned Arabic text instead of Urdu!), switching to the verified `ur.kanzuliman` edition and applying space/diacritic-stripped fingerprinting to eliminate near-duplicate poem titles. Clean data beats noisy volume every time.

```python
from datasets import load_dataset

kanz = load_dataset("qmmughal/ahmed-raza-khan-urdu-corpus", "kanz_ul_iman", split="train")
print(kanz[0]["arabic_uthmani"])
print(kanz[0]["urdu_kanz_ul_iman"])
print(kanz[0]["english_kanz_ul_iman"])
```

---

### 1.4 `qmmughal/urdu-wikipedia-2026-rag-sum` (55.36M Words, 419,039 Rows)

We parsed all **736,158** main-namespace pages from the **December 2026** Urdu Wikipedia dump (`urwiki-latest-pages-articles.xml.bz2`), filtering out ~558K redirects, disambiguation pages, and one-line bot stubs (`≥60` words and `≥65%` Urdu script required) and stripping reference/external-link/gallery boilerplate to yield **0 residual wikitext artifacts** across three task-ready configs:

- **`articles` (177,483 rows, 55,363,347 words):** Clean full-text encyclopedic pretraining corpus.
- **`summarization` (43,521 rows — 34,801 / 4,243 / 4,477):** Article section bodies (`≥80` words) paired with encyclopedia lead summaries (`25–250` words).
- **`retrieval_passages` (198,035 rows — 157,737 / 19,439 / 20,859):** Section-level RAG & dense retrieval pairs mapping `query = "<title> — <section_heading>"` to cleaned section passages (`40–600` words).

---

## 2. Fixing Urdu Tokenization Bloat: `qmmughal/urdu-bpe-tokenizer`

We trained [`qmmughal/urdu-bpe-tokenizer`](https://huggingface.co/qmmughal/urdu-bpe-tokenizer) — a dedicated, 100% lossless **48,000-vocabulary Byte-Level BPE tokenizer** — from scratch on **61.84 million words** of clean Urdu Wikipedia 2026 + Classical Urdu Literature.

Evaluated on 1,000 held-out Urdu Wikipedia 2026 summaries and 500 held-out Classical Urdu Literature works:

| Tokenizer | Vocab Size | Urdu Wiki 2026 (tok/word ↓) | Chars / Token (↑) | Classical Lit (tok/word ↓) | Relative Token Cost |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`qmmughal/urdu-bpe-tokenizer`** | **48,000** | **1.221** | **3.98** | **1.269** | **1.00× (ours)** |
| `xlm-roberta-base` | 250,002 | 1.399 | 3.47 | 1.347 | 1.15× (5.2× larger vocab) |
| `bert-base-multilingual-cased` | 119,547 | 1.750 | 2.77 | 1.685 | 1.43× |
| `Qwen/Qwen2.5-7B` | 151,643 | 3.121 | 1.56 | 2.939 | **2.56× more tokens** |
| `gpt2` | 50,257 | 5.976 | 0.81 | 5.519 | **4.89× more tokens** |

With a 48K vocabulary (nearly 5.2× smaller than XLM-R's embedding table), `qmmughal/urdu-bpe-tokenizer` cuts token count by **2.56× vs. Qwen2.5** and preserves exact byte-level round-trip fidelity for ZWNJ, Aerab diacritics, punctuation, and mixed Latin/digits:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("qmmughal/urdu-bpe-tokenizer")
text = "خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے، خدا بندے سے خود پوچھے بتا تیری رضا کیا ہے"

ids = tok.encode(text, add_special_tokens=False)
print(f"{len(text.split())} words -> {len(ids)} tokens")  # 20 words -> 21 tokens
assert tok.decode(ids) == text
```

---

## 3. Two Lightweight, Zero-Pickle Urdu Classifiers

Rather than shipping opaque `.pkl` / `.joblib` files that carry pickle deserialization risks and break across `scikit-learn` upgrades, both classifiers in our suite serialize purely to **compressed NumPy (`weights.npz`: float16 `coef` + float32 `intercept` & IDF) + plain JSON (`vocab.json`, `labels.json`, `config.json`)** — saving in under a second and loading safely anywhere.

### 3.1 Classical Urdu Author Attribution (`qmmughal/urdu-author-attribution` v1.1)

Trained on the 151-author zero-overlap benchmark in `urdu-open-literature`, [`qmmughal/urdu-author-attribution`](https://huggingface.co/qmmughal/urdu-author-attribution) combines **120,000 sublinear TF-IDF features** (`80,000` `char_wb` 2–5 n-grams capturing *radeef*/*qafiya* rhyme patterns and orthography + `40,000` word 1–2 n-grams capturing lexical imagery) with a class-balanced `LinearSVC (C=1.5)` and validation temperature-calibrated softmax (`T = 12.0`).

| Split | Samples | Top-1 Acc | Top-3 Acc | Top-5 Acc | Macro-F1 | Weighted-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation** | 992 | **89.62%** | **93.95%** | **95.26%** | 0.8348 | 0.8908 |
| **Test** | 958 | **87.68%** | **93.53%** | **94.89%** | 0.8269 | 0.8742 |

On the v1.1 addition of **Imam Ahmed Raza Khan Barelvi (`احمد رضا خان بریلوی`)**, the model achieves **Precision = 88.89%**, **Recall = 100.00%** (8/8 held-out test poems), and **F1 = 0.9412** — all inside a **23.2 MB** zero-pickle package.

### 3.2 Urdu Etymology & Loanword Origin Classifier (`qmmughal/urdu-etymology-classifier`)

Urdu's rich vocabulary draws from four major historical strata: **Arabic**, **Persian**, **Indo-Aryan** (Sanskrit/Prakrit/Hindustani), and **European** (English/Portuguese/French/Greek/Latin). [`qmmughal/urdu-etymology-classifier`](https://huggingface.co/qmmughal/urdu-etymology-classifier) predicts a word's ultimate etymological stratum purely from subword character morphology:

| Stratum | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| **Arabic** | 0.7469 | 0.8067 | **0.7756** | 150 |
| **Indo-Aryan** | 0.7303 | 0.7386 | **0.7345** | 176 |
| **Persian** | 0.7192 | 0.6562 | **0.6863** | 160 |
| **European** | 0.5581 | 0.5581 | **0.5581** | 43 |
| **Overall Test** | **0.7177** *(weighted)* | **0.7183** *(acc)* | **0.6886** *(macro)* / **0.7172** *(weighted)* | **529** |

> **Linguistic Engineering Lesson:** Our first prototype trained on Wiktionary's *immediate* donor language and got only `0.29` F1 on Arabic words — because hundreds of Arabic roots (`محبت`, `انقلاب`, `کتاب`) entered Urdu *via* Classical Persian! Switching labels to authentic **ultimate-stratum priority** (`all_origin_families`: Arabic → Persian → Indo-Aryan → European) jumped Macro-F1 from **`0.4644` → `0.6886`** and Arabic F1 from **`0.29` → `0.7756`**.

---

## 4. Engineering Notes: Running Live ML & Urdu Search in a Free Static Space

We wanted anyone to explore all 4 datasets and test both ML models live with zero cold starts and zero GPU/server cost at **[`qmmughal/urdu-open-suite`](https://huggingface.co/spaces/qmmughal/urdu-open-suite)** (`sdk: static`). Two engineering tricks made it shine:

### Trick 1: In-Browser int8 Quantized ML Inference (~2 ms, Zero Backend)
We exported compact int8-quantized JSON versions of both linear models:
- **Top-40 Classical Author Attribution (`web_author_model.json`, 740 KB):** **88.20% Top-1 / 96.07% Top-5** on 534 Top-40 test works (including Allama Iqbal, Mirza Ghalib, Mir Taqi Mir, Nazeer Akbarabadi, and Imam Ahmed Raza Khan Barelvi).
- **4-Stratum Etymology Classifier (`web_etymology_model.json`, 160 KB):** Full parity with the Python model.

A ~70-line vanilla JavaScript module in `index.html` computes exact `scikit-learn`-compatible sublinear L2-normalized TF-IDF vectors, dequantizes int8 dot products, and applies temperature-scaled softmax right inside the visitor's browser in **1–3 milliseconds**.

### Trick 2: Unicode-Safe Urdu Search on Hugging Face Datasets Server
When wiring up our live dataset explorer tabs, we hit a subtle non-Latin gotcha: Hugging Face Datasets Server's `/search` endpoint uses a Latin/ASCII full-text tokenizer that strips Urdu/Arabic script, returning `0` matches for queries like `محمد اقبال` or `کتاب`.

The fix? Query the Datasets Server's DuckDB SQL **`/filter`** endpoint with case-insensitive **`ILIKE`** over string columns (with automatic Urdu keyboard normalization and a `/search` fallback for English/Latin queries inside list columns):

```javascript
const safe = normalizeUrdu(query).replace(/'/g, "''").replace(/[%_\\]/g, "");
const where = columns.map(c => `"${c}" ILIKE '%${safe}%'`).join(" OR ");
const url = `https://datasets-server.huggingface.co/filter?dataset=${encodeURIComponent(dataset)}&config=${encodeURIComponent(config)}&split=${encodeURIComponent(split)}&where=${encodeURIComponent(where)}&offset=0&length=10`;
```

That one change instantly unlocked full UTF-8 Urdu & English search across all 4 datasets in the Space (`635` poems for `محمد اقبال`, `103` for `احمد رضا خان بریلوی`, `122` trilingual *Kanz-ul-Iman* verses for `رحمت`, `1,784` Wikipedia 2026 RAG passages for `پاکستان`).

---

## 5. Reproducible 6-Task Baseline Leaderboard (`urdu-nlp-eval`)

All baselines can be reproduced locally in ~35 seconds on CPU via [`urdu-nlp-eval`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-nlp-eval):

| Benchmark Task | Dataset & Split | Samples | Baseline Model | Primary Metric | Secondary Metrics |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **Classical Author Attribution (151 classes)** | `urdu-open-literature` (`author_attribution/test`) | 958 | `qmmughal/urdu-author-attribution` | **Top-1: 87.68%** | Top-3: 93.53% · Top-5: 94.89% · Macro-F1: 0.8269 |
| **Urdu Etymology & Origin (4 strata)** | `urdu-open-lexicon` (`etymology`, test) | 529 | `qmmughal/urdu-etymology-classifier` | **Acc: 71.83%** | Macro-F1: 0.6886 · Weighted-F1: 0.7172 |
| **Urdu Wikipedia 2026 RAG Retrieval** | `urdu-wikipedia-2026-rag-sum` (`retrieval_passages/test`) | 1,000 queries / 20,859 passages | TF-IDF (`char_wb` 2–4) Cosine | **MRR@10: 0.3648** | R@1: 26.9% · R@5: 50.2% · R@10: 59.2% |
| **Urdu Diacritization (Aerab)** | `urdu-open-lexicon` (`diacritization/test`) | 3,014 | No-Diacritic Identity (lower bound) | **CER: 0.2029** | Exact Match: 0.0% |
| **Urdu → Roman Transliteration** | `urdu-open-lexicon` (`transliteration/test`) | 4,046 | Rule-based Orthographic Mapper | **CER: 0.3330** | Exact Match: 2.1% |
| **Urdu G2P (IPA)** | `urdu-open-lexicon` (`g2p/test`) | 859 | Rule-based Orthographic Mapper | **PER: 0.5023** | Exact Match: 1.75% |

```bash
git clone https://github.com/qmmughal/urdu-open-nlp.git
cd urdu-open-nlp/urdu-nlp-eval
pip install -r requirements.txt
python evaluate_all.py
```

---

## 6. Open Challenges & Call for Community Contributions

These baselines are intentionally lightweight and transparent — leaving huge, exciting headroom for the open-source Urdu NLP community to push far higher:

- **Neural Urdu Aerab Restoration & Homograph Disambiguation:** Beat the `0.2029` CER lower bound on `urdu-open-lexicon/diacritization` (`31,026` pairs with `5,418` ambiguous homographs).
- **Neural Urdu G2P & Open Urdu TTS:** Fine-tune ByT5 / Transformer G2P on `urdu-open-lexicon/g2p` (`8,602` IPA pairs) to smash the `0.5023` rule-based PER.
- **Dense Urdu Embedding & Reranker Models:** Fine-tune multilingual BGE/E5/GTE encoders on `urdu-wikipedia-2026-rag-sum/retrieval_passages` (`157K` train pairs) and beat our `0.3648` lexical MRR@10.
- **Classical Urdu Stylometry & Humanities Pretraining:** Train small Urdu foundation models or LoRA adapters using our `48K` Urdu BPE tokenizer + `62M+` clean words of Wikipedia 2026, classical literature, and trilingual *Kanz-ul-Iman*.

---

## Links & Source Code

- **Official Hugging Face Collection (all 8 resources):** https://huggingface.co/collections/qmmughal/urdu-open-nlp-suite-6b29fd1ddb19b86952673e0f
- **Live Interactive Space:** https://huggingface.co/spaces/qmmughal/urdu-open-suite
- **Datasets on Hugging Face:**
  - https://huggingface.co/datasets/qmmughal/urdu-open-lexicon
  - https://huggingface.co/datasets/qmmughal/urdu-open-literature
  - https://huggingface.co/datasets/qmmughal/ahmed-raza-khan-urdu-corpus
  - https://huggingface.co/datasets/qmmughal/urdu-wikipedia-2026-rag-sum
- **Models & Tokenizer on Hugging Face:**
  - https://huggingface.co/qmmughal/urdu-bpe-tokenizer
  - https://huggingface.co/qmmughal/urdu-author-attribution
  - https://huggingface.co/qmmughal/urdu-etymology-classifier
- **Open-Source Pipeline & Evaluation Code on GitHub:**
  - [urdu-open-lexicon](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-open-lexicon) · [urdu-open-literature](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-open-literature) · [urdu-wikipedia-2026-rag-sum](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-wikipedia-2026-rag-sum) · [urdu-bpe-tokenizer](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-bpe-tokenizer) · [urdu-author-attribution](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-author-attribution) · [urdu-etymology-classifier](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-etymology-classifier) · [urdu-open-suite](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-open-suite) · [urdu-nlp-eval](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-nlp-eval)

*All datasets and model weights are released under **CC BY-SA 4.0** (with primary classical literary works in the **Public Domain** and pipeline/evaluation code additionally licensed under **MIT**). Try the live Space, open a discussion on any repo, or submit a PR to beat the leaderboard!*
