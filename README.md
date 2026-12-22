---
language:
- ur
license: cc-by-sa-4.0
library_name: scikit-learn
pipeline_tag: text-classification
datasets:
- qmmughal/urdu-open-literature
tags:
- urdu
- author-attribution
- stylometry
- poetry
- literature
- text-classification
- linear-svc
- tfidf
- zero-pickle
model-index:
- name: urdu-author-attribution
  results:
  - task:
      type: text-classification
      name: Classical Urdu Author Attribution (151 classes)
    dataset:
      name: Urdu Open Literature (author_attribution)
      type: qmmughal/urdu-open-literature
      config: author_attribution
      split: test
    metrics:
    - name: Top-1 Accuracy
      type: accuracy
      value: 0.8768
    - name: Top-3 Accuracy
      type: accuracy
      value: 0.9353
    - name: Top-5 Accuracy
      type: accuracy
      value: 0.9489
    - name: Macro F1
      type: f1
      value: 0.8269
    - name: Weighted F1
      type: f1
      value: 0.8742
---

# Classical Urdu Author Attribution (151 Authors)

A lightweight, **zero-pickle** (23.2 MB safe NumPy + JSON) **151-class Classical Urdu Author Attribution** classifier trained on [`qmmughal/urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature) (`author_attribution` config, v1.1).

Given an Urdu poem, naat, ghazal, or prose passage, it predicts the most likely classical Urdu poet or writer across **151 authors** — including Allama Muhammad Iqbal (`محمد اقبال`), Mir Taqi Mir (`میر تقی میر`), Mirza Ghalib (`مرزا غالب`), Imam Ahmed Raza Khan Barelvi (`احمد رضا خان بریلوی`), Nazeer Akbarabadi (`نظیر اکبر آبادی`), Saadat Hasan Manto (`سعادت حسن منٹو`), Daagh Dehlvi (`داغ دہلوی`), Akbar Allahabadi (`اکبر الہ آبادی`), and 143 other classical literary figures.

> **Try it live:** [`qmmughal/urdu-open-suite`](https://huggingface.co/spaces/qmmughal/urdu-open-suite)

## Evaluation Results

Evaluated on the deterministic, zero-overlap splits of `qmmughal/urdu-open-literature` (`author_attribution`, **151 classes**, `train`: 7,596 / `validation`: 992 / `test`: 958):

| Split | Samples | Top-1 Accuracy | Top-3 Accuracy | Top-5 Accuracy | Macro F1 | Weighted F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation** | 992 | **89.62%** | **93.95%** | **95.26%** | 0.8348 | 0.8908 |
| **Test** | 958 | **87.68%** | **93.53%** | **94.89%** | 0.8269 | 0.8742 |

### Notable v1.1 Addition: Imam Ahmed Raza Khan Barelvi (`احمد رضا خان بریلوی`)
- Integrated 103 deduplicated *Hadaiq-e-Bakhshish* works (#16 most-represented author in the corpus; standalone corpus at [`qmmughal/ahmed-raza-khan-urdu-corpus`](https://huggingface.co/datasets/qmmughal/ahmed-raza-khan-urdu-corpus)).
- Held-out test performance for `احمد رضا خان بریلوی` (`support = 8`): **Precision = 88.89%**, **Recall = 100.00%** (8/8), **F1 = 0.9412**.

## Model Architecture & Serialization

- **Features (120,000 total):**
  - Character n-grams (`char_wb`, 2–5, sublinear TF-IDF, 80,000 features) — captures rhyme/meter suffixes (*radeef*/*qafiya*), morphological style, and orthography.
  - Word n-grams (1–2, sublinear TF-IDF, 40,000 features) — captures lexical signatures and imagery.
- **Classifier:** Class-balanced `LinearSVC (C=1.5)` with temperature-calibrated softmax probabilities (`T = 12.0`, tuned by minimizing validation NLL = `0.5220`).
- **Zero-Pickle Safe Storage:** Weights are stored in compressed `weights.npz` (float16 `coef` + float32 `intercept` & IDF vectors, 23.2 MB) alongside `vocab.json`, `labels.json`, and `config.json` — eliminating pickle security risks and scikit-learn version lock-in.

## Quick Start

```python
from huggingface_hub import snapshot_download
from inference import UrduAuthorAttributor

model_dir = snapshot_download("qmmughal/urdu-author-attribution")
clf = UrduAuthorAttributor(model_dir)

poem = """خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے
خدا بندے سے خود پوچھے بتا تیری رضا کیا ہے"""

for pred in clf.predict(poem, top_k=5):
    print(f"{pred['author']}: {pred['score']*100:.1f}%")
```

## Limitations & Notes

- **Pen names (*takhallus*):** Classical Urdu ghazals and naats often contain the poet's pen name (*takhallus*) in the final couplet (*maqta*); accuracy on full poems benefits from both stylistic features and occasional *takhallus* mentions, whereas isolated 1–2 line couplets without a *takhallus* are inherently harder (often ranking the true poet within Top-3 / Top-5).
- **Domain scope:** Covers 151 classical/public-domain authors represented with ≥20 works in `qmmughal/urdu-open-literature`; modern authors outside the 151-label set cannot be predicted directly.

## Licensing & Attribution

Trained on [`qmmughal/urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature) (CC BY-SA 4.0 / Public Domain). Released under **CC BY-SA 4.0** (code in `train.py` and `inference.py` is additionally available under MIT).
