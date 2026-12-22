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
      name: Classical Urdu Author Attribution (150 classes)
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
      value: 0.9347
    - name: Top-5 Accuracy
      type: accuracy
      value: 0.9484
    - name: Macro F1
      type: f1
      value: 0.8340
    - name: Weighted F1
      type: f1
      value: 0.8751
---

# Classical Urdu Author Attribution (150 Authors)

A lightweight, **zero-pickle** (22.9 MB safe NumPy + JSON) **150-class Classical Urdu Author Attribution** classifier trained on [`qmmughal/urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature) (`author_attribution` config).

Given an Urdu poem, ghazal, or prose passage, it predicts the most likely classical Urdu poet or writer across **150 authors** — including Allama Muhammad Iqbal (`محمد اقبال`), Mir Taqi Mir (`میر تقی میر`), Mirza Ghalib (`مرزا غالب`), Nazeer Akbarabadi (`نظیر اکبر آبادی`), Saadat Hasan Manto (`سعادت حسن منٹو`), Daagh Dehlvi (`داغ دہلوی`), Akbar Allahabadi (`اکبر الہ آبادی`), and 143 other classical literary figures.

> **Try it live:** [`qmmughal/urdu-open-suite`](https://huggingface.co/spaces/qmmughal/urdu-open-suite)

## Evaluation Results

Evaluated on the deterministic, zero-overlap splits of `qmmughal/urdu-open-literature` (`author_attribution`, 150 classes, `train`: 7,508 / `validation`: 985 / `test`: 950):

| Split | Samples | Top-1 Accuracy | Top-3 Accuracy | Top-5 Accuracy | Macro F1 | Weighted F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Validation** | 985 | **89.54%** | **94.01%** | **95.13%** | 0.8341 | 0.8905 |
| **Test** | 950 | **87.68%** | **93.47%** | **94.84%** | 0.8340 | 0.8751 |

## Model Architecture & Serialization

- **Features (120,000 total):**
  - Character n-grams (`char_wb`, 2–5, sublinear TF-IDF, 80,000 features) — captures rhyme/meter suffixes (*radeef*/*qafiya*), morphological style, and orthography.
  - Word n-grams (1–2, sublinear TF-IDF, 40,000 features) — captures lexical signatures and imagery.
- **Classifier:** Class-balanced `LinearSVC (C=1.5)` with temperature-calibrated softmax probabilities (`T = 12.0`, tuned by minimizing validation NLL = `0.5206`).
- **Zero-Pickle Safe Storage:** Weights are stored in compressed `weights.npz` (float16 `coef` + float32 `intercept` & IDF vectors, 22.9 MB) alongside `vocab.json`, `labels.json`, and `config.json` — eliminating pickle security risks and scikit-learn version lock-in.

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

- **Pen names (*takhallus*):** Classical Urdu ghazals often contain the poet's pen name (*takhallus*) in the final couplet (*maqta*); accuracy on full poems benefits from both stylistic features and occasional *takhallus* mentions, whereas isolated 1–2 line couplets without a *takhallus* are inherently harder (often ranking the true poet within Top-3 / Top-5).
- **Domain scope:** Covers 150 classical/public-domain authors represented with ≥20 works in Urdu Wikisource & Wikibooks; modern authors outside the 150-label set cannot be predicted directly.

## Licensing & Attribution

Trained on [`qmmughal/urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature) (CC BY-SA 4.0 / Public Domain). Released under **CC BY-SA 4.0** (code in `train.py` and `inference.py` is additionally available under MIT).
