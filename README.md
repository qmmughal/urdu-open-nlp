---
language:
- ur
license: cc-by-sa-4.0
library_name: scikit-learn
pipeline_tag: text-classification
datasets:
- qmmughal/urdu-open-lexicon
tags:
- urdu
- etymology
- linguistics
- loanwords
- morphology
- text-classification
- linear-svc
- zero-pickle
model-index:
- name: urdu-etymology-classifier
  results:
  - task:
      type: text-classification
      name: Urdu Etymology & Loanword Origin Classification (4 Strata)
    dataset:
      name: Urdu Open Lexicon (etymology)
      type: qmmughal/urdu-open-lexicon
      config: etymology
      split: test
    metrics:
    - name: Accuracy
      type: accuracy
      value: 0.7183
    - name: Macro F1
      type: f1
      value: 0.6886
    - name: Weighted F1
      type: f1
      value: 0.7172
---

# Urdu Etymology & Loanword Origin Classifier

A lightweight, **zero-pickle** subword morphological classifier trained on [`qmmughal/urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon) (`etymology` config) that predicts the ultimate etymological stratum of any Urdu word across **4 major linguistic origins**:

- **Arabic** (e.g., `محبت`, `انقلاب`, `کتاب`)
- **Persian** (e.g., `خوشبو`, `آسمان`, `دوست`)
- **Indo-Aryan** — Sanskrit, Prakrit, Hindustani (e.g., `پانی`, `گھر`, `بھائی`)
- **European** — English, Portuguese, French, Greek, Latin (e.g., `کمپیوٹر`, `سکول`, `کیمرہ`)

> **Try it live in the browser:** [`qmmughal/urdu-open-suite`](https://huggingface.co/spaces/qmmughal/urdu-open-suite)

## Evaluation Results

Evaluated on deterministic zero-leakage SHA-256 word splits (`train`: 4,087 / `validation`: 563 / `test`: 529):

| Stratum | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| **Arabic** | 0.7469 | 0.8067 | **0.7756** | 150 |
| **Indo-Aryan** | 0.7303 | 0.7386 | **0.7345** | 176 |
| **Persian** | 0.7192 | 0.6562 | **0.6863** | 160 |
| **European** | 0.5581 | 0.5581 | **0.5581** | 43 |
| **Overall Test** | **0.7177** *(weighted)* | **0.7183** *(acc)* | **0.6886** *(macro)* / **0.7172** *(weighted)* | **529** |

## Quick Start

```python
from huggingface_hub import snapshot_download
from inference import UrduEtymologyClassifier

model_dir = snapshot_download("qmmughal/urdu-etymology-classifier")
clf = UrduEtymologyClassifier(model_dir)
print(clf.predict("انقلاب"))
# [{'origin': 'Arabic', 'score': 0.873}, ...]
```

Includes both full zero-pickle NumPy+JSON weights (`weights.npz` + `vocab.json`) and a compact **160 KB** int8 quantized browser model (`web_etymology_model.json`) powering live client-side inference in `qmmughal/urdu-open-suite`.

## Licensing & Attribution

Trained on [`qmmughal/urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon) (CC BY-SA 4.0). Model weights are released under **CC BY-SA 4.0**; code is additionally licensed under MIT.
