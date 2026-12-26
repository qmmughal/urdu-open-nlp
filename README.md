# Urdu Open NLP Suite

[![CI](https://github.com/qmmughal/urdu-open-nlp/actions/workflows/ci.yml/badge.svg)](https://github.com/qmmughal/urdu-open-nlp/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-per--folder%20CC%20BY--SA%204.0%20%2F%20MIT-blue)](#licenses)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-qmmughal-yellow)](https://huggingface.co/qmmughal)
[![Space](https://img.shields.io/badge/Space-urdu--open--suite-orange)](https://huggingface.co/spaces/qmmughal/urdu-open-suite)
[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-informational)](https://qmmughal.github.io/urdu-open-nlp/)

By **Qaiser Mehmood** / **92 Logics**.

Open Urdu models, datasets, and demos built on our own and openly licensed data. This repository is the public home for the suite: each former project lives in its own top-level folder, with that project's commit history kept intact. Trained weights, Parquet datasets, and live demos are published on Hugging Face; this tree holds the pipelines, evaluation code, tokenizer files, and Space sources.

Documentation: [https://qmmughal.github.io/urdu-open-nlp/](https://qmmughal.github.io/urdu-open-nlp/) (enable GitHub Pages after the docs workflow publishes the `gh-pages` branch).

## Folders

| Folder | What it is | Hugging Face |
| :--- | :--- | :--- |
| [`urdu-open-suite`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-open-suite) | Live browser explorer and in-browser AI playground for the suite (static Space plus a local Gradio `app.py`). | [Space: urdu-open-suite](https://huggingface.co/spaces/qmmughal/urdu-open-suite) |
| [`urdu-nlp-eval`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-nlp-eval) | Reproducible evaluation scripts and verified baseline leaderboards for the suite's datasets and models. | No dedicated Hub repo; results are documented in the folder README and on the [suite Space](https://huggingface.co/spaces/qmmughal/urdu-open-suite). |
| [`urdu-etymology-classifier`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-etymology-classifier) | Zero-pickle 4-stratum Urdu etymology and loanword-origin classifier (Arabic, Persian, Indo-Aryan, European), trained on `urdu-open-lexicon`. The folder README reports 71.83% test accuracy and 0.6886 Macro-F1. | [Model: urdu-etymology-classifier](https://huggingface.co/qmmughal/urdu-etymology-classifier) |
| [`urdu-bpe-tokenizer`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-bpe-tokenizer) | Dedicated 48,000-vocabulary Byte-Level BPE tokenizer for Urdu, trained on 61.84 million words from Urdu Wikipedia 2026 and classical literature. The folder README reports 1.221 tokens/word on held-out Wikipedia 2026 summaries. | [Model: urdu-bpe-tokenizer](https://huggingface.co/qmmughal/urdu-bpe-tokenizer) |
| [`urdu-author-attribution`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-author-attribution) | Zero-pickle 151-class Classical Urdu author-attribution classifier trained on `urdu-open-literature`. The folder README reports 87.68% Top-1 and 94.89% Top-5 test accuracy. | [Model: urdu-author-attribution](https://huggingface.co/qmmughal/urdu-author-attribution) |
| [`urdu-wikipedia-2026-rag-sum`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-wikipedia-2026-rag-sum) | Streaming ETL pipeline and dataset card for the December 2026 Urdu Wikipedia retrieval and summarization dataset (55.36 million words, 419,039 rows, 3 Parquet configs). | [Dataset: urdu-wikipedia-2026-rag-sum](https://huggingface.co/datasets/qmmughal/urdu-wikipedia-2026-rag-sum) |
| [`urdu-open-literature`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-open-literature) | ETL pipeline, validation suite, and dataset card for the Urdu Open Literature and Humanities Corpus (6.52 million words, 6 Parquet configs, including a 151-author attribution benchmark). | [Dataset: urdu-open-literature](https://huggingface.co/datasets/qmmughal/urdu-open-literature) |
| [`urdu-open-lexicon`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-open-lexicon) | ETL pipeline, validation suite, and dataset card for the Urdu Open Lexicon and Multi-Task Linguistic Suite (190,548 rows, 8 Parquet configs covering lexicon, diacritization, G2P, transliteration, inflections, etymology, and dictionaries). | [Dataset: urdu-open-lexicon](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon) |
| [`urdu-text-clean`](https://github.com/qmmughal/urdu-open-nlp/tree/main/urdu-text-clean) | Pip-installable Urdu text cleaner: Unicode normalization, optional aerab removal, digit conversion, sentence splitting, tokenization, and optional Roman Urdu transliteration. | Optional Space: [roman-urdu-transliterator](https://huggingface.co/spaces/qmmughal/roman-urdu-transliterator) |

## Related Hugging Face pages

These Hub pages belong to the same suite. Models and datasets live on Hugging Face; large binaries are not stored in this Git repository.

**Models**

- [urdu-author-attribution](https://huggingface.co/qmmughal/urdu-author-attribution)
- [urdu-etymology-classifier](https://huggingface.co/qmmughal/urdu-etymology-classifier)
- [urdu-bpe-tokenizer](https://huggingface.co/qmmughal/urdu-bpe-tokenizer)
- [urdu-author-transformer](https://huggingface.co/qmmughal/urdu-author-transformer)
- [roman-urdu-transliterator](https://huggingface.co/qmmughal/roman-urdu-transliterator)

**Datasets**

- [urdu-open-literature](https://huggingface.co/datasets/qmmughal/urdu-open-literature)
- [urdu-wikipedia-2026-rag-sum](https://huggingface.co/datasets/qmmughal/urdu-wikipedia-2026-rag-sum)
- [urdu-open-lexicon](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon)
- [ahmed-raza-khan-urdu-corpus](https://huggingface.co/datasets/qmmughal/ahmed-raza-khan-urdu-corpus)

**Spaces**

- [urdu-open-suite](https://huggingface.co/spaces/qmmughal/urdu-open-suite)
- [urdu-poet-151](https://huggingface.co/spaces/qmmughal/urdu-poet-151)
- [roman-urdu-transliterator](https://huggingface.co/spaces/qmmughal/roman-urdu-transliterator)

Collection: [Urdu Open NLP Suite](https://huggingface.co/collections/qmmughal/urdu-open-nlp-suite-6b29fd1ddb19b86952673e0f)

Hub profile: [huggingface.co/qmmughal](https://huggingface.co/qmmughal)

## Quickstart

```bash
git clone https://github.com/qmmughal/urdu-open-nlp.git
cd urdu-open-nlp
python3 -m pip install -r requirements-dev.txt
ruff check .
python scripts/ci_smoke.py
```

Load a published dataset or the tokenizer from Hugging Face:

```python
from datasets import load_dataset
from transformers import AutoTokenizer

lexicon = load_dataset("qmmughal/urdu-open-lexicon", "lexicon", split="train")
tok = AutoTokenizer.from_pretrained("qmmughal/urdu-bpe-tokenizer")
print(lexicon[0]["word"], tok.tokenize("اردو زبان"))
```

Install the text cleaner and run the cheap unit tests:

```bash
pip install -e "./urdu-text-clean[dev]"
pytest -q urdu-text-clean/tests

pip install -r urdu-open-lexicon/requirements.txt pytest
pytest -q urdu-open-lexicon/tests
```

See each folder README for training, evaluation, and Hub upload commands. Those heavier jobs download models or Parquet files and are not run in CI.

## Licenses

Each folder keeps its own license file. There is no single root license that replaces those files.

- [`urdu-nlp-eval/LICENSE`](urdu-nlp-eval/LICENSE): MIT License for the evaluation harness.
- [`urdu-open-lexicon/LICENSE`](urdu-open-lexicon/LICENSE): CC BY-SA 4.0 for the lexicon data; processing scripts under `scripts/` and `tests/` are additionally MIT.
- [`urdu-open-literature/LICENSE`](urdu-open-literature/LICENSE): CC BY-SA 4.0 for the literature corpus (works tagged Public Domain in `license_tag` remain in the public domain); pipeline code is additionally MIT.
- [`urdu-wikipedia-2026-rag-sum/LICENSE`](urdu-wikipedia-2026-rag-sum/LICENSE): CC BY-SA 4.0 for the Wikipedia dataset; pipeline code is additionally MIT.
- [`urdu-author-attribution/LICENSE`](urdu-author-attribution/LICENSE): CC BY-SA 4.0 for the model weights; training and inference scripts are additionally MIT.
- [`urdu-etymology-classifier/LICENSE`](urdu-etymology-classifier/LICENSE): CC BY-SA 4.0 (derived from the lexicon); code additionally MIT.
- [`urdu-bpe-tokenizer/LICENSE`](urdu-bpe-tokenizer/LICENSE): CC BY-SA 4.0; tokenizer training and upload scripts additionally MIT.
- [`urdu-open-suite/LICENSE`](urdu-open-suite/LICENSE): CC BY-SA 4.0, matching the Hugging Face Space card (`license: cc-by-sa-4.0`).
- [`urdu-text-clean/LICENSE`](urdu-text-clean/LICENSE): MIT License for the pip-installable text cleaner.

Read the `LICENSE` file inside a folder before reusing that folder's code, data, or weights.

## Citation

If you use this suite, please cite Qaiser Mehmood / 92 Logics. Machine-readable metadata is in [`CITATION.cff`](CITATION.cff).

```bibtex
@software{mehmood_urdu_open_nlp_2026,
  author       = {Qaiser Mehmood},
  title        = {Urdu Open NLP Suite},
  year         = {2026},
  organization = {92 Logics},
  url          = {https://github.com/qmmughal/urdu-open-nlp}
}
```

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md). Please keep pull requests focused and leave folder license terms unchanged.
