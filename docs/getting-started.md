# Getting started

## Clone the monorepo

```bash
git clone https://github.com/qmmughal/urdu-open-nlp.git
cd urdu-open-nlp
```

Python 3.10 or newer is required. Each project folder keeps its own `requirements.txt` where third-party packages are needed.

## Load published datasets

```python
from datasets import load_dataset

lexicon = load_dataset("qmmughal/urdu-open-lexicon", "lexicon", split="train")
literature = load_dataset("qmmughal/urdu-open-literature", "all", split="train")
wiki = load_dataset("qmmughal/urdu-wikipedia-2026-rag-sum", "articles", split="train")
```

## Use the tokenizer

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("qmmughal/urdu-bpe-tokenizer")
text = "خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے"
ids = tok.encode(text, add_special_tokens=False)
print(len(text.split()), "words ->", len(ids), "tokens")
```

## Install the text cleaner

```bash
pip install -e "./urdu-text-clean[dev]"
python -c "from urdutextclean import normalize; print(normalize('يه كتاب ہے?'))"
```

## Run local unit tests

The dataset folders and `urdu-text-clean` ship CPU unit tests that do not download Hub snapshots:

```bash
pip install -e "./urdu-text-clean[dev]"
pytest -q urdu-text-clean/tests

pip install -r urdu-open-lexicon/requirements.txt pytest
pytest -q urdu-open-lexicon/tests

pip install -r urdu-open-literature/requirements.txt pytest
pytest -q urdu-open-literature/tests

pip install -r urdu-wikipedia-2026-rag-sum/requirements.txt pytest
pytest -q urdu-wikipedia-2026-rag-sum/tests
```

## Lint

```bash
pip install -r requirements-dev.txt
ruff check .
```

## Heavy jobs that stay off CI

Training scripts, Hub upload scripts, full evaluation runs, and Space apps download models or large Parquet files. Run those locally from the folder README when you need to reproduce a release. CI only lints, runs the cheap unit tests, byte-compiles Python sources, checks published JSON artifacts, and builds this documentation.
