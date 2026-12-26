# Contributing

Thank you for helping improve the Urdu Open NLP Suite maintained by Qaiser Mehmood / 92 Logics.

## Ways to contribute

- Report bugs and unclear documentation with a GitHub issue.
- Propose fixes for pipelines, tests, evaluation scripts, or docs.
- Share reproducible evaluation results that use the published Hugging Face datasets and models.

Please do not open pull requests that replace published dataset rows, model weights, or tokenizer files in Git. Those artifacts belong on Hugging Face.

## Development setup

```bash
git clone https://github.com/qmmughal/urdu-open-nlp.git
cd urdu-open-nlp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

Python 3.10 or newer is required.

## Checks before a pull request

```bash
ruff check .
python -m compileall -q .
python scripts/ci_smoke.py

pip install -r urdu-open-lexicon/requirements.txt pytest
pytest -q urdu-open-lexicon/tests

pip install -r urdu-open-literature/requirements.txt pytest
pytest -q urdu-open-literature/tests

pip install -r urdu-wikipedia-2026-rag-sum/requirements.txt pytest
pytest -q urdu-wikipedia-2026-rag-sum/tests

pip install -e "./urdu-text-clean[dev]"
pytest -q urdu-text-clean/tests

pip install mkdocs-material
mkdocs build --strict
```

CI runs the same cheap CPU checks. Training, Hub uploads, full evaluation, and Space apps download large files and stay out of CI.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep changes focused. Do not change license terms in existing folders.
3. Update docs when user-facing behavior changes.
4. Fill in the pull request template.

## Licenses

Each folder keeps its own `LICENSE` file. By contributing to a folder, you agree that your contribution is licensed under that folder's terms.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md). Report unacceptable behavior through a GitHub issue.
