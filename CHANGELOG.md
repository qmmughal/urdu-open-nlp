# Changelog

All notable changes to the Urdu Open NLP Suite monorepo are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-12-26

Draft notes for the first tagged monorepo release. The repository owner will create the `v1.0.0` tag and GitHub Release.

### Added

- Monorepo hub for the Urdu NLP projects, with each folder keeping its original history, README, and license file.
- Pip-installable `urdu-text-clean` package for Unicode normalization, digit conversion, sentence splitting, and tokenization.
- Root README with CI, license, Python, and Hugging Face badges, a project table, quickstart, and citation.
- `CITATION.cff` naming Qaiser Mehmood / 92 Logics.
- MkDocs Material documentation that republishes each project README.
- GitHub Actions CI for ruff, cheap CPU unit tests, JSON/tokenizer smoke checks, and a strict docs build.
- GitHub Actions workflow that deploys the docs site to the `gh-pages` branch.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, issue templates, pull request template, `.editorconfig`, and a root `.gitignore`.
- `urdu-open-suite/LICENSE` matching the Space card (`cc-by-sa-4.0`).
- Draft v1.0.0 release notes under `docs/releases/v1.0.0.md`.

### Notes

- Dataset Parquet files and most model weights remain on Hugging Face rather than in Git.
- Each folder keeps its own license terms. The evaluation harness and `urdu-text-clean` are MIT; most datasets, models, the tokenizer, and the suite Space are CC BY-SA 4.0.
