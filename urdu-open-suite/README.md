---
title: Urdu Open NLP Suite
emoji: 🌙
colorFrom: indigo
colorTo: green
sdk: static
pinned: false
license: cc-by-sa-4.0
short_description: Live explorer for Urdu Lexicon, Literature, Wiki RAG & Model
datasets:
- qmmughal/urdu-open-lexicon
- qmmughal/urdu-open-literature
- qmmughal/ahmed-raza-khan-urdu-corpus
- qmmughal/urdu-wikipedia-2026-rag-sum
models:
- qmmughal/urdu-author-attribution
- qmmughal/urdu-etymology-classifier
- qmmughal/urdu-bpe-tokenizer
---

# Urdu Open NLP Suite

Live browser explorer & in-browser AI playground for `qmmughal`'s open-source Urdu NLP suite on Hugging Face Hub (`sdk: static`, powered directly by client-side int8 ML inference and the Hugging Face Datasets Server API):
- **[`qmmughal/urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon)** — 190,548 lexical, Aerab diacritization, G2P (IPA), transliteration, inflection & dictionary rows
- **[`qmmughal/urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature)** — 6.52M words of classical Urdu poetry, prose, quotes & 151-author benchmark (including Imam Ahmed Raza Khan Barelvi)
- **[`qmmughal/ahmed-raza-khan-urdu-corpus`](https://huggingface.co/datasets/qmmughal/ahmed-raza-khan-urdu-corpus)** — 103 deduplicated *Hadaiq-e-Bakhshish* poems + 6,236 trilingual *Kanz-ul-Iman* verses + *Malfuzat* & encyclopedia references
- **[`qmmughal/urdu-wikipedia-2026-rag-sum`](https://huggingface.co/datasets/qmmughal/urdu-wikipedia-2026-rag-sum)** — 55.36M words of Dec 2026 Urdu Wikipedia RAG & summarization pairs
- **[`qmmughal/urdu-author-attribution`](https://huggingface.co/qmmughal/urdu-author-attribution)** — 151-class Classical Urdu Author Attribution classifier (87.68% Top-1 / 94.89% Top-5 test accuracy; Top-40 int8 JS model runs live in-browser)
- **[`qmmughal/urdu-etymology-classifier`](https://huggingface.co/qmmughal/urdu-etymology-classifier)** — 4-stratum Urdu Etymology & Loanword Origin classifier (71.83% test accuracy, 0.6886 Macro-F1; runs live in-browser)
- **[`qmmughal/urdu-bpe-tokenizer`](https://huggingface.co/qmmughal/urdu-bpe-tokenizer)** — 48K Byte-Level BPE Urdu tokenizer (1.221 tok/word — 2.56× fewer tokens than Qwen2.5)

A full Gradio version (`app.py`) is also included in this repository for local execution or Hugging Face PRO Spaces.
