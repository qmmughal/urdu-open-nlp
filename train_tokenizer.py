"""Train and benchmark a dedicated 48K Urdu Byte-Level BPE tokenizer on 61.8M Urdu words.

Training corpus:
  - qmmughal/urdu-wikipedia-2026-rag-sum (177,483 clean articles, 55.36M words)
  - qmmughal/urdu-open-literature        (12,929 classical works, 6.48M words)

Outputs a Hugging Face `PreTrainedTokenizerFast` compatible with `AutoTokenizer.from_pretrained`.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

ROOT_DIR = Path(__file__).resolve().parent
WIKI_ARTICLES = Path("/home/antigravity/urdu-wikipedia-2026-rag-sum/data/processed/articles/train-00000-of-00001.parquet")
LIT_ALL = Path("/home/antigravity/urdu-open-literature/data/processed/all/train-00000-of-00001.parquet")
WIKI_TEST = Path("/home/antigravity/urdu-wikipedia-2026-rag-sum/data/processed/summarization/test-00000-of-00001.parquet")
LIT_TEST = Path("/home/antigravity/urdu-open-literature/data/processed/author_attribution/test-00000-of-00001.parquet")

VOCAB_SIZE = 48_000
SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]


def corpus_iterator(batch_size: int = 2000):
    """Stream clean Urdu text in batches from both local Parquet corpora."""
    for path in (WIKI_ARTICLES, LIT_ALL):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
            yield [t for t in batch.column("text").to_pylist() if t]


def measure_fertility(tok, texts: list[str]) -> dict[str, float]:
    total_words = 0
    total_chars = 0
    total_tokens = 0
    for txt in texts:
        words = txt.split()
        if not words:
            continue
        ids = tok.encode(txt, add_special_tokens=False)
        total_words += len(words)
        total_chars += len(txt)
        total_tokens += len(ids)
    return {
        "tokens_per_word": round(total_tokens / max(1, total_words), 4),
        "chars_per_token": round(total_chars / max(1, total_tokens), 4),
        "total_tokens": total_tokens,
        "total_words": total_words,
    }


def main() -> None:
    t0 = time.time()
    print(f"Training {VOCAB_SIZE:,d}-vocab Byte-Level BPE Urdu tokenizer on 61.8M words ...", flush=True)

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFC()])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=3,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tokenizer.train_from_iterator(corpus_iterator(), trainer=trainer)
    train_secs = round(time.time() - t0, 2)
    print(f"Trained in {train_secs}s! Vocab size: {tokenizer.get_vocab_size():,d}", flush=True)

    # Wrap in Hugging Face PreTrainedTokenizerFast and save
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        unk_token="<|unk|>",
        pad_token="<|pad|>",
        clean_up_tokenization_spaces=False,
    )
    fast_tok.save_pretrained(str(ROOT_DIR))

    # Reload round-trip verification via AutoTokenizer
    reloaded = AutoTokenizer.from_pretrained(str(ROOT_DIR))
    sample_urdu = "خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے، خدا بندے سے خود پوچھے بتا تیری رضا کیا ہے"
    ids = reloaded.encode(sample_urdu, add_special_tokens=False)
    decoded = reloaded.decode(ids)
    assert decoded == sample_urdu, f"Round-trip mismatch: {decoded!r} != {sample_urdu!r}"
    print(f"Round-trip lossless check PASSED! ({len(sample_urdu.split())} words -> {len(ids)} tokens)", flush=True)

    # Benchmark token fertility on held-out Wikipedia 2026 + Classical Literature test splits
    wiki_texts = [t for t in pq.read_table(WIKI_TEST, columns=["lead_summary"]).column("lead_summary").to_pylist()[:1000] if t]
    lit_texts = [t for t in pq.read_table(LIT_TEST, columns=["text"]).column("text").to_pylist()[:500] if t]

    bench_results = {
        "qmmughal/urdu-bpe-tokenizer (48K)": {
            "vocab_size": reloaded.vocab_size,
            "wikipedia_2026_test": measure_fertility(reloaded, wiki_texts),
            "classical_literature_test": measure_fertility(reloaded, lit_texts),
        }
    }

    # Compare against standard public Hugging Face tokenizers
    for baseline_id in [
        "gpt2",
        "xlm-roberta-base",
        "google-bert/bert-base-multilingual-cased",
        "Qwen/Qwen2.5-7B",
    ]:
        try:
            btok = AutoTokenizer.from_pretrained(baseline_id)
            bench_results[baseline_id] = {
                "vocab_size": btok.vocab_size,
                "wikipedia_2026_test": measure_fertility(btok, wiki_texts),
                "classical_literature_test": measure_fertility(btok, lit_texts),
            }
            print(f"  Benchmarked {baseline_id}: wiki={bench_results[baseline_id]['wikipedia_2026_test']['tokens_per_word']} tok/word, lit={bench_results[baseline_id]['classical_literature_test']['tokens_per_word']} tok/word", flush=True)
        except Exception as e:
            print(f"  [skip baseline {baseline_id}]: {e}", flush=True)

    payload = {
        "vocab_size": reloaded.vocab_size,
        "training_seconds": train_secs,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_sentence": sample_urdu,
        "sample_tokens": reloaded.tokenize(sample_urdu),
        "sample_token_count": len(ids),
        "benchmark": bench_results,
    }
    (ROOT_DIR / "benchmark.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== Token Fertility Benchmark (lower tokens/word = better) ===")
    for name, res in bench_results.items():
        print(
            f"  {name:42s} | vocab={res['vocab_size']:7,d} | "
            f"Wiki={res['wikipedia_2026_test']['tokens_per_word']:.3f} tok/w ({res['wikipedia_2026_test']['chars_per_token']:.2f} ch/tok) | "
            f"Lit={res['classical_literature_test']['tokens_per_word']:.3f} tok/w"
        )


if __name__ == "__main__":
    main()
