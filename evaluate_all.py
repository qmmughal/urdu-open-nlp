"""Reproducible Urdu NLP Evaluation Harness & Baseline Leaderboard Runner.

Evaluates reproducible baselines across all 3 `qmmughal` Urdu open datasets:
  1. Diacritization (qmmughal/urdu-open-lexicon :: diacritization/test)
  2. Transliteration (qmmughal/urdu-open-lexicon :: transliteration/test)
  3. G2P / IPA (qmmughal/urdu-open-lexicon :: g2p/test)
  4. RAG Retrieval (qmmughal/urdu-wikipedia-2026-rag-sum :: retrieval_passages/test)
  5. Classical Author Attribution (qmmughal/urdu-open-literature :: author_attribution/test)
  6. Etymology Classification (qmmughal/urdu-open-lexicon :: etymology)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_utils import char_error_rate, exact_match, mrr_at_k, recall_at_k

ROOT_DIR = Path(__file__).resolve().parent

LEX_DIR = Path("/home/antigravity/urdu-open-lexicon/data/processed")
WIKI_DIR = Path("/home/antigravity/urdu-wikipedia-2026-rag-sum/data/processed")
AUTHOR_METRICS = Path("/home/antigravity/urdu-author-attribution/metrics.json")
ETYM_METRICS = Path("/home/antigravity/urdu-etymology-classifier/metrics.json")

# Simple orthographic Urdu -> Roman & Urdu -> IPA baseline rule maps
UR_TO_ROMAN = {
    "آ": "ā", "ا": "a", "ب": "b", "پ": "p", "ت": "t", "ٹ": "ṭ", "ث": "s",
    "ج": "j", "چ": "c", "ح": "h", "خ": "x", "د": "d", "ڈ": "ḍ", "ذ": "z",
    "ر": "r", "ڑ": "ṛ", "ز": "z", "ژ": "ž", "س": "s", "ش": "ś", "ص": "s",
    "ض": "z", "ط": "t", "ظ": "z", "ع": "a", "غ": "ġ", "ف": "f", "ق": "q",
    "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "̃", "و": "o",
    "ہ": "h", "ھ": "h", "ء": "", "ی": "ī", "ے": "e", " ": " ",
}
UR_TO_IPA = {
    "آ": "ɑː", "ا": "ə", "ب": "b", "پ": "p", "ت": "t̪", "ٹ": "ʈ", "ث": "s",
    "ج": "d͡ʒ", "چ": "t͡ʃ", "ح": "h", "خ": "x", "د": "d̪", "ڈ": "ɖ", "ذ": "z",
    "ر": "ɾ", "ڑ": "ɽ", "ز": "z", "ژ": "ʒ", "س": "s", "ش": "ʃ", "ص": "s",
    "ض": "z", "ط": "t̪", "ظ": "z", "ع": "ə", "غ": "ɣ", "ف": "f", "ق": "q",
    "ک": "k", "گ": "ɡ", "ل": "l", "م": "m", "ن": "n", "ں": "̃", "و": "oː",
    "ہ": "ɦ", "ھ": "ʰ", "ی": "iː", "ے": "eː", " ": " ",
}


def rule_map(text: str, table: dict[str, str]) -> str:
    return "".join(table.get(ch, "") for ch in text).strip()


def eval_diacritization() -> dict:
    rows = pq.read_table(LEX_DIR / "diacritization" / "test-00000-of-00001.parquet").to_pylist()
    refs = [r["diacritized"] for r in rows]
    identity_preds = [r["undiacritized"] for r in rows]
    return {
        "dataset": "qmmughal/urdu-open-lexicon",
        "config": "diacritization",
        "split": "test",
        "num_samples": len(rows),
        "baseline": "No-Diacritic Identity Baseline (lower bound)",
        "cer": round(char_error_rate(identity_preds, refs), 4),
        "exact_match": round(exact_match(identity_preds, refs), 4),
    }


def eval_transliteration() -> dict:
    rows = pq.read_table(LEX_DIR / "transliteration" / "test-00000-of-00001.parquet").to_pylist()
    refs = [r["roman_urdu"].lower() for r in rows]
    preds = [rule_map(r["urdu"], UR_TO_ROMAN).lower() for r in rows]
    return {
        "dataset": "qmmughal/urdu-open-lexicon",
        "config": "transliteration",
        "split": "test",
        "num_samples": len(rows),
        "baseline": "Rule-based Orthographic Urdu->Roman Mapper",
        "cer": round(char_error_rate(preds, refs), 4),
        "exact_match": round(exact_match(preds, refs), 4),
    }


def eval_g2p() -> dict:
    rows = pq.read_table(LEX_DIR / "g2p" / "test-00000-of-00001.parquet").to_pylist()
    refs = [r["ipa"].strip("/[] ") for r in rows]
    preds = [rule_map(r["word"], UR_TO_IPA) for r in rows]
    return {
        "dataset": "qmmughal/urdu-open-lexicon",
        "config": "g2p",
        "split": "test",
        "num_samples": len(rows),
        "baseline": "Rule-based Orthographic Urdu->IPA Mapper",
        "per_char_level": round(char_error_rate(preds, refs), 4),
        "exact_match": round(exact_match(preds, refs), 4),
    }


def eval_wiki_retrieval(num_queries: int = 1000) -> dict:
    rows = pq.read_table(WIKI_DIR / "retrieval_passages" / "test-00000-of-00001.parquet").to_pylist()
    passages = [r["passage"] for r in rows]
    queries = [r["query"] for r in rows[:num_queries]]

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, max_features=80_000, dtype=np.float32)
    P_mat = vec.fit_transform(passages)
    Q_mat = vec.transform(queries)

    # Compute cosine similarity in batches (TF-IDF rows are L2-normalized)
    ranked_lists: list[list[int]] = []
    batch_sz = 100
    for start in range(0, len(queries), batch_sz):
        scores = (Q_mat[start : start + batch_sz] @ P_mat.T).toarray()
        top_idx = np.argpartition(-scores, kth=10, axis=1)[:, :10]
        for row_i in range(scores.shape[0]):
            cands = top_idx[row_i]
            order = cands[np.argsort(-scores[row_i, cands])]
            ranked_lists.append(order.tolist())

    gold = list(range(len(queries)))
    return {
        "dataset": "qmmughal/urdu-wikipedia-2026-rag-sum",
        "config": "retrieval_passages",
        "split": "test",
        "corpus_size": len(passages),
        "num_queries": len(queries),
        "baseline": "TF-IDF (char_wb 2-4) Lexical Retrieval",
        "mrr@10": round(mrr_at_k(ranked_lists, gold, k=10), 4),
        "recall@1": round(recall_at_k(ranked_lists, gold, k=1), 4),
        "recall@5": round(recall_at_k(ranked_lists, gold, k=5), 4),
        "recall@10": round(recall_at_k(ranked_lists, gold, k=10), 4),
    }


def main() -> None:
    t0 = time.time()
    print("Running Urdu NLP Evaluation Harness across all benchmarks ...", flush=True)
    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "diacritization": eval_diacritization(),
        "transliteration": eval_transliteration(),
        "g2p": eval_g2p(),
        "wikipedia_2026_retrieval": eval_wiki_retrieval(num_queries=1000),
    }
    if AUTHOR_METRICS.exists():
        am = json.loads(AUTHOR_METRICS.read_text("utf-8"))
        results["classical_author_attribution"] = {
            "dataset": "qmmughal/urdu-open-literature",
            "config": "author_attribution",
            "split": "test",
            "num_classes": am["num_classes"],
            "num_samples": am["test_samples"],
            "baseline": "qmmughal/urdu-author-attribution (TF-IDF + LinearSVC)",
            **{k: round(v, 4) for k, v in am["test_metrics"].items()},
        }
    if ETYM_METRICS.exists():
        em = json.loads(ETYM_METRICS.read_text("utf-8"))
        results["urdu_etymology"] = {
            "dataset": "qmmughal/urdu-open-lexicon",
            "config": "etymology",
            "split": "test (deterministic 80/10/10)",
            "num_classes": len(em["labels"]),
            "num_samples": em["test_samples"],
            "baseline": "qmmughal/urdu-etymology-classifier (char_wb TF-IDF + LinearSVC)",
            **{k: round(v, 4) for k, v in em["test_metrics"].items()},
        }
    results["elapsed_seconds"] = round(time.time() - t0, 2)
    (ROOT_DIR / "leaderboard.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
