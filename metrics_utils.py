"""Standardized evaluation metrics for Urdu NLP benchmarks (CER, WER, PER, MRR@k, Recall@k)."""

from __future__ import annotations

from typing import Sequence


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def char_error_rate(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Corpus-level Character Error Rate (total char edits / total ref chars)."""
    total_edits = 0
    total_chars = 0
    for p, r in zip(preds, refs):
        total_edits += levenshtein(p, r)
        total_chars += max(1, len(r))
    return total_edits / max(1, total_chars)


def exact_match(preds: Sequence[str], refs: Sequence[str]) -> float:
    if not refs:
        return 0.0
    return sum(1 for p, r in zip(preds, refs) if p.strip() == r.strip()) / len(refs)


def mrr_at_k(ranked_lists: Sequence[Sequence[int]], gold_ids: Sequence[int], k: int = 10) -> float:
    total = 0.0
    for ranked, gold in zip(ranked_lists, gold_ids):
        for rank, item in enumerate(ranked[:k], start=1):
            if item == gold:
                total += 1.0 / rank
                break
    return total / max(1, len(gold_ids))


def recall_at_k(ranked_lists: Sequence[Sequence[int]], gold_ids: Sequence[int], k: int = 10) -> float:
    hits = sum(1 for ranked, gold in zip(ranked_lists, gold_ids) if gold in ranked[:k])
    return hits / max(1, len(gold_ids))
