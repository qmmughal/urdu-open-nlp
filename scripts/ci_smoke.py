"""Cheap CPU smoke checks that do not download models or datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_json_files() -> None:
    json_files = sorted(ROOT.rglob("*.json"))
    if not json_files:
        raise SystemExit("no JSON files found")
    for path in json_files:
        if any(part in {".git", "site", ".venv", "venv"} for part in path.parts):
            continue
        json.loads(path.read_text(encoding="utf-8"))
    print(f"parsed {len(json_files)} JSON files")


def check_tokenizer_vocab() -> None:
    path = ROOT / "urdu-bpe-tokenizer" / "tokenizer.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    vocab = payload["model"]["vocab"]
    if len(vocab) != 48_000:
        raise SystemExit(f"expected 48000 tokenizer pieces, found {len(vocab)}")
    print("tokenizer.json vocab size is 48000")


def check_metrics_utils() -> None:
    sys.path.insert(0, str(ROOT / "urdu-nlp-eval"))
    from metrics_utils import char_error_rate, exact_match, levenshtein, mrr_at_k, recall_at_k

    assert levenshtein("کتاب", "کتب") == 1
    assert exact_match(["abc"], ["abc"]) == 1.0
    assert exact_match(["abc"], ["abd"]) == 0.0
    assert char_error_rate(["ab"], ["abc"]) == 1 / 3
    ranked = [[2, 1, 3], [4, 5, 6]]
    gold = [1, 9]
    assert mrr_at_k(ranked, gold, k=10) == 0.25
    assert recall_at_k(ranked, gold, k=10) == 0.5
    print("metrics_utils smoke checks passed")


def check_leaderboard() -> None:
    path = ROOT / "urdu-nlp-eval" / "leaderboard.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "diacritization",
        "transliteration",
        "g2p",
        "wikipedia_2026_retrieval",
        "classical_author_attribution",
        "urdu_etymology",
    }
    missing = required - set(payload)
    if missing:
        raise SystemExit(f"leaderboard.json missing keys: {sorted(missing)}")
    print("leaderboard.json contains the six published tasks")


def main() -> None:
    check_json_files()
    check_tokenizer_vocab()
    check_metrics_utils()
    check_leaderboard()
    print("CI smoke checks passed")


if __name__ == "__main__":
    main()
