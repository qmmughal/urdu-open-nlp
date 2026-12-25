"""Validate the Urdu Open Literature Parquet configs for cleanliness, leakage, and HF loading."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from datasets import load_dataset

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

WIKITEXT_ARTIFACT_RE = re.compile(r"(\{\{|\}\}|\[\[|\]\]|<poem|<div|<table|<font|__NOTOC__)", flags=re.I)


def validate_all() -> None:
    stats = json.loads((ROOT_DIR / "stats.json").read_text(encoding="utf-8"))
    errors: list[str] = []

    print("=== Validating all 6 Parquet configs via Hugging Face `datasets` ===")
    for cfg_name, cfg_info in stats["configs"].items():
        cfg_dir = PROCESSED_DIR / cfg_name
        data_files = {
            sp: str(cfg_dir / f"{sp}-00000-of-00001.parquet")
            for sp in cfg_info["splits"]
        }
        ds_dict = load_dataset("parquet", data_files=data_files)

        for sp, sp_meta in cfg_info["splits"].items():
            if len(ds_dict[sp]) != sp_meta["rows"]:
                errors.append(f"{cfg_name}/{sp}: row count mismatch")

        # Check zero text overlap across author_attribution splits
        if cfg_name == "author_attribution":
            split_texts = {sp: set(ds_dict[sp]["text"]) for sp in ds_dict}
            for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
                ov = split_texts[a] & split_texts[b]
                if ov:
                    errors.append(f"author_attribution: {len(ov)} overlapping texts between {a} and {b}")

        # Check for wikitext/HTML artifacts
        text_col = "quote" if cfg_name == "quotes" else "text"
        artifact_hits = 0
        for sp in ds_dict:
            for row in ds_dict[sp]:
                t = row[text_col]
                if not t or WIKITEXT_ARTIFACT_RE.search(t):
                    artifact_hits += 1
        if artifact_hits > 0:
            errors.append(f"{cfg_name}: found {artifact_hits} rows with wikitext/HTML artifacts")

        sample = ds_dict["train"][0]
        preview = str(sample[text_col])[:110].replace("\n", " / ")
        print(f"  [OK] {cfg_name:18s} splits={list(ds_dict.keys())} sample={preview!r}")

    if errors:
        print("\nVALIDATION FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("\nALL VALIDATION CHECKS PASSED WITH 0 ERRORS!")


if __name__ == "__main__":
    validate_all()
