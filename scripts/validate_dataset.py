"""Validate Urdu Wikipedia 2026 Parquet configs for cleanliness, leakage, and HF datasets loading."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from datasets import load_dataset

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
ARTIFACT_RE = re.compile(r"(\{\{|\}\}|\[\[|\]\]|<ref|<table|__NOTOC__)", flags=re.I)


def validate_all() -> None:
    stats = json.loads((ROOT_DIR / "stats.json").read_text(encoding="utf-8"))
    errors: list[str] = []

    print("=== Validating Urdu Wikipedia 2026 Parquet configs ===")
    for cfg_name, cfg_info in stats["configs"].items():
        cfg_dir = PROCESSED_DIR / cfg_name
        data_files = {
            sp: str(cfg_dir / f"{sp}-00000-of-00001.parquet")
            for sp in cfg_info["splits"]
        }
        ds_dict = load_dataset("parquet", data_files=data_files)

        for sp, sp_meta in cfg_info["splits"].items():
            if len(ds_dict[sp]) != sp_meta["rows"]:
                errors.append(f"{cfg_name}/{sp}: row mismatch")

        if len(ds_dict) > 1:
            id_sets = {sp: set(ds_dict[sp]["page_id"]) for sp in ds_dict}
            for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
                ov = id_sets[a] & id_sets[b]
                if ov:
                    errors.append(f"{cfg_name}: {len(ov)} overlapping page_ids between {a} and {b}")

        text_col = "passage" if cfg_name == "retrieval_passages" else ("lead_summary" if cfg_name == "summarization" else "text")
        bad = 0
        for sp in ds_dict:
            for txt in ds_dict[sp][text_col]:
                if not txt or ARTIFACT_RE.search(txt):
                    bad += 1
        if bad > 0:
            errors.append(f"{cfg_name}: {bad} rows contain residual wikitext artifacts")

        sample = ds_dict["train"][0]
        print(f"  [OK] {cfg_name:20s} splits={ {k: len(v) for k, v in ds_dict.items()} }")
        print(f"       sample title={sample['title']!r} preview={str(sample[text_col])[:110]!r}")

    if errors:
        print("\nVALIDATION FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("\nALL VALIDATION CHECKS PASSED WITH 0 ERRORS!")


if __name__ == "__main__":
    validate_all()
