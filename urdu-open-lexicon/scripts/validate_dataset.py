"""Validate generated Parquet datasets for schema integrity, leakage, and quality."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import has_diacritics, has_urdu_script, strip_diacritics

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

WIKITEXT_ARTIFACT_RE = re.compile(r"(\{\{|\}\}|\[\[|\]\]|<table|<font|</font)", flags=re.I)

SPLIT_GROUP_KEYS = {
    "diacritization": "undiacritized",
    "transliteration": "urdu",
    "g2p": "word",
    "inflections": "lemma",
}


def validate_all() -> None:
    stats_path = ROOT_DIR / "stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"{stats_path} not found. Run scripts/build_dataset.py first.")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))

    errors: list[str] = []
    print("=== Validating all 8 Parquet configs via Hugging Face `datasets` ===")

    for cfg_name, cfg_info in stats["configs"].items():
        cfg_dir = PROCESSED_DIR / cfg_name
        data_files = {
            sp: str(cfg_dir / f"{sp}-00000-of-00001.parquet")
            for sp in cfg_info["splits"]
        }
        ds_dict = load_dataset("parquet", data_files=data_files)

        # 1. Verify row counts match stats.json
        for sp, sp_meta in cfg_info["splits"].items():
            actual = len(ds_dict[sp])
            expected = sp_meta["rows"]
            if actual != expected:
                errors.append(f"{cfg_name}/{sp}: row count mismatch ({actual} != {expected})")

        # 2. Verify zero split leakage on multi-split configs
        if cfg_name in SPLIT_GROUP_KEYS:
            key_col = SPLIT_GROUP_KEYS[cfg_name]
            split_sets = {sp: set(ds_dict[sp][key_col]) for sp in ds_dict}
            for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
                overlap = split_sets[a] & split_sets[b]
                if overlap:
                    errors.append(
                        f"{cfg_name}: leakage between {a} and {b} on '{key_col}': {len(overlap)} keys"
                    )

        # 3. Config-specific invariants
        if cfg_name == "diacritization":
            for sp in ds_dict:
                for row in ds_dict[sp]:
                    if not has_diacritics(row["diacritized"]):
                        errors.append(f"diacritization/{sp}: missing diacritics in {row['diacritized']!r}")
                        break
                    if strip_diacritics(row["diacritized"]) != row["undiacritized"]:
                        errors.append(
                            f"diacritization/{sp}: mismatch {row['undiacritized']!r} vs {row['diacritized']!r}"
                        )
                        break

        if cfg_name == "g2p":
            for sp in ds_dict:
                for row in ds_dict[sp]:
                    if not row["ipa"] or not has_urdu_script(row["word"]):
                        errors.append(f"g2p/{sp}: bad row {row}")
                        break

        if cfg_name in ("en_ur_dictionary", "ur_ur_dictionary"):
            artifact_hits = 0
            for row in ds_dict["train"]:
                for d in row["urdu_definitions"]:
                    if WIKITEXT_ARTIFACT_RE.search(d):
                        artifact_hits += 1
            if artifact_hits > 0:
                errors.append(f"{cfg_name}: found {artifact_hits} wikitext/HTML artifacts in definitions")

        # Print sample row
        sample = ds_dict["train"][0]
        print(f"  [OK] {cfg_name:18s} splits={list(ds_dict.keys())} sample_keys={list(sample.keys())}")
        print(f"       sample[0]: {str(sample)[:180]}")

    if errors:
        print("\nVALIDATION FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("\nALL VALIDATION CHECKS PASSED WITH 0 ERRORS!")


if __name__ == "__main__":
    validate_all()
