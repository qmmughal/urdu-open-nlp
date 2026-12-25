"""Unit tests for Urdu normalization, diacritics, splitting, and wikitext cleaning."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_dataset import clean_wikitext_line
from normalize import (
    assign_split,
    has_diacritics,
    has_urdu_script,
    map_lang_code,
    normalize_urdu,
    strip_diacritics,
)


def test_normalize_urdu_canonicalizes_arabic_letters():
    # Arabic kaf ك and Arabic yeh ي -> Urdu ک and ی
    assert normalize_urdu("كتاب عربي") == "کتاب عربی"
    # Alef maksura ى -> ی
    assert normalize_urdu("ٹٹى") == "ٹٹی"


def test_normalize_urdu_preserves_zwnj_and_alef_madda():
    text = "آسمان اور می‌خواہم"
    norm = normalize_urdu(text)
    assert "آ" in norm
    assert "\u200C" in norm


def test_strip_diacritics_preserves_alef_madda_and_removes_aerab():
    assert has_diacritics("کِتاب")
    assert strip_diacritics("کِتاب") == "کتاب"
    assert strip_diacritics("کْیا") == "کیا"
    assert strip_diacritics("کِیا") == "کیا"
    # Alef madda آ must NOT be turned into bare ا
    assert strip_diacritics("آسْمان") == "آسمان"


def test_assign_split_is_deterministic_and_balanced():
    words = [f"لفظ_{i}" for i in range(2000)]
    splits = [assign_split(w) for w in words]
    assert assign_split("کتاب") == assign_split("کتاب")
    train_ratio = splits.count("train") / len(splits)
    val_ratio = splits.count("validation") / len(splits)
    test_ratio = splits.count("test") / len(splits)
    assert 0.76 <= train_ratio <= 0.84
    assert 0.07 <= val_ratio <= 0.13
    assert 0.07 <= test_ratio <= 0.13


def test_clean_wikitext_line_removes_markup_and_repeated_diacritics():
    raw = "# {{لب|en|متعدی}} [[کپڑے اتارنا]]۔ [[زمرہ:اردو]] ْْْْْْ"
    cleaned = clean_wikitext_line(raw)
    assert cleaned == "کپڑے اتارنا۔"
    assert has_urdu_script(cleaned)


def test_map_lang_code():
    assert map_lang_code("ar") == ("Arabic", "Arabic")
    assert map_lang_code("fa-cls") == ("Classical Persian", "Persian")
    assert map_lang_code("sa") == ("Sanskrit", "Indo-Aryan")
    assert map_lang_code("en") == ("English", "European")
