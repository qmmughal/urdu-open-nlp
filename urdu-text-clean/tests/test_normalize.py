"""Normalization tests with real Urdu examples."""

from urdutextclean import (
    has_diacritics,
    normalize,
    normalize_punctuation,
    strip_diacritics,
)


def test_arabic_yeh_kaf_heh_map_to_urdu():
    raw = "يه كتاب وه ملك"
    assert normalize(raw) == "یہ کتاب وہ ملک"


def test_alef_maksura_and_teh_marbuta():
    assert "ی" in normalize("على")
    assert normalize("على") == "علی"
    assert normalize("زكاة") == "زکاۃ"


def test_presentation_forms_and_lam_alef_ligature():
    # ARABIC LETTER KAF isolated form, then Urdu mapping.
    assert normalize("\ufed9تاب") == "کتاب"
    assert normalize("ﻻہور") == "لاہور"


def test_hamza_forms_are_composed():
    assert normalize("ا\u0654ردو") == "أردو"
    assert normalize("ا\u0655سلام") == "إسلام"
    assert normalize("ی\u0654") == "ئ"
    assert normalize("ہ\u0654") == "ۂ"
    assert normalize("ے\u0654") == "ۓ"
    assert normalize("و\u0654") == "ؤ"
    # Persian heh-with-yeh-above folds to Urdu heh goal with hamza.
    assert normalize("\u06c0") == "ۂ"
    assert normalize("\u0674") == "ء"


def test_keeps_distinct_urdu_letters():
    text = "آؤ بھائی، گئے تھے؟ ٹھیک ہے۔"
    assert normalize(text) == text


def test_tatweel_removed():
    assert normalize("ممـتاز") == "ممتاز"
    assert "ـ" not in normalize("کـتـاب")


def test_zero_width_cleanup_keeps_meaningful_zwnj():
    # BOM, ZWSP, bidi marks, and ZWJ are dropped.
    dirty = "\ufeffعلم\u200b ہے\u200f"
    assert normalize(dirty) == "علم ہے"
    # ZWNJ between letters stays (compound / non-joining).
    kept = normalize("می\u200cخواہم")
    assert "\u200c" in kept
    assert kept == "می\u200cخواہم"
    # ZWNJ next to space or punctuation is not meaningful.
    assert "\u200c" not in normalize("علم \u200cہے")
    assert "\u200c" not in normalize("\u200cعلم")


def test_whitespace_and_nbsp():
    assert normalize("  آج\u00a0موسم   اچھا  ہے  ") == "آج موسم اچھا ہے"
    assert normalize("پہلی سطر\n\n\n\nدوسری سطر") == "پہلی سطر\n\nدوسری سطر"


def test_punctuation_normalization():
    assert normalize("آپ کیسے ہیں?") == "آپ کیسے ہیں؟"
    assert normalize("سلام, دنیا.") == "سلام، دنیا۔"
    assert normalize("ٹھیک ہے .") == "ٹھیک ہے۔"
    # Decimal points stay ASCII dots.
    assert "." in normalize("قیمت 3.14 روپے ہے.")
    assert normalize("قیمت 3.14 روپے ہے.") == "قیمت 3.14 روپے ہے۔"
    # English commas stay when there is no Urdu neighbour.
    assert normalize_punctuation("Hello, world") == "Hello, world"


def test_diacritics_optional_and_alef_madda_kept():
    marked = "عِلْمٌ"
    assert has_diacritics(marked)
    assert strip_diacritics(marked) == "علم"
    assert normalize(marked) == marked
    assert normalize(marked, strip_aerab=True) == "علم"
    # آ is a letter, not aerab.
    assert normalize("آم", strip_aerab=True) == "آم"
    assert not has_diacritics("آم")


def test_empty_and_none():
    assert normalize(None) == ""
    assert normalize("") == ""
    assert strip_diacritics(None) == ""
