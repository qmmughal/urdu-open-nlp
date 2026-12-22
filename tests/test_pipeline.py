"""Unit tests for Urdu Open Literature normalization, header extraction, and body cleaning."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_dataset import canonicalize_author, clean_wiki_body, extract_wikisource_header
from normalize import assign_split, normalize_urdu_multiline, urdu_char_ratio


def test_normalize_multiline_preserves_poetry_line_breaks():
    poem = "دلِ ناداں تجھے ہوا كيا ہے\nآخر اِس درد کی دوا كيا ہے\n\n\n\nہم ہیں مشتاق اور وہ بيزار"
    cleaned = normalize_urdu_multiline(poem)
    assert cleaned == "دلِ ناداں تجھے ہوا کیا ہے\nآخر اِس درد کی دوا کیا ہے\n\nہم ہیں مشتاق اور وہ بیزار"


def test_canonicalize_author_merges_aliases():
    assert canonicalize_author("مرزا اسد اللہ خان غالب") == "مرزا غالب"
    assert canonicalize_author("علامہ محمد اقبال") == "محمد اقبال"
    assert canonicalize_author("[[میر تقی میر]]") == "میر تقی میر"


def test_extract_wikisource_header_and_pd_license():
    wt = "{{header|title=[[دیوان غالب]]|author=مرزا اسد اللہ خان غالب|section=غزل 1}}\n<poem>نقش فریادی ہے</poem>\n{{PD-old}}"
    meta = extract_wikisource_header(wt)
    assert meta["author"] == "مرزا غالب"
    assert meta["work_title"] == "دیوان غالب"
    assert meta["section"] == "غزل 1"
    assert "PD-old" in meta["license_tag"]


def test_clean_wiki_body_strips_templates_tags_and_categories():
    wt = "{{header|title=ٹیسٹ}}<div dir='rtl'><poem>ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے<br/>بہت نکلے مرے ارمان لیکن پھر بھی کم نکلے</poem></div>[[زمرہ:غالب]]{{PD-old}}"
    cleaned = clean_wiki_body(wt)
    assert "ہزاروں خواہشیں ایسی" in cleaned
    assert "بہت نکلے مرے ارمان" in cleaned
    assert "{{" not in cleaned and "[[" not in cleaned and "<poem" not in cleaned
    assert urdu_char_ratio(cleaned) > 0.9


def test_assign_split_deterministic():
    assert assign_split("a::123") == assign_split("a::123")
