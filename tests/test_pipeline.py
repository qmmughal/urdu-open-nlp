"""Unit tests for fast Urdu Wikipedia MediaWiki cleaning and section splitting."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_dataset import split_sections
from normalize import assign_split, clean_wikitext_fast, urdu_char_ratio


def test_clean_wikitext_fast_strips_nested_templates_refs_and_links():
    raw = (
        "{{Infobox country|name={{lang|ur|پاکستان}}}}\n"
        "'''پاکستان''' [[جنوبی ایشیا]] کا ایک [[ملک]] ہے<ref>حوالہ</ref>۔ "
        "[[File:Flag.svg|thumb|پرچم]] [[زمرہ:پاکستان]]"
    )
    cleaned = clean_wikitext_fast(raw)
    assert "پاکستان جنوبی ایشیا کا ایک ملک ہے" in cleaned
    assert "{{" not in cleaned and "[[" not in cleaned and "<ref" not in cleaned
    assert urdu_char_ratio(cleaned) > 0.85


def test_split_sections_extracts_lead_and_filters_boilerplate():
    wt = (
        "یہ ابتدائی پیراگراف ہے۔\n\n"
        "== تاریخ ==\nیہ تاریخ کا باب ہے۔\n\n"
        "== حوالہ جات ==\n{{حوالہ جات}}\n"
    )
    lead, sections = split_sections(wt)
    assert "ابتدائی پیراگراف" in lead
    assert len(sections) == 1
    assert sections[0][0] == "تاریخ"


def test_assign_split_deterministic():
    assert assign_split("12345") == assign_split("12345")
