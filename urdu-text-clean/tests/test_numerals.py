"""Numeral conversion tests."""

from urdutextclean import normalize, to_ascii_digits, to_urdu_digits


def test_urdu_digits_to_ascii():
    assert to_ascii_digits("قیمت ۱۲۳ روپے") == "قیمت 123 روپے"


def test_arabic_indic_digits_to_ascii():
    assert to_ascii_digits("سال ٢٠٢٦") == "سال 2026"


def test_ascii_and_arabic_indic_to_urdu():
    assert to_urdu_digits("کلاس 10") == "کلاس ۱۰"
    assert to_urdu_digits("نمبر ٤٢") == "نمبر ۴۲"


def test_round_trip():
    original = "فون 0300 اور کوڈ ۴۲"
    ascii_form = to_ascii_digits(original)
    assert ascii_form == "فون 0300 اور کوڈ 42"
    assert to_urdu_digits(ascii_form) == "فون ۰۳۰۰ اور کوڈ ۴۲"


def test_normalize_digits_flag():
    text = "باب ۱۲، صفحہ 34"
    assert normalize(text, digits="ascii") == "باب 12، صفحہ 34"
    assert normalize(text, digits="urdu") == "باب ۱۲، صفحہ ۳۴"
    assert normalize(text) == "باب ۱۲، صفحہ 34"


def test_empty_numerals():
    assert to_ascii_digits(None) == ""
    assert to_urdu_digits("") == ""
