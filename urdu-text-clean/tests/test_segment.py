"""Sentence splitter and tokenizer tests."""

from urdutextclean import split_sentences, tokenize


def test_split_urdu_sentences():
    text = "آج موسم اچھا ہے۔ آپ کیسے ہیں؟ میں ٹھیک ہوں۔"
    assert split_sentences(text) == [
        "آج موسم اچھا ہے۔",
        "آپ کیسے ہیں؟",
        "میں ٹھیک ہوں۔",
    ]


def test_split_does_not_break_decimals():
    text = "درجہ حرارت 36.6 ہے۔ اگلا جملہ۔"
    parts = split_sentences(text)
    assert parts[0] == "درجہ حرارت 36.6 ہے۔"
    assert parts[1] == "اگلا جملہ۔"


def test_split_newlines_and_empty():
    assert split_sentences("پہلی سطر\nدوسری سطر") == ["پہلی سطر", "دوسری سطر"]
    assert split_sentences("") == []
    assert split_sentences(None) == []


def test_tokenize_urdu_sentence():
    tokens = tokenize("سلام، دنیا!")
    assert tokens == ["سلام", "،", "دنیا", "!"]


def test_tokenize_keeps_zwnj_and_diacritics():
    tokens = tokenize("می\u200cخواہم عِلم")
    assert tokens[0] == "می\u200cخواہم"
    assert tokens[1] == "عِلم"


def test_tokenize_numbers_and_latin():
    tokens = tokenize("قیمت 3.14 ہے اور ISBN 123-456")
    assert "3.14" in tokens
    assert "ISBN" in tokens
    assert "123-456" in tokens


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize(None) == []
