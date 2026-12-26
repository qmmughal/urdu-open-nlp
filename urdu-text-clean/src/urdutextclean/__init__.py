"""Urdu text cleaning: normalization, digits, sentences, tokens, optional transliteration."""

from urdutextclean.normalize import (
    has_diacritics,
    normalize,
    normalize_punctuation,
    strip_diacritics,
)
from urdutextclean.numerals import to_ascii_digits, to_urdu_digits
from urdutextclean.segment import split_sentences, tokenize

__all__ = [
    "has_diacritics",
    "normalize",
    "normalize_punctuation",
    "roman_to_urdu",
    "split_sentences",
    "strip_diacritics",
    "to_ascii_digits",
    "to_urdu_digits",
    "tokenize",
]

__version__ = "0.1.0"


def roman_to_urdu(text: str | None, *, beam: int = 4, client=None) -> str:
    """Lazy wrapper so importing the core package never pulls gradio_client."""
    from urdutextclean.translit import roman_to_urdu as _roman_to_urdu

    return _roman_to_urdu(text, beam=beam, client=client)
