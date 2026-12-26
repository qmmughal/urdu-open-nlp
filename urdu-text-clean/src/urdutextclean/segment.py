"""Simple Urdu sentence splitter and tokenizer."""

from __future__ import annotations

import re

_SENTENCE_END_RE = re.compile(
    r"""
    (?<=[۔؟!])          # Urdu full stop / question, ASCII ? !
    |
    (?<=\.)(?!\d)       # ASCII period that is not a decimal point
    |
    \n+
    """,
    re.VERBOSE,
)

_TOKEN_RE = re.compile(
    r"""
    [0-9\u0660-\u0669\u06F0-\u06F9]+
        (?:[./:\-][0-9\u0660-\u0669\u06F0-\u06F9]+)*   # numbers, dates, times
    | [A-Za-z]+(?:'[A-Za-z]+)?                          # Latin words
    | [\u0620-\u064A\u064B-\u065F\u066E-\u066F\u0670-\u06D3\u06D5\u06D6-\u06ED\u06EE-\u06EF\u06FA-\u06FF\u0750-\u077F\u08A0-\u08C9\u200C]+
    | \S                                                # remaining punctuation
    """,
    re.VERBOSE,
)


def split_sentences(text: str | None) -> list[str]:
    """Split Urdu text into sentences.

    Breaks on ``۔``, ``؟``, ``?``, ``!``, a non-decimal ``.``, and newlines.
    Empty pieces are dropped. The terminator stays with the sentence.
    """
    if not text:
        return []
    parts = _SENTENCE_END_RE.split(text)
    sentences = []
    for part in parts:
        piece = part.strip()
        if piece:
            sentences.append(piece)
    return sentences


def tokenize(text: str | None) -> list[str]:
    """Tokenize Urdu text into words, numbers, Latin tokens, and punctuation.

    ZWNJ is kept inside a word. Diacritics stay attached to their letters.
    """
    if not text:
        return []
    return _TOKEN_RE.findall(text)
