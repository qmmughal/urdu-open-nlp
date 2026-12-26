"""Urdu Unicode normalization, diacritic stripping, and punctuation cleanup."""

from __future__ import annotations

import re
import unicodedata

from urdutextclean.numerals import to_ascii_digits, to_urdu_digits

# Aerab / harakat. Hamza marks U+0654 and U+0655 are kept so composed letters
# such as أ إ ؤ ئ ۂ ۓ stay intact after NFC.
_DIACRITICS_RE = re.compile(
    r"[\u064B-\u0653\u0656-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]"
)

_URDU_LETTER_RANGES = (
    (0x0620, 0x064A),
    (0x066E, 0x066F),
    (0x0671, 0x06D3),
    (0x06D5, 0x06D5),
    (0x06EE, 0x06EF),
    (0x06FA, 0x06FC),
    (0x06FF, 0x06FF),
    (0x0750, 0x077F),
    (0x08A0, 0x08C9),
)

# Arabic / Persian look-alikes and compatibility letters → Urdu.
_LETTER_MAP = str.maketrans(
    {
        "\u0643": "\u06A9",  # ك ARABIC KAF → ک
        "\u06AA": "\u06A9",  # ڪ SWASH KAF → ک
        "\u064A": "\u06CC",  # ي ARABIC YEH → ی
        "\u0649": "\u06CC",  # ى ALEF MAKSURA → ی
        "\u0647": "\u06C1",  # ه ARABIC HEH → ہ
        "\u0629": "\u06C3",  # ة TEH MARBUTA → ۃ
        "\u06C0": "\u06C2",  # ۀ HEH WITH YEH ABOVE → ۂ
        "\u0674": "\u0621",  # ٴ HIGH HAMZA → ء
        "\u0671": "\u0627",  # ٱ ALEF WASLA → ا
        "\u0640": None,  # ـ TATWEEL / KASHIDA
    }
)

_ZWNJ = "\u200c"
_DROP_INVISIBLE = dict.fromkeys(
    map(
        ord,
        (
            "\u00ad"  # soft hyphen
            "\u200b"  # ZWSP
            "\u200d"  # ZWJ
            "\u200e"  # LRM
            "\u200f"  # RLM
            "\u202a\u202b\u202c\u202d\u202e"  # bidi embeddings
            "\u2060"  # word joiner
            "\u2066\u2067\u2068\u2069"  # bidi isolates
            "\ufeff"  # BOM / ZWNBSP
        ),
    )
)

_SPACE_CHARS = dict.fromkeys(
    map(
        ord,
        (
            "\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007"
            "\u2008\u2009\u200a\u202f\u205f\u3000"
        ),
    ),
    " ",
)

_HSPACE_RE = re.compile(r"[^\S\n]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([،۔؟؛!,:;.?])")
_SPACE_AFTER_URDU_PUNCT_RE = re.compile(r"([،۔؟؛])(?=[^\s\d،۔؟؛])")
_REPEAT_URDU_STOP_RE = re.compile(r"[۔]{2,}")
_REPEAT_URDU_COMMA_RE = re.compile(r"[،]{2,}")
_REPEAT_URDU_Q_RE = re.compile(r"[؟]{2,}")

_DIGIT = r"0-9\u0660-\u0669\u06F0-\u06F9"


def _is_urdu_letter(ch: str) -> bool:
    o = ord(ch)
    for start, end in _URDU_LETTER_RANGES:
        if start <= o <= end:
            return unicodedata.category(ch).startswith("L")
    return False


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch) in {"Mn", "Mc", "Me"}


def _compose_hamza(text: str) -> str:
    """Fold leftover hamza sequences that NFC does not compose for Urdu yeh."""
    text = text.replace("\u06CC\u0654", "\u0626")  # ی + hamza → ئ
    text = text.replace("\u064A\u0654", "\u0626")  # ي + hamza → ئ
    text = text.replace("\u06D2\u0654", "\u06D3")  # ے + hamza → ۓ
    text = text.replace("\u06C1\u0654", "\u06C2")  # ہ + hamza → ۂ
    text = text.replace("\u06C1\u0655", "\u06C1")  # stray hamza below on heh goal
    return unicodedata.normalize("NFC", text)


def _cleanup_zwnj(text: str) -> str:
    """Keep ZWNJ only between two Urdu/Arabic letters; drop it elsewhere."""
    if _ZWNJ not in text:
        return text
    chars = list(text)
    n = len(chars)
    keep = [True] * n

    def neighbor_letter(index: int, step: int) -> bool:
        i = index + step
        while 0 <= i < n:
            ch = chars[i]
            if ch == _ZWNJ:
                i += step
                continue
            if _is_mark(ch):
                i += step
                continue
            return _is_urdu_letter(ch)
        return False

    i = 0
    while i < n:
        if chars[i] != _ZWNJ:
            i += 1
            continue
        j = i
        while j < n and chars[j] == _ZWNJ:
            j += 1
        meaningful = neighbor_letter(i, -1) and neighbor_letter(j - 1, 1)
        for k in range(i, j):
            keep[k] = False
        if meaningful:
            keep[i] = True
        i = j
    return "".join(ch for ch, flag in zip(chars, keep) if flag)


def _fold_presentation_forms(text: str) -> str:
    """NFKC only Arabic presentation-form blocks, then NFC the rest."""
    out = []
    for ch in text:
        o = ord(ch)
        if 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:
            out.append(unicodedata.normalize("NFKC", ch))
        else:
            out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_SPACE_CHARS)
    lines = [_HSPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def _looks_urdu_context(text: str, index: int) -> bool:
    """True if a nearby non-space character is an Urdu/Arabic letter."""
    for step in (-1, 1):
        i = index + step
        while 0 <= i < len(text) and text[i].isspace():
            i += step
        if 0 <= i < len(text) and _is_urdu_letter(text[i]):
            return True
    return False


def _is_decimal_dot(text: str, index: int) -> bool:
    if index <= 0 or index >= len(text) - 1:
        return False
    left, right = text[index - 1], text[index + 1]
    return bool(re.match(rf"[{_DIGIT}]", left) and re.match(rf"[{_DIGIT}]", right))


def normalize_punctuation(text: str | None) -> str:
    """Map ASCII sentence punctuation to Urdu marks in Urdu context.

    Converts ``?`` → ``؟``, ``,`` → ``،``, ``;`` → ``؛``, and sentence-ending
    ``.`` → ``۔``. Decimal points such as ``3.14`` are left unchanged.
    """
    if not text:
        return ""
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch == "?":
            chars[i] = "؟"
        elif ch == "," and _looks_urdu_context(text, i):
            chars[i] = "،"
        elif ch == ";" and _looks_urdu_context(text, i):
            chars[i] = "؛"
        elif ch == "." and not _is_decimal_dot(text, i) and _looks_urdu_context(text, i):
            chars[i] = "۔"
    text = "".join(chars)
    text = text.replace("...", "…")
    text = _REPEAT_URDU_STOP_RE.sub("۔", text)
    text = _REPEAT_URDU_COMMA_RE.sub("،", text)
    text = _REPEAT_URDU_Q_RE.sub("؟", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _SPACE_AFTER_URDU_PUNCT_RE.sub(r"\1 ", text)
    return text


def strip_diacritics(text: str | None) -> str:
    """Remove Urdu/Arabic aerab (zabar, zer, pesh, shadda, sukun, tanween).

    Combining hamza marks are kept. Precomposed letters such as آ أ ۂ stay.
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = _DIACRITICS_RE.sub("", s)
    return unicodedata.normalize("NFC", s)


def has_diacritics(text: str | None) -> bool:
    """Return True if *text* contains at least one aerab mark."""
    return bool(text and _DIACRITICS_RE.search(text))


def normalize(
    text: str | None,
    *,
    strip_aerab: bool = False,
    digits: str | None = None,
    punctuation: bool = True,
) -> str:
    """Normalize Urdu text to canonical Unicode and punctuation.

    Steps:
    - Fold Arabic presentation forms and apply NFC
    - Map Arabic yeh/kaf/heh and related letters to Urdu code points
    - Compose hamza sequences (یٔ → ئ, ۂ → ۂ, أ → أ)
    - Drop tatweel, BOM, bidi marks, and stray zero-width characters
    - Keep ZWNJ when it sits between two letters
    - Normalize whitespace and, by default, Urdu punctuation

    ``digits`` may be ``None`` (leave as typed), ``\"ascii\"``, or ``\"urdu\"``.
    ``strip_aerab=True`` removes diacritics after letter normalization.
    """
    if not text:
        return ""
    if digits not in (None, "ascii", "urdu"):
        raise ValueError('digits must be None, "ascii", or "urdu"')

    s = _fold_presentation_forms(text)
    s = s.translate(_DROP_INVISIBLE)
    s = s.translate(_LETTER_MAP)
    s = _compose_hamza(s)
    s = s.translate(_LETTER_MAP)
    s = _cleanup_zwnj(s)
    if strip_aerab:
        s = strip_diacritics(s)
    s = _normalize_whitespace(s)
    if punctuation:
        s = normalize_punctuation(s)
        s = _normalize_whitespace(s)
    if digits == "ascii":
        s = to_ascii_digits(s)
    elif digits == "urdu":
        s = to_urdu_digits(s)
    return s
