"""Urdu Unicode normalization and multiline prose/poetry cleaning utilities."""

from __future__ import annotations

import hashlib
import re
import unicodedata

URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
BIDI_CONTROL_RE = re.compile(r"[\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
HSPACE_RE = re.compile(r"[ \t\u00A0]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
REPEATED_DIACRIT_RE = re.compile(r"[\u064B-\u065F\u0670]{3,}")

URDU_CHAR_MAP = str.maketrans(
    {
        "\u0643": "\u06A9",  # Arabic Kaf ك -> Urdu ک
        "\u064A": "\u06CC",  # Arabic Yeh ي -> Urdu ی
        "\u0649": "\u06CC",  # Alef Maksura ى -> Urdu ی
        "\u0640": "",  # Remove Tatweel ـ
    }
)


def normalize_urdu_line(text: str | None, *, normalize_arabic_heh: bool = True) -> str:
    """Normalize a single line of Urdu text while preserving ZWNJ and native Urdu letters."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = BIDI_CONTROL_RE.sub("", s)
    s = s.translate(URDU_CHAR_MAP)
    if normalize_arabic_heh:
        s = s.replace("\u0647", "\u06C1")
    s = REPEATED_DIACRIT_RE.sub("", s)
    s = HSPACE_RE.sub(" ", s).strip()
    return s


def normalize_urdu_multiline(text: str | None, *, normalize_arabic_heh: bool = True) -> str:
    """Normalize Urdu prose or poetry while preserving poetic line breaks and paragraph breaks."""
    if not text:
        return ""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned_lines = [normalize_urdu_line(ln, normalize_arabic_heh=normalize_arabic_heh) for ln in lines]
    joined = "\n".join(cleaned_lines)
    joined = MULTI_NEWLINE_RE.sub("\n\n", joined).strip()
    return joined


def urdu_char_ratio(text: str) -> float:
    """Return fraction of non-whitespace characters that are Perso-Arabic/Urdu script."""
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    urdu_chars = sum(1 for c in non_ws if URDU_SCRIPT_RE.match(c))
    return urdu_chars / len(non_ws)


def has_urdu_script(text: str | None) -> bool:
    return bool(text and URDU_SCRIPT_RE.search(text))


def text_sha256(text: str) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def assign_split(key: str, *, train_pct: int = 80, val_pct: int = 10) -> str:
    """Deterministic SHA-256 split assignment (80/10/10)."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < train_pct:
        return "train"
    if bucket < train_pct + val_pct:
        return "validation"
    return "test"
