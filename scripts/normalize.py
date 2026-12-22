"""Urdu Unicode normalization, diacritic utilities, and wikitext cleaning."""

from __future__ import annotations

import hashlib
import re
import unicodedata

# Urdu/Arabic harakat (Aerab / short vowel & gemination diacritics)
# Note: U+0622 (Alef with Madda 'آ') is a distinct NFC letter in Urdu and is NOT stripped.
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
BIDI_CONTROL_RE = re.compile(r"[\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
WHITESPACE_RE = re.compile(r"\s+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.S)

# Standard Arabic-to-Urdu letter canonicalization table
# Preserves ZWNJ (\u200C), Bari Yeh (ے), Heh Goal (ہ), Doachashmee Heh (ھ),
# Noon Ghunna (ں), Teh Marbuta Goal (ۃ), and Alef Madda (آ).
URDU_CHAR_MAP = str.maketrans(
    {
        "\u0643": "\u06A9",  # Arabic Kaf ك -> Urdu Keheh ک
        "\u064A": "\u06CC",  # Arabic Yeh ي -> Urdu Yeh ی
        "\u0649": "\u06CC",  # Alef Maksura ى -> Urdu Yeh ی
        "\u06C0": "\u06C1\u0654",  # Heh with Yeh above -> decomposed safely if needed; wait: keep NFC ۂ
        "\u06BE": "\u06BE",  # Keep Doachashmee Heh ھ
        "\u0640": "",  # Remove Tatweel / Kashida ـ
    }
)
# Revert \u06C0 mapping so NFC ۂ stays intact
del URDU_CHAR_MAP[ord("\u06C0")]


def normalize_urdu(text: str | None, *, normalize_arabic_heh: bool = False) -> str:
    """Apply canonical NFC Unicode normalization for Urdu text.

    - Converts Arabic Kaf (ك) -> ک and Arabic Yeh (ي/ى) -> ی
    - Strips Tatweel (ـ) and invisible BiDi/BOM control characters
    - Preserves ZWNJ (\u200C), diacritics (Aerab), and all native Urdu characters
    - Collapses redundant whitespace
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = BIDI_CONTROL_RE.sub("", s)
    s = s.translate(URDU_CHAR_MAP)
    if normalize_arabic_heh:
        # In noisy legacy Urdu dumps, Arabic Heh ه (\u0647) is often used instead of Urdu Heh ہ (\u06C1)
        s = s.replace("\u0647", "\u06C1")
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def strip_diacritics(text: str | None) -> str:
    """Remove Urdu/Arabic Aerab (harakat) while preserving NFC base letters like آ."""
    if not text:
        return ""
    s = normalize_urdu(text)
    s = DIACRITICS_RE.sub("", s)
    return WHITESPACE_RE.sub(" ", s).strip()


def has_diacritics(text: str | None) -> bool:
    """Return True if text contains at least one Urdu/Arabic diacritic (Aerab)."""
    return bool(text and DIACRITICS_RE.search(text))


def has_urdu_script(text: str | None) -> bool:
    """Return True if text contains at least one Perso-Arabic/Urdu script character."""
    return bool(text and URDU_SCRIPT_RE.search(text))


def has_devanagari(text: str | None) -> bool:
    """Return True if text contains Devanagari script characters."""
    return bool(text and DEVANAGARI_RE.search(text))


def clean_plain_text(text: str | None) -> str:
    """Clean general English/Latin/multilingual text fields."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = BIDI_CONTROL_RE.sub("", s)
    s = HTML_COMMENT_RE.sub(" ", s)
    s = HTML_TAG_RE.sub(" ", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def assign_split(group_key: str, *, train_pct: int = 80, val_pct: int = 10) -> str:
    """Deterministically assign 'train', 'validation', or 'test' by SHA-256 of group_key.

    Grouping by normalized word/lemma guarantees zero lexical leakage across splits.
    """
    digest = hashlib.sha256(group_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < train_pct:
        return "train"
    if bucket < train_pct + val_pct:
        return "validation"
    return "test"


# Map Wiktionary language codes to human-readable names and macro origin families
LANG_CODE_INFO: dict[str, tuple[str, str]] = {
    "ar": ("Arabic", "Arabic"),
    "fa-cls": ("Classical Persian", "Persian"),
    "fa": ("Persian", "Persian"),
    "pal": ("Middle Persian", "Persian"),
    "peo": ("Old Persian", "Persian"),
    "ira-pro": ("Proto-Iranian", "Persian"),
    "sa": ("Sanskrit", "Indo-Aryan"),
    "sa-cls": ("Classical Sanskrit", "Indo-Aryan"),
    "sa-ved": ("Vedic Sanskrit", "Indo-Aryan"),
    "pra": ("Prakrit", "Indo-Aryan"),
    "pra-pro": ("Proto-Prakrit", "Indo-Aryan"),
    "pra-sau": ("Sauraseni Prakrit", "Indo-Aryan"),
    "pra-mah": ("Maharastri Prakrit", "Indo-Aryan"),
    "pra-mag": ("Magadhi Prakrit", "Indo-Aryan"),
    "hi-mid": ("Middle Hindi", "Indo-Aryan"),
    "inc-ohi": ("Old Hindi", "Indo-Aryan"),
    "inc-ash": ("Ashokan Prakrit", "Indo-Aryan"),
    "inc-apa": ("Apabhramsa", "Indo-Aryan"),
    "inc-asa": ("Ashokan Prakrit", "Indo-Aryan"),
    "inc-nwe": ("Northwestern Indo-Aryan", "Indo-Aryan"),
    "inc-pro": ("Proto-Indo-Aryan", "Indo-Aryan"),
    "inc-hnd": ("Hindustani", "Indo-Aryan"),
    "hi": ("Hindi", "Indo-Aryan"),
    "pa": ("Punjabi", "Indo-Aryan"),
    "skr": ("Saraiki", "Indo-Aryan"),
    "sd": ("Sindhi", "Indo-Aryan"),
    "ks": ("Kashmiri", "Indo-Aryan"),
    "scl": ("Shina", "Indo-Aryan"),
    "gu": ("Gujarati", "Indo-Aryan"),
    "mr": ("Marathi", "Indo-Aryan"),
    "bn": ("Bengali", "Indo-Aryan"),
    "pi": ("Pali", "Indo-Aryan"),
    "iir-pro": ("Proto-Indo-Iranian", "Indo-Iranian"),
    "ine-pro": ("Proto-Indo-European", "Indo-European"),
    "en": ("English", "European"),
    "pt": ("Portuguese", "European"),
    "fr": ("French", "European"),
    "es": ("Spanish", "European"),
    "it": ("Italian", "European"),
    "de": ("German", "European"),
    "nl": ("Dutch", "European"),
    "la": ("Latin", "European"),
    "grc": ("Ancient Greek", "European"),
    "el": ("Greek", "European"),
    "ru": ("Russian", "European"),
    "cy": ("Welsh", "European"),
    "tr": ("Turkish", "Turkic"),
    "trk": ("Turkic", "Turkic"),
    "ota": ("Ottoman Turkish", "Turkic"),
    "chg": ("Chagatai", "Turkic"),
    "trk-pro": ("Proto-Turkic", "Turkic"),
    "ps": ("Pashto", "Iranian"),
    "bal": ("Balochi", "Iranian"),
    "ku": ("Kurdish", "Iranian"),
    "bft": ("Balti", "Sino-Tibetan"),
    "mn": ("Mongolian", "Other"),
    "zh": ("Chinese", "Other"),
    "ja": ("Japanese", "Other"),
    "ms": ("Malay", "Other"),
    "ta": ("Tamil", "Dravidian"),
    "te": ("Telugu", "Dravidian"),
    "ml": ("Malayalam", "Dravidian"),
    "kn": ("Kannada", "Dravidian"),
    "dra-pro": ("Proto-Dravidian", "Dravidian"),
    "he": ("Hebrew", "Semitic"),
    "arc": ("Aramaic", "Semitic"),
    "syc": ("Classical Syriac", "Semitic"),
}


def map_lang_code(code: str) -> tuple[str, str]:
    """Return (language_name, macro_family) for a Wiktionary language code."""
    c = (code or "").strip().lower()
    if c in LANG_CODE_INFO:
        return LANG_CODE_INFO[c]
    return (c, "Other")
