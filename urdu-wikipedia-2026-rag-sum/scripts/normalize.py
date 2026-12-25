"""Fast Urdu Unicode normalization and MediaWiki stripping for Urdu Wikipedia 2026."""

from __future__ import annotations

import hashlib
import re
import unicodedata

URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
BIDI_CONTROL_RE = re.compile(r"[\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
HSPACE_RE = re.compile(r"[ \t\u00A0]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

URDU_CHAR_MAP = str.maketrans(
    {
        "\u0643": "\u06A9",  # Arabic Kaf ك -> Urdu ک
        "\u064A": "\u06CC",  # Arabic Yeh ي -> Urdu ی
        "\u0649": "\u06CC",  # Alef Maksura ى -> Urdu ی
        "\u0647": "\u06C1",  # Arabic Heh ه -> Urdu ہ
        "\u0640": "",  # Remove Tatweel ـ
    }
)

# Precompiled linear-time MediaWiki stripping regexes (no nested quantifiers)
COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.S)
REF_FULL_RE = re.compile(r"<ref\b[^>]*>.*?</ref>", flags=re.I | re.S)
REF_SELF_RE = re.compile(r"<ref\b[^>]*/\s*>", flags=re.I)
GALLERY_RE = re.compile(r"<(?:gallery|math|timeline|score|syntaxhighlight|source|nowiki|table)\b[^>]*>.*?</(?:gallery|math|timeline|score|syntaxhighlight|source|nowiki|table)>", flags=re.I | re.S)
WIKITABLE_RE = re.compile(r"\{\|[^|]*?(?:\|(?!\})[^|]*?)*\|\}")
INNER_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
FILE_LINK_RE = re.compile(r"\[\[(?:File|Image|تصویر|ملف|فائل|Media):[^\[\]]*\]\]", flags=re.I)
CATEGORY_RE = re.compile(r"\[\[(?:زمرہ|Category):([^|\]]+)(?:\|[^\]]*)?\]\]", flags=re.I)
INTERWIKI_RE = re.compile(r"\[\[[a-z]{2,3}(?:-[a-z]+)*:[^\[\]]+\]\]")
EXT_LINK_LABELED_RE = re.compile(r"\[https?://\S+\s+([^\]]+)\]")
EXT_LINK_BARE_RE = re.compile(r"\[https?://\S+\]")
WIKILINK_PIPE_RE = re.compile(r"\[\[[^|\[\]]+\|([^\[\]]+)\]\]")
WIKILINK_PLAIN_RE = re.compile(r"\[\[([^\[\]]+)\]\]")
HTML_TAG_RE = re.compile(r"<[^>]+>")
MAGIC_WORD_RE = re.compile(r"__[A-Z_]+__")
BOLD_ITALIC_RE = re.compile(r"'{2,5}")
STRAY_BRACKETS_RE = re.compile(r"(\{\{|\}\}|\[\[|\]\])")
EMPTY_PARENS_RE = re.compile(r"\(\s*[،,;:\-–—]?\s*\)")


def normalize_urdu_line(text: str | None) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = BIDI_CONTROL_RE.sub("", s)
    s = s.translate(URDU_CHAR_MAP)
    s = HSPACE_RE.sub(" ", s).strip()
    return s


def normalize_urdu_multiline(text: str | None) -> str:
    if not text:
        return ""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned = [normalize_urdu_line(ln) for ln in lines]
    joined = "\n".join(cleaned)
    return MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def urdu_char_ratio(text: str) -> float:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    urdu_chars = sum(1 for c in non_ws if "\u0600" <= c <= "\u06FF")
    return urdu_chars / len(non_ws)


def clean_wikitext_fast(wikitext: str) -> str:
    """Fast, linear-time MediaWiki-to-plain-text cleaner suitable for 744K+ Wikipedia articles."""
    s = COMMENT_RE.sub("", wikitext)
    s = REF_FULL_RE.sub("", s)
    s = REF_SELF_RE.sub("", s)
    if "<gallery" in s or "<math" in s or "<table" in s or "<nowiki" in s:
        s = GALLERY_RE.sub("", s)
    if "{|" in s:
        # Strip wikitable lines fast without catastrophic backtracking
        out_lines = []
        depth = 0
        for ln in s.splitlines():
            ls = ln.lstrip()
            if ls.startswith("{|"):
                depth += 1
            elif ls.startswith("|}"):
                depth = max(0, depth - 1)
            elif depth == 0:
                out_lines.append(ln)
        s = "\n".join(out_lines)
    s = CATEGORY_RE.sub("", s)
    s = INTERWIKI_RE.sub("", s)
    s = MAGIC_WORD_RE.sub("", s)

    # Iteratively strip nested {{...}} templates (up to 4 levels deep)
    for _ in range(4):
        ns = INNER_TEMPLATE_RE.sub("", s)
        if ns == s:
            break
        s = ns

    # Strip File/Image links (2 passes handles 1 level of nested caption link)
    for _ in range(2):
        ns = FILE_LINK_RE.sub("", s)
        if ns == s:
            break
        s = ns

    s = EXT_LINK_LABELED_RE.sub(r"\1", s)
    s = EXT_LINK_BARE_RE.sub("", s)
    s = WIKILINK_PIPE_RE.sub(r"\1", s)
    s = WIKILINK_PLAIN_RE.sub(r"\1", s)
    s = HTML_TAG_RE.sub(" ", s)
    s = BOLD_ITALIC_RE.sub("", s)
    s = STRAY_BRACKETS_RE.sub("", s)
    s = EMPTY_PARENS_RE.sub("", s)
    # Remove leftover wikitable rows or lone list markers
    s = re.sub(r"^\s*[\|\!\-\}\{#\*:]+\s*$", "", s, flags=re.M)
    s = re.sub(r"^\s*[\*#:;]+\s*", "", s, flags=re.M)
    return normalize_urdu_multiline(s)


def assign_split(key: str, *, train_pct: int = 80, val_pct: int = 10) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < train_pct:
        return "train"
    if bucket < train_pct + val_pct:
        return "validation"
    return "test"
