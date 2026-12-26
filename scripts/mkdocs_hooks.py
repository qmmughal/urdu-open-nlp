"""MkDocs hook: inline project READMEs and keep relative links usable."""

from __future__ import annotations

import re
from pathlib import Path

FRONT_MATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n", re.S)
INCLUDE_RE = re.compile(r"^<!--\s*include:\s*(.+?)\s*-->\s*$", re.M)
LINK_RE = re.compile(r"(!?\[[^\]]*\]\()([^)]+)(\))")

REPO_ROOT = Path(__file__).resolve().parents[1]
BLOB_BASE = "https://github.com/qmmughal/urdu-open-nlp/blob/main/"
RAW_BASE = "https://github.com/qmmughal/urdu-open-nlp/raw/main/"


def _rewrite_target(prefix: str, target: str, source: Path) -> str:
    if target.startswith(("http://", "https://", "mailto:", "#")):
        return target
    resolved = (source.parent / target).resolve()
    try:
        relative = resolved.relative_to(REPO_ROOT)
    except ValueError:
        return target
    posix = relative.as_posix()
    if prefix.startswith("!"):
        return f"{RAW_BASE}{posix}"
    return f"{BLOB_BASE}{posix}"


def _rewrite_links(markdown: str, source: Path) -> str:
    def replace(match: re.Match[str]) -> str:
        prefix, target, suffix = match.group(1), match.group(2), match.group(3)
        return f"{prefix}{_rewrite_target(prefix, target, source)}{suffix}"

    return LINK_RE.sub(replace, markdown)


def on_page_markdown(markdown: str, **_kwargs) -> str:
    def include(match: re.Match[str]) -> str:
        relative = match.group(1).strip()
        path = (REPO_ROOT / relative).resolve()
        text = path.read_text(encoding="utf-8")
        text = FRONT_MATTER_RE.sub("", text, count=1)
        return _rewrite_links(text, path)

    return INCLUDE_RE.sub(include, markdown)
