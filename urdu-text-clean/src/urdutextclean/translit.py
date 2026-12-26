"""Optional Roman Urdu → Urdu script via qmmughal/roman-urdu-transliterator.

The published model is a custom PyTorch character transformer (``model.pt`` plus
``ru_common.py``), not a Transformers checkpoint. Local loading therefore needs
the Hub repo files and PyTorch. This module calls the public Space instead:

    https://qmmughal-roman-urdu-transliterator.hf.space
    Gradio API name: /convert

Install the extra with ``pip install urdu-text-clean[translit]``.
"""

from __future__ import annotations

import html
import re
from typing import Any

SPACE_URL = "https://qmmughal-roman-urdu-transliterator.hf.space"
API_NAME = "/convert"
_LINE_RE = re.compile(r"<div class=['\"]ur-line['\"]>(.*?)</div>", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_PLACEHOLDER = "یہاں اردو نتیجہ آئے گا"

_client: Any = None


def _require_gradio_client():
    try:
        from gradio_client import Client
    except ImportError as exc:
        raise ImportError(
            "Roman Urdu transliteration needs the optional extra: "
            'pip install "urdu-text-clean[translit]" '
            '(or pip install "git+https://github.com/qmmughal/urdu-open-nlp'
            '#subdirectory=urdu-text-clean&egg=urdu-text-clean[translit]").'
        ) from exc
    return Client


def _get_client():
    global _client
    if _client is None:
        Client = _require_gradio_client()
        _client = Client(SPACE_URL)
    return _client


def extract_urdu_from_space_html(payload: str | None) -> str:
    """Turn the Space HTML payload into plain Urdu lines."""
    if not payload:
        return ""
    lines = _LINE_RE.findall(payload)
    if lines:
        cleaned = [html.unescape(_TAG_RE.sub("", line)).strip() for line in lines]
        text = "\n".join(cleaned).strip()
    else:
        text = html.unescape(_TAG_RE.sub("", payload)).strip()
    if text == _PLACEHOLDER:
        return ""
    return text


def roman_to_urdu(
    text: str | None,
    *,
    beam: int = 4,
    client: Any = None,
) -> str:
    """Convert Roman Urdu to Urdu script using the public transliterator Space.

    ``client`` may be a Gradio ``Client`` (or a test double with ``predict``).
    Core cleaning does not import this module's optional dependency until called.
    """
    if not text or not str(text).strip():
        return ""
    if not 1 <= int(beam) <= 8:
        raise ValueError("beam must be between 1 and 8")
    api = client if client is not None else _get_client()
    result = api.predict(text=str(text), beam=int(beam), api_name=API_NAME)
    if isinstance(result, (tuple, list)):
        payload = result[0] if result else ""
    else:
        payload = result
    return extract_urdu_from_space_html(str(payload) if payload is not None else "")
