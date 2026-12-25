"""Download the latest CC BY-SA 4.0 Urdu Wikipedia XML dump reproducibly."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
URL = "https://dumps.wikimedia.org/urwiki/latest/urwiki-latest-pages-articles.xml.bz2"
DEST = RAW_DIR / "urwiki-latest-pages-articles.xml.bz2"


def download(force: bool = False) -> str:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and not force:
        print(f"[skip] {DEST} exists ({DEST.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"[download] {URL} -> {DEST}")
        req = urllib.request.Request(URL, headers={"User-Agent": "urdu-wikipedia-2026-rag-sum/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, DEST.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
    h = hashlib.sha256()
    with DEST.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    print(f"sha256: {digest}")
    return digest


if __name__ == "__main__":
    download()
