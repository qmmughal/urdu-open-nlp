"""Download raw CC BY-SA 4.0 / Public Domain Urdu Wikimedia literature dumps."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

SOURCES = {
    "urwikisource-latest-pages-articles.xml.bz2": (
        "https://dumps.wikimedia.org/urwikisource/latest/urwikisource-latest-pages-articles.xml.bz2"
    ),
    "urwikiquote-latest-pages-articles.xml.bz2": (
        "https://dumps.wikimedia.org/urwikiquote/latest/urwikiquote-latest-pages-articles.xml.bz2"
    ),
    "urwikibooks-latest-pages-articles.xml.bz2": (
        "https://dumps.wikimedia.org/urwikibooks/latest/urwikibooks-latest-pages-articles.xml.bz2"
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_all(force: bool = False) -> dict[str, str]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for filename, url in SOURCES.items():
        dest = RAW_DIR / filename
        if dest.exists() and not force:
            print(f"[skip] {dest} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
        else:
            print(f"[download] {url} -> {dest}")
            req = urllib.request.Request(url, headers={"User-Agent": "urdu-open-literature/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
        hashes[filename] = sha256_file(dest)
        print(f"  sha256: {hashes[filename]}")
    return hashes


if __name__ == "__main__":
    download_all()
