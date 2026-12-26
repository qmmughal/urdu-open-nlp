"""Build the Urdu Open Literature & Humanities Corpus in Apache Parquet.

Sources (CC BY-SA 4.0 / Public Domain):
  1. Urdu Wikisource (urwikisource-latest-pages-articles.xml.bz2)
  2. Urdu Wikiquote  (urwikiquote-latest-pages-articles.xml.bz2)
  3. Urdu Wikibooks  (urwikibooks-latest-pages-articles.xml.bz2)

Outputs 6 strictly-typed Parquet configs under data/processed/:
  - all                 (unified deduplicated corpus across all 3 projects)
  - poetry              (classical Urdu poetry: ghazals, nazms, rubaiyat, etc.)
  - prose               (classical Urdu prose: stories, novels, essays, history)
  - quotes              (individual Urdu quotes, sayings & proverbs from Wikiquote)
  - books               (educational & literary chapters from Urdu Wikibooks)
  - author_attribution  (stratified train/val/test benchmark for classical Urdu author ID)
"""

from __future__ import annotations

import bz2
import collections
import json
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import mwparserfromhell
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import (
    assign_split,
    has_urdu_script,
    normalize_urdu_line,
    normalize_urdu_multiline,
    text_sha256,
    urdu_char_ratio,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
OUT_DIR = ROOT_DIR / "data" / "processed"

SKIP_TITLES = {
    "صفحۂ اول",
    "صفحہ اول",
    "مرکزی صفحہ",
    "Main Page",
    "فہرست",
    "تازہ تبدیلیاں",
}

CATEGORY_RE = re.compile(r"\[\[(?:زمرہ|Category):([^|\]]+)(?:\|[^\]]*)?\]\]", flags=re.I)
FILE_LINK_RE = re.compile(r"\[\[(?:File|Image|تصویر|ملف):[^\]]+\]\]", flags=re.I)
INTERWIKI_RE = re.compile(r"\[\[[a-z]{2,3}(?:-[a-z]+)*:[^\]]+\]\]")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.S)
BR_TAG_RE = re.compile(r"<br\s*/?>", flags=re.I)
POEM_TAG_RE = re.compile(r"</?poem[^>]*>", flags=re.I)
REF_TAG_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/?>", flags=re.I | re.S)
HTML_TAG_RE = re.compile(r"<[^>]+>")
MAGIC_WORD_RE = re.compile(r"__[A-Z_]+__")
PD_TEMPLATE_RE = re.compile(r"\{\{\s*(PD-[A-Za-z0-9\-]+)\b", flags=re.I)
TOC_HEADING_RE = re.compile(r"==\s*فہرست\s*==")

# Canonicalize minor author name variations (e.g., مرزا اسد اللہ خان غالب -> مرزا غالب)
AUTHOR_ALIASES: dict[str, str] = {
    "مرزا اسد اللہ خان غالب": "مرزا غالب",
    "مرزا اسد اللہ خاں غالب": "مرزا غالب",
    "اسد اللہ خان غالب": "مرزا غالب",
    "غالب": "مرزا غالب",
    "علامہ محمد اقبال": "محمد اقبال",
    "علامہ اقبال": "محمد اقبال",
    "اقبال": "محمد اقبال",
    "ڈاکٹر محمد اقبال": "محمد اقبال",
    "سعادت حسن منٹو": "سعادت حسن منٹو",
    "میر تقی میر": "میر تقی میر",
    "احمد رضا خان": "احمد رضا خان بریلوی",
    "امام احمد رضا خان": "احمد رضا خان بریلوی",
    "امام احمد رضا خان بریلوی": "احمد رضا خان بریلوی",
    "احمد رضا خاں بریلوی": "احمد رضا خان بریلوی",
    "اعلیٰ حضرت": "احمد رضا خان بریلوی",
    "اعلی حضرت": "احمد رضا خان بریلوی",
}


def canonicalize_author(raw: str) -> str:
    s = normalize_urdu_line(raw)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"^(?:مصنف|شاعر)\s*:\s*", "", s).strip()
    s = re.sub(r"[\{\}\[\]\|]+", "", s).strip()
    if not s or len(s) > 120:
        return ""
    return AUTHOR_ALIASES.get(s, s)


def extract_wikisource_header(wikitext: str) -> dict[str, str]:
    """Extract author, title, section, notes, and license tag from {{header}} / {{سرنامہ}}."""
    meta = {"author": "", "work_title": "", "section": "", "license_tag": "CC-BY-SA-4.0"}
    m_pd = PD_TEMPLATE_RE.search(wikitext)
    if m_pd:
        meta["license_tag"] = f"Public Domain ({m_pd.group(1)})"

    try:
        wikicode = mwparserfromhell.parse(wikitext)
        for tmpl in wikicode.filter_templates(recursive=False):
            tname = tmpl.name.strip().lower()
            if tname in ("header", "سرنامہ", "سرورق"):
                for key, target in [
                    ("author", "author"),
                    ("مصنف", "author"),
                    ("شاعر", "author"),
                    ("title", "work_title"),
                    ("عنوان", "work_title"),
                    ("section", "section"),
                    ("باب", "section"),
                ]:
                    if tmpl.has(key) and not meta[target]:
                        val = str(tmpl.get(key).value).strip()
                        val = BR_TAG_RE.sub(" ", val)
                        val = HTML_TAG_RE.sub(" ", val)
                        val = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", val)
                        meta[target] = normalize_urdu_line(val)
                break
    except Exception:
        pass

    meta["author"] = canonicalize_author(meta["author"])
    return meta


def clean_wiki_body(wikitext: str) -> str:
    """Clean MediaWiki body text into readable, Unicode-normalized Urdu preserving newlines."""
    s = HTML_COMMENT_RE.sub("", wikitext)
    s = REF_TAG_RE.sub("", s)
    s = CATEGORY_RE.sub("", s)
    s = FILE_LINK_RE.sub("", s)
    s = INTERWIKI_RE.sub("", s)
    s = MAGIC_WORD_RE.sub("", s)
    s = BR_TAG_RE.sub("\n", s)
    s = POEM_TAG_RE.sub("\n", s)

    # Strip top-level templates (headers, navboxes, PD boxes, etc.) via mwparserfromhell
    try:
        code = mwparserfromhell.parse(s)
        for tmpl in list(code.filter_templates(recursive=False)):
            tname = tmpl.name.strip().lower()
            # Keep text inside {{verse|...}} or {{اقتباس|...}} or {{center|...}}
            if tname in ("verse", "center", "اقتباس") and tmpl.params:
                inner = str(tmpl.params[0].value)
                code.replace(tmpl, inner)
            else:
                code.remove(tmpl)
        s = code.strip_code(normalize=True, collapse=False)
    except Exception:
        s = re.sub(r"\{\{[^}]*\}\}", "", s)
        s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", s)

    s = HTML_TAG_RE.sub("", s)
    # Remove any leftover stray wikicode brackets/pipes or table syntax
    s = re.sub(r"(\{\{|\}\}|\[\[|\]\])", "", s)
    s = re.sub(r"^\s*[\|\!].*$", "", s, flags=re.M)
    s = re.sub(r"^={2,6}\s*([^=]+?)\s*={2,6}\s*$", r"\1", s, flags=re.M)
    return normalize_urdu_multiline(s)


def is_toc_or_index_page(raw_wikitext: str, cleaned_text: str) -> bool:
    """Detect index/table-of-contents pages that mostly list internal wikilinks."""
    if TOC_HEADING_RE.search(raw_wikitext) and len(cleaned_text) < 1200:
        links = re.findall(r"\[\[[^\]]+\]\]", raw_wikitext)
        if len(links) >= 5:
            return True
    lines = [line for line in cleaned_text.splitlines() if line]
    if not lines:
        return True
    # Pure navigation list of short chapter links
    if len(lines) >= 6 and sum(len(line.split()) <= 4 for line in lines) / len(lines) > 0.85 and "<poem" not in raw_wikitext.lower():
        if len(re.findall(r"\[\[[^\]]+\]\]", raw_wikitext)) >= len(lines) * 0.6:
            return True
    return False


def make_wiki_url(subdomain: str, title: str) -> str:
    return f"https://{subdomain}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"


def parse_wikisource(xml_path: Path) -> tuple[list[dict], list[dict]]:
    poetry_rows: list[dict] = []
    prose_rows: list[dict] = []
    seen_hashes: set[str] = set()

    with bz2.open(xml_path, "rb") as f:
        for _ev, elem in ET.iterparse(f, events=("end",)):
            if elem.tag.rsplit("}", 1)[-1] != "page":
                continue
            ns = elem.find("{*}ns")
            redir = elem.find("{*}redirect")
            if ns is None or ns.text != "0" or redir is not None:
                elem.clear()
                continue

            raw_title = (elem.find("{*}title").text or "").strip()
            text_el = elem.find("{*}revision/{*}text")
            raw_text = (text_el.text or "").strip() if text_el is not None else ""
            elem.clear()

            title = normalize_urdu_line(raw_title)
            if not title or title in SKIP_TITLES or not raw_text:
                continue

            categories = [
                normalize_urdu_line(c)
                for c in CATEGORY_RE.findall(raw_text)
                if normalize_urdu_line(c)
            ]
            meta = extract_wikisource_header(raw_text)
            cleaned = clean_wiki_body(raw_text)

            if len(cleaned) < 40 or urdu_char_ratio(cleaned) < 0.65:
                continue
            if is_toc_or_index_page(raw_text, cleaned):
                continue

            h = text_sha256(cleaned)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            is_poetry = ("<poem" in raw_text.lower()) or any(
                k in " ".join(categories) or k in title
                for k in ("غزل", "نظم", "رباعی", "قصیدہ", "مثنوی", "شاعری", "دیوان", "کلام", "مرثیہ")
            )
            work_title = meta["work_title"] or (title.split("/", 1)[0] if "/" in title else title)
            section = meta["section"] or (title.split("/", 1)[1] if "/" in title else "")

            non_empty_lines = [line for line in cleaned.splitlines() if line]
            words = cleaned.split()
            row = {
                "title": title,
                "work_title": work_title,
                "section": section,
                "author": meta["author"],
                "genre": "poetry" if is_poetry else "prose",
                "text": cleaned,
                "word_count": len(words),
                "char_count": len(cleaned),
                "line_count": len(non_empty_lines),
                "license_tag": meta["license_tag"],
                "categories": sorted(set(categories)),
                "source_project": "urwikisource",
                "url": make_wiki_url("ur.wikisource.org", raw_title),
            }
            if is_poetry:
                poetry_rows.append(row)
            else:
                prose_rows.append(row)

    return poetry_rows, prose_rows


def parse_wikiquote(xml_path: Path) -> tuple[list[dict], list[dict]]:
    """Return (quote_item_rows, page_doc_rows) from Urdu Wikiquote."""
    quote_rows: list[dict] = []
    doc_rows: list[dict] = []
    seen_quotes: set[str] = set()

    with bz2.open(xml_path, "rb") as f:
        for _ev, elem in ET.iterparse(f, events=("end",)):
            if elem.tag.rsplit("}", 1)[-1] != "page":
                continue
            ns = elem.find("{*}ns")
            redir = elem.find("{*}redirect")
            if ns is None or ns.text != "0" or redir is not None:
                elem.clear()
                continue

            raw_title = (elem.find("{*}title").text or "").strip()
            text_el = elem.find("{*}revision/{*}text")
            raw_text = (text_el.text or "").strip() if text_el is not None else ""
            elem.clear()

            title = normalize_urdu_line(raw_title)
            if not title or title in SKIP_TITLES or not has_urdu_script(title) or not raw_text:
                continue

            categories = sorted(
                set(
                    normalize_urdu_line(c)
                    for c in CATEGORY_RE.findall(raw_text)
                    if normalize_urdu_line(c)
                )
            )
            is_proverb = any("ضرب الامثال" in c or "کہاوت" in c for c in categories) or (
                "ضرب المثل" in title or "کہاوت" in title
            )
            url = make_wiki_url("ur.wikiquote.org", raw_title)

            current_section = ""
            skip_section = False
            page_quotes: list[str] = []

            for raw_line in raw_text.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                m_h = re.match(r"^={2,4}\s*([^=]+?)\s*={2,4}\s*$", line)
                if m_h:
                    sec = normalize_urdu_line(m_h.group(1))
                    current_section = sec
                    skip_section = sec in ("حوالہ جات", "بیرونی روابط", "مزید دیکھیے", "مزید دیکھیں")
                    continue
                if skip_section:
                    continue
                if line.startswith("*") and not line.startswith("**"):
                    cleaned_q = clean_wiki_body(line.lstrip("* ").strip()).replace("\n", " ").strip()
                    cleaned_q = re.sub(r"^[\*•\-–—:\s]+", "", cleaned_q).strip()
                    if len(cleaned_q) < 12 or urdu_char_ratio(cleaned_q) < 0.65:
                        continue
                    qh = text_sha256(cleaned_q)
                    if qh in seen_quotes:
                        continue
                    seen_quotes.add(qh)
                    page_quotes.append(cleaned_q)
                    quote_rows.append(
                        {
                            "attribution": title,
                            "quote": cleaned_q,
                            "section": current_section,
                            "is_proverb": is_proverb,
                            "word_count": len(cleaned_q.split()),
                            "categories": categories,
                            "source_project": "urwikiquote",
                            "url": url,
                        }
                    )

            if page_quotes:
                combined = "\n".join(page_quotes)
                doc_rows.append(
                    {
                        "title": title,
                        "work_title": title,
                        "section": "",
                        "author": title if not is_proverb else "",
                        "genre": "proverb" if is_proverb else "quotes",
                        "text": combined,
                        "word_count": len(combined.split()),
                        "char_count": len(combined),
                        "line_count": len(page_quotes),
                        "license_tag": "CC-BY-SA-4.0",
                        "categories": categories,
                        "source_project": "urwikiquote",
                        "url": url,
                    }
                )

    return quote_rows, doc_rows


def parse_wikibooks(xml_path: Path) -> list[dict]:
    book_rows: list[dict] = []
    seen_hashes: set[str] = set()

    with bz2.open(xml_path, "rb") as f:
        for _ev, elem in ET.iterparse(f, events=("end",)):
            if elem.tag.rsplit("}", 1)[-1] != "page":
                continue
            ns = elem.find("{*}ns")
            redir = elem.find("{*}redirect")
            if ns is None or ns.text != "0" or redir is not None:
                elem.clear()
                continue

            raw_title = (elem.find("{*}title").text or "").strip()
            text_el = elem.find("{*}revision/{*}text")
            raw_text = (text_el.text or "").strip() if text_el is not None else ""
            elem.clear()

            title = normalize_urdu_line(raw_title)
            if not title or title in SKIP_TITLES or not has_urdu_script(title) or not raw_text:
                continue

            categories = sorted(
                set(
                    normalize_urdu_line(c)
                    for c in CATEGORY_RE.findall(raw_text)
                    if normalize_urdu_line(c)
                )
            )
            cleaned = clean_wiki_body(raw_text)
            if len(cleaned) < 50 or urdu_char_ratio(cleaned) < 0.55:
                continue
            if is_toc_or_index_page(raw_text, cleaned):
                continue

            h = text_sha256(cleaned)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            work_title = title.split("/", 1)[0] if "/" in title else title
            section = title.split("/", 1)[1] if "/" in title else ""
            is_poetry = any(
                k in " ".join(categories) or k in title
                for k in ("غزل", "دیوان", "ناصر کاظمی", "شاعری")
            )
            author = ""
            if "ناصر کاظمی" in title or "ناصر کاظمی" in " ".join(categories):
                author = "ناصر کاظمی"
            elif "دیوان غالب" in title:
                author = "مرزا غالب"

            non_empty_lines = [line for line in cleaned.splitlines() if line]
            book_rows.append(
                {
                    "title": title,
                    "work_title": work_title,
                    "section": section,
                    "author": author,
                    "genre": "poetry" if is_poetry else "book",
                    "text": cleaned,
                    "word_count": len(cleaned.split()),
                    "char_count": len(cleaned),
                    "line_count": len(non_empty_lines),
                    "license_tag": "CC-BY-SA-4.0",
                    "categories": categories,
                    "source_project": "urwikibooks",
                    "url": make_wiki_url("ur.wikibooks.org", raw_title),
                }
            )

    return book_rows


def build_author_attribution(docs: list[dict], min_docs_per_author: int = 20) -> list[dict]:
    """Build a balanced, deduplicated Classical Urdu Author Attribution benchmark."""
    eligible = [d for d in docs if d["author"] and d["word_count"] >= 20]
    counts = collections.Counter(d["author"] for d in eligible)
    keep_authors = {a for a, c in counts.items() if c >= min_docs_per_author}

    rows: list[dict] = []
    seen: set[str] = set()
    for d in eligible:
        if d["author"] not in keep_authors:
            continue
        h = text_sha256(d["text"])
        if h in seen:
            continue
        seen.add(h)
        rows.append(
            {
                "text": d["text"],
                "author": d["author"],
                "genre": d["genre"],
                "title": d["title"],
                "work_title": d["work_title"],
                "word_count": d["word_count"],
                "source_project": d["source_project"],
                "text_hash": h,
            }
        )
    return rows


DOC_SCHEMA = pa.schema(
    [
        ("title", pa.string()),
        ("work_title", pa.string()),
        ("section", pa.string()),
        ("author", pa.string()),
        ("genre", pa.string()),
        ("text", pa.string()),
        ("word_count", pa.int32()),
        ("char_count", pa.int32()),
        ("line_count", pa.int32()),
        ("license_tag", pa.string()),
        ("categories", pa.list_(pa.string())),
        ("source_project", pa.string()),
        ("url", pa.string()),
    ]
)

QUOTE_SCHEMA = pa.schema(
    [
        ("attribution", pa.string()),
        ("quote", pa.string()),
        ("section", pa.string()),
        ("is_proverb", pa.bool_()),
        ("word_count", pa.int32()),
        ("categories", pa.list_(pa.string())),
        ("source_project", pa.string()),
        ("url", pa.string()),
    ]
)

AUTHOR_SCHEMA = pa.schema(
    [
        ("text", pa.string()),
        ("author", pa.string()),
        ("genre", pa.string()),
        ("title", pa.string()),
        ("work_title", pa.string()),
        ("word_count", pa.int32()),
        ("source_project", pa.string()),
    ]
)


def write_parquet(rows: list[dict], schema: pa.Schema, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out_path, compression="zstd")
    return len(rows)


def build_all() -> dict:
    ws_path = RAW_DIR / "urwikisource-latest-pages-articles.xml.bz2"
    wq_path = RAW_DIR / "urwikiquote-latest-pages-articles.xml.bz2"
    wb_path = RAW_DIR / "urwikibooks-latest-pages-articles.xml.bz2"

    print("Parsing Urdu Wikisource ...")
    ws_poetry, ws_prose = parse_wikisource(ws_path)
    print("Parsing Urdu Wikiquote ...")
    wq_quotes, wq_docs = parse_wikiquote(wq_path)
    print("Parsing Urdu Wikibooks ...")
    wb_books = parse_wikibooks(wb_path)

    # Optional public-domain supplement: Hadaiq-e-Bakhshish (Imam Ahmed Raza Khan Barelvi, d. 1921)
    hadaiq_parquet = Path("/home/antigravity/ahmed-raza-khan-urdu-corpus/data/processed/poetry/train-00000-of-00001.parquet")
    extra_poetry: list[dict] = []
    if hadaiq_parquet.exists():
        existing_fps = {
            text_sha256(re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06ED\s]+", "", d["text"])[:90])
            for d in ws_poetry
        }
        for r in pq.read_table(hadaiq_parquet).to_pylist():
            fp = text_sha256(re.sub(r"[\u064B-\u065F\u0670\u06D6-\u06ED\s]+", "", r["text"])[:90])
            if fp in existing_fps:
                continue
            existing_fps.add(fp)
            extra_poetry.append(
                {
                    "title": r["title"],
                    "work_title": r["work_title"],
                    "section": r["subgenre"],
                    "author": r["author"],
                    "genre": "poetry",
                    "text": r["text"],
                    "word_count": int(r["word_count"]),
                    "char_count": len(r["text"]),
                    "line_count": int(r["line_count"]),
                    "license_tag": r["license_tag"],
                    "categories": ["حدائق بخشش", "نعت", "احمد رضا خان بریلوی"],
                    "source_project": r["source"],
                    "url": r["url"],
                }
            )
        print(f"Merged {len(extra_poetry)} deduplicated Hadaiq-e-Bakhshish poems for احمد رضا خان بریلوی")

    # Combine poetry from Wikisource + Hadaiq-e-Bakhshish + poetic Wikibooks (e.g., Diwan-e-Nasir Kazmi)
    all_poetry = ws_poetry + extra_poetry + [b for b in wb_books if b["genre"] == "poetry"]
    all_docs = ws_poetry + extra_poetry + ws_prose + wq_docs + wb_books

    # Build author attribution benchmark (stratified per author via deterministic hash)
    author_rows_raw = build_author_attribution(all_docs, min_docs_per_author=20)
    author_splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for r in author_rows_raw:
        sp = assign_split(f"{r['author']}::{r['text_hash']}")
        clean_r = {k: v for k, v in r.items() if k != "text_hash"}
        author_splits[sp].append(clean_r)

    stats: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": 0,
        "configs": {},
    }

    single_split_configs = [
        ("all", all_docs, DOC_SCHEMA),
        ("poetry", all_poetry, DOC_SCHEMA),
        ("prose", ws_prose, DOC_SCHEMA),
        ("quotes", wq_quotes, QUOTE_SCHEMA),
        ("books", wb_books, DOC_SCHEMA),
    ]

    for cfg_name, rows, schema in single_split_configs:
        out_file = OUT_DIR / cfg_name / "train-00000-of-00001.parquet"
        count = write_parquet(rows, schema, out_file)
        stats["configs"][cfg_name] = {
            "total_rows": count,
            "splits": {"train": {"rows": count, "bytes": out_file.stat().st_size}},
        }
        stats["total_rows"] += count
        print(f"  [{cfg_name:18s}] {count:7,d} rows ({out_file.stat().st_size/1e6:.2f} MB)")

    # Write author_attribution splits
    aa_stats = {"total_rows": len(author_rows_raw), "splits": {}}
    for sp_name, sp_rows in author_splits.items():
        out_file = OUT_DIR / "author_attribution" / f"{sp_name}-00000-of-00001.parquet"
        count = write_parquet(sp_rows, AUTHOR_SCHEMA, out_file)
        aa_stats["splits"][sp_name] = {"rows": count, "bytes": out_file.stat().st_size}
    stats["configs"]["author_attribution"] = aa_stats
    stats["total_rows"] += len(author_rows_raw)
    print(f"  [{'author_attribution':18s}] {len(author_rows_raw):7,d} rows -> {aa_stats['splits']}")

    # Analytics
    top_authors = collections.Counter(d["author"] for d in all_docs if d["author"]).most_common(20)
    aa_authors = collections.Counter(r["author"] for r in author_rows_raw)
    total_words_all = sum(d["word_count"] for d in all_docs)
    proverb_count = sum(1 for q in wq_quotes if q["is_proverb"])

    stats["analytics"] = {
        "total_words_in_all_corpus": total_words_all,
        "unique_authors_in_all": len(set(d["author"] for d in all_docs if d["author"])),
        "top_20_authors": top_authors,
        "author_attribution_num_classes": len(aa_authors),
        "author_attribution_top_classes": aa_authors.most_common(15),
        "quotes_proverb_count": proverb_count,
        "quotes_unique_attributions": len(set(q["attribution"] for q in wq_quotes)),
    }

    stats_path = ROOT_DIR / "stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTotal words in `all` corpus: {total_words_all:,d}")
    print(f"Unique authors: {stats['analytics']['unique_authors_in_all']}")
    print(f"Author attribution classes (>=20 works): {len(aa_authors)}")
    return stats


if __name__ == "__main__":
    build_all()
