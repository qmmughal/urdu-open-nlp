"""Build the Urdu Wikipedia 2026 Retrieval & Summarization Dataset in Apache Parquet.

Uses parallel 4-worker multiprocessing + C bzip2 streaming to parse all 744K+
Urdu Wikipedia articles in ~2 minutes.

Outputs 3 clean, deduplicated, zero-leakage Parquet configs under data/processed/:
  - articles            (substantive cleaned Urdu Wikipedia articles with lead & sections)
  - summarization       (article_body -> lead_summary pairs; train/val/test)
  - retrieval_passages  (title + section_heading query -> section passage; train/val/test)
"""

from __future__ import annotations

import collections
import hashlib
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import (
    CATEGORY_RE,
    assign_split,
    clean_wikitext_fast,
    normalize_urdu_line,
    urdu_char_ratio,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
OUT_DIR = ROOT_DIR / "data" / "processed"

HEADING_RE = re.compile(r"^(={2,3})\s*([^=\n]+?)\s*\1\s*$", flags=re.M)
DISAMBIG_RE = re.compile(r"\{\{\s*(?:ضد ابہام|disambig|disambiguation|ہمنام)\b", flags=re.I)

SKIP_SECTIONS = {
    "حوالہ جات",
    "مزید دیکھیے",
    "مزید دیکھیں",
    "بیرونی روابط",
    "متعلقہ مضامین",
    "تصاویر",
    "نگارخانہ",
    "کتابیات",
    "حواشی",
    "مآخذ",
    "ذرائع",
    "ملاحظات",
    "فہرست",
    "references",
    "external links",
    "see also",
    "gallery",
    "notes",
}

SKIP_TITLE_PREFIXES = (
    "فہرست ",
    "صفحۂ اول",
    "صفحہ اول",
)


def split_sections(wikitext: str) -> tuple[str, list[tuple[str, str]]]:
    matches = list(HEADING_RE.finditer(wikitext))
    if not matches:
        return wikitext, []
    lead_raw = wikitext[: matches[0].start()]
    sections: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        heading = normalize_urdu_line(m.group(2))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(wikitext)
        if heading and heading.lower() not in SKIP_SECTIONS:
            sections.append((heading, wikitext[start:end]))
    return lead_raw, sections


def make_wiki_url(title: str) -> str:
    return f"https://ur.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"


def process_batch(batch: list[tuple[int, str, str]]):
    """Worker function: clean a batch of (page_id, raw_title, raw_text) pages."""
    out_articles = []
    out_sum = []
    out_ret = []
    for page_id, raw_title, raw_text in batch:
        if DISAMBIG_RE.search(raw_text[:800]):
            continue
        title = normalize_urdu_line(raw_title)
        if not title or title.startswith(SKIP_TITLE_PREFIXES) or "(ضد ابہام)" in title:
            continue

        categories = sorted(
            set(
                normalize_urdu_line(c)
                for c in CATEGORY_RE.findall(raw_text)
                if normalize_urdu_line(c)
            )
        )[:15]

        lead_raw, raw_sections = split_sections(raw_text)
        lead_clean = clean_wikitext_fast(lead_raw)

        cleaned_sections: list[tuple[str, str]] = []
        for h, body_raw in raw_sections:
            bc = clean_wikitext_fast(body_raw)
            if len(bc) >= 60 and urdu_char_ratio(bc) >= 0.65:
                cleaned_sections.append((h, bc))

        full_parts = ([lead_clean] if lead_clean else []) + [
            f"{h}\n{b}" for h, b in cleaned_sections
        ]
        full_text = "\n\n".join(full_parts).strip()
        wc = len(full_text.split())
        if wc < 60 or urdu_char_ratio(full_text) < 0.65:
            continue

        h_digest = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
        url = make_wiki_url(raw_title)
        sec_headings = [h for h, _ in cleaned_sections]

        out_articles.append(
            (
                h_digest,
                {
                    "page_id": page_id,
                    "title": title,
                    "lead_summary": lead_clean,
                    "text": full_text,
                    "section_headings": sec_headings,
                    "categories": categories,
                    "word_count": wc,
                    "url": url,
                },
            )
        )

        sp = assign_split(str(page_id))
        lead_wc = len(lead_clean.split())
        body_text = "\n\n".join(f"{h}\n{b}" for h, b in cleaned_sections).strip()
        body_wc = len(body_text.split())
        if (
            25 <= lead_wc <= 250
            and body_wc >= 80
            and body_wc >= int(1.5 * lead_wc)
            and urdu_char_ratio(lead_clean) >= 0.65
        ):
            out_sum.append(
                (
                    sp,
                    h_digest,
                    {
                        "page_id": page_id,
                        "title": title,
                        "article_body": body_text,
                        "lead_summary": lead_clean,
                        "body_word_count": body_wc,
                        "summary_word_count": lead_wc,
                        "categories": categories,
                        "url": url,
                    },
                )
            )

        for h, b in cleaned_sections:
            pwc = len(b.split())
            if 40 <= pwc <= 600 and len(h) >= 2:
                out_ret.append(
                    (
                        sp,
                        h_digest,
                        {
                            "page_id": page_id,
                            "title": title,
                            "section_heading": h,
                            "query": f"{title} — {h}",
                            "passage": b,
                            "word_count": pwc,
                            "categories": categories,
                            "url": url,
                        },
                    )
                )

    return out_articles, out_sum, out_ret


ARTICLES_SCHEMA = pa.schema(
    [
        ("page_id", pa.int64()),
        ("title", pa.string()),
        ("lead_summary", pa.string()),
        ("text", pa.string()),
        ("section_headings", pa.list_(pa.string())),
        ("categories", pa.list_(pa.string())),
        ("word_count", pa.int32()),
        ("url", pa.string()),
    ]
)

SUMMARIZATION_SCHEMA = pa.schema(
    [
        ("page_id", pa.int64()),
        ("title", pa.string()),
        ("article_body", pa.string()),
        ("lead_summary", pa.string()),
        ("body_word_count", pa.int32()),
        ("summary_word_count", pa.int32()),
        ("categories", pa.list_(pa.string())),
        ("url", pa.string()),
    ]
)

RETRIEVAL_SCHEMA = pa.schema(
    [
        ("page_id", pa.int64()),
        ("title", pa.string()),
        ("section_heading", pa.string()),
        ("query", pa.string()),
        ("passage", pa.string()),
        ("word_count", pa.int32()),
        ("categories", pa.list_(pa.string())),
        ("url", pa.string()),
    ]
)


def write_parquet(rows: list[dict], schema: pa.Schema, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out_path, compression="zstd")
    return len(rows)


def iter_batches(dump_path: Path, batch_size: int = 1000):
    """Stream XML pages via fast native bzip2 subprocess and yield batches of ns=0 non-stub pages."""
    proc = subprocess.Popen(
        ["bzip2", "-dc", str(dump_path)],
        stdout=subprocess.PIPE,
        bufsize=1024 * 1024,
    )
    assert proc.stdout is not None
    batch: list[tuple[int, str, str]] = []
    scanned = 0
    try:
        for _ev, elem in ET.iterparse(proc.stdout, events=("end",)):
            if elem.tag.rsplit("}", 1)[-1] != "page":
                continue
            ns = elem.find("{*}ns")
            redir = elem.find("{*}redirect")
            if ns is None or ns.text != "0" or redir is not None:
                elem.clear()
                continue
            scanned += 1
            raw_title = (elem.find("{*}title").text or "").strip()
            pid_el = elem.find("{*}id")
            page_id = int(pid_el.text) if pid_el is not None and pid_el.text else 0
            text_el = elem.find("{*}revision/{*}text")
            raw_text = (text_el.text or "").strip() if text_el is not None else ""
            elem.clear()
            if raw_title and len(raw_text) >= 250:
                batch.append((page_id, raw_title, raw_text))
                if len(batch) >= batch_size:
                    yield scanned, batch
                    batch = []
        if batch:
            yield scanned, batch
    finally:
        proc.stdout.close()
        proc.wait()


def build_all() -> dict:
    dump_path = RAW_DIR / "urwiki-latest-pages-articles.xml.bz2"
    if not dump_path.exists():
        raise FileNotFoundError(f"Missing {dump_path}")

    articles: list[dict] = []
    sum_splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    ret_splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    seen_hashes: set[str] = set()
    cat_counter = collections.Counter()
    total_words = 0
    scanned_ns0 = 0
    n_workers = max(1, min(4, os.cpu_count() or 2))

    print(f"Streaming {dump_path.name} with {n_workers} parallel workers ...", flush=True)
    with mp.Pool(processes=n_workers) as pool:
        pending = []
        for scanned, batch in iter_batches(dump_path, batch_size=1000):
            scanned_ns0 = scanned
            pending.append(pool.apply_async(process_batch, (batch,)))
            if len(pending) >= n_workers * 3:
                out_a, out_s, out_r = pending.pop(0).get()
                accepted = set()
                for h_d, row in out_a:
                    if h_d not in seen_hashes:
                        seen_hashes.add(h_d)
                        accepted.add(h_d)
                        articles.append(row)
                        total_words += row["word_count"]
                        for c in row["categories"][:5]:
                            cat_counter[c] += 1
                for sp, h_d, row in out_s:
                    if h_d in accepted:
                        sum_splits[sp].append(row)
                for sp, h_d, row in out_r:
                    if h_d in accepted:
                        ret_splits[sp].append(row)
                if len(articles) % 20_000 < 1000:
                    print(
                        f"  scanned={scanned_ns0:,d} | articles={len(articles):,d} "
                        f"| sum={sum(len(v) for v in sum_splits.values()):,d} "
                        f"| ret={sum(len(v) for v in ret_splits.values()):,d}",
                        flush=True,
                    )

        for res in pending:
            out_a, out_s, out_r = res.get()
            accepted = set()
            for h_d, row in out_a:
                if h_d not in seen_hashes:
                    seen_hashes.add(h_d)
                    accepted.add(h_d)
                    articles.append(row)
                    total_words += row["word_count"]
                    for c in row["categories"][:5]:
                        cat_counter[c] += 1
            for sp, h_d, row in out_s:
                if h_d in accepted:
                    sum_splits[sp].append(row)
            for sp, h_d, row in out_r:
                if h_d in accepted:
                    ret_splits[sp].append(row)

    print(f"Finished! Scanned {scanned_ns0:,d} ns0 pages -> {len(articles):,d} clean articles.", flush=True)

    stats: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scanned_ns0_pages": scanned_ns0,
        "total_words_in_articles": total_words,
        "total_rows": 0,
        "configs": {},
    }

    art_out = OUT_DIR / "articles" / "train-00000-of-00001.parquet"
    n_art = write_parquet(articles, ARTICLES_SCHEMA, art_out)
    stats["configs"]["articles"] = {
        "total_rows": n_art,
        "splits": {"train": {"rows": n_art, "bytes": art_out.stat().st_size}},
    }
    stats["total_rows"] += n_art

    sum_meta = {"total_rows": 0, "splits": {}}
    for sp_name, sp_rows in sum_splits.items():
        out_f = OUT_DIR / "summarization" / f"{sp_name}-00000-of-00001.parquet"
        cnt = write_parquet(sp_rows, SUMMARIZATION_SCHEMA, out_f)
        sum_meta["splits"][sp_name] = {"rows": cnt, "bytes": out_f.stat().st_size}
        sum_meta["total_rows"] += cnt
    stats["configs"]["summarization"] = sum_meta
    stats["total_rows"] += sum_meta["total_rows"]

    ret_meta = {"total_rows": 0, "splits": {}}
    for sp_name, sp_rows in ret_splits.items():
        out_f = OUT_DIR / "retrieval_passages" / f"{sp_name}-00000-of-00001.parquet"
        cnt = write_parquet(sp_rows, RETRIEVAL_SCHEMA, out_f)
        ret_meta["splits"][sp_name] = {"rows": cnt, "bytes": out_f.stat().st_size}
        ret_meta["total_rows"] += cnt
    stats["configs"]["retrieval_passages"] = ret_meta
    stats["total_rows"] += ret_meta["total_rows"]

    stats["analytics"] = {"top_15_categories": cat_counter.most_common(15)}
    (ROOT_DIR / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return stats


if __name__ == "__main__":
    build_all()
