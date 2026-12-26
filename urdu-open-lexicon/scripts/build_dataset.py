"""Build the Urdu Open Lexicon & Multi-Task Linguistic Suite in Apache Parquet.

Sources (both CC BY-SA 4.0):
  1. English Wiktionary Urdu extract via Kaikki.org (kaikki-urdu.jsonl)
  2. Urdu Wiktionary XML dump (urwiktionary-latest-pages-articles.xml.bz2)

Outputs 8 clean, deduplicated, strictly-typed Parquet configs under data/processed/:
  - lexicon            (full structured Urdu dictionary entries)
  - diacritization     (undiacritized -> diacritized Urdu Aerab pairs; train/val/test)
  - transliteration    (Urdu <-> Roman Urdu + optional Devanagari; train/val/test)
  - g2p                (Urdu -> IPA phonetic transcriptions; train/val/test)
  - inflections        (lemma -> inflected form + grammatical tags; train/val/test)
  - etymology          (Urdu word -> origin languages, macro-families & etymology text)
  - en_ur_dictionary   (English -> Urdu dictionary from Urdu Wiktionary)
  - ur_ur_dictionary   (Native Urdu -> Urdu dictionary from Urdu Wiktionary)
"""

from __future__ import annotations

import bz2
import collections
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import mwparserfromhell
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize import (
    assign_split,
    clean_plain_text,
    has_devanagari,
    has_diacritics,
    has_urdu_script,
    map_lang_code,
    normalize_urdu,
    strip_diacritics,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
OUT_DIR = ROOT_DIR / "data" / "processed"

SKIP_FORM_TAGS = {
    "table-tags",
    "inflection-template",
    "class",
    "error-unknown-tag",
}

ETYM_RELATION_TEMPLATES = {
    "bor": "borrowed",
    "bor+": "borrowed",
    "lbor": "learned_borrowing",
    "ubor": "unadapted_borrowing",
    "slbor": "semi_learned_borrowing",
    "inh": "inherited",
    "inh+": "inherited",
    "der": "derived",
    "uder": "derived",
    "cal": "calque",
    "psm": "phono_semantic",
}

URDU_POS_MAP = {
    "اسم": "noun",
    "اسم نکرہ": "noun",
    "اسم معرفہ": "proper_noun",
    "اسم صفت": "adj",
    "صفت": "adj",
    "فعل": "verb",
    "فعل متعدی": "verb",
    "فعل لازم": "verb",
    "متعلق فعل": "adv",
    "حرف جار": "prep",
    "ضمیر": "pron",
    "حرف فجائیہ": "intj",
    "حرف عطف": "conj",
    "حرف ربط": "conj",
    "حرف ندا": "intj",
    "محاورہ": "phrase",
    "ضرب المثل": "proverb",
}

LATIN_HEADWORD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 '\-]{1,80}$")
CATEGORY_LINK_RE = re.compile(r"\[\[(?:زمرہ|Category|شمارہ|File|Image|تصویر):[^\]]+\]\]", flags=re.I)
INTERWIKI_LINK_RE = re.compile(r"\[\[[a-z]{2,3}(?:-[a-z]+)*:[^\]]+\]\]")
REPEATED_DIACRIT_RE = re.compile(r"[\u064B-\u065F\u0670]{3,}")
NUMBERED_SENSE_RE = re.compile(r"\(\s*[0-9۰-۹]+\s*\)\s*")
VALID_LANG_CODE_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z]{2,4})*$")
MAGIC_WORD_RE = re.compile(r"__[A-Z_]+__")
SKIP_UR_TITLES = {"صفحۂ اول", "صفحہ اول", "مرکزی صفحہ"}


def dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def extract_etymology_origins(obj: dict) -> tuple[list[str], list[str], list[str], list[str]]:
    """Extract (lang_codes, lang_names, macro_families, relations) from etymology_templates."""
    codes: list[str] = []
    relations: list[str] = []
    for tmpl in obj.get("etymology_templates", []):
        name = (tmpl.get("name") or "").strip()
        args = tmpl.get("args") or {}
        if name in ETYM_RELATION_TEMPLATES:
            code = (args.get("2") or "").strip().lower()
            if code and code != "ur" and VALID_LANG_CODE_RE.match(code):
                codes.append(code)
                relations.append(ETYM_RELATION_TEMPLATES[name])
        elif name == "ety":
            # Modern Wiktionary {{ety|ur|:bor|fa-cls:...|ar:...}} syntax
            rel = (args.get("2") or "").lstrip(":")
            for k in sorted((int(x) for x in args if x.isdigit() and int(x) >= 3)):
                val = (args.get(str(k)) or "").strip()
                if ":" in val and not val.startswith("<"):
                    code = val.split(":", 1)[0].strip().lower()
                    if code and code != "ur" and VALID_LANG_CODE_RE.match(code):
                        codes.append(code)
                        relations.append(ETYM_RELATION_TEMPLATES.get(rel, rel or "derived"))

    codes = dedupe_preserve_order(codes)
    relations = dedupe_preserve_order(relations)
    names: list[str] = []
    families: list[str] = []
    for c in codes:
        lname, fam = map_lang_code(c)
        names.append(lname)
        families.append(fam)
    return codes, dedupe_preserve_order(names), dedupe_preserve_order(families), relations


def clean_wikitext_line(raw: str) -> str:
    """Strip MediaWiki markup, categories, HTML, magic words, and unclosed brackets."""
    s = CATEGORY_LINK_RE.sub("", raw)
    s = INTERWIKI_LINK_RE.sub("", s)
    s = MAGIC_WORD_RE.sub("", s)
    s = re.sub(r"\{\{[^}]*\}\}", " ", s)  # remove balanced templates
    s = re.sub(r"\{\{[^\n]*$", " ", s)  # remove unclosed templates at EOL
    try:
        parsed = mwparserfromhell.parse(s)
        s = parsed.strip_code(normalize=True, collapse=True)
    except Exception:
        s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", s)
    # Remove any remaining broken/unclosed brackets or braces from malformed wikitext
    s = re.sub(r"(\{\{|\}\}|\[\[|\]\])", " ", s)
    s = REPEATED_DIACRIT_RE.sub("", s)
    s = clean_plain_text(s)
    s = normalize_urdu(s, normalize_arabic_heh=True)
    # Remove leading bullets/hashes/colons/stray punctuation left over
    s = re.sub(r"^[\*#:;•\-–—\}\{\s]+", "", s).strip()
    return s


def parse_kaikki(jsonl_path: Path) -> dict[str, list[dict]]:
    """Parse kaikki-urdu.jsonl into structured rows for 6 configs."""
    lexicon_rows: list[dict] = []
    diacrit_raw: dict[tuple[str, str], dict] = {}
    translit_raw: dict[tuple[str, str], dict] = {}
    g2p_raw: dict[tuple[str, str], dict] = {}
    inflection_raw: dict[tuple[str, str, str, tuple[str, ...]], dict] = {}
    etymology_rows: list[dict] = []

    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            raw_word = obj.get("word") or ""
            word = normalize_urdu(raw_word)
            plain_word = strip_diacritics(word)
            pos = clean_plain_text(obj.get("pos") or "unknown").lower()
            if not plain_word or not has_urdu_script(plain_word):
                continue

            forms = obj.get("forms") or []
            diacritized_word = word if has_diacritics(word) else ""
            # First pass: capture canonical diacritized form before recording inflections
            if not diacritized_word:
                for fm in forms:
                    tags = fm.get("tags") or []
                    if "canonical" in tags:
                        cand = normalize_urdu(fm.get("form") or "")
                        if has_diacritics(cand):
                            diacritized_word = cand
                            break

            romanizations: list[str] = []
            devanagaris: list[str] = []

            for fm in forms:
                tags = [t for t in (fm.get("tags") or []) if t]
                f_text = (fm.get("form") or "").strip()
                f_roman = clean_plain_text(fm.get("roman") or "")
                if not f_text or f_text == "-" or any(t in SKIP_FORM_TAGS for t in tags):
                    continue

                if "canonical" in tags:
                    continue
                elif "romanization" in tags:
                    r_clean = clean_plain_text(f_text)
                    if r_clean:
                        romanizations.append(r_clean)
                elif "Hindi" in tags or "Devanagari" in tags or has_devanagari(f_text):
                    d_clean = clean_plain_text(f_text)
                    if d_clean and has_devanagari(d_clean):
                        devanagaris.append(d_clean)
                else:
                    # Genuine morphological inflection
                    infl_norm = normalize_urdu(f_text)
                    if not has_urdu_script(infl_norm):
                        continue
                    infl_plain = strip_diacritics(infl_norm)
                    if not infl_plain:
                        continue
                    clean_tags = sorted(set(t for t in tags if t not in SKIP_FORM_TAGS))
                    key = (plain_word, pos, infl_norm, tuple(clean_tags))
                    if key not in inflection_raw:
                        inflection_raw[key] = {
                            "lemma": plain_word,
                            "lemma_diacritized": diacritized_word,
                            "pos": pos,
                            "inflected_form": infl_plain,
                            "inflected_diacritized": infl_norm if has_diacritics(infl_norm) else "",
                            "romanization": f_roman,
                            "tags": clean_tags,
                        }
                    if has_diacritics(infl_norm):
                        dk = (infl_plain, infl_norm)
                        if dk not in diacrit_raw:
                            diacrit_raw[dk] = {
                                "undiacritized": infl_plain,
                                "diacritized": infl_norm,
                                "pos": pos,
                                "romanization": f_roman,
                                "source_type": "inflection",
                                "lemma": plain_word,
                            }
                    if f_roman:
                        tk = (infl_plain, f_roman)
                        if tk not in translit_raw:
                            translit_raw[tk] = {
                                "urdu": infl_plain,
                                "urdu_diacritized": infl_norm if has_diacritics(infl_norm) else "",
                                "roman_urdu": f_roman,
                                "devanagari": "",
                                "pos": pos,
                                "source_type": "inflection",
                            }

            romanizations = dedupe_preserve_order(romanizations)
            devanagaris = dedupe_preserve_order(devanagaris)
            primary_roman = romanizations[0] if romanizations else ""
            primary_deva = devanagaris[0] if devanagaris else ""

            # Headword diacritization entry (overrides inflection source_type if same pair)
            if diacritized_word and has_diacritics(diacritized_word):
                plain_d = strip_diacritics(diacritized_word)
                if plain_d and has_urdu_script(plain_d):
                    diacrit_raw[(plain_d, diacritized_word)] = {
                        "undiacritized": plain_d,
                        "diacritized": diacritized_word,
                        "pos": pos,
                        "romanization": primary_roman,
                        "source_type": "headword",
                        "lemma": plain_word,
                    }

            # Headword transliteration entry
            for rom in romanizations:
                translit_raw[(plain_word, rom)] = {
                    "urdu": plain_word,
                    "urdu_diacritized": diacritized_word,
                    "roman_urdu": rom,
                    "devanagari": primary_deva,
                    "pos": pos,
                    "source_type": "headword",
                }

            # Sounds / IPA
            ipas: list[str] = []
            for snd in obj.get("sounds") or []:
                ipa = clean_plain_text(snd.get("ipa") or "")
                if not ipa:
                    continue
                ipas.append(ipa)
                s_tags = sorted(set(t for t in (snd.get("tags") or []) if t))
                gk = (plain_word, ipa)
                if gk not in g2p_raw:
                    g2p_raw[gk] = {
                        "word": plain_word,
                        "diacritized_word": diacritized_word,
                        "romanization": primary_roman,
                        "ipa": ipa,
                        "pos": pos,
                        "dialect_tags": s_tags,
                    }
            ipas = dedupe_preserve_order(ipas)

            # Senses, definitions, examples, synonyms, antonyms, categories
            def _cat_str(item) -> str:
                if isinstance(item, dict):
                    return clean_plain_text(item.get("name") or "")
                return clean_plain_text(str(item)) if item else ""

            definitions: list[str] = []
            examples: list[dict[str, str]] = []
            synonyms: list[str] = [
                normalize_urdu(s.get("word") or "")
                for s in (obj.get("synonyms") or [])
                if isinstance(s, dict) and s.get("word")
            ]
            antonyms: list[str] = [
                normalize_urdu(a.get("word") or "")
                for a in (obj.get("antonyms") or [])
                if isinstance(a, dict) and a.get("word")
            ]
            categories: list[str] = [cs for c in (obj.get("categories") or []) if (cs := _cat_str(c))]

            for sense in obj.get("senses") or []:
                for g in sense.get("glosses") or []:
                    gc = clean_plain_text(g)
                    if gc:
                        definitions.append(gc)
                for ex in sense.get("examples") or []:
                    if not isinstance(ex, dict):
                        continue
                    ex_text = normalize_urdu(ex.get("text") or "")
                    ex_roman = clean_plain_text(ex.get("roman") or "")
                    ex_eng = clean_plain_text(ex.get("english") or ex.get("translation") or "")
                    if ex_text:
                        examples.append(
                            {"urdu": ex_text, "roman": ex_roman, "english": ex_eng}
                        )
                for syn in sense.get("synonyms") or []:
                    if isinstance(syn, dict) and syn.get("word"):
                        synonyms.append(normalize_urdu(syn["word"]))
                for ant in sense.get("antonyms") or []:
                    if isinstance(ant, dict) and ant.get("word"):
                        antonyms.append(normalize_urdu(ant["word"]))
                for c in sense.get("categories") or []:
                    cc = _cat_str(c)
                    if cc:
                        categories.append(cc)

            definitions = dedupe_preserve_order(definitions)
            synonyms = dedupe_preserve_order([s for s in synonyms if has_urdu_script(s)])
            antonyms = dedupe_preserve_order([a for a in antonyms if has_urdu_script(a)])
            categories = dedupe_preserve_order(categories)

            etym_text = clean_plain_text(obj.get("etymology_text") or "")
            etym_codes, etym_names, etym_families, etym_rels = extract_etymology_origins(obj)

            # Back-fill lemma_diacritized on inflections collected before canonical was seen
            lexicon_rows.append(
                {
                    "word": plain_word,
                    "diacritized_word": diacritized_word,
                    "romanization": primary_roman,
                    "romanizations": romanizations,
                    "devanagari": primary_deva,
                    "pos": pos,
                    "ipa": ipas,
                    "definitions": definitions,
                    "examples": examples,
                    "synonyms": synonyms,
                    "antonyms": antonyms,
                    "etymology_text": etym_text,
                    "origin_codes": etym_codes,
                    "origin_languages": etym_names,
                    "origin_families": etym_families,
                    "categories": categories[:25],
                    "source": "enwiktionary_kaikki",
                }
            )

            if etym_text or etym_codes:
                etymology_rows.append(
                    {
                        "word": plain_word,
                        "diacritized_word": diacritized_word,
                        "romanization": primary_roman,
                        "pos": pos,
                        "primary_origin_code": etym_codes[0] if etym_codes else "",
                        "primary_origin_language": etym_names[0] if etym_names else "",
                        "primary_origin_family": etym_families[0] if etym_families else "Unknown",
                        "all_origin_codes": etym_codes,
                        "all_origin_languages": etym_names,
                        "all_origin_families": etym_families,
                        "etymology_relations": etym_rels,
                        "etymology_text": etym_text,
                    }
                )

    # Compute ambiguity flag on diacritization pairs (same undiacritized form -> >1 diacritized form)
    undiac_counts = collections.Counter(row["undiacritized"] for row in diacrit_raw.values())
    diacrit_rows: list[dict] = []
    for row in diacrit_raw.values():
        row["is_ambiguous"] = undiac_counts[row["undiacritized"]] > 1
        diacrit_rows.append(row)

    # Deduplicate lexicon rows by (word, pos, diacritized_word, first_def)
    seen_lex: set[tuple[str, str, str, str]] = set()
    lex_deduped: list[dict] = []
    for r in lexicon_rows:
        k = (r["word"], r["pos"], r["diacritized_word"], r["definitions"][0] if r["definitions"] else "")
        if k not in seen_lex:
            seen_lex.add(k)
            lex_deduped.append(r)

    # Deduplicate etymology rows by (word, pos, etymology_text)
    seen_etym: set[tuple[str, str, str]] = set()
    etym_deduped: list[dict] = []
    for r in etymology_rows:
        k = (r["word"], r["pos"], r["etymology_text"])
        if k not in seen_etym:
            seen_etym.add(k)
            etym_deduped.append(r)

    return {
        "lexicon": lex_deduped,
        "diacritization": diacrit_rows,
        "transliteration": list(translit_raw.values()),
        "g2p": list(g2p_raw.values()),
        "inflections": list(inflection_raw.values()),
        "etymology": etym_deduped,
    }


def parse_urwiktionary(xml_bz2_path: Path) -> tuple[list[dict], list[dict]]:
    """Parse urwiktionary XML dump into en_ur_dictionary and ur_ur_dictionary."""
    en_ur_rows: list[dict] = []
    ur_ur_rows: list[dict] = []
    seen_en: set[tuple[str, str]] = set()
    seen_ur: set[str] = set()

    with bz2.open(xml_bz2_path, "rb") as f:
        for _event, elem in ET.iterparse(f, events=("end",)):
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag != "page":
                continue

            ns_el = elem.find("{*}ns")
            redir = elem.find("{*}redirect")
            if ns_el is None or ns_el.text != "0" or redir is not None:
                elem.clear()
                continue

            title = (elem.find("{*}title").text or "").strip()
            text_el = elem.find("{*}revision/{*}text")
            text = (text_el.text or "").strip() if text_el is not None else ""
            elem.clear()

            if not title or not text or len(text) < 8:
                continue

            # Case 1: English -> Urdu entries
            if LATIN_HEADWORD_RE.match(title) and has_urdu_script(text):
                # Split by headings to track POS and Urdu definition lines
                current_lang = ""
                current_pos = "unknown"
                pos_defs: dict[str, list[str]] = collections.defaultdict(list)
                for raw_line in text.splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    m_h = re.match(r"^(={2,4})\s*([^=]+?)\s*\1\s*$", line)
                    if m_h:
                        level = len(m_h.group(1))
                        heading = normalize_urdu(m_h.group(2).strip(), normalize_arabic_heh=True)
                        if level == 2:
                            current_lang = heading
                            current_pos = "unknown"
                        else:
                            if heading in URDU_POS_MAP:
                                current_pos = URDU_POS_MAP[heading]
                            elif heading == "اردو":
                                current_lang = "اردو"
                        continue

                    # Skip sections for non-English/non-Urdu languages
                    if current_lang and current_lang not in ("انگریزی", "اردو"):
                        continue

                    if line.startswith("#") and not line.startswith("#*") and not line.startswith("#:"):
                        cleaned = clean_wikitext_line(line)
                        if len(cleaned) >= 2 and has_urdu_script(cleaned):
                            pos_defs[current_pos].append(cleaned)
                    elif current_lang == "اردو" and line.startswith("*"):
                        cleaned = clean_wikitext_line(line)
                        if len(cleaned) >= 3 and has_urdu_script(cleaned):
                            pos_defs[current_pos].append(cleaned)

                en_word = clean_plain_text(title)
                for pos_key, defs in pos_defs.items():
                    defs = dedupe_preserve_order(defs)
                    if not defs:
                        continue
                    dedupe_k = (en_word.lower(), pos_key)
                    if dedupe_k in seen_en:
                        continue
                    seen_en.add(dedupe_k)
                    en_ur_rows.append(
                        {
                            "english_word": en_word,
                            "pos": pos_key,
                            "urdu_definitions": defs,
                            "source": "urwiktionary",
                        }
                    )

            # Case 2: Native Urdu -> Urdu entries
            elif has_urdu_script(title) and "/" not in title and ":" not in title:
                ur_head = strip_diacritics(normalize_urdu(title, normalize_arabic_heh=True))
                if not ur_head or len(ur_head) > 100 or ur_head in seen_ur or ur_head in SKIP_UR_TITLES:
                    continue

                defs: list[str] = []
                roman_hint = ""
                detected_pos = "unknown"
                in_skip_section = False
                in_roman_section = False

                lines = text.splitlines()
                has_numbered_prose = False
                for raw_line in lines:
                    line = raw_line.strip()
                    if not line:
                        continue
                    m_h = re.match(r"^(={2,4})\s*([^=]+?)\s*\1\s*$", line)
                    if m_h:
                        heading = normalize_urdu(m_h.group(2).strip(), normalize_arabic_heh=True)
                        in_roman_section = heading in ("رومن", "رومن اردو", "تلفظ")
                        in_skip_section = heading in (
                            "حوالہ جات",
                            "مزید دیکھیں",
                            "مزید دیکھیے",
                            "تراجم",
                            "بیرونی روابط",
                            "متبادلات",
                            "مترادفات",
                            "مرکبات",
                        )
                        if heading in URDU_POS_MAP and detected_pos == "unknown":
                            detected_pos = URDU_POS_MAP[heading]
                        continue

                    if in_skip_section:
                        continue

                    if in_roman_section and re.match(r"^[A-Za-z][A-Za-z0-9 '\-]{0,60}$", line):
                        if not roman_hint:
                            roman_hint = clean_plain_text(line)
                        continue

                    if line.startswith("#") and not line.startswith("#*") and not line.startswith("#:"):
                        cleaned = clean_wikitext_line(line)
                        if len(cleaned) >= 2 and has_urdu_script(cleaned):
                            defs.append(cleaned)
                    elif "(1)" in line or "(١)" in line or "(۱)" in line:
                        # Classic Urdu Wiktionary dictionary format: '''پانی''' - (ہندی؛ اسم؛ مذکر) (1) ... (2) ...
                        cleaned_block = clean_wikitext_line(line)
                        if "اسم" in cleaned_block and detected_pos == "unknown":
                            detected_pos = "noun"
                        elif "صفت" in cleaned_block and detected_pos == "unknown":
                            detected_pos = "adj"
                        elif "فعل" in cleaned_block and detected_pos == "unknown":
                            detected_pos = "verb"
                        parts = NUMBERED_SENSE_RE.split(cleaned_block)
                        # parts[0] is header/metadata; parts[1:] are numbered senses
                        for p in parts[1:]:
                            p = p.strip(" ،,؛;.-")
                            if len(p) >= 2 and has_urdu_script(p):
                                defs.append(p)
                                has_numbered_prose = True

                # Fallback for single-paragraph native Urdu definitions without '#' or '(1)'
                if not defs and not has_numbered_prose:
                    plain_all = clean_wikitext_line(
                        "\n".join(
                            line
                            for line in lines
                            if not line.strip().startswith(("[[زمرہ:", "[[Category:", "==", "{{", "[["))
                        )
                    )
                    # Strip leading headword echo
                    if plain_all.startswith(ur_head):
                        plain_all = plain_all[len(ur_head) :].lstrip(" :-–—،؛")
                    if 8 <= len(plain_all) <= 1500 and has_urdu_script(plain_all):
                        defs.append(plain_all)

                defs = dedupe_preserve_order(defs)
                if defs:
                    seen_ur.add(ur_head)
                    ur_ur_rows.append(
                        {
                            "word": ur_head,
                            "pos": detected_pos,
                            "romanization": roman_hint,
                            "urdu_definitions": defs,
                            "source": "urwiktionary",
                        }
                    )

    return en_ur_rows, ur_ur_rows


# --- Explicit Apache Arrow Schemas ---
SCHEMAS: dict[str, pa.Schema] = {
    "lexicon": pa.schema(
        [
            ("word", pa.string()),
            ("diacritized_word", pa.string()),
            ("romanization", pa.string()),
            ("romanizations", pa.list_(pa.string())),
            ("devanagari", pa.string()),
            ("pos", pa.string()),
            ("ipa", pa.list_(pa.string())),
            ("definitions", pa.list_(pa.string())),
            (
                "examples",
                pa.list_(
                    pa.struct(
                        [
                            ("urdu", pa.string()),
                            ("roman", pa.string()),
                            ("english", pa.string()),
                        ]
                    )
                ),
            ),
            ("synonyms", pa.list_(pa.string())),
            ("antonyms", pa.list_(pa.string())),
            ("etymology_text", pa.string()),
            ("origin_codes", pa.list_(pa.string())),
            ("origin_languages", pa.list_(pa.string())),
            ("origin_families", pa.list_(pa.string())),
            ("categories", pa.list_(pa.string())),
            ("source", pa.string()),
        ]
    ),
    "diacritization": pa.schema(
        [
            ("undiacritized", pa.string()),
            ("diacritized", pa.string()),
            ("pos", pa.string()),
            ("romanization", pa.string()),
            ("source_type", pa.string()),
            ("lemma", pa.string()),
            ("is_ambiguous", pa.bool_()),
        ]
    ),
    "transliteration": pa.schema(
        [
            ("urdu", pa.string()),
            ("urdu_diacritized", pa.string()),
            ("roman_urdu", pa.string()),
            ("devanagari", pa.string()),
            ("pos", pa.string()),
            ("source_type", pa.string()),
        ]
    ),
    "g2p": pa.schema(
        [
            ("word", pa.string()),
            ("diacritized_word", pa.string()),
            ("romanization", pa.string()),
            ("ipa", pa.string()),
            ("pos", pa.string()),
            ("dialect_tags", pa.list_(pa.string())),
        ]
    ),
    "inflections": pa.schema(
        [
            ("lemma", pa.string()),
            ("lemma_diacritized", pa.string()),
            ("pos", pa.string()),
            ("inflected_form", pa.string()),
            ("inflected_diacritized", pa.string()),
            ("romanization", pa.string()),
            ("tags", pa.list_(pa.string())),
        ]
    ),
    "etymology": pa.schema(
        [
            ("word", pa.string()),
            ("diacritized_word", pa.string()),
            ("romanization", pa.string()),
            ("pos", pa.string()),
            ("primary_origin_code", pa.string()),
            ("primary_origin_language", pa.string()),
            ("primary_origin_family", pa.string()),
            ("all_origin_codes", pa.list_(pa.string())),
            ("all_origin_languages", pa.list_(pa.string())),
            ("all_origin_families", pa.list_(pa.string())),
            ("etymology_relations", pa.list_(pa.string())),
            ("etymology_text", pa.string()),
        ]
    ),
    "en_ur_dictionary": pa.schema(
        [
            ("english_word", pa.string()),
            ("pos", pa.string()),
            ("urdu_definitions", pa.list_(pa.string())),
            ("source", pa.string()),
        ]
    ),
    "ur_ur_dictionary": pa.schema(
        [
            ("word", pa.string()),
            ("pos", pa.string()),
            ("romanization", pa.string()),
            ("urdu_definitions", pa.list_(pa.string())),
            ("source", pa.string()),
        ]
    ),
}

SPLIT_GROUP_KEYS: dict[str, str] = {
    "diacritization": "undiacritized",
    "transliteration": "urdu",
    "g2p": "word",
    "inflections": "lemma",
}


def write_parquet(rows: list[dict], schema: pa.Schema, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out_path, compression="zstd")
    return len(rows)


def build_all() -> dict:
    kaikki_path = RAW_DIR / "kaikki-urdu.jsonl"
    urwikt_path = RAW_DIR / "urwiktionary-latest-pages-articles.xml.bz2"
    if not kaikki_path.exists() or not urwikt_path.exists():
        raise FileNotFoundError("Raw dumps missing. Run scripts/download_sources.py first.")

    print("Parsing kaikki-urdu.jsonl ...")
    configs = parse_kaikki(kaikki_path)

    print("Parsing urwiktionary-latest-pages-articles.xml.bz2 ...")
    en_ur_rows, ur_ur_rows = parse_urwiktionary(urwikt_path)
    configs["en_ur_dictionary"] = en_ur_rows
    configs["ur_ur_dictionary"] = ur_ur_rows

    stats: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": 0,
        "configs": {},
    }

    for cfg_name, rows in configs.items():
        schema = SCHEMAS[cfg_name]
        cfg_dir = OUT_DIR / cfg_name
        cfg_stats: dict = {"total_rows": len(rows), "splits": {}}

        if cfg_name in SPLIT_GROUP_KEYS:
            group_col = SPLIT_GROUP_KEYS[cfg_name]
            buckets: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
            for r in rows:
                sp = assign_split(r[group_col])
                buckets[sp].append(r)
            for sp_name, sp_rows in buckets.items():
                out_file = cfg_dir / f"{sp_name}-00000-of-00001.parquet"
                count = write_parquet(sp_rows, schema, out_file)
                cfg_stats["splits"][sp_name] = {
                    "rows": count,
                    "bytes": out_file.stat().st_size,
                }
        else:
            out_file = cfg_dir / "train-00000-of-00001.parquet"
            count = write_parquet(rows, schema, out_file)
            cfg_stats["splits"]["train"] = {
                "rows": count,
                "bytes": out_file.stat().st_size,
            }

        stats["configs"][cfg_name] = cfg_stats
        stats["total_rows"] += len(rows)
        print(f"  [{cfg_name:18s}] {len(rows):7,d} rows -> {cfg_stats['splits']}")

    # Extra linguistic analytics for the Dataset Card
    etym_fams = collections.Counter(r["primary_origin_family"] for r in configs["etymology"])
    pos_dist = collections.Counter(r["pos"] for r in configs["lexicon"])
    ambig_count = sum(1 for r in configs["diacritization"] if r["is_ambiguous"])
    deva_count = sum(1 for r in configs["transliteration"] if r["devanagari"])

    stats["analytics"] = {
        "lexicon_pos_top10": pos_dist.most_common(10),
        "etymology_primary_families": etym_fams.most_common(12),
        "diacritization_ambiguous_rows": ambig_count,
        "diacritization_unique_undiacritized": len(
            set(r["undiacritized"] for r in configs["diacritization"])
        ),
        "transliteration_with_devanagari": deva_count,
        "g2p_unique_words": len(set(r["word"] for r in configs["g2p"])),
        "inflections_unique_lemmas": len(set(r["lemma"] for r in configs["inflections"])),
    }

    stats_path = ROOT_DIR / "stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTotal rows across 8 configs: {stats['total_rows']:,d}")
    print(f"Saved stats to {stats_path}")
    return stats


if __name__ == "__main__":
    build_all()
