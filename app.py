"""Urdu Open NLP Suite — Interactive Hugging Face Space.

Explore qmmughal's open Urdu datasets and live Classical Urdu Author Attribution model:
  - qmmughal/urdu-open-lexicon
  - qmmughal/urdu-open-literature
  - qmmughal/urdu-wikipedia-2026-rag-sum
  - qmmughal/urdu-author-attribution
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from scipy.sparse import hstack, spdiags
from sklearn.feature_extraction.text import TfidfVectorizer

LEXICON_REPO = os.environ.get("LEXICON_REPO", "qmmughal/urdu-open-lexicon")
LITERATURE_REPO = os.environ.get("LITERATURE_REPO", "qmmughal/urdu-open-literature")
WIKI_REPO = os.environ.get("WIKI_REPO", "qmmughal/urdu-wikipedia-2026-rag-sum")
MODEL_REPO = os.environ.get("MODEL_REPO", "qmmughal/urdu-author-attribution")

BIDI_RE = re.compile(r"[\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
DIACRIT_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
TOKEN_RE = re.compile(r"[\u0600-\u06FF\u200C]+")
URDU_MAP = str.maketrans({"\u0643": "\u06A9", "\u064A": "\u06CC", "\u0649": "\u06CC", "\u0647": "\u06C1", "\u0640": ""})


def normalize_urdu(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = BIDI_RE.sub("", s).translate(URDU_MAP)
    return re.sub(r"[ \t]+", " ", s).strip()


def strip_diacritics(text: str) -> str:
    return DIACRIT_RE.sub("", normalize_urdu(text))


def _load_parquet_rows(repo_id: str, filename: str) -> list[dict]:
    path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    return pq.read_table(path).to_pylist()


@lru_cache(maxsize=1)
def get_lexicon_data():
    lex = _load_parquet_rows(LEXICON_REPO, "data/lexicon/train-00000-of-00001.parquet")
    en_ur = _load_parquet_rows(LEXICON_REPO, "data/en_ur_dictionary/train-00000-of-00001.parquet")

    # Build fast token lookup indices for diacritization + G2P across train/val/test
    diac_map: dict[str, list[dict]] = {}
    for sp in ("train", "validation", "test"):
        for r in _load_parquet_rows(LEXICON_REPO, f"data/diacritization/{sp}-00000-of-00001.parquet"):
            diac_map.setdefault(r["undiacritized"], []).append(r)

    g2p_map: dict[str, list[str]] = {}
    for sp in ("train", "validation", "test"):
        for r in _load_parquet_rows(LEXICON_REPO, f"data/g2p/{sp}-00000-of-00001.parquet"):
            g2p_map.setdefault(r["word"], []).append(r["ipa"])

    return lex, en_ur, diac_map, g2p_map


@lru_cache(maxsize=1)
def get_literature_data():
    poetry = _load_parquet_rows(LITERATURE_REPO, "data/poetry/train-00000-of-00001.parquet")
    quotes = _load_parquet_rows(LITERATURE_REPO, "data/quotes/train-00000-of-00001.parquet")
    author_counts: dict[str, int] = {}
    for p in poetry:
        if p["author"]:
            author_counts[p["author"]] = author_counts.get(p["author"], 0) + 1
    top_authors = ["All Authors"] + [
        a for a, _ in sorted(author_counts.items(), key=lambda x: x[1], reverse=True)[:40]
    ]
    return poetry, quotes, top_authors


@lru_cache(maxsize=1)
def get_wiki_data():
    try:
        passages = _load_parquet_rows(WIKI_REPO, "data/retrieval_passages/test-00000-of-00001.parquet")
        summaries = _load_parquet_rows(WIKI_REPO, "data/summarization/test-00000-of-00001.parquet")
        return passages, summaries
    except Exception:
        return [], []


def _build_tfidf(vocab: dict[str, int], idf: np.ndarray, **kwargs) -> TfidfVectorizer:
    vec = TfidfVectorizer(vocabulary=vocab, **kwargs)
    vec.idf_ = idf
    n = len(idf)
    vec._tfidf._idf_diag = spdiags(idf, diags=0, m=n, n=n, format="csr")
    vec.fixed_vocabulary_ = True
    return vec


@lru_cache(maxsize=1)
def get_author_model():
    cfg = json.loads(Path(hf_hub_download(MODEL_REPO, "config.json", repo_type="model")).read_text("utf-8"))
    vocab = json.loads(Path(hf_hub_download(MODEL_REPO, "vocab.json", repo_type="model")).read_text("utf-8"))
    labels = json.loads(Path(hf_hub_download(MODEL_REPO, "labels.json", repo_type="model")).read_text("utf-8"))
    w = np.load(hf_hub_download(MODEL_REPO, "weights.npz", repo_type="model"))
    char_vec = _build_tfidf(
        vocab["char_vocab"],
        w["char_idf"].astype(np.float32),
        analyzer="char_wb",
        ngram_range=tuple(cfg["char_ngram_range"]),
        sublinear_tf=cfg.get("sublinear_tf", True),
        dtype=np.float32,
    )
    word_vec = _build_tfidf(
        vocab["word_vocab"],
        w["word_idf"].astype(np.float32),
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=tuple(cfg["word_ngram_range"]),
        sublinear_tf=cfg.get("sublinear_tf", True),
        dtype=np.float32,
    )
    return (
        char_vec,
        word_vec,
        w["coef"].astype(np.float32),
        w["intercept"].astype(np.float32),
        labels,
        float(cfg.get("temperature", 1.0)),
    )


# --- Tab 1: Lexicon & Dictionary ---
def search_lexicon(query: str, mode: str) -> str:
    q = (query or "").strip()
    if not q:
        return "Enter an Urdu word (e.g. `کتاب`, `محبت`), Roman Urdu (`ishq`, `dil`), or English word (`freedom`, `book`)."

    lex, en_ur, _, _ = get_lexicon_data()
    q_ur = strip_diacritics(q)
    q_low = q.lower()

    results = []
    if mode == "English → Urdu Dictionary":
        exact = [r for r in en_ur if r["english_word"].lower() == q_low]
        partial = [r for r in en_ur if q_low in r["english_word"].lower() and r["english_word"].lower() != q_low]
        for r in (exact + partial)[:12]:
            defs = " ؛ ".join(r["urdu_definitions"][:4])
            results.append(
                f"### {r['english_word']} `{r['pos']}`\n"
                f"<div dir='rtl' class='urdu-text'>{defs}</div>\n"
            )
    else:
        exact = [
            r for r in lex
            if r["word"] == q_ur
            or r["romanization"].lower() == q_low
            or any(q_low == rm.lower() for rm in r["romanizations"])
        ]
        partial = [
            r for r in lex
            if r not in exact and (
                (q_ur and q_ur in r["word"])
                or q_low in r["romanization"].lower()
                or any(q_low in d.lower() for d in r["definitions"])
            )
        ]
        for r in (exact + partial)[:10]:
            head = r["diacritized_word"] or r["word"]
            ipa = ", ".join(r["ipa"][:2]) if r["ipa"] else "—"
            deva = r["devanagari"] or "—"
            fam = ", ".join(r["origin_families"]) if r["origin_families"] else "—"
            defs = "\n".join(f"- {d}" for d in r["definitions"][:4]) or "- *(No gloss)*"
            etym = f"\n**Etymology:** {r['etymology_text'][:220]}" if r["etymology_text"] else ""
            results.append(
                f"### <span dir='rtl' class='urdu-head'>{head}</span> (`{r['word']}`) · `{r['pos']}`\n"
                f"**Roman:** `{r['romanization'] or '—'}` | **IPA:** `{ipa}` | **Devanagari:** {deva} | **Origin:** {fam}\n\n"
                f"{defs}{etym}\n\n---"
            )

    if not results:
        return f"No entries found for `{q}`. Try another Urdu, Roman Urdu, or English term."
    return "\n".join(results)


# --- Tab 2: Diacritizer & G2P Annotator ---
def annotate_urdu_sentence(sentence: str):
    if not (sentence or "").strip():
        return "", []
    _, _, diac_map, g2p_map = get_lexicon_data()
    tokens = TOKEN_RE.findall(strip_diacritics(sentence))

    diac_words = []
    table_rows = []
    for tok in tokens:
        d_hits = diac_map.get(tok, [])
        g_hits = g2p_map.get(tok, [])
        if d_hits:
            best = next((h for h in d_hits if h["source_type"] == "headword"), d_hits[0])
            diac_words.append(best["diacritized"])
            all_forms = " / ".join(dict.fromkeys(h["diacritized"] for h in d_hits[:4]))
            roman = best["romanization"] or "—"
            ambig = "Yes (homograph)" if len(set(h["diacritized"] for h in d_hits)) > 1 else "No"
        else:
            diac_words.append(tok)
            all_forms = tok
            roman = "—"
            ambig = "OOV"
        ipa_str = " , ".join(dict.fromkeys(g_hits[:2])) if g_hits else "—"
        table_rows.append([tok, all_forms, roman, ipa_str, ambig])

    diacritized_preview = f"<div dir='rtl' class='urdu-poem'>{' '.join(diac_words)}</div>"
    return diacritized_preview, table_rows


# --- Tab 3: Live Author Attribution ---
def predict_author(text: str) -> dict[str, float]:
    norm = normalize_urdu(text)
    if not norm:
        return {}
    char_vec, word_vec, coef, intercept, labels, temp = get_author_model()
    X = hstack([char_vec.transform([norm]), word_vec.transform([norm])]).tocsr()
    logits = (X @ coef.T).ravel() + intercept
    scaled = logits * temp
    scaled = scaled - np.max(scaled)
    probs = np.exp(scaled)
    probs = probs / np.sum(probs)
    top_idx = np.argsort(probs)[::-1][:5]
    return {str(labels[i]): float(probs[i]) for i in top_idx}


# --- Tab 4: Literature & Quotes Explorer ---
def search_poetry(author: str, keyword: str) -> str:
    poetry, _, _ = get_literature_data()
    kw = strip_diacritics(keyword or "")
    matches = []
    for p in poetry:
        if author != "All Authors" and p["author"] != author:
            continue
        if kw and kw not in strip_diacritics(p["text"]) and kw not in strip_diacritics(p["title"]):
            continue
        matches.append(p)
        if len(matches) >= 6:
            break
    if not matches:
        return "No matching poems found. Try clearing the keyword or selecting another poet."
    blocks = []
    for p in matches:
        snippet = "\n".join(p["text"].splitlines()[:12])
        blocks.append(
            f"### {p['title']} — **{p['author'] or 'Unknown'}** ({p['word_count']} words)\n"
            f"<div dir='rtl' class='urdu-poem'>{snippet.replace(chr(10), '<br/>')}</div>\n"
            f"[Source]({p['url']}) · `{p['license_tag']}`\n\n---"
        )
    return "\n".join(blocks)


def search_quotes(keyword: str, proverbs_only: bool) -> str:
    _, quotes, _ = get_literature_data()
    kw = strip_diacritics(keyword or "")
    matches = []
    for q in quotes:
        if proverbs_only and not q["is_proverb"]:
            continue
        if kw and kw not in strip_diacritics(q["quote"]) and kw not in strip_diacritics(q["attribution"]):
            continue
        matches.append(q)
        if len(matches) >= 12:
            break
    if not matches:
        return "No matching quotes found."
    return "\n".join(
        f"> <div dir='rtl' class='urdu-text'>{q['quote']}</div>\n"
        f"— **{q['attribution']}** {'*(Proverb / ضرب المثل)*' if q['is_proverb'] else ''}\n"
        for q in matches
    )


# --- Tab 5: Urdu Wikipedia 2026 RAG & Summarization ---
def search_wiki(keyword: str, view: str) -> str:
    passages, summaries = get_wiki_data()
    if not passages and not summaries:
        return "Urdu Wikipedia 2026 dataset is syncing — please refresh shortly."
    kw = strip_diacritics(keyword or "")
    blocks = []
    if view == "Summarization Pairs (Body → Lead)":
        for r in summaries:
            if kw and kw not in strip_diacritics(r["title"]) and kw not in strip_diacritics(r["lead_summary"]):
                continue
            blocks.append(
                f"### <span dir='rtl'>{r['title']}</span> ({r['body_word_count']} → {r['summary_word_count']} words)\n"
                f"**Lead Summary:**\n<div dir='rtl' class='urdu-text'>{r['lead_summary']}</div>\n\n"
                f"**Article Body Excerpt:**\n<div dir='rtl' class='urdu-text'>{r['article_body'][:450]}…</div>\n"
                f"[Wikipedia]({r['url']})\n\n---"
            )
            if len(blocks) >= 5:
                break
    else:
        for r in passages:
            if kw and kw not in strip_diacritics(r["query"]) and kw not in strip_diacritics(r["passage"]):
                continue
            blocks.append(
                f"### <span dir='rtl'>{r['query']}</span> ({r['word_count']} words)\n"
                f"<div dir='rtl' class='urdu-text'>{r['passage'][:600]}</div>\n"
                f"[Wikipedia]({r['url']})\n\n---"
            )
            if len(blocks) >= 6:
                break
    return "\n".join(blocks) if blocks else f"No Urdu Wikipedia 2026 matches for `{keyword}`."


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600&family=Noto+Sans+Arabic:wght@400;600&display=swap');
.urdu-text {
    font-family: 'Noto Sans Arabic', 'Jameel Noori Nastaleeq', serif;
    font-size: 1.15rem;
    line-height: 2.0;
    text-align: right;
}
.urdu-head {
    font-family: 'Noto Sans Arabic', serif;
    font-size: 1.4rem;
}
.urdu-poem {
    font-family: 'Noto Nastaliq Urdu', 'Noto Sans Arabic', serif;
    font-size: 1.2rem;
    line-height: 2.5;
    text-align: right;
    padding: 12px 16px;
    border-radius: 10px;
    background: rgba(99, 102, 241, 0.06);
}
"""

# Warm author dropdown safely (fallback if offline during local lint)
try:
    _, _, INITIAL_AUTHORS = get_literature_data()
except Exception:
    INITIAL_AUTHORS = ["All Authors", "محمد اقبال", "مرزا غالب", "میر تقی میر"]

with gr.Blocks(title="Urdu Open NLP Suite") as demo:
    gr.Markdown(
        """
        # 🌙 Urdu Open NLP Suite (`qmmughal`)
        Interactive explorer & live model demo for three open-source Urdu datasets (**CC BY-SA 4.0**):
        - 📚 **[`urdu-open-lexicon`](https://huggingface.co/datasets/qmmughal/urdu-open-lexicon)** — 190,548 lexical, diacritization (Aerab), G2P (IPA), transliteration, inflection & dictionary rows
        - 📜 **[`urdu-open-literature`](https://huggingface.co/datasets/qmmughal/urdu-open-literature)** — 6.48M words of classical Urdu poetry, prose, quotes & 150-author benchmark
        - 🌐 **[`urdu-wikipedia-2026-rag-sum`](https://huggingface.co/datasets/qmmughal/urdu-wikipedia-2026-rag-sum)** — Dec 2026 Urdu Wikipedia retrieval passages & abstractive summarization pairs
        - 🤖 **[`urdu-author-attribution`](https://huggingface.co/qmmughal/urdu-author-attribution)** — 150-class Classical Urdu literary author attribution classifier
        """
    )

    with gr.Tab("🎭 Author Attribution (Live Model)"):
        gr.Markdown("Paste any classical Urdu couplet, ghazal, or prose excerpt to predict its author across **150 classical Urdu writers**.")
        aa_in = gr.Textbox(
            label="Urdu Poetry or Prose",
            lines=4,
            rtl=True,
            value="ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے\nبہت نکلے مرے ارمان لیکن پھر بھی کم نکلے",
        )
        aa_btn = gr.Button("Predict Classical Urdu Author", variant="primary")
        aa_out = gr.Label(label="Top-5 Predicted Authors", num_top_classes=5)
        gr.Examples(
            examples=[
                ["ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے\nبہت نکلے مرے ارمان لیکن پھر بھی کم نکلے"],
                ["خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے\nخدا بندے سے خود پوچھے بتا تیری رضا کیا ہے"],
                ["پتا پتا بوٹا بوٹا حال ہمارا جانے ہے\nجانے نہ جانے گل ہی نہ جانے باغ تو سارا جانے ہے"],
                ["دلِ ناداں تجھے ہوا کیا ہے\nآخر اس درد کی دوا کیا ہے"],
            ],
            inputs=aa_in,
        )
        aa_btn.click(predict_author, inputs=aa_in, outputs=aa_out)

    with gr.Tab("📖 Urdu Lexicon & Dictionary"):
        with gr.Row():
            lex_q = gr.Textbox(label="Search (Urdu, Roman Urdu, or English)", value="کتاب", scale=3)
            lex_mode = gr.Radio(
                ["Urdu Open Lexicon", "English → Urdu Dictionary"],
                value="Urdu Open Lexicon",
                label="Source",
                scale=2,
            )
        lex_btn = gr.Button("Search Lexicon", variant="primary")
        lex_out = gr.Markdown()
        lex_btn.click(search_lexicon, inputs=[lex_q, lex_mode], outputs=lex_out)
        lex_q.submit(search_lexicon, inputs=[lex_q, lex_mode], outputs=lex_out)

    with gr.Tab("✨ Aerab Diacritizer & IPA (G2P)"):
        gr.Markdown("Lexicon-grounded Urdu diacritic (اعراب) restoration, Romanization, IPA pronunciation & homograph ambiguity detection.")
        diac_in = gr.Textbox(label="Urdu Text", rtl=True, value="کیا آپ نے نئی کتاب پڑھی ہے")
        diac_btn = gr.Button("Annotate Aerab & IPA", variant="primary")
        diac_preview = gr.HTML(label="Diacritized Preview")
        diac_table = gr.Dataframe(
            headers=["Urdu Token", "Diacritized (Aerab)", "Roman Urdu", "IPA (G2P)", "Ambiguous?"],
            interactive=False,
        )
        diac_btn.click(annotate_urdu_sentence, inputs=diac_in, outputs=[diac_preview, diac_table])

    with gr.Tab("📜 Classical Literature & Quotes"):
        with gr.Row():
            poet_dd = gr.Dropdown(choices=INITIAL_AUTHORS, value="مرزا غالب" if "مرزا غالب" in INITIAL_AUTHORS else "All Authors", label="Poet / Author")
            poem_kw = gr.Textbox(label="Keyword Filter (Urdu)", placeholder="دل، عشق، وطن...")
        poem_btn = gr.Button("Explore Poetry", variant="primary")
        poem_out = gr.Markdown()
        poem_btn.click(search_poetry, inputs=[poet_dd, poem_kw], outputs=poem_out)

        gr.Markdown("### 💬 Urdu Quotes & Proverbs (Wikiquote)")
        with gr.Row():
            q_kw = gr.Textbox(label="Search Quotes / Attribution", placeholder="اقبال، علم، محبت...")
            q_prov = gr.Checkbox(label="Proverbs Only (ضرب الامثال)", value=False)
        q_btn = gr.Button("Search Quotes")
        q_out = gr.Markdown()
        q_btn.click(search_quotes, inputs=[q_kw, q_prov], outputs=q_out)

    with gr.Tab("🌐 Urdu Wikipedia 2026 RAG & Summarization"):
        with gr.Row():
            w_kw = gr.Textbox(label="Search Urdu Wikipedia 2026 (test split)", value="پاکستان", scale=3)
            w_view = gr.Radio(
                ["RAG Retrieval Passages", "Summarization Pairs (Body → Lead)"],
                value="RAG Retrieval Passages",
                label="Config",
                scale=2,
            )
        w_btn = gr.Button("Search Wikipedia 2026", variant="primary")
        w_out = gr.Markdown()
        w_btn.click(search_wiki, inputs=[w_kw, w_view], outputs=w_out)

if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS, theme=gr.themes.Soft())
