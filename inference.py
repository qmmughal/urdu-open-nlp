"""Zero-pickle standalone inference helper for qmmughal/urdu-author-attribution."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

BIDI_RE = re.compile(r"[\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
HSPACE_RE = re.compile(r"[ \t\u00A0]+")
URDU_MAP = str.maketrans(
    {"\u0643": "\u06A9", "\u064A": "\u06CC", "\u0649": "\u06CC", "\u0647": "\u06C1", "\u0640": ""}
)


def normalize_urdu(text: str) -> str:
    lines = text.replace("\r\n", "\n").split("\n")
    out = []
    for ln in lines:
        s = unicodedata.normalize("NFC", ln)
        s = BIDI_RE.sub("", s).translate(URDU_MAP)
        out.append(HSPACE_RE.sub(" ", s).strip())
    return "\n".join(out).strip()


def _reconstruct_tfidf(vocab: dict[str, int], idf: np.ndarray, **kwargs) -> TfidfVectorizer:
    vec = TfidfVectorizer(vocabulary=vocab, **kwargs)
    vec.idf_ = idf
    # Ensure internal _tfidf transformer is initialized for transform()
    vec._tfidf._idf_diag = None
    from scipy.sparse import spdiags

    n_features = len(idf)
    vec._tfidf._idf_diag = spdiags(idf, diags=0, m=n_features, n=n_features, format="csr")
    vec.fixed_vocabulary_ = True
    return vec


class UrduAuthorAttributor:
    """Fast, zero-pickle 150-class Classical Urdu Author Attribution predictor."""

    def __init__(self, model_dir: str | Path) -> None:
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.labels = json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))
        self.temperature = float(cfg.get("temperature", 1.0))

        w = np.load(model_dir / "weights.npz")
        self.coef = w["coef"].astype(np.float32)
        self.intercept = w["intercept"].astype(np.float32)

        self.char_vec = _reconstruct_tfidf(
            vocab["char_vocab"],
            w["char_idf"].astype(np.float32),
            analyzer="char_wb",
            ngram_range=tuple(cfg["char_ngram_range"]),
            sublinear_tf=cfg.get("sublinear_tf", True),
            dtype=np.float32,
        )
        self.word_vec = _reconstruct_tfidf(
            vocab["word_vocab"],
            w["word_idf"].astype(np.float32),
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=tuple(cfg["word_ngram_range"]),
            sublinear_tf=cfg.get("sublinear_tf", True),
            dtype=np.float32,
        )

    def predict(self, text: str, top_k: int = 5) -> list[dict[str, float | str]]:
        norm = normalize_urdu(text)
        if not norm:
            return []
        X = hstack([self.char_vec.transform([norm]), self.word_vec.transform([norm])]).tocsr()
        logits = (X @ self.coef.T).ravel() + self.intercept
        scaled = logits * self.temperature
        scaled = scaled - np.max(scaled)
        probs = np.exp(scaled)
        probs = probs / np.sum(probs)
        top_idx = np.argsort(probs)[::-1][:top_k]
        return [{"author": self.labels[i], "score": float(probs[i])} for i in top_idx]
