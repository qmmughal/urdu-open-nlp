"""Zero-pickle standalone inference helper for qmmughal/urdu-etymology-classifier."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from scipy.sparse import spdiags
from sklearn.feature_extraction.text import TfidfVectorizer

DIACRIT_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
URDU_MAP = str.maketrans({"\u0643": "\u06A9", "\u064A": "\u06CC", "\u0649": "\u06CC", "\u0647": "\u06C1", "\u0640": ""})


def normalize_word(word: str) -> str:
    s = unicodedata.normalize("NFC", word or "").translate(URDU_MAP)
    s = DIACRIT_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


class UrduEtymologyClassifier:
    def __init__(self, model_dir: str | Path) -> None:
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.labels = json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))
        self.temperature = float(cfg.get("temperature", 1.0))

        w = np.load(model_dir / "weights.npz")
        self.coef = w["coef"].astype(np.float32)
        self.intercept = w["intercept"].astype(np.float32)
        idf = w["idf"].astype(np.float32)

        self.vec = TfidfVectorizer(
            vocabulary=vocab,
            analyzer="char_wb",
            ngram_range=tuple(cfg["ngram_range"]),
            sublinear_tf=cfg.get("sublinear_tf", True),
            dtype=np.float32,
        )
        self.vec.idf_ = idf
        n = len(idf)
        self.vec._tfidf._idf_diag = spdiags(idf, diags=0, m=n, n=n, format="csr")
        self.vec.fixed_vocabulary_ = True

    def predict(self, word: str, top_k: int = 5) -> list[dict[str, float | str]]:
        nw = normalize_word(word)
        if not nw:
            return []
        X = self.vec.transform([nw])
        logits = (X @ self.coef.T).ravel() + self.intercept
        scaled = logits * self.temperature
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)
        idx = np.argsort(probs)[::-1][:top_k]
        return [{"origin": self.labels[i], "score": float(probs[i])} for i in idx]
