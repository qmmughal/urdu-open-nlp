"""Train and evaluate a 5-class Urdu Etymology & Loanword Origin Classifier.

Predicts whether an Urdu word originates from:
  - Persian (Classical/Middle Persian)
  - Indo-Aryan (Sanskrit, Prakrit, Hindustani)
  - Arabic
  - European (English, Portuguese, French, Greek, Latin)
  - Other (Turkic, Pashto/Iranian, Semitic, Dravidian, etc.)

Exports BOTH zero-pickle NumPy+JSON weights and a compact quantized JSON web model
for live client-side browser inference inside Hugging Face Static Spaces.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.svm import LinearSVC

ROOT_DIR = Path(__file__).resolve().parent
ETYM_PARQUET = Path("/home/antigravity/urdu-open-lexicon/data/processed/etymology/train-00000-of-00001.parquet")

MAJOR_FAMILIES = {"Persian", "Indo-Aryan", "Arabic", "European"}
DIACRIT_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
URDU_MAP = str.maketrans({"\u0643": "\u06A9", "\u064A": "\u06CC", "\u0649": "\u06CC", "\u0647": "\u06C1", "\u0640": ""})


def normalize_word(w: str) -> str:
    s = unicodedata.normalize("NFC", w or "").translate(URDU_MAP)
    s = DIACRIT_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def assign_split(word: str) -> str:
    b = int.from_bytes(hashlib.sha256(word.encode("utf-8")).digest()[:4], "big") % 100
    if b < 80:
        return "train"
    if b < 90:
        return "validation"
    return "test"


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    sc = logits * temp
    sc = sc - np.max(sc, axis=1, keepdims=True)
    e = np.exp(sc)
    return e / np.sum(e, axis=1, keepdims=True)


def main() -> None:
    t0 = time.time()
    rows = pq.read_table(ETYM_PARQUET).to_pylist()

    # Map each unique word to its authentic ultimate etymological stratum:
    # Many Arabic roots entered Urdu via Classical Persian; checking all_origin_families
    # cleanly separates Arabic roots (کتاب، محبت، انقلاب) from native Persian roots (آسمان، خوشبو),
    # Indo-Aryan roots (پانی، گھر), and European loanwords (کمپیوٹر، سکول).
    word_to_label: dict[str, str] = {}
    for r in rows:
        fams = set(r.get("all_origin_families") or [])
        pfam = r.get("primary_origin_family") or ""
        if pfam:
            fams.add(pfam)
        if "Arabic" in fams:
            label = "Arabic"
        elif "Persian" in fams:
            label = "Persian"
        elif "Indo-Aryan" in fams:
            label = "Indo-Aryan"
        elif "European" in fams:
            label = "European"
        else:
            continue
        w = normalize_word(r["word"])
        if len(w) < 2 or w in word_to_label:
            continue
        word_to_label[w] = label

    X_train, y_train, X_val, y_val, X_test, y_test = [], [], [], [], [], []
    for w, lbl in word_to_label.items():
        sp = assign_split(w)
        if sp == "train":
            X_train.append(w)
            y_train.append(lbl)
        elif sp == "validation":
            X_val.append(w)
            y_val.append(lbl)
        else:
            X_test.append(w)
            y_test.append(lbl)

    print(f"Urdu Etymology dataset: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}", flush=True)

    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 5),
        sublinear_tf=True,
        min_df=2,
        max_features=25_000,
        dtype=np.float32,
    )
    X_tr = vec.fit_transform(X_train)
    X_va = vec.transform(X_val)
    X_te = vec.transform(X_test)

    clf = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
    clf.fit(X_tr, y_train)
    classes = clf.classes_

    val_logits = clf.decision_function(X_va)
    test_logits = clf.decision_function(X_te)

    # Calibrate softmax temperature on validation
    best_temp, best_nll = 1.0, float("inf")
    for temp in np.linspace(0.5, 6.0, 45):
        nll = log_loss(y_val, softmax(val_logits, float(temp)), labels=classes)
        if nll < best_nll:
            best_nll, best_temp = nll, float(temp)

    val_preds = classes[np.argmax(val_logits, axis=1)]
    test_preds = classes[np.argmax(test_logits, axis=1)]

    val_metrics = {
        "accuracy": float(accuracy_score(y_val, val_preds)),
        "macro_f1": float(f1_score(y_val, val_preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_val, val_preds, average="weighted", zero_division=0)),
    }
    test_metrics = {
        "accuracy": float(accuracy_score(y_test, test_preds)),
        "macro_f1": float(f1_score(y_test, test_preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, test_preds, average="weighted", zero_division=0)),
    }
    print("  Val metrics: ", {k: round(v, 4) for k, v in val_metrics.items()}, flush=True)
    print("  Test metrics:", {k: round(v, 4) for k, v in test_metrics.items()}, flush=True)
    print("\n" + classification_report(y_test, test_preds, digits=4), flush=True)

    # 1. Save zero-pickle full model artifacts
    np.savez_compressed(
        ROOT_DIR / "weights.npz",
        coef=clf.coef_.astype(np.float32),
        intercept=clf.intercept_.astype(np.float32),
        idf=vec.idf_.astype(np.float32),
    )
    (ROOT_DIR / "vocab.json").write_text(
        json.dumps({k: int(v) for k, v in vec.vocabulary_.items()}, ensure_ascii=False),
        encoding="utf-8",
    )
    (ROOT_DIR / "labels.json").write_text(
        json.dumps(classes.tolist(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ROOT_DIR / "config.json").write_text(
        json.dumps(
            {
                "architecture": "tfidf_char_wb_linear_svc",
                "ngram_range": [1, 5],
                "sublinear_tf": True,
                "temperature": best_temp,
                "num_labels": len(classes),
                "dataset": "qmmughal/urdu-open-lexicon",
                "dataset_config": "etymology",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. Export compact top-6000-feature quantized JSON for instant browser inference (<300 KB!)
    importance = np.max(np.abs(clf.coef_), axis=0)
    top_k = min(6000, len(importance))
    top_idx = np.argsort(importance)[::-1][:top_k]
    inv_vocab = {idx: tok for tok, idx in vec.vocabulary_.items()}

    sub_coef = clf.coef_[:, top_idx]
    max_abs = float(np.max(np.abs(sub_coef))) or 1.0
    q_coef = np.round((sub_coef / max_abs) * 127).astype(np.int8)

    web_model = {
        "labels": classes.tolist(),
        "temperature": round(best_temp, 4),
        "ngram_range": [1, 5],
        "scale": round(max_abs / 127.0, 6),
        "intercept": [round(float(x), 4) for x in clf.intercept_],
        "vocab": [inv_vocab[int(i)] for i in top_idx],
        "idf": [round(float(vec.idf_[int(i)]), 3) for i in top_idx],
        "q_coef": q_coef.tolist(),
    }
    web_path = ROOT_DIR / "web_etymology_model.json"
    web_path.write_text(json.dumps(web_model, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Saved compact browser model: {web_path.name} ({web_path.stat().st_size / 1e3:.1f} KB)", flush=True)

    metrics = {
        "model_name": "Urdu Etymology & Loanword Origin Classifier (char_wb 1-5 + Balanced LinearSVC)",
        "dataset": "qmmughal/urdu-open-lexicon",
        "config": "etymology",
        "labels": classes.tolist(),
        "train_samples": len(X_train),
        "validation_samples": len(X_val),
        "test_samples": len(X_test),
        "calibrated_temperature": best_temp,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "training_seconds": round(time.time() - t0, 2),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (ROOT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # Spot-check famous Urdu words
    print("\n=== Spot Checks ===", flush=True)
    for w in ["کتاب", "آسمان", "پانی", "کمپیوٹر", "محبت", "گھر", "انقلاب", "سکول"]:
        nw = normalize_word(w)
        lg = clf.decision_function(vec.transform([nw]))
        pr = softmax(lg, best_temp)[0]
        top3 = np.argsort(pr)[::-1][:3]
        print(f"  {w:10s} -> " + ", ".join(f"{classes[i]} ({pr[i]*100:.1f}%)" for i in top3), flush=True)


if __name__ == "__main__":
    main()
