"""Train and evaluate a 150-class Classical Urdu Author Attribution model.

Architecture:
  - Character n-grams (char_wb 2-5, sublinear TF-IDF, up to 80k features)
  - Word n-grams (1-2, sublinear TF-IDF, up to 40k features)
  - Balanced LinearSVC + temperature-calibrated softmax probabilities (tuned on validation)

Serialization:
  - Pure safe NumPy (`weights.npz` in float16/float32) + JSON (`vocab.json`, `labels.json`, `config.json`)
  - Zero pickle, fast (<0.5s) load, immune to scikit-learn version drift.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from datasets import load_dataset
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, log_loss, top_k_accuracy_score
from sklearn.svm import LinearSVC

sys.path.insert(0, "/home/antigravity/urdu-open-literature/scripts")
from normalize import normalize_urdu_multiline

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path("/home/antigravity/urdu-open-literature/data/processed/author_attribution")


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits * temp
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def evaluate(logits: np.ndarray, y: list[str], classes: np.ndarray, temp: float) -> dict[str, float]:
    probs = softmax(logits, temp=temp)
    preds = classes[np.argmax(logits, axis=1)]
    return {
        "top1_accuracy": float(accuracy_score(y, preds)),
        "top3_accuracy": float(top_k_accuracy_score(y, probs, k=3, labels=classes)),
        "top5_accuracy": float(top_k_accuracy_score(y, probs, k=5, labels=classes)),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, preds, average="weighted", zero_division=0)),
    }


def main() -> None:
    t0 = time.time()
    print("Loading author_attribution splits ...", flush=True)
    ds = load_dataset(
        "parquet",
        data_files={
            "train": str(DATA_DIR / "train-00000-of-00001.parquet"),
            "validation": str(DATA_DIR / "validation-00000-of-00001.parquet"),
            "test": str(DATA_DIR / "test-00000-of-00001.parquet"),
        },
    )

    X_train = [normalize_urdu_multiline(t) for t in ds["train"]["text"]]
    y_train = list(ds["train"]["author"])
    X_val = [normalize_urdu_multiline(t) for t in ds["validation"]["text"]]
    y_val = list(ds["validation"]["author"])
    X_test = [normalize_urdu_multiline(t) for t in ds["test"]["text"]]
    y_test = list(ds["test"]["author"])

    print(f"Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}", flush=True)

    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        sublinear_tf=True,
        min_df=2,
        max_features=80_000,
        dtype=np.float32,
    )
    word_vec = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_features=40_000,
        dtype=np.float32,
    )

    print("Extracting TF-IDF features ...", flush=True)
    X_tr = hstack([char_vec.fit_transform(X_train), word_vec.fit_transform(X_train)]).tocsr()
    X_va = hstack([char_vec.transform(X_val), word_vec.transform(X_val)]).tocsr()
    X_te = hstack([char_vec.transform(X_test), word_vec.transform(X_test)]).tocsr()
    print(f"Feature matrix shape: {X_tr.shape}", flush=True)

    print("Fitting balanced LinearSVC (C=1.5) ...", flush=True)
    clf = LinearSVC(C=1.5, class_weight="balanced", random_state=42)
    clf.fit(X_tr, y_train)
    classes = clf.classes_

    val_logits = clf.decision_function(X_va)
    test_logits = clf.decision_function(X_te)

    # Calibrate softmax temperature on validation split by minimizing NLL
    best_temp = 1.0
    best_nll = float("inf")
    for temp in np.linspace(1.0, 12.0, 45):
        nll = log_loss(y_val, softmax(val_logits, temp=float(temp)), labels=classes)
        if nll < best_nll:
            best_nll = nll
            best_temp = float(temp)
    print(f"Calibrated softmax temperature: {best_temp:.2f} (val log_loss={best_nll:.4f})", flush=True)

    val_metrics = evaluate(val_logits, y_val, classes, best_temp)
    test_metrics = evaluate(test_logits, y_test, classes, best_temp)
    print("  Val metrics: ", {k: round(v, 4) for k, v in val_metrics.items()}, flush=True)
    print("  Test metrics:", {k: round(v, 4) for k, v in test_metrics.items()}, flush=True)

    # Save zero-pickle safe artifacts (compressed float16 weights + JSON vocab/config)
    weights_path = ROOT_DIR / "weights.npz"
    np.savez_compressed(
        weights_path,
        coef=clf.coef_.astype(np.float16),
        intercept=clf.intercept_.astype(np.float32),
        char_idf=char_vec.idf_.astype(np.float32),
        word_idf=word_vec.idf_.astype(np.float32),
    )
    (ROOT_DIR / "vocab.json").write_text(
        json.dumps(
            {
                "char_vocab": {k: int(v) for k, v in char_vec.vocabulary_.items()},
                "word_vocab": {k: int(v) for k, v in word_vec.vocabulary_.items()},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (ROOT_DIR / "labels.json").write_text(
        json.dumps(classes.tolist(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ROOT_DIR / "config.json").write_text(
        json.dumps(
            {
                "architecture": "tfidf_char_word_linear_svc",
                "num_labels": len(classes),
                "char_ngram_range": [2, 5],
                "word_ngram_range": [1, 2],
                "sublinear_tf": True,
                "temperature": best_temp,
                "c_param": 1.5,
                "dataset": "qmmughal/urdu-open-literature",
                "dataset_config": "author_attribution",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    metrics_payload = {
        "model_name": "TF-IDF (char_wb 2-5 + word 1-2) + Balanced LinearSVC (Temperature-Calibrated)",
        "dataset": "qmmughal/urdu-open-literature",
        "config": "author_attribution",
        "num_classes": len(classes),
        "num_features": int(X_tr.shape[1]),
        "train_samples": len(X_train),
        "validation_samples": len(X_val),
        "test_samples": len(X_test),
        "calibrated_temperature": best_temp,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "weights_size_bytes": weights_path.stat().st_size,
        "training_seconds": round(time.time() - t0, 2),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (ROOT_DIR / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"\nSaved weights.npz ({weights_path.stat().st_size / 1e6:.2f} MB) in {metrics_payload['training_seconds']}s!",
        flush=True,
    )

    # Verify round-trip via standalone inference.py
    from inference import UrduAuthorAttributor

    attributor = UrduAuthorAttributor(ROOT_DIR)
    samples = [
        ("Mirza Ghalib", "ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے\nبہت نکلے مرے ارمان لیکن پھر بھی کم نکلے"),
        ("Allama Iqbal", "خودی کو کر بلند اتنا کہ ہر تقدیر سے پہلے\nخدا بندے سے خود پوچھے بتا تیری رضا کیا ہے"),
        ("Mir Taqi Mir", "پتا پتا بوٹا بوٹا حال ہمارا جانے ہے\nجانے نہ جانے گل ہی نہ جانے باغ تو سارا جانے ہے"),
    ]
    print("\n=== Round-trip inference spot checks ===", flush=True)
    for expected, text in samples:
        preds = attributor.predict(text, top_k=3)
        preds_str = ", ".join(f"{p['author']} ({p['score']*100:.1f}%)" for p in preds)
        print(f"  Expected={expected:14s} -> {preds_str}", flush=True)


if __name__ == "__main__":
    main()
