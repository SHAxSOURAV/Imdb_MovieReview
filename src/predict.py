"""Preprocessing and inference helpers for IMDB SimpleRNN sentiment analysis.

Fixes bugs present in the original app:
- Strips punctuation before word lookup (so ``"great!"`` matches ``"great"``).
- Clamps token IDs to ``[0, MAX_FEATURES - 1]`` (maps rare words to OOV index 2),
  preventing ``InvalidArgumentError`` crashes on Embedding(input_dim=10000).
- Safely handles legacy models saved with fixed ``batch_shape=[1, 500]``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MAX_FEATURES = 10000
MAX_LEN = 500
INDEX_FROM = 3
OOV_INDEX = 2


def tokenize_text(text: str) -> list[str]:
    """Lowercase and extract clean alphabetic/apostrophe tokens."""
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", str(text or "").lower())
    return [tok for tok in cleaned.split() if tok]


def encode_review(
    text: str,
    word_index: dict[str, int],
    max_features: int = MAX_FEATURES,
    max_len: int = MAX_LEN,
) -> tuple[Any, dict[str, int]]:
    """Encode a raw movie review into a padded (1, max_len) int32 array + token stats."""
    import numpy as np

    tokens = tokenize_text(text)
    if not tokens:
        raise ValueError("Please enter a movie review with at least one word.")

    encoded: list[int] = []
    known = 0
    oov = 0
    for word in tokens:
        raw_idx = word_index.get(word)
        if raw_idx is None:
            encoded.append(OOV_INDEX)
            oov += 1
        else:
            shifted = int(raw_idx) + INDEX_FROM
            if shifted >= max_features:
                encoded.append(OOV_INDEX)
                oov += 1
            else:
                encoded.append(shifted)
                known += 1

    # Keep the most recent max_len tokens and left-pad with 0 (matching Keras default)
    encoded = encoded[-max_len:]
    padded = np.zeros((1, max_len), dtype=np.int32)
    padded[0, max_len - len(encoded) :] = encoded

    stats = {
        "total_tokens": len(tokens),
        "known_tokens": known,
        "unknown_tokens": oov,
        "truncated_tokens": max(0, len(tokens) - max_len),
    }
    return padded, stats


def load_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Load the best available model, IMDB word_index, and optional metrics."""
    import tensorflow as tf
    from tensorflow.keras.datasets import imdb

    artifacts_dir = Path(artifacts_dir)
    metrics_path = artifacts_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

    keras_path = artifacts_dir / "simple_rnn_imdb.keras"
    h5_path = artifacts_dir / "simple_rnn_imdb.h5"

    if keras_path.exists():
        model = tf.keras.models.load_model(keras_path, compile=False)
        mode = "keras"
    elif h5_path.exists():
        model = tf.keras.models.load_model(h5_path, compile=False)
        mode = "legacy_h5"
    else:
        raise FileNotFoundError(
            f"Model weights not found in {artifacts_dir}. Run `python -m src.train`."
        )

    word_index = {str(k): int(v) for k, v in imdb.get_word_index().items()}
    return {
        "mode": mode,
        "model": model,
        "word_index": word_index,
        "max_features": MAX_FEATURES,
        "max_len": MAX_LEN,
        "metrics": metrics,
    }


def predict_sentiment(
    review: str,
    bundle: dict[str, Any],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Predict sentiment score & label for a single movie review."""
    padded, stats = encode_review(
        review,
        bundle["word_index"],
        max_features=bundle["max_features"],
        max_len=bundle["max_len"],
    )
    score = float(bundle["model"].predict(padded, verbose=0)[0][0])
    score = min(max(score, 0.0), 1.0)
    is_positive = score >= threshold
    confidence = score if is_positive else (1.0 - score)

    return {
        "sentiment": "Positive" if is_positive else "Negative",
        "is_positive": is_positive,
        "score": round(score, 4),
        "score_pct": round(score * 100.0, 1),
        "confidence_pct": round(confidence * 100.0, 1),
        **stats,
    }


def predict_batch(
    df: Any,
    bundle: dict[str, Any],
    column: str = "review",
    threshold: float = 0.5,
) -> Any:
    """Score a DataFrame of reviews safely (row-by-row for fixed batch_shape=[1, 500])."""
    if column not in df.columns:
        raise ValueError(f"Missing required column: '{column}'")

    sentiments: list[str] = []
    scores: list[float] = []
    pcts: list[float] = []
    for raw in df[column].fillna(""):
        text = str(raw).strip()
        if not text:
            sentiments.append("Empty")
            scores.append(0.0)
            pcts.append(0.0)
            continue
        res = predict_sentiment(text, bundle, threshold=threshold)
        sentiments.append(res["sentiment"])
        scores.append(res["score"])
        pcts.append(res["score_pct"])

    out = df.copy()
    out["sentiment_score"] = scores
    out["positive_pct"] = pcts
    out["prediction"] = sentiments
    return out
