"""Reproducible training script for IMDB SimpleRNN sentiment analysis.

Improvements over the original notebook:
- Uses explicit ``Input(shape=(MAX_LEN,))`` so batch size is dynamic (``None``).
- Saves native ``artifacts/simple_rnn_imdb.keras`` and ``artifacts/metrics.json``.

Usage:
    python -m src.train --epochs 10 --batch-size 64
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from src.predict import ARTIFACTS_DIR, MAX_FEATURES, MAX_LEN


def train(
    artifacts_dir: Path = ARTIFACTS_DIR,
    epochs: int = 10,
    batch_size: int = 64,
) -> dict:
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.datasets import imdb
    from tensorflow.keras.layers import Dense, Embedding, Input, SimpleRNN
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.preprocessing import sequence

    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=MAX_FEATURES)
    x_train = sequence.pad_sequences(x_train, maxlen=MAX_LEN)
    x_test = sequence.pad_sequences(x_test, maxlen=MAX_LEN)

    model = Sequential(
        [
            Input(shape=(MAX_LEN,)),
            Embedding(MAX_FEATURES, 128),
            SimpleRNN(128, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    callbacks = [EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    metrics = {
        "model_format": "keras",
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "max_features": MAX_FEATURES,
        "max_len": MAX_LEN,
        "epochs_run": len(history.history["loss"]),
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(float(test_acc), 4),
    }

    model.save(artifacts_dir / "simple_rnn_imdb.keras")
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Saved artifacts to:", artifacts_dir)
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the IMDB SimpleRNN model.")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(artifacts_dir=args.artifacts, epochs=args.epochs, batch_size=args.batch_size)
