"""Unit tests for IMDB tokenization, OOV bounds clamping, and sentiment validation."""

from __future__ import annotations

from src.predict import MAX_FEATURES, MAX_LEN, OOV_INDEX, encode_review, tokenize_text


def test_tokenize_strips_punctuation():
    tokens = tokenize_text("Great! Movie, really... it's 10/10.")
    assert "great" in tokens
    assert "movie" in tokens
    assert "great!" not in tokens


def test_encode_review_clamps_rare_words_to_oov():
    fake_vocab = {"great": 80, "rareword": 25000}
    padded, stats = encode_review("great! rareword unknownword", fake_vocab)
    assert padded.shape == (1, MAX_LEN)
    assert int(padded.max()) < MAX_FEATURES
    # Last 3 entries should be [83, 2, 2]
    assert padded[0, -3:].tolist() == [83, OOV_INDEX, OOV_INDEX]
    assert stats["known_tokens"] == 1
    assert stats["unknown_tokens"] == 2


def test_encode_review_truncates_long_text():
    fake_vocab = {"good": 49}
    long_text = " ".join(["good"] * 600)
    padded, stats = encode_review(long_text, fake_vocab)
    assert padded.shape == (1, MAX_LEN)
    assert stats["total_tokens"] == 600
    assert stats["truncated_tokens"] == 100


def test_encode_review_rejects_empty():
    try:
        encode_review("   !!!  ", {"good": 49})
    except ValueError:
        return
    raise AssertionError("Expected ValueError for empty review")
