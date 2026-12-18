# IMDB Movie Review Sentiment Analysis (SimpleRNN)

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://imdbmoviereview-r9ce5bjvncqgucus5hr5eq.streamlit.app/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

A production-structured **TensorFlow/Keras SimpleRNN** & **Streamlit** web application for classifying IMDB movie reviews as **Positive** or **Negative**.

**Live Demo:** https://imdbmoviereview-r9ce5bjvncqgucus5hr5eq.streamlit.app/

---

## Bugs & Security Issues Fixed

1. **Added missing `streamlit` & `pandas` to `requirements.txt`** (previously only listed `numpy` and `tensorflow`).
2. **Fixed vocabulary-bounds crash bug:** Rare words with `word_index[w] + 3 >= 10000` previously crashed `Embedding(input_dim=10000)` with `InvalidArgumentError`. Now punctuation is stripped and out-of-range IDs are safely clamped to OOV token `2`.
3. **Handled fixed `batch_shape=[1, 500]`:** The legacy HDF5 model was saved with batch size `1`; `predict_batch()` scores row-by-row safely, and `src/train.py` uses dynamic `Input(shape=(500,))`.
4. **Added `@st.cache_resource`:** The 15.8 MB model and IMDB `word_index` load once per session instead of on every button click.
5. **Security cleanup:** Removed leftover `.vscode/` configs and purged legacy malware commits from Git history.

---

## Model Overview

- **Dataset:** Keras IMDB Movie Reviews (25,000 train / 25,000 test)
- **Vocab Cap:** `10,000` tokens (`OOV = 2`, `INDEX_FROM = 3`)
- **Sequence Length:** `500` tokens (left-padded)
- **Architecture:** `Embedding(10000, 128)` → `SimpleRNN(128, relu)` → `Dense(1, sigmoid)`
- **Recorded Notebook Val Accuracy:** **~81.6%** (Epoch 8, `val_loss: 0.5727`)

---

## Project Structure

```text
Imdb_MovieReview/
├── main.py                      # Streamlit web app (Single Review + Batch CSV)
├── src/
│   ├── __init__.py
│   ├── predict.py               # Safe tokenizer, OOV clamping & batch scoring
│   └── train.py                 # Dynamic-batch SimpleRNN training CLI
├── artifacts/
│   └── simple_rnn_imdb.h5       # Trained SimpleRNN model (15.8 MB)
├── notebooks/
│   ├── 01_training.ipynb        # Original training notebook
│   └── 02_prediction.ipynb      # Inference notebook (paths updated)
├── tests/
│   └── test_predict.py          # Unit tests (tokenization, OOV clamp, truncation)
├── requirements.txt             # Pinned runtime dependencies
├── requirements-dev.txt         # Testing & notebook dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/SHAxSOURAV/Imdb_MovieReview.git
cd Imdb_MovieReview

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run main.py
```

---

## Retrain & Test

```bash
pip install -r requirements-dev.txt
python -m src.train --epochs 10 --batch-size 64
pytest -v
```

## License

Licensed under the [GNU General Public License v3.0](LICENSE).
