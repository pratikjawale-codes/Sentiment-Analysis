<div align="center">

# ✳️ Sentiment Studio

**Hybrid Negation-Aware Lexicon + TF-IDF Logistic Regression Sentiment Analyzer**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0.3-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-5CE0B2?style=for-the-badge)](LICENSE)

*Analyze customer reviews, tweets, and feedback in real time with token-level explainability, calibrated confidence, and batch CSV scoring — running 100% locally or on free cloud tiers.*

</div>

---

## ✨ Key Features

- **3 Inference Engines**: Switch seamlessly between **Hybrid (Lexicon + ML)**, **Negation-Aware Lexicon**, and **TF-IDF + Logistic Regression**.
- **Linguistic Nuance Handling**: Preserves contractions (`isn't` → `is not`), negations (`not good`, `never helpful`), `"not only"` exceptions, boosters (`very`, `so`, `extremely`, `incredibly`), hyphenated terms (`on-time`), and post-`"but"` contrast clauses.
- **Token-Level Explainability**: Displays exact polarity tokens, their signed contributions, and negation/booster tags.
- **Batch & CSV Analysis**: Paste multiple lines or upload a `.csv` file, view aggregate sentiment distribution, and export scored results as CSV.
- **Model Telemetry**: Live `GET /model-info` endpoint reporting dataset size, hold-out accuracy, and Stratified K-Fold cross-validation accuracy.
- **Production & Free-Tier Ready**: Includes `gunicorn`, `Dockerfile`, `Procfile`, and `render.yaml` for $0 hosting.

---

## 🗂️ Project Structure

```text
sentiment analysis/
├── app.py                              # Flask web UI & REST API (Sentiment Studio)
├── sentiment_analysis.py               # CLI for training, evaluation, single & batch prediction
├── data/
│   └── sample_tweets.csv               # Balanced 60-sample dataset (pos / neu / neg)
├── src/sentiment_analysis/
│   ├── config.py                       # Paths & dataset configuration
│   ├── dataset.py                      # CSV loader with column auto-detection
│   ├── preprocessing.py                # Contraction, negation & hyphen-preserving cleaner
│   └── train.py                        # Lexicon engine, TF-IDF + LogReg, Hybrid & Batch API
├── tests/
│   └── test_sentiment.py               # Unit & Flask API integration tests
├── docs/
│   └── ARCHITECTURE.md                 # Pipeline & API architecture documentation
├── Dockerfile                          # Container image for Hugging Face Spaces / Docker
├── Procfile                            # WSGI start command
├── render.yaml                         # Render.com free-tier blueprint
├── CHANGELOG.md                        # Release notes
├── LICENSE                             # MIT License
├── pyproject.toml                      # Project metadata & dependencies
└── requirements.txt                    # Pinned production dependencies
```

---

## 🚀 Quick Start

### 1. Local Setup (with `uv` or `pip`)

```bash
# Using uv (recommended)
uv sync --dev
uv run python app.py

# Or using standard venv + pip
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
python app.py
```

Open **`http://127.0.0.1:5000`** in your browser.

### 2. CLI Usage

```bash
# Evaluate TF-IDF + Logistic Regression (hold-out + Stratified K-Fold CV)
uv run python sentiment_analysis.py --evaluate

# Predict a single text (hybrid | lexicon | ml)
uv run python sentiment_analysis.py --predict "The crew was not only polite, but incredibly helpful!" --mode hybrid

# Structured JSON output
uv run python sentiment_analysis.py --predict "The flight was delayed." --json

# Batch score a CSV or text file
uv run python sentiment_analysis.py --batch data/sample_tweets.csv --mode hybrid
```

### 3. Run Tests

```bash
uv run pytest -v
```

---

## 🌐 REST API

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Service health check |
| `/model-info` | `GET` | Dataset size, hold-out accuracy, and Stratified CV accuracy |
| `/predict` | `POST` | Single-text analysis (`{"text": "...", "mode": "hybrid"}`) |
| `/batch` | `POST` | Batch JSON analysis (`{"texts": ["..."], "mode": "hybrid"}`) |
| `/batch-csv` | `POST` | Multipart CSV upload (`file` with `text` column) |

**Example `POST /predict` response:**
```json
{
  "text": "I love this airline and the crew was amazing.",
  "sentiment": "positive",
  "score": 0.892,
  "confidence": 92,
  "engine": "hybrid",
  "probabilities": { "positive": 0.92, "neutral": 0.05, "negative": 0.03 },
  "tokens": [
    { "token": "love", "contribution": 2.5, "negated": false, "boosted": false },
    { "token": "amazing", "contribution": 2.5, "negated": false, "boosted": false }
  ]
}
```

---

## ☁️ Free-Cost Deployment ($0)

1. **Render (Free Web Service)**: Connect your GitHub repo and deploy directly using the included [`render.yaml`](render.yaml).
2. **Hugging Face Spaces (Docker SDK)**: Create a new Docker Space and push this folder — [`Dockerfile`](Dockerfile) binds to `PORT=7860` automatically.
3. **Docker (Any Host)**:
   ```bash
   docker build -t sentiment-studio .
   docker run -p 5000:5000 -e PORT=5000 sentiment-studio
   ```

---

## 📜 Release Notes & Docs

- See [CHANGELOG.md](CHANGELOG.md) for release notes.
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for pipeline details.

---

## 👤 Author

**Pratik Jawale**  
GitHub: [@pratikjawale-codes](https://github.com/pratikjawale-codes)

Licensed under the [MIT License](LICENSE).
