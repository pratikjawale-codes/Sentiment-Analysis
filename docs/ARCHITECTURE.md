# Architecture Overview

## 1. Pipeline Flow

```text
Raw Text
  │
  ▼
clean_text()  ──► preserves negations, boosters ("so", "too"), contrast ("but"), & hyphenated terms
  │
  ├──► Lexicon Engine (analyze_sentiment)
  │      • Sentence-level split & 3-token lookback window
  │      • Handles negations ("not", "isn't", "never") & "not only" exception
  │      • Applies boosters & post-"but" contrast weighting
  │      • Outputs token-level attributions & tanh-calibrated confidence
  │
  ├──► ML Engine (TF-IDF + Logistic Regression)
  │      • Sublinear TF-IDF (1–2 n-grams, max 3,000 features)
  │      • Balanced Logistic Regression with Stratified K-Fold CV
  │      • Outputs class probabilities (positive / neutral / negative)
  │
  └──► Hybrid Combiner (analyze_with_model)
         • Blends lexicon & ML probabilities based on token signal strength
```

## 2. API Surface

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the Sentiment Studio web UI |
| `/health` | `GET` | Healthcheck (`{"status": "ok"}`) |
| `/model-info` | `GET` | Returns hold-out accuracy, CV accuracy, dataset size, and classes |
| `/predict` | `POST` | Single-text sentiment prediction (`text`, optional `mode`) |
| `/batch` | `POST` | Batch JSON array prediction (`texts`, optional `mode`) |
| `/batch-csv` | `POST` | Multipart CSV upload prediction (`file` with `text` column) |

## 3. Free-Tier Deployment Targets

- **Render (Free Web Service)**: Configured via `render.yaml` using `gunicorn app:app`.
- **Hugging Face Spaces (Docker SDK)**: Uses `Dockerfile` exposing port `7860` or `PORT`.
- **Local / Any Docker Host**: `docker build -t sentiment-studio . && docker run -p 5000:5000 sentiment-studio`.
