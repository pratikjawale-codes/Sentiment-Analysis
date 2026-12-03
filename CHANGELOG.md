# Changelog & Release Notes

All notable changes to **Sentiment Studio** are documented in this file.

## [1.0.0] - 2026-12-03

### Added
- **Hybrid Inference Engine**: Combines a negation- and booster-aware polarity lexicon with a TF-IDF + Logistic Regression classifier (`hybrid`, `lexicon`, and `ml` modes).
- **Token-Level Explainability**: Returns matched tokens with signed polarity contributions, negation flags, and booster flags.
- **Batch & CSV Scoring**: Added `POST /batch`, `POST /batch-csv`, CLI `--batch`, and a **Batch / CSV** tab in the web UI with downloadable CSV results.
- **Model Info Endpoint**: Added `GET /model-info` reporting dataset size, hold-out accuracy, and Stratified K-Fold cross-validation accuracy.
- **Expanded Sample Dataset**: Expanded `data/sample_tweets.csv` to 60 balanced samples (20 positive, 20 neutral, 20 negative).
- **Automated Test Suite**: Added `tests/test_sentiment.py` covering preprocessing, lexicon logic, ML training/inference, batching, and Flask API endpoints.
- **Free-Tier Deployment Configs**: Added `Dockerfile`, `Procfile`, `render.yaml`, `.dockerignore`, and `gunicorn` support.
- **Documentation & Licensing**: Added MIT `LICENSE`, `CHANGELOG.md`, `docs/ARCHITECTURE.md`, and upgraded `README.md`.

### Fixed
- Fixed `train_model()` crash on small datasets where `test_size` produced fewer samples than classes.
- Fixed `predict_text()` ignoring the trained `model_bundle` and falling back to the lexicon.
- Fixed `clean_text()` stripping hyphens (breaking `"on-time"`) and removing `"so"` as a stopword (breaking `"so"` booster).
- Calibrated lexicon confidence using `tanh` saturation so single weak terms no longer report `100%` confidence.

## [0.1.0] - Initial Release
- Basic Flask web interface (`app.py`), CLI (`sentiment_analysis.py`), and negation-aware lexicon prototype.
