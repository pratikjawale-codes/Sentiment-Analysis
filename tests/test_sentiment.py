from __future__ import annotations

import io

from app import app
from src.sentiment_analysis.preprocessing import clean_text
from src.sentiment_analysis.train import (
    analyze_batch,
    analyze_sentiment,
    analyze_with_model,
    predict_text,
    train_model,
)


def test_clean_text_preserves_negation_boosters_and_hyphens():
    cleaned = clean_text("Isn't it so on-time? Check https://example.com @airline")
    assert "not" in cleaned.split()
    assert "so" in cleaned.split()
    assert "on-time" in cleaned.split()
    assert "example" not in cleaned
    assert "airline" not in cleaned


def test_lexicon_negation_and_not_only():
    negated = analyze_sentiment("The service was not good.")
    assert negated["sentiment"] == "negative"
    assert negated["tokens"][0]["negated"] is True

    not_only = analyze_sentiment("Not only was it smooth, it was also helpful.")
    assert not_only["sentiment"] == "positive"

    single_weak = analyze_sentiment("polite")
    assert single_weak["sentiment"] == "positive"
    assert single_weak["confidence"] < 100


def test_ml_model_training_and_predict_text():
    bundle = train_model()
    assert bundle["dataset_size"] >= 60
    assert 0.0 <= bundle["accuracy"] <= 1.0
    assert bundle["cv_accuracy"] is not None
    assert predict_text(bundle, "Amazing crew and smooth flight!") == "positive"
    assert predict_text(bundle, "Terrible delay and rude support.") == "negative"


def test_hybrid_and_batch_analysis():
    hybrid = analyze_with_model("Incredibly friendly staff and smooth boarding.", mode="hybrid")
    assert hybrid["sentiment"] == "positive"
    assert hybrid["engine"] == "hybrid"
    assert "probabilities" in hybrid

    batch = analyze_batch(
        [
            "Awesome experience from start to finish.",
            "Worst delay ever and broken seat.",
            "The package arrived today.",
        ],
        mode="hybrid",
    )
    assert batch["total"] == 3
    assert batch["counts"]["positive"] >= 1
    assert batch["counts"]["negative"] >= 1


def test_flask_endpoints():
    client = app.test_client()

    health = client.get("/health")
    assert health.status_code == 200
    assert health.get_json() == {"status": "ok"}

    info = client.get("/model-info")
    assert info.status_code == 200
    assert info.get_json()["dataset_size"] >= 60

    pred = client.post("/predict", json={"text": "Fantastic service and polite staff!", "mode": "hybrid"})
    assert pred.status_code == 200
    data = pred.get_json()
    assert data["sentiment"] == "positive"
    assert "probabilities" in data

    bad = client.post("/predict", json={"text": "   "})
    assert bad.status_code == 400

    batch_resp = client.post(
        "/batch",
        json={"texts": ["Great product!", "Horrible support."], "mode": "lexicon"},
    )
    assert batch_resp.status_code == 200
    assert batch_resp.get_json()["total"] == 2

    csv_bytes = io.BytesIO(b"text\nI love this app!\nTerrible crash.\n")
    csv_resp = client.post(
        "/batch-csv",
        data={"file": (csv_bytes, "reviews.csv"), "mode": "hybrid"},
        content_type="multipart/form-data",
    )
    assert csv_resp.status_code == 200
    assert csv_resp.get_json()["total"] == 2
