from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .dataset import load_training_data
from .preprocessing import clean_text

_POLARITY: dict[str, float] = {
    "amazing": 2.5, "awesome": 2.5, "best": 2.2, "beautiful": 2.0, "brilliant": 2.5,
    "delightful": 2.0, "excellent": 2.5, "fantastic": 2.5, "friendly": 1.6, "glad": 1.5,
    "good": 1.5, "great": 2.0, "happy": 2.0, "helpful": 1.6, "impressive": 2.0,
    "love": 2.5, "lovely": 2.0, "perfect": 2.5, "polite": 1.2, "quick": 1.2,
    "quickly": 1.2, "recommend": 1.6, "smooth": 1.5, "thank": 1.2, "thanks": 1.2,
    "wonderful": 2.5, "enjoyable": 1.6, "comfortable": 1.3, "on-time": 1.3,
    "easy": 1.2, "effortless": 1.6, "win": 1.2, "kind": 1.5, "reliable": 1.5,
    "attentive": 1.5, "intuitive": 1.5, "clear": 1.1, "fine": 0.6, "okay": 0.4,
    "bad": -1.8, "awful": -2.5, "annoyed": -1.8, "annoying": -1.8, "boring": -1.5,
    "broken": -2.0, "cancelled": -1.6, "cancel": -1.5, "confusing": -1.5,
    "crashing": -2.2, "damaged": -2.0, "delay": -1.5, "delayed": -1.8,
    "disappointed": -2.0, "disgusting": -2.5, "fail": -2.0, "frustrating": -2.0,
    "hate": -2.5, "horrible": -2.5, "late": -1.5, "lost": -1.6, "missed": -1.5,
    "poor": -2.0, "poorly": -2.0, "problem": -1.5, "rude": -2.2, "ruined": -2.3,
    "slow": -1.4, "terrible": -2.5, "unhelpful": -2.0, "unacceptable": -2.5,
    "uncomfortable": -1.6, "unfriendly": -1.8, "unreliable": -1.8,
    "unresponsive": -1.8, "useless": -2.2, "wait": -1.0, "worst": -2.5,
    "wrong": -1.5, "mess": -1.5, "overpriced": -1.6, "dirty": -1.8, "cheap": -1.2,
}

_NEGATIONS = {
    "not", "no", "never", "neither", "nor", "hardly", "barely",
    "isnt", "wasnt", "werent", "arent", "dont", "doesnt", "didnt",
    "cant", "couldnt", "wont", "wouldnt",
}

_BOOSTERS: dict[str, float] = {
    "very": 1.4,
    "really": 1.4,
    "extremely": 1.8,
    "so": 1.3,
    "too": 1.25,
    "incredibly": 1.8,
    "truly": 1.4,
    "super": 1.5,
}


def analyze_sentiment(text: str) -> dict[str, Any]:
    """Run negation- and booster-aware lexicon sentiment analysis with token attribution."""
    total = 0.0
    magnitude = 0.0
    pos_total = 0.0
    neg_total = 0.0
    token_details: list[dict[str, Any]] = []
    all_tokens: list[str] = []

    for sentence in re.split(r"[.!?;]+", str(text)):
        tokens = clean_text(sentence).split()
        all_tokens.extend(tokens)
        for index, token in enumerate(tokens):
            base_value = _POLARITY.get(token, 0.0)
            if not base_value:
                continue

            previous = tokens[max(0, index - 3):index]
            if tokens[max(0, index - 2):index] == ["not", "only"]:
                previous = [word for word in previous if word != "not"]

            negated = any(word in _NEGATIONS for word in previous)
            value = -base_value if negated else base_value

            booster_mult = 1.0
            for word in previous:
                booster_mult *= _BOOSTERS.get(word, 1.0)
            value *= booster_mult

            # Contrast clause ("but ...") slightly amplifies post-contrast sentiment.
            if "but" in tokens[:index]:
                value *= 1.15

            total += value
            magnitude += abs(value)
            if value > 0:
                pos_total += value
            else:
                neg_total += abs(value)

            token_details.append(
                {
                    "token": token,
                    "contribution": round(value, 2),
                    "negated": negated,
                    "boosted": booster_mult > 1.0,
                }
            )

    # Normalized polarity in [-1, 1] and calibrated confidence in [0, 100].
    raw_ratio = total / magnitude if magnitude else 0.0
    # Saturating intensity factor ensures single weak words don't claim 100% confidence.
    intensity = math.tanh(abs(total) / 2.8)
    confidence = round(abs(raw_ratio) * intensity * 100) if magnitude else 50

    sentiment = (
        "positive" if raw_ratio > 0.12 else "negative" if raw_ratio < -0.12 else "neutral"
    )
    if sentiment == "neutral" and magnitude == 0:
        confidence = 55

    return {
        "sentiment": sentiment,
        "score": round(raw_ratio, 3),
        "confidence": min(99, max(1, confidence)),
        "positive_signal": round(pos_total, 2),
        "negative_signal": round(neg_total, 2),
        "tokens": token_details,
        "word_count": len(all_tokens),
        "engine": "lexicon",
    }


def train_model(dataset_path: str | None = None) -> dict[str, Any]:
    """Train and evaluate a TF-IDF + Logistic Regression sentiment classifier."""
    df = load_training_data(dataset_path)
    X = df["text"].apply(clean_text)
    y = df["label"]

    n_samples = len(df)
    n_classes = y.nunique()
    # Ensure test set has at least 1 sample per class when dataset is small.
    min_test_frac = n_classes / max(n_samples, 1)
    test_size = max(0.2, min(0.4, min_test_frac + 0.05))

    if n_samples >= n_classes * 2:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = X, X, y, y

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, C=1.5)
    model.fit(X_train_vec, y_train)
    predictions = model.predict(X_test_vec)
    accuracy = float(accuracy_score(y_test, predictions))
    report = classification_report(y_test, predictions, zero_division=0)

    cv_accuracy: float | None = None
    min_class_count = int(y.value_counts().min())
    if min_class_count >= 3:
        n_splits = min(5, min_class_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        X_all_cv = vectorizer.fit_transform(X)
        scores = cross_val_score(LogisticRegression(max_iter=1000, C=1.5), X_all_cv, y, cv=cv)
        cv_accuracy = float(scores.mean())

    X_all_vec = vectorizer.fit_transform(X)
    model.fit(X_all_vec, y)

    return {
        "vectorizer": vectorizer,
        "model": model,
        "accuracy": accuracy,
        "cv_accuracy": cv_accuracy,
        "report": report,
        "dataset_size": n_samples,
        "classes": list(model.classes_),
    }


@lru_cache(maxsize=1)
def get_cached_model() -> dict[str, Any]:
    """Lazily train and cache the default TF-IDF + Logistic Regression bundle."""
    return train_model()


def predict_text(model_bundle: dict[str, Any], text: str) -> str:
    """Predict sentiment label using the trained ML model bundle."""
    cleaned = clean_text(text)
    features = model_bundle["vectorizer"].transform([cleaned])
    return str(model_bundle["model"].predict(features)[0])


def analyze_with_model(text: str, mode: str = "hybrid") -> dict[str, Any]:
    """Analyze sentiment using 'lexicon', 'ml', or 'hybrid' (combined) engine."""
    mode = (mode or "hybrid").lower()
    lex = analyze_sentiment(text)
    if mode == "lexicon":
        return lex

    bundle = get_cached_model()
    cleaned = clean_text(text)
    features = bundle["vectorizer"].transform([cleaned])
    probs = bundle["model"].predict_proba(features)[0]
    classes = list(bundle["model"].classes_)
    prob_map = {str(cls): round(float(p), 4) for cls, p in zip(classes, probs)}

    ml_sentiment = max(prob_map, key=prob_map.get)  # type: ignore[arg-type]
    ml_conf = round(prob_map[ml_sentiment] * 100)
    ml_score = round(prob_map.get("positive", 0.0) - prob_map.get("negative", 0.0), 3)

    if mode == "ml":
        return {
            **lex,
            "sentiment": ml_sentiment,
            "score": ml_score,
            "confidence": ml_conf,
            "probabilities": prob_map,
            "engine": "ml",
        }

    # Hybrid: combine lexicon signal and ML probabilities.
    lex_probs = {
        "positive": max(0.0, lex["score"]) if lex["sentiment"] == "positive" else 0.1,
        "negative": max(0.0, -lex["score"]) if lex["sentiment"] == "negative" else 0.1,
        "neutral": 0.6 if lex["sentiment"] == "neutral" else 0.1,
    }
    lex_norm = sum(lex_probs.values()) or 1.0
    lex_probs = {k: v / lex_norm for k, v in lex_probs.items()}

    # Weight lexicon higher when strong lexicon tokens are present, otherwise ML.
    lex_weight = 0.65 if lex["tokens"] else 0.25
    ml_weight = 1.0 - lex_weight

    combined = {
        cls: round(lex_weight * lex_probs.get(cls, 0.0) + ml_weight * prob_map.get(cls, 0.0), 4)
        for cls in ("positive", "neutral", "negative")
    }
    norm = sum(combined.values()) or 1.0
    combined = {k: round(v / norm, 4) for k, v in combined.items()}

    final_sentiment = max(combined, key=combined.get)  # type: ignore[arg-type]
    final_score = round(combined["positive"] - combined["negative"], 3)
    final_conf = round(combined[final_sentiment] * 100)

    return {
        **lex,
        "sentiment": final_sentiment,
        "score": final_score,
        "confidence": min(99, max(1, final_conf)),
        "probabilities": combined,
        "engine": "hybrid",
    }


def analyze_batch(texts: list[str], mode: str = "hybrid") -> dict[str, Any]:
    """Analyze a list of texts and return per-item results plus summary counts."""
    results = []
    counts = {"positive": 0, "neutral": 0, "negative": 0}
    for raw in texts:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        item = {"text": cleaned, **analyze_with_model(cleaned, mode=mode)}
        counts[item["sentiment"]] = counts.get(item["sentiment"], 0) + 1
        results.append(item)

    total = len(results)
    return {
        "total": total,
        "counts": counts,
        "results": results,
        "mode": mode,
    }


def evaluate_model(dataset_path: str | None = None) -> tuple[float, str]:
    bundle = train_model(dataset_path)
    return bundle["accuracy"], bundle["report"]
