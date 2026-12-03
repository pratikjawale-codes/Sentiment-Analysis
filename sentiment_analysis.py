from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.sentiment_analysis.train import (
    analyze_batch,
    analyze_with_model,
    train_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate, and run sentiment analysis")
    parser.add_argument("--dataset", help="Optional dataset CSV path")
    parser.add_argument("--predict", help="Predict sentiment for a single text")
    parser.add_argument("--batch", help="Path to a text/CSV file (one text per line or 'text' column)")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "lexicon", "ml"],
        default="hybrid",
        help="Inference engine mode (default: hybrid)",
    )
    parser.add_argument("--evaluate", action="store_true", help="Print train/test & CV evaluation metrics")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args()

    if args.predict:
        result = analyze_with_model(args.predict, mode=args.mode)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"{result['sentiment']} (score={result['score']}, confidence={result['confidence']}%, engine={result['engine']})")
        return

    if args.batch:
        import pandas as pd

        path = Path(args.batch)
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            col = "text" if "text" in df.columns else df.columns[0]
            texts = df[col].dropna().astype(str).tolist()
        else:
            texts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        summary = analyze_batch(texts, mode=args.mode)
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"Analyzed {summary['total']} texts ({summary['mode']}): {summary['counts']}")
        return

    bundle = train_model(args.dataset)
    if args.evaluate:
        print(f"Dataset size: {bundle['dataset_size']}")
        print(f"Hold-out Accuracy: {bundle['accuracy']:.4f}")
        if bundle["cv_accuracy"] is not None:
            print(f"Stratified CV Accuracy: {bundle['cv_accuracy']:.4f}")
        print(bundle["report"])
    else:
        print(f"Evaluation accuracy: {bundle['accuracy']:.4f}")


if __name__ == "__main__":
    main()
