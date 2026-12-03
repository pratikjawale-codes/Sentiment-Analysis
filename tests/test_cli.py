from __future__ import annotations

import json
import subprocess
import sys


def test_cli_predict_json():
    proc = subprocess.run(
        [
            sys.executable,
            "sentiment_analysis.py",
            "--predict",
            "Amazing service and super helpful staff!",
            "--mode",
            "hybrid",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["sentiment"] == "positive"
    assert payload["engine"] == "hybrid"
    assert "confidence" in payload


def test_cli_evaluate():
    proc = subprocess.run(
        [sys.executable, "sentiment_analysis.py", "--evaluate"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Hold-out Accuracy:" in proc.stdout
    assert "Stratified CV Accuracy:" in proc.stdout
