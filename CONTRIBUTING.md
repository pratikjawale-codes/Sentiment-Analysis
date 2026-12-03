# Contributing to Sentiment Studio

Thank you for contributing!

## Development Setup

```bash
uv sync --dev
uv run pytest -v
```

## Guidelines
- Keep functions modular and typed (`from __future__ import annotations`).
- Add unit tests in `tests/` for any preprocessing, lexicon, ML, or API changes.
- Run `uv run pytest -v` and `uv run python sentiment_analysis.py --evaluate` before opening a pull request.
