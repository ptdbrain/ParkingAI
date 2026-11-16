# Repository Guidelines

## Project Structure & Module Organization

This repository implements license-plate detection and OCR. Runtime code lives in `app/`: `pipeline.py` coordinates detection and recognition, while `detector.py`, `recognizer.py`, `text.py`, `metrics.py`, and `config.py` hold focused components. Training entry points and model definitions are under `training/`; data preparation and prediction/API launchers are under `scripts/`. Tests are in `tests/` and mirror the application and script modules. Store datasets in `dataset/` or `datasets/`, model checkpoints in `models/`, generated runs in `runs/`, and project notes in `docs/`.

## Build, Test, and Development Commands

Create the development environment and install dependencies:

```bash
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-inference.txt
```

Run the test suite and lint checks:

```bash
python -m pytest -q
python -m ruff check .
```

Run the API locally with `python scripts/run_api.py`; it serves `/health` and `/recognize` on port 8000. Use `python scripts/predict.py --source path/to/image.jpg --output outputs/result.jpg` for one-image inference. Training commands and required dataset arguments are documented in `README.md`.

## Coding Style & Naming Conventions

Use Python 3.12-compatible code, four-space indentation, type annotations, and short docstrings for public interfaces. Keep lines at 120 characters or fewer. Use `snake_case` for modules, functions, variables, and CLI flags; `PascalCase` for classes; and `UPPER_SNAKE_CASE` for constants. Run Ruff before submitting changes; its configured checks include errors, imports, bugbear rules, and pyupgrade rules.

## Testing Guidelines

Tests use `pytest` and are named `tests/test_<area>.py`, with test functions named `test_<behavior>`. Add focused regression coverage for changed behavior, including invalid inputs and boundary cases where relevant. No explicit coverage threshold is configured; keep the full suite passing with `python -m pytest -q`.

## Commit & Pull Request Guidelines

Existing commits use brief, imperative-style subjects, often lowercase (for example, `update ocr`). Keep commits focused and describe the behavior changed. Pull requests should explain the motivation, summarize implementation details, link any related issue, and include test/lint results. For API or inference-output changes, include a request/response example or representative output; for visual changes, attach screenshots.

## Security & Configuration Tips

Do not commit model weights, datasets, generated outputs, or secrets. Copy `.env.example` for local configuration and use `ANPR_*` variables for model paths, confidence, image size, padding, and device selection. Validate file paths and uploaded image payloads at boundaries.
