# Contributing to Claim Fact-Checker

Thank you for your interest in contributing!

## Development Setup

1. Ensure you have Python 3.11+ and `uv` installed.
2. Sync dependencies including the `dev` group:

   ```bash
   uv sync --python 3.12
   ```

3. Run checks before opening a pull request:

   ```bash
   uv run ruff format .
   uv run ruff check .
   uv run ruff format --check .
   uv run pytest -v
   ```

## Guidelines

- Keep external network calls mocked in tests via `httpx.MockTransport`.
- Preserve SSRF protections in `src/fact_checker/services/retriever.py`; never weaken IP or redirect checks.
- Maintain schema compatibility by adding incremental SQL migration files under `src/fact_checker/migrations/` rather than editing applied migrations.
- Write clear docstrings and type annotations for all public functions and classes.
