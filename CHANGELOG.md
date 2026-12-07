# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-12-07

### Added
- Async SQLite persistence with `WAL` mode, foreign keys, `schema_migrations`, and serialized writes.
- Concurrent multi-source evidence retriever for Wikipedia, DuckDuckGo Instant Answer, and user-provided reference URLs extracted via BeautifulSoup4.
- SSRF protection (`validate_public_url`) blocking private, loopback, link-local, metadata, and reserved IPs across initial URLs and redirect hops.
- Multi-backend claim verifier supporting Ollama, Google Gemini, OpenAI-compatible APIs, and a deterministic stance & contradiction analyzer (negation polarity, antonyms, numeric/date mismatches, and location conflicts).
- Typer + Rich CLI (`check`, `history`, `show`, `serve`, `version`) and `python -m fact_checker` entrypoint.
- FastAPI web server and dark-mode UI featuring a verdict banner and side-by-side Supporting vs Conflicting Evidence columns.
- Unit and integration test suite covering retrieval, SSRF blocking, verification, database migrations, CLI, and FastAPI endpoints.
