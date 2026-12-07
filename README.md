# Claim Fact-Checker

[![CI](https://github.com/Ruzen05/claim-fact-checker/actions/workflows/ci.yml/badge.svg)](https://github.com/Ruzen05/claim-fact-checker/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An async, production-ready claim verification tool that gathers multi-source public evidence, inspects user-supplied reference pages with SSRF protection, classifies evidence into **Supporting**, **Conflicting**, and **Contextual** stances, and presents verdicts with confidence scores through both a Rich CLI and a dark-mode FastAPI web UI.

## Architecture

```mermaid
flowchart LR
    C["Claim Input & Optional URLs"] --> R["Multi-Source Retriever\n(Wikipedia + DuckDuckGo + SSRF-Safe HTML)"]
    R --> S["Stance & Contradiction Classifier\n(Ollama / Gemini / OpenAI / Heuristic)"]
    S --> V["Supporting vs Conflicting Verdict\n(Confidence + Explanation + Citations)"]
    V --> DB["Async SQLite History\n(WAL Mode + Migrations)"]
```

## Key Features

- **Concurrent Multi-Source Retrieval**: Queries Wikipedia Search & REST Summary API, DuckDuckGo Instant Answer API, and optional user-provided `--source-url` pages concurrently with `httpx.AsyncClient`.
- **SSRF-Hardened URL Inspection**: Validates schemes (`http`/`https` only), blocks `localhost`/`.local`/`.internal` hostnames, rejects private/loopback/link-local/metadata IP ranges (`127.0.0.0/8`, `10.0.0.0/8`, `169.254.169.254`, `::1`, IPv4-mapped IPv6), and validates every redirect hop before extracting readable content via `BeautifulSoup4`.
- **Flexible Verification Backends**:
  - **LLM-Powered**: Supports **Ollama**, **Google Gemini**, and **OpenAI-compatible** APIs with automatic fallback if a provider is unavailable.
  - **Deterministic Contradiction Analyzer**: Works completely offline with zero API keys—detects negation polarity mismatches, antonym oppositions, numeric/year discrepancies, and location/entity conflicts.
- **Side-by-Side Evidence Presentation**: Separates `supporting`, `conflicting`, and `contextual` evidence with clickable citations, relevance scores, and per-source rationales.
- **Persistent Async SQLite Storage**: Uses `aiosqlite` with `WAL` journal mode, `foreign_keys=ON`, `schema_migrations` tracking, and serialized writes.
- **CLI & Dark-Mode Web UI**: Built with Typer + Rich for terminal workflows and FastAPI + uvicorn for browser dashboards and JSON APIs.

## Installation

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
git clone https://github.com/Ruzen05/claim-fact-checker.git
cd claim-fact-checker
uv sync --python 3.12
```

Copy `.env.example` to `.env` if you want to configure optional LLM providers or custom storage paths:

```bash
cp .env.example .env
```

## CLI Usage

Verify a claim using public APIs and deterministic or configured LLM analysis:

```bash
uv run fact-check check "The Eiffel Tower was completed in 1889 in Paris."
```

Include specific public reference URLs and force a specific analyzer backend:

```bash
uv run fact-check check "Water boils at 100 degrees Celsius at sea level." \
  --source-url "https://en.wikipedia.org/wiki/Boiling_point" \
  --provider heuristic
```

Output machine-readable JSON:

```bash
uv run fact-check check "Apollo 11 landed on the Moon in 1969." --json
```

Browse and inspect saved checks from SQLite:

```bash
uv run fact-check history --limit 15
uv run fact-check show 1
```

You can also invoke the CLI as a Python module:

```bash
uv run python -m fact_checker --help
```

## Web UI & REST API

Start the FastAPI dark-mode dashboard:

```bash
uv run fact-check serve --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser to submit claims, inspect **Supporting Evidence** vs **Conflicting Evidence** side-by-side with clickable citations, and browse recent fact checks.

### API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Dark-mode Claim Fact-Checker web UI |
| `POST` | `/api/check` | Retrieve evidence, classify stance, save & return verdict |
| `GET` | `/api/history` | List saved fact-check summaries (`limit`, `offset`) |
| `GET` | `/api/history/{id}` | Fetch full fact-check record with grouped evidence |
| `GET` | `/health` | Service health and database initialization status |

Example `POST /api/check` request:

```bash
curl -X POST http://127.0.0.1:8000/api/check \
  -H "Content-Type: application/json" \
  -d '{"claim": "The Eiffel Tower was completed in 1920.", "provider": "heuristic"}'
```

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `FACT_CHECKER_DB_PATH` | `~/.fact_checker/fact_checks.db` | SQLite database file path |
| `FACT_CHECKER_LLM_PROVIDER` | `auto` | `auto`, `heuristic`, `ollama`, `gemini`, or `openai` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server base URL |
| `OLLAMA_MODEL` | `llama3.2` | Ollama model name |
| `GEMINI_API_KEY` | — | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name |
| `OPENAI_API_KEY` | — | OpenAI or compatible API key |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible base URL |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI-compatible model name |
| `ALLOW_PRIVATE_URLS` | `false` | Allow private/loopback `--source-url` targets (dev only) |
| `FACT_CHECKER_TIMEOUT` | `15.0` | HTTP request timeout in seconds |
| `FACT_CHECKER_MAX_SOURCES` | `8` | Maximum retrieved sources retained per check |

## Docker

Build and run the containerized web server:

```bash
docker build -t claim-fact-checker .
docker run --rm -p 8000:8000 -v fact_checker_data:/app/data claim-fact-checker
```

## Development & CI

Run linting, formatting checks, and the full test suite locally:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

Continuous integration is configured in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and runs Ruff and Pytest across Python 3.11 and 3.12 on every push and pull request.

## License

MIT License — see [LICENSE](LICENSE).
