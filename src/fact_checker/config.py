"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_DB_PATH = Path.home() / ".fact_checker" / "fact_checks.db"


def _parse_bool(value: str | None, *, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(value: str | None, *, default: float) -> float:
    if not value:
        return default
    try:
        parsed = float(value)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def _parse_int(value: str | None, *, default: int) -> int:
    if not value:
        return default
    try:
        parsed = int(value)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


@dataclass(slots=True)
class Settings:
    """Runtime settings for retrieval, verification, and persistence."""

    db_path: Path = DEFAULT_DB_PATH
    llm_provider: str = "auto"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    allow_private_urls: bool = False
    request_timeout: float = 15.0
    max_sources: int = 8
    user_agent: str = "claim-fact-checker/0.1.0 (+https://github.com/Ruzen05/claim-fact-checker)"

    @classmethod
    def from_env(cls, *, load_env_file: bool = True) -> Settings:
        """Build settings from process environment variables and optional .env file."""
        if load_env_file:
            load_dotenv(override=False)

        raw_db_path = os.getenv("FACT_CHECKER_DB_PATH", "").strip()
        db_path = Path(raw_db_path).expanduser() if raw_db_path else DEFAULT_DB_PATH

        provider = os.getenv("FACT_CHECKER_LLM_PROVIDER", "auto").strip().lower() or "auto"
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip() or None
        openai_key = os.getenv("OPENAI_API_KEY", "").strip() or None

        return cls(
            db_path=db_path,
            llm_provider=provider,
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2").strip() or "llama3.2",
            gemini_api_key=gemini_key,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
            or "gemini-2.5-flash",
            openai_api_key=openai_key,
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
            allow_private_urls=_parse_bool(os.getenv("ALLOW_PRIVATE_URLS"), default=False),
            request_timeout=_parse_float(os.getenv("FACT_CHECKER_TIMEOUT"), default=15.0),
            max_sources=_parse_int(os.getenv("FACT_CHECKER_MAX_SOURCES"), default=8),
            user_agent=os.getenv(
                "FACT_CHECKER_USER_AGENT",
                "claim-fact-checker/0.1.0 (+https://github.com/Ruzen05/claim-fact-checker)",
            ),
        )
