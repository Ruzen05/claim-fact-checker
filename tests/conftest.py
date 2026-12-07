"""Shared fixtures for claim-fact-checker tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from fact_checker.config import Settings
from fact_checker.db import Database


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings pointing to a temporary SQLite database."""
    return Settings(
        db_path=tmp_path / "fact_checks.db",
        llm_provider="heuristic",
        allow_private_urls=False,
        request_timeout=5.0,
        max_sources=8,
    )


@pytest.fixture
async def tmp_db(tmp_settings: Settings) -> Database:
    """Return an initialized temporary Database instance."""
    db = Database(tmp_settings.db_path)
    await db.initialize()
    return db
