"""Shared orchestration pipeline for retrieving, verifying, and storing fact checks."""

from __future__ import annotations

from fact_checker.config import Settings
from fact_checker.db import Database
from fact_checker.models import FactCheckRecord
from fact_checker.services.retriever import EvidenceRetriever
from fact_checker.services.verifier import EvidenceVerifier


class FactCheckPipeline:
    """Coordinates retrieval, stance verification, and SQLite persistence."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        db: Database | None = None,
        retriever: EvidenceRetriever | None = None,
        verifier: EvidenceVerifier | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.db = db or Database(self.settings.db_path)
        self.retriever = retriever or EvidenceRetriever(self.settings)
        self.verifier = verifier or EvidenceVerifier(self.settings)

    async def check_claim(
        self,
        claim: str,
        *,
        source_urls: list[str] | None = None,
        provider: str | None = None,
        max_sources: int | None = None,
    ) -> FactCheckRecord:
        """Retrieve evidence, verify stance, persist result, and return stored record."""
        if not self.db.is_initialized:
            await self.db.initialize()

        retrieval = await self.retriever.retrieve(
            claim,
            source_urls=source_urls,
            max_sources=max_sources,
        )
        record = await self.verifier.verify(
            claim,
            retrieval.evidence,
            queries=retrieval.queries,
            warnings=retrieval.warnings,
            provider_override=provider,
        )
        return await self.db.save_fact_check(record)
