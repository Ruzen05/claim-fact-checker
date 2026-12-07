"""Async SQLite storage with WAL mode, migrations, and serialized writes."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite

from fact_checker.models import (
    EvidenceItem,
    FactCheckRecord,
    FactCheckSummary,
    Stance,
    Verdict,
    utc_now_iso,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


class Database:
    """Async SQLite repository for fact-check runs and evidence items."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._write_lock = asyncio.Lock()
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        """Whether schema initialization has succeeded."""
        return self._initialized

    @asynccontextmanager
    async def _connect(self) -> AsyncIterator[aiosqlite.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self.db_path)
        conn.row_factory = aiosqlite.Row
        try:
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA foreign_keys=ON;")
            await conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
        finally:
            await conn.close()

    async def initialize(self) -> None:
        """Create schema_migrations table and apply pending SQL migrations."""
        async with self._write_lock, self._connect() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )
            cursor = await conn.execute("SELECT version FROM schema_migrations;")
            applied = {row["version"] for row in await cursor.fetchall()}

            migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
            for path in migration_files:
                version = path.name
                if version in applied:
                    continue
                sql = path.read_text(encoding="utf-8")
                await conn.executescript(sql)
                await conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?);",
                    (version, utc_now_iso()),
                )
            await conn.commit()
            self._initialized = True

    async def save_fact_check(self, record: FactCheckRecord) -> FactCheckRecord:
        """Persist a fact check and all associated evidence items atomically."""
        if not self._initialized:
            await self.initialize()

        created_at = record.created_at or utc_now_iso()
        queries_json = json.dumps(record.search_queries)

        async with self._write_lock, self._connect() as conn:
            cursor = await conn.execute(
                """
                INSERT INTO fact_checks (
                    claim, verdict, confidence, explanation,
                    analyzer_used, search_queries_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    record.claim,
                    record.verdict.value,
                    float(record.confidence),
                    record.explanation,
                    record.analyzer_used,
                    queries_json,
                    created_at,
                ),
            )
            fact_check_id = int(cursor.lastrowid or 0)

            stored_supporting: list[EvidenceItem] = []
            stored_conflicting: list[EvidenceItem] = []
            stored_contextual: list[EvidenceItem] = []

            for item in record.all_evidence:
                ev_cursor = await conn.execute(
                    """
                    INSERT INTO evidence_items (
                        fact_check_id, source_type, source_title, source_url,
                        excerpt, stance, relevance_score, rationale
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        fact_check_id,
                        item.source_type,
                        item.source_title,
                        item.source_url,
                        item.excerpt,
                        item.stance.value,
                        float(item.relevance_score),
                        item.rationale,
                    ),
                )
                saved_item = item.model_copy(
                    update={
                        "id": int(ev_cursor.lastrowid or 0),
                        "fact_check_id": fact_check_id,
                    }
                )
                if saved_item.stance == Stance.SUPPORTING:
                    stored_supporting.append(saved_item)
                elif saved_item.stance == Stance.CONFLICTING:
                    stored_conflicting.append(saved_item)
                else:
                    stored_contextual.append(saved_item)

            await conn.commit()

        return record.model_copy(
            update={
                "id": fact_check_id,
                "created_at": created_at,
                "supporting_evidence": stored_supporting,
                "conflicting_evidence": stored_conflicting,
                "contextual_evidence": stored_contextual,
            }
        )

    async def list_fact_checks(self, *, limit: int = 50, offset: int = 0) -> list[FactCheckSummary]:
        """List stored fact checks ordered newest-first with stance counts."""
        if not self._initialized:
            await self.initialize()

        async with self._connect() as conn:
            cursor = await conn.execute(
                """
                SELECT
                    fc.id,
                    fc.claim,
                    fc.verdict,
                    fc.confidence,
                    fc.analyzer_used,
                    fc.created_at,
                    COALESCE(SUM(CASE WHEN ev.stance = 'supporting' THEN 1 ELSE 0 END), 0) AS supporting_count,
                    COALESCE(SUM(CASE WHEN ev.stance = 'conflicting' THEN 1 ELSE 0 END), 0) AS conflicting_count,
                    COALESCE(SUM(CASE WHEN ev.stance = 'contextual' THEN 1 ELSE 0 END), 0) AS contextual_count
                FROM fact_checks AS fc
                LEFT JOIN evidence_items AS ev ON ev.fact_check_id = fc.id
                GROUP BY fc.id
                ORDER BY fc.created_at DESC, fc.id DESC
                LIMIT ? OFFSET ?;
                """,
                (limit, offset),
            )
            rows = await cursor.fetchall()

        return [
            FactCheckSummary(
                id=int(row["id"]),
                claim=row["claim"],
                verdict=Verdict(row["verdict"]),
                confidence=float(row["confidence"]),
                analyzer_used=row["analyzer_used"],
                supporting_count=int(row["supporting_count"]),
                conflicting_count=int(row["conflicting_count"]),
                contextual_count=int(row["contextual_count"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def get_fact_check(self, fact_check_id: int) -> FactCheckRecord | None:
        """Retrieve a full fact-check record and its evidence items by ID."""
        if not self._initialized:
            await self.initialize()

        async with self._connect() as conn:
            cursor = await conn.execute(
                """
                SELECT id, claim, verdict, confidence, explanation,
                       analyzer_used, search_queries_json, created_at
                FROM fact_checks
                WHERE id = ?;
                """,
                (fact_check_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return None

            ev_cursor = await conn.execute(
                """
                SELECT id, fact_check_id, source_type, source_title, source_url,
                       excerpt, stance, relevance_score, rationale
                FROM evidence_items
                WHERE fact_check_id = ?
                ORDER BY relevance_score DESC, id ASC;
                """,
                (fact_check_id,),
            )
            ev_rows = await ev_cursor.fetchall()

        supporting: list[EvidenceItem] = []
        conflicting: list[EvidenceItem] = []
        contextual: list[EvidenceItem] = []

        for ev in ev_rows:
            item = EvidenceItem(
                id=int(ev["id"]),
                fact_check_id=int(ev["fact_check_id"]),
                source_type=ev["source_type"],
                source_title=ev["source_title"],
                source_url=ev["source_url"],
                excerpt=ev["excerpt"],
                stance=Stance(ev["stance"]),
                relevance_score=float(ev["relevance_score"]),
                rationale=ev["rationale"],
            )
            if item.stance == Stance.SUPPORTING:
                supporting.append(item)
            elif item.stance == Stance.CONFLICTING:
                conflicting.append(item)
            else:
                contextual.append(item)

        try:
            search_queries = json.loads(row["search_queries_json"])
            if not isinstance(search_queries, list):
                search_queries = []
        except json.JSONDecodeError:
            search_queries = []

        return FactCheckRecord(
            id=int(row["id"]),
            claim=row["claim"],
            verdict=Verdict(row["verdict"]),
            confidence=float(row["confidence"]),
            explanation=row["explanation"],
            analyzer_used=row["analyzer_used"],
            search_queries=[str(q) for q in search_queries],
            supporting_evidence=supporting,
            conflicting_evidence=conflicting,
            contextual_evidence=contextual,
            created_at=row["created_at"],
        )

    async def delete_fact_check(self, fact_check_id: int) -> bool:
        """Delete a stored fact check by ID. Returns True if a row was deleted."""
        if not self._initialized:
            await self.initialize()

        async with self._write_lock, self._connect() as conn:
            cursor = await conn.execute("DELETE FROM fact_checks WHERE id = ?;", (fact_check_id,))
            await conn.commit()
            return cursor.rowcount > 0
