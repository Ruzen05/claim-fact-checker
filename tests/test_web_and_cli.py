"""Integration tests for SQLite database, FastAPI endpoints, and Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from fact_checker.cli import app as cli_app
from fact_checker.config import Settings
from fact_checker.db import Database
from fact_checker.models import EvidenceItem, FactCheckRecord, Stance, Verdict
from fact_checker.services.retriever import EvidenceRetriever
from fact_checker.services.verifier import EvidenceVerifier
from fact_checker.web import create_app


def _mock_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "en.wikipedia.org/w/api.php" in url:
            return httpx.Response(200, json={"query": {"search": [{"title": "Eiffel Tower"}]}})
        if "en.wikipedia.org/api/rest_v1/page/summary/Eiffel_Tower" in url:
            return httpx.Response(
                200,
                json={
                    "title": "Eiffel Tower",
                    "extract": "The Eiffel Tower is a wrought-iron lattice tower in Paris, France, completed in 1889.",
                    "content_urls": {
                        "desktop": {"page": "https://en.wikipedia.org/wiki/Eiffel_Tower"}
                    },
                },
            )
        if "api.duckduckgo.com" in url:
            return httpx.Response(
                200,
                json={
                    "Heading": "Eiffel Tower",
                    "AbstractText": "Completed in 1889 in Paris for the Exposition Universelle.",
                    "AbstractURL": "https://duckduckgo.com/Eiffel_Tower",
                    "RelatedTopics": [],
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


async def test_database_roundtrip_and_migrations(tmp_db: Database) -> None:
    record = FactCheckRecord(
        claim="The Eiffel Tower was completed in 1889.",
        verdict=Verdict.SUPPORTED,
        confidence=0.88,
        explanation="Confirmed by Wikipedia.",
        analyzer_used="heuristic",
        search_queries=["Eiffel Tower completed 1889"],
        supporting_evidence=[
            EvidenceItem(
                source_type="wikipedia",
                source_title="Wikipedia: Eiffel Tower",
                source_url="https://en.wikipedia.org/wiki/Eiffel_Tower",
                excerpt="Completed in 1889 in Paris.",
                stance=Stance.SUPPORTING,
                relevance_score=0.9,
                rationale="Matches year 1889.",
            )
        ],
    )
    saved = await tmp_db.save_fact_check(record)
    assert saved.id is not None
    assert saved.supporting_evidence[0].fact_check_id == saved.id

    history = await tmp_db.list_fact_checks()
    assert len(history) == 1
    assert history[0].supporting_count == 1
    assert history[0].conflicting_count == 0

    loaded = await tmp_db.get_fact_check(saved.id)
    assert loaded is not None
    assert loaded.claim == record.claim
    assert loaded.search_queries == ["Eiffel Tower completed 1889"]
    assert len(loaded.supporting_evidence) == 1

    assert await tmp_db.delete_fact_check(saved.id) is True
    assert await tmp_db.get_fact_check(saved.id) is None


async def test_web_api_check_history_and_ssrf_blocking(tmp_settings: Settings) -> None:
    db = Database(tmp_settings.db_path)
    await db.initialize()
    retriever = EvidenceRetriever(
        tmp_settings,
        transport=_mock_transport(),
        resolver=lambda _h: ["93.184.216.34"],
    )
    verifier = EvidenceVerifier(tmp_settings)
    web_app = create_app(tmp_settings, db=db, retriever=retriever, verifier=verifier)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=web_app),
        base_url="http://testserver",
    ) as client:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["db_initialized"] is True

        ui_resp = await client.get("/")
        assert ui_resp.status_code == 200
        assert "Supporting Evidence" in ui_resp.text
        assert "Conflicting Evidence" in ui_resp.text

        check_resp = await client.post(
            "/api/check",
            json={"claim": "The Eiffel Tower was completed in 1889 in Paris."},
        )
        assert check_resp.status_code == 200
        payload = check_resp.json()
        assert payload["verdict"] == "Supported"
        assert len(payload["supporting_evidence"]) >= 1
        record_id = payload["id"]

        hist_resp = await client.get("/api/history")
        assert hist_resp.status_code == 200
        assert len(hist_resp.json()) == 1

        detail_resp = await client.get(f"/api/history/{record_id}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["id"] == record_id

        missing_resp = await client.get("/api/history/99999")
        assert missing_resp.status_code == 404

        ssrf_resp = await client.post(
            "/api/check",
            json={
                "claim": "Internal metadata access test",
                "source_urls": ["http://169.254.169.254/latest/meta-data/"],
            },
        )
        assert ssrf_resp.status_code == 400
        assert "Blocked" in ssrf_resp.json()["detail"]


def test_cli_check_history_show_and_help(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "cli_test.db"
    monkeypatch.setenv("FACT_CHECKER_DB_PATH", str(db_file))
    monkeypatch.setenv("FACT_CHECKER_LLM_PROVIDER", "heuristic")

    orig_retrieve = EvidenceRetriever.retrieve

    async def fake_retrieve(self, claim: str, *, source_urls=None, max_sources=None):  # type: ignore[no-untyped-def]
        mock_retriever = EvidenceRetriever(
            self.settings,
            transport=_mock_transport(),
            resolver=lambda _h: ["93.184.216.34"],
        )
        return await orig_retrieve(
            mock_retriever,
            claim,
            source_urls=source_urls,
            max_sources=max_sources,
        )

    monkeypatch.setattr(EvidenceRetriever, "retrieve", fake_retrieve)

    runner = CliRunner()

    help_res = runner.invoke(cli_app, ["--help"])
    assert help_res.exit_code == 0
    assert "check" in help_res.stdout
    assert "history" in help_res.stdout
    assert "show" in help_res.stdout
    assert "serve" in help_res.stdout

    check_res = runner.invoke(
        cli_app,
        ["check", "The Eiffel Tower was completed in 1920 in Paris.", "--json"],
    )
    assert check_res.exit_code == 0, check_res.stdout
    data = json.loads(check_res.stdout)
    assert data["verdict"] == "Refuted"
    assert len(data["conflicting_evidence"]) >= 1
    check_id = data["id"]

    hist_res = runner.invoke(cli_app, ["history", "--json"])
    assert hist_res.exit_code == 0
    hist_data = json.loads(hist_res.stdout)
    assert len(hist_data) == 1
    assert hist_data[0]["id"] == check_id

    show_res = runner.invoke(cli_app, ["show", str(check_id)])
    assert show_res.exit_code == 0
    assert "Refuted" in show_res.stdout
    assert "Conflicting Evidence" in show_res.stdout

    missing_show = runner.invoke(cli_app, ["show", "99999"])
    assert missing_show.exit_code == 1
