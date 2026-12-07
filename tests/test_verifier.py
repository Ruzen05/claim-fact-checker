"""Tests for stance classification, contradiction detection, and LLM backends."""

from __future__ import annotations

import json

import httpx

from fact_checker.config import Settings
from fact_checker.models import RawEvidence, Stance, Verdict
from fact_checker.services.verifier import EvidenceVerifier, analyze_heuristic


def test_heuristic_supports_aligned_claim_and_numbers() -> None:
    evidence = [
        RawEvidence(
            source_type="wikipedia",
            source_title="Wikipedia: Eiffel Tower",
            source_url="https://en.wikipedia.org/wiki/Eiffel_Tower",
            excerpt="The Eiffel Tower is a wrought-iron lattice tower in Paris, France, completed in 1889.",
            retrieval_score=0.9,
        ),
        RawEvidence(
            source_type="duckduckgo",
            source_title="DuckDuckGo: Eiffel Tower",
            source_url="https://duckduckgo.com/Eiffel_Tower",
            excerpt="Constructed in 1889 in Paris for the World's Fair, the Eiffel Tower became a global icon.",
            retrieval_score=0.8,
        ),
    ]
    record = analyze_heuristic("The Eiffel Tower was completed in 1889 in Paris.", evidence)

    assert record.verdict == Verdict.SUPPORTED
    assert record.confidence >= 0.65
    assert len(record.supporting_evidence) == 2
    assert len(record.conflicting_evidence) == 0


def test_heuristic_detects_numeric_and_location_contradictions() -> None:
    evidence = [
        RawEvidence(
            source_type="wikipedia",
            source_title="Wikipedia: Eiffel Tower",
            source_url="https://en.wikipedia.org/wiki/Eiffel_Tower",
            excerpt="The Eiffel Tower was completed in 1889 on the Champ de Mars in Paris, France.",
            retrieval_score=0.92,
        ),
    ]
    record = analyze_heuristic("The Eiffel Tower was completed in 1920 in Paris.", evidence)

    assert record.verdict == Verdict.REFUTED
    assert len(record.conflicting_evidence) == 1
    assert "1920" in record.conflicting_evidence[0].rationale
    assert "1889" in record.conflicting_evidence[0].rationale

    loc_record = analyze_heuristic("The Eiffel Tower is located in London.", evidence)
    assert loc_record.verdict == Verdict.REFUTED
    assert len(loc_record.conflicting_evidence) == 1
    assert "London" in loc_record.conflicting_evidence[0].rationale


def test_heuristic_detects_negation_polarity_contradiction() -> None:
    evidence = [
        RawEvidence(
            source_type="web_url",
            source_title="CDC Immunization Safety",
            source_url="https://example.org/vaccines",
            excerpt="Multiple large-scale scientific studies confirm that vaccines do not cause autism in children.",
            retrieval_score=0.9,
        ),
    ]
    record = analyze_heuristic("Vaccines cause autism in children.", evidence)

    assert record.verdict == Verdict.REFUTED
    assert record.conflicting_evidence[0].stance == Stance.CONFLICTING
    assert "Negation polarity mismatch" in record.conflicting_evidence[0].rationale


def test_heuristic_detects_antonym_conflict_and_mixed_disputed() -> None:
    evidence = [
        RawEvidence(
            source_type="web_url",
            source_title="Report A",
            source_url="https://example.org/a",
            excerpt="Global average sea ice extent decreased significantly over the last decade.",
            retrieval_score=0.85,
        ),
        RawEvidence(
            source_type="web_url",
            source_title="Report B",
            source_url="https://example.org/b",
            excerpt="Regional sea ice extent increased over the last decade in that sector.",
            retrieval_score=0.85,
        ),
    ]
    record = analyze_heuristic(
        "Sea ice extent increased over the last decade.",
        evidence,
    )

    assert record.verdict == Verdict.MIXED
    assert len(record.supporting_evidence) == 1
    assert len(record.conflicting_evidence) == 1
    assert "Antonym conflict" in record.conflicting_evidence[0].rationale


def test_heuristic_returns_insufficient_when_only_contextual_or_empty() -> None:
    empty_record = analyze_heuristic("Some obscure unproven claim.", [])
    assert empty_record.verdict == Verdict.INSUFFICIENT

    ctx_record = analyze_heuristic(
        "Quantum routers operate at room temperature in Tokyo.",
        [
            RawEvidence(
                source_type="wikipedia",
                source_title="Wikipedia: Tokyo",
                source_url="https://en.wikipedia.org/wiki/Tokyo",
                excerpt="Tokyo is the capital and most populous city of Japan.",
                retrieval_score=0.3,
            )
        ],
    )
    assert ctx_record.verdict == Verdict.INSUFFICIENT
    assert len(ctx_record.contextual_evidence) == 1


async def test_verifier_supports_mocked_ollama_gemini_and_openai(tmp_settings: Settings) -> None:
    raw = [
        RawEvidence(
            source_type="wikipedia",
            source_title="Wikipedia: Apollo 11",
            source_url="https://en.wikipedia.org/wiki/Apollo_11",
            excerpt="Apollo 11 landed the first humans on the Moon in July 1969.",
            retrieval_score=0.95,
        )
    ]
    llm_payload = {
        "verdict": "Supported",
        "confidence": 0.96,
        "explanation": "Wikipedia confirms Apollo 11 landed humans on the Moon in 1969.",
        "items": [
            {
                "index": 0,
                "stance": "supporting",
                "relevance_score": 0.96,
                "rationale": "Directly confirms Apollo 11 Moon landing in 1969.",
            }
        ],
    }

    def llm_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/chat" in url:
            return httpx.Response(200, json={"message": {"content": json.dumps(llm_payload)}})
        if "generateContent" in url:
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": json.dumps(llm_payload)}]}}]},
            )
        if "/chat/completions" in url:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(llm_payload)}}]},
            )
        return httpx.Response(404)

    settings = Settings(
        db_path=tmp_settings.db_path,
        gemini_api_key="test-gemini-key",
        openai_api_key="test-openai-key",
    )
    verifier = EvidenceVerifier(settings, transport=httpx.MockTransport(llm_handler))

    for provider in ("ollama", "gemini", "openai"):
        result = await verifier.verify(
            "Apollo 11 landed humans on the Moon in 1969.",
            raw,
            provider_override=provider,
        )
        assert result.verdict == Verdict.SUPPORTED
        assert result.confidence == 0.96
        assert result.analyzer_used.startswith(f"{provider}:")
        assert len(result.supporting_evidence) == 1


async def test_verifier_falls_back_to_heuristic_on_llm_error(tmp_settings: Settings) -> None:
    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream failure"})

    settings = Settings(
        db_path=tmp_settings.db_path,
        openai_api_key="test-key",
        llm_provider="openai",
    )
    verifier = EvidenceVerifier(settings, transport=httpx.MockTransport(failing_handler))

    raw = [
        RawEvidence(
            source_type="wikipedia",
            source_title="Wikipedia: Water",
            source_url="https://en.wikipedia.org/wiki/Water",
            excerpt="Pure water boils at 100 degrees Celsius at standard pressure.",
            retrieval_score=0.9,
        )
    ]
    result = await verifier.verify("Water boils at 100 degrees Celsius.", raw)
    assert result.verdict == Verdict.SUPPORTED
    assert "fallback from openai" in result.analyzer_used
    assert any("LLM provider 'openai' failed" in w for w in result.retrieval_warnings)
