"""Domain and API schemas for claims, evidence, and verdicts."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Stance(StrEnum):
    """Evidence stance relative to the target claim."""

    SUPPORTING = "supporting"
    CONFLICTING = "conflicting"
    CONTEXTUAL = "contextual"


class Verdict(StrEnum):
    """Overall fact-check verdict."""

    SUPPORTED = "Supported"
    REFUTED = "Refuted"
    MIXED = "Mixed / Disputed"
    INSUFFICIENT = "Insufficient Evidence"


SourceType = Literal["wikipedia", "duckduckgo", "web_url"]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class RawEvidence(BaseModel):
    """Unclassified evidence excerpt retrieved from an external source."""

    source_type: SourceType
    source_title: str
    source_url: str
    excerpt: str
    retrieval_score: float = Field(default=0.5, ge=0.0, le=1.0)


class EvidenceItem(BaseModel):
    """Classified evidence item linked to a fact check."""

    id: int | None = None
    fact_check_id: int | None = None
    source_type: str
    source_title: str
    source_url: str
    excerpt: str
    stance: Stance
    relevance_score: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale: str = ""


class FactCheckRecord(BaseModel):
    """Complete fact-check output including grouped evidence and metadata."""

    id: int | None = None
    claim: str
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str
    analyzer_used: str
    search_queries: list[str] = Field(default_factory=list)
    supporting_evidence: list[EvidenceItem] = Field(default_factory=list)
    conflicting_evidence: list[EvidenceItem] = Field(default_factory=list)
    contextual_evidence: list[EvidenceItem] = Field(default_factory=list)
    retrieval_warnings: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)

    @property
    def all_evidence(self) -> list[EvidenceItem]:
        """Return all evidence items in display order."""
        return [
            *self.supporting_evidence,
            *self.conflicting_evidence,
            *self.contextual_evidence,
        ]


class FactCheckSummary(BaseModel):
    """Compact representation used in history listings."""

    id: int
    claim: str
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    analyzer_used: str
    supporting_count: int
    conflicting_count: int
    contextual_count: int
    created_at: str


class CheckRequest(BaseModel):
    """API request payload for running a claim check."""

    claim: str = Field(min_length=3, max_length=1000)
    source_urls: list[str] = Field(default_factory=list, max_length=10)
    provider: str | None = Field(default=None, max_length=32)

    @field_validator("claim")
    @classmethod
    def strip_claim(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) < 3:
            raise ValueError("Claim must contain at least 3 non-whitespace characters.")
        return cleaned

    @field_validator("source_urls")
    @classmethod
    def clean_urls(cls, urls: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for url in urls:
            item = url.strip()
            if item and item not in seen:
                seen.add(item)
                cleaned.append(item)
        return cleaned
