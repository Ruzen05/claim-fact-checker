"""Evidence stance classification, contradiction detection, and verdict synthesis."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from fact_checker.config import Settings
from fact_checker.models import (
    EvidenceItem,
    FactCheckRecord,
    RawEvidence,
    Stance,
    Verdict,
)
from fact_checker.services.retriever import STOPWORDS

NEGATION_WORDS = frozenset(
    {
        "not",
        "never",
        "no",
        "neither",
        "nor",
        "none",
        "cannot",
        "cant",
        "can't",
        "wont",
        "won't",
        "wouldnt",
        "wouldn't",
        "shouldnt",
        "shouldn't",
        "couldnt",
        "couldn't",
        "didnt",
        "didn't",
        "doesnt",
        "doesn't",
        "dont",
        "don't",
        "isnt",
        "isn't",
        "arent",
        "aren't",
        "wasnt",
        "wasn't",
        "werent",
        "weren't",
        "hasnt",
        "hasn't",
        "havent",
        "haven't",
        "hadnt",
        "hadn't",
        "false",
        "myth",
        "hoax",
        "debunked",
        "untrue",
        "incorrect",
        "inaccurate",
        "refuted",
        "disproved",
        "disproven",
        "contrary",
        "without",
        "lack",
        "lacks",
        "lacking",
        "zero",
        "impossible",
    }
)

ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("increase", "decrease"),
    ("increased", "decreased"),
    ("increases", "decreases"),
    ("rise", "fall"),
    ("rose", "fell"),
    ("rising", "falling"),
    ("grow", "shrink"),
    ("grew", "shrank"),
    ("legal", "illegal"),
    ("allowed", "banned"),
    ("allow", "ban"),
    ("permitted", "prohibited"),
    ("permit", "prohibit"),
    ("true", "false"),
    ("real", "fake"),
    ("warm", "cold"),
    ("warming", "cooling"),
    ("hot", "cold"),
    ("oldest", "youngest"),
    ("older", "younger"),
    ("largest", "smallest"),
    ("larger", "smaller"),
    ("highest", "lowest"),
    ("higher", "lower"),
    ("longest", "shortest"),
    ("first", "last"),
    ("before", "after"),
    ("alive", "dead"),
    ("extinct", "extant"),
    ("north", "south"),
    ("east", "west"),
    ("always", "never"),
    ("all", "none"),
    ("safe", "unsafe"),
    ("dangerous", "harmless"),
    ("cause", "prevent"),
    ("causes", "prevents"),
    ("caused", "prevented"),
    ("confirm", "deny"),
    ("confirmed", "denied"),
    ("accept", "reject"),
    ("accepted", "rejected"),
    ("native", "invasive"),
    ("major", "minor"),
)

ANTONYM_MAP: dict[str, set[str]] = {}
for _left, _right in ANTONYM_PAIRS:
    ANTONYM_MAP.setdefault(_left, set()).add(_right)
    ANTONYM_MAP.setdefault(_right, set()).add(_left)

NUMBER_WORD_MAP: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "hundred": "100",
    "thousand": "1000",
}

LOCATION_PREPOSITION_RE = re.compile(
    r"\b(?:in|at|on|from)\s+([A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+)?)\b"
)


def _stem_token(token: str) -> str:
    """Lightweight suffix normalization for English lexical comparison."""
    if len(token) <= 4:
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("ied") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 6:
        return token[:-3]
    if token.endswith("ed") and len(token) > 5:
        return token[:-2]
    if token.endswith("es") and len(token) > 5:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 4:
        return token[:-1]
    return token


def _extract_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", text.lower())


def _extract_content_stems(text: str) -> set[str]:
    stems: set[str] = set()
    for raw in _extract_tokens(text):
        clean = raw.replace("'", "")
        if clean in STOPWORDS or clean in NEGATION_WORDS or len(clean) <= 1:
            continue
        if clean.isdigit():
            continue
        stems.add(_stem_token(clean))
    return stems


def _extract_numbers(text: str) -> list[float]:
    """Extract numeric values (integers, comma-formatted numbers, decimals, word digits)."""
    numbers: list[float] = []
    for match in re.findall(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?(?![A-Za-z])", text):
        cleaned = match.replace(",", "")
        try:
            numbers.append(float(cleaned))
        except ValueError:
            continue
    for token in _extract_tokens(text):
        if token in NUMBER_WORD_MAP:
            numbers.append(float(NUMBER_WORD_MAP[token]))
    return numbers


def _has_negation(text: str) -> bool:
    tokens = _extract_tokens(text)
    return any(tok in NEGATION_WORDS or tok.replace("'", "") in NEGATION_WORDS for tok in tokens)


def _format_number(val: float) -> str:
    if val.is_integer():
        return str(int(val))
    return f"{val:g}"


def _numbers_match(a: float, b: float) -> bool:
    if a == b:
        return True
    # Allow tiny rounding difference only for non-year decimals
    if not (a.is_integer() and b.is_integer()) and max(abs(a), abs(b)) > 0:
        return abs(a - b) / max(abs(a), abs(b)) <= 0.01
    return False


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


@dataclass(slots=True)
class _SentenceAssessment:
    stance: Stance
    score: float
    rationale: str


def _assess_sentence_against_claim(claim: str, sentence: str) -> _SentenceAssessment:
    claim_stems = _extract_content_stems(claim)
    sent_stems = _extract_content_stems(sentence)
    overlap = claim_stems & sent_stems
    coverage = len(overlap) / max(1, len(claim_stems))

    if not overlap or (len(overlap) < 2 and coverage < 0.3):
        return _SentenceAssessment(
            stance=Stance.CONTEXTUAL,
            score=round(0.15 + coverage * 0.35, 3),
            rationale="Mentions related terms but lacks sufficient overlap to confirm or refute.",
        )

    claim_neg = _has_negation(claim)
    sent_neg = _has_negation(sentence)

    # 1. Check antonym opposition
    claim_raw = {t.replace("'", "") for t in _extract_tokens(claim)}
    sent_raw = {t.replace("'", "") for t in _extract_tokens(sentence)}
    for word in claim_raw:
        opposites = ANTONYM_MAP.get(word, set())
        matched_opposites = opposites & sent_raw
        if matched_opposites and len(overlap) >= 2:
            opp = sorted(matched_opposites)[0]
            return _SentenceAssessment(
                stance=Stance.CONFLICTING,
                score=round(min(0.95, 0.68 + coverage * 0.25), 3),
                rationale=f"Antonym conflict detected: claim uses '{word}', source uses '{opp}'.",
            )

    # 2. Check negation polarity mismatch on overlapping assertion
    if claim_neg != sent_neg and (len(overlap) >= 2 or coverage >= 0.45):
        polarity_desc = (
            "source negates what the claim asserts"
            if sent_neg and not claim_neg
            else "claim uses negation while source affirms the statement"
        )
        return _SentenceAssessment(
            stance=Stance.CONFLICTING,
            score=round(min(0.95, 0.70 + coverage * 0.25), 3),
            rationale=f"Negation polarity mismatch: {polarity_desc}.",
        )

    # 3. Check numeric / year mismatches
    claim_nums = _extract_numbers(claim)
    sent_nums = _extract_numbers(sentence)
    if claim_nums and sent_nums:
        mismatches: list[tuple[float, float]] = []
        matches = 0
        for cn in claim_nums:
            if any(_numbers_match(cn, sn) for sn in sent_nums):
                matches += 1
            else:
                # Look for a comparable-scale number in the sentence (e.g. two 4-digit years)
                for sn in sent_nums:
                    same_year_band = 1000 <= cn <= 2100 and 1000 <= sn <= 2100
                    similar_magnitude = (
                        cn > 0 and sn > 0 and 0.1 <= (cn / sn) <= 10.0 and not (1000 <= sn <= 2100)
                    )
                    if same_year_band or similar_magnitude or len(sent_nums) == 1:
                        mismatches.append((cn, sn))
                        break
        if mismatches and matches == 0:
            c_val, s_val = mismatches[0]
            return _SentenceAssessment(
                stance=Stance.CONFLICTING,
                score=round(min(0.95, 0.72 + coverage * 0.22), 3),
                rationale=(
                    f"Numeric/date mismatch: claim states '{_format_number(c_val)}', "
                    f"source states '{_format_number(s_val)}'."
                ),
            )
        if matches > 0 and coverage >= 0.35:
            return _SentenceAssessment(
                stance=Stance.SUPPORTING,
                score=round(min(0.95, 0.68 + coverage * 0.26), 3),
                rationale=(
                    f"Matches key claim terms and numeric value ({_format_number(claim_nums[0])})."
                ),
            )

    # 4. Check exclusive location/place mismatch (e.g., "in London" vs "in Paris")
    claim_places = {m.strip() for m in LOCATION_PREPOSITION_RE.findall(claim)}
    sent_places = {m.strip() for m in LOCATION_PREPOSITION_RE.findall(sentence)}
    if claim_places and sent_places and coverage >= 0.35:
        sentence_lower = sentence.lower()
        unmatched_claim_places = [p for p in claim_places if p.lower() not in sentence_lower]
        competing_sent_places = [p for p in sent_places if p.lower() not in claim.lower()]
        if unmatched_claim_places and competing_sent_places:
            return _SentenceAssessment(
                stance=Stance.CONFLICTING,
                score=round(min(0.92, 0.65 + coverage * 0.24), 3),
                rationale=(
                    f"Location/entity mismatch: claim specifies '{unmatched_claim_places[0]}', "
                    f"while source states '{competing_sent_places[0]}'."
                ),
            )

    # 5. Supporting vs contextual threshold
    if coverage >= 0.45 or (len(overlap) >= 3 and coverage >= 0.33):
        matched_terms = ", ".join(sorted(overlap)[:4])
        return _SentenceAssessment(
            stance=Stance.SUPPORTING,
            score=round(min(0.92, 0.48 + coverage * 0.42), 3),
            rationale=f"Aligns with claim terms ({matched_terms}) without detected contradictions.",
        )

    return _SentenceAssessment(
        stance=Stance.CONTEXTUAL,
        score=round(0.25 + coverage * 0.35, 3),
        rationale="Provides background context with partial term overlap.",
    )


def analyze_heuristic(
    claim: str,
    raw_evidence: list[RawEvidence],
    *,
    queries: list[str] | None = None,
    warnings: list[str] | None = None,
    analyzer_label: str = "heuristic",
) -> FactCheckRecord:
    """Classify evidence deterministically and synthesize verdict, confidence, and summary."""
    supporting: list[EvidenceItem] = []
    conflicting: list[EvidenceItem] = []
    contextual: list[EvidenceItem] = []

    for raw in raw_evidence:
        sentences = _split_sentences(raw.excerpt) or [raw.excerpt]
        assessments = [_assess_sentence_against_claim(claim, sent) for sent in sentences]

        # Prioritize decisive signals (conflicting or supporting) over generic contextual sentences.
        decisive = [a for a in assessments if a.stance != Stance.CONTEXTUAL]
        if decisive:
            best = max(
                decisive,
                key=lambda a: (1 if a.stance == Stance.CONFLICTING else 0, a.score),
            )
        else:
            best = max(assessments, key=lambda a: a.score)

        combined_score = round(
            min(1.0, max(0.1, (best.score * 0.75) + (raw.retrieval_score * 0.25))), 3
        )
        item = EvidenceItem(
            source_type=raw.source_type,
            source_title=raw.source_title,
            source_url=raw.source_url,
            excerpt=raw.excerpt,
            stance=best.stance,
            relevance_score=combined_score,
            rationale=best.rationale,
        )
        if item.stance == Stance.SUPPORTING:
            supporting.append(item)
        elif item.stance == Stance.CONFLICTING:
            conflicting.append(item)
        else:
            contextual.append(item)

    supporting.sort(key=lambda x: x.relevance_score, reverse=True)
    conflicting.sort(key=lambda x: x.relevance_score, reverse=True)
    contextual.sort(key=lambda x: x.relevance_score, reverse=True)

    verdict, confidence, explanation = _synthesize_verdict(
        claim=claim,
        supporting=supporting,
        conflicting=conflicting,
        contextual=contextual,
    )

    return FactCheckRecord(
        claim=claim,
        verdict=verdict,
        confidence=confidence,
        explanation=explanation,
        analyzer_used=analyzer_label,
        search_queries=queries or [],
        supporting_evidence=supporting,
        conflicting_evidence=conflicting,
        contextual_evidence=contextual,
        retrieval_warnings=warnings or [],
    )


def _synthesize_verdict(
    *,
    claim: str,
    supporting: list[EvidenceItem],
    conflicting: list[EvidenceItem],
    contextual: list[EvidenceItem],
) -> tuple[Verdict, float, str]:
    sup_weight = sum(item.relevance_score for item in supporting)
    con_weight = sum(item.relevance_score for item in conflicting)

    if not supporting and not conflicting:
        if contextual:
            return (
                Verdict.INSUFFICIENT,
                0.3,
                (
                    f"Retrieved {len(contextual)} contextual source(s) for '{claim}', "
                    "but none directly confirmed or contradicted the core assertion."
                ),
            )
        return (
            Verdict.INSUFFICIENT,
            0.15,
            f"No relevant evidence could be retrieved to verify '{claim}'.",
        )

    if supporting and conflicting:
        balance_ratio = min(sup_weight, con_weight) / max(sup_weight, con_weight)
        if balance_ratio >= 0.35:
            confidence = round(min(0.78, max(0.42, 0.45 + 0.1 * len(supporting + conflicting))), 2)
            conflict_note = conflicting[0].rationale
            return (
                Verdict.MIXED,
                confidence,
                (
                    f"Evidence is mixed: {len(supporting)} source(s) support the claim while "
                    f"{len(conflicting)} source(s) conflict with it ({conflict_note})."
                ),
            )

    if sup_weight > con_weight:
        margin = (sup_weight - con_weight) / max(sup_weight + con_weight, 1e-6)
        avg_rel = sup_weight / len(supporting)
        volume_bonus = min(0.14, 0.05 * len(supporting))
        confidence = round(
            min(0.95, max(0.55, 0.52 + avg_rel * 0.25 + margin * 0.12 + volume_bonus)), 2
        )
        extra = (
            f" One minor conflicting signal was noted ({conflicting[0].rationale})."
            if conflicting
            else ""
        )
        return (
            Verdict.SUPPORTED,
            confidence,
            (
                f"Supported by {len(supporting)} retrieved source(s) with high term alignment"
                f"{f' and {len(contextual)} contextual reference(s)' if contextual else ''}.{extra}"
            ),
        )

    # Conflicting outweighs supporting
    margin = (con_weight - sup_weight) / max(sup_weight + con_weight, 1e-6)
    avg_rel = con_weight / len(conflicting)
    volume_bonus = min(0.14, 0.05 * len(conflicting))
    confidence = round(
        min(0.95, max(0.55, 0.54 + avg_rel * 0.25 + margin * 0.12 + volume_bonus)), 2
    )
    top_reasons = "; ".join(dict.fromkeys(item.rationale for item in conflicting[:2]))
    return (
        Verdict.REFUTED,
        confidence,
        (f"Refuted by {len(conflicting)} conflicting source(s): {top_reasons}."),
    )


def _build_llm_prompt(claim: str, evidence: list[RawEvidence]) -> str:
    numbered = []
    for idx, item in enumerate(evidence):
        numbered.append(
            {
                "index": idx,
                "source_title": item.source_title,
                "source_url": item.source_url,
                "excerpt": item.excerpt,
            }
        )
    schema_hint = {
        "verdict": "Supported | Refuted | Mixed / Disputed | Insufficient Evidence",
        "confidence": 0.85,
        "explanation": "Concise plain-language summary of why the evidence supports or refutes the claim.",
        "items": [
            {
                "index": 0,
                "stance": "supporting | conflicting | contextual",
                "relevance_score": 0.9,
                "rationale": "Short explanation of how this source relates to the claim.",
            }
        ],
    }
    return (
        "You are an objective fact-checking analyst. Classify each evidence item against the claim "
        "as 'supporting', 'conflicting', or 'contextual', then produce an overall verdict.\n\n"
        f"Claim: {claim}\n\n"
        f"Evidence JSON:\n{json.dumps(numbered, indent=2)}\n\n"
        f"Respond ONLY with valid JSON matching this schema:\n{json.dumps(schema_hint, indent=2)}"
    )


def _extract_json_object(raw_text: str) -> dict[str, object]:
    """Parse JSON even if wrapped in markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON root must be an object.")
    return parsed


def _parse_verdict(value: object) -> Verdict:
    text = str(value or "").strip().lower()
    mapping = {
        "supported": Verdict.SUPPORTED,
        "refuted": Verdict.REFUTED,
        "mixed / disputed": Verdict.MIXED,
        "mixed": Verdict.MIXED,
        "disputed": Verdict.MIXED,
        "insufficient evidence": Verdict.INSUFFICIENT,
        "insufficient": Verdict.INSUFFICIENT,
    }
    return mapping.get(text, Verdict.INSUFFICIENT)


def _parse_stance(value: object) -> Stance:
    text = str(value or "").strip().lower()
    if text == "supporting":
        return Stance.SUPPORTING
    if text == "conflicting":
        return Stance.CONFLICTING
    return Stance.CONTEXTUAL


class EvidenceVerifier:
    """Verifies claims against retrieved evidence via LLM backends or heuristic analysis."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._transport = transport

    def resolve_provider(self, override: str | None = None) -> str:
        """Determine which analyzer backend to use based on config and overrides."""
        selected = (override or self.settings.llm_provider or "auto").strip().lower()
        if selected != "auto":
            return selected
        if self.settings.gemini_api_key:
            return "gemini"
        if self.settings.openai_api_key:
            return "openai"
        return "heuristic"

    async def verify(
        self,
        claim: str,
        raw_evidence: list[RawEvidence],
        *,
        queries: list[str] | None = None,
        warnings: list[str] | None = None,
        provider_override: str | None = None,
    ) -> FactCheckRecord:
        """Analyze retrieved evidence and return a structured FactCheckRecord."""
        if not raw_evidence:
            return analyze_heuristic(
                claim,
                [],
                queries=queries,
                warnings=warnings,
                analyzer_label="heuristic",
            )

        provider = self.resolve_provider(provider_override)
        if provider == "heuristic":
            return analyze_heuristic(
                claim,
                raw_evidence,
                queries=queries,
                warnings=warnings,
                analyzer_label="heuristic",
            )

        try:
            if provider == "ollama":
                parsed = await self._call_ollama(claim, raw_evidence)
                label = f"ollama:{self.settings.ollama_model}"
            elif provider == "gemini":
                parsed = await self._call_gemini(claim, raw_evidence)
                label = f"gemini:{self.settings.gemini_model}"
            elif provider == "openai":
                parsed = await self._call_openai(claim, raw_evidence)
                label = f"openai:{self.settings.openai_model}"
            else:
                raise ValueError(f"Unknown LLM provider '{provider}'.")

            return self._build_record_from_llm(
                claim=claim,
                raw_evidence=raw_evidence,
                llm_data=parsed,
                analyzer_label=label,
                queries=queries,
                warnings=warnings,
            )
        except Exception as exc:
            fallback_warnings = [
                *(warnings or []),
                f"LLM provider '{provider}' failed ({exc}); used heuristic analyzer.",
            ]
            return analyze_heuristic(
                claim,
                raw_evidence,
                queries=queries,
                warnings=fallback_warnings,
                analyzer_label=f"heuristic (fallback from {provider})",
            )

    async def _call_ollama(self, claim: str, evidence: list[RawEvidence]) -> dict[str, object]:
        prompt = _build_llm_prompt(claim, evidence)
        async with httpx.AsyncClient(
            timeout=self.settings.request_timeout,
            transport=self._transport,
        ) as client:
            resp = await client.post(
                f"{self.settings.ollama_base_url}/api/chat",
                json={
                    "model": self.settings.ollama_model,
                    "stream": False,
                    "format": "json",
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            data = resp.json()
        content = data.get("message", {}).get("content", "")
        return _extract_json_object(str(content))

    async def _call_gemini(self, claim: str, evidence: list[RawEvidence]) -> dict[str, object]:
        if not self.settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")
        prompt = _build_llm_prompt(claim, evidence)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent"
        )
        async with httpx.AsyncClient(
            timeout=self.settings.request_timeout,
            transport=self._transport,
        ) as client:
            resp = await client.post(
                url,
                params={"key": self.settings.gemini_api_key},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0.1,
                        "responseMimeType": "application/json",
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise ValueError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts)
        return _extract_json_object(text)

    async def _call_openai(self, claim: str, evidence: list[RawEvidence]) -> dict[str, object]:
        if not self.settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured.")
        prompt = _build_llm_prompt(claim, evidence)
        async with httpx.AsyncClient(
            timeout=self.settings.request_timeout,
            transport=self._transport,
        ) as client:
            resp = await client.post(
                f"{self.settings.openai_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                json={
                    "model": self.settings.openai_model,
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            raise ValueError("OpenAI-compatible endpoint returned no choices.")
        content = choices[0].get("message", {}).get("content", "")
        return _extract_json_object(str(content))

    @staticmethod
    def _build_record_from_llm(
        *,
        claim: str,
        raw_evidence: list[RawEvidence],
        llm_data: dict[str, object],
        analyzer_label: str,
        queries: list[str] | None,
        warnings: list[str] | None,
    ) -> FactCheckRecord:
        verdict = _parse_verdict(llm_data.get("verdict"))
        try:
            confidence = float(llm_data.get("confidence", 0.5))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = round(min(1.0, max(0.0, confidence)), 2)

        explanation = str(llm_data.get("explanation", "")).strip()
        if not explanation:
            explanation = f"Verdict '{verdict.value}' determined by {analyzer_label}."

        raw_items = llm_data.get("items", [])
        classified_by_idx: dict[int, tuple[Stance, float, str]] = {}
        if isinstance(raw_items, list):
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                try:
                    idx = int(entry.get("index", -1))
                except (TypeError, ValueError):
                    continue
                if 0 <= idx < len(raw_evidence):
                    stance = _parse_stance(entry.get("stance"))
                    try:
                        rel = float(entry.get("relevance_score", raw_evidence[idx].retrieval_score))
                    except (TypeError, ValueError):
                        rel = raw_evidence[idx].retrieval_score
                    rel = round(min(1.0, max(0.0, rel)), 3)
                    rationale = str(entry.get("rationale", "")).strip()
                    classified_by_idx[idx] = (stance, rel, rationale)

        supporting: list[EvidenceItem] = []
        conflicting: list[EvidenceItem] = []
        contextual: list[EvidenceItem] = []

        for idx, raw in enumerate(raw_evidence):
            stance, rel, rationale = classified_by_idx.get(
                idx,
                (Stance.CONTEXTUAL, raw.retrieval_score, "Classified as contextual background."),
            )
            item = EvidenceItem(
                source_type=raw.source_type,
                source_title=raw.source_title,
                source_url=raw.source_url,
                excerpt=raw.excerpt,
                stance=stance,
                relevance_score=rel,
                rationale=rationale,
            )
            if stance == Stance.SUPPORTING:
                supporting.append(item)
            elif stance == Stance.CONFLICTING:
                conflicting.append(item)
            else:
                contextual.append(item)

        return FactCheckRecord(
            claim=claim,
            verdict=verdict,
            confidence=confidence,
            explanation=explanation,
            analyzer_used=analyzer_label,
            search_queries=queries or [],
            supporting_evidence=supporting,
            conflicting_evidence=conflicting,
            contextual_evidence=contextual,
            retrieval_warnings=warnings or [],
        )
