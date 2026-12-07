"""Concurrent evidence retrieval from Wikipedia, DuckDuckGo, and reference URLs."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import quote, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from fact_checker.config import Settings
from fact_checker.models import RawEvidence

WIKIPEDIA_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_SUMMARY_BASE = "https://en.wikipedia.org/api/rest_v1/page/summary/"
DUCKDUCKGO_API_URL = "https://api.duckduckgo.com/"

MAX_REDIRECTS = 5
MAX_HTML_BYTES = 1_500_000
MAX_EXCERPT_CHARS = 700

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "must",
        "never",
        "no",
        "nor",
        "not",
        "of",
        "on",
        "or",
        "our",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "true",
        "false",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "claim",
        "claims",
        "actually",
        "really",
    }
)

BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata.goog",
    }
)

ResolverFn = Callable[[str], list[str]]


class UnsafeURLError(ValueError):
    """Raised when a user-supplied or redirected URL fails SSRF safety checks."""


@dataclass(slots=True)
class RetrievalResult:
    """Result bundle from concurrent multi-source evidence retrieval."""

    queries: list[str]
    evidence: list[RawEvidence] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address belongs to a private, loopback, or reserved range."""
    if (
        isinstance(ip_obj, ipaddress.IPv6Address)
        and ip_obj.ipv4_mapped is not None
        and _is_blocked_ip(ip_obj.ipv4_mapped)
    ):
        return True
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def _default_resolve(hostname: str) -> list[str]:
    """Resolve a hostname into unique IP address strings using the system resolver."""
    infos = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            ip_str = str(sockaddr[0]).split("%", 1)[0]
            if ip_str not in ips:
                ips.append(ip_str)
    return ips


def validate_public_url(
    url: str,
    *,
    allow_private: bool = False,
    resolver: ResolverFn | None = None,
) -> str:
    """Validate that a URL uses HTTP(S) and resolves only to public IP addresses."""
    candidate = url.strip()
    parsed = urlparse(candidate)

    if parsed.scheme.lower() not in {"http", "https"}:
        raise UnsafeURLError(
            f"Unsupported URL scheme '{parsed.scheme or 'none'}'; only http/https are allowed."
        )

    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs containing embedded credentials are not permitted.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise UnsafeURLError("URL must include a valid hostname.")

    if allow_private:
        return candidate

    if hostname in BLOCKED_HOSTNAMES or hostname.endswith((".local", ".internal", ".localhost")):
        raise UnsafeURLError(f"Blocked internal hostname '{hostname}'.")

    # Check IP literals directly before attempting DNS resolution.
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_blocked_ip(ip_literal):
            raise UnsafeURLError(f"Blocked non-public IP address '{ip_literal}'.")
        return candidate

    resolve_fn = resolver or _default_resolve
    try:
        resolved_ips = resolve_fn(hostname)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    if not resolved_ips:
        raise UnsafeURLError(f"Hostname '{hostname}' did not resolve to any IP address.")

    for ip_str in resolved_ips:
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise UnsafeURLError(f"Invalid resolved IP '{ip_str}' for '{hostname}'.") from exc
        if _is_blocked_ip(ip_obj):
            raise UnsafeURLError(
                f"Blocked non-public resolved IP '{ip_obj}' for hostname '{hostname}'."
            )

    return candidate


def _tokenize_keywords(text: str) -> list[str]:
    """Extract normalized non-stopword tokens from text preserving order."""
    tokens = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?", text)
    keywords: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        lower = token.lower()
        if lower in STOPWORDS or len(lower) <= 1:
            continue
        if lower not in seen:
            seen.add(lower)
            keywords.append(token)
    return keywords


def build_search_queries(claim: str) -> list[str]:
    """Construct concise, high-recall search queries from a natural-language claim."""
    normalized = " ".join(claim.strip().strip("\"'").split()).rstrip(".?!")
    if not normalized:
        return []

    queries: list[str] = []

    def _add(query: str) -> None:
        q = " ".join(query.split()).strip()
        if q and q.lower() not in {existing.lower() for existing in queries}:
            queries.append(q)

    keywords = _tokenize_keywords(normalized)
    if keywords:
        _add(" ".join(keywords[:8]))

    # Extract capitalized entity spans (e.g., "Eiffel Tower", "Apollo 11").
    entities = re.findall(r"\b(?:[A-Z][A-Za-z0-9'-]+(?:\s+[A-Z0-9][A-Za-z0-9'-]+)*)\b", normalized)
    if entities:
        entity_query = " ".join(entities[:3])
        if len(entity_query.split()) >= 2 or len(entity_query) >= 4:
            _add(entity_query)

    _add(normalized[:160])
    return queries[:3]


def _score_relevance(claim_keywords: set[str], text: str) -> float:
    """Compute a simple lexical overlap score in [0.1, 1.0]."""
    if not claim_keywords or not text:
        return 0.25
    text_tokens = {t.lower() for t in re.findall(r"[A-Za-z0-9]+", text)}
    overlap = len(claim_keywords & text_tokens)
    ratio = overlap / max(1, len(claim_keywords))
    return round(min(1.0, max(0.15, 0.2 + ratio * 0.8)), 3)


def _condense_text(text: str, max_chars: int = MAX_EXCERPT_CHARS) -> str:
    """Collapse excessive whitespace and truncate cleanly at a word boundary."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    truncated = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
    return f"{truncated}..."


def extract_html_evidence(
    html: str,
    url: str,
    claim: str,
    max_chars: int = MAX_EXCERPT_CHARS,
) -> tuple[str, str]:
    """Extract page title and the most claim-relevant excerpt using BeautifulSoup4."""
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside"]):
        tag.decompose()

    title = ""
    if soup.title and soup.title.string:
        title = " ".join(soup.title.string.split())
    if not title:
        h1 = soup.find("h1")
        if h1:
            title = " ".join(h1.get_text(" ", strip=True).split())
    if not title:
        title = urlparse(url).netloc or url

    claim_keywords = {k.lower() for k in _tokenize_keywords(claim)}

    candidates: list[str] = []
    meta_desc = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if meta_desc and meta_desc.get("content"):
        desc_text = " ".join(str(meta_desc["content"]).split())
        if len(desc_text) >= 40:
            candidates.append(desc_text)

    content_root = soup.find("article") or soup.find("main") or soup.body or soup
    for para in content_root.find_all(["p", "li"]):
        text = " ".join(para.get_text(" ", strip=True).split())
        if len(text) >= 40:
            candidates.append(text)

    if not candidates:
        body_text = " ".join(content_root.get_text(" ", strip=True).split())
        return title, _condense_text(body_text or "No readable text extracted.", max_chars)

    # Rank candidate paragraphs by claim-keyword overlap while keeping top-2 informative spans.
    ranked = sorted(
        candidates,
        key=lambda p: (
            _score_relevance(claim_keywords, p),
            min(len(p), 300),
        ),
        reverse=True,
    )
    selected: list[str] = []
    total_len = 0
    for snippet in ranked:
        if snippet in selected:
            continue
        if total_len > 0 and total_len + len(snippet) > max_chars:
            break
        selected.append(snippet)
        total_len += len(snippet) + 1
        if len(selected) >= 3:
            break

    return title, _condense_text(" ".join(selected), max_chars)


class EvidenceRetriever:
    """Async multi-source evidence retriever with SSRF-hardened URL fetching."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        resolver: ResolverFn | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._transport = transport
        self._resolver = resolver

    def _build_client(self, *, follow_redirects: bool = True) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=self.settings.request_timeout,
            headers={"User-Agent": self.settings.user_agent},
            transport=self._transport,
            follow_redirects=follow_redirects,
        )

    async def retrieve(
        self,
        claim: str,
        *,
        source_urls: list[str] | None = None,
        max_sources: int | None = None,
    ) -> RetrievalResult:
        """Retrieve evidence concurrently from Wikipedia, DuckDuckGo, and optional URLs."""
        queries = build_search_queries(claim)
        if not queries:
            return RetrievalResult(queries=[], evidence=[], warnings=["Empty claim provided."])

        # Validate all user-supplied reference URLs upfront before any network I/O.
        validated_urls: list[str] = []
        for raw_url in source_urls or []:
            cleaned = validate_public_url(
                raw_url,
                allow_private=self.settings.allow_private_urls,
                resolver=self._resolver,
            )
            if cleaned not in validated_urls:
                validated_urls.append(cleaned)

        primary_query = queries[0]
        claim_keywords = {k.lower() for k in _tokenize_keywords(claim)}
        warnings: list[str] = []
        collected: list[RawEvidence] = []

        async with self._build_client(follow_redirects=True) as api_client:
            tasks: list[asyncio.Future[list[RawEvidence]] | asyncio.Task[list[RawEvidence]]] = [
                asyncio.create_task(self._fetch_wikipedia(api_client, queries, claim_keywords)),
                asyncio.create_task(
                    self._fetch_duckduckgo(api_client, primary_query, claim_keywords)
                ),
            ]
            url_tasks = [
                asyncio.create_task(self._fetch_reference_url(url, claim)) for url in validated_urls
            ]

            results = await asyncio.gather(*tasks, *url_tasks, return_exceptions=True)

        for idx, res in enumerate(results):
            if isinstance(res, UnsafeURLError):
                raise res
            if isinstance(res, Exception):
                source_label = "API search" if idx < 2 else f"URL {validated_urls[idx - 2]}"
                warnings.append(f"{source_label} failed: {res}")
                continue
            collected.extend(res)

        deduped = self._deduplicate_and_rank(collected, max_sources or self.settings.max_sources)
        return RetrievalResult(queries=queries, evidence=deduped, warnings=warnings)

    async def _fetch_wikipedia(
        self,
        client: httpx.AsyncClient,
        queries: list[str],
        claim_keywords: set[str],
    ) -> list[RawEvidence]:
        titles: list[str] = []
        for query in queries[:2]:
            resp = await client.get(
                WIKIPEDIA_SEARCH_URL,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": 4,
                    "format": "json",
                    "utf8": 1,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("query", {}).get("search", []):
                title = str(item.get("title", "")).strip()
                if title and title not in titles:
                    titles.append(title)
            if len(titles) >= 4:
                break

        if not titles:
            return []

        async def _get_summary(title: str) -> RawEvidence | None:
            encoded = quote(title.replace(" ", "_"), safe="")
            resp = await client.get(f"{WIKIPEDIA_SUMMARY_BASE}{encoded}")
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            extract = str(data.get("extract", "")).strip()
            if not extract:
                return None
            page_url = (
                data.get("content_urls", {}).get("desktop", {}).get("page")
                or f"https://en.wikipedia.org/wiki/{encoded}"
            )
            page_title = str(data.get("title") or title)
            return RawEvidence(
                source_type="wikipedia",
                source_title=f"Wikipedia: {page_title}",
                source_url=str(page_url),
                excerpt=_condense_text(extract),
                retrieval_score=_score_relevance(claim_keywords, f"{page_title} {extract}"),
            )

        summary_results = await asyncio.gather(
            *[_get_summary(t) for t in titles[:4]],
            return_exceptions=True,
        )
        items: list[RawEvidence] = []
        for res in summary_results:
            if isinstance(res, RawEvidence):
                items.append(res)
        return items

    async def _fetch_duckduckgo(
        self,
        client: httpx.AsyncClient,
        query: str,
        claim_keywords: set[str],
    ) -> list[RawEvidence]:
        resp = await client.get(
            DUCKDUCKGO_API_URL,
            params={
                "q": query,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1,
            },
        )
        resp.raise_for_status()
        data = resp.json()

        items: list[RawEvidence] = []
        abstract_text = str(data.get("AbstractText", "")).strip()
        abstract_url = str(data.get("AbstractURL", "")).strip()
        heading = str(data.get("Heading", "")).strip() or "DuckDuckGo Instant Answer"

        if abstract_text:
            items.append(
                RawEvidence(
                    source_type="duckduckgo",
                    source_title=f"DuckDuckGo: {heading}",
                    source_url=abstract_url or f"https://duckduckgo.com/?q={quote(query)}",
                    excerpt=_condense_text(abstract_text),
                    retrieval_score=_score_relevance(claim_keywords, f"{heading} {abstract_text}"),
                )
            )

        def _iter_topics(raw_topics: list[object]) -> list[dict[str, object]]:
            flat: list[dict[str, object]] = []
            for entry in raw_topics:
                if not isinstance(entry, dict):
                    continue
                if "Topics" in entry and isinstance(entry["Topics"], list):
                    for nested in entry["Topics"]:
                        if isinstance(nested, dict):
                            flat.append(nested)
                else:
                    flat.append(entry)
            return flat

        for topic in _iter_topics(data.get("RelatedTopics", []))[:4]:
            text = str(topic.get("Text", "")).strip()
            first_url = str(topic.get("FirstURL", "")).strip()
            if not text or not first_url:
                continue
            items.append(
                RawEvidence(
                    source_type="duckduckgo",
                    source_title=f"DuckDuckGo Related: {_condense_text(text, 70)}",
                    source_url=first_url,
                    excerpt=_condense_text(text),
                    retrieval_score=_score_relevance(claim_keywords, text),
                )
            )

        return items

    async def _fetch_reference_url(self, url: str, claim: str) -> list[RawEvidence]:
        """Fetch and extract a user-provided URL, validating every redirect hop."""
        claim_keywords = {k.lower() for k in _tokenize_keywords(claim)}
        current_url = validate_public_url(
            url,
            allow_private=self.settings.allow_private_urls,
            resolver=self._resolver,
        )

        async with self._build_client(follow_redirects=False) as client:
            response: httpx.Response | None = None
            for _ in range(MAX_REDIRECTS + 1):
                resp = await client.get(current_url)
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        break
                    next_url = urljoin(current_url, location)
                    current_url = validate_public_url(
                        next_url,
                        allow_private=self.settings.allow_private_urls,
                        resolver=self._resolver,
                    )
                    continue
                response = resp
                break

        if response is None:
            raise ValueError(f"Exceeded maximum redirects ({MAX_REDIRECTS}) for {url}")

        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        raw_text = response.text[:MAX_HTML_BYTES]

        if "html" in content_type or "<html" in raw_text[:500].lower():
            title, excerpt = extract_html_evidence(raw_text, current_url, claim)
        else:
            title = urlparse(current_url).netloc or current_url
            excerpt = _condense_text(raw_text)

        if not excerpt:
            return []

        return [
            RawEvidence(
                source_type="web_url",
                source_title=title,
                source_url=current_url,
                excerpt=excerpt,
                retrieval_score=max(0.55, _score_relevance(claim_keywords, f"{title} {excerpt}")),
            )
        ]

    @staticmethod
    def _deduplicate_and_rank(items: list[RawEvidence], limit: int) -> list[RawEvidence]:
        """Deduplicate evidence by canonical URL while preserving highest-scoring items."""
        by_url: dict[str, RawEvidence] = {}
        for item in items:
            key = item.source_url.rstrip("/").lower()
            existing = by_url.get(key)
            if existing is None or item.retrieval_score > existing.retrieval_score:
                by_url[key] = item

        # Keep user-provided web_url sources prioritized alongside high-relevance API items.
        ordered = sorted(
            by_url.values(),
            key=lambda ev: (1 if ev.source_type == "web_url" else 0, ev.retrieval_score),
            reverse=True,
        )
        return ordered[:limit]
