"""Tests for multi-source evidence retrieval, HTML extraction, and SSRF protection."""

from __future__ import annotations

import json

import httpx
import pytest

from fact_checker.config import Settings
from fact_checker.services.retriever import (
    EvidenceRetriever,
    UnsafeURLError,
    build_search_queries,
    extract_html_evidence,
    validate_public_url,
)


def _public_resolver(_hostname: str) -> list[str]:
    return ["93.184.216.34"]


def test_build_search_queries_removes_negation_and_stopwords() -> None:
    queries = build_search_queries("The Eiffel Tower was never built in London.")
    assert queries
    joined = " ".join(queries).lower()
    assert "eiffel" in joined
    assert "tower" in joined
    assert "never" not in queries[0].lower()


def test_extract_html_evidence_removes_boilerplate_and_ranks_paragraphs() -> None:
    html = """
    <html>
      <head><title>Eiffel Tower Facts</title></head>
      <body>
        <nav>Home | About | Contact</nav>
        <script>console.log("ignore me");</script>
        <article>
          <p>Paris hosts many popular cafés and bakeries across every district.</p>
          <p>The Eiffel Tower was completed in 1889 on the Champ de Mars in Paris, France.</p>
        </article>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    title, excerpt = extract_html_evidence(
        html,
        "https://example.org/eiffel",
        "The Eiffel Tower was completed in 1889",
    )
    assert title == "Eiffel Tower Facts"
    assert "1889" in excerpt
    assert "ignore me" not in excerpt
    assert "Copyright 2026" not in excerpt


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.org/file.txt",
        "http://localhost/admin",
        "http://127.0.0.1:8080/secret",
        "http://10.0.0.5/internal",
        "http://172.16.10.1/status",
        "http://192.168.1.1/router",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/local",
        "http://[::ffff:127.0.0.1]/mapped",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://service.internal/api",
        "https://user:pass@example.org/",
    ],
)
def test_validate_public_url_blocks_ssrf_targets(bad_url: str) -> None:
    with pytest.raises(UnsafeURLError):
        validate_public_url(bad_url, allow_private=False, resolver=_public_resolver)


def test_validate_public_url_blocks_dns_rebinding_to_private_ip() -> None:
    def _private_dns(_hostname: str) -> list[str]:
        return ["93.184.216.34", "10.20.30.40"]

    with pytest.raises(UnsafeURLError, match="Blocked non-public resolved IP"):
        validate_public_url("https://rebind.example.org/data", resolver=_private_dns)


def test_validate_public_url_allows_private_when_flag_enabled() -> None:
    url = "http://127.0.0.1:8080/test"
    assert validate_public_url(url, allow_private=True) == url


async def test_retriever_fetches_wikipedia_ddg_and_html_concurrently(
    tmp_settings: Settings,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "en.wikipedia.org/w/api.php" in url:
            return httpx.Response(
                200,
                json={"query": {"search": [{"title": "Eiffel Tower"}]}},
            )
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
                    "AbstractText": "Constructed from 1887 to 1889 as the centerpiece of the 1889 World's Fair in Paris.",
                    "AbstractURL": "https://duckduckgo.com/Eiffel_Tower",
                    "RelatedTopics": [
                        {
                            "Text": "Champ de Mars — public greenspace in Paris where the tower stands.",
                            "FirstURL": "https://duckduckgo.com/Champ_de_Mars",
                        }
                    ],
                },
            )
        if "example.org/reference" in url:
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text=(
                    "<html><head><title>Paris Landmark Archive</title></head>"
                    "<body><main><p>Gustave Eiffel's company designed the tower for the 1889 Exposition Universelle in Paris.</p></main></body></html>"
                ),
            )
        return httpx.Response(404, json={"error": "not found"})

    retriever = EvidenceRetriever(
        tmp_settings,
        transport=httpx.MockTransport(handler),
        resolver=_public_resolver,
    )
    result = await retriever.retrieve(
        "The Eiffel Tower was completed in 1889 in Paris.",
        source_urls=["https://example.org/reference"],
    )

    assert result.queries
    assert not result.warnings
    source_types = {item.source_type for item in result.evidence}
    assert {"wikipedia", "duckduckgo", "web_url"} <= source_types
    web_item = next(item for item in result.evidence if item.source_type == "web_url")
    assert web_item.source_title == "Paris Landmark Archive"
    assert "1889" in web_item.excerpt


async def test_retriever_blocks_redirect_ssrf(tmp_settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "example.org/redirect-to-metadata" in url:
            return httpx.Response(
                302,
                headers={"Location": "http://169.254.169.254/latest/meta-data/"},
            )
        if "en.wikipedia.org/w/api.php" in url:
            return httpx.Response(200, json={"query": {"search": []}})
        if "api.duckduckgo.com" in url:
            return httpx.Response(200, json={})
        raise AssertionError(f"Unexpected request made to {url}")

    retriever = EvidenceRetriever(
        tmp_settings,
        transport=httpx.MockTransport(handler),
        resolver=_public_resolver,
    )
    with pytest.raises(UnsafeURLError):
        await retriever.retrieve(
            "Cloud metadata test claim",
            source_urls=["https://example.org/redirect-to-metadata"],
        )


async def test_retriever_handles_partial_api_errors_gracefully(tmp_settings: Settings) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "en.wikipedia.org/w/api.php" in url:
            return httpx.Response(503, text="Service Unavailable")
        if "api.duckduckgo.com" in url:
            return httpx.Response(
                200,
                content=json.dumps(
                    {
                        "Heading": "Water",
                        "AbstractText": "Pure water boils at 100 degrees Celsius at standard atmospheric pressure.",
                        "AbstractURL": "https://duckduckgo.com/Water",
                        "RelatedTopics": [],
                    }
                ).encode("utf-8"),
                headers={"content-type": "application/json"},
            )
        return httpx.Response(404)

    retriever = EvidenceRetriever(
        tmp_settings,
        transport=httpx.MockTransport(handler),
        resolver=_public_resolver,
    )
    result = await retriever.retrieve("Water boils at 100 degrees Celsius")
    assert len(result.evidence) == 1
    assert result.evidence[0].source_type == "duckduckgo"
    assert len(result.warnings) == 1
