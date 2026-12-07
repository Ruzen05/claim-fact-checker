"""FastAPI web application and dark-mode Claim Fact-Checker dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse

from fact_checker import __version__
from fact_checker.config import Settings
from fact_checker.db import Database
from fact_checker.models import CheckRequest, FactCheckRecord, FactCheckSummary
from fact_checker.services.pipeline import FactCheckPipeline
from fact_checker.services.retriever import EvidenceRetriever, UnsafeURLError
from fact_checker.services.verifier import EvidenceVerifier

DARK_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Claim Fact-Checker</title>
  <style>
    :root {
      --bg: #070b14;
      --surface: #0f172a;
      --surface-2: #162036;
      --border: #24324d;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --support: #10b981;
      --support-bg: rgba(16, 185, 129, 0.12);
      --conflict: #f43f5e;
      --conflict-bg: rgba(244, 63, 94, 0.12);
      --mixed: #f59e0b;
      --mixed-bg: rgba(245, 158, 11, 0.12);
      --insufficient: #64748b;
      --insufficient-bg: rgba(100, 116, 139, 0.15);
      --context: #60a5fa;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top right, #111d38 0%, var(--bg) 52%);
      color: var(--text);
      min-height: 100vh;
      line-height: 1.5;
    }
    .container {
      max-width: 1240px;
      margin: 0 auto;
      padding: 28px 20px 56px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 16px;
      margin-bottom: 24px;
      flex-wrap: wrap;
    }
    h1 {
      margin: 0;
      font-size: 1.85rem;
      letter-spacing: -0.02em;
    }
    .subtitle {
      color: var(--muted);
      margin: 4px 0 0;
      font-size: 0.95rem;
    }
    .badge-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.78rem;
      padding: 5px 11px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
    }
    .card {
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      box-shadow: 0 14px 35px rgba(0, 0, 0, 0.35);
    }
    .form-grid {
      display: grid;
      grid-template-columns: 1fr 220px;
      gap: 14px;
      align-items: start;
    }
    @media (max-width: 820px) {
      .form-grid { grid-template-columns: 1fr; }
    }
    label {
      display: block;
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    textarea, select, input {
      width: 100%;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      color: var(--text);
      padding: 11px 13px;
      font: inherit;
      outline: none;
      transition: border-color 0.15s ease;
    }
    textarea:focus, select:focus, input:focus {
      border-color: var(--accent);
    }
    .actions {
      display: flex;
      gap: 12px;
      align-items: center;
      margin-top: 14px;
      flex-wrap: wrap;
    }
    button {
      background: linear-gradient(135deg, #0284c7, #2563eb);
      color: #fff;
      border: none;
      border-radius: 10px;
      padding: 11px 20px;
      font: inherit;
      font-weight: 600;
      cursor: pointer;
      transition: opacity 0.15s ease, transform 0.1s ease;
    }
    button:hover { opacity: 0.94; }
    button:active { transform: translateY(1px); }
    button:disabled { opacity: 0.55; cursor: wait; }
    .sample-btn {
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--muted);
      padding: 8px 12px;
      font-size: 0.84rem;
    }
    .error-banner {
      margin-top: 16px;
      padding: 12px 16px;
      border-radius: 10px;
      border: 1px solid var(--conflict);
      background: var(--conflict-bg);
      color: #fecdd3;
      display: none;
    }
    .verdict-banner {
      margin-top: 24px;
      border-radius: 14px;
      padding: 20px 22px;
      border: 1px solid var(--border);
      display: none;
    }
    .verdict-Supported { border-color: var(--support); background: var(--support-bg); }
    .verdict-Refuted { border-color: var(--conflict); background: var(--conflict-bg); }
    .verdict-Mixed { border-color: var(--mixed); background: var(--mixed-bg); }
    .verdict-Insufficient { border-color: var(--insufficient); background: var(--insufficient-bg); }
    .verdict-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    .verdict-label {
      font-size: 1.4rem;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .meta-row {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      font-size: 0.85rem;
      color: var(--muted);
    }
    .explanation {
      margin: 12px 0 0;
      font-size: 1rem;
      color: #f8fafc;
    }
    .evidence-grid {
      margin-top: 22px;
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px;
    }
    @media (max-width: 900px) {
      .evidence-grid { grid-template-columns: 1fr; }
    }
    .column-card {
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
      min-height: 220px;
    }
    .column-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 14px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--border);
    }
    .column-title {
      font-size: 1.05rem;
      font-weight: 700;
      margin: 0;
    }
    .support-title { color: #34d399; }
    .conflict-title { color: #fb7185; }
    .context-title { color: #93c5fd; }
    .count-badge {
      font-size: 0.8rem;
      font-weight: 700;
      padding: 3px 10px;
      border-radius: 999px;
      background: var(--surface-2);
      border: 1px solid var(--border);
    }
    .evidence-item {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 13px;
      margin-bottom: 12px;
    }
    .evidence-item:last-child { margin-bottom: 0; }
    .evidence-title {
      font-weight: 600;
      font-size: 0.95rem;
      margin-bottom: 4px;
    }
    .evidence-link {
      color: var(--accent);
      text-decoration: none;
      word-break: break-all;
      font-size: 0.8rem;
    }
    .evidence-link:hover { text-decoration: underline; }
    .evidence-excerpt {
      margin: 9px 0 6px;
      font-size: 0.9rem;
      color: #cbd5e1;
    }
    .evidence-rationale {
      font-size: 0.82rem;
      color: var(--muted);
      font-style: italic;
    }
    .empty-note {
      color: var(--muted);
      font-size: 0.9rem;
    }
    .contextual-section, .history-section {
      margin-top: 22px;
    }
    .history-list {
      display: grid;
      gap: 10px;
      margin-top: 12px;
    }
    .history-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 11px 14px;
      border-radius: 10px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      cursor: pointer;
      transition: border-color 0.15s ease;
      text-align: left;
      width: 100%;
    }
    .history-row:hover { border-color: var(--accent); }
    .history-claim {
      font-weight: 500;
      color: var(--text);
    }
    .history-meta {
      font-size: 0.82rem;
      color: var(--muted);
      white-space: nowrap;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Claim Fact-Checker</h1>
        <p class="subtitle">Multi-source evidence retrieval, SSRF-safe page inspection, and stance classification</p>
      </div>
      <span class="badge-pill">FastAPI + Async SQLite + Stance Verifier</span>
    </header>

    <section class="card">
      <form id="check-form">
        <div class="form-grid">
          <div>
            <label for="claim-input">Claim to Verify</label>
            <textarea id="claim-input" rows="3" placeholder="e.g. The Eiffel Tower was completed in 1889 in Paris." required></textarea>
          </div>
          <div>
            <label for="provider-select">Analyzer Backend</label>
            <select id="provider-select">
              <option value="auto" selected>Auto (LLM or Heuristic)</option>
              <option value="heuristic">Deterministic Heuristic</option>
              <option value="ollama">Ollama</option>
              <option value="gemini">Gemini</option>
              <option value="openai">OpenAI-Compatible</option>
            </select>
          </div>
        </div>
        <div style="margin-top: 12px;">
          <label for="urls-input">Optional Reference URLs (one per line, SSRF-validated)</label>
          <textarea id="urls-input" rows="2" placeholder="https://example.org/article"></textarea>
        </div>
        <div class="actions">
          <button id="submit-btn" type="submit">Verify Claim</button>
          <button type="button" class="sample-btn" data-claim="The Eiffel Tower was completed in 1889 in Paris.">Sample: Supported</button>
          <button type="button" class="sample-btn" data-claim="The Eiffel Tower was completed in 1920 in London.">Sample: Refuted</button>
        </div>
      </form>
      <div id="error-banner" class="error-banner"></div>
    </section>

    <section id="verdict-banner" class="verdict-banner">
      <div class="verdict-top">
        <div id="verdict-label" class="verdict-label"></div>
        <div class="meta-row">
          <span id="confidence-badge" class="badge-pill"></span>
          <span id="analyzer-badge" class="badge-pill"></span>
        </div>
      </div>
      <p id="verdict-explanation" class="explanation"></p>
      <div id="queries-row" class="meta-row" style="margin-top: 10px;"></div>
    </section>

    <section id="evidence-section" style="display: none;">
      <div class="evidence-grid">
        <div class="column-card">
          <div class="column-header">
            <h2 class="column-title support-title">Supporting Evidence</h2>
            <span id="supporting-count" class="count-badge">0</span>
          </div>
          <div id="supporting-list"></div>
        </div>
        <div class="column-card">
          <div class="column-header">
            <h2 class="column-title conflict-title">Conflicting Evidence</h2>
            <span id="conflicting-count" class="count-badge">0</span>
          </div>
          <div id="conflicting-list"></div>
        </div>
      </div>

      <div id="contextual-section" class="column-card contextual-section" style="display: none;">
        <div class="column-header">
          <h2 class="column-title context-title">Contextual Evidence</h2>
          <span id="contextual-count" class="count-badge">0</span>
        </div>
        <div id="contextual-list"></div>
      </div>
    </section>

    <section class="card history-section">
      <div class="column-header" style="margin-bottom: 8px;">
        <h2 class="column-title" style="margin: 0;">Recent Fact Checks</h2>
        <span id="history-count" class="count-badge">0</span>
      </div>
      <div id="history-list" class="history-list"></div>
    </section>
  </div>

  <script>
    const form = document.getElementById("check-form");
    const claimInput = document.getElementById("claim-input");
    const urlsInput = document.getElementById("urls-input");
    const providerSelect = document.getElementById("provider-select");
    const submitBtn = document.getElementById("submit-btn");
    const errorBanner = document.getElementById("error-banner");

    function escapeHtml(str) {
      return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function safeHref(url) {
      try {
        const parsed = new URL(url);
        if (parsed.protocol === "http:" || parsed.protocol === "https:") {
          return parsed.href;
        }
      } catch (_) {}
      return "#";
    }

    function verdictClass(verdict) {
      if (verdict === "Supported") return "verdict-Supported";
      if (verdict === "Refuted") return "verdict-Refuted";
      if (verdict === "Mixed / Disputed") return "verdict-Mixed";
      return "verdict-Insufficient";
    }

    function renderEvidenceList(containerId, countId, items) {
      const container = document.getElementById(containerId);
      document.getElementById(countId).textContent = String(items.length);
      if (!items.length) {
        container.innerHTML = '<p class="empty-note">No sources classified in this column.</p>';
        return;
      }
      container.innerHTML = items.map((item) => {
        const href = safeHref(item.source_url);
        const relPct = Math.round((item.relevance_score || 0) * 100);
        return `
          <article class="evidence-item">
            <div class="evidence-title">${escapeHtml(item.source_title)} <span class="badge-pill">${escapeHtml(item.source_type)} · ${relPct}%</span></div>
            <a class="evidence-link" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${escapeHtml(item.source_url)}</a>
            <p class="evidence-excerpt">${escapeHtml(item.excerpt)}</p>
            <div class="evidence-rationale">${escapeHtml(item.rationale)}</div>
          </article>
        `;
      }).join("");
    }

    function renderRecord(record) {
      const banner = document.getElementById("verdict-banner");
      banner.className = `verdict-banner ${verdictClass(record.verdict)}`;
      banner.style.display = "block";

      document.getElementById("verdict-label").textContent = `${record.verdict} — "${record.claim}"`;
      document.getElementById("confidence-badge").textContent = `Confidence: ${Math.round((record.confidence || 0) * 100)}%`;
      document.getElementById("analyzer-badge").textContent = `Analyzer: ${record.analyzer_used}`;
      document.getElementById("verdict-explanation").textContent = record.explanation;

      const queriesRow = document.getElementById("queries-row");
      const queries = record.search_queries || [];
      queriesRow.innerHTML = queries.length
        ? `<span>Search queries:</span>` + queries.map((q) => `<span class="badge-pill">${escapeHtml(q)}</span>`).join("")
        : "";

      document.getElementById("evidence-section").style.display = "block";
      renderEvidenceList("supporting-list", "supporting-count", record.supporting_evidence || []);
      renderEvidenceList("conflicting-list", "conflicting-count", record.conflicting_evidence || []);

      const contextual = record.contextual_evidence || [];
      const ctxSection = document.getElementById("contextual-section");
      if (contextual.length) {
        ctxSection.style.display = "block";
        renderEvidenceList("contextual-list", "contextual-count", contextual);
      } else {
        ctxSection.style.display = "none";
      }
    }

    async function loadHistory() {
      const resp = await fetch("/api/history?limit=12");
      if (!resp.ok) return;
      const items = await resp.json();
      document.getElementById("history-count").textContent = String(items.length);
      const list = document.getElementById("history-list");
      if (!items.length) {
        list.innerHTML = '<p class="empty-note">No saved checks yet.</p>';
        return;
      }
      list.innerHTML = items.map((item) => `
        <button type="button" class="history-row" data-id="${item.id}">
          <span class="history-claim">#${item.id} · ${escapeHtml(item.claim)}</span>
          <span class="history-meta">${escapeHtml(item.verdict)} (${Math.round(item.confidence * 100)}%) · +${item.supporting_count} / -${item.conflicting_count}</span>
        </button>
      `).join("");

      list.querySelectorAll(".history-row").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const r = await fetch(`/api/history/${btn.dataset.id}`);
          if (r.ok) {
            const record = await r.json();
            renderRecord(record);
          }
        });
      });
    }

    document.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        claimInput.value = btn.dataset.claim || "";
      });
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorBanner.style.display = "none";
      submitBtn.disabled = true;
      submitBtn.textContent = "Checking...";

      const sourceUrls = urlsInput.value
        .split(/\\r?\\n/)
        .map((line) => line.trim())
        .filter(Boolean);

      try {
        const resp = await fetch("/api/check", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            claim: claimInput.value,
            source_urls: sourceUrls,
            provider: providerSelect.value,
          }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || "Fact check failed.");
        }
        renderRecord(data);
        await loadHistory();
      } catch (err) {
        errorBanner.textContent = err.message || String(err);
        errorBanner.style.display = "block";
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Verify Claim";
      }
    });

    loadHistory();
  </script>
</body>
</html>
"""


def create_app(
    settings: Settings | None = None,
    *,
    db: Database | None = None,
    retriever: EvidenceRetriever | None = None,
    verifier: EvidenceVerifier | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with injectable dependencies."""
    app_settings = settings or Settings.from_env()
    database = db or Database(app_settings.db_path)
    pipeline = FactCheckPipeline(
        app_settings,
        db=database,
        retriever=retriever,
        verifier=verifier,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        await database.initialize()
        fastapi_app.state.pipeline = pipeline
        fastapi_app.state.db = database
        yield

    fastapi_app = FastAPI(
        title="Claim Fact-Checker",
        version=__version__,
        description="Verify factual claims with multi-source retrieval and stance analysis.",
        lifespan=lifespan,
    )
    fastapi_app.state.pipeline = pipeline
    fastapi_app.state.db = database

    @fastapi_app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=DARK_UI_HTML)

    @fastapi_app.get("/health")
    async def health(request: Request) -> dict[str, object]:
        active_db: Database = request.app.state.db
        return {
            "status": "ok",
            "version": __version__,
            "db_initialized": active_db.is_initialized,
        }

    @fastapi_app.post("/api/check", response_model=FactCheckRecord)
    async def check_claim(payload: CheckRequest, request: Request) -> FactCheckRecord:
        active_pipeline: FactCheckPipeline = request.app.state.pipeline
        try:
            return await active_pipeline.check_claim(
                payload.claim,
                source_urls=payload.source_urls,
                provider=payload.provider,
            )
        except UnsafeURLError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @fastapi_app.get("/api/history", response_model=list[FactCheckSummary])
    async def list_history(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=200)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> list[FactCheckSummary]:
        active_db: Database = request.app.state.db
        return await active_db.list_fact_checks(limit=limit, offset=offset)

    @fastapi_app.get("/api/history/{fact_check_id}", response_model=FactCheckRecord)
    async def get_history_item(fact_check_id: int, request: Request) -> FactCheckRecord:
        active_db: Database = request.app.state.db
        record = await active_db.get_fact_check(fact_check_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Fact check {fact_check_id} not found.")
        return record

    return fastapi_app


app = create_app()
