-- Initial schema for claim-fact-checker
CREATE TABLE IF NOT EXISTS fact_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (
        verdict IN ('Supported', 'Refuted', 'Mixed / Disputed', 'Insufficient Evidence')
    ),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    explanation TEXT NOT NULL,
    analyzer_used TEXT NOT NULL,
    search_queries_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_check_id INTEGER NOT NULL REFERENCES fact_checks(id) ON DELETE CASCADE,
    source_type TEXT NOT NULL,
    source_title TEXT NOT NULL,
    source_url TEXT NOT NULL,
    excerpt TEXT NOT NULL,
    stance TEXT NOT NULL CHECK (stance IN ('supporting', 'conflicting', 'contextual')),
    relevance_score REAL NOT NULL DEFAULT 0.0 CHECK (relevance_score >= 0.0 AND relevance_score <= 1.0),
    rationale TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_fact_checks_created_at
    ON fact_checks (created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_evidence_fact_check_id
    ON evidence_items (fact_check_id, stance);
