-- Phase 4b: case memory (RAG vector store) + agent run history. Safe to run more than once.
--   docker compose exec -T postgres psql -U fraudguard -d fraudguard < sql/phase4b.sql
-- Needs the pgvector image (docker-compose.yml: pgvector/pgvector:pg16).

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per past FLAGGED transaction whose outcome is known (confirmed fraud or legitimate).
-- The agents' get_similar_past_cases tool searches it by vector similarity, but only among rows
-- older than the outcome lag (default 3 days before the case), like chargebacks that arrive later.
CREATE TABLE IF NOT EXISTS case_memory (
    memory_id      TEXT PRIMARY KEY,          -- event_id / transaction_id of the flagged transaction
    account_id     TEXT NOT NULL,
    source         TEXT NOT NULL,
    event_time     TIMESTAMPTZ NOT NULL,
    amount         DOUBLE PRECISION NOT NULL,
    merchant_name  TEXT,
    category       TEXT,
    hour_of_day    INT,
    fraud_score    DOUBLE PRECISION NOT NULL,
    risk_level     TEXT NOT NULL,
    outcome        TEXT NOT NULL,             -- FRAUD / LEGIT
    outcome_source TEXT NOT NULL,             -- historical_label / chargeback_label / analyst
    embedding      vector(21) NOT NULL        -- standardized model features (common/case_memory.py)
);
CREATE INDEX IF NOT EXISTS idx_memory_time ON case_memory (event_time);
CREATE INDEX IF NOT EXISTS idx_memory_hnsw ON case_memory USING hnsw (embedding vector_cosine_ops);

-- Every verdict of every agent run, so two runs can be compared on the same cases.
CREATE TABLE IF NOT EXISTS agent_runs (
    case_id     TEXT NOT NULL REFERENCES cases (case_id) ON DELETE CASCADE,
    run_label   TEXT NOT NULL,
    verdict     TEXT NOT NULL,
    confidence  DOUBLE PRECISION,
    mode        TEXT,
    model       TEXT,
    summary     TEXT,
    evidence    JSONB,
    seconds     DOUBLE PRECISION,
    memory_fraud_share DOUBLE PRECISION,   -- what retrieval said (NULL if not used): for the kNN baseline
    done_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (case_id, run_label)
);
