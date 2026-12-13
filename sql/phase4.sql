-- Phase 4: scored transactions, agent cases, analyst feedback. Safe to run more than once.
--   docker compose exec -T postgres psql -U fraudguard -d fraudguard < sql/phase4.sql

-- Every scored transaction (written by services/scored_sink.py from txn.scored).
-- Grafana's metrics and the agents' "account history" tool read this table.
CREATE TABLE IF NOT EXISTS scored_txn (
    event_id        TEXT PRIMARY KEY,
    transaction_id  TEXT NOT NULL,
    account_id      TEXT NOT NULL,
    source          TEXT NOT NULL,
    event_time      TIMESTAMPTZ NOT NULL,
    ingest_time     TIMESTAMPTZ,
    scored_time     TIMESTAMPTZ NOT NULL,
    stored_time     TIMESTAMPTZ NOT NULL DEFAULT now(),
    amount          DOUBLE PRECISION NOT NULL,
    merchant_name   TEXT,
    category        TEXT,
    scenario_id     TEXT,
    is_fraud_label  INT,                 -- ground truth for replayed rows; never shown to the agents
    fraud_score     DOUBLE PRECISION NOT NULL,
    risk_level      TEXT NOT NULL,       -- LOW / REVIEW / HIGH
    anomaly_score   DOUBLE PRECISION,
    is_anomaly      BOOLEAN,
    top_reasons     JSONB,
    features        JSONB,
    model_version   TEXT
);
CREATE INDEX IF NOT EXISTS idx_scored_acct_time ON scored_txn (account_id, event_time DESC);
CREATE INDEX IF NOT EXISTS idx_scored_scored_time ON scored_txn (scored_time);
CREATE INDEX IF NOT EXISTS idx_scored_merchant ON scored_txn (merchant_name);

-- One case per card per burst: REVIEW/HIGH transactions on the same card within the grouping
-- window are attached to the same open case, so a card-testing burst is ONE investigation.
CREATE TABLE IF NOT EXISTS cases (
    case_id          TEXT PRIMARY KEY,           -- event_id of the first transaction
    account_id       TEXT NOT NULL,
    source           TEXT NOT NULL,
    opened_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    first_event_time TIMESTAMPTZ NOT NULL,
    last_event_time  TIMESTAMPTZ NOT NULL,
    n_txns           INT NOT NULL DEFAULT 1,
    max_score        DOUBLE PRECISION NOT NULL,
    risk_level       TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'OPEN',   -- OPEN, INVESTIGATING, AGENT_DONE, CONFIRMED_FRAUD, DISMISSED
    agent_verdict    TEXT,                           -- BLOCK / MONITOR / ALLOW
    agent_confidence DOUBLE PRECISION,
    agent_summary    TEXT,
    agent_evidence   JSONB,
    agent_trace      JSONB,                          -- every tool call and model reply, for the report
    agent_mode       TEXT,                           -- llm / rules (rules = LLM unreachable)
    agent_model      TEXT,
    agent_seconds    DOUBLE PRECISION,
    agent_done_at    TIMESTAMPTZ,
    analyst_decision TEXT,                           -- FRAUD / LEGIT
    analyst_note     TEXT,
    analyst_at       TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_cases_acct ON cases (account_id, last_event_time DESC);
CREATE INDEX IF NOT EXISTS idx_cases_status ON cases (status);

CREATE TABLE IF NOT EXISTS case_txns (
    case_id   TEXT NOT NULL REFERENCES cases (case_id) ON DELETE CASCADE,
    event_id  TEXT NOT NULL,
    PRIMARY KEY (case_id, event_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_case_txns_event ON case_txns (event_id);   -- a txn belongs to one case
