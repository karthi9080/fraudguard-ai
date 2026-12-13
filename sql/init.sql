-- Runs once, the first time the Postgres container starts with an empty volume.

-- One row per Plaid Item (fake bank login). Replaces state/plaid_items.json.
-- NOTE: access_token is stored in plain text for the dev profile; encrypt it (pgcrypto) before any real use.
CREATE TABLE IF NOT EXISTS plaid_items (
    item_id      TEXT PRIMARY KEY,
    access_token TEXT NOT NULL,
    sync_cursor  TEXT,                         -- Plaid /transactions/sync bookmark
    persona      TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Injected fraud scenarios = ground truth. Replaces state/scenarios.json.
CREATE TABLE IF NOT EXISTS scenarios (
    scenario_id    TEXT PRIMARY KEY,
    type           TEXT NOT NULL,
    item_id        TEXT,
    expected_fraud BOOLEAN NOT NULL,
    n_txns         INT NOT NULL,
    injected_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Every Plaid transaction we have sent to Kafka. Used to skip duplicates and to
-- track pending -> posted and removed transactions.
CREATE TABLE IF NOT EXISTS plaid_transactions (
    transaction_id         TEXT PRIMARY KEY,
    item_id                TEXT NOT NULL,
    account_id             TEXT NOT NULL,
    pending_transaction_id TEXT,               -- set when a posted txn replaces a pending one
    is_pending             BOOLEAN NOT NULL,
    amount                 NUMERIC(12, 2) NOT NULL,
    scenario_id            TEXT,
    first_seen             TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen              TIMESTAMPTZ NOT NULL DEFAULT now(),
    removed_at             TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_plaid_txn_pending ON plaid_transactions (pending_transaction_id);
