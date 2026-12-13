"""Postgres access for connector state (Phase 1). Replaces the state/*.json files."""
from __future__ import annotations

import os

import psycopg


def connect() -> psycopg.Connection:
    url = os.getenv("DATABASE_URL")
    if not url:
        pw = os.getenv("POSTGRES_PASSWORD")
        if not pw:
            raise SystemExit("POSTGRES_PASSWORD missing in .env")
        url = f"postgresql://fraudguard:{pw}@localhost:5432/fraudguard"
    return psycopg.connect(url)


# ---------- items ----------

def get_items(conn) -> list[dict]:
    rows = conn.execute("SELECT item_id, access_token, sync_cursor, persona FROM plaid_items ORDER BY created_at").fetchall()
    return [{"item_id": r[0], "access_token": r[1], "cursor": r[2], "persona": r[3]} for r in rows]


def save_item(conn, item_id: str, access_token: str, persona: str, cursor: str | None = None) -> None:
    conn.execute(
        """INSERT INTO plaid_items (item_id, access_token, sync_cursor, persona) VALUES (%s, %s, %s, %s)
           ON CONFLICT (item_id) DO UPDATE SET access_token = EXCLUDED.access_token""",
        (item_id, access_token, cursor, persona))


def set_cursor(conn, item_id: str, cursor: str | None) -> None:
    conn.execute("UPDATE plaid_items SET sync_cursor = %s WHERE item_id = %s", (cursor, item_id))


# ---------- scenarios ----------

def add_scenario(conn, s: dict) -> None:
    conn.execute(
        """INSERT INTO scenarios (scenario_id, type, item_id, expected_fraud, n_txns, injected_at)
           VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (scenario_id) DO NOTHING""",
        (s["scenario_id"], s["type"], s.get("item_id"), s["expected_fraud"], s["n_txns"], s["injected_at"]))


# ---------- transactions ----------

def seen_ids(conn, ids: list[str]) -> set[str]:
    if not ids:
        return set()
    rows = conn.execute("SELECT transaction_id FROM plaid_transactions WHERE transaction_id = ANY(%s)", (ids,)).fetchall()
    return {r[0] for r in rows}


def upsert_transaction(conn, item_id: str, txn) -> None:
    conn.execute(
        """INSERT INTO plaid_transactions
               (transaction_id, item_id, account_id, pending_transaction_id, is_pending, amount, scenario_id)
           VALUES (%s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (transaction_id) DO UPDATE
             SET is_pending = EXCLUDED.is_pending, amount = EXCLUDED.amount, last_seen = now()""",
        (txn.transaction_id, item_id, txn.account_id, txn.pending_transaction_id,
         txn.is_pending, txn.amount, txn.scenario_id))


def mark_removed(conn, ids: list[str]) -> None:
    if ids:
        conn.execute("UPDATE plaid_transactions SET removed_at = now() WHERE transaction_id = ANY(%s)", (ids,))
