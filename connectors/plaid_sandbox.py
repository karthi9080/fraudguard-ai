"""Plaid Sandbox connector for FraudGuard (Phase 1).

What changed since Phase 0:
  * state lives in Postgres (plaid_items, scenarios, plaid_transactions), not JSON files
  * messages are Avro, registered in the Schema Registry
  * duplicates are skipped, pending->posted links and removals are recorded
  * records that fail to convert go to the dead-letter topic txn.raw.dlq
  * the cursor only advances after Kafka confirmed every message (no silent data loss)
  * 'run' keeps syncing on a timer, so injected transactions flow in on their own

Commands:
  python connectors/plaid_sandbox.py create-item
  python connectors/plaid_sandbox.py sync [--verbose] [--reset-cursor]
  python connectors/plaid_sandbox.py run --interval 20
  python connectors/plaid_sandbox.py inject card_testing|big_ticket|normal
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from common import db  # noqa: E402
from common.kafka_io import (TOPIC_RAW, DeliveryStats, TransactionEncoder,  # noqa: E402
                             make_producer, send_to_dlq)
from common.schema import from_plaid  # noqa: E402

BASE_URL = "https://sandbox.plaid.com"
TEST_INSTITUTION = "ins_109508"   # "First Platypus Bank": non-OAuth test bank


def plaid_post(endpoint: str, body: dict) -> dict:
    client_id, secret = os.getenv("PLAID_CLIENT_ID"), os.getenv("PLAID_SECRET")
    if not client_id or not secret:
        sys.exit("PLAID_CLIENT_ID / PLAID_SECRET missing. Fill in .env first.")
    for attempt in range(5):                     # back off on rate limits
        resp = requests.post(f"{BASE_URL}{endpoint}",
                             json={"client_id": client_id, "secret": secret, **body}, timeout=30)
        data = resp.json()
        if resp.status_code == 200:
            return data
        if data.get("error_type") == "RATE_LIMIT_EXCEEDED" and attempt < 4:
            wait = 2 ** attempt
            print(f"  rate limited on {endpoint}, retrying in {wait}s")
            time.sleep(wait)
            continue
        raise RuntimeError(f"{endpoint} -> {data.get('error_code')}: {data.get('error_message')}")
    raise RuntimeError("unreachable")


# ---------------- create-item ----------------

def cmd_create_item(args) -> None:
    pub = plaid_post("/sandbox/public_token/create", {
        "institution_id": TEST_INSTITUTION,
        "initial_products": ["transactions"],
        "options": {"override_username": args.persona, "override_password": "pass_good"},
    })
    exch = plaid_post("/item/public_token/exchange", {"public_token": pub["public_token"]})
    with db.connect() as conn:
        db.save_item(conn, exch["item_id"], exch["access_token"], args.persona)
    print(f"Created Item {exch['item_id']} (persona={args.persona}), stored in Postgres.")


# ---------------- sync ----------------

def fetch_changes(item: dict) -> tuple[list, list, list, str]:
    """Page through /transactions/sync from the saved cursor until has_more is false."""
    while True:
        added, modified, removed = [], [], []
        cursor = item["cursor"]
        try:
            while True:
                body = {"access_token": item["access_token"], "count": 500}
                if cursor:
                    body["cursor"] = cursor
                page = plaid_post("/transactions/sync", body)
                added += page["added"]
                modified += page["modified"]
                removed += page["removed"]
                cursor = page["next_cursor"]
                if not page["has_more"]:
                    return added, modified, removed, cursor
        except RuntimeError as e:
            # Plaid's documented rule: if data changed mid-pagination, restart from the saved cursor.
            if "TRANSACTIONS_SYNC_MUTATION_DURING_PAGINATION" in str(e):
                print("  data changed during pagination, restarting this Item")
                continue
            raise


def sync_item(conn, producer, encoder, item: dict, verbose: bool) -> dict:
    added, modified, removed, cursor = fetch_changes(item)
    # A brand-new Item needs a few seconds before Plaid has data ready.
    tries = 0
    while not (added or modified or removed) and item["cursor"] is None and tries < 10:
        tries += 1
        print(f"  {item['item_id'][:12]}…: no data yet, waiting ({tries}/10)")
        time.sleep(3)
        added, modified, removed, cursor = fetch_changes(item)

    already = db.seen_ids(conn, [t["transaction_id"] for t in added])
    pending_ids = [t["pending_transaction_id"] for t in added if t.get("pending_transaction_id")]
    known_pending = db.seen_ids(conn, pending_ids)

    stats = DeliveryStats()
    to_record, counts = [], {"sent": 0, "duplicates": 0, "posted_links": 0, "dlq": 0,
                             "removed": len(removed)}

    for raw, kind in [(t, "added") for t in added] + [(t, "modified") for t in modified]:
        if kind == "added" and raw["transaction_id"] in already:
            counts["duplicates"] += 1
            continue
        try:
            txn = from_plaid(raw)
            value = encoder.encode(txn)
        except Exception as e:  # noqa: BLE001  -> bad record: park it, keep going
            send_to_dlq(producer, raw, e, "plaid")
            counts["dlq"] += 1
            continue
        if txn.pending_transaction_id in known_pending:
            counts["posted_links"] += 1      # this posted txn replaces a pending one we already sent
        producer.produce(TOPIC_RAW, key=txn.account_id, value=value, on_delivery=stats.callback)
        producer.poll(0)
        to_record.append(txn)
        counts["sent"] += 1
        if verbose:
            print(f"   {kind:<8} {txn.event_time:%Y-%m-%d} ${txn.amount:>9.2f}  "
                  f"{(txn.merchant_name or '')[:28]:<28} pending={txn.is_pending} scenario={txn.scenario_id}")

    producer.flush(30)
    if stats.failed or stats.ok != counts["sent"]:
        # Kafka did not confirm everything: do NOT move the cursor, so the next sync retries.
        conn.rollback()
        raise RuntimeError(f"Kafka confirmed {stats.ok}/{counts['sent']} messages; cursor not advanced")

    for txn in to_record:
        db.upsert_transaction(conn, item["item_id"], txn)
    db.mark_removed(conn, [r["transaction_id"] for r in removed])
    db.set_cursor(conn, item["item_id"], cursor)
    conn.commit()                            # state and cursor saved together
    return counts


def sync_all(verbose: bool = False) -> list[dict]:
    """One sync pass over every Item. Returns per-Item counts (also used by the FastAPI service)."""
    producer, encoder = make_producer(), TransactionEncoder()
    out = []
    with db.connect() as conn:
        items = db.get_items(conn)
        if not items:
            raise RuntimeError("No Items yet. Run: python connectors/plaid_sandbox.py create-item")
        for item in items:
            c = sync_item(conn, producer, encoder, item, verbose)
            print(f"Item {item['item_id'][:12]}…: sent={c['sent']} duplicates_skipped={c['duplicates']} "
                  f"posted_links={c['posted_links']} removed={c['removed']} dlq={c['dlq']}")
            out.append({"item_id": item["item_id"], **c})
    return out


def cmd_sync(args) -> None:
    if args.reset_cursor:
        with db.connect() as conn:
            conn.execute("UPDATE plaid_items SET sync_cursor = NULL")
            conn.execute("DELETE FROM plaid_transactions")
        print("Cursors reset: the next sync re-sends the full history.")
    try:
        sync_all(args.verbose)
    except RuntimeError as e:
        sys.exit(str(e))


def cmd_run(args) -> None:
    print(f"Syncing every {args.interval}s. Ctrl+C to stop.")
    while True:
        try:
            sync_all(args.verbose)
        except Exception as e:  # noqa: BLE001  keep the loop alive; the cursor protects us
            print(f"  sync failed, will retry: {e}")
        time.sleep(args.interval)


# ---------------- inject ----------------

SCENARIOS = {
    "card_testing": [("ONLINE STORE AUTH CHECK", a) for a in (1.00, 1.00, 1.50, 2.00, 1.00, 1.25)],
    "big_ticket":   [("ELECTRONICS MEGASTORE", 2899.00)],
    "normal":       [("CORNER COFFEE", 6.40), ("CITY GROCERY", 48.20), ("METRO BUS FARE", 2.75)],
}


def inject_scenario(scenario: str, item_id: str | None = None) -> dict:
    """Create a labelled scenario in the Plaid Sandbox (also used by the FastAPI service).
    The transactions reach Kafka on the next sync."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {sorted(SCENARIOS)}")
    with db.connect() as conn:
        items = db.get_items(conn)
        if not items:
            raise RuntimeError("No Items yet. Run create-item first.")
        item = next((i for i in items if i["item_id"] == item_id), items[0])
        today = date.today().isoformat()
        scenario_id = f"{scenario}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
        txns = [{"date_transacted": today, "date_posted": today, "amount": amount,
                 "description": f"FGSCN-{scenario_id} {desc}", "iso_currency_code": "USD"}
                for desc, amount in SCENARIOS[scenario]]
        plaid_post("/sandbox/transactions/create", {"access_token": item["access_token"], "transactions": txns})
        db.add_scenario(conn, {"scenario_id": scenario_id, "type": scenario, "item_id": item["item_id"],
                               "expected_fraud": scenario != "normal", "n_txns": len(txns),
                               "injected_at": datetime.now(timezone.utc)})
    return {"scenario_id": scenario_id, "type": scenario, "item_id": item["item_id"], "n_txns": len(txns)}


def cmd_inject(args) -> None:
    try:
        r = inject_scenario(args.scenario, args.item)
    except (RuntimeError, ValueError) as e:
        sys.exit(str(e))
    print(f"Injected {r['n_txns']} txns as scenario {r['scenario_id']}.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create-item")
    c.add_argument("--persona", default="user_transactions_dynamic")
    c.set_defaults(func=cmd_create_item)

    s = sub.add_parser("sync")
    s.add_argument("--verbose", action="store_true")
    s.add_argument("--reset-cursor", action="store_true", help="forget sync progress and re-send all history")
    s.set_defaults(func=cmd_sync)

    r = sub.add_parser("run")
    r.add_argument("--interval", type=int, default=20)
    r.add_argument("--verbose", action="store_true")
    r.set_defaults(func=cmd_run)

    i = sub.add_parser("inject")
    i.add_argument("scenario", choices=sorted(SCENARIOS))
    i.add_argument("--item", help="item_id (default: first Item)")
    i.set_defaults(func=cmd_inject)

    args = p.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
