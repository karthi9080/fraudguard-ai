"""One-time move of Phase 0 state (state/*.json) into Postgres.

Keeps your existing Plaid Item and scenario records, so you don't need a new Item.
The cursor is NOT copied: the next sync re-sends the full history into the new cluster.

Run:  python scripts/migrate_state.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from common import db  # noqa: E402

items_file, scen_file = ROOT / "state" / "plaid_items.json", ROOT / "state" / "scenarios.json"
items = json.loads(items_file.read_text()) if items_file.exists() else {}
scenarios = json.loads(scen_file.read_text()) if scen_file.exists() else []

with db.connect() as conn:
    for item_id, it in items.items():
        db.save_item(conn, item_id, it["access_token"], it.get("persona", "user_transactions_dynamic"))
    for s in scenarios:
        s.setdefault("injected_at", datetime.now(timezone.utc).isoformat())
        db.add_scenario(conn, s)

print(f"Migrated {len(items)} Item(s) and {len(scenarios)} scenario(s) into Postgres.")
