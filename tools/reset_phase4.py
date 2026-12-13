"""Clean slate for the Phase 4 end-to-end run.

Deletes and recreates the downstream topics (txn.enriched, txn.scored, txn.review, case.events,
notifications, fraud.feedback) and their registry schemas, empties the Phase 4 tables, and deletes the
scorer / sink / agent consumer groups so they start from the beginning of the new topics.

Stop first: the live Flink job, scorer.py, scored_sink.py, agents.py and the Streamlit app.
  python tools/reset_phase4.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from confluent_kafka.admin import AdminClient
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.db import connect  # noqa: E402
from common.kafka_io import bootstrap  # noqa: E402
from tools.reset_features import delete_subject  # noqa: E402

TOPICS = ["txn.enriched", "txn.scored", "txn.review", "case.events", "notifications", "fraud.feedback"]
GROUPS = ["fraudguard-scorer", "fraudguard-scored-sink", "fraudguard-agents-intake"]

load_dotenv(ROOT / ".env")
admin = AdminClient({"bootstrap.servers": bootstrap()})
existing = set(admin.list_topics(timeout=10).topics)
for t, f in admin.delete_topics([t for t in TOPICS if t in existing]).items():
    f.result()
    print(f"  kafka: deleted {t}")
for _ in range(30):
    if not set(TOPICS) & set(admin.list_topics(timeout=10).topics):
        break
    time.sleep(1)
for t in ("txn.enriched", "txn.scored", "txn.review"):
    delete_subject(f"{t}-value")
for g, f in admin.delete_consumer_groups(GROUPS).items():
    try:
        f.result()
        print(f"  kafka: deleted consumer group {g}")
    except Exception as e:                       # group never existed / still active
        print(f"  kafka: group {g}: {e}")
subprocess.run([sys.executable, str(ROOT / "scripts" / "create_topics.py")], check=True)
with connect() as conn:
    conn.execute("TRUNCATE case_txns, cases, scored_txn")
print("  postgres: emptied scored_txn, cases, case_txns")
print("done")
