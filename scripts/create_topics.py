"""Create the FraudGuard topics on the 3-broker cluster.

Each partition is copied to 3 brokers (replication factor 3) and a write is accepted
once 2 copies exist (min.insync.replicas=2). So one broker can die without losing data
or stopping writes.

Run:  python scripts/create_topics.py      (safe to run twice; existing topics are skipped)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from confluent_kafka.admin import AdminClient, NewTopic  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from common.kafka_io import bootstrap  # noqa: E402

TOPICS = {  # name -> partitions
    "txn.raw": 12,
    "txn.enriched": 12,
    "txn.enriched.train": 12,
    "txn.scored": 12,
    "txn.review": 6,
    "case.events": 6,
    "fraud.feedback": 3,
    "notifications": 3,
    "txn.raw.dlq": 1,
}
CONFIG = {"min.insync.replicas": "2"}

admin = AdminClient({"bootstrap.servers": bootstrap()})
existing = set(admin.list_topics(timeout=10).topics)
to_create = [NewTopic(name, num_partitions=p, replication_factor=3, config=CONFIG)
             for name, p in TOPICS.items() if name not in existing]

if not to_create:
    print("All topics already exist.")
for name, fut in admin.create_topics(to_create).items():
    try:
        fut.result()
        print(f"created  {name}  (replication=3, min.insync=2)")
    except Exception as e:  # noqa: BLE001
        print(f"FAILED   {name}: {e}")
