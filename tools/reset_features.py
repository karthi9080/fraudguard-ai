"""Delete the feature topics AND their Schema Registry subjects, then recreate the topics empty.

Needed when the Flink output columns change (Phase 3 v2 added 10m/24h windows and the 30-day max):
  - the old topic holds rows with the old columns, and export_training.py reads the whole topic;
  - the registry would reject the new Avro schema as incompatible with the old one.

Run it ONLY after cancelling the Flink jobs that write these topics.

  python tools/reset_features.py                 # txn.enriched.train + txn.enriched
  python tools/reset_features.py --train-only    # only txn.enriched.train
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from confluent_kafka.admin import AdminClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.kafka_io import bootstrap  # noqa: E402

REGISTRY = "http://localhost:8081"


def delete_subject(subject: str) -> None:
    for suffix in ("", "?permanent=true"):     # soft delete first, then permanent (registry requires both)
        req = urllib.request.Request(f"{REGISTRY}/subjects/{subject}{suffix}", method="DELETE")
        try:
            urllib.request.urlopen(req, timeout=10)
            print(f"  registry: deleted {subject}{' (permanent)' if suffix else ''}")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print(f"  registry: {subject} {'already gone' if suffix else 'not registered'}")
                if not suffix:
                    continue
            else:
                raise


def main() -> None:
    topics = ["txn.enriched.train"] + ([] if "--train-only" in sys.argv else ["txn.enriched"])
    admin = AdminClient({"bootstrap.servers": bootstrap()})
    existing = set(admin.list_topics(timeout=10).topics)
    todo = [t for t in topics if t in existing]
    for t, f in admin.delete_topics(todo).items() if todo else []:
        f.result()
        print(f"  kafka: deleted {t}")
    for _ in range(30):                          # deletion is asynchronous
        if not set(topics) & set(admin.list_topics(timeout=10).topics):
            break
        time.sleep(1)
    else:
        sys.exit("topics still present after 30 s; run again")
    for t in topics:
        delete_subject(f"{t}-value")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "create_topics.py")], check=True)
    print("done: topics recreated empty; Flink will register the new schema on its first write")


if __name__ == "__main__":
    main()
