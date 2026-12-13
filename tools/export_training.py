"""Save every enriched training row from Kafka into Parquet files (checklist item 10).

Reads txn.enriched.train (written by the training Flink job) from the beginning and writes
data/training/part-00000.parquet, part-00001.parquet, ... in chunks.
Stops by itself after --idle seconds with no new rows (once some rows have arrived).

  python tools/export_training.py              # start BEFORE the replay; leave it running
Then check:  data/training/_export_summary.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from confluent_kafka import Consumer
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from common.kafka_io import bootstrap, make_decoder  # noqa: E402

TOPIC = "txn.enriched.train"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "data" / "training"))
    p.add_argument("--chunk", type=int, default=200_000)
    p.add_argument("--idle", type=int, default=120, help="stop after this many seconds without rows")
    args = p.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)           # a fresh, complete export every time
    out.mkdir(parents=True)

    decode = make_decoder()
    c = Consumer({"bootstrap.servers": bootstrap(), "group.id": f"export-{uuid.uuid4().hex[:8]}",
                  "auto.offset.reset": "earliest", "enable.auto.commit": False})
    c.subscribe([TOPIC])

    buf, part, total, last_row, started = [], 0, 0, time.monotonic(), time.monotonic()
    print(f"Exporting {TOPIC} -> {out}  (stops after {args.idle}s idle). Ctrl+C to stop early.")

    def flush():
        nonlocal buf, part
        if buf:
            pd.DataFrame(buf).to_parquet(out / f"part-{part:05d}.parquet", index=False)
            part += 1
            buf = []

    try:
        while True:
            msg = c.poll(1.0)
            if msg is None:
                if total and time.monotonic() - last_row > args.idle:
                    break
                continue
            if msg.error():
                print("error:", msg.error())
                continue
            buf.append(decode(TOPIC, msg.value()))
            total += 1
            last_row = time.monotonic()
            if len(buf) >= args.chunk:
                flush()
            if total % 100_000 == 0:
                print(f"  {total:,} rows ({total / (time.monotonic() - started):,.0f}/s)")
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        flush()
        c.close()

    df = pd.read_parquet(out)
    summary = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "topic": TOPIC,
        "rows": int(len(df)),
        "unique_transaction_ids": int(df["transaction_id"].nunique()),
        "duplicate_rows": int(df["transaction_id"].duplicated().sum()),
        "fraud_rows": int((df["is_fraud_label"] == 1).sum()),
        "missing_label": int(df["is_fraud_label"].isna().sum()),
        "event_time_min": str(df["event_time"].min()),
        "event_time_max": str(df["event_time"].max()),
        "flink_sql": "flink/sql/features_train.sql",
    }
    (out / "_export_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
