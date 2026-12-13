"""Phase 4: txn.scored -> Postgres (scored_txn) + Redis (latest score per card).

Postgres is what Grafana charts and what the agents query for a card's history.
Idempotent: rows are upserted on event_id, so re-reading Kafka after a crash is harmless.
Offsets are committed only after the batch is in Postgres (at-least-once, no loss).

  python services/scored_sink.py                 # from where the group left off (new group: earliest)
"""
from __future__ import annotations

import json
import math
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

COLS = ["event_id", "transaction_id", "account_id", "source", "event_time", "ingest_time", "scored_time",
        "amount", "merchant_name", "category", "scenario_id", "is_fraud_label", "fraud_score", "risk_level",
        "anomaly_score", "is_anomaly", "top_reasons", "features", "model_version"]
UPSERT = (f"INSERT INTO scored_txn ({', '.join(COLS)}) VALUES ({', '.join(['%s'] * len(COLS))}) "
          "ON CONFLICT (event_id) DO NOTHING")


def _clean(x):
    """NaN/inf -> None anywhere inside lists/dicts (Postgres JSON rejects NaN)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(y) for k, y in x.items()}
    if isinstance(x, list):
        return [_clean(y) for y in x]
    return x


def row_of(v: dict) -> tuple:
    out = []
    for c in COLS:
        x = v.get(c)
        if c in ("top_reasons", "features"):
            x = json.dumps(_clean(x), allow_nan=False, default=str) if x is not None else None
        if c == "ingest_time" and not x:
            x = None
        out.append(x)
    return tuple(out)


def main() -> None:
    import redis
    from confluent_kafka import Consumer, KafkaException
    from dotenv import load_dotenv

    from common.db import connect
    from common.kafka_io import bootstrap, make_decoder

    load_dotenv(ROOT / ".env")
    decode = make_decoder()
    conn = connect()
    r = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"), decode_responses=True)
    c = Consumer({"bootstrap.servers": bootstrap(), "group.id": "fraudguard-scored-sink",
                  "enable.auto.commit": False, "auto.offset.reset": "earliest"})
    c.subscribe(["txn.scored"])
    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    total, last = 0, time.time()
    try:
        while not stop:
            msgs = c.consume(1000, timeout=1.0)
            if not msgs:
                continue
            rows, pipe = [], r.pipeline()
            for m in msgs:
                if m.error():
                    raise KafkaException(m.error())
                v = decode("txn.scored", m.value())
                # NaN is not valid JSON for Postgres: features already map NaN -> None in the scorer
                rows.append(row_of(v))
                pipe.hset(f"score:{v['account_id']}", mapping={
                    "event_id": v["event_id"], "fraud_score": v["fraud_score"], "risk_level": v["risk_level"],
                    "event_time": str(v["event_time"]), "amount": v["amount"]})
            with conn.cursor() as cur:
                cur.executemany(UPSERT, rows)
            conn.commit()
            pipe.execute()
            c.commit(asynchronous=False)
            total += len(rows)
            if time.time() - last >= 10:
                print(f"stored {total:,} scored transactions")
                last = time.time()
    finally:
        c.close()
        conn.close()
        print(f"stopped after {total:,} rows")


if __name__ == "__main__":
    main()
