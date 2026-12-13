"""Keep each account's LATEST features in Redis, and report pipeline latency.

Reads txn.enriched (written by Flink) and, per transaction:
  HSET  acct:<account_id>    -> latest features + last transaction (one hash per account)
  LPUSH recent:<account_id>  -> last 20 enriched transactions (JSON), newest first

Every 5 s it prints throughput and latency:
  flink_ms = enriched_at - ingest_time   (time inside Kafka + Flink)
  e2e_ms   = now - ingest_time           (producer -> Kafka -> Flink -> Kafka -> Redis)
Note: replay rows wait for the 5-second event-time watermark, so their latency depends on
replay speed; Plaid rows show the true live latency.

Run:  python tools/features_to_redis.py
Look: docker exec -it redis redis-cli HGETALL acct:<account_id>
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import redis
from confluent_kafka import Consumer
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from common.kafka_io import bootstrap, make_decoder  # noqa: E402

TOPIC = "txn.enriched"
RECENT_N = 20


def _plain(v):
    """Redis stores strings: make datetimes/bools/None readable."""
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, bool):
        return "1" if v else "0"
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return v


def to_redis(r: redis.Redis, v: dict) -> None:
    acct = v["account_id"]
    pipe = r.pipeline()
    pipe.hset(f"acct:{acct}", mapping={k: _plain(x) for k, x in v.items()})
    pipe.lpush(f"recent:{acct}", json.dumps({k: _plain(x) for k, x in v.items()}))
    pipe.ltrim(f"recent:{acct}", 0, RECENT_N - 1)
    pipe.execute()


def _ms(a: datetime, b: datetime) -> float:
    if a.tzinfo is None:
        a = a.replace(tzinfo=timezone.utc)
    if b.tzinfo is None:
        b = b.replace(tzinfo=timezone.utc)
    return (a - b).total_seconds() * 1000


def _pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0.0


def main() -> None:
    r = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"), decode_responses=True)
    r.ping()
    decode = make_decoder()
    c = Consumer({"bootstrap.servers": bootstrap(), "group.id": "redis-sink",
                  "auto.offset.reset": "earliest", "enable.auto.commit": True})
    c.subscribe([TOPIC])
    print(f"Writing {TOPIC} -> Redis. Ctrl+C to stop.")

    n, last = 0, time.monotonic()
    lat = {"plaid": ([], []), "replay": ([], [])}   # (flink_ms, e2e_ms)
    try:
        while True:
            msg = c.poll(1.0)
            if msg is not None and not msg.error():
                v = decode(TOPIC, msg.value())
                to_redis(r, v)
                n += 1
                now = datetime.now(timezone.utc)
                f_ms, e_ms = lat.setdefault(v.get("source", "?"), ([], []))
                f_ms.append(_ms(v["enriched_at"], v["ingest_time"]))
                e_ms.append(_ms(now, v["ingest_time"]))
            elif msg is not None:
                print("error:", msg.error())

            if time.monotonic() - last >= 5:
                el = time.monotonic() - last
                parts = []
                for src, (f_ms, e_ms) in lat.items():
                    if f_ms:
                        parts.append(f"{src}: n={len(f_ms)} flink p50={statistics.median(f_ms):,.0f}ms "
                                     f"p95={_pct(f_ms, .95):,.0f}ms  e2e p95={_pct(e_ms, .95):,.0f}ms")
                print(f"{time.strftime('%H:%M:%S')}  {n / el:,.0f} rows/s  " + ("  |  ".join(parts) or "(idle)"))
                n, last = 0, time.monotonic()
                lat = {"plaid": ([], []), "replay": ([], [])}
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        c.close()


if __name__ == "__main__":
    main()
