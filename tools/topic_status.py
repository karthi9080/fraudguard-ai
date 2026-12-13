"""Show, per partition: leader broker, replicas, in-sync replicas (ISR) and message count.

  python tools/topic_status.py                 # txn.raw
  python tools/topic_status.py --topic txn.raw --watch 2

Use it during the broker-failure test: when a broker stops, you will see the ISR shrink
from 3 to 2 and leadership move, while the message count keeps growing.
"""
from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path

from confluent_kafka import Consumer, TopicPartition
from confluent_kafka.admin import AdminClient
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from common.kafka_io import bootstrap  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--topic", default="txn.raw")
p.add_argument("--watch", type=float, default=0, help="refresh every N seconds (0 = once)")
args = p.parse_args()

admin = AdminClient({"bootstrap.servers": bootstrap()})
consumer = Consumer({"bootstrap.servers": bootstrap(), "group.id": f"status-{uuid.uuid4().hex[:6]}"})


def show() -> None:
    md = admin.list_topics(args.topic, timeout=10)
    t = md.topics[args.topic]
    if t.error:
        print("error:", t.error)
        return
    alive = sorted(md.brokers)
    total, under, unknown = 0, 0, 0
    print(f"\n{time.strftime('%H:%M:%S')}  topic={args.topic}  brokers alive={alive}")
    print(f"{'part':>4} {'leader':>6} {'replicas':<10} {'isr':<10} {'messages':>10}")
    for pid in sorted(t.partitions):
        part = t.partitions[pid]
        under += len(part.isrs) < len(part.replicas)
        try:
            # cached=False asks the current leader; during a failover the old leader refuses,
            # so we show "(failover)" for that partition instead of crashing.
            low, high = consumer.get_watermark_offsets(TopicPartition(args.topic, pid), timeout=5, cached=False)
            total += high - low
            count = f"{high - low:>10,}"
        except Exception:  # noqa: BLE001
            unknown += 1
            count = f"{'(failover)':>10}"
        print(f"{pid:>4} {part.leader:>6} {str(part.replicas):<10} {str(part.isrs):<10} {count}")
    note = f"  ({unknown} partition(s) mid-failover, not counted)" if unknown else ""
    print(f"total messages={total:,}   under-replicated partitions={under}{note}")


try:
    while True:
        try:
            show()
        except Exception as e:  # noqa: BLE001  keep watching through a broker failure
            print(f"\n{time.strftime('%H:%M:%S')}  (cluster busy: {e}); retrying")
        if not args.watch:
            break
        time.sleep(args.watch)
except KeyboardInterrupt:
    pass
finally:
    consumer.close()
