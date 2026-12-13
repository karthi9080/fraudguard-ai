"""Peek at a topic (Phase 1: decodes Avro; shows raw JSON + error header for the DLQ).

  python tools/consume.py                           # txn.raw from the beginning, 20 messages
  python tools/consume.py --source plaid            # only Plaid messages
  python tools/consume.py --topic txn.raw.dlq       # dead-lettered records and why
  python tools/consume.py --max 0                   # keep reading (Ctrl+C to stop)
  python tools/consume.py --topic txn.enriched      # Flink output: transaction + features
  python tools/consume.py --topic txn.enriched --scenario-only --max 0   # only injected fraud
"""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

from confluent_kafka import Consumer
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from common.kafka_io import bootstrap, make_decoder  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--topic", default="txn.raw")
p.add_argument("--max", type=int, default=20)
p.add_argument("--source", choices=["plaid", "replay"])
p.add_argument("--scenario-only", action="store_true", help="only rows from injected scenarios")
p.add_argument("--account", help="only this account_id")
args = p.parse_args()

is_dlq = args.topic.endswith(".dlq")
decode = None if is_dlq else make_decoder()

c = Consumer({
    "bootstrap.servers": bootstrap(),
    "group.id": f"peek-{uuid.uuid4().hex[:8]}",   # fresh group each run -> always reads from the start
    "auto.offset.reset": "earliest",
    "enable.auto.commit": False,
})
c.subscribe([args.topic])

shown, idle = 0, 0
try:
    while args.max == 0 or shown < args.max:
        msg = c.poll(1.0)
        if msg is None:
            idle += 1
            if idle >= 10 and args.max != 0:
                print("(no more messages)")
                break
            continue
        idle = 0
        if msg.error():
            print("error:", msg.error())
            continue
        if is_dlq:
            headers = {k: v.decode() for k, v in (msg.headers() or [])}
            print(f"p{msg.partition()} off={msg.offset()} source={headers.get('source')} "
                  f"error={headers.get('error')}\n   payload={msg.value()[:200].decode(errors='replace')}")
            shown += 1
            continue
        v = decode(args.topic, msg.value())
        if args.source and v.get("source") != args.source:
            continue
        if args.scenario_only and not v.get("scenario_id"):
            continue
        if args.account and v.get("account_id") != args.account:
            continue
        shown += 1
        if "fraud_score" in v:    # txn.scored / txn.review
            why = ", ".join(f"{r['feature']}={r['value'] if r['value'] is None else round(r['value'], 2)}"
                            for r in v["top_reasons"])
            print(f"{v['risk_level']:<6} score={v['fraud_score']:.3f} anom={'Y' if v['is_anomaly'] else 'n'} "
                  f"{v['source']:<6} {v['account_id'][:14]:<14} {v['event_time']:%Y-%m-%d %H:%M} "
                  f"${v['amount']:>9.2f} {(v.get('merchant_name') or '')[:20]:<20} why: {why} "
                  f"label={v.get('is_fraud_label')} scenario={v.get('scenario_id')}")
            continue
        if "txn_count_1h" in v:   # txn.enriched
            print(f"p{msg.partition():<2} {v['source']:<6} {v['account_id'][:14]:<14} "
                  f"{v['event_time']:%Y-%m-%d %H:%M} ${v['amount']:>9.2f} {(v.get('merchant_name') or '')[:22]:<22} "
                  f"1h={v['txn_count_1h']:<3} 30d={v['txn_count_30d']:<4} "
                  f"avg30d={(v['amount_avg_30d'] or 0):>8.2f} z={v['amount_zscore_30d']:>7.2f} "
                  f"newMerch={'Y' if v['is_new_merchant'] else 'n'} merch30d={v['merchant_count_30d']:<3} "
                  f"label={v.get('is_fraud_label')} scenario={v.get('scenario_id')}")
            continue
        print(f"p{msg.partition():<2} off={msg.offset():<6} {v['source']:<6} key={msg.key().decode():<26} "
              f"{v['event_time']:%Y-%m-%d %H:%M:%S} ${v['amount']:>9.2f}  "
              f"{(v.get('merchant_name') or '')[:28]:<28} label={v.get('is_fraud_label')} "
              f"scenario={v.get('scenario_id')}")
finally:
    c.close()
