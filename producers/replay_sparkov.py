"""Replay the Sparkov dataset into Kafka txn.raw at a controlled rate (Phase 1: Avro + DLQ).

Examples:
  python producers/replay_sparkov.py --file data/fraudTrain.csv --limit 1000 --rate 200
  python producers/replay_sparkov.py --file data/fraudTrain.csv --limit 100000 --rate 0      # max speed
  python producers/replay_sparkov.py --file data/fraudTrain.csv --rate 2000 --shift-to-now

By default the replay RESUMES after the last row it sent (saved in state/replay_position.txt).
Flink treats a row older than what it has already seen as "late" and drops it, so starting
the CSV again from row 1 would be ignored. Use --from-start only with a fresh Flink job.

--shift-to-now moves all timestamps so the first row looks like "now" while keeping
the real gaps between rows. That makes replayed data look live to Flink.
Rows that cannot be converted go to txn.raw.dlq with the error attached.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from common.kafka_io import (TOPIC_RAW, DeliveryStats, TransactionEncoder,  # noqa: E402
                             make_producer, send_to_dlq)
from common.schema import from_sparkov  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--file", required=True)
    p.add_argument("--rate", type=float, default=100, help="events per second (0 = as fast as possible)")
    p.add_argument("--limit", type=int, default=0, help="stop after N rows (0 = all)")
    p.add_argument("--shift-to-now", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print 3 converted rows, don't touch Kafka")
    p.add_argument("--from-start", action="store_true", help="ignore the saved position, start at row 1")
    p.add_argument("--no-position", action="store_true",
                   help="don't read or write the saved position (used for the Phase 3 training replay)")
    args = p.parse_args()

    pos_file = ROOT / "state" / "replay_position.txt"
    skip = 0
    if not args.from_start and not args.no_position and not args.dry_run and pos_file.exists():
        skip = int(pos_file.read_text().strip() or 0)
        print(f"Resuming after row {skip:,} (use --from-start to restart).")

    if args.dry_run:
        with open(args.file, newline="") as f:
            for n, row in enumerate(csv.DictReader(f)):
                print(from_sparkov(row).model_dump_json(indent=2))
                if n == 2:
                    return
        return

    producer, stats, encoder = make_producer(), DeliveryStats(), TransactionEncoder()
    offset, sent, dlq = None, 0, 0
    start = time.monotonic()

    rows_read = skip
    try:  # Ctrl+C still saves the position, so the next run continues correctly
        with open(args.file, newline="") as f:
            reader = csv.DictReader(f)
            for _ in range(skip):
                next(reader, None)
            for row in reader:
                rows_read += 1
                try:
                    txn = from_sparkov(row)
                    if args.shift_to_now:
                        if offset is None:
                            offset = datetime.now(timezone.utc) - txn.event_time
                        txn.event_time = txn.event_time + offset
                    value = encoder.encode(txn)
                except Exception as e:  # noqa: BLE001  bad row -> dead-letter topic, keep going
                    send_to_dlq(producer, row, e, "replay")
                    dlq += 1
                    continue

                while True:
                    try:
                        producer.produce(TOPIC_RAW, key=txn.account_id, value=value, on_delivery=stats.callback)
                        break
                    except BufferError:          # local queue full: let Kafka catch up
                        producer.poll(0.5)
                producer.poll(0)
                sent += 1

                if args.rate > 0:                # pacing: never run ahead of the target rate
                    ahead = sent / args.rate - (time.monotonic() - start)
                    if ahead > 0:
                        time.sleep(ahead)
                if sent % 10_000 == 0:
                    el = time.monotonic() - start
                    print(f"  sent {sent:,} ({sent / el:,.0f}/s)  ok={stats.ok:,} failed={stats.failed}")
                if args.limit and sent >= args.limit:
                    break
    except KeyboardInterrupt:
        print("\nStopped early.")

    producer.flush(60)
    if args.no_position:
        pass
    elif stats.failed == 0 and stats.ok == sent:
        pos_file.parent.mkdir(exist_ok=True)
        pos_file.write_text(str(rows_read))
    else:   # some rows never reached Kafka: keep the old position so they are sent again
        print(f"WARNING: {sent - stats.ok:,} rows not confirmed by Kafka; position NOT saved.")
    el = time.monotonic() - start
    print(f"Done: sent={sent:,} ok={stats.ok:,} failed={stats.failed} dlq={dlq} "
          f"in {el:.1f}s ({sent / max(el, 1e-9):,.0f}/s) -> {TOPIC_RAW}   (next run resumes after row {rows_read:,})")


if __name__ == "__main__":
    main()
