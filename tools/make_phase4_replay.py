"""Build data/phase4_replay.csv = last 30 days of fraudTrain (warm-up) + all of fraudTest (hold-out).

Why: the features need 30 days of history per card. Without the warm-up, every card looks brand new
and the model raises false alarms on "no history" (seen in the Phase 3b test). The warm-up rows are
scored too, but the agents and the evaluation only count events from the hold-out start onward.

  python tools/make_phase4_replay.py                # --warmup-days 30
Prints the hold-out start time to pass to agents.py --min-event-time and eval_agents.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--warmup-days", type=int, default=30)
args = ap.parse_args()

train = pd.read_csv(ROOT / "data" / "fraudTrain.csv")
test = pd.read_csv(ROOT / "data" / "fraudTest.csv")
t_train = pd.to_datetime(train["trans_date_trans_time"])
t_test = pd.to_datetime(test["trans_date_trans_time"])
start = t_test.min()
warm = train[t_train >= t_train.max() - pd.Timedelta(days=args.warmup_days)]
out = pd.concat([warm, test], ignore_index=True)
out = out.iloc[pd.to_datetime(out["trans_date_trans_time"]).argsort(kind="stable")]
dst = ROOT / "data" / "phase4_replay.csv"
out.to_csv(dst, index=False)
(ROOT / "data" / "phase4_holdout_start.txt").write_text(start.isoformat())
print(f"warm-up {len(warm):,} rows ({int(warm.is_fraud.sum())} fraud) + hold-out {len(test):,} rows "
      f"({int(test.is_fraud.sum())} fraud) -> {dst}")
print(f"hold-out starts at {start.isoformat()}  (use: --min-event-time {start.isoformat()})")
