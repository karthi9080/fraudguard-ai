"""The ONE definition of the model's inputs (option a: features that mean the same for Sparkov and Plaid).

Training (models/train.py) and the Phase 3b scorer both call build_matrix(), so the model always
receives the same columns, in the same order, computed the same way.

Deliberately NOT inputs:
  is_fraud_label (the answer), scenario_id (test metadata), transaction_id / event_id / account_id
  (identifiers), source (would teach a source shortcut), category (its labels differ between
  Sparkov and Plaid).

Version 2 adds: 10-minute and 24-hour windows, the 30-day max amount, and time-of-day features.
Time features use the transaction's own clock: event_time for replayed rows, ingest_time for Plaid
(Plaid only gives a date, so the time the bank reported it is the closest real clock).
Geo features (dist_to_home, travel_speed) were checked with tools/signal_check.py; see the README.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_VERSION = 2

FEATURES = [
    "amount",
    "txn_count_1h",
    "amount_sum_1h",
    "txn_count_30d",
    "prev_count_30d",        # history available before this transaction (cold-start signal)
    "has_baseline",          # 1 when >= 3 previous txns, i.e. the z-score is a real measurement
    "amount_avg_30d",        # NaN when no previous transaction
    "amount_std_30d",
    "amount_zscore_30d",
    "amount_to_avg_ratio",   # amount / previous average (NaN without history)
    "merchant_count_30d",
    "is_new_merchant",
    # --- v2 ---
    "txn_count_10m",         # burst detection (card testing)
    "amount_sum_10m",
    "txn_count_24h",
    "amount_sum_24h",
    "amount_max_30d",        # largest amount in the 30-day window, this transaction included
    "amount_to_max_30d",     # amount / 30-day max; 1.0 = new personal record
    "hour_of_day",
    "is_late_night",         # 22:00-03:59
    "day_of_week",           # 0 = Monday
]


def build_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Enriched rows (txn.enriched columns) -> model input matrix with FEATURES columns, float32."""
    x = pd.DataFrame(index=df.index)
    x["amount"] = df["amount"].astype(float)
    x["txn_count_1h"] = df["txn_count_1h"].astype(float)
    x["amount_sum_1h"] = df["amount_sum_1h"].astype(float)
    x["txn_count_30d"] = df["txn_count_30d"].astype(float)
    x["prev_count_30d"] = x["txn_count_30d"] - 1
    x["has_baseline"] = (x["prev_count_30d"] >= 3).astype(float)
    x["amount_avg_30d"] = pd.to_numeric(df["amount_avg_30d"], errors="coerce")
    x["amount_std_30d"] = pd.to_numeric(df["amount_std_30d"], errors="coerce")
    # the Flink z-score is 0.0 when there is no baseline: mark that as "unknown", not "normal"
    x["amount_zscore_30d"] = df["amount_zscore_30d"].astype(float).where(x["has_baseline"] == 1, np.nan)
    avg = x["amount_avg_30d"]
    x["amount_to_avg_ratio"] = np.where(avg.abs() > 1e-9, x["amount"] / avg, np.nan)
    x["merchant_count_30d"] = df["merchant_count_30d"].astype(float)
    x["is_new_merchant"] = df["is_new_merchant"].astype(float)
    # --- v2 ---
    for c in ("txn_count_10m", "amount_sum_10m", "txn_count_24h", "amount_sum_24h", "amount_max_30d"):
        x[c] = pd.to_numeric(df[c], errors="coerce")
    # 1.0 = this transaction is the largest of the card's last 30 days (a new personal record)
    x["amount_to_max_30d"] = np.where(x["amount_max_30d"] > 0, x["amount"] / x["amount_max_30d"], np.nan)
    clock = _clock(df)
    x["hour_of_day"] = clock.dt.hour.astype(float)
    x["is_late_night"] = ((x["hour_of_day"] >= 22) | (x["hour_of_day"] < 4)).astype(float)
    x["day_of_week"] = clock.dt.dayofweek.astype(float)
    return x[FEATURES].astype("float32")


def _clock(df: pd.DataFrame) -> pd.Series:
    """event_time for replayed rows, ingest_time for Plaid rows (UTC, as the pipeline stores them)."""
    ev = pd.to_datetime(df["event_time"], utc=True)
    if "source" in df and "ingest_time" in df:
        ing = pd.to_datetime(df["ingest_time"], utc=True)
        ev = ev.where(df["source"].astype(str) != "plaid", ing)
    return ev
