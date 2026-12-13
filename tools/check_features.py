"""Independently recompute every Flink feature from the raw CSVs and compare row by row (checklist items 3, 6, 9).

Flink's window rule, reproduced exactly: a row at time t sees every row of the same account
with time in [t - window, t], including other rows at the SAME timestamp ("peers").

  python tools/check_features.py data/fraudTrain.csv
  python tools/check_features.py data/fraudTrain.csv --exclude-missing
      (recompute as if the rows Flink dropped never existed = exactly what Flink saw;
       every field should then match 100%, proving the feature math itself is right)
Writes reports/feature_check.md.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from collections import deque
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HOUR = np.int64(3600 * 1000)
MIN10 = np.int64(600 * 1000)
DAY = np.int64(24 * 3600 * 1000)
DAYS30 = np.int64(30 * 24 * 3600 * 1000)


def to_ms(values) -> pd.Series:
    """Any timestamp column -> integer milliseconds since epoch (UTC), whatever pandas' internal unit."""
    return pd.to_datetime(values, utc=True).dt.as_unit("ms").astype("int64")


def load_csvs(files) -> pd.DataFrame:
    parts = []
    for f in files:
        d = pd.read_csv(f, usecols=["trans_date_trans_time", "cc_num", "merchant", "amt", "trans_num", "is_fraud"])
        d["source_file"] = Path(f).stem
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    cards = {c: "cc_" + hashlib.sha256(str(c).encode()).hexdigest()[:16] for c in df["cc_num"].unique()}
    df["account_id"] = df["cc_num"].map(cards)
    df["merchant_name"] = df["merchant"].str.replace(r"^fraud_", "", regex=True)
    df["ms"] = to_ms(df["trans_date_trans_time"])
    return df.rename(columns={"trans_num": "transaction_id", "amt": "amount", "is_fraud": "is_fraud_label"})


def window_stats(keys: np.ndarray, t: np.ndarray, amt: np.ndarray, width: np.int64):
    """For rows sorted by (key, t): count, sum, sum of squares over [t - width, t] incl. peers."""
    n = len(t)
    cnt, s1, s2 = np.zeros(n, np.int64), np.zeros(n), np.zeros(n)
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], n]
    for a, b in zip(starts, ends):
        tt, aa = t[a:b], amt[a:b]
        hi = np.searchsorted(tt, tt, side="right")
        lo = np.searchsorted(tt, tt - width, side="left")
        c1 = np.r_[0.0, np.cumsum(aa)]
        c2 = np.r_[0.0, np.cumsum(aa * aa)]
        cnt[a:b], s1[a:b], s2[a:b] = hi - lo, c1[hi] - c1[lo], c2[hi] - c2[lo]
    return cnt, s1, s2


def window_max(keys, t, amt, width):
    """Max amount over [t - width, t] per key, same-timestamp peers included (Flink RANGE rule)."""
    out = np.empty(len(t))
    bounds = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        tt, aa = t[a:b], amt[a:b]
        lo = np.searchsorted(tt, tt - width, side="left")
        hi = np.searchsorted(tt, tt, side="right")
        # sliding-window max via a monotone deque (O(n))
        res, j = np.empty(len(tt)), 0

        dq = deque()
        for i in range(len(tt)):
            while j < hi[i]:
                while dq and aa[dq[-1]] <= aa[j]:
                    dq.pop()
                dq.append(j); j += 1
            while dq[0] < lo[i]:
                dq.popleft()
            res[i] = aa[dq[0]]
        out[a:b] = res
    return out


def expected_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["account_id", "ms"], kind="stable").reset_index(drop=True)
    acct = df["account_id"].to_numpy()
    t, amt = df["ms"].to_numpy(), df["amount"].to_numpy(float)
    df["exp_txn_count_1h"], df["exp_amount_sum_1h"], _ = window_stats(acct, t, amt, HOUR)
    df["exp_txn_count_10m"], df["exp_amount_sum_10m"], _ = window_stats(acct, t, amt, MIN10)
    df["exp_txn_count_24h"], df["exp_amount_sum_24h"], _ = window_stats(acct, t, amt, DAY)
    df["exp_amount_max_30d"] = window_max(acct, t, amt, DAYS30)
    n30, s30, q30 = window_stats(acct, t, amt, DAYS30)
    df["exp_txn_count_30d"] = n30
    n_prev = n30 - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        avg = np.where(n_prev > 0, (s30 - amt) / n_prev, np.nan)
        var = np.where(n_prev > 0, (q30 - amt * amt) / n_prev - avg * avg, np.nan)
        std = np.sqrt(np.maximum(var, 0.0))
        z = np.where((n_prev >= 3) & (std > 0), (amt - avg) / std, 0.0)
    df["exp_amount_avg_30d"], df["exp_amount_std_30d"], df["exp_amount_zscore_30d"] = avg, std, z
    # merchant counts: partition by (account, merchant)
    m = df.sort_values(["account_id", "merchant_name", "ms"], kind="stable")
    key = (m["account_id"] + "|" + m["merchant_name"]).to_numpy()
    mc, _, _ = window_stats(key, m["ms"].to_numpy(), m["amount"].to_numpy(float), DAYS30)
    df.loc[m.index, "exp_merchant_count_30d"] = mc
    df["exp_is_new_merchant"] = df["exp_merchant_count_30d"] == 1
    df["has_peer"] = df.duplicated(["account_id", "ms"], keep=False)
    return df


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    exclude = "--exclude-missing" in sys.argv
    files = [Path(a) for a in args] or [ROOT / "data" / "fraudTrain.csv"]
    raw = load_csvs(files)
    got = pd.read_parquet(ROOT / "data" / "training")
    got = got.drop_duplicates("transaction_id")
    missing = raw[~raw["transaction_id"].isin(set(got["transaction_id"]))]
    if exclude:
        raw = raw[raw["transaction_id"].isin(set(got["transaction_id"]))]
    exp = expected_features(raw)
    j = exp.merge(got, on="transaction_id", how="left", suffixes=("", "_flink"), indicator=True)

    lines = ["# Feature check: Flink export vs independent pandas recomputation", "",
             f"- rows in CSVs: {len(exp):,}",
             f"- rows exported by Flink: {len(got):,}",
             f"- CSV rows missing from the export: {len(missing):,} "
             f"({int(missing['is_fraud_label'].sum())} fraud); event times "
             f"{pd.to_datetime(missing['ms'], unit='ms').min()} to {pd.to_datetime(missing['ms'], unit='ms').max()}",
             f"- mode: {'recomputed WITHOUT the missing rows (what Flink actually saw)' if exclude else 'recomputed from ALL CSV rows'}",
             ""]
    both = j[j["_merge"] == "both"]
    checks = [
        ("label", both["is_fraud_label"] == both["is_fraud_label_flink"]),
        ("amount", np.isclose(both["amount"], both["amount_flink"])),
        ("account_id", both["account_id"] == both["account_id_flink"]),
        ("merchant_name", both["merchant_name"] == both["merchant_name_flink"]),
        ("event_time", both["ms"] == to_ms(both["event_time"])),
        ("txn_count_1h", both["exp_txn_count_1h"] == both["txn_count_1h"]),
        ("amount_sum_1h", np.isclose(both["exp_amount_sum_1h"], both["amount_sum_1h"], rtol=1e-6, atol=1e-6)),
        ("txn_count_10m", both["exp_txn_count_10m"] == both["txn_count_10m"]),
        ("amount_sum_10m", np.isclose(both["exp_amount_sum_10m"], both["amount_sum_10m"], rtol=1e-6, atol=1e-6)),
        ("txn_count_24h", both["exp_txn_count_24h"] == both["txn_count_24h"]),
        ("amount_sum_24h", np.isclose(both["exp_amount_sum_24h"], both["amount_sum_24h"], rtol=1e-6, atol=1e-6)),
        ("amount_max_30d", np.isclose(both["exp_amount_max_30d"], both["amount_max_30d"])),
        ("txn_count_30d", both["exp_txn_count_30d"] == both["txn_count_30d"]),
        ("amount_avg_30d", np.isclose(both["exp_amount_avg_30d"], both["amount_avg_30d"].astype(float),
                                      rtol=1e-6, atol=1e-6, equal_nan=True)),
        ("amount_std_30d", np.isclose(both["exp_amount_std_30d"], both["amount_std_30d"].astype(float),
                                      rtol=1e-3, atol=1e-3, equal_nan=True)),
        ("amount_zscore_30d", np.isclose(both["exp_amount_zscore_30d"], both["amount_zscore_30d"], rtol=1e-3, atol=1e-3)),
        ("merchant_count_30d", both["exp_merchant_count_30d"] == both["merchant_count_30d"]),
        ("is_new_merchant", both["exp_is_new_merchant"] == both["is_new_merchant"]),
    ]
    lines += ["| field | rows that match | mismatches |", "|---|---|---|"]
    bad_any = np.zeros(len(both), bool)
    for name, ok in checks:
        ok = np.asarray(ok)
        bad_any |= ~ok
        lines.append(f"| {name} | {ok.mean():.4%} | {(~ok).sum():,} |")
    lines += ["", f"- rows with a same-timestamp peer on the same card: {int(both['has_peer'].sum()):,}"
              " (Flink counts peers in the window; the recomputation does the same)"]
    if bad_any.any():
        lines += ["", "## First mismatching rows", "",
                  both.loc[bad_any, ["transaction_id", "account_id", "ms", "amount", "exp_txn_count_1h", "txn_count_1h",
                                     "exp_txn_count_30d", "txn_count_30d", "exp_amount_zscore_30d",
                                     "amount_zscore_30d"]].head(10).to_string(index=False)]
    if len(missing):
        per_day = pd.to_datetime(missing["ms"], unit="ms").dt.date.value_counts().sort_index()
        lines += ["", f"- missing rows spread over {per_day.size} days; busiest: "
                  + ", ".join(f"{d} ({n})" for d, n in per_day.sort_values(ascending=False).head(5).items())]
    out = ROOT / "reports" / ("feature_check_excluding_missing.md" if exclude else "feature_check.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
