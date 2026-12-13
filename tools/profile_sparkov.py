"""Profile the Sparkov CSVs before training (checklist item 2).

  python tools/profile_sparkov.py                    # data/fraudTrain.csv + data/fraudTest.csv
Writes reports/sparkov_profile.md and prints the same.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FILES = {"fraudTrain": ROOT / "data" / "fraudTrain.csv", "fraudTest": ROOT / "data" / "fraudTest.csv"}
COLS = ["trans_date_trans_time", "cc_num", "merchant", "category", "amt", "trans_num",
        "merch_lat", "merch_long", "is_fraud"]
TRAIN_FRACTION, VAL_FRACTION = 0.50, 0.25   # rest of fraudTrain = test


def main() -> None:
    lines = ["# Sparkov data profile", ""]
    frames = {}
    for name, path in FILES.items():
        if not path.exists():
            sys.exit(f"missing {path}")
        df = pd.read_csv(path, usecols=COLS)
        df["ts"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
        frames[name] = df
        n, fraud = len(df), int(df["is_fraud"].sum())
        per_card = df.groupby("cc_num").size()
        days = (df["ts"].max() - df["ts"].min()).days or 1
        lines += [
            f"## {name}",
            f"- rows: {n:,}  |  fraud: {fraud:,} ({fraud / n:.3%})  |  label values: {sorted(df['is_fraud'].unique().tolist())}",
            f"- time range: {df['ts'].min()} → {df['ts'].max()} ({days} days)",
            f"- unparseable timestamps: {df['ts'].isna().sum()}",
            f"- rows out of time order (ts earlier than previous row): {(df['ts'].diff().dt.total_seconds() < 0).sum():,}",
            f"- duplicate trans_num: {df['trans_num'].duplicated().sum():,}",
            f"- missing values: " + ", ".join(f"{c}={df[c].isna().sum()}" for c in COLS),
            f"- cards: {df['cc_num'].nunique():,}  |  txns per card: min {per_card.min()}, median {int(per_card.median())}, max {per_card.max()}"
            f"  |  per card per day: {per_card.median() / days:.2f}",
            f"- same card + same timestamp (feature 'peers'): {df.duplicated(['cc_num', 'ts']).sum():,}",
            f"- amount: min {df['amt'].min():.2f}, median {df['amt'].median():.2f}, max {df['amt'].max():,.2f}"
            f"  |  fraud median {df.loc[df.is_fraud == 1, 'amt'].median():.2f}",
            "",
        ]

    tr, te = frames["fraudTrain"], frames["fraudTest"]
    c1, c2 = tr["ts"].quantile(TRAIN_FRACTION), tr["ts"].quantile(TRAIN_FRACTION + VAL_FRACTION)
    parts = {"train (first 50% of fraudTrain by time)": tr[tr.ts < c1],
             "validation (next 25%)": tr[(tr.ts >= c1) & (tr.ts < c2)],
             "test (last 25% of fraudTrain)": tr[tr.ts >= c2],
             "HOLD-OUT for Phase 4 (fraudTest, not used in training)": te}
    lines += ["## Planned split", f"- validation starts {c1}, test starts {c2}", "",
              "| split | rows | fraud | fraud rate | from | to |", "|---|---|---|---|---|---|"]
    for k, d in parts.items():
        lines.append(f"| {k} | {len(d):,} | {int(d.is_fraud.sum()):,} | {d.is_fraud.mean():.3%} | {d.ts.min()} | {d.ts.max()} |")
    lines += ["", f"- cards in test never seen in fraudTrain: {len(set(te.cc_num) - set(tr.cc_num)):,}",
              f"- gap between files: fraudTrain ends {tr.ts.max()}, fraudTest starts {te.ts.min()}"]

    out = ROOT / "reports" / "sparkov_profile.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
