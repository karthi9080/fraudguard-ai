"""Does a candidate feature carry fraud signal? Quick univariate check on the raw Sparkov CSV.

Looks only at the TRAIN part (first 50% by time of fraudTrain), so the decision never peeks at the
validation/test rows the model is judged on.

For each candidate it prints:
  ROC-AUC   - 0.5 = no signal; shown as max(auc, 1 - auc) so the direction does not matter
  lift      - fraud rate in the riskiest decile / overall fraud rate (1.0 = no signal)
  per-decile fraud rates

Candidates:
  dist_to_home_km   Haversine(cardholder home, merchant)                 [needs home lat/long]
  travel_speed_kmh  distance between consecutive merchants / time gap    [needs merchant lat/long]
  hour_of_day, is_late_night (22:00-03:59), day_of_week
  amount            reference: a feature we know is strong

  python tools/signal_check.py                 # data/fraudTrain.csv
Writes reports/signal_check.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "fraudTrain.csv"
    df = pd.read_csv(path, usecols=["trans_date_trans_time", "cc_num", "amt", "lat", "long",
                                    "merch_lat", "merch_long", "is_fraud"])
    df["t"] = pd.to_datetime(df["trans_date_trans_time"])
    df = df[df["t"] < df["t"].quantile(0.50)].sort_values(["cc_num", "t"], kind="stable")

    df["dist_to_home_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    g = df.groupby("cc_num")
    hop = haversine_km(g["merch_lat"].shift(), g["merch_long"].shift(), df["merch_lat"], df["merch_long"])
    hours = (df["t"] - g["t"].shift()).dt.total_seconds() / 3600
    df["travel_speed_kmh"] = hop / hours.clip(lower=1 / 60)          # gaps under 1 minute count as 1 minute
    df["hour_of_day"] = df["t"].dt.hour
    df["is_late_night"] = ((df["hour_of_day"] >= 22) | (df["hour_of_day"] < 4)).astype(int)
    df["day_of_week"] = df["t"].dt.dayofweek
    df["amount"] = df["amt"]

    y, base = df["is_fraud"].to_numpy(), df["is_fraud"].mean()
    lines = ["# Signal check: candidate features (fraudTrain, train half only)", "",
             f"{len(df):,} rows, {int(y.sum()):,} fraud ({base:.3%}).", "",
             "| feature | ROC-AUC | lift in riskiest decile | verdict |", "|---|---|---|---|"]
    detail = []
    for f in ["amount", "dist_to_home_km", "travel_speed_kmh", "hour_of_day", "is_late_night", "day_of_week"]:
        x = df[f]
        ok = x.notna().to_numpy()
        auc = roc_auc_score(y[ok], x[ok])
        auc = max(auc, 1 - auc)
        if x.nunique() > 20:
            bins = pd.qcut(x[ok], 10, duplicates="drop")
        else:
            bins = x[ok]
        rate = df.loc[ok].groupby(bins, observed=True)["is_fraud"].mean()
        lift = rate.max() / base
        verdict = "strong" if auc >= 0.70 else "useful" if auc >= 0.60 else "weak" if auc >= 0.55 else "no signal"
        lines.append(f"| {f} | {auc:.3f} | {lift:.2f}x | {verdict} |")
        detail += ["", f"### {f}", "", "| bucket | fraud rate |", "|---|---|"]
        detail += [f"| {k} | {v:.3%} |" for k, v in rate.items()]
    lines += ["", "Rule used: add a feature to the model only if it is at least 'weak' here AND it can be computed "
              "the same way for Plaid. hour_of_day / is_late_night / day_of_week need no pipeline change "
              "(build_matrix); the geo features would need the Avro schema to carry home and merchant "
              "coordinates, and Plaid has no cardholder home location."]
    out = ROOT / "reports" / "signal_check.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines + detail) + "\n")
    print("\n".join(lines))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
