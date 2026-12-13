"""Build / refresh the case memory (RAG vector store) the agents search.

Sources (all are FLAGGED transactions whose outcome is known):
  1. history  - fraudTrain's validation+test period (never used to fit the model): Flink-exported
                features from data/training, scored with the current model; outcome = dataset label.
  2. live     - flagged rows already in scored_txn (replay) with a label = a confirmed chargeback.
                The agents only ever see these after the outcome lag (default 3 days), enforced at
                query time, so a case never sees its own or very recent outcomes.
  3. analyst  - cases an analyst decided in the console (FRAUD / LEGIT) override the label.

Also fits models/artifacts/memory_scaler.json (vector standardization) from the history rows.

  python tools/build_case_memory.py              # all three sources
  python tools/build_case_memory.py --live-only  # refresh 2 + 3 (cheap; run after a replay)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from common.case_memory import embed_matrix, fit_scaler, load_scaler, to_pg  # noqa: E402
from common.db import connect  # noqa: E402
from common.model_features import FEATURES, build_matrix  # noqa: E402

ART = ROOT / "models" / "artifacts"
UPSERT = """INSERT INTO case_memory (memory_id, account_id, source, event_time, amount, merchant_name, category,
                                     hour_of_day, fraud_score, risk_level, outcome, outcome_source, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (memory_id) DO UPDATE SET outcome = EXCLUDED.outcome,
                 outcome_source = EXCLUDED.outcome_source, embedding = EXCLUDED.embedding"""


def thresholds():
    card = json.loads((ART / "model_card.json").read_text())
    dec = card.get("xgboost_decision") or {}
    high = float(dec.get("high_risk_threshold", card["thresholds"]["xgboost"]))
    review = min(float(dec.get("review_threshold", high)), high)
    return card, review, high


def history(conn) -> int:
    card, review, high = thresholds()
    cut = re.findall(r"\d{4}-\d{2}-\d{2}[ T][\d:]+", card["split"]["split_points"])[0]
    df = pd.read_parquet(ROOT / "data" / "training")
    df = df[df["is_fraud_label"].notna()].drop_duplicates("transaction_id")
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    df = df[df["event_time"] >= pd.Timestamp(cut, tz="UTC")].reset_index(drop=True)   # never trained on
    X = build_matrix(df)
    booster = xgb.Booster()
    booster.load_model(ART / card.get("main_model_file", "xgboost.json"))
    best = getattr(booster, "best_iteration", None)
    score = booster.predict(xgb.DMatrix(X, feature_names=FEATURES),
                            iteration_range=(0, best + 1) if best is not None else (0, 0))
    flagged = score >= review
    scaler = fit_scaler(X[flagged].to_numpy())
    emb = embed_matrix(X[flagged].to_numpy(), scaler)
    d = df[flagged].reset_index(drop=True)
    Xf = X[flagged].reset_index(drop=True)
    s = score[flagged]
    id_col = "event_id" if "event_id" in d else "transaction_id"
    rows = [(str(d[id_col][i]), d["account_id"][i], str(d["source"][i]), d["event_time"][i].to_pydatetime(),
             float(d["amount"][i]), d["merchant_name"][i], d["category"][i], int(Xf["hour_of_day"][i]),
             float(s[i]), "HIGH" if s[i] >= high else "REVIEW",
             "FRAUD" if int(d["is_fraud_label"][i]) == 1 else "LEGIT", "historical_label", to_pg(emb[i]))
            for i in range(len(d))]
    with conn.cursor() as cur:
        cur.executemany(UPSERT, rows)
    conn.commit()
    n_f = sum(r[10] == "FRAUD" for r in rows)
    print(f"history: {len(rows):,} flagged transactions from {cut} on ({n_f:,} fraud, {len(rows) - n_f:,} legit); "
          f"scaler fitted")
    return len(rows)


def live(conn) -> int:
    load_scaler()
    with conn.cursor() as cur:
        cur.execute("""SELECT event_id, account_id, source, event_time, amount, merchant_name, category, features,
                              fraud_score, risk_level, is_fraud_label
                       FROM scored_txn WHERE risk_level <> 'LOW' AND is_fraud_label IS NOT NULL""")
        flagged = cur.fetchall()
        cur.execute("""SELECT ct.event_id, c.analyst_decision FROM cases c JOIN case_txns ct USING (case_id)
                       WHERE c.analyst_decision IS NOT NULL""")
        analyst = dict(cur.fetchall())
    if flagged:
        feats = np.array([[np.nan if (r[7] or {}).get(f) is None else float(r[7][f]) for f in FEATURES]
                          for r in flagged])
        emb = embed_matrix(feats)
    rows = []
    for i, r in enumerate(flagged):
        outcome, src = ("FRAUD" if r[10] == 1 else "LEGIT"), "chargeback_label"
        if r[0] in analyst:
            outcome, src = ("FRAUD" if analyst[r[0]] == "FRAUD" else "LEGIT"), "analyst"
        hour = (r[7] or {}).get("hour_of_day")
        rows.append((r[0], r[1], r[2], r[3], r[4], r[5], r[6], None if hour is None else int(hour),
                     r[8], r[9], outcome, src, to_pg(emb[i])))
    with conn.cursor() as cur:
        cur.executemany(UPSERT, rows)
    conn.commit()
    print(f"live: {len(rows):,} flagged scored transactions with known outcomes "
          f"({sum(r[11] == 'analyst' for r in rows)} from analyst decisions)")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-only", action="store_true")
    args = ap.parse_args()
    conn = connect()
    if not args.live_only:
        history(conn)
    live(conn)
    with conn.cursor() as cur:
        cur.execute("SELECT outcome_source, outcome, count(*) FROM case_memory GROUP BY 1, 2 ORDER BY 1, 2")
        print("case_memory:", ", ".join(f"{a}/{b}={c:,}" for a, b, c in cur.fetchall()))
    conn.close()


if __name__ == "__main__":
    main()
