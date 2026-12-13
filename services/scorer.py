"""Phase 3b: real-time scorer.

    txn.enriched ──► scorer ──► txn.scored   (every transaction, with score + reasons)
                           └──► txn.review   (score >= review threshold -> the Phase 4 agents)

For each batch of enriched transactions:
  1. build_matrix()           - the SAME feature code used in training (common/model_features.py)
  2. XGBoost                  - fraud_score; risk_level LOW / REVIEW / HIGH from model_card.json
  3. XGBoost pred_contribs    - per-transaction SHAP values -> top 3 reasons (what the agents explain)
  4. Isolation Forest         - label-free anomaly score (the honest signal for Plaid rows)

Delivery: at-least-once. Offsets are committed only after Kafka has confirmed every output message
of the batch, so a crash re-scores a few transactions instead of losing them. Consumers downstream
de-duplicate on event_id.

  python services/scorer.py                     # live: new transactions only (group offsets)
  python services/scorer.py --from-earliest     # also score what is already in txn.enriched
  python services/scorer.py --review-threshold 0.77   # override the model card for a demo
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.model_features import FEATURE_VERSION, FEATURES, build_matrix  # noqa: E402

ART = ROOT / "models" / "artifacts"
IN_TOPIC, SCORED_TOPIC, REVIEW_TOPIC = "txn.enriched", "txn.scored", "txn.review"
SCHEMA_FILE = ROOT / "schemas" / "scored.avsc"


def _ms(v) -> int:
    """datetime / pandas Timestamp / epoch-ms -> epoch milliseconds (naive times are UTC)."""
    if v is None:
        return 0
    if isinstance(v, (int, np.integer)):
        return int(v)
    t = pd.Timestamp(v)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return int(t.value // 1_000_000)


def _opt_str(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def _opt_int(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else int(v)


def _num(v):
    """float or None; NaN/inf (any float type, numpy included) -> None so JSON and Avro stay valid."""
    if v is None:
        return None
    f = float(v)
    return f if np.isfinite(f) else None


class Scorer:
    """Loads the trained artifacts once; score(rows) is pure (no Kafka), so it is unit-testable."""

    def __init__(self, review_override: float | None = None, top_k: int = 3) -> None:
        card = json.loads((ART / "model_card.json").read_text())
        if card.get("feature_version") != FEATURE_VERSION or card.get("features") != FEATURES:
            sys.exit(f"model_card.json was trained with feature_version {card.get('feature_version')}, "
                     f"code is {FEATURE_VERSION}: retrain (models/train.py) before scoring")
        self.booster = xgb.Booster()
        self.booster.load_model(ART / card.get("main_model_file", "xgboost.json"))
        self.iso = joblib.load(ART / "isolation_forest.joblib")
        dec = card.get("xgboost_decision") or {}
        self.high = float(dec.get("high_risk_threshold", card["thresholds"]["xgboost"]))
        self.review = float(review_override if review_override is not None
                            else dec.get("review_threshold", self.high))
        self.review = min(self.review, self.high)
        self.iso_thr = float(card["thresholds"]["isolation_forest"])
        self.version = f"xgb-fv{FEATURE_VERSION}-{card['created_at'][:19]}"
        self.top_k = top_k

    def score(self, rows: list[dict]) -> list[dict]:
        df = pd.DataFrame(rows)
        X = build_matrix(df)
        dm = xgb.DMatrix(X, feature_names=FEATURES)
        best = getattr(self.booster, "best_iteration", None)
        rng = (0, best + 1) if best is not None else (0, 0)
        p = self.booster.predict(dm, iteration_range=rng)
        contrib = self.booster.predict(dm, pred_contribs=True, iteration_range=rng)[:, :-1]  # drop bias
        a = -self.iso.score_samples(X)
        now = int(time.time() * 1000)
        out = []
        for i, r in enumerate(rows):
            s = float(p[i])
            level = "HIGH" if s >= self.high else "REVIEW" if s >= self.review else "LOW"
            order = np.argsort(-contrib[i])[: self.top_k]
            feats = X.iloc[i]
            out.append({
                "event_id": str(r["event_id"]), "transaction_id": str(r["transaction_id"]),
                "account_id": str(r["account_id"]), "source": str(r["source"]),
                "event_time": _ms(r["event_time"]), "ingest_time": _ms(r.get("ingest_time")), "scored_time": now,
                "amount": float(r["amount"]), "merchant_name": _opt_str(r.get("merchant_name")),
                "category": _opt_str(r.get("category")), "scenario_id": _opt_str(r.get("scenario_id")),
                "is_fraud_label": _opt_int(r.get("is_fraud_label")),
                "fraud_score": s, "risk_level": level,
                "anomaly_score": float(a[i]), "is_anomaly": bool(a[i] >= self.iso_thr),
                "top_reasons": [{"feature": FEATURES[j], "value": _num(feats.iloc[j]),
                                 "contribution": float(contrib[i, j])} for j in order],
                "features": {f: _num(feats[f]) for f in FEATURES},
                "model_version": self.version, "review_threshold": self.review, "high_threshold": self.high,
            })
        return out


def main() -> None:
    from confluent_kafka import Consumer, KafkaException
    from confluent_kafka.schema_registry.avro import AvroSerializer
    from confluent_kafka.serialization import MessageField, SerializationContext
    from dotenv import load_dotenv

    from common.kafka_io import bootstrap, make_decoder, make_producer, registry_client, send_to_dlq

    ap = argparse.ArgumentParser()
    ap.add_argument("--from-earliest", action="store_true")
    ap.add_argument("--group", default="fraudguard-scorer")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--review-threshold", type=float)
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    scorer = Scorer(args.review_threshold)
    print(f"model {scorer.version} | review >= {scorer.review:.4f} | high >= {scorer.high:.4f} | "
          f"anomaly >= {scorer.iso_thr:.4f}")
    decode = make_decoder()
    ser = AvroSerializer(registry_client(), SCHEMA_FILE.read_text(), lambda obj, ctx: obj)
    ctx_scored = SerializationContext(SCORED_TOPIC, MessageField.VALUE)
    ctx_review = SerializationContext(REVIEW_TOPIC, MessageField.VALUE)
    producer = make_producer()
    consumer = Consumer({"bootstrap.servers": bootstrap(), "group.id": args.group,
                         "enable.auto.commit": False,
                         "auto.offset.reset": "earliest" if args.from_earliest else "latest"})
    consumer.subscribe([IN_TOPIC])

    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    failed = []
    stats = {"scored": 0, "review": 0, "high": 0, "anomaly": 0, "dlq": 0}
    lat_ms: list[float] = []
    last_report = time.time()
    try:
        while not stop:
            msgs = consumer.consume(args.batch, timeout=1.0)
            if not msgs:
                continue
            rows = []
            for m in msgs:
                if m.error():
                    raise KafkaException(m.error())
                try:
                    rows.append(decode(IN_TOPIC, m.value()))
                except Exception as e:                       # undecodable -> DLQ, keep going
                    send_to_dlq(producer, m.value(), e, "scorer")
                    stats["dlq"] += 1
            if rows:
                for o in scorer.score(rows):
                    key = o["account_id"].encode()
                    producer.produce(SCORED_TOPIC, key=key, value=ser(o, ctx_scored),
                                     on_delivery=lambda err, _m: err and failed.append(err))
                    if o["risk_level"] != "LOW":
                        producer.produce(REVIEW_TOPIC, key=key, value=ser(o, ctx_review),
                                         on_delivery=lambda err, _m: err and failed.append(err))
                        stats["review"] += 1
                        stats["high"] += o["risk_level"] == "HIGH"
                    stats["anomaly"] += o["is_anomaly"]
                    if o["ingest_time"]:
                        lat_ms.append(o["scored_time"] - o["ingest_time"])
                stats["scored"] += len(rows)
            producer.flush(30)
            if failed:
                sys.exit(f"{len(failed)} output messages failed ({failed[0]}); offsets NOT committed, "
                         "restart to re-score this batch")
            consumer.commit(asynchronous=False)              # only after every output is confirmed
            if time.time() - last_report >= 10:
                q = np.percentile(lat_ms, [50, 95]) if lat_ms else [0, 0]
                print(f"{datetime.now(timezone.utc):%H:%M:%S} scored {stats['scored']:,} | review {stats['review']:,} "
                      f"(high {stats['high']:,}) | anomalies {stats['anomaly']:,} | dlq {stats['dlq']} | "
                      f"ingest->scored p50 {q[0]:,.0f} ms p95 {q[1]:,.0f} ms")
                lat_ms.clear()
                last_report = time.time()
    finally:
        producer.flush(30)
        consumer.close()
        print(f"stopped: {stats}")


if __name__ == "__main__":
    main()
