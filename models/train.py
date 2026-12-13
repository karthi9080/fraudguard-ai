"""Phase 3: train and evaluate the fraud models on the Flink-exported features.

Split (by time, never random), all inside fraudTrain:
  train      = first 50%  (by event_time)
  validation = next 25%   -> early stopping + threshold choice
  test       = last 25%   -> touched once, for the model's final numbers
fraudTest.csv is NOT used here: it is reserved for the end-to-end pipeline + agents test (Phase 4).

Models:
  logistic regression  - simple baseline
  XGBoost              - main model
  Isolation Forest     - unsupervised anomaly score (no labels), the honest option for Plaid

Phase 3 v2:
  - XGBoost hyperparameters are tuned by random search (fit on train, early-stop and pick the best
    on VALIDATION PR-AUC; test is still touched once, at the end).
  - Two XGBoost thresholds, both chosen on validation:
      high_risk threshold = best F1 (as before)
      review threshold    = lower, set so that validation recall reaches --target-recall.
    Everything >= review goes to the agents; the report shows the cost (extra cases) at several recalls.

  python models/train.py                       # tune (16 trials) + target recall 0.75
  python models/train.py --target-recall 0.80 --trials 24
  python models/train.py --no-tune             # v1 hyperparameters, fastest
Outputs: models/artifacts/*  and  reports/model_report.md (+ pr_curves.png)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.model_features import FEATURE_VERSION, FEATURES, build_matrix  # noqa: E402

ART = ROOT / "models" / "artifacts"
REP = ROOT / "reports"
TRAIN_FRACTION, VAL_FRACTION = 0.50, 0.25   # test = the remaining 25%
SEED = 42


def load_splits():
    df = pd.read_parquet(ROOT / "data" / "training")
    df = df[df["is_fraud_label"].notna()].drop_duplicates("transaction_id")   # labeled replay rows only
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    reserved = set(pd.read_csv(ROOT / "data" / "fraudTest.csv", usecols=["trans_num"])["trans_num"])
    df = df[~df["transaction_id"].isin(reserved)]        # never touch the Phase 4 hold-out
    c1 = df["event_time"].quantile(TRAIN_FRACTION)
    c2 = df["event_time"].quantile(TRAIN_FRACTION + VAL_FRACTION)
    train = df[df["event_time"] < c1]
    val = df[(df["event_time"] >= c1) & (df["event_time"] < c2)]
    test = df[df["event_time"] >= c2]
    return train, val, test, f"{c1} (validation) / {c2} (test)"


def metrics_at(y, score, thr):
    pred = score >= thr
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"pr_auc": float(average_precision_score(y, score)), "roc_auc": float(roc_auc_score(y, score)),
            "threshold": float(thr), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def best_f1_threshold(y, score):
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f1))])


V1_PARAMS = dict(learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                 reg_lambda=1.0, gamma=0.0)


def sample_params(rng):
    return dict(learning_rate=float(rng.choice([0.03, 0.05, 0.08, 0.1])),
                max_depth=int(rng.choice([4, 5, 6, 7, 8, 10])),
                subsample=float(rng.choice([0.6, 0.7, 0.8, 0.9, 1.0])),
                colsample_bytree=float(rng.choice([0.5, 0.6, 0.7, 0.8, 1.0])),
                min_child_weight=float(rng.choice([1, 3, 5, 10, 20])),
                reg_lambda=float(rng.choice([0.5, 1, 2, 5, 10])),
                gamma=float(rng.choice([0, 0.1, 0.5, 1.0])))


def fit_xgb(params, spw, Xtr, ytr, Xva, yva):
    m = XGBClassifier(n_estimators=3000, tree_method="hist", scale_pos_weight=spw, eval_metric="aucpr",
                      early_stopping_rounds=100, random_state=SEED, n_jobs=-1, **params)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def recall_threshold(y, score, target):
    """Highest threshold whose recall on y is still >= target (the fewest extra cases for that recall)."""
    p, r, t = precision_recall_curve(y, score)
    ok = np.flatnonzero(r[:-1] >= target)
    return float(t[ok[-1]]) if ok.size else float(t[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-recall", type=float, default=0.75,
                    help="validation recall the agents' review threshold must reach (default 0.75)")
    ap.add_argument("--trials", type=int, default=16, help="random-search trials for XGBoost")
    ap.add_argument("--no-tune", action="store_true", help="skip the search, use the v1 hyperparameters")
    args = ap.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    REP.mkdir(exist_ok=True)
    train, val, test, cut = load_splits()
    Xtr, Xva, Xte = build_matrix(train), build_matrix(val), build_matrix(test)
    ytr, yva, yte = (d["is_fraud_label"].astype(int).to_numpy() for d in (train, val, test))
    print(f"train {len(ytr):,} rows ({ytr.sum():,} fraud) | val {len(yva):,} ({yva.sum():,}) | "
          f"test {len(yte):,} ({yte.sum():,}) | split points {cut}")

    models, scores = {}, {}

    # 1. logistic regression baseline (imputation + scaling fitted on TRAIN only)
    t0 = time.time()
    lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                       LogisticRegression(class_weight="balanced", max_iter=2000))
    lr.fit(Xtr, ytr)
    models["logistic_regression"] = (lr, time.time() - t0)
    scores["logistic_regression"] = (lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1])

    # 2. XGBoost (handles missing values itself; class imbalance via scale_pos_weight)
    t0 = time.time()
    spw = (len(ytr) - ytr.sum()) / max(ytr.sum(), 1)
    candidates = [V1_PARAMS] + ([] if args.no_tune else
                                [sample_params(np.random.default_rng(SEED + i)) for i in range(args.trials)])
    search, xgb, best_ap = [], None, -1.0
    for i, params in enumerate(candidates):
        t1 = time.time()
        m = fit_xgb(params, spw, Xtr, ytr, Xva, yva)
        ap_val = float(average_precision_score(yva, m.predict_proba(Xva)[:, 1]))
        search.append({"trial": i, "val_pr_auc": round(ap_val, 4), "trees": int(m.best_iteration) + 1,
                       "seconds": round(time.time() - t1, 1), **params})
        print(f"  trial {i:2d}  val PR-AUC {ap_val:.4f}  trees {m.best_iteration + 1:4d}  "
              f"{'(v1 params)' if i == 0 else params}")
        if ap_val > best_ap:
            xgb, best_ap, best_params = m, ap_val, params
    models["xgboost"] = (xgb, time.time() - t0)
    scores["xgboost"] = (xgb.predict_proba(Xva)[:, 1], xgb.predict_proba(Xte)[:, 1])

    # 3. Isolation Forest: never sees labels; higher score = more unusual
    t0 = time.time()
    iso = make_pipeline(SimpleImputer(strategy="median"),
                        IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1))
    iso.fit(Xtr)
    models["isolation_forest"] = (iso, time.time() - t0)
    scores["isolation_forest"] = (-iso.score_samples(Xva), -iso.score_samples(Xte))

    # threshold chosen on VALIDATION (best F1), then applied unchanged to TEST
    results = {}
    for name, (sva, ste) in scores.items():
        thr = best_f1_threshold(yva, sva)
        results[name] = {"validation": metrics_at(yva, sva, thr), "test": metrics_at(yte, ste, thr),
                         "train_seconds": round(models[name][1], 1)}
        hb = Xte["has_baseline"].to_numpy() == 1
        results[name]["test_by_history"] = {
            "with_baseline (>=3 previous txns)": metrics_at(yte[hb], ste[hb], thr) if yte[hb].sum() else None,
            "cold_start (<3 previous txns)": metrics_at(yte[~hb], ste[~hb], thr) if yte[~hb].sum() else None}

    # the agents' REVIEW threshold: lower than best-F1, chosen on validation for the target recall
    sva_x, ste_x = scores["xgboost"]
    review_thr = min(recall_threshold(yva, sva_x, args.target_recall), results["xgboost"]["validation"]["threshold"])
    results["xgboost"]["review"] = {"target_recall": args.target_recall,
                                    "validation": metrics_at(yva, sva_x, review_thr),
                                    "test": metrics_at(yte, ste_x, review_thr)}
    test_days = max((test.event_time.max() - test.event_time.min()).total_seconds() / 86400, 1e-9)
    recall_table = []
    for tr in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        thr = recall_threshold(yva, sva_x, tr)
        mt = metrics_at(yte, ste_x, thr)
        recall_table.append({"target_val_recall": tr, "threshold": thr, "test_precision": mt["precision"],
                             "test_recall": mt["recall"], "test_cases": mt["tp"] + mt["fp"],
                             "cases_per_day": (mt["tp"] + mt["fp"]) / test_days, "false_alarms": mt["fp"]})

    # scoring latency of the main model (what the streaming scorer will pay)
    one = Xte.iloc[[0]]
    t0 = time.perf_counter()
    for _ in range(200):
        xgb.predict_proba(one)
    single_ms = (time.perf_counter() - t0) / 200 * 1000
    t0 = time.perf_counter()
    xgb.predict_proba(Xte)
    batch_us = (time.perf_counter() - t0) / len(Xte) * 1e6

    # ---------- save artifacts ----------
    xgb.save_model(ART / "xgboost.json")
    joblib.dump(lr, ART / "logistic_regression.joblib")
    joblib.dump(iso, ART / "isolation_forest.joblib")
    sql = (ROOT / "flink" / "sql" / "features_train.sql").read_bytes()
    card = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "feature_version": FEATURE_VERSION, "features": FEATURES,
        "feature_builder": "common/model_features.py:build_matrix",
        "flink_sql_sha256": hashlib.sha256(sql).hexdigest(),
        "main_model": "xgboost", "main_model_file": "xgboost.json",
        "thresholds": {k: v["validation"]["threshold"] for k, v in results.items()},
        "xgboost_decision": {"review_threshold": review_thr,
                             "high_risk_threshold": results["xgboost"]["validation"]["threshold"],
                             "rule": "score >= review -> txn.review (agents); score >= high_risk -> also flagged high risk",
                             "target_validation_recall": args.target_recall},
        "xgboost_params": best_params, "xgboost_search": search,
        "recall_table": recall_table,
        "isolation_forest_note": "score = -score_samples(); higher = more anomalous",
        "split": {"train_rows": int(len(ytr)), "validation_rows": int(len(yva)), "test_rows": int(len(yte)),
                  "split_points": str(cut),
                  "train_range": [str(train.event_time.min()), str(train.event_time.max())],
                  "test_range": [str(test.event_time.min()), str(test.event_time.max())]},
        "xgboost_best_iteration": int(xgb.best_iteration),
        "latency": {"xgboost_single_row_ms": round(single_ms, 3), "xgboost_batch_us_per_row": round(batch_us, 2)},
        "results": results,
    }
    (ART / "model_card.json").write_text(json.dumps(card, indent=2))

    # ---------- report ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (split_name, idx, y) in zip(axes, [("validation", 0, yva), ("test", 1, yte)]):
        for name in scores:
            p, r, _ = precision_recall_curve(y, scores[name][idx])
            ax.plot(r, p, label=f"{name} (PR-AUC {results[name][split_name]['pr_auc']:.3f})")
        ax.set_title(f"Precision-recall, {split_name}")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(REP / "pr_curves.png", dpi=130)

    rv = results["xgboost"]["review"]
    lines_review = ["", f"## Agent review threshold (target validation recall {args.target_recall:.2f})", "",
                    f"- review threshold {review_thr:.4f} (high-risk / best-F1 threshold "
                    f"{results['xgboost']['validation']['threshold']:.4f})",
                    f"- on test: recall {rv['test']['recall']:.3f}, precision {rv['test']['precision']:.3f}, "
                    f"caught {rv['test']['tp']:,} of {rv['test']['tp'] + rv['test']['fn']:,} frauds, "
                    f"{rv['test']['fp']:,} false alarms, {(rv['test']['tp'] + rv['test']['fp']) / test_days:,.1f} cases/day",
                    "", "| validation recall target | threshold | test recall | test precision | cases on test | cases/day | false alarms |",
                    "|---|---|---|---|---|---|---|"]
    lines_review += [f"| {r['target_val_recall']:.2f} | {r['threshold']:.4f} | {r['test_recall']:.3f} | "
                     f"{r['test_precision']:.3f} | {r['test_cases']:,} | {r['cases_per_day']:,.1f} | {r['false_alarms']:,} |"
                     for r in recall_table]
    top = sorted(search, key=lambda r: -r["val_pr_auc"])[:5]
    lines_review += ["", f"## XGBoost hyperparameter search ({len(search)} trials, picked on validation PR-AUC)", "",
                     "| trial | val PR-AUC | trees | lr | depth | subsample | colsample | min_child | lambda | gamma |",
                     "|---|---|---|---|---|---|---|---|---|---|"]
    lines_review += [f"| {r['trial']}{' (v1)' if r['trial'] == 0 else ''} | {r['val_pr_auc']:.4f} | {r['trees']} | "
                     f"{r['learning_rate']} | {r['max_depth']} | {r['subsample']} | {r['colsample_bytree']} | "
                     f"{r['min_child_weight']} | {r['reg_lambda']} | {r['gamma']} |" for r in top]

    imp = pd.Series(xgb.get_booster().get_score(importance_type="gain")).reindex(FEATURES).fillna(0)
    lines = ["# FraudGuard Phase 3 model report", "",
             f"Train {len(ytr):,} rows ({ytr.sum():,} fraud, {ytr.mean():.3%}) · validation {len(yva):,} "
             f"({yva.sum():,}) · test {len(yte):,} ({yte.sum():,}). Split points: {cut}.",
             "Threshold = best F1 on validation, applied unchanged to test.", "",
             "| model | split | PR-AUC | ROC-AUC | precision | recall | F1 | false-positive rate | threshold |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        for s in ("validation", "test"):
            m = r[s]
            lines.append(f"| {name} | {s} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | {m['precision']:.3f} | "
                         f"{m['recall']:.3f} | {m['f1']:.3f} | {m['false_positive_rate']:.4%} | {m['threshold']:.4f} |")
    m = results["xgboost"]["test"]
    lines += ["", f"XGBoost on test: caught {m['tp']:,} of {m['tp'] + m['fn']:,} frauds, "
              f"{m['fp']:,} false alarms out of {m['fp'] + m['tn']:,} legitimate transactions.", "",
              "## XGBoost on test, by account history", ""]
    for seg, mm in results["xgboost"]["test_by_history"].items():
        if mm:
            lines.append(f"- {seg}: precision {mm['precision']:.3f}, recall {mm['recall']:.3f}, "
                         f"PR-AUC {mm['pr_auc']:.3f} ({mm['tp'] + mm['fn']:,} frauds)")
    lines += lines_review
    lines += ["", "## XGBoost feature importance (gain)", ""]
    lines += [f"- {k}: {v:,.1f}" for k, v in imp.sort_values(ascending=False).items()]
    lines += ["", f"Scoring latency: {single_ms:.2f} ms for one row, {batch_us:.1f} µs per row in batch.",
              f"Training time (s): " + ", ".join(f"{k} {v['train_seconds']}" for k, v in results.items())]
    (REP / "model_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved {ART}/ and {REP}/model_report.md, {REP}/pr_curves.png")


if __name__ == "__main__":
    main()
