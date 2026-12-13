"""Compare two agent runs on exactly the same cases, against ground truth.

  python tools/compare_runs.py --a v1 --b v2
Writes reports/agent_compare.md: per run, BLOCK precision / fraud caught, what ALLOW and MONITOR
really were, how varied the confidence is, the combined model+agent policies, and a retrieval-only
baseline ("block if most similar past cases were fraud") to show what the LLM adds on top of RAG.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from common.db import connect  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--a", default="v1")
ap.add_argument("--b", default="v2")
args = ap.parse_args()
conn = connect()
df = pd.read_sql("""
    WITH truth AS (SELECT ct.case_id, max(s.is_fraud_label) y FROM case_txns ct JOIN scored_txn s USING (event_id)
                   GROUP BY 1)
    SELECT r.case_id, r.run_label, r.verdict, r.confidence, r.mode, r.seconds, r.memory_fraud_share,
           c.risk_level, t.y
    FROM agent_runs r JOIN cases c USING (case_id) JOIN truth t USING (case_id)
    WHERE r.run_label IN (%s, %s) AND t.y IS NOT NULL""", conn, params=(args.a, args.b))
both = set(df[df.run_label == args.a].case_id) & set(df[df.run_label == args.b].case_id)
df = df[df.case_id.isin(both)]
if df.empty:
    sys.exit(f"no cases have both runs '{args.a}' and '{args.b}' yet")
n, n_fraud = len(both), int(df[df.run_label == args.a].y.sum())
L = [f"# Agent runs compared: {args.a} vs {args.b}", "",
     f"{n:,} identical cases, {n_fraud:,} contain fraud ({n_fraud / n:.1%}).", "",
     "## Verdicts vs truth", "",
     "| run | verdict | cases | truly fraud | fraud share |", "|---|---|---|---|---|"]
for run in (args.a, args.b):
    for v, g in df[df.run_label == run].groupby("verdict"):
        L.append(f"| {run} | {v} | {len(g)} | {int(g.y.sum())} | {g.y.mean():.1%} |")


def pol(name, mask, g):
    sel = g[mask]
    prec = sel.y.mean() if len(sel) else float("nan")
    return f"| {name} | {len(sel)} | {prec:.3f} | {int(sel.y.sum())} of {n_fraud} |"


L += ["", "## Decision policies (what gets blocked)", "",
      "| policy | blocked | precision | fraud caught |", "|---|---|---|---|"]
a = df[df.run_label == args.a].set_index("case_id")
L.append(pol("model alone: HIGH", a.risk_level == "HIGH", a))
for run in (args.a, args.b):
    g = df[df.run_label == run].set_index("case_id")
    L.append(pol(f"{run}: agent BLOCK", g.verdict == "BLOCK", g))
    L.append(pol(f"{run}: HIGH and agent BLOCK", (g.risk_level == "HIGH") & (g.verdict == "BLOCK"), g))
    L.append(pol(f"{run}: HIGH unless agent ALLOW", (g.risk_level == "HIGH") & (g.verdict != "ALLOW"), g))
b = df[df.run_label == args.b].set_index("case_id")
if b.memory_fraud_share.notna().any():
    L.append(pol("retrieval only: similar-cases fraud share >= 0.6", b.memory_fraud_share.fillna(0) >= 0.6, b))
    L.append(pol("retrieval only: HIGH unless share <= 0.25",
                 (b.risk_level == "HIGH") & ~(b.memory_fraud_share.fillna(1) <= 0.25), b))
L += ["", "## Behaviour", ""]
for run in (args.a, args.b):
    g = df[df.run_label == run]
    L.append(f"- {run}: {g.confidence.round(2).nunique()} distinct confidence values, "
             f"median {g.seconds.median():.1f} s per case, modes {g['mode'].value_counts().to_dict()}")
out = ROOT / "reports" / "agent_compare.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nSaved {out}")
