"""After a Phase 4 run: how good were the model and the agents on the hold-out (fraudTest)?

  python tools/eval_agents.py                      # hold-out start read from data/phase4_holdout_start.txt
Writes reports/agent_eval.md:
  - model alone (transaction level): recall / precision of REVIEW+HIGH
  - cases: what the agents decided, and how often each verdict was truly fraud
  - agents vs "model alone" at case level: does BLOCK/ALLOW separate fraud from false alarms better
    than the score does?
  - speed: agent seconds per case, wait time
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from common.db import connect  # noqa: E402

start = (sys.argv[1] if len(sys.argv) > 1
         else (ROOT / "data" / "phase4_holdout_start.txt").read_text().strip())
conn = connect()


def q(sql, args=()):
    return pd.read_sql(sql, conn, params=args)


tx = q("""SELECT is_fraud_label y, risk_level <> 'LOW' AS flagged, risk_level FROM scored_txn
          WHERE is_fraud_label IS NOT NULL AND event_time >= %s""", (start,))
cases = q("""SELECT c.case_id, c.agent_verdict, c.agent_mode, c.agent_confidence, c.agent_seconds, c.n_txns,
                    c.max_score, c.risk_level, extract(epoch FROM c.agent_done_at - c.opened_at) wait_s,
                    max(s.is_fraud_label) y
             FROM cases c JOIN case_txns ct USING (case_id) JOIN scored_txn s USING (event_id)
             WHERE c.first_event_time >= %s AND c.agent_verdict IS NOT NULL
             GROUP BY c.case_id""", (start,))
L = [f"# Phase 4 evaluation: hold-out (fraudTest) from {start}", ""]
if tx.empty:
    sys.exit("no scored hold-out rows yet")
tp = int((tx.y.eq(1) & tx.flagged).sum()); fp = int((tx.y.eq(0) & tx.flagged).sum()); fn = int((tx.y.eq(1) & ~tx.flagged).sum())
L += ["## Model alone (every transaction)", "",
      f"- scored {len(tx):,} hold-out transactions, {int(tx.y.sum()):,} fraud",
      f"- flagged (REVIEW+HIGH): {int(tx.flagged.sum()):,}; caught {tp:,} of {tp + fn:,} frauds "
      f"(recall {tp / max(tp + fn, 1):.3f}), precision {tp / max(tp + fp, 1):.3f}, false alarms {fp:,}", ""]
if not cases.empty:
    L += ["## Agent verdicts (one case = all flagged txns of a card within 60 min)", "",
          f"- {len(cases):,} cases from {int(cases.n_txns.sum()):,} flagged transactions; "
          f"{int(cases.y.sum()):,} cases contain fraud", "",
          "| verdict | mode | cases | truly fraud | truly legit | fraud share |", "|---|---|---|---|---|---|"]
    for (v, m), g in cases.groupby(["agent_verdict", "agent_mode"]):
        L.append(f"| {v} | {m} | {len(g):,} | {int(g.y.sum()):,} | {int((1 - g.y).sum()):,} | {g.y.mean():.1%} |")
    blk = cases.agent_verdict.eq("BLOCK")
    alw = cases.agent_verdict.eq("ALLOW")
    hi = cases.risk_level.eq("HIGH")
    L += ["", "## Agents vs model alone (case level)", "",
          f"- model alone, 'HIGH => block': precision {cases.y[hi].mean():.3f}, "
          f"catches {int(cases.y[hi].sum())} of {int(cases.y.sum())} fraud cases",
          f"- agents, 'BLOCK': precision {cases.y[blk].mean() if blk.any() else float('nan'):.3f}, "
          f"catches {int(cases.y[blk].sum())} of {int(cases.y.sum())} fraud cases",
          f"- agents said ALLOW on {int(alw.sum())} cases: {int((1 - cases.y[alw]).sum())} were real false alarms "
          f"(work saved), {int(cases.y[alw].sum())} were fraud (missed)", "",
          "## Speed", "",
          f"- agent time per case: median {cases.agent_seconds.median():.1f} s, p95 {cases.agent_seconds.quantile(.95):.1f} s",
          f"- from case opened to verdict (queue + settle + work): median {cases.wait_s.median():.0f} s, "
          f"p95 {cases.wait_s.quantile(.95):.0f} s"]
out = ROOT / "reports" / "agent_eval.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(L) + "\n")
print("\n".join(L))
print(f"\nSaved {out}")
