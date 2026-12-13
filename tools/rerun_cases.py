"""Re-investigate a random sample of finished hold-out cases with the current agents (no replay needed).

1. snapshots every finished verdict into agent_runs under --old-label (default v1), once
2. picks --n random hold-out cases (fixed --seed, so the sample is reproducible) and puts them back in
   the queue (status OPEN); analyst decisions are kept
3. while services/agents.py (--run-label v2) is running, the workers pick them up within seconds

  python tools/rerun_cases.py --n 300
  python tools/compare_runs.py --a v1 --b v2        # after the agents finish the sample
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from common.db import connect  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", default="7")
ap.add_argument("--old-label", default="v1")
ap.add_argument("--since", default=None, help="hold-out start (default: data/phase4_holdout_start.txt)")
args = ap.parse_args()
since = args.since or (ROOT / "data" / "phase4_holdout_start.txt").read_text().strip()

conn = connect()
with conn.cursor() as cur:
    cur.execute("""INSERT INTO agent_runs (case_id, run_label, verdict, confidence, mode, model, summary, evidence, seconds,
                                           done_at)
                   SELECT case_id, %s, agent_verdict, agent_confidence, agent_mode, agent_model, agent_summary,
                          agent_evidence, agent_seconds, coalesce(agent_done_at, now())
                   FROM cases WHERE agent_verdict IS NOT NULL AND first_event_time >= %s
                   ON CONFLICT (case_id, run_label) DO NOTHING""", (args.old_label, since))
    print(f"snapshot: {cur.rowcount:,} verdicts saved as run '{args.old_label}' (existing ones kept)")
    cur.execute("""SELECT case_id FROM cases c
                   WHERE first_event_time >= %s
                     AND EXISTS (SELECT 1 FROM agent_runs r WHERE r.case_id = c.case_id AND r.run_label = %s)
                   ORDER BY md5(case_id || %s) LIMIT %s""", (since, args.old_label, args.seed, args.n))
    ids = [r[0] for r in cur.fetchall()]
    cur.execute("""UPDATE cases SET status = 'OPEN', opened_at = now() - interval '1 hour',
                       agent_verdict = NULL, agent_confidence = NULL, agent_summary = NULL, agent_evidence = NULL,
                       agent_trace = NULL, agent_mode = NULL, agent_model = NULL, agent_seconds = NULL,
                       agent_done_at = NULL
                   WHERE case_id = ANY(%s)""", (ids,))
conn.commit()
(ROOT / "data" / "rerun_sample.txt").write_text("\n".join(ids) + "\n")
print(f"re-queued {len(ids):,} hold-out cases (list in data/rerun_sample.txt); "
      f"agents.py --run-label v2 will pick them up")
