"""Stage 4 scaling / configuration impact: how fast do the agents clear a fixed backlog?

For each configuration (engine:workers), the same number of finished hold-out cases is put back in the
queue and services/agents.py is started with that configuration; we time how long it takes to finish them
all. The GPU VM is shared, so more workers means more concurrent LLM requests batched by SGLang.

Run on VM5 (stop the agents service first; the script does it if it was installed with systemd):
  python tools/scale_agents.py                                   # crewai:4 crewai:8 crewai:16 simple:8 rules:8
  python tools/scale_agents.py --configs crewai:8 crewai:16 --cases 64
Writes reports/scaling.md
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from common.db import connect  # noqa: E402


def requeue(conn, n: int, seed: str, since: str) -> list[str]:
    with conn.cursor() as cur:
        cur.execute("""SELECT case_id FROM cases WHERE first_event_time >= %s AND source = 'replay'
                         AND status IN ('AGENT_DONE', 'CONFIRMED_FRAUD', 'DISMISSED')
                       ORDER BY md5(case_id || %s) LIMIT %s""", (since, seed, n))
        ids = [r[0] for r in cur.fetchall()]
        cur.execute("""UPDATE cases SET status = 'OPEN', opened_at = now() - interval '1 hour'
                       WHERE case_id = ANY(%s)""", (ids,))
    conn.commit()
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["crewai:4", "crewai:8", "crewai:16", "simple:8", "rules:8"])
    ap.add_argument("--cases", type=int, default=96)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--since", help="only cases from here (default: hold-out start)")
    args = ap.parse_args()
    start_file = ROOT / "data" / "phase4_holdout_start.txt"
    since = args.since or (start_file.read_text().strip() if start_file.exists() else "2020-06-21")

    had_service = subprocess.run(["systemctl", "is-active", "--quiet", "fraudguard-agents"]).returncode == 0
    if had_service:
        print("stopping fraudguard-agents service during the experiment")
        subprocess.run(["sudo", "systemctl", "stop", "fraudguard-agents"], check=True)
    conn = connect()
    rows = []
    try:
        for cfg in args.configs:
            engine, workers = cfg.split(":")
            label = f"scale_{engine}_{workers}"
            with conn.cursor() as cur:
                cur.execute("DELETE FROM agent_runs WHERE run_label = %s", (label,))
            conn.commit()
            ids = requeue(conn, args.cases, label, since)
            cmd = [sys.executable, "services/agents.py", "--workers", workers, "--run-label", label, "--settle", "0"]
            cmd += ["--rules-only"] if engine == "rules" else ["--engine", engine]
            print(f"--- {cfg}: {len(ids)} cases, {' '.join(cmd[1:])}", flush=True)
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t0 = time.time()
            done = 0
            while time.time() - t0 < args.timeout:
                time.sleep(3)
                with conn.cursor() as cur:
                    cur.execute("SELECT count(*) FROM agent_runs WHERE run_label = %s AND case_id = ANY(%s)", (label, ids))
                    done = cur.fetchone()[0]
                if done >= len(ids):
                    break
            wall = time.time() - t0
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
            with conn.cursor() as cur:
                cur.execute("""SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY seconds),
                                      percentile_cont(0.95) WITHIN GROUP (ORDER BY seconds),
                                      count(*) FILTER (WHERE mode = 'rules' AND %s <> 'rules')
                               FROM agent_runs WHERE run_label = %s""", (engine, label))
                p50, p95, fallbacks = cur.fetchone()
                cur.execute("UPDATE cases SET status = 'AGENT_DONE' WHERE case_id = ANY(%s) AND status IN ('OPEN','INVESTIGATING')", (ids,))
            conn.commit()
            r = {"config": cfg, "cases": done, "wall_s": round(wall, 1), "cases_per_min": round(done / wall * 60, 1),
                 "case_p50_s": round(p50 or 0, 2), "case_p95_s": round(p95 or 0, 2), "rules_fallbacks": fallbacks}
            rows.append(r)
            print("    " + ", ".join(f"{k}={v}" for k, v in r.items()), flush=True)
    finally:
        if had_service:
            subprocess.run(["sudo", "systemctl", "start", "fraudguard-agents"])
            print("restarted fraudguard-agents service")
    base = next((r for r in rows if r["config"].startswith("crewai")), rows[0])
    L = ["# Agent scaling and configuration impact", "",
         f"Same backlog of {args.cases} hold-out cases per configuration; SGLang (Qwen3-4B, one A100 20 GB slice) "
         "batches concurrent requests.", "",
         "| configuration (engine:workers) | cases | wall time (s) | cases/min | speed-up | per-case p50 (s) | per-case p95 (s) | rules fallbacks |",
         "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['config']} | {r['cases']} | {r['wall_s']} | {r['cases_per_min']} | "
          f"{(r['cases_per_min'] / base['cases_per_min']) if base['cases_per_min'] else 0:.2f}x | {r['case_p50_s']} | {r['case_p95_s']} | {r['rules_fallbacks']} |"
          for r in rows]
    out = ROOT / "reports" / "scaling.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
