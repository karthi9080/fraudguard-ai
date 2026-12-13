"""Stage 1 verification: a ground-truth suite of 16 representative queries with the expected path / tool
calls and the known correct output, run against the live 6-VM deployment.

  part api   (run on VM1; uses the FastAPI service, Kafka and Postgres)   Q01-Q11
  part agent (run on VM5; calls the CrewAI agents directly on known cases) Q12-Q16

  python tools/ground_truth_suite.py --part api
  python tools/ground_truth_suite.py --part agent
Writes reports/ground_truth_<part>.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

API = os.getenv("FRAUDGUARD_API", "http://localhost:8000")
VERDICTS = {"BLOCK", "MONITOR", "ALLOW"}
results: list[dict] = []


def record(qid, query, expected_path, expected, observed, ok, note=""):
    status = {True: "PASS", False: "FAIL", None: "SKIP"}[ok]
    results.append({"id": qid, "query": query, "path": expected_path, "expected": expected,
                    "observed": observed, "result": status, "note": note})
    print(f"{qid} {status:<4} {query}\n      observed: {observed}{('  (' + note + ')') if note else ''}", flush=True)


def get(path, **kw):
    return requests.get(API + path, timeout=30, **kw)


def post(path, body):
    return requests.post(API + path, json=body, timeout=60)


def wait_scored(event_id, timeout=45):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = get(f"/transactions/{event_id}")
        if r.status_code == 200:
            return r.json(), time.time() - t0
        time.sleep(1)
    return None, timeout


def wait_verdict(event_id, timeout=150):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = get(f"/transactions/{event_id}")
        if r.status_code == 200 and r.json().get("agent_verdict"):
            return r.json(), time.time() - t0
        time.sleep(2)
    return None, timeout


def tools_used(case_id):
    c = get(f"/cases/{case_id}").json()
    trace = c.get("agent_trace") or []
    return [t.get("tool") for t in trace if isinstance(t, dict) and t.get("tool")], c


class Heartbeat(threading.Thread):
    """Keeps Flink's live event-time clock moving so single test transactions are emitted promptly."""
    def __init__(self):
        super().__init__(daemon=True)
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                post("/transactions", {"account_id": "hb_watermark", "amount": 3.0, "merchant_name": "HEARTBEAT",
                                       "tag": "heartbeat"})
            except requests.RequestException:
                pass
            time.sleep(1)


def feedback_end_offset():
    from confluent_kafka import Consumer, TopicPartition
    from common.kafka_io import bootstrap
    c = Consumer({"bootstrap.servers": bootstrap(), "group.id": f"gt-{uuid.uuid4().hex[:6]}"})
    md = c.list_topics("fraud.feedback", timeout=10)
    total = 0
    for p in md.topics["fraud.feedback"].partitions:
        lo, hi = c.get_watermark_offsets(TopicPartition("fraud.feedback", p), timeout=10)
        total += hi
    c.close()
    return total


# ------------------------------------------------------------------ part api (VM1)

def part_api():
    run_id = uuid.uuid4().hex[:6]
    h = get("/health").json()
    record("Q01", "GET /health", "FastAPI -> Kafka (VM2), Schema Registry (VM2), Postgres (VM4)",
           "3 brokers, registry and Postgres reachable",
           f"brokers={h['kafka'].get('brokers')}, registry={h['schema_registry'].get('ok')}, postgres={h['postgres'].get('ok')}",
           h.get("ok") and h["kafka"].get("brokers") == 3)

    lst = get("/cases", params={"status": "AGENT_DONE", "limit": 5}).json()
    ok = (0 < len(lst) <= 5 and all(c["agent_verdict"] in VERDICTS for c in lst)
          and all("is_fraud_label" not in c for c in lst))
    record("Q02", "GET /cases?status=AGENT_DONE&limit=5", "FastAPI -> Postgres cases",
           "<=5 investigated cases, each with a BLOCK/MONITOR/ALLOW verdict, no ground-truth label",
           f"{len(lst)} cases, verdicts {sorted({c['agent_verdict'] for c in lst})}", ok)

    cid = lst[0]["case_id"] if lst else None
    tools, c = tools_used(cid) if cid else ([], {})
    ok = bool(c.get("transactions")) and bool(tools) and "is_fraud_label" not in json.dumps(c, default=str)
    record("Q03", f"GET /cases/{{id}} (case {str(cid)[:8]})", "FastAPI -> Postgres cases, case_txns, scored_txn",
           "transactions + agent evidence + tool trace, no label",
           f"{len(c.get('transactions', []))} txns, tools {sorted(set(tools))}", ok)

    r = get("/transactions/does-not-exist")
    record("Q04", "GET /transactions/<unknown id>", "FastAPI -> Postgres", "404 Not Found", f"HTTP {r.status_code}",
           r.status_code == 404)

    r = post("/transactions", {"account_id": "gt_bad", "amount": -5, "merchant_name": "X"})
    record("Q05", "POST /transactions with amount -5", "FastAPI validation (pydantic)",
           "422 rejected before Kafka", f"HTTP {r.status_code}", r.status_code == 422)

    hb = Heartbeat()
    hb.start()
    try:
        # Q06 big-ticket purchase on a brand-new card
        acct = f"gt_big_{run_id}"
        ev = post("/transactions", {"account_id": acct, "amount": 2899.0, "merchant_name": "ELECTRONICS MEGASTORE",
                                    "category": "shopping", "tag": "groundtruth"}).json()["event_id"]
        s, t_score = wait_scored(ev)
        v, t_ver = wait_verdict(ev) if s and s["risk_level"] != "LOW" else (None, 0)
        tools = tools_used(v["case_id"])[0] if v else []
        ok = bool(s) and s["risk_level"] in ("REVIEW", "HIGH") and bool(v) and v["agent_verdict"] in ("BLOCK", "MONITOR") \
            and "get_similar_past_cases" in tools
        record("Q06", "$2,899 electronics purchase on a new card",
               "txn.raw -> Flink features -> XGBoost -> txn.review -> CrewAI tools: get_similar_past_cases, "
               "get_card_profile, get_card_history",
               "scored REVIEW/HIGH; one case; verdict BLOCK or MONITOR",
               (f"scored {s['risk_level']} ({s['fraud_score']:.3f}) in {t_score:.1f}s; " if s else "not scored; ")
               + (f"verdict {v['agent_verdict']} in {t_ver:.1f}s; tools {sorted(set(tools))}" if v else "no verdict"), ok)
        q06_case = v["case_id"] if v else None

        # Q07 card-testing burst: 6 tiny charges on one card within ~12 s
        acct = f"gt_ct_{run_id}"
        evs = []
        for amt in (1.00, 1.00, 1.50, 2.00, 1.00, 1.25):
            evs.append(post("/transactions", {"account_id": acct, "amount": amt, "merchant_name": "ONLINE STORE AUTH CHECK",
                                              "category": "shopping_net", "tag": "groundtruth"}).json()["event_id"])
            time.sleep(2)
        scored = [wait_scored(e)[0] for e in evs]
        flagged = [x for x in scored if x and x["risk_level"] != "LOW"]
        if flagged:
            wait_verdict(flagged[-1]["event_id"])
        final = [get(f"/transactions/{x['event_id']}").json() for x in flagged]
        cases = {x.get("case_id") for x in final if x.get("case_id")}
        verdicts = {x.get("agent_verdict") for x in final if x.get("agent_verdict")}
        ok = len([x for x in scored if x]) == 6 and len(flagged) >= 2 and len(cases) == 1 and verdicts <= {"BLOCK", "MONITOR"} and verdicts
        record("Q07", "card-testing burst: 6 charges of $1-2 on one card in 12 s",
               "txn.raw -> Flink 10-min window (txn_count_10m) -> XGBoost -> agents intake groups by card",
               "all 6 scored; flagged ones grouped into ONE case; verdict BLOCK or MONITOR",
               f"{len([x for x in scored if x])}/6 scored, {len(flagged)} flagged, {len(cases)} case(s), verdicts {sorted(v for v in verdicts if v)}",
               ok)

        # Q08 small everyday purchase
        acct = f"gt_coffee_{run_id}"
        ev = post("/transactions", {"account_id": acct, "amount": 6.40, "merchant_name": "CORNER COFFEE",
                                    "category": "food", "tag": "groundtruth"}).json()["event_id"]
        s, t_score = wait_scored(ev)
        ok = bool(s) and (s["risk_level"] == "LOW" or bool(wait_verdict(ev, 120)[0]))
        record("Q08", "$6.40 coffee purchase", "txn.raw -> Flink -> XGBoost (-> agents only if flagged)",
               "scored within 45 s; if flagged it gets a case and a verdict (never left unhandled)",
               f"scored {s['risk_level']} ({s['fraud_score']:.3f}) in {t_score:.1f}s" if s else "not scored", ok,
               "cold-start cards can be flagged: the training data's no-history cases were all fraud")

        # Q09 Plaid Sandbox scenario through the connector
        r = post("/plaid/scenarios", {"scenario": "big_ticket", "sync_now": True})
        if r.status_code != 200:
            record("Q09", "POST /plaid/scenarios big_ticket ($2,899 via Plaid Sandbox)",
                   "Plaid Sandbox -> connector (VM1) -> txn.raw -> ... -> agents", "flagged and investigated",
                   f"HTTP {r.status_code}: {r.text[:80]}", None, "Plaid Sandbox unavailable; rerun later")
        else:
            sid = r.json()["scenario_id"]
            from common.db import connect
            found = None
            for _ in range(30):                                  # Plaid may need one more sync
                with connect() as conn:
                    row = conn.execute("SELECT event_id, risk_level, fraud_score FROM scored_txn WHERE scenario_id = %s",
                                       (sid,)).fetchone()
                if row:
                    found = row
                    break
                post("/plaid/sync", {})
                time.sleep(4)
            v = wait_verdict(found[0], 150)[0] if found and found[1] != "LOW" else None
            record("Q09", "POST /plaid/scenarios big_ticket ($2,899 via Plaid Sandbox)",
                   "Plaid Sandbox -> connector (VM1) -> txn.raw -> Flink -> XGBoost -> agents",
                   "transaction arrives, flagged, verdict BLOCK or MONITOR",
                   (f"scored {found[1]} ({found[2]:.3f}); verdict {v['agent_verdict'] if v else 'none'}" if found
                    else "did not arrive within 2 min"),
                   bool(found) and found[1] != "LOW" and bool(v) and v["agent_verdict"] in ("BLOCK", "MONITOR"))
    finally:
        hb.stop.set()

    # Q10 analyst decision -> Postgres + Kafka fraud.feedback
    if q06_case:
        before = feedback_end_offset()
        r = post(f"/cases/{q06_case}/decision", {"label": "FRAUD", "note": "ground-truth suite"})
        time.sleep(2)
        after = feedback_end_offset()
        status = get(f"/cases/{q06_case}").json().get("status")
        record("Q10", "POST /cases/{Q06 case}/decision FRAUD", "FastAPI -> Postgres cases + Kafka fraud.feedback",
               "status CONFIRMED_FRAUD; one new fraud.feedback message", f"HTTP {r.status_code}, status {status}, "
               f"fraud.feedback +{after - before}", r.status_code == 200 and status == "CONFIRMED_FRAUD" and after - before == 1)
    else:
        record("Q10", "POST /cases/{id}/decision FRAUD", "FastAPI -> Postgres + Kafka", "CONFIRMED_FRAUD + feedback",
               "no case from Q06", None)

    # Q11 overload -> 503 Server Busy, server survives
    limit = get("/stats").json()["max_inflight"]
    n = limit * 4
    with ThreadPoolExecutor(max_workers=n) as ex:
        codes = list(ex.map(lambda _: requests.get(API + "/summary", timeout=60).status_code, range(n)))
    healthy = get("/health").json().get("ok")
    record("Q11", f"{n} simultaneous GET /summary (4x the admission limit)", "FastAPI admission control",
           "some 503 Server Busy, no other errors, healthy afterwards",
           f"200: {codes.count(200)}, 503: {codes.count(503)}, other: {n - codes.count(200) - codes.count(503)}, healthy: {healthy}",
           codes.count(503) > 0 and codes.count(200) + codes.count(503) == n and healthy)


# ------------------------------------------------------------------ part agent (VM5)

def part_agent():
    from psycopg.rows import dict_row
    from common.db import connect
    from services.agents import Tools
    from services.crew import investigate_crewai
    start = (ROOT / "data" / "phase4_holdout_start.txt")
    since = start.read_text().strip() if start.exists() else "2020-06-21"
    conn = connect()
    conn.row_factory = dict_row
    picked = []
    with conn.cursor() as cur:                     # known cases: 3 confirmed fraud, 2 legitimate (model false alarms)
        for label, n in ((1, 3), (0, 2)):
            cur.execute("""SELECT c.*, max(s.is_fraud_label) AS truth FROM cases c
                           JOIN case_txns ct USING (case_id) JOIN scored_txn s USING (event_id)
                           WHERE c.first_event_time >= %s AND c.source = 'replay'
                           GROUP BY c.case_id HAVING max(s.is_fraud_label) = %s
                           ORDER BY md5(c.case_id) LIMIT %s""", (since, label, n))
            picked += cur.fetchall()
    for i, case in enumerate(picked, start=12):
        truth = case.pop("truth")
        t0 = time.time()
        try:
            v, trace = investigate_crewai(Tools(conn, case), case)
        except Exception as e:  # noqa: BLE001
            record(f"Q{i:02d}", f"investigate case {case['case_id'][:8]} ({'fraud' if truth else 'legitimate'})",
                   "CrewAI", "valid verdict", f"error {e!r}"[:120], False)
            continue
        tools = [t.get("tool") for t in trace if t.get("tool")]
        leaked = "is_fraud_label" in json.dumps(trace, default=str)
        expected = {"BLOCK", "MONITOR"} if truth else {"MONITOR", "ALLOW"}
        tools_ok = {"get_similar_past_cases", "get_card_profile"} <= set(tools)
        record(f"Q{i:02d}",
               f"investigate case {case['case_id'][:8]}: {case['n_txns']} txn(s), score {case['max_score']:.3f} "
               f"(truth: {'fraud' if truth else 'legitimate'})",
               "Investigator: get_similar_past_cases, get_card_profile (+ history, merchant) -> Decision agent",
               f"tools incl. similar cases + profile; JSON verdict in {sorted(expected)}; no label in trace",
               f"verdict {v['verdict']} ({v['confidence']:.2f}) in {time.time() - t0:.1f}s; tools {sorted(set(tools))}",
               tools_ok and not leaked and v["verdict"] in expected,
               "" if v["verdict"] in expected else "AI judgment differs from ground truth")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["api", "agent"], required=True)
    args = ap.parse_args()
    part_api() if args.part == "api" else part_agent()
    passed = sum(r["result"] == "PASS" for r in results)
    ran = sum(r["result"] != "SKIP" for r in results)
    L = [f"# Ground-truth suite, part {args.part}: {passed}/{ran} passed", "",
         "| ID | Query | Expected path / tool calls | Expected output | Observed | Result |", "|---|---|---|---|---|---|"]
    L += [f"| {r['id']} | {r['query']} | {r['path']} | {r['expected']} | {r['observed']}"
          f"{(' (' + r['note'] + ')') if r['note'] else ''} | {r['result']} |" for r in results]
    out = ROOT / "reports" / f"ground_truth_{args.part}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print(f"\n{passed}/{ran} passed. Saved {out}")


if __name__ == "__main__":
    main()
