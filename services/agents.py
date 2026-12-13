"""Phase 4: fraud-investigation agents.

    txn.review ──► Intake agent (rules) ──► cases table ──► Investigator agent (Qwen3-8B + tools)
                                                              └► Decision (structured JSON verdict)
                                                                   └► case.events, notifications

Intake (no LLM)
  Every REVIEW/HIGH transaction joins the card's OPEN case if one exists within --group-minutes of
  event time, otherwise it opens a new case. A card-testing burst becomes ONE investigation.
  A case waits --settle seconds (wall clock) for more transactions before it is investigated.

Engines (--engine):
  crewai (default) - CrewAI crew per case: Investigator agent (tools) -> Decision agent (Verdict model),
                     see services/crew.py
  simple           - the same tools and verdict with a hand-written tool loop (faster; baseline to compare)

Investigator (LLM, OpenAI-compatible API served by SGLang)
  Gets the case summary (score, risk level, top SHAP reasons) and can call tools that query
  Postgres: the card's recent history, the card's normal profile, the merchant's activity, and the
  transactions in this case. Ground-truth labels are NEVER visible to the agent.
  Ends with a JSON verdict: BLOCK / MONITOR / ALLOW, confidence, summary, evidence.

Fallback (no LLM reachable): a rules verdict from the score, so the pipeline never stalls.
The case records which mode produced it (agent_mode = llm / rules).

  python services/agents.py                          # LLM settings from .env (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY)
  python services/agents.py --workers 4 --settle 5
  python services/agents.py --min-event-time 2020-06-21   # Phase 4 run: ignore warm-up cases
  python services/agents.py --rules-only             # no LLM (baseline for comparison)
  python services/agents.py --engine simple          # no CrewAI (compare speed/quality in eval_agents.py)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

VERDICTS = ["BLOCK", "MONITOR", "ALLOW"]
MAX_TOOL_ROUNDS = 6
MEMORY_LAG_DAYS = float(os.getenv("MEMORY_LAG_DAYS", "3"))   # outcomes (chargebacks) arrive this late

SYSTEM_PROMPT = """You are a fraud investigator at a card issuer. A machine-learning model flagged a case.
Decide what happens to the card and explain it so an analyst can check it in under a minute.

Evidence, in order of weight:
1. get_similar_past_cases: how past flagged transactions with the SAME PATTERN actually turned out
   (confirmed fraud vs legitimate). This is the strongest evidence you have: use it as your starting point.
2. The model's reliability for this risk level (given in the case brief).
3. The card's own normal behaviour (get_card_profile, get_card_history): is the flagged activity unusual
   FOR THIS CARD? Check amount vs the card's median/95th percentile, the hour vs the card's usual hours and
   night share, the time since the previous transaction, and small "test" purchases.
4. The merchant (get_merchant_activity): many flagged cards at one merchant suggests a compromised merchant.

Decision rules:
   BLOCK   - similar past cases are mostly fraud (>= 60%), OR the activity is clearly abnormal for this card
             on at least two of: amount, hour, burst/velocity, merchant.
   ALLOW   - ONLY if similar past cases are mostly legitimate (<= 25%) AND at least two facts show the
             activity matches this card's normal pattern. Otherwise do not ALLOW.
   MONITOR - everything in between.
Confidence must reflect the evidence: e.g. the similar-cases fraud share for BLOCK, 1 minus it for ALLOW,
lower when evidence conflicts. Do not use the same confidence for every case.
Use only facts returned by the tools or in the brief; quote numbers. A card with little history is weak
evidence on its own. Keep the summary under 80 words."""

TOOLS = [
    {"type": "function", "function": {
        "name": "get_similar_past_cases",
        "description": "Vector search over past flagged transactions with known outcomes (confirmed fraud or "
                       "legitimate) that look most like this case. Returns how many were fraud, and examples.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "get_case_transactions",
        "description": "All flagged transactions in this case: time, hour, amount, merchant, category, seconds since "
                       "the card's previous transaction, model score and the model's top reasons.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "get_card_profile",
        "description": "The card's normal behaviour over the 30 days before the case: number of transactions, "
                       "median / 95th percentile / largest amount, usual categories and hours, night share, "
                       "share of small (<$20) purchases, typical hours between transactions.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "get_card_history",
        "description": "The card's most recent transactions before and during the case (newest first).",
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer", "description": "how many transactions, 5-30", "default": 15}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "get_merchant_activity",
        "description": "How many different cards used this merchant in the 7 days before the case and how many "
                       "of those transactions the model flagged.",
        "parameters": {"type": "object", "properties": {
            "merchant_name": {"type": "string"}}, "required": ["merchant_name"]}}},
]

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": VERDICTS},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "summary": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
    },
    "required": ["verdict", "confidence", "summary", "evidence"],
}


def _json(x) -> str:
    return json.dumps(x, default=str, allow_nan=False)


def parse_verdict(text: str) -> dict:
    """Model reply -> validated verdict dict. Tolerates ```json fences / text around the object
    (SGLang 0.4.6 does not always enforce response_format), but still validates every field."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in reply: {t[:120]!r}")
    v = json.loads(t[start:end + 1])
    verdict = str(v.get("verdict", "")).strip().upper()
    if verdict not in VERDICTS:
        raise ValueError(f"bad verdict {v.get('verdict')!r}")
    ev = v.get("evidence") or []
    return {"verdict": verdict,
            "confidence": float(min(max(float(v.get("confidence", 0.5)), 0.0), 1.0)),
            "summary": str(v.get("summary", "")).strip()[:600],
            "evidence": [str(e) for e in (ev if isinstance(ev, list) else [ev])][:5]}


# ------------------------------------------------------------------ tools (Postgres, no labels)

class Tools:
    def __init__(self, conn, case: dict):
        self.conn, self.case = conn, case

    def _q(self, sql, args):
        with self.conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchall()

    def get_case_transactions(self):
        rows = self._q("""SELECT s.event_time, s.amount, s.merchant_name, s.category, s.fraud_score, s.risk_level,
                                 s.is_anomaly, s.top_reasons,
                                 extract(hour FROM s.event_time AT TIME ZONE 'UTC')::int AS hour,
                                 extract(epoch FROM s.event_time - (
                                     SELECT max(p.event_time) FROM scored_txn p
                                     WHERE p.account_id = s.account_id AND p.event_time < s.event_time)) AS gap
                          FROM case_txns c JOIN scored_txn s USING (event_id)
                          WHERE c.case_id = %s ORDER BY s.event_time""", (self.case["case_id"],))
        return [{"time": r["event_time"], "hour_utc": r["hour"], "amount": round(r["amount"], 2),
                 "merchant": r["merchant_name"], "category": r["category"],
                 "seconds_since_previous_card_txn": None if r["gap"] is None else int(r["gap"]),
                 "score": round(r["fraud_score"], 3), "risk": r["risk_level"], "anomaly": r["is_anomaly"],
                 "model_reasons": [f"{x['feature']}={'n/a' if x['value'] is None else round(x['value'], 2)}"
                                   for x in (r["top_reasons"] or [])]}
                for r in rows]

    def get_card_profile(self):
        start = self.case["first_event_time"]
        r = self._q("""SELECT count(*) n, avg(amount) avg_amt, percentile_cont(0.5) WITHIN GROUP (ORDER BY amount) med,
                              percentile_cont(0.95) WITHIN GROUP (ORDER BY amount) p95, max(amount) max_amt,
                              min(event_time) first_seen
                       FROM scored_txn WHERE account_id = %s AND event_time >= %s - interval '30 days'
                         AND event_time < %s""", (self.case["account_id"], start, start))[0]
        if not r["n"]:
            return {"transactions_last_30d": 0, "note": "no history before this case (new card or warm-up gap)"}
        cats = self._q("""SELECT category, count(*) n FROM scored_txn WHERE account_id = %s
                            AND event_time >= %s - interval '30 days' AND event_time < %s
                          GROUP BY category ORDER BY n DESC LIMIT 4""", (self.case["account_id"], start, start))
        hours = self._q("""SELECT extract(hour FROM event_time AT TIME ZONE 'UTC')::int h, count(*) n FROM scored_txn
                           WHERE account_id = %s AND event_time >= %s - interval '30 days' AND event_time < %s
                           GROUP BY h ORDER BY n DESC LIMIT 4""", (self.case["account_id"], start, start))
        night = self._q("""SELECT count(*) n FROM scored_txn WHERE account_id = %s
                             AND event_time >= %s - interval '30 days' AND event_time < %s
                             AND (extract(hour FROM event_time AT TIME ZONE 'UTC') >= 22
                                  OR extract(hour FROM event_time AT TIME ZONE 'UTC') < 4)""",
                        (self.case["account_id"], start, start))[0]["n"]
        extra = self._q("""SELECT avg((amount < 20)::int) small_share,
                                  percentile_cont(0.5) WITHIN GROUP (ORDER BY gap) med_gap
                           FROM (SELECT amount, extract(epoch FROM event_time - lag(event_time) OVER (ORDER BY event_time)) gap
                                 FROM scored_txn WHERE account_id = %s AND event_time >= %s - interval '30 days'
                                   AND event_time < %s) t""", (self.case["account_id"], start, start))[0]
        return {"transactions_last_30d": r["n"], "typical_amount_median": round(r["med"], 2),
                "average_amount": round(r["avg_amt"], 2), "amount_95th_percentile": round(r["p95"], 2),
                "largest_amount": round(r["max_amt"], 2), "history_starts": r["first_seen"],
                "usual_categories": {c["category"]: c["n"] for c in cats},
                "busiest_hours_utc": [h["h"] for h in hours],
                "share_of_transactions_22h_to_4h": round(night / r["n"], 3),
                "share_of_small_purchases_under_20": round(float(extra["small_share"] or 0), 3),
                "typical_hours_between_transactions": (None if extra["med_gap"] is None
                                                       else round(extra["med_gap"] / 3600, 1))}

    def get_card_history(self, limit: int = 15):
        limit = max(5, min(int(limit or 15), 30))
        rows = self._q("""SELECT event_time, amount, merchant_name, category, fraud_score FROM scored_txn
                          WHERE account_id = %s AND event_time <= %s ORDER BY event_time DESC LIMIT %s""",
                       (self.case["account_id"], self.case["last_event_time"], limit))
        return [{"time": r["event_time"], "amount": round(r["amount"], 2), "merchant": r["merchant_name"],
                 "category": r["category"], "score": round(r["fraud_score"], 3)} for r in rows]

    def get_merchant_activity(self, merchant_name: str = ""):
        end = self.case["last_event_time"]
        r = self._q("""SELECT count(*) n, count(DISTINCT account_id) cards,
                              count(*) FILTER (WHERE risk_level <> 'LOW') flagged,
                              count(DISTINCT account_id) FILTER (WHERE risk_level <> 'LOW') flagged_cards
                       FROM scored_txn WHERE merchant_name = %s
                         AND event_time >= %s - interval '7 days' AND event_time <= %s""",
                    (merchant_name, end, end))[0]
        return {"merchant": merchant_name, "transactions_7d": r["n"], "distinct_cards_7d": r["cards"],
                "flagged_transactions_7d": r["flagged"], "flagged_cards_7d": r["flagged_cards"]}

    # ---- RAG: case memory (pgvector) -------------------------------------------------------------
    def _cutoff(self):
        return self.case["first_event_time"] - timedelta(days=MEMORY_LAG_DAYS)

    def model_reliability(self):
        """Share of past flagged transactions (older than the outcome lag) that were fraud, per risk level."""
        try:
            rows = self._q("""SELECT risk_level, count(*) n, avg((outcome = 'FRAUD')::int) fraud_share
                              FROM case_memory WHERE event_time <= %s GROUP BY risk_level""", (self._cutoff(),))
        except Exception:
            self.conn.rollback()
            return None
        return {r["risk_level"]: {"past_flagged": r["n"], "fraud_share": round(float(r["fraud_share"]), 3)}
                for r in rows} or None

    def get_similar_past_cases(self, k: int = 10):
        from common.case_memory import embed_features, to_pg
        top = self._q("""SELECT s.features FROM case_txns c JOIN scored_txn s USING (event_id)
                         WHERE c.case_id = %s ORDER BY s.fraud_score DESC LIMIT 1""", (self.case["case_id"],))
        if not top or not top[0]["features"]:
            return {"error": "no features for this case"}
        try:
            vec = to_pg(embed_features(top[0]["features"]))
            with self.conn.cursor() as cur:
                try:
                    cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")   # keep k results despite the time filter
                except Exception:
                    pass
                cur.execute("""SELECT amount, category, hour_of_day, risk_level, outcome, outcome_source,
                                      1 - (embedding <=> %s::vector) AS similarity
                               FROM case_memory WHERE event_time <= %s
                               ORDER BY embedding <=> %s::vector LIMIT %s""", (vec, self._cutoff(), vec, k))
                rows = cur.fetchall()
        except Exception as e:                       # memory not built yet: the agent continues without it
            self.conn.rollback()
            return {"error": f"case memory unavailable ({type(e).__name__}); run tools/build_case_memory.py"}
        if not rows:
            return {"similar_cases_found": 0, "note": "no past cases with known outcomes yet"}
        fraud = sum(r["outcome"] == "FRAUD" for r in rows)
        return {"similar_cases_found": len(rows), "confirmed_fraud": fraud, "confirmed_legit": len(rows) - fraud,
                "fraud_share": round(fraud / len(rows), 2),
                "outcomes_known_up_to": self._cutoff(),
                "examples": [{"amount": round(r["amount"], 2), "category": r["category"], "hour_utc": r["hour_of_day"],
                              "risk": r["risk_level"], "outcome": r["outcome"],
                              "similarity": round(float(r["similarity"]), 3)} for r in rows[:5]]}

    def call(self, name: str, args: dict):
        fn = getattr(self, name, None)
        if name not in {t["function"]["name"] for t in TOOLS} or fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**(args or {}))
        except TypeError:
            return fn()


# ------------------------------------------------------------------ LLM client

class LLM:
    def __init__(self):
        self.base = os.getenv("LLM_BASE_URL", "http://localhost:30000/v1").rstrip("/")
        self.model = os.getenv("LLM_MODEL", "qwen3-4b")
        key = os.getenv("LLM_API_KEY", "")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    def ok(self) -> bool:
        try:
            return requests.get(f"{self.base}/models", headers=self.headers, timeout=5).ok
        except requests.RequestException:
            return False

    def chat(self, messages, tools=None, schema=None, max_tokens=700):
        body = {"model": self.model, "messages": messages, "temperature": 0.2, "max_tokens": max_tokens,
                # Qwen3: skip the long hidden "thinking" step -> 5-10x faster, fine for this task
                "chat_template_kwargs": {"enable_thinking": False}}
        if tools:
            body["tools"], body["tool_choice"] = tools, "auto"
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "verdict", "schema": schema}}
        r = requests.post(f"{self.base}/chat/completions", json=body, headers=self.headers, timeout=120)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]


def case_brief(case: dict, first_txns: list[dict], reliability: dict | None = None) -> str:
    rel = ""
    if reliability:
        rel = ("Model reliability (past flagged transactions with known outcomes): " +
               "; ".join(f"{k}: {v['fraud_share']:.0%} were fraud (n={v['past_flagged']:,})"
                         for k, v in sorted(reliability.items())) + ".\n")
    return (f"Case {case['case_id']} on card {case['account_id']} (source {case['source']}).\n"
            f"{case['n_txns']} flagged transaction(s) between {case['first_event_time']} and {case['last_event_time']}; "
            f"highest model score {case['max_score']:.3f} ({case['risk_level']}).\n" + rel +
            f"Flagged transactions: {_json(first_txns[:5])}")


def investigate_llm(llm: LLM, tools: Tools, case: dict):
    txns = tools.get_case_transactions()
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": case_brief(case, txns, tools.model_reliability()) +
                 "\nStart with get_similar_past_cases, check the card's profile, then say you are ready to decide."}]
    trace = [{"step": "brief", "content": messages[1]["content"]}]
    for _ in range(MAX_TOOL_ROUNDS):
        msg = llm.chat(messages, tools=TOOLS)
        calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls} if calls
                        else {"role": "assistant", "content": msg.get("content") or ""})
        if not calls:
            trace.append({"step": "reasoning", "content": msg.get("content")})
            break
        for tc in calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            result = tools.call(name, args)
            trace.append({"step": "tool", "tool": name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc.get("id", name), "content": _json(result)})
    messages.append({"role": "user", "content": "Give your final decision as JSON with verdict "
                     "(BLOCK, MONITOR or ALLOW), confidence (0-1), summary (under 80 words) and evidence "
                     "(up to 5 short facts with numbers)."})
    final = llm.chat(messages, schema=VERDICT_SCHEMA, max_tokens=500)
    v = parse_verdict(final["content"])
    trace.append({"step": "verdict", "content": v})
    return v, trace


def investigate_rules(tools: Tools, case: dict):
    txns = tools.get_case_transactions()
    prof = tools.get_card_profile()
    s = case["max_score"]
    verdict = "BLOCK" if case["risk_level"] == "HIGH" else "MONITOR"
    reasons = sorted({r for t in txns for r in t["model_reasons"]})[:5]
    ev = [f"model score {s:.3f} ({case['risk_level']})", f"{case['n_txns']} flagged transaction(s)"]
    if prof.get("transactions_last_30d"):
        ev.append(f"card median amount {prof['typical_amount_median']} vs flagged max "
                  f"{max(t['amount'] for t in txns)}")
    v = {"verdict": verdict, "confidence": round(s, 3),
         "summary": f"Rules fallback: score {s:.3f} -> {verdict}. Model reasons: {', '.join(reasons)}.",
         "evidence": ev + reasons[:2]}
    return v, [{"step": "rules", "profile": prof, "transactions": txns, "verdict": v}]


# ------------------------------------------------------------------ intake (txn.review -> cases)

def intake(conn, v: dict, group_minutes: int) -> str:
    et = v["event_time"]
    with conn.cursor() as cur:
        cur.execute("SELECT case_id FROM case_txns WHERE event_id = %s", (v["event_id"],))
        seen = cur.fetchone()
        if seen:                                   # Kafka redelivery: already in a case
            return seen["case_id"]
        cur.execute("""SELECT case_id FROM cases WHERE account_id = %s AND status = 'OPEN'
                         AND last_event_time >= %s - make_interval(mins => %s)
                       ORDER BY last_event_time DESC LIMIT 1 FOR UPDATE""",
                    (v["account_id"], et, group_minutes))
        row = cur.fetchone()
        if row:
            cid = row["case_id"]
            cur.execute("INSERT INTO case_txns VALUES (%s, %s) ON CONFLICT DO NOTHING", (cid, v["event_id"]))
            if cur.rowcount:
                cur.execute("""UPDATE cases SET n_txns = n_txns + 1, last_event_time = greatest(last_event_time, %s),
                                   max_score = greatest(max_score, %s),
                                   risk_level = CASE WHEN %s = 'HIGH' THEN 'HIGH' ELSE risk_level END,
                                   opened_at = now()      -- restart the settle timer
                               WHERE case_id = %s""", (et, v["fraud_score"], v["risk_level"], cid))
        else:
            cid = v["event_id"]
            cur.execute("""INSERT INTO cases (case_id, account_id, source, first_event_time, last_event_time,
                                              max_score, risk_level)
                           VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                        (cid, v["account_id"], v["source"], et, et, v["fraud_score"], v["risk_level"]))
            cur.execute("INSERT INTO case_txns VALUES (%s, %s) ON CONFLICT DO NOTHING", (cid, v["event_id"]))
    return cid


def wait_for_scored(conn, event_id: str, timeout: float = 30.0) -> bool:
    """The case tools read scored_txn; make sure scored_sink has stored this row first."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM scored_txn WHERE event_id = %s", (event_id,))
            if cur.fetchone():
                return True
        time.sleep(0.5)
    return False


# ------------------------------------------------------------------ main

def main() -> None:
    from confluent_kafka import Consumer, KafkaException
    from dotenv import load_dotenv
    from psycopg.rows import dict_row

    from common.db import connect
    from common.kafka_io import bootstrap, make_decoder, make_producer

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4, help="parallel investigations (LLM requests)")
    ap.add_argument("--settle", type=float, default=5.0, help="seconds a case waits for more txns before investigation")
    ap.add_argument("--group-minutes", type=int, default=60)
    ap.add_argument("--min-event-time", help="ignore review txns earlier than this (warm-up), e.g. 2020-06-21")
    ap.add_argument("--rules-only", action="store_true")
    ap.add_argument("--engine", choices=["crewai", "simple"], default="crewai")
    ap.add_argument("--run-label", default="v2", help="saved with every verdict in agent_runs (compare runs later)")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    min_et = (datetime.fromisoformat(args.min_event_time).replace(tzinfo=timezone.utc)
              if args.min_event_time else None)

    llm = LLM()
    use_llm = not args.rules_only and llm.ok()
    print(f"LLM {llm.base} model={llm.model}: {'reachable' if use_llm else 'NOT used (rules fallback)'} | "
          f"engine {args.engine if use_llm else 'rules'}")
    crew_llm = None
    if not args.rules_only and args.engine == "crewai":
        from services.crew import investigate_crewai, make_llm
        crew_llm = make_llm()
    producer = make_producer()
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    stats = {"intake": 0, "skipped_warmup": 0, "done": 0, "crewai": 0, "llm": 0, "rules": 0, "errors": 0}
    lock = threading.Lock()

    # ---- intake thread
    def intake_loop():
        conn = connect()
        conn.row_factory = dict_row
        decode = make_decoder()
        c = Consumer({"bootstrap.servers": bootstrap(), "group.id": "fraudguard-agents-intake",
                      "enable.auto.commit": False, "auto.offset.reset": "earliest"})
        c.subscribe(["txn.review"])
        try:
            while not stop.is_set():
                msgs = c.consume(200, timeout=1.0)
                if not msgs:
                    continue
                for m in msgs:
                    if m.error():
                        raise KafkaException(m.error())
                    v = decode("txn.review", m.value())
                    if min_et and v["event_time"] < min_et:
                        with lock:
                            stats["skipped_warmup"] += 1
                        continue
                    wait_for_scored(conn, v["event_id"])
                    intake(conn, v, args.group_minutes)
                    with lock:
                        stats["intake"] += 1
                conn.commit()
                c.commit(asynchronous=False)
        finally:
            c.close()
            conn.close()

    # ---- investigation workers
    def worker(wid: int):
        conn = connect()
        conn.row_factory = dict_row
        nonlocal use_llm
        last_probe = 0.0
        while not stop.is_set():
            if not use_llm and not args.rules_only and time.time() - last_probe > 60:
                last_probe = time.time()
                use_llm = llm.ok()                  # LLM back? resume LLM investigations
            with conn.cursor() as cur:
                cur.execute("""UPDATE cases SET status = 'INVESTIGATING'
                               WHERE case_id = (SELECT case_id FROM cases WHERE status = 'OPEN'
                                                  AND opened_at < now() - make_interval(secs => %s)
                                                ORDER BY risk_level = 'HIGH' DESC, max_score DESC
                                                LIMIT 1 FOR UPDATE SKIP LOCKED)
                               RETURNING *""", (args.settle,))
                case = cur.fetchone()
            conn.commit()
            if not case:
                time.sleep(0.5)
                continue
            tools = Tools(conn, case)
            t0 = time.time()
            mode = "rules"
            try:
                if use_llm:
                    try:
                        if crew_llm is not None:
                            verdict, trace = investigate_crewai(tools, case, crew_llm)
                            mode = "crewai"
                        else:
                            verdict, trace = investigate_llm(llm, tools, case)
                            mode = "llm"
                    except Exception as e:                  # any LLM/crew failure -> rules, never stall
                        print(f"[w{wid}] LLM failed on {case['case_id']}: {e!r} -> rules")
                        verdict, trace = investigate_rules(tools, case)
                        trace.insert(0, {"step": "llm_error", "error": repr(e)})
                        use_llm = llm.ok()            # LLM down -> rules until it answers again
                else:
                    verdict, trace = investigate_rules(tools, case)
                secs = time.time() - t0
                with conn.cursor() as cur:
                    cur.execute("""UPDATE cases SET status = 'AGENT_DONE', agent_verdict = %s, agent_confidence = %s,
                                       agent_summary = %s, agent_evidence = %s, agent_trace = %s, agent_mode = %s,
                                       agent_model = %s, agent_seconds = %s, agent_done_at = now()
                                   WHERE case_id = %s""",
                                (verdict["verdict"], verdict["confidence"], verdict["summary"],
                                 _json(verdict.get("evidence", [])), _json(trace), mode,
                                 llm.model if mode != "rules" else "rules", secs, case["case_id"]))
                mem_share = next((t["result"].get("fraud_share") for t in trace
                                  if t.get("tool") == "get_similar_past_cases" and isinstance(t.get("result"), dict)),
                                 None)
                try:
                    with conn.cursor() as cur:
                        cur.execute("SAVEPOINT runs")
                        cur.execute("""INSERT INTO agent_runs (case_id, run_label, verdict, confidence, mode, model,
                                                               summary, evidence, seconds, memory_fraud_share)
                                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                                       ON CONFLICT (case_id, run_label) DO UPDATE SET verdict = EXCLUDED.verdict,
                                         confidence = EXCLUDED.confidence, mode = EXCLUDED.mode, summary = EXCLUDED.summary,
                                         evidence = EXCLUDED.evidence, seconds = EXCLUDED.seconds,
                                         memory_fraud_share = EXCLUDED.memory_fraud_share, done_at = now()""",
                                    (case["case_id"], args.run_label, verdict["verdict"], verdict["confidence"], mode,
                                     llm.model if mode != "rules" else "rules", verdict["summary"],
                                     _json(verdict.get("evidence", [])), secs, mem_share))
                except Exception:                    # agent_runs table not created yet (phase4b.sql): skip
                    with conn.cursor() as cur:
                        cur.execute("ROLLBACK TO SAVEPOINT runs")
                conn.commit()
                event = {"type": "agent_verdict", "case_id": case["case_id"], "account_id": case["account_id"],
                         "verdict": verdict["verdict"], "confidence": verdict["confidence"],
                         "summary": verdict["summary"], "mode": mode, "n_txns": case["n_txns"],
                         "max_score": case["max_score"], "at": datetime.now(timezone.utc).isoformat()}
                producer.produce("case.events", key=case["account_id"].encode(), value=_json(event).encode())
                if verdict["verdict"] == "BLOCK":
                    producer.produce("notifications", key=case["account_id"].encode(), value=_json(
                        {"type": "card_freeze_recommended", **event}).encode())
                producer.poll(0)
                with lock:
                    stats["done"] += 1
                    stats[mode] += 1
                print(f"[w{wid}] {case['case_id'][:12]} {case['account_id'][:14]} n={case['n_txns']:<3} "
                      f"score={case['max_score']:.3f} -> {verdict['verdict']:<7} ({verdict['confidence']:.2f}, "
                      f"{mode}, {secs:.1f}s) {verdict['summary'][:90]}")
            except Exception as e:                      # never lose a case: put it back
                conn.rollback()
                with conn.cursor() as cur:
                    cur.execute("UPDATE cases SET status = 'OPEN' WHERE case_id = %s", (case["case_id"],))
                conn.commit()
                with lock:
                    stats["errors"] += 1
                print(f"[w{wid}] error on {case['case_id']}: {e!r} (case re-queued)")
                time.sleep(2)
        conn.close()

    # cases left INVESTIGATING by a crash go back to the queue
    with connect() as conn:
        conn.execute("UPDATE cases SET status = 'OPEN' WHERE status = 'INVESTIGATING'")
    threads = [threading.Thread(target=intake_loop, daemon=True)]
    threads += [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(args.workers)]
    for t in threads:
        t.start()
    last = time.time()
    while not stop.is_set():
        time.sleep(1)
        if time.time() - last >= 15:
            with lock:
                print(f"--- {datetime.now(timezone.utc):%H:%M:%S} {stats}")
            last = time.time()
        if not threads[0].is_alive():
            print("intake thread died; stopping")
            stop.set()
    producer.flush(10)
    time.sleep(1)
    print(f"stopped: {stats}")


if __name__ == "__main__":
    main()
