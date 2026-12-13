"""FraudGuard API (VM1): the Plaid connector and the analyst actions as a REST service.

  uvicorn api.main:app --host 127.0.0.1 --port 8000
  interactive docs: http://localhost:8000/docs   (from your laptop: ssh -L 8000:localhost:8000 exouser@<VM1>)

Endpoints
  GET  /health                     Kafka, Schema Registry, Postgres reachable?
  GET  /summary                    pipeline + case counts
  GET  /cases                      case queue (filters: status, verdict, risk, limit)
  GET  /cases/{case_id}            one case: transactions, agent verdict, evidence, trace
  POST /cases/{case_id}/decision   analyst decision FRAUD / LEGIT  -> Postgres + Kafka fraud.feedback
  POST /plaid/scenarios            inject a labelled scenario in the Plaid Sandbox (card_testing, big_ticket, normal)
  POST /plaid/sync                 pull new Plaid transactions into Kafka now
  POST /transactions               publish one transaction to txn.raw (manual test / demo)

Ground-truth labels are never returned by the case endpoints (same rule as the console and the agents).
"""
from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from common.db import connect  # noqa: E402

app = FastAPI(title="FraudGuard API", version="1.1",
              description="Real-time card-fraud pipeline: Plaid connector, case queue and analyst decisions.")

# ---- admission control: at most MAX_INFLIGHT requests are served at once; the rest get a clean
# 503 "Server Busy" (with Retry-After) instead of queueing until the server falls over.
from starlette.requests import Request  # noqa: E402
from starlette.responses import JSONResponse  # noqa: E402
import threading  # noqa: E402

MAX_INFLIGHT = int(os.getenv("API_MAX_INFLIGHT", "64"))
_inflight = 0
_lock = threading.Lock()
_stats = {"served": 0, "rejected_503": 0, "peak_inflight": 0}
UNLIMITED = ("/health", "/docs", "/openapi.json", "/stats")


@app.middleware("http")
async def admission_control(request: Request, call_next):
    global _inflight
    if request.url.path.startswith(UNLIMITED):
        return await call_next(request)
    with _lock:
        if _inflight >= MAX_INFLIGHT:
            _stats["rejected_503"] += 1
            return JSONResponse({"detail": "Server Busy", "max_inflight": MAX_INFLIGHT},
                                status_code=503, headers={"Retry-After": "1"})
        _inflight += 1
        _stats["peak_inflight"] = max(_stats["peak_inflight"], _inflight)
    try:
        return await call_next(request)
    finally:
        with _lock:
            _inflight -= 1
            _stats["served"] += 1


@app.get("/stats")
def stats():
    """Admission-control counters (for the load test)."""
    return {"max_inflight": MAX_INFLIGHT, "inflight": _inflight, **_stats}

_producer = None


def producer():
    global _producer
    if _producer is None:
        from common.kafka_io import make_producer
        _producer = make_producer()
    return _producer


def rows(sql: str, args=()) -> list[dict]:
    from psycopg.rows import dict_row
    with connect() as conn:
        conn.row_factory = dict_row
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchall() if cur.description else []


# ------------------------------------------------------------------ health / summary

@app.get("/health")
def health():
    out = {}
    try:
        from confluent_kafka.admin import AdminClient
        from common.kafka_io import bootstrap
        md = AdminClient({"bootstrap.servers": bootstrap()}).list_topics(timeout=5)
        out["kafka"] = {"ok": True, "brokers": len(md.brokers), "topics": len(md.topics)}
    except Exception as e:  # noqa: BLE001
        out["kafka"] = {"ok": False, "error": str(e)[:200]}
    try:
        url = os.getenv("SCHEMA_REGISTRY_URL", "http://localhost:8081")
        r = requests.get(f"{url}/subjects", timeout=5)
        out["schema_registry"] = {"ok": r.ok, "subjects": len(r.json()) if r.ok else None}
    except Exception as e:  # noqa: BLE001
        out["schema_registry"] = {"ok": False, "error": str(e)[:200]}
    try:
        n = rows("SELECT count(*) AS n FROM cases")[0]["n"]
        out["postgres"] = {"ok": True, "cases": n}
    except Exception as e:  # noqa: BLE001
        out["postgres"] = {"ok": False, "error": str(e)[:200]}
    out["ok"] = all(v.get("ok") for v in out.values() if isinstance(v, dict))
    return out


@app.get("/summary")
def summary():
    s = rows("""SELECT count(*) AS scored, count(*) FILTER (WHERE risk_level <> 'LOW') AS flagged,
                       max(scored_time) AS last_scored FROM scored_txn""")[0]
    c = rows("""SELECT count(*) AS cases,
                       count(*) FILTER (WHERE status IN ('OPEN','INVESTIGATING')) AS waiting_for_agents,
                       count(*) FILTER (WHERE status = 'AGENT_DONE') AS waiting_for_analyst,
                       count(*) FILTER (WHERE agent_verdict = 'BLOCK') AS agent_block,
                       count(*) FILTER (WHERE agent_verdict = 'MONITOR') AS agent_monitor,
                       count(*) FILTER (WHERE agent_verdict = 'ALLOW') AS agent_allow,
                       count(*) FILTER (WHERE analyst_decision IS NOT NULL) AS analyst_decided,
                       percentile_cont(0.5) WITHIN GROUP (ORDER BY agent_seconds)
                         FILTER (WHERE agent_mode <> 'rules') AS median_agent_seconds
                FROM cases""")[0]
    return {"transactions": s, "cases": c}


# ------------------------------------------------------------------ cases

CASE_COLS = """case_id, account_id, source, status, risk_level, max_score, n_txns, first_event_time, last_event_time,
               agent_verdict, agent_confidence, agent_summary, agent_mode, agent_model, agent_seconds, agent_done_at,
               analyst_decision, analyst_note, analyst_at"""


@app.get("/cases")
def list_cases(status: Optional[str] = Query(None, description="OPEN, INVESTIGATING, AGENT_DONE, CONFIRMED_FRAUD, DISMISSED"),
               account_id: Optional[str] = None,
               verdict: Optional[Literal["BLOCK", "MONITOR", "ALLOW"]] = None,
               risk: Optional[Literal["REVIEW", "HIGH"]] = None,
               limit: int = Query(50, ge=1, le=500)):
    return rows(f"""SELECT {CASE_COLS} FROM cases
                    WHERE (%(s)s::text IS NULL OR status = %(s)s) AND (%(v)s::text IS NULL OR agent_verdict = %(v)s)
                      AND (%(a)s::text IS NULL OR account_id = %(a)s)
                      AND (%(r)s::text IS NULL OR risk_level = %(r)s)
                    ORDER BY (agent_verdict = 'BLOCK') DESC NULLS LAST, max_score DESC, last_event_time DESC
                    LIMIT %(n)s""", {"s": status, "v": verdict, "r": risk, "a": account_id, "n": limit})


@app.get("/cases/{case_id}")
def get_case(case_id: str):
    found = rows(f"SELECT {CASE_COLS}, agent_evidence, agent_trace FROM cases WHERE case_id = %s", (case_id,))
    if not found:
        raise HTTPException(404, "case not found")
    case = found[0]
    case["transactions"] = rows("""SELECT s.event_id, s.event_time, s.amount, s.merchant_name, s.category,
                                          s.fraud_score, s.risk_level, s.is_anomaly, s.top_reasons
                                   FROM case_txns c JOIN scored_txn s USING (event_id)
                                   WHERE c.case_id = %s ORDER BY s.event_time""", (case_id,))
    return case


class Decision(BaseModel):
    label: Literal["FRAUD", "LEGIT"]
    note: Optional[str] = Field(None, max_length=500)


@app.post("/cases/{case_id}/decision")
def decide(case_id: str, d: Decision):
    status = "CONFIRMED_FRAUD" if d.label == "FRAUD" else "DISMISSED"
    found = rows("""UPDATE cases SET analyst_decision = %s, analyst_note = %s, analyst_at = now(), status = %s
                    WHERE case_id = %s RETURNING account_id, agent_verdict""", (d.label, d.note, status, case_id))
    if not found:
        raise HTTPException(404, "case not found")
    ids = [r["event_id"] for r in rows("SELECT event_id FROM case_txns WHERE case_id = %s", (case_id,))]
    fb = {"type": "analyst_feedback", "case_id": case_id, "account_id": found[0]["account_id"], "label": d.label,
          "event_ids": ids, "agent_verdict": found[0]["agent_verdict"], "note": d.note,
          "at": datetime.now(timezone.utc).isoformat(), "via": "api"}
    p = producer()
    p.produce("fraud.feedback", key=found[0]["account_id"].encode(), value=json.dumps(fb).encode())
    p.flush(10)
    return {"case_id": case_id, "status": status, "published_to": "fraud.feedback"}


# ------------------------------------------------------------------ Plaid connector

class Scenario(BaseModel):
    scenario: Literal["card_testing", "big_ticket", "normal"]
    item_id: Optional[str] = None
    sync_now: bool = Field(True, description="also pull it into Kafka right away")


@app.post("/plaid/scenarios")
def plaid_scenario(s: Scenario):
    from connectors.plaid_sandbox import inject_scenario, sync_all
    try:
        result = inject_scenario(s.scenario, s.item_id)
        if s.sync_now:
            result["sync"] = sync_all()
    except (RuntimeError, ValueError) as e:
        raise HTTPException(400, str(e))
    except requests.HTTPError as e:
        raise HTTPException(502, f"Plaid error: {e}")
    return result


@app.post("/plaid/sync")
def plaid_sync():
    from connectors.plaid_sandbox import sync_all
    try:
        return {"items": sync_all()}
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    except requests.HTTPError as e:
        raise HTTPException(502, f"Plaid error: {e}")


# ------------------------------------------------------------------ manual transaction

class ManualTxn(BaseModel):
    account_id: str = Field(..., examples=["demo_card_001"])
    amount: float = Field(..., gt=0, examples=[899.0])
    merchant_name: str = Field(..., examples=["ELECTRONICS MEGASTORE"])
    category: Optional[str] = "shopping"
    payment_channel: Optional[str] = "online"
    tag: Optional[str] = Field("manual", max_length=40, description="stored as scenario_id api_<tag> (test runs)")


@app.post("/transactions")
def publish_transaction(t: ManualTxn):
    from common.kafka_io import TOPIC_RAW, TransactionEncoder
    from common.schema import Transaction
    txn = Transaction(source="plaid", account_id=t.account_id, transaction_id=f"api_{uuid.uuid4().hex[:16]}",
                      event_time=datetime.now(timezone.utc), amount=t.amount, merchant_name=t.merchant_name,
                      category=t.category, payment_channel=t.payment_channel, scenario_id=f"api_{t.tag or 'manual'}")
    p = producer()
    p.produce(TOPIC_RAW, key=txn.account_id.encode(), value=TransactionEncoder().encode(txn))
    p.flush(10)
    return {"event_id": txn.event_id, "transaction_id": txn.transaction_id, "published_to": TOPIC_RAW,
            "note": "scored within seconds; GET /transactions/{event_id} for the score and the agents' verdict"}


@app.get("/transactions/{event_id}")
def transaction_status(event_id: str):
    """Where is my transaction? Score/risk once scored; the case and the agents' verdict once flagged."""
    found = rows("""SELECT s.event_id, s.account_id, s.amount, s.merchant_name, s.ingest_time, s.scored_time,
                           s.fraud_score, s.risk_level, s.top_reasons,
                           c.case_id, c.status AS case_status, c.agent_verdict, c.agent_confidence, c.agent_summary,
                           c.agent_done_at
                    FROM scored_txn s LEFT JOIN case_txns ct USING (event_id) LEFT JOIN cases c USING (case_id)
                    WHERE s.event_id = %s""", (event_id,))
    if not found:
        raise HTTPException(404, "not scored yet (or unknown event_id)")
    return found[0]
