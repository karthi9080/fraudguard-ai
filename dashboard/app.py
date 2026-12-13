"""Phase 4: analyst console (Streamlit).

  streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
  (from your laptop: ssh -L 8501:localhost:8501 exouser@<vm-ip>, then open http://localhost:8501)

Queue of cases -> case detail (transactions, model reasons, agent verdict + evidence + full tool trace,
card history) -> analyst decision (Confirm fraud / Mark legit), which updates Postgres and is published
to the fraud.feedback topic for future retraining.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from common.db import connect  # noqa: E402

st.set_page_config(page_title="FraudGuard analyst console", layout="wide")


@st.cache_resource
def db():
    return connect()


@st.cache_resource
def producer():
    from common.kafka_io import make_producer
    return make_producer()


def q(sql, args=()):
    conn = db()
    try:
        return pd.read_sql(sql, conn, params=args)
    finally:
        conn.rollback()           # read-only: never leave a transaction open


def execute(sql, args):
    conn = db()
    with conn.cursor() as cur:
        cur.execute(sql, args)
    conn.commit()


st.title("FraudGuard: analyst console")

# ---------------- KPIs
k = q("""SELECT count(*) total,
                count(*) FILTER (WHERE status IN ('OPEN','INVESTIGATING')) waiting,
                count(*) FILTER (WHERE status = 'AGENT_DONE') to_review,
                count(*) FILTER (WHERE agent_verdict = 'BLOCK') blocks,
                count(*) FILTER (WHERE analyst_decision IS NOT NULL) decided,
                avg(agent_seconds) FILTER (WHERE agent_mode <> 'rules') llm_secs
         FROM cases""").iloc[0]
s = q("""SELECT count(*) n, count(*) FILTER (WHERE risk_level <> 'LOW') flagged,
                percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM scored_time - ingest_time))
                  FILTER (WHERE scored_time > now() - interval '15 minutes') p50
         FROM scored_txn""").iloc[0]
c = st.columns(7)
c[0].metric("Transactions scored", f"{int(s.n):,}")
c[1].metric("Flagged (review+high)", f"{int(s.flagged):,}")
c[2].metric("Cases", f"{int(k.total):,}")
c[3].metric("Waiting for agents", f"{int(k.waiting):,}")
c[4].metric("Agent says BLOCK", f"{int(k.blocks):,}")
c[5].metric("Analyst decided", f"{int(k.decided):,}")
c[6].metric("Agent time / case", f"{k.llm_secs:.1f} s" if pd.notna(k.llm_secs) else "–")

# ---------------- queue
left, right = st.columns([2, 3])
with left:
    st.subheader("Case queue")
    f1, f2 = st.columns(2)
    status = f1.multiselect("Status", ["OPEN", "INVESTIGATING", "AGENT_DONE", "CONFIRMED_FRAUD", "DISMISSED"],
                            default=["AGENT_DONE"])
    verdict = f2.multiselect("Agent verdict", ["BLOCK", "MONITOR", "ALLOW"], default=["BLOCK", "MONITOR", "ALLOW"])
    limit = st.slider("Rows", 20, 500, 100, 20)
    queue = q("""SELECT case_id, account_id, risk_level, round(max_score::numeric, 3) score, n_txns,
                        agent_verdict verdict, round(agent_confidence::numeric, 2) conf, status, last_event_time
                 FROM cases WHERE status = ANY(%s) AND (agent_verdict IS NULL OR agent_verdict = ANY(%s))
                 ORDER BY (agent_verdict = 'BLOCK') DESC NULLS LAST, max_score DESC LIMIT %s""",
              (status or ["AGENT_DONE"], verdict or ["BLOCK", "MONITOR", "ALLOW"], limit))
    if queue.empty:
        st.info("No cases match. Is services/agents.py running?")
        st.stop()
    pick = st.dataframe(queue, hide_index=True, width="stretch", height=520,
                        on_select="rerun", selection_mode="single-row")
    rows = pick.selection.rows if pick and pick.selection else []
    case_id = queue.iloc[rows[0] if rows else 0]["case_id"]

# ---------------- detail
case = q("SELECT * FROM cases WHERE case_id = %s", (case_id,)).iloc[0]
with right:
    st.subheader(f"Case {case_id[:16]}…  ·  card {case.account_id}")
    colour = {"BLOCK": "🔴", "MONITOR": "🟠", "ALLOW": "🟢"}.get(case.agent_verdict, "⚪")
    if case.agent_verdict:
        conf = f"{case.agent_confidence:.2f}" if pd.notna(case.agent_confidence) else "–"
        secs = f"{case.agent_seconds:.1f} s" if pd.notna(case.agent_seconds) else "–"
        st.markdown(f"### {colour} Agent: **{case.agent_verdict}** (confidence {conf}, {case.agent_mode}, {secs})")
        st.write(case.agent_summary or "")
        ev = case.agent_evidence if isinstance(case.agent_evidence, list) else json.loads(case.agent_evidence or "[]")
        for e in ev:
            st.markdown(f"- {e}")
    else:
        st.info(f"Status {case.status}: the agents have not finished this case yet.")

    st.markdown("**Flagged transactions in this case**")
    tx = q("""SELECT s.event_time, s.amount, s.merchant_name, s.category, round(s.fraud_score::numeric, 3) score,
                     s.risk_level, s.is_anomaly, s.top_reasons
              FROM case_txns c JOIN scored_txn s USING (event_id) WHERE c.case_id = %s ORDER BY s.event_time""",
           (case_id,))
    tx["model_reasons"] = tx.pop("top_reasons").apply(
        lambda rs: ", ".join(f"{r['feature']}={r['value'] if r['value'] is None else round(r['value'], 2)}"
                             for r in (rs or [])))
    st.dataframe(tx, hide_index=True, width="stretch")

    st.markdown("**Card history (last 25 before/through the case)**")
    hist = q("""SELECT event_time, amount, merchant_name, category, round(fraud_score::numeric, 3) score, risk_level
                FROM scored_txn WHERE account_id = %s AND event_time <= %s ORDER BY event_time DESC LIMIT 25""",
             (case.account_id, case.last_event_time))
    if not hist.empty:
        st.bar_chart(hist.sort_values("event_time").set_index("event_time")["amount"], height=160)
    st.dataframe(hist, hide_index=True, width="stretch", height=220)

    with st.expander("Agent trace (every tool call and result)"):
        st.json(case.agent_trace if case.agent_trace is not None else {})

    st.markdown("**Analyst decision**")
    if case.analyst_decision:
        st.success(f"Decided: {case.analyst_decision} at {case.analyst_at}. Note: {case.analyst_note or '–'}")
    note = st.text_input("Note (optional)", key=f"note-{case_id}")
    b1, b2 = st.columns(2)

    def decide(label: str, status_value: str):
        execute("""UPDATE cases SET analyst_decision = %s, analyst_note = %s, analyst_at = now(), status = %s
                   WHERE case_id = %s""", (label, note or None, status_value, case_id))
        ids = q("SELECT event_id FROM case_txns WHERE case_id = %s", (case_id,))["event_id"].tolist()
        fb = {"type": "analyst_feedback", "case_id": case_id, "account_id": case.account_id, "label": label,
              "event_ids": ids, "agent_verdict": case.agent_verdict, "note": note or None,
              "at": datetime.now(timezone.utc).isoformat()}
        p = producer()
        p.produce("fraud.feedback", key=case.account_id.encode(), value=json.dumps(fb).encode())
        p.flush(5)
        st.rerun()

    if b1.button("Confirm fraud", type="primary", width="stretch"):
        decide("FRAUD", "CONFIRMED_FRAUD")
    if b2.button("Mark legitimate", width="stretch"):
        decide("LEGIT", "DISMISSED")

st.caption("Refresh the page to see new cases. Ground-truth labels are not shown here; "
           "tools/eval_agents.py compares agent verdicts with them after a run.")
