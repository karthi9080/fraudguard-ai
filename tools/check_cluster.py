"""Is every part of the 6-VM FraudGuard cluster reachable from this VM?

  python tools/check_cluster.py
Uses this VM's .env. Checks Kafka (3 brokers + topics), Schema Registry, Postgres, Redis, Flink (job
RUNNING), and, if present on this VM, the LLM tunnel, FastAPI, Streamlit and Grafana.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

TOPICS = {"txn.raw", "txn.enriched", "txn.scored", "txn.review", "case.events", "fraud.feedback", "notifications"}
results: list[tuple[str, bool, str]] = []


def check(name, fn, optional=False):
    try:
        ok, detail = fn()
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"{type(e).__name__}: {str(e)[:120]}"
    if optional and not ok and "skip" in detail:
        return
    results.append((name, ok, detail))


def kafka():
    from confluent_kafka.admin import AdminClient
    md = AdminClient({"bootstrap.servers": os.environ["KAFKA_BOOTSTRAP"], "socket.timeout.ms": 5000}).list_topics(timeout=8)
    missing = TOPICS - set(md.topics)
    return (len(md.brokers) == 3 and not missing,
            f"{len(md.brokers)} brokers at {os.environ['KAFKA_BOOTSTRAP']}" + (f"; missing topics {sorted(missing)}" if missing else ""))


def registry():
    url = os.environ.get("SCHEMA_REGISTRY_URL", "http://localhost:8081")
    r = requests.get(f"{url}/subjects", timeout=5)
    return r.ok, f"{url}: {len(r.json())} subjects"


def postgres():
    from common.db import connect
    with connect() as conn:
        n = {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("scored_txn", "cases")}
        mem = conn.execute("SELECT to_regclass('case_memory') IS NOT NULL").fetchone()[0]
        if mem:
            n["case_memory"] = conn.execute("SELECT count(*) FROM case_memory").fetchone()[0]
    return True, ", ".join(f"{k} {v:,}" for k, v in n.items())


def redis_check():
    import redis
    url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    return bool(redis.Redis.from_url(url, socket_timeout=5).ping()), url


def flink():
    url = os.environ.get("FLINK_REST_URL", "http://localhost:8082")
    jobs = requests.get(f"{url}/jobs/overview", timeout=5).json()["jobs"]
    running = [j["name"] for j in jobs if j["state"] == "RUNNING"]
    return bool(running), f"{url}: running {running or 'NO JOB'}"


def local(url, label):
    def f():
        try:
            r = requests.get(url, timeout=3)
        except requests.ConnectionError:
            return False, "skip"
        return r.ok, f"{label} {url} -> {r.status_code}"
    return f


def llm():
    base = os.environ.get("LLM_BASE_URL")
    if not base:
        return False, "skip"
    key = os.environ.get("LLM_API_KEY", "")
    r = requests.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=5)
    return r.ok, f"{base}: {[m['id'] for m in r.json().get('data', [])] if r.ok else r.status_code}"


check("Kafka (VM2)", kafka)
check("Schema Registry (VM2)", registry)
check("Postgres (VM4)", postgres)
check("Redis (VM3)", redis_check)
check("Flink (VM3)", flink)
check("LLM via tunnel", llm, optional=True)
check("FastAPI", local("http://localhost:8000/health", "local"), optional=True)
check("Streamlit", local("http://localhost:8501/_stcore/health", "local"), optional=True)
check("Grafana", local("http://localhost:3000/api/health", "local"), optional=True)

w = max(len(n) for n, _, _ in results)
for name, ok, detail in results:
    print(f"  {'OK  ' if ok else 'FAIL'}  {name:<{w}}  {detail}")
core_ok = all(ok for n, ok, _ in results if n.split()[0] in ("Kafka", "Schema", "Postgres", "Redis"))
sys.exit(0 if core_ok else 1)
