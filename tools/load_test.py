"""Stage 3: N concurrent end users against the FastAPI service (VM1) -> whole 6-VM pipeline.

Each simulated user is a cardholder whose bank app sends their purchases to FraudGuard:
    loop: POST /transactions  ->  poll GET /transactions/{id} until scored (Kafka -> Flink -> XGBoost)
          -> if flagged, keep polling until the agents' verdict arrives (CrewAI + LLM)  ->  think 1 s
Users run concurrently (asyncio); each has one request outstanding at a time.

A heartbeat transaction is sent every second during the test: Flink's live event-time clock only
moves forward when new events arrive, so the last real transactions of a level would otherwise wait.

  python tools/load_test.py                                   # N = 5 10 25 50, then 100 150 (overload -> 503s)
  python tools/load_test.py --users 5 10 25 50 --duration 60
Writes reports/load_test.md and reports/load_test_raw.csv.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
MERCHANTS = [("CITY GROCERY", "groceries", 15, 120), ("CORNER COFFEE", "food", 3, 12),
             ("ELECTRONICS MEGASTORE", "shopping", 200, 3000), ("METRO GAS", "gas", 20, 80),
             ("ONLINE STORE", "shopping_net", 1, 400), ("PHARMACY PLUS", "health", 5, 90)]


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def ts(v):
    return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp() if v else None


class Level:
    def __init__(self, n):
        self.n = n
        self.rows = []          # one dict per submitted transaction
        self.http_503 = 0
        self.http_err = 0
        self.post_ms = []


async def user(client, lvl: Level, uid: int, stop_at: float, args):
    acct = f"lt{lvl.n:03d}_{uid:03d}_{int(time.time()) % 100000}"
    rnd = random.Random(uid * 7919 + lvl.n)
    while time.time() < stop_at:
        name, cat, lo, hi = rnd.choice(MERCHANTS)
        body = {"account_id": acct, "amount": round(rnd.uniform(lo, hi), 2), "merchant_name": name,
                "category": cat, "tag": f"load{lvl.n}"}
        t0 = time.time()
        try:
            r = await client.post("/transactions", json=body)
        except httpx.HTTPError:
            lvl.http_err += 1
            await asyncio.sleep(1)
            continue
        lvl.post_ms.append((time.time() - t0) * 1000)
        if r.status_code == 503:
            lvl.http_503 += 1
            await asyncio.sleep(1)                       # honour Retry-After
            continue
        if r.status_code != 200:
            lvl.http_err += 1
            await asyncio.sleep(1)
            continue
        ev = r.json()["event_id"]
        row = {"users": lvl.n, "user": uid, "event_id": ev, "submitted": t0, "scored_at": None, "risk": None,
               "score_server_s": None, "verdict": None, "verdict_at": None}
        lvl.rows.append(row)
        deadline = time.time() + args.score_timeout
        while time.time() < deadline:                    # wait for the score
            await asyncio.sleep(args.poll)
            try:
                s = await client.get(f"/transactions/{ev}")
            except httpx.HTTPError:
                lvl.http_err += 1
                continue
            if s.status_code == 503:
                lvl.http_503 += 1
                continue
            if s.status_code == 200:
                d = s.json()
                row["scored_at"], row["risk"] = time.time(), d["risk_level"]
                if d.get("ingest_time") and d.get("scored_time"):
                    row["score_server_s"] = ts(d["scored_time"]) - ts(d["ingest_time"])
                break
        if row["risk"] in ("REVIEW", "HIGH") and args.verdict_timeout > 0:
            deadline = time.time() + args.verdict_timeout
            while time.time() < deadline:                # wait for the agents
                await asyncio.sleep(max(args.poll, 2))
                try:
                    s = await client.get(f"/transactions/{ev}")
                except httpx.HTTPError:
                    continue
                if s.status_code == 200 and s.json().get("agent_verdict"):
                    row["verdict"], row["verdict_at"] = s.json()["agent_verdict"], time.time()
                    break
        await asyncio.sleep(args.think)


async def heartbeat(client, stop: asyncio.Event):
    while not stop.is_set():
        try:
            await client.post("/transactions", json={"account_id": "hb_watermark", "amount": 3.0,
                                                     "merchant_name": "HEARTBEAT", "tag": "heartbeat"})
        except httpx.HTTPError:
            pass
        await asyncio.sleep(1)


def summarize(lvl: Level, duration: float) -> dict:
    sub = lvl.rows
    scored = [r for r in sub if r["scored_at"]]
    e2s = [r["scored_at"] - r["submitted"] for r in scored]
    srv = [r["score_server_s"] for r in scored if r["score_server_s"] is not None]
    flagged = [r for r in scored if r["risk"] in ("REVIEW", "HIGH")]
    ver = [r["verdict_at"] - r["submitted"] for r in flagged if r["verdict_at"]]
    f = lambda v, k=2: "–" if v is None else (f"{v:.{k}f}")
    return {"users": lvl.n, "submitted": len(sub), "scored": len(scored), "503": lvl.http_503, "errors": lvl.http_err,
            "post_p50_ms": f(pct(lvl.post_ms, 50), 0), "post_p95_ms": f(pct(lvl.post_ms, 95), 0),
            "pipeline_p50_s": f(pct(srv, 50)), "pipeline_p95_s": f(pct(srv, 95)),
            "user_scored_p50_s": f(pct(e2s, 50)), "user_scored_p95_s": f(pct(e2s, 95)),
            "flagged": len(flagged), "verdicts": len(ver),
            "user_verdict_p50_s": f(pct(ver, 50), 1), "user_verdict_p95_s": f(pct(ver, 95), 1),
            "scored_per_min": f"{len(scored) / duration * 60:.0f}"}


async def run(args):
    out = []
    raw = []
    async with httpx.AsyncClient(base_url=args.base, timeout=30,
                                 limits=httpx.Limits(max_connections=1000, max_keepalive_connections=200)) as client:
        h = (await client.get("/health")).json()
        if not h.get("ok"):
            sys.exit(f"API not healthy: {h}")
        stats0 = (await client.get("/stats")).json()
        print(f"API healthy; admission limit {stats0['max_inflight']} in-flight requests")
        stop = asyncio.Event()
        hb = asyncio.create_task(heartbeat(client, stop))
        for n in args.users:
            lvl = Level(n)
            print(f"--- {n} concurrent users for {args.duration}s ...", flush=True)
            t0 = time.time()
            stop_at = t0 + args.duration
            await asyncio.gather(*(user(client, lvl, i, stop_at, args) for i in range(n)))
            s = summarize(lvl, time.time() - t0)
            out.append(s)
            raw += lvl.rows
            print("    " + ", ".join(f"{k}={v}" for k, v in s.items()), flush=True)
            await asyncio.sleep(args.pause)
        stop.set()
        await hb
        burst = None
        if args.burst > 0:                               # overload on purpose: expect clean 503s, no crash
            print(f"--- burst: {args.burst} simultaneous GET /summary ...", flush=True)
            b0 = (await client.get("/stats")).json()
            t0 = time.time()
            res = await asyncio.gather(*(client.get("/summary") for _ in range(args.burst)), return_exceptions=True)
            codes = [r.status_code if isinstance(r, httpx.Response) else "error" for r in res]
            b1 = (await client.get("/stats")).json()
            burst = {"requests": args.burst, "ok_200": codes.count(200), "busy_503": codes.count(503),
                     "other": len(codes) - codes.count(200) - codes.count(503), "seconds": time.time() - t0,
                     "peak_inflight": b1["peak_inflight"], "rejected": b1["rejected_503"] - b0["rejected_503"]}
            print("    " + ", ".join(f"{k}={v if not isinstance(v, float) else round(v, 1)}" for k, v in burst.items()))
        stats1 = (await client.get("/stats")).json()
        h2 = (await client.get("/health")).json()
    cols = list(out[0].keys())
    L = [f"# Load test: concurrent users against FraudGuard ({datetime.now():%Y-%m-%d %H:%M})", "",
         f"Each user: submit a transaction, wait for its score, wait for the agents' verdict if flagged, think "
         f"{args.think}s, repeat, for {args.duration}s. API admission limit: {stats0['max_inflight']} in-flight "
         f"requests (more -> 503 Server Busy).", "",
         "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    L += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in out]
    L += ["", f"- API during the test: served {stats1['served'] - stats0['served']:,} requests, rejected "
          f"{stats1['rejected_503'] - stats0['rejected_503']:,} with 503, peak in-flight {stats1['peak_inflight']}",
          f"- API healthy after the test: {h2.get('ok')}",
          *([f"- Overload burst: {burst['requests']} simultaneous requests -> {burst['ok_200']} served (200), "
             f"{burst['busy_503']} rejected with 503 Server Busy, {burst['other']} other errors, in "
             f"{burst['seconds']:.1f}s; the server stayed up"] if burst else []),
          "- pipeline_* = server-side ingest -> scored (Kafka -> Flink on VM3 -> XGBoost on VM4); user_scored_* = "
          "what the user waited, including polling; user_verdict_* = submit -> CrewAI verdict (VM5 + GPU VM)"]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "load_test.md").write_text("\n".join(L) + "\n")
    with open(ROOT / "reports" / "load_test_raw.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(raw[0].keys()) if raw else ["users"])
        w.writeheader()
        w.writerows(raw)
    print("\n".join(L))
    print(f"\nSaved {ROOT / 'reports' / 'load_test.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--users", type=int, nargs="+", default=[5, 10, 25, 50, 100, 150])
    ap.add_argument("--duration", type=int, default=60, help="seconds per level")
    ap.add_argument("--think", type=float, default=1.0)
    ap.add_argument("--poll", type=float, default=1.0)
    ap.add_argument("--score-timeout", type=float, default=45)
    ap.add_argument("--verdict-timeout", type=float, default=90, help="0 = do not wait for agent verdicts")
    ap.add_argument("--pause", type=float, default=20, help="seconds between levels (lets queues drain)")
    ap.add_argument("--burst", type=int, default=300, help="final overload burst size (0 = skip)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
