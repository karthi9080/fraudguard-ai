"""Is the agents' LLM reachable and able to do what the agents need?

  python tools/llm_check.py
Checks, using LLM_BASE_URL / LLM_MODEL / LLM_API_KEY from .env:
  1. /v1/models answers and lists the model
  2. a plain chat reply (and its speed)
  3. a tool call (the investigator depends on this)
  4. a JSON-schema answer (the verdict depends on this)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from services.agents import LLM, VERDICT_SCHEMA, parse_verdict  # noqa: E402

llm = LLM()
print(f"endpoint {llm.base}  model {llm.model}")
try:
    r = requests.get(f"{llm.base}/models", headers=llm.headers, timeout=5)
    r.raise_for_status()
    print("1. models:", [m["id"] for m in r.json()["data"]])
except Exception as e:
    sys.exit(f"1. FAILED to reach {llm.base}/models: {e}\n   Is SGLang running? Is the SSH tunnel open? "
             "Does LLM_API_KEY match --api-key?")

t = time.time()
m = llm.chat([{"role": "user", "content": "In one sentence: why is a burst of small card payments suspicious?"}],
             max_tokens=80)
print(f"2. chat ({time.time() - t:.1f}s): {m['content'].strip()[:200]}")

tool = [{"type": "function", "function": {"name": "get_card_profile", "description": "Card's normal behaviour",
         "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}},
                        "required": ["account_id"]}}}]
t = time.time()
m = llm.chat([{"role": "user", "content": "Look up the normal behaviour of card cc_123 using the tool."}], tools=tool)
calls = m.get("tool_calls") or []
print(f"3. tool call ({time.time() - t:.1f}s): " +
      (f"OK -> {calls[0]['function']['name']}({calls[0]['function']['arguments']})" if calls
       else f"NO TOOL CALL (content: {(m.get('content') or '')[:120]}) -> start sglang with --tool-call-parser qwen25"))

t = time.time()
m = llm.chat([{"role": "user", "content": "A card normally spends $40; tonight it spent $950 at 2am at a new "
               "merchant. Decide BLOCK, MONITOR or ALLOW as JSON with verdict, confidence, summary, evidence."}],
             schema=VERDICT_SCHEMA, max_tokens=300)
try:
    v = parse_verdict(m["content"])
    print(f"4. JSON verdict ({time.time() - t:.1f}s): OK -> {v['verdict']} ({v['confidence']}) {v['summary'][:120]}")
except Exception as e:
    print(f"4. JSON verdict FAILED: {e}: {m.get('content', '')[:200]}")
