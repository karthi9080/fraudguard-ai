"""Phase 4 agents with CrewAI: one crew per case, two agents in sequence.

  Investigator agent  - tools: case transactions, card profile, card history, merchant activity
                        task: collect the facts that confirm or contradict the model's alert
  Decision agent      - no tools; reads the investigator's findings
                        task: a JSON verdict, validated against the Verdict model (BLOCK / MONITOR / ALLOW, ...)

The LLM is Qwen3-8B served by SGLang (OpenAI-compatible API), so nothing leaves Jetstream2.
The tools wrap services.agents.Tools: the same Postgres queries, and the same rule that ground-truth
labels are never visible to an agent.

Used by services/agents.py (--engine crewai, the default). investigate_crewai(case_tools, case) returns
(verdict_dict, trace_list) exactly like the simple engine, so everything downstream is unchanged.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")     # no telemetry/tracing calls out of the VM
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")

import logging  # noqa: E402

from crewai import LLM, Agent, Crew, Process, Task  # noqa: E402

logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)   # "approximate token count" noise
from crewai.tools import BaseTool  # noqa: E402


class Verdict(BaseModel):
    verdict: Literal["BLOCK", "MONITOR", "ALLOW"]
    confidence: float = Field(ge=0, le=1, description="0-1, how sure you are")
    summary: str = Field(description="under 80 words, for a human analyst")
    evidence: list[str] = Field(description="up to 5 short facts with numbers")


def _dump(x: Any) -> str:
    return json.dumps(x, default=str, allow_nan=False)


# ------------------------------------------------------------------ tools (one instance per case)

class _NoArgs(BaseModel):
    pass


class _HistoryArgs(BaseModel):
    limit: int = Field(15, description="how many recent transactions, 5-30")


class _MerchantArgs(BaseModel):
    merchant_name: str = Field(description="exact merchant name from the case transactions")


def make_tools(case_tools, trace: list) -> list[BaseTool]:
    """CrewAI tools bound to one case. Every call is recorded in trace (shown in the console)."""

    def record(name, args, fn):
        result = fn()
        trace.append({"step": "tool", "tool": name, "args": args, "result": result})
        return _dump(result)

    class CaseTransactions(BaseTool):
        name: str = "get_case_transactions"
        description: str = ("All flagged transactions in this case: time, amount, merchant, category, model score, "
                            "risk level and the model's top reasons.")
        args_schema: type[BaseModel] = _NoArgs

        def _run(self, **_) -> str:
            return record(self.name, {}, case_tools.get_case_transactions)

    class CardProfile(BaseTool):
        name: str = "get_card_profile"
        description: str = ("The card's normal behaviour in the 30 days before the case: number of transactions, "
                            "median / 95th percentile / largest amount, usual categories and hours, night share.")
        args_schema: type[BaseModel] = _NoArgs

        def _run(self, **_) -> str:
            return record(self.name, {}, case_tools.get_card_profile)

    class CardHistory(BaseTool):
        name: str = "get_card_history"
        description: str = "The card's most recent transactions up to the end of the case, newest first."
        args_schema: type[BaseModel] = _HistoryArgs

        def _run(self, limit: int = 15, **_) -> str:
            return record(self.name, {"limit": limit}, lambda: case_tools.get_card_history(limit))

    class MerchantActivity(BaseTool):
        name: str = "get_merchant_activity"
        description: str = ("For one merchant: transactions and distinct cards in the 7 days before the case, and "
                            "how many the model flagged. Many flagged cards at one merchant suggests a compromised "
                            "merchant.")
        args_schema: type[BaseModel] = _MerchantArgs

        def _run(self, merchant_name: str = "", **_) -> str:
            return record(self.name, {"merchant_name": merchant_name},
                          lambda: case_tools.get_merchant_activity(merchant_name))

    class SimilarPastCases(BaseTool):
        name: str = "get_similar_past_cases"
        description: str = ("Vector search (RAG) over past flagged transactions with KNOWN outcomes (confirmed fraud "
                            "or legitimate) that look most like this case. Returns how many were fraud, the fraud "
                            "share and examples. Strongest evidence: use it first.")
        args_schema: type[BaseModel] = _NoArgs

        def _run(self, **_) -> str:
            return record(self.name, {}, case_tools.get_similar_past_cases)

    return [SimilarPastCases(), CaseTransactions(), CardProfile(), CardHistory(), MerchantActivity()]


# ------------------------------------------------------------------ crew

def make_llm() -> LLM:
    return LLM(model=f"openai/{os.getenv('LLM_MODEL', 'qwen3-4b')}",
               base_url=os.getenv("LLM_BASE_URL", "http://localhost:30000/v1"),
               api_key=os.getenv("LLM_API_KEY") or "not-needed",
               temperature=0.2, max_tokens=900, timeout=120,
               # Qwen3: skip the hidden "thinking" pass (much faster; enough for this task)
               extra_body={"chat_template_kwargs": {"enable_thinking": False}})


def investigate_crewai(case_tools, case: dict, llm: LLM | None = None):
    llm = llm or make_llm()
    trace: list = []
    txns = case_tools.get_case_transactions()
    from services.agents import case_brief
    brief = case_brief(case, txns, case_tools.model_reliability())
    trace.append({"step": "brief", "content": brief})

    investigator = Agent(
        role="Card fraud investigator",
        goal="Find the facts that confirm or contradict the fraud model's alert on this card.",
        backstory=("You work in a card issuer's fraud team. You always start by checking how similar past cases "
                   "turned out (get_similar_past_cases), then compare the flagged transactions with the card's own "
                   "normal behaviour: amount vs its median and 95th percentile, hour vs its usual hours and night "
                   "share, time since the previous transaction, small test purchases, and the merchant's activity. "
                   "You only report facts the tools returned, with numbers. Little history is weak evidence."),
        tools=make_tools(case_tools, trace), llm=llm, allow_delegation=False, verbose=False,
        max_iter=8, max_retry_limit=1)
    decider = Agent(
        role="Fraud decision officer",
        goal="Decide BLOCK, MONITOR or ALLOW for the card from the investigator's findings.",
        backstory=("You make the final call from the evidence. BLOCK if similar past cases are mostly fraud (>= 60%) "
                   "or the activity is clearly abnormal for this card on at least two of amount, hour, burst and "
                   "merchant. ALLOW only if similar past cases are mostly legitimate (<= 25%) AND at least two facts "
                   "show the activity matches the card's normal pattern. Otherwise MONITOR. Your confidence follows "
                   "the evidence (e.g. the similar-cases fraud share); never use the same number for every case. "
                   "You never invent facts."),
        llm=llm, allow_delegation=False, verbose=False, max_iter=2, max_retry_limit=1)

    investigate = Task(
        description=(brief + "\n\nUse the tools: first get_similar_past_cases, then the card profile, the recent "
                     "history, and the merchant of the largest flagged transaction. Then list the findings."),
        expected_output=("A bullet list of at most 8 findings, each with numbers. The first bullet must be the "
                         "similar-past-cases result (e.g. '7 of 10 similar past cases were confirmed fraud'). "
                         "End with one line saying whether the evidence points to fraud or not."),
        agent=investigator)
    decide = Task(
        description="Using the investigator's findings, decide what happens to the card.",
        expected_output=('Only a JSON object, no other text: {"verdict": "BLOCK" | "MONITOR" | "ALLOW", '
                         '"confidence": number 0-1, "summary": "under 80 words", '
                         '"evidence": ["up to 5 short facts with numbers"]}'),
        agent=decider, context=[investigate])
    # No output_pydantic: SGLang 0.4.6 doesn't always enforce the JSON format and the model may add ```json
    # fences, which CrewAI's own conversion rejects. parse_verdict() extracts the object and validates every
    # field against the Verdict model instead.

    t0 = time.time()
    out = Crew(agents=[investigator, decider], tasks=[investigate, decide], process=Process.sequential,
               verbose=False, tracing=False).kickoff()
    findings = investigate.output.raw if investigate.output else ""
    trace.append({"step": "investigator_findings", "content": findings})
    from services.agents import parse_verdict
    result = Verdict(**parse_verdict(out.raw)).model_dump()
    trace.append({"step": "verdict", "content": result, "crew_seconds": round(time.time() - t0, 2)})
    return result, trace
