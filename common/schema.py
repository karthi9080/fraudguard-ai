"""Canonical FraudGuard transaction schema.

Every source (Plaid Sandbox, Sparkov replay) is converted into this ONE shape
before it reaches Kafka. Downstream jobs (Flink, scorers, agents) only ever see
this shape, so they never care where a transaction came from.

Amount convention (same as Plaid): positive = money leaving the account.
"""
from __future__ import annotations

import hashlib
import re
import uuid
from datetime import date, datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1

# Injected fraud scenarios carry a tag like "FGSCN-card_testing_20261113T190000"
# in the transaction description, so we can recover ground truth later.
SCENARIO_RE = re.compile(r"FGSCN-([A-Za-z0-9_]+)")


class Transaction(BaseModel):
    schema_version: int = SCHEMA_VERSION
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source: Literal["plaid", "replay"]

    account_id: str                       # Kafka message key -> keeps one account in one partition
    transaction_id: str
    pending_transaction_id: Optional[str] = None
    is_pending: bool = False

    event_time: datetime                  # when the purchase happened (Flink windows use this)
    ingest_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    amount: float
    currency: str = "USD"
    merchant_name: Optional[str] = None
    category: Optional[str] = None
    payment_channel: Optional[str] = None  # "online" | "in store" | "other"
    lat: Optional[float] = None
    lon: Optional[float] = None

    is_fraud_label: Optional[int] = None   # ground truth: replay data only
    scenario_id: Optional[str] = None      # ground truth: injected Plaid scenarios only

    def to_bytes(self) -> bytes:
        return self.model_dump_json().encode("utf-8")


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def from_plaid(t: dict) -> Transaction:
    """Convert one transaction object from Plaid /transactions/sync."""
    ts = t.get("datetime") or t.get("authorized_datetime")
    if ts:
        event_time = _as_utc(datetime.fromisoformat(ts.replace("Z", "+00:00")))
    else:  # Plaid often only gives a date; use midnight UTC
        d = date.fromisoformat(t.get("authorized_date") or t["date"])
        event_time = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)

    loc = t.get("location") or {}
    pfc = t.get("personal_finance_category") or {}
    text = " ".join(filter(None, [t.get("name"), t.get("merchant_name"), t.get("original_description")]))
    match = SCENARIO_RE.search(text)

    return Transaction(
        source="plaid",
        account_id=t["account_id"],
        transaction_id=t["transaction_id"],
        pending_transaction_id=t.get("pending_transaction_id"),
        is_pending=bool(t.get("pending")),
        event_time=event_time,
        amount=float(t["amount"]),
        currency=t.get("iso_currency_code") or "USD",
        merchant_name=t.get("merchant_name") or t.get("name"),
        category=pfc.get("primary"),
        payment_channel=t.get("payment_channel"),
        lat=loc.get("lat"),
        lon=loc.get("lon"),
        scenario_id=match.group(1) if match else None,
    )


def from_sparkov(row: dict) -> Transaction:
    """Convert one row of the Kaggle Sparkov CSV (fraudTrain.csv / fraudTest.csv).

    Personal fields in the CSV (names, street, dob, job) are deliberately dropped,
    and the card number is hashed so it never enters Kafka.
    """
    account_id = "cc_" + hashlib.sha256(str(row["cc_num"]).encode()).hexdigest()[:16]
    merchant = row["merchant"]
    if merchant.startswith("fraud_"):      # every Sparkov merchant has this prefix; it is NOT a label
        merchant = merchant[len("fraud_"):]
    category = row["category"]
    channel = "online" if category.endswith("_net") else "in store" if category.endswith("_pos") else None

    return Transaction(
        source="replay",
        account_id=account_id,
        transaction_id=row["trans_num"],
        event_time=datetime.strptime(row["trans_date_trans_time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc),
        amount=float(row["amt"]),
        merchant_name=merchant,
        category=category,
        payment_channel=channel,
        lat=float(row["merch_lat"]),
        lon=float(row["merch_long"]),
        is_fraud_label=int(row["is_fraud"]),
    )
