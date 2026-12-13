"""Kafka helpers shared by every producer and tool (Phase 1: Avro + DLQ)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from confluent_kafka import Producer
from confluent_kafka.schema_registry import SchemaRegistryClient
from confluent_kafka.schema_registry.avro import AvroDeserializer, AvroSerializer
from confluent_kafka.serialization import MessageField, SerializationContext

TOPIC_RAW = "txn.raw"
TOPIC_DLQ = "txn.raw.dlq"
SCHEMA_FILE = Path(__file__).resolve().parent.parent / "schemas" / "transaction.avsc"


def bootstrap() -> str:
    return os.getenv("KAFKA_BOOTSTRAP", "localhost:9092,localhost:9094,localhost:9096")


def registry_client() -> SchemaRegistryClient:
    return SchemaRegistryClient({"url": os.getenv("SCHEMA_REGISTRY_URL", "http://localhost:8081")})


def make_producer() -> Producer:
    return Producer({
        "bootstrap.servers": bootstrap(),
        "enable.idempotence": True,   # retries never create duplicates inside Kafka
        "acks": "all",                # success only after all in-sync replicas (>= 2) have it
        "linger.ms": 5,               # batch up to 5 ms -> much higher throughput
        "compression.type": "lz4",
    })


class TransactionEncoder:
    """Turns a Transaction into Avro bytes.

    The first time it runs, it registers schemas/transaction.avsc in the Schema Registry
    under the subject 'txn.raw-value'. Every message then carries only a 5-byte schema id
    instead of field names, and readers look the schema up by that id.
    """

    def __init__(self, topic: str = TOPIC_RAW) -> None:
        self._ctx = SerializationContext(topic, MessageField.VALUE)
        self._ser = AvroSerializer(registry_client(), SCHEMA_FILE.read_text(),
                                   lambda obj, ctx: obj)

    def encode(self, txn) -> bytes:
        return self._ser(txn.model_dump(), self._ctx)


def make_decoder():
    """Returns a function bytes -> dict that decodes Avro messages from any FraudGuard topic."""
    de = AvroDeserializer(registry_client())
    return lambda topic, raw: de(raw, SerializationContext(topic, MessageField.VALUE))


def send_to_dlq(producer: Producer, payload, error: Exception | str, source: str) -> None:
    """Park a record that could not be processed, with the reason, instead of crashing or dropping it."""
    body = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload, default=str).encode()
    producer.produce(TOPIC_DLQ, value=body,
                     headers=[("error", str(error)[:500].encode()), ("source", source.encode())])


class DeliveryStats:
    """Counts successes/failures reported back by Kafka for each message."""

    def __init__(self) -> None:
        self.ok = 0
        self.failed = 0

    def callback(self, err, msg) -> None:
        if err is not None:
            self.failed += 1
            print(f"[delivery failed] topic={msg.topic()} err={err}", file=sys.stderr)
        else:
            self.ok += 1
