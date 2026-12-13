"""Generate features.sql (live) and features_train.sql (training) from ONE template.

Both jobs must compute the features identically; generating them from the same code makes that
structural instead of a promise. Edit this file, then run:  python flink/sql/gen_sql.py

Features (per account):
  txn_count_1h, amount_sum_1h        last hour
  txn_count_24h, amount_sum_24h      last 24 hours
  txn_count_30d, amount_avg_30d (previous txns), amount_std_30d, amount_zscore_30d, amount_max_30d
  merchant_count_30d, is_new_merchant
  txn_count_10m, amount_sum_10m      last 10 minutes (burst detection)
  (A "seconds since previous transaction" feature would need a ROWS window; Flink 1.20's planner
   cannot combine ROWS and RANGE windows in one job, so the 10-minute window covers bursts instead.)
  hour_of_day                        of the feature clock
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

PHYS_COLS = """  event_id               STRING,
  account_id             STRING,
  transaction_id         STRING,
  pending_transaction_id STRING,
  is_pending             BOOLEAN,
  event_time             TIMESTAMP(3),
  ingest_time            TIMESTAMP(3),
  amount                 DOUBLE,
  currency               STRING,
  merchant_name          STRING,
  category               STRING,
  payment_channel        STRING,
  lat                    DOUBLE,
  lon                    DOUBLE,
  is_fraud_label         INT,
  scenario_id            STRING,
"""

SINK_COLS = """  event_id               STRING,
  source                 STRING,
  feature_clock          STRING,
  account_id             STRING,
  transaction_id         STRING,
  pending_transaction_id STRING,
  is_pending             BOOLEAN,
  event_time             TIMESTAMP(3),
  ingest_time            TIMESTAMP(3),
  enriched_at            TIMESTAMP(3),
  amount                 DOUBLE,
  merchant_name          STRING,
  category               STRING,
  payment_channel        STRING,
  is_fraud_label         INT,
  scenario_id            STRING,
  hour_of_day            INT,
  txn_count_1h           BIGINT,
  amount_sum_1h          DOUBLE,
  txn_count_24h          BIGINT,
  amount_sum_24h         DOUBLE,
  txn_count_30d          BIGINT,
  amount_avg_30d         DOUBLE,
  amount_std_30d         DOUBLE,
  amount_zscore_30d      DOUBLE,
  amount_max_30d         DOUBLE,
  merchant_count_30d     BIGINT,
  is_new_merchant        BOOLEAN,
  txn_count_10m          BIGINT,
  amount_sum_10m         DOUBLE
"""


# Where Flink finds Kafka and the Schema Registry. Defaults = the single-VM Docker network names.
# The multi-VM deployment (deploy/render.py) sets these to VM2's private IP.
KAFKA = os.getenv("FLINK_KAFKA_BOOTSTRAP", "kafka-1:19092,kafka-2:19092,kafka-3:19092")
REGISTRY = os.getenv("FLINK_SCHEMA_REGISTRY", "http://schema-registry:8081")


def kafka_source(group, startup):
    extra = "  'properties.auto.offset.reset' = 'latest',\n" if startup == "group-offsets" else ""
    return f"""WITH (
  'connector' = 'kafka',
  'topic' = 'txn.raw',
  'properties.bootstrap.servers' = '{KAFKA}',
  'properties.group.id' = '{group}',
  'scan.startup.mode' = '{startup}',
{extra}  'value.format' = 'avro-confluent',
  'value.avro-confluent.url' = '{REGISTRY}'
);"""


def kafka_sink(topic):
    return f"""WITH (
  'connector' = 'kafka',
  'topic' = '{topic}',
  'properties.bootstrap.servers' = '{KAFKA}',
  'key.format' = 'raw',
  'key.fields' = 'account_id',
  'value.format' = 'avro-confluent',
  'value.avro-confluent.url' = '{REGISTRY}',
  'value.fields-include' = 'ALL'
);"""


def views(p, src, where, clock, ts_expr):
    """p: view prefix, clock: the time attribute to ORDER BY, ts_expr: a plain-timestamp copy of it."""
    clock_col = "" if clock in ("event_time", "ingest_time") else f" {clock},"
    def w(rng):
        return f"""WINDOW w AS (PARTITION BY account_id ORDER BY {clock}
             RANGE BETWEEN INTERVAL {rng} PRECEDING AND CURRENT ROW)"""
    return f"""CREATE TEMPORARY VIEW {p}_1h AS
SELECT event_id, account_id, transaction_id, pending_transaction_id, is_pending,
       event_time, ingest_time, amount, merchant_name, category, payment_channel,
       is_fraud_label, scenario_id,{clock_col} {ts_expr} AS ts,
       COUNT(*)    OVER w AS txn_count_1h,
       SUM(amount) OVER w AS amount_sum_1h
FROM {src}
WHERE {where}
{w("'1' HOUR")};

CREATE TEMPORARY VIEW {p}_10m AS
SELECT *,
       COUNT(*)    OVER w AS txn_count_10m,
       SUM(amount) OVER w AS amount_sum_10m
FROM {p}_1h
{w("'10' MINUTE")};

CREATE TEMPORARY VIEW {p}_24h AS
SELECT *,
       COUNT(*)    OVER w AS txn_count_24h,
       SUM(amount) OVER w AS amount_sum_24h
FROM {p}_10m
{w("'24' HOUR")};

CREATE TEMPORARY VIEW {p}_30d AS
SELECT *,
       COUNT(*)             OVER w AS txn_count_30d,
       SUM(amount)          OVER w AS amount_sum_30d,
       SUM(amount * amount) OVER w AS amount_sq_sum_30d,
       MAX(amount)          OVER w AS amount_max_30d
FROM {p}_24h
{w("'30' DAY")};

CREATE TEMPORARY VIEW {p}_merchant AS
SELECT *,
       COUNT(*) OVER w AS merchant_count_30d
FROM {p}_30d
WINDOW w AS (PARTITION BY account_id, merchant_name ORDER BY {clock}
             RANGE BETWEEN INTERVAL '30' DAY PRECEDING AND CURRENT ROW);

-- The baseline is the PREVIOUS transactions in 30 days (this one excluded),
-- so one huge charge cannot hide inside its own average.
CREATE TEMPORARY VIEW {p}_features AS
SELECT *,
       CASE WHEN n_prev >= 3 AND std_prev > 0 THEN (amount - avg_prev) / std_prev ELSE 0.0 END AS zscore
FROM (
  SELECT *,
         SQRT(GREATEST(sq_prev / NULLIF(n_prev, 0) - avg_prev * avg_prev, 0.0)) AS std_prev
  FROM (
    SELECT *,
           txn_count_30d - 1 AS n_prev,
           (amount_sum_30d - amount) / NULLIF(txn_count_30d - 1, 0) AS avg_prev,
           amount_sq_sum_30d - amount * amount AS sq_prev
    FROM {p}_merchant));
"""


def insert(sink, p, src_name, clock_name):
    return f"""INSERT INTO {sink}
SELECT event_id, '{src_name}', '{clock_name}', account_id, transaction_id, pending_transaction_id, is_pending,
       event_time, ingest_time, CAST(CURRENT_TIMESTAMP AS TIMESTAMP(3)),
       amount, merchant_name, category, payment_channel, is_fraud_label, scenario_id,
       CAST(EXTRACT(HOUR FROM ts) AS INT),
       txn_count_1h, amount_sum_1h, txn_count_24h, amount_sum_24h,
       txn_count_30d, avg_prev, std_prev, zscore, amount_max_30d,
       merchant_count_30d, merchant_count_30d = 1, txn_count_10m, amount_sum_10m
FROM {p}_features;
"""


REPLAY_SRC = f"""-- Replay clock. Plaid rows get a 1970 timestamp here so they can never move this watermark.
CREATE TABLE txn_raw_replay (
{PHYS_COLS}  rt AS CASE WHEN is_fraud_label IS NOT NULL THEN event_time
             ELSE CAST('1970-01-01 00:00:00' AS TIMESTAMP(3)) END,
  WATERMARK FOR rt AS rt - INTERVAL '{{wm}}' SECOND
) {{with}}
"""

HEADER_LIVE = """-- GENERATED by flink/sql/gen_sql.py - edit that file, not this one.
-- FraudGuard live feature job: reads txn.raw, writes txn.enriched.
-- Two clocks, both event time: replay rows use event_time (purchase time in the dataset);
-- Plaid rows use ingest_time (Plaid Sandbox only gives posting dates). Kafka is read twice so
-- each clock has its own watermark.
--
-- Submit:  docker compose exec jobmanager ./bin/sql-client.sh -f /opt/flink/sql/features.sql

SET 'pipeline.name' = 'fraudguard-features';
SET 'table.local-time-zone' = 'UTC';
-- a quiet Kafka partition must not freeze the watermark
SET 'table.exec.source.idle-timeout' = '10 s';
SET 'execution.checkpointing.interval' = '10 s';

"""

HEADER_TRAIN = """-- GENERATED by flink/sql/gen_sql.py - edit that file, not this one.
-- FraudGuard training feature job: identical feature logic to features.sql, replay rows only,
-- writes txn.enriched.train. Starts at the END of txn.raw: submit FIRST, then replay the CSV.
--
-- Submit:  docker compose exec jobmanager ./bin/sql-client.sh -f /opt/flink/sql/features_train.sql

SET 'pipeline.name' = 'fraudguard-training-features';
SET 'table.local-time-zone' = 'UTC';
-- No idle timeout for a bulk replay: every partition always has data, and a skipped partition's
-- rows would arrive late and be dropped. 60 s watermark: completeness matters, latency does not.
SET 'table.exec.source.idle-timeout' = '0 ms';
SET 'execution.checkpointing.interval' = '10 s';

"""


def live():
    s = HEADER_LIVE
    s += REPLAY_SRC.format(wm=5, **{"with": kafka_source("flink-features-replay", "group-offsets")}) + "\n"
    s += f"""-- Live clock: every row (replay too) moves it forward with real arrival time.
CREATE TABLE txn_raw_live (
{PHYS_COLS}  WATERMARK FOR ingest_time AS ingest_time - INTERVAL '5' SECOND
) {kafka_source("flink-features-live", "group-offsets")}

CREATE TABLE txn_enriched (
{SINK_COLS}) {kafka_sink("txn.enriched")}

"""
    s += views("replay", "txn_raw_replay", "is_fraud_label IS NOT NULL", "rt", "event_time") + "\n"
    s += views("plaid", "txn_raw_live", "is_fraud_label IS NULL", "ingest_time",
               "CAST(ingest_time AS TIMESTAMP(3))") + "\n"
    s += "-- Both INSERTs run together as ONE Flink job (SQL-client syntax).\nBEGIN STATEMENT SET;\n\n"
    s += insert("txn_enriched", "replay", "replay", "event_time") + "\n"
    s += insert("txn_enriched", "plaid", "plaid", "arrival_time") + "\nEND;\n"
    return s


def train():
    s = HEADER_TRAIN
    s += REPLAY_SRC.format(wm=60, **{"with": kafka_source("flink-training-features", "latest-offset")}) + "\n"
    s += f"""CREATE TABLE txn_enriched_train (
{SINK_COLS}) {kafka_sink("txn.enriched.train")}

"""
    s += views("replay", "txn_raw_replay", "is_fraud_label IS NOT NULL", "rt", "event_time") + "\n"
    s += insert("txn_enriched_train", "replay", "replay", "event_time")
    return s


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE      # optional output folder
    out.mkdir(parents=True, exist_ok=True)
    (out / "features.sql").write_text(live())
    (out / "features_train.sql").write_text(train())
    print(f"wrote features.sql and features_train.sql to {out} (Kafka {KAFKA}, registry {REGISTRY})")
