"""Render the per-VM files for the 6-VM deployment from deploy/cluster.env + the current .env.

Run ONCE on fraudguard-dev (VM4), which already has every secret in ~/fraudguard/.env:
    python deploy/render.py
Writes deploy/out/<role>/ for role in ui, kafka, stream, data, agents:
    .env                 only the settings and secrets that VM needs
    docker-compose.yml   the containers that VM runs (ui, kafka, stream, data)
    firewall.ports       the published ports other VMs may reach (kafka, stream, data)
    + stream/sql/        Flink SQL pointing at VM2's Kafka and Schema Registry
    + ui/grafana/        Grafana datasource pointing at VM4's Postgres
deploy/push_all.sh (on your laptop) copies each folder to its VM.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "deploy" / "out"


def read_env(path: Path) -> dict:
    env = {}
    for line in path.read_text().splitlines():
        line = line.split(" #")[0].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip()
    return env


C = read_env(ROOT / "deploy" / "cluster.env")
S = read_env(ROOT / ".env")
for key in ("POSTGRES_PASSWORD",):
    if not S.get(key):
        sys.exit(f"{key} missing in {ROOT / '.env'}: run this on fraudguard-dev (VM4)")
if not re.fullmatch(r"[A-Za-z0-9]+", S["POSTGRES_PASSWORD"]):
    sys.exit("POSTGRES_PASSWORD must be letters/digits only (it is embedded in DATABASE_URL)")

K, ST, D = C["KAFKA_IP"], C["STREAM_IP"], C["DATA_IP"]
ALL_IPS = [C[k] for k in ("UI_IP", "KAFKA_IP", "STREAM_IP", "DATA_IP", "AGENTS_IP", "LLM_IP")]
COMMON = {
    "KAFKA_BOOTSTRAP": f"{K}:9092,{K}:9094,{K}:9096",
    "SCHEMA_REGISTRY_URL": f"http://{K}:8081",
    "REDIS_URL": f"redis://{ST}:6379/0",
    "DATABASE_URL": f"postgresql://fraudguard:{S['POSTGRES_PASSWORD']}@{D}:5432/fraudguard",
    "POSTGRES_PASSWORD": S["POSTGRES_PASSWORD"],
    "FLINK_REST_URL": f"http://{ST}:8082",
}
EXTRA = {
    "ui": ["PLAID_CLIENT_ID", "PLAID_SECRET", "GRAFANA_ADMIN_PASSWORD"],
    "agents": ["LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "MEMORY_LAG_DAYS"],
    "kafka": [], "stream": [], "data": [],
}
DEFAULTS = {"LLM_BASE_URL": "http://localhost:30000/v1", "LLM_MODEL": "qwen3-4b", "GRAFANA_ADMIN_PASSWORD": "fraudguard"}
PORTS = {"kafka": "9092 9094 9096 8081", "stream": "6379 8082", "data": "5432"}

KAFKA_COMPOSE = f"""# VM2 fraudguard-kafka: 3 KRaft brokers (each broker + controller), Schema Registry, Kafka UI.
# Other VMs connect to {K}:9092/9094/9096 (HOST listener); brokers talk to each other on the Docker network.
name: fraudguard-kafka

x-kafka-common: &kafka-common
  image: apache/kafka:3.9.1
  restart: unless-stopped
  healthcheck:
    test: ["CMD-SHELL", "/opt/kafka/bin/kafka-broker-api-versions.sh --bootstrap-server localhost:19092 >/dev/null 2>&1"]
    interval: 10s
    timeout: 10s
    retries: 12

x-kafka-env: &kafka-env
  CLUSTER_ID: "4L6g3nShT-eMCtK--X86sw"
  KAFKA_PROCESS_ROLES: broker,controller
  KAFKA_CONTROLLER_QUORUM_VOTERS: 1@kafka-1:9093,2@kafka-2:9093,3@kafka-3:9093
  KAFKA_LISTENERS: INTERNAL://:19092,CONTROLLER://:9093,HOST://:9092
  KAFKA_LISTENER_SECURITY_PROTOCOL_MAP: CONTROLLER:PLAINTEXT,INTERNAL:PLAINTEXT,HOST:PLAINTEXT
  KAFKA_CONTROLLER_LISTENER_NAMES: CONTROLLER
  KAFKA_INTER_BROKER_LISTENER_NAME: INTERNAL
  KAFKA_DEFAULT_REPLICATION_FACTOR: 3
  KAFKA_MIN_INSYNC_REPLICAS: 2
  KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR: 3
  KAFKA_TRANSACTION_STATE_LOG_REPLICATION_FACTOR: 3
  KAFKA_TRANSACTION_STATE_LOG_MIN_ISR: 2
  KAFKA_GROUP_INITIAL_REBALANCE_DELAY_MS: 0
  KAFKA_AUTO_CREATE_TOPICS_ENABLE: "false"

services:
  kafka-1:
    <<: *kafka-common
    container_name: kafka-1
    ports: ["9092:9092"]
    environment:
      <<: *kafka-env
      KAFKA_NODE_ID: 1
      KAFKA_ADVERTISED_LISTENERS: INTERNAL://kafka-1:19092,HOST://{K}:9092
    volumes: [kafka1:/var/lib/kafka/data]
  kafka-2:
    <<: *kafka-common
    container_name: kafka-2
    ports: ["9094:9092"]
    environment:
      <<: *kafka-env
      KAFKA_NODE_ID: 2
      KAFKA_ADVERTISED_LISTENERS: INTERNAL://kafka-2:19092,HOST://{K}:9094
    volumes: [kafka2:/var/lib/kafka/data]
  kafka-3:
    <<: *kafka-common
    container_name: kafka-3
    ports: ["9096:9092"]
    environment:
      <<: *kafka-env
      KAFKA_NODE_ID: 3
      KAFKA_ADVERTISED_LISTENERS: INTERNAL://kafka-3:19092,HOST://{K}:9096
    volumes: [kafka3:/var/lib/kafka/data]
  schema-registry:
    image: confluentinc/cp-schema-registry:7.7.1
    container_name: schema-registry
    restart: unless-stopped
    ports: ["8081:8081"]
    environment:
      SCHEMA_REGISTRY_HOST_NAME: schema-registry
      SCHEMA_REGISTRY_LISTENERS: http://0.0.0.0:8081
      SCHEMA_REGISTRY_KAFKASTORE_BOOTSTRAP_SERVERS: PLAINTEXT://kafka-1:19092,PLAINTEXT://kafka-2:19092,PLAINTEXT://kafka-3:19092
    depends_on:
      kafka-1: {{condition: service_healthy}}
      kafka-2: {{condition: service_healthy}}
      kafka-3: {{condition: service_healthy}}
  kafka-ui:
    image: ghcr.io/kafbat/kafka-ui:latest
    container_name: kafka-ui
    restart: unless-stopped
    ports: ["127.0.0.1:8080:8080"]          # SSH tunnel only
    environment:
      KAFKA_CLUSTERS_0_NAME: fraudguard
      KAFKA_CLUSTERS_0_BOOTSTRAPSERVERS: kafka-1:19092,kafka-2:19092,kafka-3:19092
      KAFKA_CLUSTERS_0_SCHEMAREGISTRY: http://schema-registry:8081
    depends_on:
      schema-registry: {{condition: service_started}}

volumes:
  kafka1:
  kafka2:
  kafka3:
"""

STREAM_COMPOSE = """# VM3 fraudguard-stream: Flink (JobManager + TaskManager) and Redis.
# Flink reads/writes Kafka on VM2 (see sql/); Redis is written by scored_sink on VM4.
name: fraudguard-stream

services:
  jobmanager:
    build: ../../../flink
    image: fraudguard-flink:1.20.3
    container_name: flink-jobmanager
    restart: unless-stopped
    command: jobmanager
    ports: ["8082:8081"]                   # Flink UI/REST, firewalled to the cluster's private IPs
    environment:
      FLINK_PROPERTIES: &flink-props |
        jobmanager.rpc.address: jobmanager
        jobmanager.memory.process.size: 1024m
        taskmanager.memory.process.size: 4096m
        taskmanager.numberOfTaskSlots: 4
        parallelism.default: 2
        state.backend.type: hashmap
        state.checkpoints.dir: file:///opt/flink/checkpoints
        state.checkpoints.num-retained: 3
        execution.checkpointing.interval: 10s
        execution.checkpointing.externalized-checkpoint-retention: RETAIN_ON_CANCELLATION
        restart-strategy.type: fixed-delay
        restart-strategy.fixed-delay.attempts: 100
        restart-strategy.fixed-delay.delay: 10s
    volumes:
      - flink-checkpoints:/opt/flink/checkpoints
      - ./sql:/opt/flink/sql:ro
  taskmanager:
    build: ../../../flink
    image: fraudguard-flink:1.20.3
    container_name: flink-taskmanager
    restart: unless-stopped
    command: taskmanager
    environment:
      FLINK_PROPERTIES: *flink-props
    volumes:
      - flink-checkpoints:/opt/flink/checkpoints
    depends_on:
      jobmanager: {condition: service_started}
  redis:
    image: redis:7.4-alpine
    container_name: redis
    restart: unless-stopped
    command: ["redis-server", "--appendonly", "yes", "--protected-mode", "no"]
    ports: ["6379:6379"]                   # firewalled to the cluster's private IPs
    volumes: [redisdata:/data]

volumes:
  flink-checkpoints:
  redisdata:
"""

DATA_COMPOSE = """# VM4 fraudguard-dev: PostgreSQL 16 + pgvector. Reuses the existing data volume (fraudguard_pgdata),
# so every table from Phases 1-4 (cases, scored_txn, case_memory, plaid_items ...) is kept.
name: fraudguard-data

services:
  postgres:
    image: pgvector/pgvector:pg16
    container_name: postgres
    restart: unless-stopped
    ports: ["5432:5432"]                   # firewalled to the cluster's private IPs
    environment:
      POSTGRES_USER: fraudguard
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:?set POSTGRES_PASSWORD in .env}
      POSTGRES_DB: fraudguard
    command: ["postgres", "-c", "max_connections=200"]
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ../../../sql/init.sql:/docker-entrypoint-initdb.d/01-init.sql:ro
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U fraudguard -d fraudguard"]
      interval: 5s
      timeout: 5s
      retries: 12

volumes:
  pgdata:
    external: true
    name: fraudguard_pgdata
"""

UI_COMPOSE = """# VM1 fraudguard-ui: Grafana (FastAPI and Streamlit run in tmux, see deploy/vm_up.sh).
name: fraudguard-ui

services:
  grafana:
    image: grafana/grafana:11.3.0
    container_name: grafana
    restart: unless-stopped
    ports: ["127.0.0.1:3000:3000"]         # SSH tunnel only
    environment:
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:?set POSTGRES_PASSWORD in .env}
      GF_SECURITY_ADMIN_USER: admin
      GF_SECURITY_ADMIN_PASSWORD: ${GRAFANA_ADMIN_PASSWORD:-fraudguard}
      GF_USERS_ALLOW_SIGN_UP: "false"
      GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH: /var/lib/grafana/dashboards/fraudguard.json
    volumes:
      - ./grafana/datasources:/etc/grafana/provisioning/datasources:ro
      - ../../../grafana/provisioning/dashboards:/etc/grafana/provisioning/dashboards:ro
      - ../../../grafana/dashboards:/var/lib/grafana/dashboards:ro
      - grafanadata:/var/lib/grafana

volumes:
  grafanadata:
"""


def write_env(role: str) -> None:
    lines = [f"# FraudGuard {role} VM, rendered by deploy/render.py. Never commit."]
    lines += [f"{k}={v}" for k, v in COMMON.items()]
    for k in EXTRA[role]:
        v = S.get(k) or DEFAULTS.get(k)
        if v:
            lines.append(f"{k}={v}")
    (OUT / role / ".env").write_text("\n".join(lines) + "\n")
    os.chmod(OUT / role / ".env", 0o600)


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    for role in EXTRA:
        (OUT / role).mkdir(parents=True)
        write_env(role)
        if role in PORTS:
            (OUT / role / "firewall.ports").write_text(PORTS[role] + "\n")
        (OUT / role / "cluster.ips").write_text("\n".join(ALL_IPS) + "\n")
    (OUT / "kafka" / "docker-compose.yml").write_text(KAFKA_COMPOSE)
    (OUT / "stream" / "docker-compose.yml").write_text(STREAM_COMPOSE)
    (OUT / "data" / "docker-compose.yml").write_text(DATA_COMPOSE)
    (OUT / "ui" / "docker-compose.yml").write_text(UI_COMPOSE)
    # Flink SQL pointing at VM2
    env = dict(os.environ, FLINK_KAFKA_BOOTSTRAP=f"{K}:9092,{K}:9094,{K}:9096", FLINK_SCHEMA_REGISTRY=f"http://{K}:8081")
    subprocess.run([sys.executable, str(ROOT / "flink" / "sql" / "gen_sql.py"), str(OUT / "stream" / "sql")],
                   env=env, check=True)
    # Grafana datasource pointing at VM4
    ds = (ROOT / "grafana" / "provisioning" / "datasources" / "postgres.yml").read_text()
    (OUT / "ui" / "grafana" / "datasources").mkdir(parents=True)
    (OUT / "ui" / "grafana" / "datasources" / "postgres.yml").write_text(ds.replace("url: postgres:5432", f"url: {D}:5432"))
    print(f"rendered {OUT}: " + ", ".join(sorted(p.name for p in OUT.iterdir())))
    print(f"  Kafka {COMMON['KAFKA_BOOTSTRAP']} | registry {COMMON['SCHEMA_REGISTRY_URL']} | "
          f"Postgres {D}:5432 | Redis {ST}:6379 | Flink {ST}:8082")


if __name__ == "__main__":
    main()
