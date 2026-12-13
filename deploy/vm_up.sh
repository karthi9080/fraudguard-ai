#!/usr/bin/env bash
# Bring up one FraudGuard VM in the 6-VM layout.   On each VM:  cd ~/fraudguard && bash deploy/vm_up.sh <role>
#   kafka  (VM2)  -> 3 brokers + Schema Registry + Kafka UI, creates the topics
#   data   (VM4)  -> stops the old all-in-one stack (data kept), Postgres+pgvector, scorer + scored_sink in tmux
#   stream (VM3)  -> Flink + Redis, submits the live feature job
#   ui     (VM1)  -> Grafana, FastAPI + Streamlit in tmux
#   agents (VM5)  -> CrewAI agents in tmux (needs the LLM tunnel)
# Order: kafka -> data -> stream -> ui -> agents.  Safe to re-run.
set -euo pipefail
ROLE="${1:?usage: bash deploy/vm_up.sh <kafka|data|stream|ui|agents>}"
cd "$(dirname "$0")/.."
D="deploy/out/$ROLE"
[ -f "$D/.env" ] || { echo "missing $D/.env: run deploy/push_all.sh on your laptop first"; exit 1; }

say() { printf "\n\033[1m== %s\033[0m\n" "$*"; }

# ---- 1. base setup (Docker, Python venv, requirements) on a fresh VM
if ! command -v docker >/dev/null 2>&1 || [ ! -x .venv/bin/python ]; then
  say "first-time setup (Docker + Python packages, ~5 min)"
  bash scripts/setup_vm.sh
fi
command -v tmux >/dev/null 2>&1 || sudo apt-get install -y -q tmux >/dev/null
DOCKER="docker"; docker info >/dev/null 2>&1 || DOCKER="sudo docker"      # works before re-login too
. .venv/bin/activate
pip install -q -r requirements.txt

# ---- 2. this VM's settings
if [ -f .env ] && [ ! -f .env.before-multivm ]; then cp .env .env.before-multivm; fi
cp "$D/.env" .env && chmod 600 .env
say "role $ROLE: .env installed (old one saved as .env.before-multivm)"

tmux_start() {   # tmux_start <window> <command>
  if ! tmux has-session -t fg 2>/dev/null; then
    tmux new-session -d -s fg -n "$1" -c "$PWD" "source .venv/bin/activate && $2; bash"
  elif ! tmux list-windows -t fg -F '#W' | grep -qx "$1"; then
    tmux new-window -t fg -n "$1" -c "$PWD" "source .venv/bin/activate && $2; bash"
  else
    echo "   tmux window '$1' already exists (leaving it)"
  fi
}
wait_for() {     # wait_for <description> <command...>
  printf "   waiting for %s" "$1"; shift
  for _ in $(seq 1 60); do if "$@" >/dev/null 2>&1; then echo " ok"; return 0; fi; printf "."; sleep 5; done
  echo " TIMEOUT"; return 1
}

case "$ROLE" in
kafka)
  sudo bash deploy/firewall.sh kafka
  $DOCKER compose -f "$D/docker-compose.yml" up -d
  wait_for "Schema Registry" curl -sf http://localhost:8081/subjects
  python scripts/create_topics.py
  ;;
data)
  if $DOCKER ps --format '{{.Names}}' | grep -qE '^(kafka-1|flink-jobmanager|schema-registry|grafana|redis|kafka-ui)$'; then
    say "stopping the old all-in-one stack (containers only; volumes and data are kept)"
    tmux kill-session -t fg 2>/dev/null || true
    $DOCKER compose -f docker-compose.yml down
  fi
  sudo bash deploy/firewall.sh data
  $DOCKER compose -f "$D/docker-compose.yml" up -d
  wait_for "Postgres" $DOCKER exec postgres pg_isready -U fraudguard -d fraudguard
  for f in sql/phase4.sql sql/phase4b.sql; do $DOCKER exec -i postgres psql -q -U fraudguard -d fraudguard < "$f" 2>&1 | grep -v NOTICE || true; done
  tmux_start scorer "python services/scorer.py"
  tmux_start sink   "python services/scored_sink.py"
  ;;
stream)
  sudo bash deploy/firewall.sh stream
  $DOCKER compose -f "$D/docker-compose.yml" up -d --build
  wait_for "Flink JobManager" curl -sf http://localhost:8082/overview
  wait_for "Kafka on VM2" python -c "from confluent_kafka.admin import AdminClient; from dotenv import load_dotenv; load_dotenv('.env'); import os; assert len(AdminClient({'bootstrap.servers': os.environ['KAFKA_BOOTSTRAP']}).list_topics(timeout=5).brokers) == 3"
  if curl -s http://localhost:8082/jobs/overview | grep -q '"state":"RUNNING"'; then
    echo "   a Flink job is already RUNNING (not submitting again)"
  else
    $DOCKER exec flink-jobmanager ./bin/sql-client.sh -f /opt/flink/sql/features.sql | tail -4
  fi
  ;;
ui)
  $DOCKER compose -f "$D/docker-compose.yml" up -d
  tmux_start api       "uvicorn api.main:app --host 127.0.0.1 --port 8000"
  tmux_start streamlit "streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true"
  tmux_start shell     "echo 'replay / plaid commands go here'"
  ;;
agents)
  if ! curl -s -o /dev/null http://localhost:30000/v1/models; then
    echo "   the LLM tunnel is not up yet. Run:  bash scripts/llm_tunnel_setup.sh $(grep -o 'LLM_IP=[0-9.]*' deploy/cluster.env | cut -d= -f2)"
    echo "   (first run prints a key to add on the LLM VM; run it again), then re-run: bash deploy/vm_up.sh agents"
    exit 1
  fi
  tmux_start agents "python services/agents.py --workers 8 --run-label v2"
  ;;
*) echo "unknown role $ROLE"; exit 1 ;;
esac

say "cluster check from $ROLE"
python tools/check_cluster.py || true
[ "$ROLE" = kafka ] || [ "$ROLE" = stream ] || echo "tmux: 'tmux attach -t fg' to watch, Ctrl+b d to leave it running"
