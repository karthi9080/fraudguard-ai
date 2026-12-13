#!/usr/bin/env bash
# Stage 2 fault tolerance: run this VM's Python services under systemd with Restart=always
# (containers already use restart: unless-stopped). Replaces the tmux windows started by vm_up.sh.
#   cd ~/fraudguard && bash deploy/install_services.sh <data|agents|ui>
# Logs: journalctl -u fraudguard-<name> -f      Status: systemctl status 'fraudguard-*'
set -euo pipefail
ROLE="${1:?usage: bash deploy/install_services.sh <data|agents|ui>}"
cd "$(dirname "$0")/.."
DIR="$PWD"; PY="$DIR/.venv/bin/python"; ME="$(id -un)"

case "$ROLE" in
  data)   SERVICES=("scorer|$PY services/scorer.py" "sink|$PY services/scored_sink.py") ;;
  agents) SERVICES=("agents|$PY services/agents.py --workers ${AGENT_WORKERS:-8} --run-label v2") ;;
  ui)     SERVICES=("api|$DIR/.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000"
                    "streamlit|$DIR/.venv/bin/streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true") ;;
  *) echo "role must be data, agents or ui"; exit 1 ;;
esac

# the tmux copies would fight the services for the same consumer groups / ports
tmux kill-session -t fg 2>/dev/null && echo "stopped the tmux session 'fg'" || true

for entry in "${SERVICES[@]}"; do
  name="${entry%%|*}"; cmd="${entry#*|}"
  sudo tee "/etc/systemd/system/fraudguard-$name.service" >/dev/null <<UNIT
[Unit]
Description=FraudGuard $name ($ROLE VM)
After=network-online.target docker.service
Wants=network-online.target

[Service]
User=$ME
WorkingDirectory=$DIR
Environment=PYTHONUNBUFFERED=1
ExecStart=$cmd
Restart=always
RestartSec=3
TimeoutStopSec=30
KillSignal=SIGINT

[Install]
WantedBy=multi-user.target
UNIT
  echo "installed fraudguard-$name"
done
sudo systemctl daemon-reload
for entry in "${SERVICES[@]}"; do sudo systemctl enable --now "fraudguard-${entry%%|*}" >/dev/null 2>&1; done
sleep 4
systemctl --no-pager --type=service --state=running list-units 'fraudguard-*'
echo
echo "logs: journalctl -u fraudguard-<name> -f   |  crash test: sudo systemctl kill -s SIGKILL fraudguard-<name>"
