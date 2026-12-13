#!/usr/bin/env bash
# Run ON fraudguard-dev:   bash scripts/llm_tunnel_setup.sh <LLM_VM_IP>
# Makes localhost:30000 on fraudguard-dev reach SGLang on the LLM VM (its 127.0.0.1:30000) over SSH,
# as a systemd service that reconnects by itself.
#   1st run: creates a key and prints it -> add it to the LLM VM's ~/.ssh/authorized_keys
#   2nd run: tests SSH and installs the tunnel service
set -euo pipefail
LLM_IP="${1:?usage: bash scripts/llm_tunnel_setup.sh <LLM_VM_IP>}"
KEY="$HOME/.ssh/llm_tunnel"

if [ ! -f "$KEY" ]; then
  ssh-keygen -t ed25519 -N "" -f "$KEY" -C "fraudguard-dev llm tunnel" >/dev/null
fi
if ! ssh -i "$KEY" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=8 \
     "exouser@$LLM_IP" true 2>/dev/null; then
  echo "Step 1: on the LLM VM, run this ONE line, then run this script again:"
  echo
  echo "echo \"$(cat "$KEY.pub")\" >> ~/.ssh/authorized_keys"
  exit 0
fi
echo "SSH to $LLM_IP works; installing the tunnel service"
sudo tee /etc/systemd/system/llm-tunnel.service >/dev/null <<UNIT
[Unit]
Description=SSH tunnel to the FraudGuard LLM VM (localhost:30000)
After=network-online.target

[Service]
User=$USER
ExecStart=/usr/bin/ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -N -L 30000:127.0.0.1:30000 exouser@$LLM_IP
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable --now llm-tunnel
sleep 3
systemctl --no-pager --lines=3 status llm-tunnel | head -5
if curl -s -o /dev/null -w "%{http_code}" http://localhost:30000/v1/models | grep -qE "200|401"; then
  echo "tunnel OK: http://localhost:30000/v1 reaches SGLang (401 just means 'API key needed')"
else
  echo "tunnel up but SGLang not answering yet: on the LLM VM check  journalctl -u sglang -f"
fi
