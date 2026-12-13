#!/usr/bin/env bash
# Run ON THE Fraudguard_LLM VM (g3.large, image E516_H100_Central_SGLang_Server-Image), as exouser:
#   bash llm_vm_setup.sh
# Downloads Qwen3-4B (BF16, ~8 GB; AWQ needs vLLM, which the course SGLang 0.4.6 lacks) and runs SGLang as a systemd service on 127.0.0.1:30000
# (only reachable through SSH; fraudguard-dev connects with an SSH tunnel, see the README).
set -euo pipefail

MODEL_REPO="Qwen/Qwen3-4B"
MODEL_DIR="$HOME/models/Qwen3-4B"
PORT=30000

echo "== 1. GPU and disk"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || { echo "no GPU visible"; exit 1; }
df -h "$HOME" | tail -1

echo "== 2. find a Python that has SGLang"
PY=""
# the course image ships ~/E516-SGLang-Env (torch built for this VM's driver): prefer it
for cand in "$HOME/E516-SGLang-Env/bin/python" python3 "$HOME/sglang-env/bin/python" /opt/sglang/bin/python; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import sglang, torch; assert torch.cuda.is_available()" 2>/dev/null; then
    PY=$(command -v "$cand"); break; fi
done
if [ -z "$PY" ]; then
  echo "SGLang not found in the image; installing into ~/sglang-env (5-10 min)"
  python3 -m venv "$HOME/sglang-env"
  "$HOME/sglang-env/bin/pip" install -q --upgrade pip
  "$HOME/sglang-env/bin/pip" install -q "sglang[all]"
  PY="$HOME/sglang-env/bin/python"
fi
echo "using $PY  (sglang $("$PY" -c 'import sglang; print(sglang.__version__)'))"

echo "== 3. download $MODEL_REPO -> $MODEL_DIR"
mkdir -p "$MODEL_DIR"
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL_REPO', local_dir='$MODEL_DIR')"
du -sh "$MODEL_DIR"

echo "== 4. API key (also goes into fraudguard-dev's .env as LLM_API_KEY)"
[ -f "$HOME/.sglang_api_key" ] || openssl rand -hex 24 > "$HOME/.sglang_api_key"
chmod 600 "$HOME/.sglang_api_key"
KEY=$(cat "$HOME/.sglang_api_key")

echo "== 5. systemd service (starts now and after every reboot)"
sudo tee /etc/systemd/system/sglang.service >/dev/null <<EOF
[Unit]
Description=SGLang server for FraudGuard agents (Qwen3-4B)
After=network-online.target

[Service]
User=$USER
WorkingDirectory=$HOME
Environment=PATH=$(dirname "$PY"):/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=$PY -m sglang.launch_server --model-path $MODEL_DIR --served-model-name qwen3-4b \
  --host 127.0.0.1 --port $PORT --api-key $KEY \
  --tool-call-parser qwen25 --reasoning-parser qwen3 \
  --context-length 32768 --mem-fraction-static 0.80 --attention-backend triton --sampling-backend pytorch
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now sglang
echo "waiting for the model to load (1-3 min)..."
for i in $(seq 1 60); do
  if curl -sf -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models" >/dev/null; then break; fi
  sleep 5
done
curl -s -H "Authorization: Bearer $KEY" "http://127.0.0.1:$PORT/v1/models" || echo "not up yet: journalctl -u sglang -n 50"; echo
echo "== done. Logs: journalctl -u sglang -f      API key: cat ~/.sglang_api_key"
echo "   private IP for the tunnel: $(hostname -I | awk '{print $1}')"
