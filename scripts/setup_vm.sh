#!/usr/bin/env bash
# One-time setup for the FraudGuard dev VM (Ubuntu 24.04 on Jetstream2).
# Run from the project folder:  bash scripts/setup_vm.sh
set -euo pipefail

# Jetstream2 images ship a local repo (/software/pkgrep) that apt's sandbox user can't read.
# That makes 'apt-get update' exit with an error even though every other repo updated fine,
# so we warn and continue instead of stopping the script.
sudo apt-get update || echo ">> apt-get update reported errors (expected on Jetstream2 images); continuing"
sudo apt-get install -y python3-venv python3-pip unzip jq

if ! command -v docker >/dev/null 2>&1; then
  echo ">> Installing Docker"
  curl -fsSL https://get.docker.com | sudo sh
fi
sudo usermod -aG docker "$USER"

echo ">> Creating Python virtual environment"
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

mkdir -p state data
[ -f .env ] || cp .env.example .env

echo
echo "Done. Log out and SSH back in once so 'docker' works without sudo."
echo "Then edit .env with your Plaid Sandbox keys."
