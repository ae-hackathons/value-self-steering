#!/usr/bin/env bash
# Chat with value-steered Qwen3-8B on the laptop (Apple GPU, ~16 GB). Run from the repo root:
#
#   experiments/VSS-2-humility-capabilities/chat/chat_local.sh     # opens http://localhost:8776
#
# Starts the steering server (model loads in a minute or two), then the chat app. Ctrl+C stops both.
# Needs a venv with torch + transformers: VENV defaults to the main checkout's .venv-local.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
E=experiments/VSS-2-humility-capabilities
MAIN=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
VENV=${VENV:-$MAIN/.venv-local}
PORT=${MODEL_PORT:-8775}   # not 8765/8766: the EA-1 saint chat uses those
APP_PORT=${APP_PORT:-8776}
key=$(head -c 24 /dev/urandom | base64 | tr -dc A-Za-z0-9)

PYTHONPATH=src:vllm-lens "$VENV/bin/python" $E/chat/serve_steered.py --host 127.0.0.1 --port "$PORT" --key "$key" &
model=$!
trap 'kill $model 2>/dev/null' EXIT
echo "loading Qwen3-8B…"
until curl -sf -H "Authorization: Bearer $key" "http://127.0.0.1:$PORT/v1/models" >/dev/null; do
  kill -0 $model 2>/dev/null || { echo "steering server exited"; exit 1; }
  sleep 5
done
( sleep 1; open "http://localhost:$APP_PORT" 2>/dev/null || true ) &
python3 $E/chat/server.py --upstream "http://127.0.0.1:$PORT" --key "$key" --port "$APP_PORT"
