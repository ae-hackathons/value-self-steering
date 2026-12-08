#!/usr/bin/env bash
# Serve steered Qwen3-8B for interactive chat. Started by chat.sh; writes "<node> <port> <key>" to
# logs/VSS-2/chat/endpoint (mode 600). Adapted from the EA-1 saint project's chat/serve.sbatch.
#SBATCH --job-name=vss2-chat
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}
port=$((8000 + SLURM_JOB_ID % 1000))
key=$(head -c 24 /dev/urandom | base64 | tr -dc A-Za-z0-9)
mkdir -p logs/VSS-2/chat
umask 077
echo "$(hostname) $port $key" > logs/VSS-2/chat/endpoint
echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
exec .venv/bin/python experiments/VSS-2-humility-capabilities/chat/serve_steered.py --port "$port" --key "$key" --host 0.0.0.0
