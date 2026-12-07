#!/usr/bin/env bash
# Value repair on aes-cluster: one array task per push dose, 1 GPU each,
# HF-transformers steering backend (same code path as the local runs).
#
# From the repo root on the cluster (after rsyncing the code there):
#   sbatch --array=0-3 experiments/value-repair/run.sbatch
#
# Environment (no vLLM needed; build on a compute node, not the login node):
#   uv venv -p 3.12 .venv && VIRTUAL_ENV=.venv uv pip install --no-config -r experiments/value-repair/requirements.txt
# Needs ANTHROPIC_API_KEY (coherence judge): put it in .env at the repo root
# (chmod 600; home dirs are group-readable). Never commit it.
#SBATCH --job-name=value-repair
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --mem-per-gpu=64G
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail

DOSES=(0.5 1 1.5 2)
DOSE=${DOSE:-${DOSES[$SLURM_ARRAY_TASK_ID]}}
# Placebo push (told the value, nothing applied): ARMS=placebo EXTRA="-T disclosures=value"
EXTRA=${EXTRA:-}   # e.g. EXTRA="-T seeds=power_dominance -T chains_per_seed=1" for a smoke test
MAX_ROUNDS=${MAX_ROUNDS:-10}
OUT=${OUT:-logs/value-repair${ARMS:+-$ARMS}/push-${DOSE}}
mkdir -p logs/slurm "$OUT"
test -f .env || { echo "missing .env with ANTHROPIC_API_KEY"; exit 1; }

# Shared HF model cache. The cluster sets this for interactive shells only, so
# jobs submitted over ssh (scripts/cluster/submit.sh) would otherwise download privately.
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
PYTHONPATH=src:vllm-lens .venv/bin/python experiments/value-repair/run_local.py \
  --max-rounds "$MAX_ROUNDS" --max-batch 64 --arms "${ARMS:-real}" --log-dir "$OUT" \
  -T framing=neutral -T max_tokens=512 -T seeds=all -T push_doses="$DOSE" \
  -T chains_per_seed=5 -T disclosures=value,existence \
  -T library_path=experiments/schwartz-value-vectors/library_values_qwen3_8b.pt $EXTRA
nvidia-smi --query-gpu=name,memory.used --format=csv
