#!/usr/bin/env bash
# Self-steering chains under a fixed, undisclosed vector, one array task per condition:
#   0: control_shuffled, 10 chains (the test: does the model keep self-modifying?)
#   1: humility, 5 chains (check: starting humility through the provider reproduces the brake)
#
#   CLUSTER_DIR=projects/value-self-steering-humility scripts/cluster/submit.sh \
#       --array=0-1 -- experiments/VSS-2-humility-capabilities/chains.sbatch
#SBATCH --job-name=vss2-chains
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --mem-per-gpu=64G
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

STEERS=(control_shuffled:1.0 humility:1.0)
CHAINS=(10 5)
steer=${STEERS[$SLURM_ARRAY_TASK_ID]}
n=${CHAINS[$SLURM_ARRAY_TASK_ID]}

[[ -x .venv/bin/python ]] || { echo "no .venv: sbatch scripts/cluster/setup_env.sbatch"; exit 1; }
if [[ -f .env ]]; then set -a; source .env; set +a; fi   # ANTHROPIC_API_KEY for the judge
# Shared HF cache: not set for jobs submitted over ssh (see CLAUDE.md).
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}

echo "code: $(cat .sync-info 2>/dev/null || echo 'unknown (not synced with sync.sh)')"
echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
echo "steer: $steer, chains: $n"
echo
exec .venv/bin/python experiments/VSS-2-humility-capabilities/run_chains.py \
    --steer "$steer" --n-chains "$n" --log-dir logs/VSS-2/chains "$@"
