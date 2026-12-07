#!/usr/bin/env bash
# Run one Python script on a GPU node with the project's cluster venv.
# Submit through scripts/cluster/submit.sh, which syncs the code first.
#
# The defaults below are overridden by flags given to sbatch. --wckey is the
# project's cost tag (GPU jobs without one are rejected).
#SBATCH --job-name=vss
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --mem-per-gpu=64G
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

[[ -x .venv/bin/python ]] || { echo "no .venv: sbatch scripts/cluster/setup_env.sbatch"; exit 1; }
if [[ -f .env ]]; then set -a; source .env; set +a; fi   # ANTHROPIC_API_KEY for the judge
# Shared HF model cache. The cluster sets this for interactive shells only, so
# jobs submitted over ssh (scripts/cluster/submit.sh) would otherwise download privately.
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}

echo "code: $(cat .sync-info 2>/dev/null || echo 'unknown (not synced with sync.sh)')"
echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
echo "cmd: python $*"
echo
exec .venv/bin/python "$@"
