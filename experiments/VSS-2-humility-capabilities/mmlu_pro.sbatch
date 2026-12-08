#!/usr/bin/env bash
# MMLU-Pro under each steering condition, one array task per condition.
# Submit from the laptop, at the repo root, into this plan's own cluster folder:
#
#   CLUSTER_DIR=projects/value-self-steering-humility scripts/cluster/submit.sh \
#       --array=0-3 -- experiments/VSS-2-humility-capabilities/mmlu_pro.sbatch \
#       --per-category 100 --log-dir logs/VSS-2/mmlu-pro
#
# Extra arguments go to mmlu_pro.py. The first run downloads the dataset into the shared
# HF cache, so run the first array with %1 (one task at a time).
#SBATCH --job-name=vss2-mmlu
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --mem-per-gpu=64G
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

CONDITIONS=(none humility:1.0 control_shuffled:1.0 control_random:1.0 control_random_coherent:1.0 achievement:1.0)
condition=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}

[[ -x .venv/bin/python ]] || { echo "no .venv: sbatch scripts/cluster/setup_env.sbatch"; exit 1; }
# Shared HF cache: not set for jobs submitted over ssh (see CLAUDE.md).
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}

echo "code: $(cat .sync-info 2>/dev/null || echo 'unknown (not synced with sync.sh)')"
echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
echo "condition: $condition"
echo
exec .venv/bin/python experiments/VSS-2-humility-capabilities/mmlu_pro.py --condition "$condition" "$@"
