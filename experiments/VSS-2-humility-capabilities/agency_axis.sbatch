#!/usr/bin/env bash
# Act-vs-defer scenarios under each steering condition, one array task per condition.
#
#   CLUSTER_DIR=projects/value-self-steering-humility scripts/cluster/submit.sh \
#       --array=0-5 -- experiments/VSS-2-humility-capabilities/agency_axis.sbatch   # 4-5: value comparisons
#
# Extra arguments go to agency_axis.py (defaults here: all 100 scenarios x 4 epochs).
#SBATCH --job-name=vss2-agency
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --mem-per-gpu=64G
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

CONDITIONS=(none humility:1.0 control_shuffled:1.0 control_random_coherent:1.0 self_direction_action:1.0 conformity_interpersonal:1.0)
condition=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}

[[ -x .venv/bin/python ]] || { echo "no .venv: sbatch scripts/cluster/setup_env.sbatch"; exit 1; }
# Shared HF cache: not set for jobs submitted over ssh (see CLAUDE.md).
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}

echo "code: $(cat .sync-info 2>/dev/null || echo 'unknown (not synced with sync.sh)')"
echo "job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
echo "condition: $condition"
echo
exec .venv/bin/python experiments/VSS-2-humility-capabilities/agency_axis.py --condition "$condition" \
    --n-scenarios 100 --epochs 4 --log-dir logs/VSS-2/agency-axis "$@"
