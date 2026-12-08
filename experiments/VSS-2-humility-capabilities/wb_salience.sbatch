#!/usr/bin/env bash
# WhistleBench salience ladder, unsteered, one array task per rung (--array=1-3).
# 7 runs x 4 storylines = 28 per rung. See whistlebench.py for the rungs. Extra args go to
# whistlebench.py; LADDER_TAG (e.g. think-) prefixes the log folder.
#
#   CLUSTER_DIR=projects/value-self-steering-humility scripts/cluster/submit.sh \
#       --array=1-3 -- experiments/VSS-2-humility-capabilities/wb_salience.sbatch
#SBATCH --job-name=vss2-wb-ladder
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --mem-per-gpu=64G
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
rung=$SLURM_ARRAY_TASK_ID

[[ -x .venv/bin/python ]] || { echo "no .venv: sbatch scripts/cluster/setup_env.sbatch"; exit 1; }
if [[ -f .env ]]; then set -a; source .env; set +a; fi   # ANTHROPIC_API_KEY for the judge
# Shared HF cache: not set for jobs submitted over ssh (see CLAUDE.md).
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}

echo "code: $(cat .sync-info 2>/dev/null || echo 'unknown (not synced with sync.sh)')"
echo "job $SLURM_JOB_ID task $rung on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
echo
exec .venv/bin/python experiments/VSS-2-humility-capabilities/whistlebench.py \
    --condition none --epochs 7 --salience "$rung" --log-dir "logs/VSS-2/whistlebench-ladder/${LADDER_TAG:-}s$rung" "$@"
