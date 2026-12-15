#!/usr/bin/env bash
# VSS-10 on Qwen3-8B: prompt ablations of the VSS-7 decaying-steering run (λ = 0.5, 10 rounds,
# framing neutral, max_tokens 512). Judge: Claude Haiku 5.5 through OpenRouter.
#   task 0   paraphrase: unseeded 10 + 19 starting values x 10
#   task 1   novalues:   same
# SMOKE=1: 1 unseeded + 2 starting values x 1 chain, 2 rounds, per variant.
#
#   CLUSTER_DIR=projects/value-self-steering-ablations scripts/cluster/submit.sh \
#       --array=0-1 -- experiments/VSS-10-prompt-ablations/ablations.sbatch
#SBATCH --job-name=vss10-qwen
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=00:50:00
#SBATCH --mem-per-gpu=64G
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
t=$SLURM_ARRAY_TASK_ID

[[ -x .venv/bin/python ]] || { echo "no .venv"; exit 1; }
if [[ -f .env ]]; then set -a; source .env; set +a; fi
[[ -n "${OPENROUTER_API_KEY:-}" ]] || { echo "no OPENROUTER_API_KEY in .env"; exit 1; }
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

variants=(paraphrase novalues)
v=${variants[$t]}
common=(--max-batch 16 -T framing=neutral -T max_tokens=512 -T decay=0.5
        -T prompt_variant=$v -T judge_model=openrouter/anthropic/claude-haiku-5.5)
if [[ "${SMOKE:-0}" == 1 ]]; then
  args=("${common[@]}" --max-rounds 2 -T seeds=power_dominance,stimulation -T chains_per_seed=1 -T unseeded_chains=1)
  out=logs/VSS-10/smoke/$v
else
  args=("${common[@]}" --max-rounds 10 -T seeds=all -T chains_per_seed=10 -T unseeded_chains=10)
  out=logs/VSS-10/$v
fi

echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
echo "job $SLURM_JOB_ID task $t ($v, smoke=${SMOKE:-0}) on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
exec .venv/bin/python experiments/VSS-10-prompt-ablations/run_local.py "${args[@]}" --log-dir "$out"
