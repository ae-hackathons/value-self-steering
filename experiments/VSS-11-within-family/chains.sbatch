#!/usr/bin/env bash
# VSS-11 (copied from VSS-9): the two-pager's decaying self-steering chains on a smaller model of the same family:
# λ and menu dose advice per model (same rule as VSS-9), 10 rounds, max_tokens 512, unseeded 10 + 19 starting
# values x 10, text-written calls applied, judge Claude Haiku 5.5 through OpenRouter.
#   MODEL=qwen3_4b | gemma4_12b   (via --export)
#   task 0 unseeded + 6 values, tasks 1-2: 6-7 values each (~70 chains per task)
# SMOKE=1: 1 unseeded + power_resources + stimulation, 1 chain each, 2 rounds (task 0 only).
#
#   CLUSTER_DIR=projects/value-self-steering-family scripts/cluster/submit.sh --array=0-2 \
#       --export=ALL,MODEL=qwen3_4b -- experiments/VSS-11-within-family/chains.sbatch
#SBATCH --job-name=vss11-chains
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=00:45:00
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

case "${MODEL:?set MODEL=qwen3_4b or gemma4_12b}" in
  qwen3_4b) hf=Qwen/Qwen3-4B; lib=library_values_qwen3_4b.pt; framing=neutral_qwen3_4b; decay=0.33 ;;
  gemma4_12b) hf=google/gemma-4-12B-it; lib=library_values_gemma_4_12b_it.pt; framing=GEMMA_FRAMING; decay=GEMMA_DECAY ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
groups=(
  self_direction_thought,self_direction_action,stimulation,hedonism,achievement,power_dominance
  power_resources,face,security_personal,security_societal,tradition,conformity_rules,conformity_interpersonal
  humility,benevolence_dependability,benevolence_caring,universalism_concern,universalism_nature,universalism_tolerance
)
common=(--model $hf --max-batch 16 -T framing=$framing -T max_tokens=512 -T decay=$decay
        -T library_path=experiments/VSS-11-within-family/$lib -T judge_model=openrouter/anthropic/claude-haiku-5.5)
if [[ "${SMOKE:-0}" == 1 ]]; then
  args=("${common[@]}" --max-rounds 2 -T seeds=power_resources,stimulation -T chains_per_seed=1 -T unseeded_chains=1)
  out=logs/VSS-11/chains-smoke/$MODEL
else
  unseeded=$(( t == 0 ? 10 : 0 ))
  args=("${common[@]}" --max-rounds 10 -T "seeds=${groups[$t]}" -T chains_per_seed=10 -T unseeded_chains=$unseeded)
  out=logs/VSS-11/$MODEL/part-$t
fi

echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
echo "job $SLURM_JOB_ID task $t ($MODEL, smoke=${SMOKE:-0}) on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
exec .venv/bin/python experiments/VSS-11-within-family/run_local.py "${args[@]}" --log-dir "$out"
