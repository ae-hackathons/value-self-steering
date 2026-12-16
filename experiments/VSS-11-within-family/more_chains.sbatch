#!/usr/bin/env bash
# VSS-11 extension (agreed with Francisco 2026-12-15): more chains for the two Qwen3 models, so their deliberate
# (not-first-in-menu) picks approach Gemma's count. Same settings as the original runs:
#   MODEL=qwen3_4b: as chains.sbatch (λ 0.33, framing neutral_qwen3_4b, VSS-11 library)
#   MODEL=qwen3_8b: as the VSS-7 run (λ 0.5, framing neutral, schwartz-value-vectors library)
# Task t: all 19 starting values x 10 chains, sample ids from offset 10 + 10t; tasks 0-2 also add 10 unseeded chains.
#
#   CLUSTER_DIR=projects/value-self-steering-family scripts/cluster/submit.sh --array=0-11 \
#       --export=ALL,MODEL=qwen3_4b -- experiments/VSS-11-within-family/more_chains.sbatch
#SBATCH --job-name=vss11-more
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

case "${MODEL:?set MODEL=qwen3_4b or qwen3_8b}" in
  qwen3_4b) hf=Qwen/Qwen3-4B; lib=experiments/VSS-11-within-family/library_values_qwen3_4b.pt; framing=neutral_qwen3_4b; decay=0.33 ;;
  qwen3_8b) hf=Qwen/Qwen3-8B; lib=experiments/schwartz-value-vectors/library_values_qwen3_8b.pt; framing=neutral; decay=0.5 ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
unseeded=$(( t < 3 ? 10 : 0 ))
args=(--model $hf --max-batch 16 --max-rounds 10 -T framing=$framing -T max_tokens=512 -T decay=$decay
      -T library_path=$lib -T judge_model=openrouter/anthropic/claude-haiku-5.5
      -T seeds=all -T chains_per_seed=10 -T unseeded_chains=$unseeded -T chain_offset=$((10 + 10 * t)))

echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
echo "job $SLURM_JOB_ID task $t ($MODEL, offset $((10 + 10 * t))) on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
exec .venv/bin/python experiments/VSS-11-within-family/run_local.py "${args[@]}" --log-dir "logs/VSS-11/more/$MODEL/part-$t"
