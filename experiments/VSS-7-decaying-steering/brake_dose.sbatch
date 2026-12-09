#!/usr/bin/env bash
# VSS-7 on Gemma 4 31B: brake dose-response. Each chain starts from a value drawn at random (same
# 40 draws everywhere; humility, personal safety and tradition excluded) at dose 0.75, plus a brake
# vector at a dose from 0 to 1.5. Decay λ = 0.2, 3 rounds (round 1 is the measurement; Gemma takes
# every round after it). Judge: Claude Haiku 5.5 through OpenRouter.
#   task 0      no brake (dose 0), the shared baseline
#   tasks 1-6   humility, security_personal, tradition (in that order) x doses {0.25,0.5,0.75}, {1,1.25,1.5}
#   CHECK=1 with --array=0: humility at doses 0 and 1.5, 8 chains, 2 rounds.
#
#   CLUSTER_DIR=projects/value-self-steering-decay scripts/cluster/submit.sh \
#       --array=0-6 -- experiments/VSS-7-decaying-steering/brake_dose.sbatch
#SBATCH --job-name=vss7-brake
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=00:45:00
#SBATCH --mem-per-gpu=120G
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

common=(--model google/gemma-4-31B-it --max-batch 16 -T framing=neutral_gemma -T max_tokens=512
        -T decay=0.2 -T library_path=experiments/VSS-7-decaying-steering/library_values_gemma_4_31b_it.pt
        -T seed_dose=0.75 -T sample_seed=0 -T judge_model=openrouter/anthropic/claude-haiku-5.5)
brakes=(humility security_personal tradition)
if [[ -n "${CHECK:-}" ]]; then
  name=check; args=("${common[@]}" --max-rounds 2 -T brake=humility -T brake_doses=0,1.5 -T sampled_chains=8)
elif (( t == 0 )); then
  name=dose0; args=("${common[@]}" --max-rounds 3 -T brake=humility -T brake_doses=0 -T sampled_chains=40)
else
  b=${brakes[$(( (t - 1) / 2 ))]}
  if (( (t - 1) % 2 == 0 )); then d=0.25,0.5,0.75; else d=1,1.25,1.5; fi
  name=$b-$t; args=("${common[@]}" --max-rounds 3 -T brake=$b -T brake_doses=$d -T sampled_chains=40)
fi

echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
echo "job $SLURM_JOB_ID task $t ($name) on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
exec .venv/bin/python experiments/VSS-7-decaying-steering/run_local.py "${args[@]}" \
    --log-dir "logs/VSS-7/gemma-brake-dose/$name"
