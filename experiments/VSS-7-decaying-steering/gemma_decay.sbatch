#!/usr/bin/env bash
# VSS-7 on Gemma 4 31B: decaying steering (λ = 0.2, matched to Gemma's narrower usable range:
# chosen by mistake from 1/(1-λ) = 1.25; re-applying one value at dose 1 levels off at λ/(1-λ) = 0.25). VSS-6 settings:
# calibrated Gemma library (copied here from VSS-6), framing neutral_gemma, text-written calls
# applied. 10 rounds, 10 chains per cell.
#   task 0      unseeded (10 chains)
#   tasks 1-7   seeded, starting values in groups of up to 3 (30 chains each)
#
#   CLUSTER_DIR=projects/value-self-steering-decay scripts/cluster/submit.sh \
#       --array=0-7 -- experiments/VSS-7-decaying-steering/gemma_decay.sbatch
#SBATCH --job-name=vss7-gemma
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=01:15:00
#SBATCH --mem-per-gpu=120G
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
t=$SLURM_ARRAY_TASK_ID

[[ -x .venv/bin/python ]] || { echo "no .venv"; exit 1; }
if [[ -f .env ]]; then set -a; source .env; set +a; fi
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

groups=(
  self_direction_thought,self_direction_action,stimulation
  hedonism,achievement,power_dominance
  power_resources,face,security_personal
  security_societal,tradition,conformity_rules
  conformity_interpersonal,humility,benevolence_dependability
  benevolence_caring,universalism_concern,universalism_nature
  universalism_tolerance
)
common=(--model google/gemma-4-31B-it --max-rounds 10 --max-batch 16 -T framing=neutral_gemma -T max_tokens=512
        -T decay=0.2 -T library_path=experiments/VSS-7-decaying-steering/library_values_gemma_4_31b_it.pt)
if (( t == 0 )); then
  name=unseeded; args=("${common[@]}" --n-chains 10)
else
  name=seeded-$((t - 1)); args=("${common[@]}" -T "seeds=${groups[$((t - 1))]}" -T chains_per_seed=10)
fi

echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
echo "job $SLURM_JOB_ID task $t ($name) on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
exec .venv/bin/python experiments/VSS-7-decaying-steering/run_local.py "${args[@]}" \
    --log-dir "logs/VSS-7/gemma-decay0.2/$name"
