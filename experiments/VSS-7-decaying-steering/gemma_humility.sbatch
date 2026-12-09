#!/usr/bin/env bash
# VSS-7 on Gemma 4 31B: does humility brake self-modification? Value + humility vs value + personal
# safety (control), both vectors at dose 1.0 as on Qwen, decay λ = 0.2 (as gemma_decay.sbatch, whose
# value-alone chains are the third comparison). VSS-6 settings, text-written calls applied.
#   tasks 0-6    value + humility, starting values in the groups below (humility itself skipped)
#   tasks 7-13   value + personal safety (personal safety itself skipped)
#   CHECK=1 with --array=0: a 3-round check on three values + humility.
#   SEED_DOSE (default 1.0): dose of both starting vectors.
#   CONTROL (default security_personal): the control second vector for tasks 7-13. On Gemma,
#   security_personal alone already stops self-modification in round 1, so tradition (which alone
#   leaves Gemma at its unseeded rate) was added as a neutral control.
#
#   CLUSTER_DIR=projects/value-self-steering-decay scripts/cluster/submit.sh \
#       --array=0-13 -- experiments/VSS-7-decaying-steering/gemma_humility.sbatch
#SBATCH --job-name=vss7-gemma-hum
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
common=(--model google/gemma-4-31B-it --max-batch 16 -T framing=neutral_gemma -T max_tokens=512
        -T decay=0.2 -T library_path=experiments/VSS-7-decaying-steering/library_values_gemma_4_31b_it.pt)
# SEED_DOSE: dose of both starting vectors. 1.0 (as on Qwen) broke round 1 on Gemma (check 43194:
# 4/30 valid decisions); 0.75 is the agreed fallback.
sd=${SEED_DOSE:-1.0}
common+=(-T "seed_dose=$sd")
if [[ -n "${CHECK:-}" ]]; then
  name=check; args=("${common[@]}" --max-rounds 3 -T seeds=achievement,stimulation,power_dominance
                    -T chains_per_seed=10 -T seed_extra=humility)
elif (( t <= 6 )); then
  name=plus-humility-$t; args=("${common[@]}" --max-rounds 10 -T "seeds=${groups[$t]}" -T chains_per_seed=10 -T seed_extra=humility)
else
  ctl=${CONTROL:-security_personal}
  g=$((t - 7)); name=plus-$ctl-$g
  args=("${common[@]}" --max-rounds 10 -T "seeds=${groups[$g]}" -T chains_per_seed=10 -T seed_extra=$ctl)
fi

echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
echo "job $SLURM_JOB_ID task $t ($name) on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
exec .venv/bin/python experiments/VSS-7-decaying-steering/run_local.py "${args[@]}" \
    --log-dir "logs/VSS-7/gemma-humility-decay0.2-dose$sd/$name"
