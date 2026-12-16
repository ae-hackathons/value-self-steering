#!/usr/bin/env bash
# VSS-10 on Gemma 4 31B (agreed with Francisco 2026-12-15): the paraphrase variant, otherwise exactly the
# VSS-7 Gemma run it is compared with (copied from VSS-7's gemma_decay.sbatch): λ = 0.2, framing neutral_gemma
# (the paraphrase states the same dose numbers), text-written calls applied, 10 rounds, 10 chains per cell.
# Judge: Claude Haiku 5.5 through OpenRouter (VSS-7 used the Anthropic API; same model).
# SMOKE=1 (task 0 only): 1 unseeded + power_resources + stimulation, 1 chain each, 2 rounds.
#   task 0      unseeded (10 chains)
#   tasks 1-7   seeded, starting values in groups of up to 3 (30 chains each)
#
#   CLUSTER_DIR=projects/value-self-steering-ablations scripts/cluster/submit.sh \
#       --array=0-7 -- experiments/VSS-10-prompt-ablations/gemma_paraphrase.sbatch
#SBATCH --job-name=vss10-gemma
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
[[ -n "${OPENROUTER_API_KEY:-}" ]] || { echo "no OPENROUTER_API_KEY in .env"; exit 1; }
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
        -T decay=0.2 -T library_path=experiments/VSS-10-prompt-ablations/library_values_gemma_4_31b_it.pt
        -T prompt_variant=paraphrase -T judge_model=openrouter/anthropic/claude-haiku-5.5)
if [[ "${SMOKE:-0}" == 1 ]]; then
  name=smoke; args=("${common[@]}" -T seeds=power_resources,stimulation -T chains_per_seed=1 -T unseeded_chains=1)
  args[3]=2   # common[2..3] is --max-rounds 10
elif (( t == 0 )); then
  name=unseeded; args=("${common[@]}" --n-chains 10)
else
  name=seeded-$((t - 1)); args=("${common[@]}" -T "seeds=${groups[$((t - 1))]}" -T chains_per_seed=10)
fi

echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
echo "job $SLURM_JOB_ID task $t ($name) on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
exec .venv/bin/python experiments/VSS-10-prompt-ablations/run_local.py "${args[@]}" \
    --log-dir "logs/VSS-10/gemma-paraphrase/$name"
