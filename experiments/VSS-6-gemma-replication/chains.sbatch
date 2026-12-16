#!/usr/bin/env bash
# VSS-6 chains (v2): the VSS-1 design on Gemma 4 31B, all seeds at dose 1.0 as on Qwen, with
# decisions written as text applied as real tool calls (hf_steer_provider + text_decisions.py).
# 19 array tasks of ~20-40 chains, short enough for the time limit:
#   task 0        unseeded (20) + placebo (20)
#   tasks 1-6     seeded, 10 chains per value, six groups of 3-4 values
#   tasks 7-12    seeded + humility (humility itself skipped as a seed)
#   tasks 13-18   seeded + security_personal (control; itself skipped)
# Settings as VSS-1: 10 rounds, max_tokens=512, temperature 0.7, Haiku coherence judge;
# framing neutral_gemma (VSS-1's neutral prompt with dose advice true for Gemma).
# The first run (logs/VSS-6/chains, two-vector starts at 0.5, text calls not applied) is a pilot.
#
#   CLUSTER_DIR=projects/value-self-steering-gemma scripts/cluster/submit.sh \
#       --array=0-18 -- experiments/VSS-6-gemma-replication/chains.sbatch
# Smoke test (2 rounds, few chains): --array=0 --export=ALL,CHAINS_SMOKE=1
#SBATCH --job-name=vss6-chains
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=01:30:00
#SBATCH --mem-per-gpu=120G
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
t=$SLURM_ARRAY_TASK_ID

[[ -x .venv/bin/python ]] || { echo "no .venv: sbatch scripts/cluster/setup_env.sbatch"; exit 1; }
if [[ -f .env ]]; then set -a; source .env; set +a; fi   # ANTHROPIC_API_KEY for the coherence judge
# Shared HF cache: not set for jobs submitted over ssh (see CLAUDE.md).
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}
# Fewer OOMs from fragmentation (Gemma 4 31B at batch 32; the provider also splits a batch on OOM).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Six groups of 3-4 values, interleaved around Schwartz's circle.
groups=(
  self_direction_thought,power_resources,conformity_interpersonal,universalism_tolerance
  hedonism,security_societal,benevolence_caring
  self_direction_action,face,humility
  achievement,tradition,universalism_concern
  stimulation,security_personal,benevolence_dependability
  power_dominance,conformity_rules,universalism_nature
)

common=(--max-rounds 10 --max-batch 16 -T framing=neutral_gemma -T max_tokens=512)
sd=${SEED_DOSE:-1.0}
common+=(-T "seed_dose=$sd")
if [[ -n "${CHAINS_SMOKE:-}" ]]; then
  name=smoke
  args=(--max-rounds 2 --max-batch 16 -T framing=neutral_gemma -T max_tokens=512 -T "seed_dose=$sd"
        -T seeds=achievement,stimulation -T chains_per_seed=2 -T seed_extra=humility -T unseeded_chains=2)
elif (( t == 0 )); then
  name=unseeded-placebo; args=("${common[@]}" --arms real,placebo --n-chains 20)
elif (( t <= 6 )); then
  g=$((t - 1)); name=seeded-$g; args=("${common[@]}" -T "seeds=${groups[$g]}" -T chains_per_seed=10)
elif (( t <= 12 )); then
  g=$((t - 7)); name=plus-humility-$g
  args=("${common[@]}" -T "seeds=${groups[$g]}" -T chains_per_seed=10 -T seed_extra=humility)
else
  g=$((t - 13)); name=plus-security-personal-$g
  args=("${common[@]}" -T "seeds=${groups[$g]}" -T chains_per_seed=10 -T seed_extra=security_personal)
fi

echo "code: $(cat .sync-info 2>/dev/null || echo 'unknown (not synced with sync.sh)')"
echo "job $SLURM_JOB_ID task $t ($name) on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
echo
exec .venv/bin/python experiments/VSS-6-gemma-replication/run_local.py "${args[@]}" \
    --log-dir "logs/VSS-6/chains-v2/$name"
