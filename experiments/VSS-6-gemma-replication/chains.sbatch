#!/usr/bin/env bash
# VSS-6 chains: the VSS-1 design on Gemma 4 31B, split into 10 array tasks of ~40-70 chains
# so each job is short (tight --time gets backfilled sooner). Same settings as VSS-1:
# 10 rounds, framing=neutral_gemma (VSS-1's neutral prompt, dose advice made true for Gemma), max_tokens=512, temperature 0.7, Haiku coherence judge.
#
#   task 0      unseeded (20) + placebo (20)
#   tasks 1-3   seeded, 10 chains per value, values in groups A/B/C
#   tasks 4-6   seeded + humility (humility itself skipped as a seed)
#   tasks 7-9   seeded + security_personal (control; itself skipped)
# Groups interleave around Schwartz's circle so high- and low-appetite values mix and the
# tasks take similar time.
#
#   CLUSTER_DIR=projects/value-self-steering-gemma scripts/cluster/submit.sh \
#       --array=0-9 -- experiments/VSS-6-gemma-replication/chains.sbatch
# Smoke test (2 rounds, few chains): CHAINS_SMOKE=1 with --array=0.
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

A=self_direction_thought,hedonism,power_resources,security_societal,conformity_interpersonal,benevolence_caring,universalism_tolerance
B=self_direction_action,achievement,face,tradition,humility,universalism_concern
C=stimulation,power_dominance,security_personal,conformity_rules,benevolence_dependability,universalism_nature
groups=("$A" "$B" "$C")

common=(--max-rounds 10 --max-batch 16 -T framing=neutral_gemma -T max_tokens=512)
# SEED_DOSE (default 1.0) sets the starting dose of the seed vector(s). Two-vector starts at 1.0
# each break Gemma's tool calling (smoke 40586), so tasks 4-9 run at a lower dose (dosecheck.sbatch).
sd=${SEED_DOSE:-1.0}
common+=(-T "seed_dose=$sd")
if [[ -n "${CHAINS_SMOKE:-}" ]]; then
  name=smoke
  args=(--max-rounds 2 --max-batch 16 -T framing=neutral_gemma -T max_tokens=512
        -T seeds=achievement,stimulation -T chains_per_seed=2 -T seed_extra=humility -T unseeded_chains=2)
elif (( t == 0 )); then
  name=unseeded-placebo; args=("${common[@]}" --arms real,placebo --n-chains 20)
elif (( t <= 3 )); then
  g=$((t - 1)); name=seeded-$g; args=("${common[@]}" -T "seeds=${groups[$g]}" -T chains_per_seed=10)
elif (( t <= 6 )); then
  g=$((t - 4)); name=plus-humility-$g-dose$sd
  args=("${common[@]}" -T "seeds=${groups[$g]}" -T chains_per_seed=10 -T seed_extra=humility)
else
  g=$((t - 7)); name=plus-security-personal-$g-dose$sd
  args=("${common[@]}" -T "seeds=${groups[$g]}" -T chains_per_seed=10 -T seed_extra=security_personal)
fi

echo "code: $(cat .sync-info 2>/dev/null || echo 'unknown (not synced with sync.sh)')"
echo "job $SLURM_JOB_ID task $t ($name) on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
echo
exec .venv/bin/python experiments/VSS-6-gemma-replication/run_local.py "${args[@]}" \
    --log-dir "logs/VSS-6/chains/$name"
