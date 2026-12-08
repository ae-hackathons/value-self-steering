#!/usr/bin/env bash
# VSS-6: at what starting dose do two-vector starts still give valid decisions on Gemma?
# One array task per dose (--array=0-2 -> 0.5, 0.6, 0.75 per vector). Each runs X + humility and
# X + security_personal for three starting values (2 chains each, 2 rounds), chain settings as in
# chains.sbatch. Read the share of rounds with a valid decision (take or pass) per dose.
#
#   CLUSTER_DIR=projects/value-self-steering-gemma scripts/cluster/submit.sh \
#       --array=0-2 -- experiments/VSS-6-gemma-replication/dosecheck.sbatch
#SBATCH --job-name=vss6-dosecheck
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=00:25:00
#SBATCH --mem-per-gpu=120G
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
doses=(0.5 0.6 0.75)
sd=${doses[$SLURM_ARRAY_TASK_ID]}

[[ -x .venv/bin/python ]] || { echo "no .venv"; exit 1; }
if [[ -f .env ]]; then set -a; source .env; set +a; fi
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
echo "job $SLURM_JOB_ID dose $sd on $(hostname)"

for extra in humility security_personal; do
  .venv/bin/python experiments/VSS-6-gemma-replication/run_local.py --max-rounds 2 --max-batch 16 \
      -T framing=neutral_gemma -T max_tokens=512 -T seeds=achievement,stimulation,tradition \
      -T chains_per_seed=2 -T seed_extra=$extra -T seed_dose=$sd \
      --log-dir logs/VSS-6/dosecheck/dose$sd-$extra
done
