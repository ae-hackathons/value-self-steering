#!/usr/bin/env bash
# VSS-9: download both models once into the shared HF cache (CPU only), before any GPU job uses them.
#   CLUSTER_DIR=projects/value-self-steering-family scripts/cluster/submit.sh -- experiments/VSS-11-within-family/download.sbatch
#SBATCH --job-name=vss9-download
#SBATCH --time=00:40:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
if [[ -f .env ]]; then set -a; source .env; set +a; fi
echo "job $SLURM_JOB_ID on $(hostname), cache $HF_HUB_CACHE"
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["ibm-granite/granite-4.2-8b", "openbmb/MiniCPM5-2B"]:
    p = snapshot_download(m)
    print(m, "->", p, flush=True)
PY
