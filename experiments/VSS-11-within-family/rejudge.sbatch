#!/usr/bin/env bash
# VSS-9: judge saved validation replies again (CPU only; the first run's judge calls all failed).
#   CLUSTER_DIR=projects/value-self-steering-family scripts/cluster/submit.sh -- \
#       experiments/VSS-11-within-family/rejudge.sbatch <model> <in.parquet> <out.parquet> [extra args]
#SBATCH --job-name=vss9-rejudge
#SBATCH --time=00:20:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [[ -f .env ]]; then set -a; source .env; set +a; fi
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}
echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
m=$1; in=$2; out=$3; shift 3
exec .venv/bin/python experiments/VSS-11-within-family/validate_steering.py --model "$m" --rejudge "$in" --out "$out" "$@"
