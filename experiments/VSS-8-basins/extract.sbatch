#!/usr/bin/env bash
# CPU-only job: extract chain states from logs on the cluster (see extract_states.py).
#   CLUSTER_DIR=projects/value-self-steering-basins scripts/cluster/submit.sh -- \
#       experiments/VSS-8-basins/extract.sbatch --only gemma-humility,gemma-brake-dose --out logs/VSS-8/states_cluster.parquet
#SBATCH --job-name=vss8-extract
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
exec .venv/bin/python experiments/VSS-8-basins/extract_states.py "$@"
