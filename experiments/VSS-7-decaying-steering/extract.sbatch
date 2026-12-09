#!/usr/bin/env bash
# CPU-only job: build a round-level table from logs on the cluster (see extract_rounds.py).
#SBATCH --job-name=vss7-extract
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
exec .venv/bin/python experiments/VSS-7-decaying-steering/extract_rounds.py "$@"
