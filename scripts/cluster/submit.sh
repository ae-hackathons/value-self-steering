#!/usr/bin/env bash
# Sync the code, then submit a job on the cluster. Run from your laptop.
#
#   scripts/cluster/submit.sh [sbatch flags...] -- <script.py | job.sbatch> [args...]
#
# A .py script runs through scripts/cluster/run.sbatch (1 GPU, 4 h, 64 GB by
# default; any sbatch flag you pass overrides those). An .sbatch file is
# submitted as is. Examples:
#
#   scripts/cluster/submit.sh --job-name=smoke --time=00:30:00 -- \
#       experiments/value-repair/run_local.py --max-rounds 2 -T seeds=power_dominance
#   scripts/cluster/submit.sh --array=0-3 -- experiments/value-repair/run.sbatch
#
# Jobs are tagged with CLUSTER_WCKEY from config.sh unless you pass --wckey.
#
# Then: squeue --me (on the cluster), and scripts/cluster/pull.sh <logs/dir>.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/cluster/config.sh

flags=()
while [[ $# -gt 0 && "$1" != "--" ]]; do flags+=("$1"); shift; done
[[ "${1:-}" == "--" ]] || { sed -n '2,15p' "$0"; exit 2; }
shift
target=${1:?missing script}; shift

# Tag every job with the project's wckey unless one was given explicitly.
[[ " ${flags[*]-} " == *" --wckey"* ]] || flags=("--wckey=$CLUSTER_WCKEY" "${flags[@]+"${flags[@]}"}")

scripts/cluster/sync.sh

if [[ "$target" == *.sbatch ]]; then
  cmd=(sbatch "${flags[@]}" "$target" "$@")
else
  cmd=(sbatch "${flags[@]}" scripts/cluster/run.sbatch "$target" "$@")
fi
ssh "$CLUSTER_HOST" "cd $CLUSTER_DIR && $(printf '%q ' "${cmd[@]}")"
