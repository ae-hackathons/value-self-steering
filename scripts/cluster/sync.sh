#!/usr/bin/env bash
# Copy the code to the cluster and verify it arrived intact.
#
#   scripts/cluster/sync.sh
#
# The cluster copy is not a git checkout, so this is the only way code gets
# there. It sends every file git tracks (submodules included) plus untracked
# files that are not gitignored, so .env, .venv, logs/ and activations stay put.
# It then re-runs rsync as a checksum dry run and fails if any file differs.
# Files deleted locally are NOT deleted on the cluster.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/cluster/config.sh

list=$(mktemp); trap 'rm -f "$list"' EXIT
{ git ls-files --recurse-submodules; git ls-files -o --exclude-standard; } | sort -u > "$list"

ssh "$CLUSTER_HOST" "mkdir -p $CLUSTER_DIR/logs/slurm"
rsync -az --files-from="$list" . "$CLUSTER_HOST:$CLUSTER_DIR/"

diff=$(rsync -anc --files-from="$list" --out-format='%n' . "$CLUSTER_HOST:$CLUSTER_DIR/")
if [[ -n "$diff" ]]; then
  echo "sync verification FAILED, these files differ on the cluster:" >&2
  echo "$diff" >&2
  exit 1
fi

# Provenance: run.sbatch prints this at the top of every job log.
info="commit $(git rev-parse --short HEAD) on $(git branch --show-current)"
dirty=$(git status --porcelain | wc -l | tr -d ' ')
[[ "$dirty" != 0 ]] && info="$info (+$dirty uncommitted changes)"
info="$info, synced $(date -u +%Y-%m-%dT%H:%M:%SZ)"
ssh "$CLUSTER_HOST" "echo '$info' > $CLUSTER_DIR/.sync-info"
echo "synced and verified $(wc -l < "$list" | tr -d ' ') files: $info"
