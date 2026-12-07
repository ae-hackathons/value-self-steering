#!/usr/bin/env bash
# Copy results from the cluster to the same path locally (never deletes).
#
#   scripts/cluster/pull.sh logs/value-repair     # one run's logs
#   scripts/cluster/pull.sh                       # all of logs/
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/cluster/config.sh

path=${1:-logs}
path=${path%/}
mkdir -p "$path"
rsync -az --stats "$CLUSTER_HOST:$CLUSTER_DIR/$path/" "$path/"
