#!/usr/bin/env bash
# Chat with value-steered Qwen3-8B from the laptop. Run from the repo root:
#
#   experiments/VSS-2-humility-capabilities/chat/chat.sh          # then open http://localhost:8766
#
# Submits the serving job if none is running (1 h limit), waits for the model, opens an ssh tunnel to the
# compute node, and starts the local app. Ctrl+C stops the app, the tunnel and the serving job
# (KEEP_SERVER=1 keeps the job). Adapted from the EA-1 saint project's chat/chat.sh.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CLUSTER_DIR=${CLUSTER_DIR:-projects/value-self-steering-humility}
source scripts/cluster/config.sh
E=experiments/VSS-2-humility-capabilities
LOCAL=${LOCAL_PORT:-8765}

if [[ -z "$(ssh "$CLUSTER_HOST" 'squeue --me -h -n vss2-chat -o %i')" ]]; then
  ssh "$CLUSTER_HOST" "rm -f $CLUSTER_DIR/logs/VSS-2/chat/endpoint"
  scripts/cluster/submit.sh -- $E/chat/serve.sbatch
fi
echo "waiting for the model on the cluster (a couple of minutes after the job starts)…"
until ep=$(ssh "$CLUSTER_HOST" "cat $CLUSTER_DIR/logs/VSS-2/chat/endpoint 2>/dev/null") && [[ -n "$ep" ]] && \
      read -r node port key <<<"$ep" && \
      ssh "$CLUSTER_HOST" "curl -sf -H 'Authorization: Bearer $key' http://$node:$port/v1/models >/dev/null"; do
  sleep 15
done
echo "model up on $node:$port"
# The gateway only forwards to the login node itself, so hop through the login node's own sshd.
user=$(ssh "$CLUSTER_HOST" whoami)
# Keepalives make a dead tunnel exit (e.g. after the laptop's network drops); the loop then reopens it.
while true; do
  ssh -o HostKeyAlias=aes-login -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=15 \
      -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -J "$CLUSTER_HOST" \
      -N -L "$LOCAL:$node:$port" "$user@localhost" 2>/dev/null
  sleep 5
done &
tunnel=$!
# Quitting also cancels the serving job, so its GPU is freed (KEEP_SERVER=1 keeps it running for next time).
trap 'kill $tunnel 2>/dev/null; pkill -f "$LOCAL:$node:$port" 2>/dev/null;
      [[ ${KEEP_SERVER:-0} == 1 ]] || { ssh "$CLUSTER_HOST" scancel --name=vss2-chat && echo "cancelled the serving job"; }' EXIT
sleep 2
open "http://localhost:8766" 2>/dev/null || true
python3 $E/chat/server.py --upstream "http://localhost:$LOCAL" --key "$key"
