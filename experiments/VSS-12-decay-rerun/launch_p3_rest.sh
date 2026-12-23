#!/usr/bin/env bash
# VSS-12: the priority 3 arrays that launch_p3.sh did not reach (SSH connection limit, 2026-12-22). One connection for
# all of them; skips names already submitted. Code must be synced already.
#   launch_p3_rest.sh <pilot-gemma31> <pilot-qwen8> <pilot-qwen4>
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/cluster/config.sh
ssh "$CLUSTER_HOST" bash -s -- "${1:?}" "${2:?}" "${3:?}" "$CLUSTER_WCKEY" <<'R'
set -eu
cd ~/projects/value-self-steering-decay-rerun
S=experiments/VSS-12-decay-rerun/chains.sbatch; W=$4
have=$(squeue --me -h -o %j)
sub() { local n=vss12-$1 e=$2; shift 2
  if grep -qx "$n" <<<"$have"; then echo "$n already queued"; return; fi
  echo "$n $(sbatch --parsable --wckey="$W" --job-name="$n" --export="ALL,$e" --kill-on-invalid-dep=yes "$@" $S)"; }
for x in humility security_personal tradition; do
  sub gemma31-$x MODEL=gemma4_31b,EXTRA=$x,SEED_DOSE=0.75 --array=0-6 --mem-per-gpu=120G --dependency=afterok:$1
done
sub more-qwen8 MODEL=qwen3_8b,MORE=1 --array=0-4 --time=00:50:00 --nice=1000 --dependency=afterok:$2
sub more-qwen4 MODEL=qwen3_4b,MORE=1 --array=0-11 --time=00:50:00 --nice=1000 --dependency=afterok:$3
squeue --me -o "%i %j %T %r"
grep -HE "PILOT|valid|Traceback|call failed" logs/slurm/vss12-* | cut -c1-300 || true
R
