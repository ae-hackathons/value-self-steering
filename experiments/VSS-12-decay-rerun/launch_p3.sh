#!/usr/bin/env bash
# VSS-12 priority 3: MiniCPM (own pilot), Gemma 4 31B with a second starting vector, the extra Qwen3 chains (last in
# the queue). Run after launch.sh, with the pilot job ids it printed:
#   experiments/VSS-12-decay-rerun/launch_p3.sh <pilot-gemma31> <pilot-qwen8> <pilot-qwen4>
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CLUSTER_DIR=projects/value-self-steering-decay-rerun
source scripts/cluster/config.sh
S=experiments/VSS-12-decay-rerun/chains.sbatch
g31=${1:?}; q8=${2:?}; q4=${3:?}
scripts/cluster/sync.sh >&2

sub() {  # name, exports, sbatch flags... -> job id
  local name=$1 exports=$2 out id; shift 2
  out=$(ssh "$CLUSTER_HOST" "cd $CLUSTER_DIR && $(printf '%q ' sbatch --wckey="$CLUSTER_WCKEY" --job-name="vss12-$name" --export="ALL,$exports" "$@" $S)")
  id=$(sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p' <<<"$out")
  [[ -n $id ]] || { echo "submission of $name failed: $out" >&2; exit 1; }
  echo "$name $id" >&2; echo "$id"
}
after() { echo "--dependency=afterok:$1 --kill-on-invalid-dep=yes"; }

mini=$(sub pilot-minicpm MODEL=minicpm,PILOT=1 --time=00:30:00)
sub minicpm MODEL=minicpm --array=0-2 --time=00:30:00 $(after "$mini") >/dev/null
for x in humility security_personal tradition; do
  sub "gemma31-$x" MODEL=gemma4_31b,EXTRA=$x,SEED_DOSE=0.75 --array=0-6 --mem-per-gpu=120G $(after "$g31") >/dev/null
done
sub more-qwen8 MODEL=qwen3_8b,MORE=1 --array=0-4 --time=00:50:00 --nice=1000 $(after "$q8") >/dev/null
sub more-qwen4 MODEL=qwen3_4b,MORE=1 --array=0-11 --time=00:50:00 --nice=1000 $(after "$q4") >/dev/null
