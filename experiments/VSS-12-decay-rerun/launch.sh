#!/usr/bin/env bash
# VSS-12: submit the pilots, then every full run behind its own model's pilot. Run from the laptop, in this worktree.
#   experiments/VSS-12-decay-rerun/launch.sh
# A failed pilot cancels the runs behind it. Prints one "name jobid" line per submission.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export CLUSTER_DIR=projects/value-self-steering-decay-rerun
source scripts/cluster/config.sh
S=experiments/VSS-12-decay-rerun/chains.sbatch

echo "checking the OpenRouter key" >&2
ssh aes-cluster "cd $CLUSTER_DIR && set -a && . ./.env && set +a && printf 'header = \"Authorization: Bearer %s\"\n' \"\$OPENROUTER_API_KEY\" | curl -sf -m 20 -o /dev/null -K - https://openrouter.ai/api/v1/key" \
  || { echo "OpenRouter key missing or rejected: nothing submitted" >&2; exit 1; }

# Sync and verify once (submit.sh would do it before each of the 16 submissions).
scripts/cluster/sync.sh >&2

sub() {  # name, exports, sbatch flags... -> job id
  local name=$1 exports=$2 out id; shift 2
  out=$(ssh "$CLUSTER_HOST" "cd $CLUSTER_DIR && $(printf '%q ' sbatch --wckey="$CLUSTER_WCKEY" --job-name="vss12-$name" --export="ALL,$exports" "$@" $S)")
  id=$(sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p' <<<"$out")
  [[ -n $id ]] || { echo "submission of $name failed: $out" >&2; exit 1; }
  echo "$name $id" >&2; echo "$id"
}
big=(--mem-per-gpu=120G)
after() { echo "--dependency=afterok:$1 --kill-on-invalid-dep=yes"; }

g31=$(sub pilot-gemma31 MODEL=gemma4_31b,PILOT=1 "${big[@]}")
sub pilot-gemma31-056 MODEL=gemma4_31b,PILOT=1,DECAY=0.56 "${big[@]}" >/dev/null
g12=$(sub pilot-gemma12 MODEL=gemma4_12b,PILOT=1)
gra=$(sub pilot-granite MODEL=granite,PILOT=1)
q8=$(sub pilot-qwen8 MODEL=qwen3_8b,PILOT=1)
q4=$(sub pilot-qwen4 MODEL=qwen3_4b,PILOT=1)

# Priority 1, then priority 2.
sub gemma31 MODEL=gemma4_31b --array=0-6 "${big[@]}" $(after "$g31") >/dev/null
sub gemma12 MODEL=gemma4_12b --array=0-2 $(after "$g12") >/dev/null
sub granite MODEL=granite --array=0-2 $(after "$gra") >/dev/null
sub qwen8 MODEL=qwen3_8b --array=0-2 $(after "$q8") >/dev/null
sub qwen8-humility MODEL=qwen3_8b,EXTRA=humility --array=0-2 $(after "$q8") >/dev/null
sub qwen8-safety MODEL=qwen3_8b,EXTRA=security_personal --array=0-2 $(after "$q8") >/dev/null
sub qwen8-para MODEL=qwen3_8b,VARIANT=paraphrase --array=0-2 $(after "$q8") >/dev/null
sub qwen8-novalues MODEL=qwen3_8b,VARIANT=novalues --array=0-2 $(after "$q8") >/dev/null
sub gemma31-para MODEL=gemma4_31b,VARIANT=paraphrase --array=0-6 "${big[@]}" $(after "$g31") >/dev/null
sub qwen4 MODEL=qwen3_4b --array=0-2 $(after "$q4") >/dev/null
