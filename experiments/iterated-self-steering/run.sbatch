#!/usr/bin/env bash
# Iterated self-steering: real arm + placebo arm on one GPU.
#
# Submit from the repo root on the cluster (after rsyncing the code there):
#   sbatch --wckey=<project-tag> --gpus=1 --time=04:00:00 --mem-per-gpu=64G \
#          --job-name=iter-steer experiments/iterated-self-steering/run.sbatch
#
# Env knobs: MODEL (default Qwen/Qwen3-8B), N_CHAINS (20), MAX_ROUNDS (30),
#            MEMORY (none|transcript), EXTRA_T (extra "-T k=v" flags), ARMS ("real placebo").
# Needs ANTHROPIC_API_KEY in the environment (coherence judge).
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen3-8B}
N_CHAINS=${N_CHAINS:-20}
MAX_ROUNDS=${MAX_ROUNDS:-30}
MEMORY=${MEMORY:-none}
ARMS=${ARMS:-"real placebo"}
EXTRA_T=${EXTRA_T:-}
PORT=$((8000 + SLURM_JOB_ID % 1000))
LOG_DIR=${LOG_DIR:-logs/iterated/${SLURM_JOB_ID}}

: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY (needed by the coherence judge)}"
mkdir -p logs/slurm "$LOG_DIR"

LIB_ARG=""
if [[ "$MODEL" == *32B* ]]; then
  LIB_ARG="-T library_path=src/hackday/drugs/library_qwen3_32b.pt"
fi

uv run vllm serve "$MODEL" --port "$PORT" --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --gpu-memory-utilization 0.90 > "$LOG_DIR/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "Waiting for vllm on port $PORT..."
until curl -fs "http://localhost:$PORT/v1/models" >/dev/null 2>&1; do
  kill -0 $VLLM_PID 2>/dev/null || { echo "vllm died; see $LOG_DIR/vllm.log"; exit 1; }
  sleep 10
done

for ARM in $ARMS; do
  PLACEBO=false; [[ "$ARM" == placebo ]] && PLACEBO=true
  echo "=== arm: $ARM ==="
  uv run inspect eval experiments/iterated-self-steering/task.py@iterated_self_steering \
    --model "vllm-lens/$MODEL" --model-base-url "http://localhost:$PORT/v1" \
    -T n_chains="$N_CHAINS" -T max_rounds="$MAX_ROUNDS" -T memory="$MEMORY" \
    -T placebo="$PLACEBO" $LIB_ARG $EXTRA_T \
    --max-connections 32 --log-dir "$LOG_DIR/$ARM" --display plain
done
