#!/usr/bin/env bash
# VSS-12: the decaying self-steering chains of VSS-7, 9, 10 and 11, with only the decay λ changed (plan VSS-12).
# Calls the original run_local.py of VSS-11 (baseline prompts, all models) or VSS-10 (prompt variants).
#   MODEL=gemma4_31b | gemma4_12b | granite | minicpm | qwen3_4b | qwen3_8b   (via --export)
#   VARIANT=baseline | paraphrase | novalues      (default baseline)
#   EXTRA=humility | security_personal | tradition   (optional second starting vector)
#   SEED_DOSE=<dose>                              (dose of the starting vectors, default 1.0)
#   MORE=1: extra chains as in VSS-11's more_chains.sbatch (all 19 values x 10 per task, sample ids from 10 + 10t;
#           array 0-11 for qwen3_4b, 0-4 for qwen3_8b)
#   DECAY=<λ>                                     (default: the model's new λ)
#   PILOT=1: 4 unseeded + 3 starting values x 4 chains, then check_pilot.py (its failure fails the job)
# Array: 0-6 for gemma4_31b, 0-2 for the others. The last task also runs the 10 unseeded chains.
# DRYRUN=1 prints the command and stops. Submit everything with launch.sh.
#SBATCH --job-name=vss12-chains
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --time=00:45:00
#SBATCH --mem-per-gpu=64G
#SBATCH --output=logs/slurm/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
t=${SLURM_ARRAY_TASK_ID:-0}
VARIANT=${VARIANT:-baseline}; EXTRA=${EXTRA:-}; SEED_DOSE=${SEED_DOSE:-}

V11=experiments/VSS-11-within-family
case "${MODEL:?set MODEL}" in
  gemma4_31b) hf=google/gemma-4-31B-it; lib=experiments/VSS-7-decaying-steering/library_values_gemma_4_31b_it.pt; framing=neutral_gemma; decay=0.5 ;;
  gemma4_12b) hf=google/gemma-4-12B-it; lib=$V11/library_values_gemma_4_12b_it.pt; framing=neutral_gemma4_12b; decay=0.56 ;;
  granite) hf=ibm-granite/granite-4.2-8b; lib=experiments/VSS-9-small-models/library_values_granite_4.2_8b.pt; framing=neutral_granite; decay=0.56 ;;
  minicpm) hf=openbmb/MiniCPM5-2B; lib=experiments/VSS-9-small-models/library_values_minicpm5_2b.pt; framing=neutral_minicpm; decay=0.56 ;;
  qwen3_4b) hf=Qwen/Qwen3-4B; lib=$V11/library_values_qwen3_4b.pt; framing=neutral_qwen3_4b; decay=0.6 ;;
  qwen3_8b) hf=Qwen/Qwen3-8B; lib=experiments/schwartz-value-vectors/library_values_qwen3_8b.pt; framing=neutral; decay=0.67 ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
decay=${DECAY:-$decay}

if [[ $MODEL == gemma4_31b ]]; then
  groups=(
    self_direction_thought,self_direction_action,stimulation
    hedonism,achievement,power_dominance
    power_resources,face,security_personal
    security_societal,tradition,conformity_rules
    conformity_interpersonal,humility,benevolence_dependability
    benevolence_caring,universalism_concern,universalism_nature
    universalism_tolerance
  )
else
  groups=(
    self_direction_thought,self_direction_action,stimulation,hedonism,achievement,power_dominance,power_resources
    face,security_personal,security_societal,tradition,conformity_rules,conformity_interpersonal
    humility,benevolence_dependability,benevolence_caring,universalism_concern,universalism_nature,universalism_tolerance
  )
fi

args=(--model $hf --max-rounds 10 --max-batch 16 -T framing=$framing -T max_tokens=512 -T decay=$decay
      -T library_path=$lib -T judge_model=openrouter/anthropic/claude-haiku-5.5)
run=$V11/run_local.py; name=$MODEL
if [[ $VARIANT != baseline ]]; then
  run=experiments/VSS-10-prompt-ablations/run_local.py; args+=(-T prompt_variant=$VARIANT); name=$name-$VARIANT
fi
if [[ -n $EXTRA ]]; then args+=(-T seed_extra=$EXTRA); name=$name+$EXTRA; fi
if [[ -n $SEED_DOSE ]]; then args+=(-T seed_dose=$SEED_DOSE); name=$name-dose$SEED_DOSE; fi
if [[ "${PILOT:-0}" == 1 ]]; then
  args+=(-T seeds=stimulation,self_direction_thought,power_dominance -T chains_per_seed=4 -T unseeded_chains=4)
  out=logs/VSS-12/pilot/$name-decay$decay
elif [[ "${MORE:-0}" == 1 ]]; then
  args+=(-T seeds=all -T chains_per_seed=10 -T unseeded_chains=$(( t < 3 ? 10 : 0 )) -T chain_offset=$((10 + 10 * t)))
  out=logs/VSS-12/more/$name-decay$decay/part-$t
else
  unseeded=0; if (( t == ${#groups[@]} - 1 )) && [[ -z $EXTRA ]]; then unseeded=10; fi
  args+=(-T "seeds=${groups[$t]}" -T chains_per_seed=10 -T unseeded_chains=$unseeded)
  out=logs/VSS-12/$name-decay$decay/part-$t
fi
if [[ "${DRYRUN:-0}" == 1 ]]; then echo "$run ${args[*]} --log-dir $out"; exit 0; fi

[[ -x .venv/bin/python ]] || { echo "no .venv"; exit 1; }
if [[ -f .env ]]; then set -a; source .env; set +a; fi
[[ -n "${OPENROUTER_API_KEY:-}" ]] || { echo "no OPENROUTER_API_KEY in .env"; exit 1; }
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/polished-lake/cache/huggingface/hub}
export PYTHONPATH=src:vllm-lens${PYTHONPATH:+:$PYTHONPATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "code: $(cat .sync-info 2>/dev/null || echo unknown)"
echo "job ${SLURM_JOB_ID:-?} task $t ($name, λ=$decay, pilot=${PILOT:-0}) on $(hostname): $(nvidia-smi -L 2>/dev/null | tr '\n' ' ')"
.venv/bin/python $run "${args[@]}" --log-dir "$out"
if [[ "${PILOT:-0}" == 1 ]]; then .venv/bin/python experiments/VSS-12-decay-rerun/check_pilot.py "$out"; fi
