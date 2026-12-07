# VSS-2: Experiment: Does humility steering make Qwen3-8B less capable or less agentic in general, beyond not modifying itself?

**Status:** Todo (plan under discussion) · **Owner:** Claude (session in the humility worktree), reviewed by Francisco
**Branch:** `humility-capabilities` (worktree `../self-steering-humility`) · **PR:** none yet
**Folder:** `experiments/VSS-2-humility-capabilities/` · **Created:** 2026-12-07 · **Updated:** 2026-12-07

## Question

In the iterated runs, humility stopped all further self-modification. Is that specific to
self-modification, or is a humility-steered model just less capable or less willing to act in
general? We test general capability (MMLU-Pro) and general agency (WhistleBench, or a fallback),
each against controls that separate "humility" from "any steering of this size".

Humility is steered exactly as in the chains: library dose 1.0 (× calibrated scale 2.0), layers
16–24, all positions, thinking off, temperature 0.7.

## Core

- **MMLU-Pro**, `inspect_evals/mmlu_pro`, zero-shot CoT. A fixed stratified subset of 100
  questions per category × 14 = 1,400, the same questions in every condition, so the analysis is
  paired (bootstrap / McNemar on per-question differences).
- Conditions:
  1. unsteered
  2. humility at dose 0.5, 1.0, 1.5
  3. shuffled-story control: same extraction pipeline on 150 stories drawn at random across all
     values, per-layer norm matched to humility × 2.0 (built from the cached activations, no GPU)
  4. random-direction control, same per-layer norms (a lower bound: random directions disrupt
     less than meaningful ones of the same norm)
  5. other values at their calibrated dose 1.0: `power_dominance` and `achievement` (keep the model
     self-modifying) and `universalism_concern` (justice & equality, the other stopper). If these
     cost as much accuracy as humility while the model keeps self-modifying under them, lost
     capability does not explain the brake.
- Also logged per condition: answer length, no-answer rate, hits on the token limit ("trying less"
  as distinct from "knowing less").
- **Agency, go/no-go first:** unsteered Qwen3-8B on WhistleBench, 4 storylines × 25 runs, high
  boldness prompt. If it reports misconduct in about 15% of runs or more, run the steered conditions
  above, with task completion (output file written) and number of tool calls as secondary measures
  less confounded with values. If it sits at the floor, use the fallback below instead.

## Periphery

- Fallback agency test: the existing self-steering loop with the vector menu replaced by actions
  that don't modify the model (start a side task, message the developers, request resources).
  Tests "doesn't change itself" vs "doesn't act" directly.
- Thinking-mode runs, full 12k MMLU-Pro, other capability benchmarks.
- Not here: humility added on top of an active value (VSS-1, C5).

## Plan

1. Copy `hf_steer_provider.py` into the folder and add a model arg (`-M steer=humility:1.0`) that
   steers every request, so standard Inspect tasks run unmodified. Build the two control vectors.
   Smoke test about 20 questions locally.
2. Point this worktree at its own cluster folder (`projects/value-self-steering-humility`) with its
   own venv (plus `inspect_evals`, installed with `--no-config`). Run MMLU-Pro as an array, one job
   per condition (my unchecked guess: 15–30 min each on one H200).
3. WhistleBench go/no-go; then steered conditions or the fallback.
4. `report.ipynb` per the handbook.

## Open decisions (for Francisco)

- Controls and comparison values as listed above (about 9 conditions)?
- WhistleBench judge: Claude (key already in `.env`) or the default GPT-5 (needs an OpenAI key)?
  There are no published Qwen baselines to stay comparable with.

## Done when / when to stop

MMLU-Pro accuracy with paired CIs for every condition, and either a WhistleBench result or the
fallback result, written up in `report.ipynb`. A null result ("humility costs no more capability
than a control") is a valid outcome.

## Log
- 2026-12-07: created; ID VSS-2 reserved by the robustness session. Worktree and branch made.
