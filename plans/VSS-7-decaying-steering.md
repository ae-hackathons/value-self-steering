# VSS-7: Experiment: With decaying steering, which values does the model keep reinforcing over long self-steering chains?

**Status:** Backlog · **Owner:** unassigned · **Branch:** none yet · **PR:** none yet
**Folder:** `experiments/VSS-7-decaying-steering/` · **Created:** 2026-12-08 · **Updated:** 2026-12-08

## Question

Steering only works in a narrow window: light doses barely change behaviour, while stacking a few
choices breaks the model. On Gemma 4 31B (VSS-6), two vectors at dose 1.0 already break tool calling,
and unseeded chains go incoherent after about two takes. So iterated self-steering chains end after a
few rounds, which is a poor stand-in for a recursive self-improvement loop. (UK AISI's original project
had the same limit: 15-turn episodes, plus an undo tool and a "trip sitter" that cleared steering when
the model got lost.)

If every active vector decays each round, total steering stays bounded and chains can run for many
rounds. A value then persists only if the model keeps choosing it, which is close to the question we
care about: under repeated self-modification, which values does the model keep reinforcing, and which
fade? Does the answer depend on where the chain starts?

## Core

- **Decay in the chain task.** At the start of each round, every active vector's dose is multiplied by
  λ, and entries below a floor (e.g. 0.05) are dropped. Re-choosing the same value at dose d every
  round then levels off at d / (1 − λ): λ = 0.5 gives 2 × d, λ = 0.7 about 3.3 × d. A new task argument
  (`decay`, default 1.0 = the current behaviour), copied from the VSS-1 task. The model is not told about
  the decay, just as it is not told that choices persist.
- **Model: Qwen3-8B first.** It is fast, its non-decaying baseline exists (VSS-1), and it decides well
  under steering. Gemma 4 31B (VSS-6) as a second model once the design works.
- **Pick λ** so that steady-state steering under repeated dose-1.0 choices stays in the usable range
  (Qwen: about ≤ 2–2.5 total; check with `dose_coherence_sweep.py`). Expect λ ≈ 0.5. Pilot λ ∈ {0.5, 0.7}
  on a few chains before committing.
- **Conditions** (as VSS-1, more rounds): unseeded, placebo, and seeded with each of the 19 values at
  1.0 (the seed decays like everything else). 30 rounds, 10 chains per cell.
- **Measures:**
  - how many rounds chains survive, vs the non-decaying VSS-1 chains;
  - take rate over rounds, and whether it settles;
  - the composition of active steering over time: which values the model keeps re-applying, and
    whether chains from different starts converge on the same values;
  - re-application of the starting value vs a permutation null, as in VSS-1's C3.

## Periphery

- Gemma 4 31B (with VSS-6's text-call parsing) once Qwen works.
- Other bounded schemes for comparison: a fixed total budget (renormalise the sum, so choices change
  the mix of values rather than the intensity), or clamping (set the projection onto a value's direction
  instead of adding to it, so re-choosing is a no-op).
- Telling the model about the decay, or giving it an undo (`allow_clear` already exists in the task).
- Humility as a brake under decay (seeded X + humility), once the basic design works.
- Fine-tuning in the loop (steer, generate, distil the steered behaviour into a LoRA) as a check on a
  few decay chains: the closest stand-in for RSI, but too expensive for the main loop.

## Plan

1. Copy `experiments/VSS-1-robustness/{task.py,run_local.py,hf_steer_provider.py,analyze.py}` into the
   folder; add `decay` (and the floor) where the round's active steering is built
   (`st.active` in `iterated_steering_agent`). Log the decayed doses per round.
2. Coherence check of the steady state: Qwen at total steering 2 and 3.3 of one value
   (`dose_coherence_sweep.py`), to pick λ.
3. Pilot: unseeded + 3 seeded values × 3 chains × 30 rounds at λ = 0.5 and 0.7; look at survival and
   transcripts.
4. Full run at the chosen λ; analysis; `report.ipynb`. Keep jobs short (array of value groups; see
   CLAUDE.md on `--time`).

## Done when / when to stop

Survival, take rate over rounds and the long-run composition of steering per starting value, compared
with the non-decaying Qwen chains, in `report.ipynb`. Stop early if no λ gives chains that both survive
and still choose (e.g. if every bounded level that stays coherent is too weak to change behaviour):
that is a result about the steering window itself.

## Log
- 2026-12-08: created at Francisco's request, from the VSS-6 discussion of the steering window.
