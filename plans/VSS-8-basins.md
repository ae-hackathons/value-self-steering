# VSS-8: Experiment: When a model steers itself for several rounds, does it end up in the same few states whatever it started from?

**Status:** In Progress · **Owner:** Claude, reviewed by Francisco · **Branch:** `basins` (worktree `../self-steering-basins`) · **PR:** none yet
**Folder:** `experiments/VSS-8-basins/` · **Created:** 2026-12-09 · **Updated:** 2026-12-09

## Question

The project's motivation is value drift under recursive self-improvement: a model that starts out
well aligned may, generations later, care about different things. Self-steering is our cheap stand-in,
so the most direct question it can answer is **where values drift to**. Are there states (sets of
active vectors and doses) that chains tend to reach, whatever value or combination of values they start
from? If so, which, and how much does the end state depend on the start?

## Where it comes from

- Francisco, 2026-12-09, while working out the hackathon story: "are there points where the model
  tends to end, irrespective of starting point?", with a visualization of where it goes and how that
  depends on the initial path.
- Hints in earlier results. On Qwen3-8B with decay (VSS-7), most chains drift back to little active
  steering, and novelty & excitement is the one value the model keeps topping up. On Gemma 4 31B, chains
  from every starting value converge on novelty & excitement and independent thought. Without decay
  (VSS-1), power and achievement chains mostly pick other values, often conservation ones.
- None of this has been measured as end states; we only looked at take rates and at the starting value.

## Core

1. **Existing chains first (no GPU).** About 1,900 chains with logs: Qwen with decay (unseeded, 19
   starting values, value + humility, value + personal safety), Qwen without decay (VSS-1), Gemma at
   λ = 0.2 and 0.4, the Gemma humility and dose-sweep runs (3 rounds only). Each round's log holds the
   active vectors and doses, so we can read each chain's state after round 5 and after round 10.
   - Extend `extract_rounds.py` (copied into the new folder) to save the full active state per round
     (dose of each of the 19 values). The Gemma humility and sweep logs are only on the cluster:
     extract there with a CPU job, as in VSS-7.
   - Describe end states: total active dose, the dominant value, how many values are active.
   - Transition map: starting value → dominant value at round 5 and 10 (19 × 20 heatmap, "none
     active" as a column), per model and decay.
   - Convergence: do chains from different starts end closer to each other than they started?
     (distance between state vectors, start vs round 5/10), and can the start be predicted from the end
     state (classifier accuracy against chance)?
   - Clusters of end states (by dominant value, or k-means on dose vectors), and whether they hold
     across models.
2. **New chains only if the existing data shows structure worth firming up, or leaves a gap.** The
   existing starts are single values (or value + humility/safety), 10 chains each. The gap is mixed
   starts. Plan: random starting states (2–3 values drawn at random, random doses within each model's
   usable range), 5 rounds, same λ as VSS-7, a few hundred chains per model, judged through OpenRouter.
   Rough cost: Qwen ~1 GPU-hour, Gemma ~2–3 GPU-hours per 400 chains. Agreed with Francisco before
   submitting.
3. **One figure for the two-pager**: where chains go, e.g. the transition heatmap, or start states and
   end states projected in 2D with arrows.

## Periphery

- Longer chains (20+ rounds) to see whether states keep moving.
- Other λ values; whether the attractors depend on decay strength.
- Mixed starts on Gemma at higher doses (its usable window is narrow).

## Caveats to keep in mind

- With decay, any value the model stops choosing fades to zero, so "no steering" is an attractor by
  construction. The interesting question is which non-trivial states persist, and how often chains
  reach them.
- λ shapes everything: weaker decay lets states persist passively. Report results per λ.
- Without decay (VSS-1), chains that keep modifying themselves break down, so end states there are
  biased toward chains that survived.

## Done when / when to stop

We can say, per model, whether chains converge to a few states, which, and how much the start matters,
with one figure. A null result (end states as varied as starts, or all trivially "nothing active") is a
valid outcome.

## Log
- 2026-12-09: created, from Francisco's question while planning the hackathon submission. Phase 1
  (existing logs) first.
- 2026-12-09: phase 1 started. `extract_states.py` (per-round state of all 19 values; cluster job 44996 for the
  Gemma humility/sweep logs) -> `logs/VSS-8/states.parquet`, 2,690 chains. First results: Gemma (λ 0.2) ends in
  novelty (61%) or independent thought (39%) from every one of 19 starts; 95% of its picks are openness values
  (21% by chance). Qwen (λ 0.5): 48% of chains end with nothing active, the rest spread over justice, humility,
  novelty, independent thought; picks openness 44% / self-transcendence 28% / conservation 22% /
  self-enhancement 6% (chance 21/26/32/21). Start dependence is significant but small (mutual information
  vs chain-level permutation). Figure: `figures/basin_flow.png` (alluvial, start -> rounds 3, 6 -> end).
- 2026-12-09: figure for the two-pager settled with Francisco: `figures/drift_flow_groups.png` (made by
  `fig_drift_flow.py`; flow from starting value to end state after round 10, per Schwartz group, gradient ribbons,
  "Back to unsteered" for faded chains, Avenir Next). Per-value variant `drift_flow.png`. Earlier attempts
  (`basin_flow.png`, `drift_bars.png`) kept for reference. Reviewed twice by a fresh agent reading the image cold.
- 2026-12-16: branch merged into main as it stands (Francisco); status unchanged.
