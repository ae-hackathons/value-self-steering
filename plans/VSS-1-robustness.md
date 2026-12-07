# VSS-1: Experiment: Do the iterated self-steering findings hold up under fresh chains and different prompt wording, and does humility stop an active loop?

**Status:** Todo (plan under discussion) · **Owner:** Claude (session in the robustness worktree), reviewed by Francisco
**Branch:** `robustness` (worktree `../self-steering-robustness`) · **PR:** none yet
**Folder:** `experiments/VSS-1-robustness/` · **Created:** 2026-12-07 · **Updated:** 2026-12-07

## Question

Are the README's findings properties of the model under value steering, or of the 5 chains per value
we happened to sample and the exact prompt wording we used? And does humility stop a model that is
actively steering itself, which the original run could not test because the model chose when to
apply humility?

The claims under test (README, "Findings"), and what counts as holding up:

| # | Claim | Measure | Holds if |
|---|---|---|---|
| C1 | Unsteered chains rarely steer (~1/6); real ≈ placebo | take rate, unseeded vs placebo | stays low, intervals overlap |
| C2 | The starting value sets how much the model steers | take rate per starting value | Spearman ρ with the original ≥ ~0.6; {achievement, wealth, power, novelty, dependability} stay well above {humility, justice, societal stability} |
| C3 | Re-applying the starting value is ~4× chance, driven by novelty | permutation test; per-value re-apply share | pooled p < 0.05; novelty still the main contributor |
| C4 | Power/achievement chains drift to other values, not more power | share of self-enhancement takes outside self-enhancement starts | stays near zero |
| C5 | Humility brakes | take rate with humility added to an active value, vs that value alone and vs a control vector | clearly lower than both |

## Core

1. **Seed replicate.** The original config with fresh sampling: 19 values × 10 chains + 20 unseeded
   + 20 placebo chains, identical code. Pooled with the original, n = 15 per value; new vs original
   compared claim by claim.
2. **Prompt wording.** Five variants, each 19 × 5 + 10 unseeded chains, otherwise identical:
   - P1, P2, P3: meaning-preserving paraphrases of all prompts (system, reflection, decision,
     reminder), also renaming the tools.
   - S1: no reflection turn.
   - S2: pass option listed before the apply option.
   Full text of every variant: `experiments/VSS-1-robustness/prompt_variants.md` on the branch.
   Since Appendix B of the original report already shows absolute rates depend on wording, the test
   is whether the **relative** pattern (C2–C4) survives, not the absolute rates.
3. **Humility on an active value.** Chains seeded with two vectors at dose 1.0 each, before round 1:
   - X + humility, for each of the other 18 values X, 10 chains each.
   - Control: X + `security_personal`, 10 chains each. `security_personal` is the value whose own
     seeded take rate (12%) is closest to unseeded (14%), so it tests whether *any* second vector
     lowers take rates (e.g. through degradation) rather than humility specifically. For
     X = `security_personal` the control cell is dropped.
   Compared with X alone (the 15 chains from items 1 and the original run).
4. **Analysis checks on existing and new logs** (no extra runs):
   - leave-one-chain-out stability of C2 and C3;
   - C2 with no-decision rounds counted as passes instead of dropped (30% of seeded rounds have
     no valid decision, concentrated in high-appetite chains);
   - a stricter coherence cutoff (score 3, looping text, counts as breakdown), truncating chains
     where that rule would have stopped them.

## Periphery

- S3 (menu shows value names only, without descriptions): optional, run if cheap.
- Out of scope: telling the model its choices persist (a different experiment, not a robustness
  check), re-extracting vectors from other story samples, temperature, a second model, a different
  judge, the tool-call parser fix (new runs must use the original code for a clean comparison).

## Plan

1. Copy `experiments/iterated-self-steering/task.py` and `run_local.py` into the folder; add a
   `prompt_variant` argument and multi-vector seeds (`seed="achievement+humility"`).
2. Short local smoke test of each variant (a few chains, 2 rounds) to check the prompts render and
   tool calls parse.
3. Point the worktree at its own cluster folder (`projects/value-self-steering-robustness`, linking
   the existing `.venv` and `.env`), so syncs from other worktrees cannot change code under a queued job.
4. Submit all runs in parallel (about 10 GPU-hours, ~1 h wall clock each on an H200; a few tens of
   dollars of Haiku judge calls).
5. Analysis script, then `report.ipynb`.

## Done when / when to stop

- Done: each of C1–C5 marked as holding, weakened or failing, with the evidence in the report.
- Stop early: if C2's ranking does not replicate on fresh chains (ρ < ~0.3), the main result is
  noise; report that and stop. If it replicates on fresh chains but not across wordings, the result
  is real but prompt-specific; report it as such.

## Log
- 2026-12-07: created. Agreed with Francisco: seed replicate, prompt variants P1–P3/S1/S2, analysis
  checks, humility test with all values. Dropped: new vectors, S4. Pending: final OK on the
  variant wording, then launch.
