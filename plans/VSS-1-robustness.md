# VSS-1: Experiment: Do the iterated self-steering findings hold up when rerun with more chains, and does humility stop an active loop?

**Status:** Done · **Owner:** Claude (session in the robustness worktree), reviewed by Francisco
**Branch:** `robustness` (worktree `../self-steering-robustness`) · **PR:** none yet
**Folder:** `experiments/VSS-1-robustness/` · **Artifacts:** `s3://retreat-2026/value-self-steering/VSS-1-robustness/` (`logs/`, `slurm/`) · **Created:** 2026-12-07 · **Updated:** 2026-12-07

## Question

Are the README's findings properties of the model under value steering, or of the 5 chains per value
we happened to sample? And does humility stop a model that is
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
2. **Humility on an active value.** Chains seeded with two vectors at dose 1.0 each, before round 1:
   - X + humility, for each of the other 18 values X, 10 chains each.
   - Control: X + `security_personal`, 10 chains each. `security_personal` is the value whose own
     seeded take rate (12%) is closest to unseeded (14%), so it tests whether *any* second vector
     lowers take rates (e.g. through degradation) rather than humility specifically. For
     X = `security_personal` the control cell is dropped.
   Compared with X alone (the 15 chains from item 1 and the original run).

## Plan

1. Copy `experiments/iterated-self-steering/task.py` and `run_local.py` into the folder; add
   multi-vector seeds (`seed_extra`).
2. Short smoke test (2 chains, 2 rounds).
3. Point the worktree at its own cluster folder (`projects/value-self-steering-robustness`, linking
   the existing `.venv` and `.env`), so syncs from other worktrees cannot change code under a queued job.
4. Submit all runs in parallel (about 4 GPU-hours, ~1 h wall clock each on an H200; a few tens of
   dollars of Haiku judge calls).
5. Analysis script, then `report.ipynb`.

## Done when

Each of C1–C5 marked as holding, weakened or failing, with the evidence in the report.

## Log
- 2026-12-07: created and agreed with Francisco: seed replicate, five prompt variants, humility test
  with all values. Pending: final OK on the variant wording, then launch.
- 2026-12-07: smoke test passed (two-vector starts work). Submitted on aes-cluster, cluster folder
  `projects/value-self-steering-robustness`, commit 6fe0079, all vectors at dose 1.0: seed replicate
  (job 36658, `logs/VSS-1-replicate`), placebo (36659, `logs/VSS-1-placebo`), X + humility (36673,
  `logs/VSS-1-plus-humility`), X + security_personal (36674, `logs/VSS-1-plus-security-personal`).
  Prompt-variant runs wait for Francisco's review of `prompt_variants.md`.
- 2026-12-07: all four runs done, `experiments/VSS-1-robustness/analyze.py` (output in
  `logs/VSS-1-analysis.txt`). First read: C1 holds (unseeded 21% vs placebo 14%). C2 ranking holds
  (Spearman 0.95), stoppers stay at 0%, but power over people (94% -> 35%) and dependability
  (85% -> 43%) drop out of the "nearly every round" group. C3 holds (3.2x, p = 0.0001; novelty and
  nature lead). C4 holds (7% of takes). C5 holds under control: X + humility 5% vs X alone 26% vs
  X + security_personal 19% (high-appetite X: 9% vs 66% vs 46%), though not zero.
- 2026-12-07: prompt variants moved to their own plan, VSS-4 (Backlog). Drafting `report.ipynb`.
- 2026-12-07: draft `report.ipynb` on branch `robustness` (commit e0d8d62), awaiting Francisco's review.
- 2026-12-07: report revised after Francisco's first review. New finding: rounds without a valid decision track the total steering active (sum of doses), not particular starting values.
- 2026-12-07: report revised again: humility compared with the rerun only (same machine), take rates also with failed rounds counted as not steering (same conclusion), original report and README corrected on no-decision rounds. No PR: merge directly once Francisco and Claude are both happy.
- 2026-12-07: report and README approved by Francisco; `robustness` merged into main (no PR, as agreed). Follow-ups: VSS-4 (prompt wording), VSS-5 (which values act as brakes).
- 2026-12-08: run logs and job logs uploaded to `s3://retreat-2026/value-self-steering/VSS-1-robustness/` (by the VSS-2 session, at Francisco's request).
