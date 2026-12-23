# VSS-12: Experiment: Do the decaying self-steering results hold when repeated picks reach the top of the usable dose range?

**Status:** Done · **Owner:** Claude, reviewed by Francisco · **Branch:** `decay-rerun` (worktree `../self-steering-decay-rerun`) · **PR:** none yet
**Folder:** `experiments/VSS-12-decay-rerun/` · **Created:** 2026-12-22 · **Updated:** 2026-12-23

## Question

In VSS-7, 9, 10 and 11 we chose the decay λ with the wrong formula. During a round, repeated picks at dose d level
off at λ·d / (1 − λ), not d / (1 − λ). Steering in later rounds was therefore weaker than planned: the median total
active dose in rounds 5–10 was 0.29 on Gemma 4 31B, against a target of 1.25. Do the results on appetite, picked
values and end states hold when the steering reaches the target?

## Core

- **Only λ changes.** The decay rule, prompts, vectors, dose advice and chain counts stay as in the original runs. The
  jobs call the original, finished code (VSS-11's `run_local.py`; VSS-10's for the prompt variants), so nothing else
  can differ. The judge is Claude Haiku 5.5 through OpenRouter for every run.
- **λ = T / (T + d)**, with T the top of the usable range and d the dose that the model usually picks:

| Model | T | d | λ before | λ now | Repeated picks level off at |
|---|---|---|---|---|---|
| Gemma 4 31B | 1.25 | 1.2 | 0.2 | 0.5 | 1.2 |
| Gemma 4 12B, Granite 4.2 8B, MiniCPM5-2B | 1.25 | 1.0 | 0.2 | 0.56 | 1.27 |
| Qwen3-4B | 1.5 | 1.0 | 0.33 | 0.6 | 1.5 |
| Qwen3-8B | 2 | 1.0 | 0.5 | 0.67 | 2.03 |

- **Priority 0, pilot:** each model at its new λ, plus Gemma 4 31B at 0.56. 16 chains x 10 rounds (4 unseeded, 4 each
  from novelty, independent thought, power over people).
- **Priority 1:** Gemma 4 31B, Gemma 4 12B, Granite: 10 unseeded + 19 starting values x 10 chains.
- **Priority 2:** the same 200 chains for Qwen3-8B, Qwen3-4B, both Qwen3-8B prompt variants and the Gemma 4 31B
  paraphrase; Qwen3-8B with humility and with personal safety added (180 chains each).

- **Priority 3:** MiniCPM (own pilot, 200 chains); Gemma 4 31B with humility, personal safety or tradition added, both
  vectors at 0.75 (180 each); the extra Qwen3 chains of VSS-11 (3,290), last in the queue.

About 23 GPU-hours and 5,990 chains, from the durations of the original runs; judge about $10.

## Plan

1. Pilot jobs. Each ends with `check_pilot.py`, which fails the job unless, over rounds 4–10, at least 90% of rounds have
   a valid decision, mean coherence is at least 3.0 and at least 95% of rounds have a judge score, and at most 10% of
   chains end incoherent.
2. Full runs wait for their own model's pilot (`afterok`) and are cancelled if it fails. Then choose a lower λ.
3. Read pilot transcripts before trusting the full runs.
4. Extract states, compare each run with its original at the lower steering, write `report.ipynb`, and regenerate the
   VSS-8, paper and post figures if the results change.

## Risks

- λ also controls how long starting values last, so differences from the old runs are not due to pick strength alone.
- Gemma 4 31B at λ = 0.4 (median active dose 0.84) already had no valid decision in 7% of rounds 4–10. It may break here.

## Done when / when to stop

We can say, per headline result, whether it holds at the target dose. "The model breaks before it reaches the target" is
a valid outcome.

## Log
- 2026-12-22: created at Francisco's request. Blocked: the OpenRouter key in the cluster `.env` has expired (HTTP 401),
  and the Anthropic key has no quota until 2027-01-01. Nothing submitted.
- 2026-12-22: new OpenRouter key from Francisco, copied to the cluster `.env`; works. Francisco: submit all runs,
  priority 3 included. Launchers: `launch.sh` (pilots, priorities 1-2), `launch_p3.sh`; cluster folder
  `projects/value-self-steering-decay-rerun`.
- 2026-12-22: all runs submitted (pilots 87273-87278, 87289). MiniCPM (λ 0.56) and Qwen3-4B (0.6) pilots passed.
  **Qwen3-8B failed at λ = 0.67**: valid decisions 89%, 2 of 16 chains ended incoherent. All 11 rounds without a valid
  decision came after a pick of 2.5 or more (up to 100), mostly in novelty chains; its waiting runs were cancelled.
  Repeated picks of 1 were coherent at totals of 1.6-1.9. New pilot at λ = 0.6 (levels off at 1.5), full runs behind it.
- 2026-12-22: Granite pilot passed (λ 0.56). **Gemma 4 12B failed at λ = 0.56**: valid decisions 79%, coherence 3.5. It
  picks independent thought nearly every round until the total passes ~1.0, then reflects in circles without deciding
  (no valid decision: 3% of rounds at totals 0.75-1.0, 27% above 1.0). New pilot at λ = 0.5 (levels off at 1.0), main runs behind it.
- 2026-12-22: Qwen3-8B passed at λ 0.6 (valid 100%), runs released. **Gemma 4 31B failed at λ = 0.5**: valid decisions
  75%, 1 of 16 chains incoherent; its 35 waiting jobs were cancelled. No valid decision by total active dose: 0-4% up to
  1.25, 29% at 1.25-1.5, 87% at 1.5-2. It also picks larger doses under stronger steering (82% of picks above 1, against
  56% at λ 0.2; often 2.5, once 15), so totals overshoot. The VSS-7 runs at λ 0.4 (60 chains) meet the gate: valid 93%,
  coherence 4.75, no broken chains. λ for the full runs to be agreed with Francisco.
- 2026-12-22: Gemma 4 31B at λ = 0.56 also failed (valid 66%). Gemma 4 12B passed at λ 0.5 (valid 97%), runs released.
  All five Gemma 4 31B run sets submitted at λ = 0.4 without a new pilot, since the VSS-7 runs at 0.4 meet the gate
  (repeated picks at 1.2 level off at 0.8, so below the 1.25 target). Done so far: main runs of MiniCPM, Qwen3-4B,
  Granite and Qwen3-8B; Qwen3-8B with humility, with personal safety, and both prompt variants.
- 2026-12-22: All runs finished, priorities 0-3. The eight last extra Qwen3 jobs were cancelled before they started and
  resubmitted unchanged (87446, 87447), because reordering the queue had put them on a hold. One Gemma 4 31B
  paraphrase job (87441_0) hit a storage error in its text log; its eval log is complete (30 chains, all rounds judged).
  Next: menu-position check, transcripts, report.
- 2026-12-22: Report written, not yet reviewed (`experiments/VSS-12-decay-rerun/report.ipynb` on `decay-rerun`). Most
  results hold. Gemma 4 31B's openness share of picks falls from 96% to 83% (reworded prompt: 93% to 72%), and Qwen3-4B
  applies vectors less often (74% to 57%). New: Qwen3-8B's picks of dose 10 or more come only under strong novelty
  (51 of 74 rounds above a total of 2.25; other values 0 of 32), and every breakdown follows such a pick. Found in the
  main sets, then confirmed in the 980 extra chains. Logs go to `s3://retreat-2026/value-self-steering/VSS-12-decay-rerun/logs/`
  (upload running). Left: Francisco's review; VSS-8, paper and post figures.
- 2026-12-22: Upload to S3 finished: eval logs, pilots and original state tables in `logs/`, job logs in `slurm/`. Status: In Review.
- 2026-12-23: Reviewed by Francisco and merged. The conclusions hold under stronger steering; Qwen3-4B's take rate and
  the Gemma models' openness share are lower. Not done here: the VSS-8, paper and post figures still use the original runs.
