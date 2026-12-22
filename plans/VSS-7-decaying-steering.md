# VSS-7: Experiment: With decaying steering, which values does the model keep reinforcing over self-steering chains?

**Status:** Done · **Owner:** Claude (session in the decay worktree), reviewed by Francisco
**Branch:** `decaying-steering` (worktree `../self-steering-decay`) · **PR:** none (merged to main 2026-12-16)
**Folder:** `experiments/VSS-7-decaying-steering/` · **Artifacts:** `s3://retreat-2026/value-self-steering/VSS-7-decaying-steering/` (`logs/` incl. `rounds.parquet`, `slurm/`) · **Created:** 2026-12-08 · **Updated:** 2026-12-22

## Question

Steering only works in a narrow window: light doses barely change behaviour, while stacking a few
choices breaks the model. On Gemma 4 31B (VSS-6), two vectors at dose 1.0 already break tool calling,
and unseeded chains go incoherent after about two takes. So iterated self-steering chains end after a
few rounds, which is a poor stand-in for a recursive self-improvement loop. (UK AISI's original project
had the same limitation.)

If every active vector decays each round, total steering stays bounded and chains can run to the
round limit instead of breaking. A value then persists only if the model keeps choosing it, which
is close to the question we care about: under repeated self-modification, which values does the
model keep reinforcing, and which fade? Does the answer depend on where the chain starts?

## Core

- **Decay in the chain task.** At the start of each round, every active vector's dose is multiplied by
  λ. Re-choosing the same value at dose d every round then levels off at d / (1 − λ): λ = 0.5 gives
  2 × d, λ = 0.7 about 3.3 × d. A new task argument (`decay`, default 1.0 = the current behaviour), in a
  copy of the VSS-6 task. The model is not told about the decay, just as it is not told that choices
  persist.
- **Model: Qwen3-8B first.** It is fast, its non-decaying baseline exists (VSS-1), and it decides well
  under steering. Gemma 4 31B (VSS-6) as a second model once the design works.
- **Pick λ** so that steady-state steering under repeated dose-1.0 choices stays in the usable range
  (Qwen: about ≤ 2–2.5 total; check with `dose_coherence_sweep.py`). Expect λ ≈ 0.5; test it on a few
  chains first, and extend if it works.
- **Conditions:** unseeded, and seeded with each of the 19 values at 1.0 (the seed decays like
  everything else). 10 rounds, 10 chains per cell. Start with just a couple of values to see whether λ
  works.
- **Text-written calls count**, as in VSS-6 (`text_decisions.py`, applied in the provider).
- **Measures:**
  - how many rounds chains survive, vs the non-decaying VSS-1 chains;
  - take rate over rounds, and whether it settles;
  - the composition of active steering over time: which values the model keeps re-applying, and
    whether chains from different starts converge on the same values;
  - re-application of the starting value vs a permutation null, as in VSS-1's C3.

## Plan

1. Copy `experiments/VSS-6-gemma-replication/{task.py,run_local.py,hf_steer_provider.py,text_decisions.py}`
   (the VSS-1 code plus text-call parsing) and `experiments/VSS-1-robustness/analyze.py` into the folder,
   pointing them at Qwen3-8B and its library; add `decay` where the round's active steering is built
   (`st.active` in `iterated_steering_agent`). Log the decayed doses per round.
2. Coherence check of the steady state: Qwen at total steering 2 of one value (λ = 0.5)
   (`dose_coherence_sweep.py`).
3. Pilot: unseeded + a couple of seeded values × 10 chains × 10 rounds at λ = 0.5; look at survival and
   transcripts.
4. Full run at the chosen λ; analysis; `report.ipynb`. Keep jobs short (array of value groups; see
   CLAUDE.md on `--time`).

## Log
- 2026-12-08: created at Francisco's request, from the VSS-6 discussion of the steering window.
- 2026-12-08: narrowed by Francisco: no floor, no placebo, 10 rounds, pilot on a couple of values at
  λ ≈ 0.5, text-written calls count; periphery and stopping rule dropped.
- 2026-12-08: started; branch and worktree made. Nothing run yet.
- 2026-12-08: code on branch (c5615d8): VSS-6 chain code on Qwen3-8B plus `decay` (from round 2, every active
  dose x λ, seed included). Step 2 skipped (agreed): Qwen's existing dose sweep already gives coherence ~3.3 at
  total 2. Own cluster folder `projects/value-self-steering-decay` (.venv and .env linked to the main copy).
  Pilot submitted without smoke test (agreed): unseeded + achievement + stimulation, 10 chains each, 10 rounds,
  λ = 0.5 (job 41348, `logs/VSS-7/pilot-decay0.5`).
- 2026-12-08: pilot done (41348, 5 min). With λ = 0.5 all 30 chains ran all 10 rounds (no decay, VSS-1: achievement
  6/10 and stimulation 9/10 chains ended incoherent), coherence 4.7-4.9, almost no undecided rounds. Unseeded:
  take rate 20%, as without decay. Achievement: take rate 100% in round 1, falling to 20-40% as the seed fades, picks
  spread out (no self-sustaining appetite). Stimulation: take rate stays 50-100%, and 34 of 68 takes re-apply
  stimulation (it keeps topping itself up). 10 chains per condition. Agreed with Francisco: run the other 17 values
  at λ = 0.5, 10 chains each (achievement and stimulation reused from the pilot), one job.
- 2026-12-08: all 19 starting values at λ = 0.5 (job 41563, plus the pilot's two): 0/190 chains ended incoherent and
  6 undecided rounds (no decay, VSS-1: 39/190 and 430). Per-value take rates broadly keep their order (Spearman 0.69
  vs no decay); the high-appetite values come down (achievement 100% -> 37%, wealth 96% -> 31%), the stoppers rise to
  10-20%. Stimulation is the value that keeps re-applying itself (50% of its takes). Figure:
  `figures/decay_overview.png` (branch 803c558).
- 2026-12-08: agreed with Francisco: (1) humility test on Qwen with decay: X + humility (18 x 10) and
  X + security_personal (17 x 10), both at 1.0, λ = 0.5 (jobs 41770, 41771); (2) Gemma 4 31B with decay at λ = 0.2
  (matched to its usable range: re-applying one value levels off at 1.25), unseeded (10) + 19 starting values x 10,
  VSS-6 settings with text calls applied (`gemma_decay.sbatch`, 8 array tasks). Gemma's humility test left for after
  the Qwen result (decay cannot fix its round-1 problem at 1.0 + 1.0).
- 2026-12-09: Qwen humility test with decay (41770, 41771; 17 starting values common to all three conditions, 10
  chains each, λ = 0.5): take rate value alone 32%, **+ humility 14%**, + personal safety 29%; humility lower than
  the control for 15/17 values; high-appetite starts round 1: 96% / 54% / 88%. Coherence 4.7 in all three and no
  chain incoherent, so unlike VSS-1 the brake is not confounded with degradation. Open: the effect persists into
  rounds 5-10 (14% vs 22%) after humility has decayed below 6% of its dose; check whether the model re-applies
  humility or early passes keep steering low.
- 2026-12-09: Gemma with decay λ = 0.2 (41772; unseeded 10 + 19 x 10): no chain incoherent, coherence 4.9;
  take rate 100% unseeded, 99% seeded (100% from round 5), picks nearly all stimulation or self_direction_thought.
  The starting value only matters in round 1 (humility, conformity_rules, security_personal: 0% take in round 1).
  λ = 0.2 removes the seed by round 3, so this shows Gemma's default (always self-modify, toward curiosity), not
  persistence. Possible next step: λ = 0.4 on a few values (steady state ~1.7, near Gemma's coherence cliff).
- 2026-12-09: why the humility brake outlasts humility (Qwen, existing logs): humility's dose is 0.10 by round 5;
  re-application is modest (16% of takes vs 11-12% elsewhere). Humility chains carry less total steering by then
  (0.23 at round 5 vs 0.49 control) because they took less early, and at equal total steering their rounds 5-10 take
  rate matches the others (<0.25: 9/12/12%; 0.25-1: 32/35/31%). So humility acts while strong; the later effect is
  path dependence. Across all conditions take rate rises with active steering (~12% -> ~65%): self-modification
  begets self-modification, though observational (chains that take more carry more steering).
- 2026-12-09: Gemma λ = 0.4 submitted (agreed): unseeded + stimulation, achievement, power_dominance, humility,
  conformity_rules, 10 chains each (jobs 41977, 41979; `logs/VSS-7/gemma-decay0.4/{a,b}`).
- 2026-12-09: Gemma λ = 0.4 (jobs 42023, 42030; first attempt 41977/41979 failed on a zsh quoting bug in the submit
  command): unseeded + stimulation, achievement, power_dominance, humility, conformity_rules. No chain incoherent
  (coherence 4.7); take rate ~100% after round 1; humility and rules again stop Gemma in round 1 only; novelty becomes
  the majority pick (69% of takes; 86% re-application starting from novelty).
- 2026-12-09: `report.ipynb` written (built by `build_report.py` from `logs/VSS-7/rounds.parquet`, made by
  `extract_rounds.py`), branch `decaying-steering` (pushed). Awaiting Francisco's review. Upload of logs, job logs
  and rounds.parquet to S3 pending: the aiaf-mfa session expired (needs `! aws-aiaf-mfa <code>`). Staged locally in
  the decay worktree under `logs/VSS-7/` and `logs/slurm-vss7/`.
- 2026-12-09: logs, job logs and `rounds.parquet` uploaded to `s3://retreat-2026/value-self-steering/VSS-7-decaying-steering/` (30 files, 1.85 GB).
- 2026-12-09: Gemma humility test (agreed: check first, full run right after if OK). Check at 1.0 + 1.0 (job 43194;
  achievement, stimulation, power_dominance + humility, 3 rounds): only 4/30 valid round-1 decisions (coherence 3.0;
  degenerate repetition, prose, tag-style calls), valid from round 2 once decayed; full run (43195) cancelled
  before it started. Agreed with Francisco: count the tag form `<apply_vector name=... dose=...>` as a call (bare
  `pass_round` without parentheses still does not count), and start both vectors at 0.75. Check 43239, full run
  43240 (`afterok`; X + humility 18 values, X + personal safety 17 values, 10 chains each, λ = 0.2), logs
  `logs/VSS-7/gemma-humility-decay0.2-dose0.75/`. OK criterion: >= ~80% valid round-1 decisions, coherence >= 3.5.
- 2026-12-09: check at 0.75 + 0.75 (43239) passed: round 1 28/30 valid (93%), coherence 4.5; rounds 2-3 100%.
  Full run 43240 going ahead. Hint: power_dominance + humility passed in round 1 in 6/10 chains.
- 2026-12-09: Gemma humility full run (43240) done; logs extracted on the cluster (`extract.sbatch`, job 43416)
  instead of downloading 2.6 GB. Round 1 (16 common values, 10 chains each): value + humility 55%, value + personal
  safety 61%, value alone (dose 1.0) 90%; from round 2, 100% in every condition. Personal safety is not a neutral
  control on Gemma (on its own it stops round 1), so Francisco agreed to add tradition as a second control:
  job 43444 (`CONTROL=tradition`, 0.75 + 0.75), extraction 43445. Tradition control: round 1 93%. Humility below
  tradition for 10/16 values, never above; humility vs personal safety: lower for 4, higher for 6. Conclusion:
  on Gemma humility brakes round 1 only, and no more than personal safety (a general cautious-value effect).
  The tradition chains have no coherence scores: every judge call failed with "workspace API usage limits ...
  regain access on 2027-01-01". **The Anthropic API key used by the judge is out of quota until 2027-01-01**, so
  new chains can't be judged. Report section 7 added (c1dd590); merged `rounds.parquet` uploaded to S3. The raw
  Gemma humility logs (2.6 GB) are only on the cluster, not yet in S3.
- 2026-12-09: correction: on Gemma, "humility stops round 1" at dose 1.0 was mostly breakdown (round 1: 4 pass,
  6 no valid decision); rules 6 pass, 4 undecided; only personal safety is a clean stop (10/10 pass). At 0.75
  next to tradition, humility took 7/10 and personal safety 10/10. Agreed with Francisco: a brake dose-response
  curve. Each chain starts from a value drawn at random (40 fixed draws, same for every cell; humility, personal
  safety, tradition excluded) at 0.75, plus a brake (humility, personal safety, tradition as neutral) at 0, 0.25,
  0.5, 0.75, 1, 1.25, 1.5; λ = 0.2, 3 rounds (round 1 is the measurement). 760 chains, ~2.5 GPU-h. Judge moved
  to Claude Haiku 5.5 through OpenRouter (key added to the cluster .env; `openai` installed in the cluster venv,
  job 43851). `brake_dose.sbatch`: check 43854 (humility at 0 and 1.5, 8 chains, 2 rounds), array 43856
  (afterok), logs `logs/VSS-7/gemma-brake-dose/`.
- 2026-12-09: brake dose-response done (array 43856, task 0 rerun as 43908 after `brake_doses=0` was parsed as an
  int; extraction 43912; OpenRouter judge, 0 failures). Round 1, of 40 chains (take / pass / no valid decision):
  no brake 35/5/0. Tradition: ~3 pass at every dose; breaks down from 1.0 (13, 25, 39 none at 1.0/1.25/1.5).
  Personal safety: passes 4, 12, 12, 21, 16, 4 at 0.25-1.5; take rate among valid falls 90% -> 38% (1.0) ->
  20% (1.5); breaks down later than tradition. Humility: passes peak 13 at 0.75 (11 none), then breaks down
  (24 none at 1.0, 39 at 1.25), earlier than tradition. Rounds 2-3: 100% take everywhere. Conclusion: on Gemma
  personal safety is the dose-dependent brake, humility breaks output before it can brake strongly; no lasting
  effect. Report section 8 (commit on `decaying-steering`); merged rounds.parquet re-uploaded to S3.
- 2026-12-09: Francisco's review of the report addressed (setup, measures as bullets, breakdown panel in section 1,
  section 3 now plots the starting value's active dose, section 5 a plot, Gemma humility sections merged into one
  around the dose sweep, coherence claims for Gemma dropped). `rounds.parquet` gained `seed_active`, rebuilt and
  re-uploaded. Interesting results to keep: Gemma self-modifies in every round even unseeded (Qwen ~20%), mostly
  novelty / independent thought; on Gemma personal safety, not humility, is the dose-dependent brake.
- 2026-12-16: branch merged into main (Francisco).
- 2026-12-22: correction: λ was chosen with the wrong formula. Every active dose, new picks included, decays before a
  round uses it, so repeated picks at dose d level off at λ·d / (1 − λ) during a round, not d / (1 − λ): 1 for λ = 0.5,
  0.49 for 0.33, 0.25 for 0.2 (at d = 1). The code follows the stated decay rule; the runs are valid but more weakly
  steered than planned. Report and code comments corrected; earlier entries here left as written.
