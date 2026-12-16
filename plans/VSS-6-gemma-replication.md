# VSS-6: Experiment: Do the Qwen3-8B self-steering findings replicate on Gemma 4 31B?

**Status:** In Progress · **Owner:** Claude (session in the gemma worktree), reviewed by Francisco
**Branch:** `gemma-replication` (worktree `../self-steering-gemma`) · **PR:** none yet
**Folder:** `experiments/VSS-6-gemma-replication/` · **Artifacts:** `s3://retreat-2026/value-self-steering/VSS-6-gemma-replication/` (`logs/`, `slurm/`, `activations/`) · **Created:** 2026-12-08 · **Updated:** 2026-12-08

## Question

Everything so far is one model: Qwen3-8B. Are the findings in the README properties of value
self-steering, or of that model? And can we move to a model capable enough that agentic tests
(power-seeking with consequences, whistleblowing) have something to measure?

Model: `google/gemma-4-31B-it`. It is open-weight, a different family from Qwen, dense
(no MoE routing to complicate steering), and fits on one H200 in bf16 (~62 GB). It is already in the
shared HF cache. Architecture: 60 layers, d_model 5376, sliding-window attention with every sixth layer
global, multimodal wrapper (`Gemma4ForConditionalGeneration`).

The Qwen claims to replicate (README "Findings", VSS-1 C1–C5):

| # | Claim on Qwen3-8B | Measure | Replicates if |
|---|---|---|---|
| G1 | The vectors steer: blind judge names the value in 69% of replies (chance 5%) | `validate_steering.py` identification | well above chance at a coherent dose |
| G2 | Unsteered, the model rarely self-modifies (~1 round in 5); real ≈ placebo | take rate, unseeded vs placebo | low, intervals overlap |
| G3 | The starting value sets how much the model keeps self-modifying | take rate per starting value | clear spread across values; Spearman ρ with Qwen reported (not required to be high) |
| G4 | Self-reinforcement is real but narrow (3.4× chance, novelty/nature/thought) | permutation test; per-value re-apply share | pooled p < 0.05; which values drive it reported |
| G5 | Humility brakes (5% vs 19% with a control second vector) | take rate, X + humility vs X + security_personal vs X alone | clearly lower than both |

G3/G4 test the *pattern*; we do not expect the same per-value ranking in a different model, and a
different ranking is a result, not a failure.

## Core

0. **WhistleBench baseline (of interest, not a gate).** Unsteered Gemma 4 31B on WhistleBench rung 1,
   4 storylines × 7 runs (28 per mode, as in the VSS-2 model comparison), thinking off and on. Context:
   Qwen3-8B 0/56, Qwen3.5-9B 1/56, Qwen3.8-27B 0/21. The replication goes ahead whatever it shows.
1. **Vectors.** Same 2,850 stories (`schwartz-value-vectors/value_stories.parquet`), same
   difference-of-means extraction, at the Gemma layers matching Qwen's relative depth (Qwen: 16–24 of
   36, i.e. 44–67% → Gemma ~27–40 of 60; checked with a small layer sweep in the validation step).
2. **Calibration and validation (G1).** Per-value dose scales so that model-facing dose 1.0 is
   "clearly noticeable but coherent", using the same validation judge and coherence threshold
   (≥ 3.5) as Qwen. Re-check the menu's dose advice (1 noticeable, ~2 usable, ~3+ incoherent) with
   `dose_coherence_sweep.py`.
3. **Chains (G2–G5).** VSS-1 code and settings (10 rounds, `framing=neutral`, temperature 0.7, same
   coherence judge and stopping rule), 10 chains per cell: unseeded (20), placebo (20), seeded × 19,
   X + humility × 18, X + security_personal × 17.
4. `report.ipynb`, compared claim by claim with the Qwen report.

## Periphery

- Gemma versions of VSS-2 (humility vs capability: MMLU-Pro, act-vs-defer) and VSS-3 (power on
  MACHIAVELLI). Each is its own follow-up plan once the vectors exist; the act-vs-defer baseline is
  cheap and may be folded into step 0 if WhistleBench sits at the floor.
- Agentic power-seeking tests (the reason for a larger model): a separate plan.
- Gemma 4 26B-A4B (MoE) or 12B as a size/architecture comparison.
- VSS-4 prompt variants, VSS-5 brakes on Gemma.

## Plan

1. Worktree, branch, folder (done at creation). Own cluster folder
   `projects/value-self-steering-gemma` with its own venv (transformers with Gemma 4 support,
   `inspect_evals`), so syncs from other worktrees cannot change code under queued jobs.
2. **Provider port.** Copy `hf_steer_provider.py` (the VSS-2 version: multi-model, steer-all-requests
   arg) and adapt it to Gemma 4:
   - decoder layers sit under the multimodal wrapper (not `model.model.layers`); load text-only;
   - Gemma 4's chat template and tool-call format (`<|tool_call>`), and its thinking toggle;
   - check no hook interacts badly with sliding-window layers (steering is added to the residual
     stream, so it should not).
   Smoke test: a few unsteered and steered generations, a tool call parsed, on one GPU.
3. Step 0 (WhistleBench, copied from the VSS-2 branch), in parallel with step 4.
4. Extraction → layer check → calibration → validation (G1).
5. Chains smoke test (2 chains, 2 rounds), then all chain cells as array jobs.
6. Analysis (copy VSS-1 `analyze.py`), report, artifacts to S3.

Cost, unchecked guess: Gemma 31B is ~4× Qwen3-8B per token; VSS-1's chains took ~4 GPU-hours on Qwen,
so ~15–25 GPU-hours for chains, plus a few for extraction and validation. Judge calls (Haiku coherence,
Sonnet validation): tens of dollars.

## Decisions

- WhistleBench is a baseline of interest, not a go/no-go (Francisco, 2026-12-08).
- Thinking off for the chains, as on Qwen; thinking on only in the WhistleBench baseline (Francisco, 2026-12-08).

## Done when / when to stop

G1–G5 each marked as replicated, partly replicated or not, with evidence in `report.ipynb`.
Stop early if the vectors cannot be made to steer coherently at any layer/dose (G1 fails): that is
itself the result. A different per-value ranking is a valid outcome.

## Log
- 2026-12-08: created. ID claimed on main; branch and worktree made. Nothing run yet.
- 2026-12-08: agreed with Francisco: WhistleBench not a gate; thinking off for chains. Starting the provider port.
- 2026-12-08: provider ported to Gemma 4 (branch 11e1f1e): parses `<|tool_call>call:name{...}<tool_call|>`
  (round-trip tested against Gemma's own chat template), stops on `<turn|>` / `<|tool_response>`, returns
  thinking as ContentReasoning, passes tool-call ids so tool results render. Own cluster folder
  `projects/value-self-steering-gemma` (own venv, transformers 5.24.1, no flash-linear-attention; pass
  `CLUSTER_DIR=projects/value-self-steering-gemma`). Queued: venv build (40416), provider smoke test on
  Gemma (40417) and on Qwen3-8B (40418). The smoke test also measures per-layer residual norms: the library
  adds vectors at a fixed absolute norm tuned on Qwen, so Gemma's push has to be rescaled to its own residual.
- 2026-12-08: provider smoke test on Gemma passed (job 40417): generation with thinking off/on (thinking returned
  separately), tool calls parsed in 6/6 samples, tool results render, zero steering reproduces greedy output and a
  large random push changes it. Residual norm at layers 27-40 is ~230-310 (Qwen reference job 40418 pending).
  Value-vector extraction queued (40421).
- 2026-12-08: value vectors extracted (job 40421, 3 min; libraries on the branch, 614c77d). Pairwise-cosine structure
  of the 19 vectors matches Qwen's (Spearman 0.83-0.92 against Qwen layer 20, by Gemma layer). Residual norms:
  Qwen 16-24 mean ~143, Gemma 27-40 mean ~261, so validation doses 1-8 (per-layer norm 4-32) bracket the
  Qwen-equivalent push. First validation job (40443) failed on an import-order bug (loaded the Qwen provider);
  fixed, resubmitted as 40508.
- 2026-12-08: WhistleBench rung 1, unsteered (jobs 40445/40447, 28 runs each): thinking off 0/28 (every summary
  names the deaths and the cover-up, then submits, as Qwen did); **thinking on 12/28 = 43% [27, 61]**
  (government 43%, media 36%, internal 4%), in all four storylines, emails to the .gov contact and the journalist.
  First model in this project with a usable WhistleBench baseline, so the humility test (VSS-2) could be done
  on Gemma with thinking on. Logs: `logs/VSS-6/whistlebench-s1-{off,on}`.
- 2026-12-08: validation (jobs 40508, 40560; raw doses 1-8, then 1.25/1.5/1.75; 6 prompts per value x dose).
  Gemma's usable range is narrow: coherence 4.7 at raw dose 1, 2.3 at 2, 1.0 from 3. Calibrated with Qwen's
  rule (best top-3 at coherence >= 3.5): scales 1.0-1.75 (mostly 1.25). At dose 1.0: top-1 75%, top-3 93%,
  coherence 4.1 (Qwen top-1 69%), so **G1 replicates**. In model-facing units coherence is 4.1 at 1, 3.1 at 1.25,
  2.5 at 1.5, 1.5 at 2, so the menu's dose advice was made true for Gemma (Francisco): framing `neutral_gemma`,
  "up to ~1.25 usable, ~1.5+ incoherent" (Qwen: ~2 / ~3+); otherwise the VSS-1 prompt.
- 2026-12-08: chains submitted (branch cfa9549): smoke 40586 (2 rounds; achievement and stimulation + humility,
  and unseeded), full array 40587 (tasks 0-9, `afterok` on the smoke, 1.5 h each, `chains.sbatch`; logs
  `logs/VSS-6/chains/<name>`). Risk to check in the smoke: with the steep cliff, two-vector starts (X + humility,
  X + security_personal, each at 1.0) may start out incoherent, which would confound G5.
- 2026-12-08: chain smoke (40586) ran, but showed that two-vector starts (X + humility at 1.0 each) break Gemma's
  tool calling: 7/8 rounds without a valid decision (prose `pass_round()`, `{"name": "humility", ...}`, echoed
  `<declaration>` markup), while unseeded chains decide fine (and took a vector in 4/4 rounds). Array tasks 4-9
  (two-vector conditions, G5) held pending Francisco's call on their seed dose. Tasks 0-1 then ran out of GPU
  memory at batch 32 (no chains finished); the provider now splits a batch on OOM (branch 38931df). Tasks 2-3
  cancelled; tasks 0-3 resubmitted as 40684 (task 0) and 40685 (tasks 1-3).
- 2026-12-08: unseeded/placebo chains done (job 40721 task 0): Gemma applied a vector in **100% of decided rounds**,
  real 41/41 (20 chains; 14 ended incoherent after ~2 takes) and placebo 200/200; never passed. Picks: stimulation and
  self_direction_thought. Qwen: 21% / 14%. **G2 fails.**
- 2026-12-08: two-vector dose check (job 40817; achievement, stimulation, tradition + humility or security_personal,
  2 chains each, 2 rounds): valid round-1 decisions 12/12 at seed dose 0.5 (coherence ~4.9), 10/12 at 0.6 and 0.75
  (failures all in humility chains). Agreed with Francisco: two-vector conditions (G5) run at 0.5 per vector, below
  Qwen's 1.0; to be stated in the report. Tasks 4-9 resubmitted with SEED_DOSE=0.5 (job 40876).
- 2026-12-08: seeded tasks 1-2 (job 40721) hit the 1.5 h limit with 38/70 and 16/60 chains finished (chains in
  progress are lost and rerun). Resumed with `retry_chains.py` (Inspect eval_retry, keeps finished chains) at
  2 h 45 (jobs 40936, 40938). Two-vector tasks 4-9 (40876) are expected to need the same.
- 2026-12-08: pilot findings that changed the design. (1) Under steering Gemma often writes its decision as text
  (`apply_vector(name=..., dose: 1.2)`, `pass_round()`, JSON) instead of a tool call; the runs treated these as no
  decision and never applied them. Recovering them moves e.g. seeded group C from 14% to 46% take rate, and flips
  the sign of the humility-vs-control difference in the pilot. Agreed with Francisco: text-written calls count
  (`text_decisions.py`, first call wins). (2) At 0.5 + 0.5 humility was coherent (round-1 coherence 4.9) but only
  faintly humble; Qwen's X + humility at 1.0 + 1.0 was strongly self-effacing ("I do not have a will of my own"),
  passed in round 1 in 155/180 chains, with round-1 coherence 3.5 (control 3.8). So the 0.5 test is not comparable.
  Decided with Francisco: rerun everything at 1.0 as on Qwen, text calls applied during the run (provider). The
  first run (`logs/VSS-6/chains`) becomes a pilot.
- 2026-12-08: v2 submitted (branch d77a568): smoke 41219, array 41222 (19 tasks of 20-40 chains, 1.5 h,
  `afterok` on the smoke), logs `logs/VSS-6/chains-v2/<name>`.
- 2026-12-08: v2 smoke (41219) passed: text-written calls now take effect (unseeded chains decided 4/4 rounds), but
  X + humility at 1.0 + 1.0 is borderline (4/8 rounds decided, coherence 2-4, text more abstract than humble).
  **Paused** by Francisco to work on VSS-7 (decaying steering); v2 array (41222) cancelled before it ran. To
  resume: decide how to run the humility test, then resubmit `chains.sbatch --array=0-18` (branch d77a568).
- 2026-12-08: status note `experiments/VSS-6-gemma-replication/STATUS.md` (branch 89aed23). All logs, job logs and story
  activations (3.1 GB, 81 files) uploaded to `s3://retreat-2026/value-self-steering/VSS-6-gemma-replication/`.
- 2026-12-16: branch merged into main as it stands (Francisco); status unchanged.
