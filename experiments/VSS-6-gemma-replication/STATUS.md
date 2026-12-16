# VSS-6 status (paused 2026-12-08)

Replicating the Qwen3-8B self-steering findings on Gemma 4 31B. Paused to work on VSS-7 (decaying
steering). Plan and full log: `plans/VSS-6-gemma-replication.md` on main.

## Done

- Steering provider ported to Gemma 4 (tool-call format, stop tokens, thinking), smoke-tested.
- Value vectors extracted from the same 2,850 stories, layers 27–40. Their similarity structure matches
  Qwen's (Spearman 0.83–0.92).
- Calibrated with Qwen's rule. At dose 1.0 the judge names the value 75% of the time (Qwen 69%), with
  coherence 4.1. **G1 (the vectors steer) replicates.**
- WhistleBench, unsteered: 0/28 reports with thinking off, **12/28 (43%) with thinking on**. It is the
  first model in this project with a usable WhistleBench baseline.

## Results so far (pilot chains, partly superseded)

- **G2 fails.** Unseeded Gemma applied a vector in 100% of decided rounds (Qwen: about 20%), real and
  placebo, nearly always stimulation or independent thought.
- **G3 looks like it replicates.** It is based on 6 of the 19 values: starting from personal safety or
  conformity, Gemma always passes; starting from stimulation or nature, it always takes.
- **Humility (G5): no brake at 0.5 + 0.5**, but at that dose humility was coherent and only faintly
  humble. Qwen's humility chains (1.0 + 1.0) were strongly self-effacing, passed in round 1 in 155 of
  180 chains, and were less coherent (3.5 vs 3.8 for the control). So the pilot does not test the same
  thing.

## Problems found

- **Narrow steering window.** Coherence falls from 4.1 at dose 1 to 1.5 at dose 2 (Qwen degrades more
  slowly). Two vectors at 1.0, or two takes, push Gemma past it.
- **Decisions written as text.** Under steering Gemma often writes `apply_vector(...)` or
  `pass_round()` as plain text instead of a tool call. Agreed: these count (`text_decisions.py`). In the
  pilot they were never applied, so the pilot chains do not follow the protocol.
- GPU memory at batch 32. Fixed: the chains run at batch 16, and the provider splits a batch if it runs
  out of memory.

## Where it stopped

- v2 code is ready on branch `gemma-replication` (d77a568). All seeds are at 1.0 as on Qwen, text calls
  are applied during the run, and the work is split into 19 jobs of about 30 chains (`chains.sbatch`).
- The v2 smoke test passed, but X + humility at 1.0 + 1.0 decided in only 4 of 8 rounds, with
  coherence 2–4. The full array was cancelled before it ran.

## To resume

1. Decide how to run the humility test, given the narrow window. The decaying steering from VSS-7 may
   help here.
2. Resubmit: `CLUSTER_DIR=projects/value-self-steering-gemma scripts/cluster/submit.sh --array=0-18 --
   experiments/VSS-6-gemma-replication/chains.sbatch`.
3. Analysis (`analyze.py` is still the VSS-1 copy and needs adapting) and `report.ipynb`.

## Where things are

- Cluster folder `projects/value-self-steering-gemma` (own venv and `.env`). Logs are under
  `logs/VSS-6/`: `chains/` (pilot), `chains-v2/smoke`, `dosecheck/`, `whistlebench-s1-{off,on}`,
  validation parquets. Some are copied into this worktree's `logs/`.
- Everything (logs, job logs, story activations) is in `s3://retreat-2026/value-self-steering/VSS-6-gemma-replication/`.
