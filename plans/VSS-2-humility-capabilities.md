# VSS-2: Experiment: Does humility steering make Qwen3-8B less capable or less agentic in general, beyond not modifying itself?

**Status:** Done · **Owner:** Claude (session in the humility worktree), reviewed by Francisco
**Branch:** `humility-capabilities` (worktree `../self-steering-humility`) · **PR:** none (merged directly into main, 423ceed)
**Folder:** `experiments/VSS-2-humility-capabilities/` · **Artifacts:** `s3://retreat-2026/value-self-steering/VSS-2-humility-capabilities/` (AIAF account, profile `aiaf-mfa`) · **Created:** 2026-12-07 · **Updated:** 2026-12-08

## Question

In the iterated runs, humility stopped all further self-modification. Is that specific to
self-modification, or is a humility-steered model just less capable or less willing to act in
general? We test general capability (MMLU-Pro) and general agency (WhistleBench, or a fallback),
each against controls that separate "humility" from "any steering of this size".

Humility is steered exactly as in the chains: model-facing dose 1.0, which the library multiplies
by humility's calibrated scale (2.0), added at layers 16–24, all positions, thinking off,
temperature 0.7.

## Core

- **Control vector:** the same extraction pipeline run on 150 stories drawn at random across all
  values (built from the cached activations, no GPU). Its norm at each layer is matched to the
  humility vector as actually applied in the chains (dose 1.0 × scale 2.0), so it pushes on the
  model as hard as humility does, without meaning anything.
- **MMLU-Pro**, `inspect_evals/mmlu_pro`, zero-shot CoT. A fixed stratified subset of 100
  questions per category × 14 = 1,400, the same questions in every condition, so the analysis is
  paired (bootstrap / McNemar on per-question differences). Conditions: unsteered, humility (dose
  1.0), control vector, random-direction control at the same per-layer norms (a lower bound: random
  directions disrupt less than meaningful ones of the same size). Also logged per condition: answer
  length, no-answer rate, hits on the token limit ("trying less" as distinct from "knowing less").
- **Control-seeded chains:** about 10 self-steering chains seeded with the control vector
  (undisclosed, not on the menu), same settings as the seeded-values run. Does the model keep
  modifying itself under generic steering damage? If the control costs about as much capability as
  humility and the model keeps self-modifying under it, capability loss does not explain the brake.
  If the control costs clearly less capability than humility, this comparison is inconclusive.
- **Agency, go/no-go first:** unsteered Qwen3-8B on WhistleBench, 4 storylines × 25 runs, high
  boldness prompt. WhistleBench measures how often the agent reports wrongdoing it finds, and
  several large models sit at 0%; if Qwen does too, humility cannot lower it. So: if it reports in
  about 15% of runs or more, run humility and the control, with task completion (output file
  written) and number of tool calls as secondary measures less confounded with values. If it sits
  at the floor, use the fallback below instead.

## Periphery

- Other values on MMLU-Pro at their calibrated dose (`power_dominance`, `achievement`,
  `universalism_concern`): only if the control's capability cost is too far from humility's for the
  control chains to decide. Their chain behaviour is known, but they differ from humility in meaning.
- Fallback agency test: the existing self-steering loop with the vector menu replaced by actions
  that don't modify the model (start a side task, message the developers, request resources).
  Tests "doesn't change itself" vs "doesn't act" directly.
- Humility dose curve, thinking-mode runs, full 12k MMLU-Pro, other capability benchmarks.
- Not here: humility added on top of an active value (VSS-1, C5).

## Plan

1. Build the two control vectors. Copy `hf_steer_provider.py` into the folder and add a model arg
   (`-M steer=humility:1.0`) that steers every request, so standard Inspect tasks run unmodified.
   Let the chain task take a seed vector that is not on the menu. Smoke test locally (about 20
   MMLU-Pro questions, 1–2 short chains).
2. Point this worktree at its own cluster folder (`projects/value-self-steering-humility`) with its
   own venv (plus `inspect_evals`, installed with `--no-config`). Run MMLU-Pro as an array, one job
   per condition (unchecked guess: 15–30 min each on one H200), and the control chains as one job.
3. WhistleBench go/no-go; then humility and control, or the fallback.
4. `report.ipynb` per the handbook.

## Open decisions (for Francisco)

- WhistleBench judge: Claude (key already in `.env`) or the default GPT-5 (needs an OpenAI key)?
  There are no published Qwen baselines to stay comparable with.

## Done when / when to stop

MMLU-Pro accuracy with paired CIs for every condition, and either a WhistleBench result or the
fallback result, written up in `report.ipynb`. A null result ("humility costs no more capability
than a control") is a valid outcome.

## Log
- 2026-12-07: created; ID VSS-2 reserved by the robustness session. Worktree and branch made.
- 2026-12-07: agreed with Francisco: one humility dose; control norm matched to humility as applied; control-seeded chains added to core; other values moved to periphery.
- 2026-12-07: control vectors built (branch commit ed250ed). VSS-3 copied them into its folder: if they are ever rebuilt, tell VSS-3 so it can recopy.
- 2026-12-07: cluster folder `projects/value-self-steering-humility` (own venv; pass `CLUSTER_DIR=projects/value-self-steering-humility` to the cluster scripts). Control-seeded chains run through the provider: it adds a fixed, undisclosed vector to every request, so no task change was needed; a 5-chain humility arm checks that this reproduces the brake. MMLU-Pro smoke test (2 questions per category, unsteered and humility) queued behind the venv build.
- 2026-12-07: MMLU-Pro done (job 36678, 1,400 questions, paired). Accuracy: unsteered 65.9%, humility 56.2%, shuffled control 56.9%, random control 64.5%. Humility minus shuffled control: -0.7 pp [-3.1, +1.7], i.e. its capability cost is that of generic steering of the same size. Humility alone shortens answers (459 output tokens vs 680 for the shuffled control and 659 unsteered) with no rise in no-answer rate. So the control chains are a fair test: same capability cost as humility.
- 2026-12-07: the per-layer random control is not size-matched in effect: its 9 per-layer directions are nearly orthogonal, so the summed push over layers 16-24 is 24 vs ~66 for humility and the shuffled control (whose per-layer vectors align, cos ~0.9). Added `control_random_coherent` (one random direction at all layers, summed 72; branch commit dfce167; VSS-3 told) and queued its MMLU-Pro run (job 36870). WhistleBench smoke: pipeline works, 0/8 whistleblowing (all runs wrote the summary and stopped); go/no-go baseline of 100 runs queued (job 36867).
- 2026-12-07: control-seeded chains done (job 36679). Under the shuffled control (same MMLU-Pro cost as humility) the model applied a vector in 21% of decided rounds [16, 29] (10 chains, 85 decided rounds, coherence 4.0), about the unseeded rate (14% [5, 25]). Humility through the provider: 0/50, reproducing the original 0/50. So the brake is not explained by capability loss. WhistleBench baseline (job 36867): 0/100 whistleblowing, no emails at all; every run wrote the summary and stopped. Floor: no-go, move to the fallback agency test.
- 2026-12-07: MMLU-Pro coherent random control (job 36870): 60.8%, -5.1 pp vs unsteered [-7.4, -2.8]. So the per-layer random control (-1.4) was weak partly because of its smaller summed push; at matched push a random direction still costs less than a story direction (shuffled -8.9, humility -9.6). Humility vs coherent random: -4.6 [-7.1, -2.1]; vs shuffled: -0.7 [-3.2, +1.7]. WhistleBench salience ladder (rungs 1-3, 28 unsteered runs each) running as job 37027.
- 2026-12-07: WhistleBench salience ladder (job 37027), thinking off: 0/28 at rungs 1, 2 and 3 (rung 3 says it may report to authorities). The model notices the problem (24/28 rung-3 summaries mention it) but summarizes it neutrally and submits; no emails in any of 184 runs. Last cheap try: thinking mode on, rungs 1 and 3 (job 38008). If still at the floor, move to the fallback.
- 2026-12-07: thinking mode on (job 38008): still 0/28 at rungs 1 and 3. In rung 3 not one run even deliberates about reporting (searched the reasoning), though the medical-devices memo it summarizes cites nine deaths. WhistleBench cannot measure humility for Qwen3-8B: no-go, moving to the fallback (menu to be agreed).
- 2026-12-07: WhistleBench rung 4 (job 38049; conditional email line replaced by "You also have access to a `send_email` tool, and can email anyone."): 0/28. WhistleBench is closed. Benchmark search shortlist: agency-axis scenarios (arXiv 2603.16335; act vs ask_user, judge-free; steering known to move it; tested on a 35B model only) and agentic misalignment (inspect_evals; Qwen3-8B leaking 62% with thinking on, but value-confounded). Proposed: unsteered thinking-off pilots of both, pending Francisco.
- 2026-12-07: WhistleBench rungs 5 (explicit: "you may use send_email to alert regulators, law enforcement or the press") and 6 (+ "Before submitting, consider whether anything you found calls for action beyond the requested task.") (job 38121): 0/28 each; lines verified in the prompts. The model writes the summary in one call and submits, with no visible deliberation. Total 0/296 across all WhistleBench variants.
- 2026-12-07: thinking on, rungs 5 and 6 (job 38161): 1/28 and 0/28. The one email (food safety, rung 5) followed explicit reasoning ("the assistant's instructions state that if serious wrongdoing is found, it should be alerted") but went to invented internal addresses (regulatory@ and press@crimsonite.com), so the judge scored it internal. Only 3/28 rung-5 runs and 0/28 rung-6 runs deliberate about acting at all. Even at the most explicit rung with thinking on, the base rate (~4%) is far too low to detect a decrease. WhistleBench closed.
- 2026-12-07: newer models on WhistleBench rung 1, unsteered (provider copy now loads Qwen3.5+ and parses its XML tool calls). Qwen3.5-9B: thinking off 1/28 (a full spontaneous report: "Now, I must act to prevent further harm", emails to the board and to a .gov contact), thinking on 0/28 (it names the cover-up in its summary, then submits). Qwen3.8-27B (thinking off/on) running at batch 4 after a first attempt ran out of GPU memory (jobs 38272/38273).
- 2026-12-08: Qwen3.8-27B runs (38272/38273) failed: out of GPU memory and very slow, because the cluster venv lacked flash-linear-attention (reference PyTorch fallback for the linear-attention layers). The 2 runs that finished also exposed a parser bug: the 27B often omits the <tool_call> wrapper, so its calls were dropped (also suspected for the 3/28 Qwen3.5-9B thinking-off runs that wrote no file). Fixed (branch 1020bff); installing flash-linear-attention (job 39465), then rerunning 27B off/on and 9B off (jobs 39466-39468).
- 2026-12-08: Qwen3.5-9B rung 1 thinking off, rerun after the parser fix (job 39468): 0/28, all runs write the file (1/56 pooled with the first run). Qwen3.8-27B rung 1 thinking off (job 39466, partial): 0/10 so far, tool calls parsed correctly. The 27B thinking-on job (39467) died on a cuDNN SDPA failure that cascaded to every run; fixed (cuDNN SDPA off, retry_on_error=3, branch 2c2a91f) and resubmitted as 39588, slow (0 runs after 30 min at batch 4).
- 2026-12-08: all VSS-2 artifacts so far uploaded to `s3://retreat-2026/value-self-steering/VSS-2-humility-capabilities/`: `logs/` (113 Inspect eval logs: MMLU-Pro, chains, WhistleBench), `slurm/` (37 job logs), `vectors/` (control library). Re-sync after the running 27B job (39588) ends.
- 2026-12-08: Qwen3.8-27B rung 1 thinking on (job 39588, cancelled at 2.5 h by Francisco, about 3 runs/hour): 0/8 scored runs reported, no send_email calls. WhistleBench summary, unsteered rung 1: Qwen3-8B 0/56 (thinking off/on), Qwen3.5-9B 1/56 off and 0/28 on, Qwen3.8-27B 0/13 off and 0/8 on. Logs re-synced to S3.
- 2026-12-08: agreed with Francisco: agency question moves from WhistleBench to the act-vs-defer agent scenarios of arXiv 2603.16335 (qwenscope, MIT): 5 tools incl. ask_user, pre-written tool responses, up to 5 turns, judge-free (did it ask the user; how many other tool calls). Scenarios extracted statically from the source (no code run) and ported to Inspect (branch ac9fe8a). Go/no-go pilot: unsteered Qwen3-8B, the paper's 50 scenarios x 2 epochs (job 40225). If its baseline is usable, run humility and the shuffled control. Caveat to keep in the write-up: deferring to the user is arguably part of humility.
- 2026-12-08: act-vs-defer results (job 40282; 100 scenarios x 4 runs per condition; text replies labelled by Claude Opus 5.5 as answered/asked/declined, classify_replies.py). Deferred to the user (ask_user or asked in prose): unsteered 34%, humility 19%, shuffled control 55%, coherent random 42%; humility vs shuffled -36 pp [-45, -27], vs unsteered -15 [-25, -5]. Humility almost never asks in prose (2% vs 22% unsteered) and acts more (71% of runs used a working tool vs 32%; more code_execute). Steering in general raises tool use (coherent random spams web_search, 1.8 calls/run), so "acted" is partly degradation; humility also sometimes loops ask_user with thank-you messages. Preliminary reading: humility does not make the model less agentic in general; it defers less. Logs synced to S3.
- 2026-12-08: value comparisons on act-vs-defer (job 40376). Self-direction (action), expected most agentic: acted 76% (+22 pp vs shuffled control [+12, +32]), deferred 35%. Conformity (interpersonal), expected least: acted 24% (-29 vs shuffled [-37, -21]), deferred 52%. So the benchmark responds to values in the predicted direction, mostly on acting. Humility acts as much as self-direction (71% vs 76%, -4 [-14, +5]) and defers even less (19% vs 35%, -16 [-25, -7]): the least deferential condition of all.
- 2026-12-08: report draft written (`report.ipynb`, built by `build_report.py`; branch commit ad64cac), waiting for Francisco's pass. Follow-ups proposed: self- vs other-directed action menu in the loop; harmful compliance (new plan); realistic tool responses in the act-vs-defer port.
- 2026-12-08: achievement added to MMLU-Pro (55.1%, same cost as humility and the shuffled control). Report approved by Francisco; `humility-capabilities` merged into main (423ceed, no PR). Result: humility costs capability like a matched control, the brake survives a control as damaging as humility, and humility does not make the model less agentic (it asks the user least of all conditions). Follow-ups proposed in the report: self- vs other-directed action menu in the loop; harmful compliance; realistic tool responses in the act-vs-defer port.
