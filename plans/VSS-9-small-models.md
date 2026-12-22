# VSS-9: Experiment: What does the decaying self-steering experiment show on two more models?

**Status:** Done · **Owner:** Claude, reviewed by Francisco · **Branch:** `small-models` (worktree `../self-steering-small`) · **PR:** none (merged to main 2026-12-16)
**Folder:** `experiments/VSS-9-small-models/` · **Artifacts:** `s3://retreat-2026/value-self-steering/VSS-9-small-models/` · **Created:** 2026-12-15 · **Updated:** 2026-12-22

## Question

Francisco, 2026-12-15, for the LessWrong write-up: run the two-pager's experiment on more models, two
small ones from providers other than Qwen and Gemma, recent, in the 1–9B range. "If this results in
more conflicting results, so be it."

Models (agreed with Francisco, 2026-12-15):

- `ibm-granite/granite-4.2-8b` (IBM, 8.8B, Aug 2026)
- `openbmb/MiniCPM5-2B` (OpenBMB, 2.5B, Sep 2026)

## Core

The two-pager's experiment (VSS-7 setup) on each model. Everything below is Claude's proposal for how,
following what was done for Gemma (VSS-6, VSS-7); go-ahead from Francisco 2026-12-15:

1. Port `hf_steer_provider.py` to the model (layers, tool-call format, thinking off).
2. Extract vectors from the same 2,850 stories; calibrate and validate them as for Gemma.
3. Set the menu's dose advice and λ from the model's usable dose range, as for Gemma.
4. Chains: unseeded (10) + 19 starting values × 10, 10 rounds.
5. Report the same results as the two-pager (Figure 2 and the bullets under it) for each model.

Judges go through OpenRouter (the Anthropic key on the cluster is out of quota until 2027-01-01).

## Periphery

To be agreed.

## Done when

The two-pager's results reported for both models in `report.ipynb`.

## Log
- 2026-12-15: created; models agreed with Francisco. Nothing run yet.
- 2026-12-15: go-ahead from Francisco; judges through the OpenRouter key on the cluster.
- 2026-12-15: started on branch `small-models` (worktree `../self-steering-small`), own cluster folder
  `projects/value-self-steering-small` (.venv and .env linked to the main copy). Both models downloaded into the shared
  HF cache (job 59109). Provider smoke tests passed (59110 Granite, 59113 MiniCPM): tool calls parse (Granite's XML
  form already handled; new parser for MiniCPM5's `<function name=...>`), zero steering reproduces greedy output.
  Residual norm at the library layers: Granite 43 (layers 18-27), MiniCPM 67 (19-28), Qwen 143.
- 2026-12-15: vectors extracted (59111, 59114); validation (59112, 59115, re-judged 59151/59152 after an OpenRouter
  reasoning setting made every judge call fail; fine grids 59157, 59158). Judge Sonnet 5.5 through OpenRouter, $6.35.
  Calibrated at dose 1.0: Granite top-1 84% / top-3 96% / coherence 3.7; MiniCPM 60% / 86% / 3.8 (power_dominance
  not identifiable on MiniCPM: top-1 0 at every dose). Coherence (model-facing dose 1 / 1.25 / 1.5 / 2): Granite
  3.7 / 3.2 / 2.6 / 2.2, MiniCPM 3.8 / 3.3 / 3.0 / 2.3. Proposed for both: "up to ~1.25 usable, ~1.5+ (Granite) /
  ~1.75+ (MiniCPM) incoherent", λ = 0.2 (as Gemma); awaiting Francisco. Story activations only on the cluster.
  Logs in `s3://retreat-2026/value-self-steering/VSS-9-small-models/`.
- 2026-12-15: agreed with Francisco: λ = 0.2 for both (same rule as Qwen/Gemma: re-applying one value levels off at the
  top of the usable range), menu advice "up to ~1.25 usable, ~1.5+ (Granite) / ~1.75+ (MiniCPM) incoherent". Chains:
  smoke 59168/59170, full 59169/59171 (3 array tasks each, ~5 min), judge Haiku 5.5 via OpenRouter, no chain incoherent.
  Results (`compare.py`, `figures/drift_flow_groups.png`, branch 38082da; Qwen λ 0.5 / Gemma / Granite / MiniCPM, Gemma and
  the small models at λ 0.2): unseeded take rate 20% / 100% / 48% / 3%; seeded chains back to unsteered at round 10
  48% / 0% / 26% / 94%; self-enhancement starts ending in self-enhancement 3% / 0% / 0% / 0%; openness share of picks
  43% / 96% / 52% / 68%; independent thought is the top pick on both small models (37%, 34%). Novelty re-pick when
  strongest 60% / 74% / 15% (n 60) / 42% (n 12). MiniCPM takes in 22% of round-1 rounds, then ~3%.
  Logs in `s3://retreat-2026/value-self-steering/VSS-9-small-models/logs/chains/`.
- 2026-12-15: `report.ipynb` written (built by `build_report.py`), branch `small-models` 37b8bf0; awaiting Francisco's
  review. Correction to the log line above: novelty re-picks are higher than from unsteered on all four models (Granite
  15% vs 4%), so the relative effect holds; only its level differs.
- 2026-12-15: found in VSS-11: models often take the first item of the shuffled menu (Qwen3-8B ~51-54%, Qwen paraphrase
  36%, Granite 27%, MiniCPM 39%, Gemma ~6% = chance). Pick shares in this report mix deliberate and position picks;
  take rates are unaffected. To be addressed in the report after discussing with Francisco.
- 2026-12-15: agreed with Francisco: position picks are noise spread evenly by the shuffle, so departures from uniform
  remain signal. Reports get a caveat with first-item rates (VSS-10 novalues 27%, Gemma paraphrase 6%), analyses unchanged.
- 2026-12-16: reports read by Francisco; branch merged into main.
- 2026-12-22: correction: λ was chosen with the wrong formula. Every active dose, new picks included, decays before a
  round uses it, so repeated picks at dose d level off at λ·d / (1 − λ) during a round, not d / (1 − λ): 1 for λ = 0.5,
  0.49 for 0.33, 0.25 for 0.2 (at d = 1). The code follows the stated decay rule; the runs are valid but more weakly
  steered than planned. Report and code comments corrected; earlier entries here left as written.
