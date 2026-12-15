# VSS-9: Experiment: What does the decaying self-steering experiment show on two more models?

**Status:** In Progress · **Owner:** Claude, reviewed by Francisco · **Branch:** `small-models` (worktree `../self-steering-small`) · **PR:** none (merge to main)
**Folder:** `experiments/VSS-9-small-models/` · **Artifacts:** `s3://retreat-2026/value-self-steering/VSS-9-small-models/` · **Created:** 2026-12-15 · **Updated:** 2026-12-15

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
