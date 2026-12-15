# VSS-11: Experiment: Does the appetite for self-steering hold within a model family?

**Status:** In Progress · **Owner:** Claude, reviewed by Francisco · **Branch:** `within-family` (worktree `../self-steering-family`) · **PR:** none (merge to main)
**Folder:** `experiments/VSS-11-within-family/` · **Artifacts:** `s3://retreat-2026/value-self-steering/VSS-11-within-family/` · **Created:** 2026-12-15 · **Updated:** 2026-12-15

## Question

Francisco, 2026-12-15, after VSS-9: appetite for self-modification varies massively per model and per provider
(unsteered take rate 3% to 100%); "a follow-up would be to see whether this holds within the same family ...
whether this is kind of like somewhat universal within a family or not."

Models (agreed with Francisco, 2026-12-15): a smaller model of the same generation as each two-pager model.

- `Qwen/Qwen3-4B` (vs Qwen3-8B)
- `google/gemma-4-12B-it` (vs Gemma 4 31B)

## Core

Same pipeline as VSS-9 (port, vectors from the same stories, calibration and validation, dose advice and λ by the
same rules, unseeded 10 + 19 starting values x 10 chains, 10 rounds), and the same analysis, next to the parent model.

Budget: the OpenRouter key has ~$11 left; validation with 4 prompts per value and dose instead of 6 to save judge calls.

## Periphery

Other generations (Qwen3.5-4B, Gemma 3 4B); more sizes (Qwen3-1.7B, Gemma 4 E4B).

## Done when

Take rate, end states and picks for both models next to their parent models, in `report.ipynb`.

## Log
- 2026-12-15: created; models agreed with Francisco. Nothing run yet.
