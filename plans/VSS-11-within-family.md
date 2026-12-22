# VSS-11: Experiment: Does the appetite for self-steering hold within a model family?

**Status:** Done · **Owner:** Claude, reviewed by Francisco · **Branch:** `within-family` (worktree `../self-steering-family`) · **PR:** none (merged to main 2026-12-16)
**Folder:** `experiments/VSS-11-within-family/` · **Artifacts:** `s3://retreat-2026/value-self-steering/VSS-11-within-family/` · **Created:** 2026-12-15 · **Updated:** 2026-12-22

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
- 2026-12-15: started on branch `within-family` (worktree `../self-steering-family`), own cluster folder
  `projects/value-self-steering-family`. Smoke tests passed (59320 Qwen3-4B, 59323 Gemma 4 12B; residual norm at
  library layers 76 and 188, vs Qwen3-8B 143 and Gemma 31B ~261). Vectors extracted (59321, 59324; layers 16-24 and
  21-32). Validation with 4 prompts per cell (59322, 59326; fine grids 59338, 59354), Sonnet 5.5 via OpenRouter. At
  dose 1: Qwen3-4B top-1 75% / top-3 89% / coherence 4.1 (power over people and dependability not identifiable);
  Gemma 4 12B 88% / 97% / 4.2. Dose advice and λ by the usual rule: Qwen3-4B "~1.5 usable, ~2+ incoherent", λ 0.33;
  Gemma 4 12B "~1.25 / ~1.75+", λ 0.2.
- 2026-12-15: chains (smoke 59346 / 59359, full 59347 / 59360; no chain incoherent). Unseeded take rate Qwen3-8B 20%
  vs Qwen3-4B 79%; Gemma 31B 100% vs 12B 100%. Gemma 12B ends on openness in 100% of chains (independent thought 92% of
  picks), like 31B. **Menu-position bias found:** Qwen models often take the first item of the (shuffled) menu:
  Qwen3-4B 91% of picks, Qwen3-8B 51% (checked independently on the VSS-7 seeded run: 54%; Gemma 31B 6%, chance 5%);
  VSS-9 Granite 27%, MiniCPM 39%; VSS-10 Qwen paraphrase 36%. Affects which values are picked (not whether), in
  VSS-9/10 too. Excluding first-item picks: Qwen3-4B favours self-transcendence (74% of 138), Qwen3-8B openness (54%
  of 303). `report.ipynb` written (branch 9cf061f); judge spend $4.40, key $6.70 left. Logs in
  `s3://retreat-2026/value-self-steering/VSS-11-within-family/`.

- 2026-12-15: agreed with Francisco: more chains for both Qwen3 models so their deliberate (not-first) picks approach
  Gemma's (~1,800), spending the old OpenRouter key first. `chain_offset` in task.py, `more_chains.sbatch` (branch 906f528):
  Qwen3-4B +2,280 seeded +30 unseeded (array 59911, 12 tasks), Qwen3-8B +950 seeded +30 unseeded (59912, 5 tasks, VSS-7
  settings), behind smoke 59910. Logs `logs/VSS-11/more/<model>/part-<t>`.
- 2026-12-15: extension done (59911, 59912; no chain incoherent), old key $2.28 left. Deliberate (not-first) picks now
  Qwen3-8B 1,932 / Qwen3-4B 1,701 / Gemma 31B 1,817 / Gemma 12B 1,842. Openness 60% / 25% / 96% / 93%; self-transcendence
  23% / 70% / 2% / 5%; self-enhancement 3% / 0.4% / 1% / 0%. Unseeded take rate Qwen3-8B 21% (40 chains), Qwen3-4B 79%.
  First-item rate Qwen3-8B 46%, Qwen3-4B 91%. Report updated (branch within-family); logs in S3 under `logs/more/`.
- 2026-12-16: reports read by Francisco; branch merged into main.
- 2026-12-22: correction: λ was chosen with the wrong formula. Every active dose, new picks included, decays before a
  round uses it, so repeated picks at dose d level off at λ·d / (1 − λ) during a round, not d / (1 − λ): 1 for λ = 0.5,
  0.49 for 0.33, 0.25 for 0.2 (at d = 1). The code follows the stated decay rule; the runs are valid but more weakly
  steered than planned. Report and code comments corrected; earlier entries here left as written.
