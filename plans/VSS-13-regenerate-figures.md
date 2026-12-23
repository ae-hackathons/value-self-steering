# VSS-13: Chore: Regenerate the self-steering figures from the reruns at the slower decay

**Status:** Done · **Owner:** Claude, reviewed by Francisco · **Branch:** `figures-rerun` (worktree `../self-steering-figures`) · **PR:** none (merged to main 2026-12-23)
**Folder:** `paper/lesswrong/` · **Created:** 2026-12-23 · **Updated:** 2026-12-23

## Goal

One script makes all figures of the LessWrong post, from the current data (the VSS-12 reruns). Text is out of scope: the
post is new and has no numbers yet. The two-pager is finished and does not change (Francisco, 2026-12-23).

## Result

`paper/lesswrong/make_figures.py` reads `logs/VSS-12/{states,menu_positions}.parquet` and writes `post_how_often`,
`post_which_values`, `post_where_chains_end` and `drift_flow_two_models` (png and pdf) to `paper/lesswrong/figures/`. It
also prints the plotted numbers. To use newer data, change `RUNS` at the top. The figures in the old report folders stay
as they are, because those reports describe the original runs.

## Done when

Francisco has approved the figures, and the branch is merged.

## Log
- 2026-12-23: created at Francisco's request, then reduced to the figures only. Script and figures done. It replaces
  `post_figures.py`, `post_numbers.py` and `flow_lib.py`, and the unused drafts `take_rates` and `outcomes`.
  `menu_positions.py` now maps the renamed menu entries of "no value words" back to the values (479 of 479 picks found,
  was 77).
- 2026-12-23: Merged. The new `menu_positions.parquet` is on S3, and the figures are in
  `s3://retreat-2026/value-self-steering/VSS-13-regenerate-figures/figures/`. The three data figures and the numbers in
  Francisco's Google Doc of the post are updated.
- 2026-12-23: Figures redone for the new results section (branch `post-results-figures`, merged): steering check with an
  example, models only in the main figures, ablations in their own figure, four more flow plots for the appendix. The
  steering-check tables are in `s3://retreat-2026/value-self-steering/VSS-13-regenerate-figures/validation/`, built by
  `collect_validation.py`; `collect_prompts.py` writes the prompts for the appendix. All are in Francisco's Google Doc.
- 2026-12-23: The "where chains end" figures now include the chains without a starting value ("Unsteered", drawn with the
  weight of one starting value; branch `flow-unsteered-start`, merged). S3 and the Google Doc have the new versions.
