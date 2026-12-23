# VSS-13: Chore: Regenerate the self-steering figures from the reruns at the slower decay

**Status:** Todo · **Owner:** Claude, reviewed by Francisco · **Branch:** `figures-rerun` (worktree `../self-steering-figures`) · **PR:** none yet
**Folder:** `experiments/VSS-13-regenerate-figures/` · **Created:** 2026-12-23 · **Updated:** 2026-12-23

## Goal

The figures in the paper, the post and the reports show the original decaying runs, where the steering was weaker than
planned. VSS-12 repeated those runs with a slower decay. Replace the figures with versions made from the VSS-12 data, and
list each sentence that no longer matches them. No new GPU runs and no judge calls: all data exists.

## Which figures

| Figure | Shows | Action |
|---|---|---|
| Paper Fig. 2, `paper/figures/fig2_drift_flow.pdf` | where chains end, Qwen3-8B and Gemma 4 31B | regenerate |
| Post, `post_how_often` | take rate without a starting value, 9 runs | regenerate |
| Post, `post_which_values` | picked values, first menu item left out | regenerate, after step 2 |
| Post, `post_where_chains_end` | where chains end, 6 models | regenerate |
| `paper/lesswrong/figures/{take_rates,outcomes}` | older drafts, not used in the post | regenerate, same script |
| Flow figures of VSS-8, 9, 10 and 11 (`drift_flow`, `drift_flow_groups`) | where chains end | new versions in the VSS-13 folder; the originals stay |
| VSS-8 `basin_flow`, `drift_bars` | earlier attempts, not used | leave |
| VSS-7 `decay_overview` | decay against no decay, Qwen3-8B | regenerate the decay part in the VSS-13 folder; the no-decay chains stay the same |
| Paper Fig. 1; figures of VSS-1, `iterated-self-steering`, `schwartz-value-vectors` | schematic, no-decay runs, vector checks | not affected |
| Video, clip `03-results` | Paper Fig. 2 with typed-in counts, and "61%" / "39%" | see decision 2 |

The old report folders keep their figures because those reports describe the original runs.

## Plan

1. **One table.** `build_table.py` turns `logs/VSS-12/states.parquet` into the format that the figure scripts read
   (`model`, `variant`, `condition`, `run`), extra Qwen3 chains included. Check: chain counts per run and starting value
   equal those of the original tables.
2. **Menu positions.** VSS-12's `menu_positions.py` finds only 77 of 479 picks for "Qwen3-8B, no value words", because that
   menu renames the values. Map the names back. Check: a position for every pick in all 9 runs, and the same script
   reproduces the counts in `logs/menu_positions_all.parquet` on the original logs.
3. **Test the scripts on the old data first.** Copy the figure scripts into the VSS-13 folder, with the data path as an
   argument. Run them on the original tables; the numbers must equal the published ones. Only then use the new table.
4. **Figures.** Same design, order and colours as now. Write all of them to the VSS-13 folder, look at each one, and
   compare old and new side by side. New small groups may need label fixes: Gemma now has more than one end group.
5. **Report.** `report.ipynb`: old and new version of each figure, one takeaway each, and the list of sentences to change.
6. **After review:** copy the approved figures to `paper/`, rebuild the paper PDF, and upload the table to S3. Francisco
   replaces the images in the Google Doc of the post.

## What will change (trial run, 2026-12-23)

The numbers below come from a trial run of `post_numbers.py` on the new data.

| Claim now | Where | With the reruns |
|---|---|---|
| Gemma 4 31B always ends on openness (61% novelty, 39% independent thought) | paper, post, video | 89% openness (77% novelty, 8% independent thought) |
| Both Gemma models end on openness from all starts | post | 89% (31B), 94% (12B) |
| None of Gemma's chains end on self-enhancement | paper | 2% |
| Unsteered, Gemma only ever picks openness | paper | 95% of picks |
| About half of Qwen3-8B's chains go back to unsteered | paper, post, video | 37% |
| A quarter of Granite's chains go back to unsteered | post | 7% |
| 94% of MiniCPM's chains go back to unsteered | post | 84% |
| Granite applies a vector about twice as often as Qwen3-8B; Qwen3-4B about four times | post | 74% and 62%, against 27%: 2.7 and 2.3 times |
| Self-enhancement gets 0% to 3% of picks | post | 0% to 5% |
| Steering keeps 50% / 33% / 20% of its strength per round | paper, post | 60% Qwen3, 40% Gemma 4 31B, 50% Gemma 4 12B, 56% Granite and MiniCPM |

These still hold: the Gemma models apply a vector in every round when they start unsteered; MiniCPM almost never does (5%);
five of six models mostly pick openness; Qwen3-4B mostly picks self-transcendence (63%); power starts rarely last (at most
5% stay, Qwen3-4B 13%); novelty reinforces itself on Gemma 4 31B (86%, was 74%).

New: 24 of 1,180 Qwen3-8B chains and 1 of 200 Gemma 4 31B chains break down before round 10. Count them by their last state, as
VSS-12 does, and say so in the captions.

## Decisions for Francisco

1. **Paper: change it or not?** If the submitted version is final, keep its figure and add the reruns as a note. Otherwise
   replace Fig. 2 and the text together. Recommended: change figure and text only in versions that are still open.
2. **Video.** Recommended: leave it. It shows the original runs, and its spoken claims still hold in direction. A change
   needs new typed-in counts and a new render.

The text of the paper and the post is Francisco's; this plan only lists what must change.

## Done when

Each figure above has a version from the reruns that Francisco has approved, and no sentence in the paper or the post
contradicts its figure.

## Log
- 2026-12-23: created at Francisco's request. Not started.
