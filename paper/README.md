# Hackathon two-pager

- `main.tex`: the paper. Build with `tectonic main.tex` (or `latexmk -pdf main.tex`).
- `figures/fig1_loop.tex`: Figure 1, drawn in TikZ. Build with `tectonic figures/fig1_loop.tex` before the paper.
- `figures/fig2_drift_flow.pdf`: Figure 2, copied from `experiments/VSS-8-basins/figures/drift_flow_groups_paper.pdf`
  (branch `basins`, made by `fig_drift_flow.py`). Recopy if that figure changes.

LessWrong post: `lesswrong/make_figures.py` makes every figure in `lesswrong/figures/` from the current data (VSS-12).
It needs `states.parquet` and `menu_positions.parquet` in `logs/VSS-12/`.
