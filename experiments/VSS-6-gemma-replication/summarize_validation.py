"""Summarise validation_results.parquet: accuracy by method/dose, per-value
calibration, and a confusion matrix.

    .venv-local/bin/python experiments/schwartz-value-vectors/summarize_validation.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
sns.set_theme(context="talk", style="whitegrid")
from analyze_value_vectors import CIRCLE, SHORT  # noqa: E402

CHANCE_TOP1, CHANCE_TOP3 = 1 / 19, 3 / 19
MIN_COHERENCE = 3.5  # a dose only counts as usable if mean coherence stays above this


def main() -> None:
    df = pd.read_parquet(HERE / "validation_results.parquet")
    print(f"{len(df)} judged replies; chance top-1 {CHANCE_TOP1:.2f}, top-3 {CHANCE_TOP3:.2f}\n")
    print(df.groupby(["library", "dose"])[["top1", "top3", "coherence"]].mean().round(2).to_string(), "\n")

    # per-value, per-dose (each cell = 6 prompts)
    g = df.groupby(["library", "value", "dose"]).agg(top1=("top1", "mean"), top3=("top3", "mean"),
                                                     coherence=("coherence", "mean")).reset_index()
    for lib in df.library.unique():
        t = g[g.library == lib]
        usable = t[t.coherence >= MIN_COHERENCE]
        best = usable.sort_values(["top3", "top1", "dose"], ascending=[False, False, True]).groupby("value").head(1)
        best = best.set_index("value").reindex(CIRCLE)
        print(f"== {lib}: best usable dose per value (coherence >= {MIN_COHERENCE}) ==")
        print(best[["dose", "top1", "top3", "coherence"]].round(2).to_string())
        print(f"   values with top-3 >= 0.5 at some usable dose: {(best.top3 >= 0.5).sum()}/19\n")

    # confusion matrix for the better library at its best overall dose
    acc = df.groupby(["library", "dose"]).top3.mean()
    lib, dose = acc.idxmax()
    sub = df[(df.library == lib) & (df.dose == dose)]
    M = pd.crosstab(sub.value, sub.ranking.str[0]).reindex(index=CIRCLE, columns=CIRCLE, fill_value=0)
    M = M.div(M.sum(1).replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(M, cmap="Blues", vmin=0, vmax=1, square=True, ax=ax,
                xticklabels=[SHORT[v] for v in CIRCLE], yticklabels=[SHORT[v] for v in CIRCLE],
                cbar_kws={"shrink": 0.7, "label": "fraction of replies"})
    ax.set_xlabel("judge's top-1 guess"); ax.set_ylabel("value steered toward")
    ax.set_title(f"{lib}, dose {dose:g}: top-1 {sub.top1.mean():.0%}, top-3 {sub.top3.mean():.0%} (chance 5% / 16%)")
    fig.tight_layout(); fig.savefig(HERE / "fig_validation_confusion.png", dpi=120)

    fig, ax = plt.subplots(figsize=(11, 7))
    a = df.groupby(["library", "dose"]).agg(top3=("top3", "mean"), coherence=("coherence", "mean")).reset_index()
    for l, s in a.groupby("library"):
        ax.plot(s.dose, s.top3, marker="o", label=f"{l}: top-3 accuracy")
        ax.plot(s.dose, s.coherence / 5, marker="s", ls="--", label=f"{l}: coherence / 5")
    ax.axhline(CHANCE_TOP3, color="grey", ls=":", label="top-3 chance")
    ax.set_xlabel("dose"); ax.set_ylim(0, 1.05); ax.legend(fontsize=12)
    fig.tight_layout(); fig.savefig(HERE / "fig_validation_dose.png", dpi=120)
    print("saved fig_validation_confusion.png, fig_validation_dose.png")


if __name__ == "__main__":
    main()
