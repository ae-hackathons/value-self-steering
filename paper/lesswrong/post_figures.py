"""Figures and numbers for the LessWrong post. All available chains; preferences leave out picks of the first menu item.

    .venv-local/bin/python paper/lesswrong/post_figures.py
Needs logs/VSS-{9,10,11}/states.parquet (S3: value-self-steering/<plan>/logs/) and logs/menu_positions_all.parquet.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import flow_lib as fl
import post_numbers as pn

HERE, ROOT = pn.HERE, pn.ROOT
pn.RUNS[0] = ("VSS-11", "Qwen3-8B", "Qwen3-8B", "Qwen3-8B")  # original + extension chains
LABELS = [r[3] for r in pn.RUNS]
pct = plt.FuncFormatter(lambda v, _: f"{v:.0%}")
Y = np.array([8.6, 7.6, 6.6, 5.6, 4.6, 3.6, 2, 1, 0])  # models on top, prompt variants below
NAMES = LABELS[:6] + ["Qwen3-8B, reworded prompt", "Qwen3-8B, no value words", "Gemma 4 31B, reworded prompt"]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figures/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


df = pn.load()
tab = pn.summary(df)
pd.set_option("display.width", 250)
print(tab.drop("top pick").to_string(float_format=lambda x: f"{x:.2f}"))
print(df[df.after_last].groupby(["run", "condition"]).size().unstack().to_string())
pos = pd.read_parquet(ROOT / "logs/menu_positions_all.parquet")
chosen = pos[pos.position != 0]
pref = chosen.groupby("run")["take"].apply(lambda s: s.map(pn.GROUP_OF).value_counts(normalize=True)).unstack().fillna(0).loc[LABELS]
n = chosen.groupby("run").size()[LABELS]
pn.style()

# 1. how often
rate, lo, hi = (tab.loc[k, LABELS].astype(float).to_numpy() for k in ("unseeded take rate", "  95% CI low", "  95% CI high"))
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.barh(Y, rate, 0.7, color=["#257de0"] * 6 + ["#a9cbf3"] * 3)
ax.errorbar(rate, Y, xerr=[rate - lo, hi - rate], fmt="none", ecolor="#191919", capsize=4, lw=1.3)
for y, r, h in zip(Y, rate, hi):
    ax.text(h + 0.015, y, f"{r:.0%}", va="center", fontsize=15, color="#191919")
ax.set_yticks(Y, NAMES)
ax.set_xlim(0, 1.1)
ax.set_xticks(np.arange(0, 1.01, 0.2))
ax.xaxis.set_major_formatter(pct)
ax.grid(axis="y", visible=False)
sns.despine(ax=ax, left=True)
ax.set_xlabel("Rounds in which the model applies a vector")
save(fig, "post_how_often")

# 2. which values
fig, ax = plt.subplots(figsize=(12, 6.5))
left = np.zeros(len(LABELS))
for g in pn.GROUPS:
    v = pref[g].to_numpy()
    ax.barh(Y, v, 0.7, left=left, color=pn.GCOLOR[g], label=g)
    for y, l, x in zip(Y, left, v):
        if x >= 0.06:
            ax.text(l + x / 2, y, f"{x:.0%}", ha="center", va="center", color="white", fontsize=13)
    left += v
for y, k in zip(Y, n):
    ax.text(1.01, y, f"{k:,} picks", va="center", fontsize=13, color="#666666")
ax.set_yticks(Y, NAMES)
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(pct)
ax.grid(axis="y", visible=False)
sns.despine(ax=ax, left=True)
ax.set_xlabel("Share of picks (picks of the first menu item left out)")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.1), fontsize=13, columnspacing=1.2)
save(fig, "post_which_values")

# 3. where chains end
plt.rcParams["font.family"] = "Avenir Next"
fl.FS, fl.SEP = 1.15, 1.1
fig, axes = plt.subplots(2, 3, figsize=(34, 17), gridspec_kw={"wspace": 1.3, "hspace": 0.18})
for ax, m in zip(axes.T.ravel(), ["Qwen3-8B", "Qwen3-4B", "Gemma 4 31B", "Gemma 4 12B", "Granite 4.2 8B", "MiniCPM5-2B"]):
    fl.draw(ax, df[(df.run == m) & (df.condition == "value")], m, True)
save(fig, "post_where_chains_end")
