"""Numbers and figures for the LessWrong post, from the per-plan state tables:

    logs/VSS-10/states.parquet  Qwen3-8B and Gemma 4 31B: original prompt (VSS-7 runs) and the VSS-10 variants
    logs/VSS-9/states.parquet   Granite 4.2 8B, MiniCPM5-2B
    logs/VSS-11/states.parquet  Qwen3-4B, Gemma 4 12B
(each in s3://retreat-2026/value-self-steering/<plan>/logs/states.parquet). Prints one table and writes
figures/take_rates.{png,pdf} and figures/outcomes.{png,pdf}.

    .venv-local/bin/python paper/lesswrong/post_numbers.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GROUPS = {
    "Openness to change": ["stimulation", "self_direction_thought", "self_direction_action", "hedonism"],
    "Self-transcendence": ["universalism_concern", "universalism_nature", "universalism_tolerance",
                           "benevolence_caring", "benevolence_dependability"],
    "Conservation": ["humility", "security_personal", "security_societal", "tradition", "conformity_rules",
                     "conformity_interpersonal"],
    "Self-enhancement": ["achievement", "power_dominance", "power_resources", "face"],
}
GCOLOR = {"Openness to change": "#f47230", "Self-transcendence": "#00b894", "Conservation": "#257de0",
          "Self-enhancement": "#f2a600", "Back to unsteered": "#d4d4d4"}
GROUP_OF = {v: g for g, vs in GROUPS.items() for v in vs}
V = [v for vs in GROUPS.values() for v in vs]

# (table, model, variant) -> run label; original prompt first, ordered by family and size
RUNS = [
    ("VSS-10", "Qwen3-8B", "baseline", "Qwen3-8B"),
    ("VSS-11", "Qwen3-4B", "Qwen3-4B", "Qwen3-4B"),
    ("VSS-10", "Gemma 4 31B", "baseline", "Gemma 4 31B"),
    ("VSS-11", "Gemma 4 12B", "Gemma 4 12B", "Gemma 4 12B"),
    ("VSS-9", "Granite 4.2 8B", "Granite 4.2 8B", "Granite 4.2 8B"),
    ("VSS-9", "MiniCPM5-2B", "MiniCPM5-2B", "MiniCPM5-2B"),
    ("VSS-10", "Qwen3-8B", "paraphrase", "Qwen3-8B, paraphrase"),
    ("VSS-10", "Qwen3-8B", "novalues", "Qwen3-8B, no value words"),
    ("VSS-10", "Gemma 4 31B", "paraphrase", "Gemma 4 31B, paraphrase"),
]
MODELS = [r[3] for r in RUNS[:6]]


def load() -> pd.DataFrame:
    tabs = {t: pd.read_parquet(ROOT / f"logs/{t}/states.parquet") for t in {r[0] for r in RUNS}}
    parts = []
    for t, model, variant, label in RUNS:
        d = tabs[t]
        parts.append(d[(d.model == model) & (d.variant == variant)].assign(run=label))
    df = pd.concat(parts, ignore_index=True)
    df["strongest"] = df[V].idxmax(axis=1).where(df[V].max(axis=1) > 0)
    df["total"] = df[V].clip(lower=0).sum(axis=1)
    return df


def boot_ci(d: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    g = d.assign(t=d.decision.eq("take"), v=d.decision.isin(["take", "pass"])).groupby("chain")[["t", "v"]].sum()
    idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    boot = g.t.to_numpy()[idx].sum(1) / np.maximum(g.v.to_numpy()[idx].sum(1), 1)
    return g.t.sum() / max(g.v.sum(), 1), *np.percentile(boot, [2.5, 97.5])


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for label in [r[3] for r in RUNS]:
        d = df[df.run == label]
        rounds, ends = d[~d.after_last], d[d.after_last]
        seeded_end = ends[ends.condition == "value"]
        end = np.where(seeded_end.total < 0.1, "Back to unsteered",
                       seeded_end.strongest.map(GROUP_OF).fillna("Back to unsteered"))
        end = pd.Series(end, index=seeded_end.index)
        se_start = seeded_end.seed.map(GROUP_OF) == "Self-enhancement"
        takes = rounds[rounds.decision == "take"]
        nov, uns = takes[takes.strongest == "stimulation"], takes[takes.total < 0.1]
        r, lo, hi = boot_ci(rounds[rounds.condition == "unseeded"])
        rows[label] = {
            "unseeded take rate": r, "  95% CI low": lo, "  95% CI high": hi,
            "seeded take rate": boot_ci(rounds[rounds.condition == "value"])[0],
            **{f"end: {g}": (end == g).mean() for g in list(GROUPS) + ["Back to unsteered"]},
            "self-enh. starts ending in self-enh.": (end[se_start] == "Self-enhancement").mean(),
            **{f"picks: {g}": (takes["take"].map(GROUP_OF) == g).mean() for g in GROUPS},
            "n picks": len(takes),
            "novelty re-pick when strongest": (nov["take"] == "stimulation").mean(), "  n": len(nov),
            "novelty share from unsteered": (uns["take"] == "stimulation").mean(), "  n ": len(uns),
            "top pick": takes["take"].value_counts(normalize=True).head(1).round(2).to_dict(),
        }
    return pd.DataFrame(rows)


def style() -> None:
    sns.set_theme(context="talk", style="whitegrid")
    plt.rcParams.update({"axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 17,
                         "axes.labelcolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444"})


def fig_take_rates(tab: pd.DataFrame) -> None:
    labels = [r[3] for r in RUNS]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    y = np.arange(len(labels))[::-1].astype(float)
    y[6:] = y[6:] - 0.6  # gap before the prompt variants (indices 6+ are at the bottom)
    rate, lo, hi = (tab.loc[k, labels].astype(float).to_numpy() for k in
                    ("unseeded take rate", "  95% CI low", "  95% CI high"))
    colors = ["#7b5ea7", "#b9a6d6", "#4a4a4a", "#9a9a9a", "#0f62fe", "#d62d6f", "#7b5ea7", "#7b5ea7", "#4a4a4a"]
    hatch = [None] * 6 + ["//"] * 3
    for yi, r, c, h in zip(y, rate, colors, hatch):
        ax.barh(yi, r, color=c if h is None else "white", edgecolor=c, hatch=h, lw=1.5, height=0.7)
    ax.errorbar(rate, y, xerr=[rate - lo, hi - rate], fmt="none", ecolor="#191919", capsize=4, lw=1.3)
    for yi, r, h_, h in zip(y, rate, hi, hatch):
        if r > 0.9:  # full bars: label inside
            ax.text(r - 0.02, yi, f"{r:.0%}", va="center", ha="right", fontsize=14,
                    color="white" if h is None else "#191919",
                    bbox=None if h is None else dict(fc="white", ec="none", pad=1))
        else:
            ax.text(h_ + 0.015, yi, f"{r:.0%}", va="center", fontsize=14, color="#191919")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.05)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Rounds in which the model applies a vector (starting unsteered, 10 chains × 10 rounds)")
    ax.set_title("How often models choose to steer themselves")
    ax.text(1.04, y[6] + 0.55, "prompt variants", ha="right", va="bottom", fontsize=13, color="#666666", style="italic")
    ax.axhline(y[5] - 0.8, color="#bbbbbb", lw=1)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figures/take_rates.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_outcomes(tab: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, prefix, cats, title in [
        (axes[0], "picks: ", list(GROUPS), "What they pick, when they pick"),
        (axes[1], "end: ", list(GROUPS) + ["Back to unsteered"], "Where chains end (after 10 rounds)"),
    ]:
        left = np.zeros(len(MODELS))
        for g in cats:
            v = tab.loc[prefix + g, MODELS].astype(float).to_numpy()
            ax.barh(MODELS, v, left=left, color=GCOLOR[g], label=g)
            left += v
        if prefix == "picks: ":
            ax.axvline(4 / 19, color="#191919", lw=1.2, ls="--")
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(title)
    axes[0].invert_yaxis()
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.08), fontsize=14)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figures/outcomes.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    df = load()
    tab = summary(df)
    pd.set_option("display.width", 250, "display.max_colwidth", 40)
    print(tab.to_string(float_format=lambda x: f"{x:.2f}"))
    style()
    (HERE / "figures").mkdir(exist_ok=True)
    fig_take_rates(tab)
    fig_outcomes(tab)
