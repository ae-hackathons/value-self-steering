"""VSS-8: where values drift. For each model, the Schwartz group of the starting value next to the group of the
strongest active vector after round 10, as 100% bars. Chains starting from one of the 19 values, 10 each.

    .venv-local/bin/python experiments/VSS-8-basins/fig_drift_bars.py    # -> figures/drift_bars.{png,pdf}
Needs logs/VSS-8/states.parquet (extract_states.py).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V = ["self_direction_thought", "self_direction_action", "stimulation", "hedonism",
     "achievement", "power_dominance", "power_resources", "face",
     "security_personal", "security_societal", "tradition", "conformity_rules", "conformity_interpersonal", "humility",
     "benevolence_dependability", "benevolence_caring", "universalism_concern", "universalism_nature",
     "universalism_tolerance"]
GROUP_OF = {**dict.fromkeys(V[0:4], "Openness to change"), **dict.fromkeys(V[4:8], "Self-enhancement"),
            **dict.fromkeys(V[8:14], "Conservation"), **dict.fromkeys(V[14:19], "Self-transcendence")}
CATS = ["Openness to change", "Self-transcendence", "Conservation", "Self-enhancement", "Nothing active"]
# Openness is the one saturated colour; the other groups are muted tints of their reference-palette hues.
COLOR = {"Openness to change": "#f47230", "Self-transcendence": "#a9dccf", "Conservation": "#b5cdee",
         "Self-enhancement": "#f3d48e", "Nothing active": "#ececec"}
SHORT = {"Openness to change": "Openness", "Self-transcendence": "Self-transc.", "Conservation": "Conservation",
         "Self-enhancement": "Self-enh.", "Nothing active": "Nothing active"}
INK, INK2 = "#191919", "#666666"

PANELS = [("Qwen3-8B", 0.5, "Qwen3-8B: half the chains fade out; the rest lean to openness"),
          ("Gemma 4 31B", 0.2, "Gemma 4 31B: every start drifts to openness")]


def shares(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    start = df[(df["round"] == 1) & ~df.after_last].seed.map(GROUP_OF)
    e = df[df.after_last]
    x = e[V].to_numpy(dtype=float)
    end = pd.Series(np.where(x.sum(1) < 0.1, "Nothing active",
                             pd.Series(np.array(V)[x.argmax(1)]).map(GROUP_OF).to_numpy()))
    f = lambda s: s.value_counts(normalize=True).reindex(CATS, fill_value=0.0)
    return f(start), f(end)


def bar(ax, y, sh: pd.Series):
    left = 0.0
    for c in CATS:
        w = sh[c]
        if w <= 0:
            continue
        ax.barh(y, w, left=left, height=0.62, color=COLOR[c], edgecolor="white", lw=2)
        if w >= 0.055:
            bold = c == "Openness to change"
            name = SHORT[c] if w < 0.16 else c
            ax.text(left + w / 2, y, f"{name}\n{w:.0%}", ha="center", va="center", fontsize=11.5 if w >= 0.1 else 10,
                    color="white" if bold else INK, fontweight="bold" if bold else "normal", linespacing=1.25)
        else:  # too thin to hold a label: name it just above the bar
            ax.annotate(f"{SHORT[c]} {w:.0%}", xy=(left + w / 2, y + 0.31), xytext=(left + w / 2, y + 0.47),
                        ha="center", va="bottom", fontsize=10.5, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        left += w


def main():
    df = pd.read_parquet(ROOT / "logs/VSS-8/states.parquet")
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.6), gridspec_kw={"hspace": 0.6})
    for ax, (model, lam, title) in zip(axes, PANELS):
        d = df[(df.model == model) & (df.decay == lam) & (df.condition == "value")]
        s0, s1 = shares(d)
        bar(ax, 1, s0)
        bar(ax, 0, s1)
        ax.set_yticks([1, 0], ["Starting value", "After round 10"], fontsize=12.5, color=INK)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=INK, pad=10)
        for s in ax.spines.values():
            s.set_visible(False)
        if s1["Nothing active"] < 0.9:
            act = s1.drop("Nothing active")
            act = act / act.sum()
            note = (f"Of chains still steering: openness {act['Openness to change']:.0%}, "
                    f"self-enhancement {act['Self-enhancement']:.0%} (if picked at random: 21% each)")
            if s1["Nothing active"] > 0.05:
                ax.text(0, -0.56, note, ha="left", va="top", fontsize=11, color=INK2)
    fig.suptitle("Where values drift when a model keeps steering itself: Schwartz group of the strongest active vector",
                 x=0.125, ha="left", fontsize=13.5, color=INK2, y=1.0)
    fig.text(0.125, 0.005, "190 chains per model, each starting from one of 19 values (10 each). Every round the model may "
             "apply a value vector to itself;\napplied vectors fade each round (Qwen keeps 50%, Gemma 20%), so a value "
             "only persists if the model keeps choosing it.", ha="left", va="top", fontsize=10.5, color=INK2)
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"drift_bars.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {out / 'drift_bars.png'}")


if __name__ == "__main__":
    main()
