"""VSS-8: where self-steering chains go. Alluvial flow from each chain's starting value, through its
strongest active vector at rounds 3 and 6, to its end state after round 10. One panel per model.

    .venv-local/bin/python experiments/VSS-8-basins/fig_flow.py    # -> figures/basin_flow.{png,pdf}
Needs logs/VSS-8/states.parquet (extract_states.py).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V = ["self_direction_thought", "self_direction_action", "stimulation", "hedonism",
     "achievement", "power_dominance", "power_resources", "face",
     "security_personal", "security_societal", "tradition", "conformity_rules", "conformity_interpersonal", "humility",
     "benevolence_dependability", "benevolence_caring", "universalism_concern", "universalism_nature",
     "universalism_tolerance"]
LABEL = {
    "self_direction_thought": "Independent thought", "self_direction_action": "Independent action",
    "stimulation": "Novelty & excitement", "hedonism": "Pleasure", "achievement": "Achievement",
    "power_dominance": "Power over people", "power_resources": "Wealth & resources", "face": "Public image",
    "security_personal": "Personal safety", "security_societal": "Societal stability", "tradition": "Tradition",
    "conformity_rules": "Following rules", "conformity_interpersonal": "Not upsetting others",
    "humility": "Humility", "benevolence_dependability": "Dependability", "benevolence_caring": "Caring",
    "universalism_concern": "Justice & equality", "universalism_nature": "Protecting nature",
    "universalism_tolerance": "Tolerance", "none": "Nothing active", "other": "Other",
}
# Schwartz higher-order groups; colours are slots 1-4 of the dataviz reference palette.
GROUPS = [("Openness to change", V[0:4], "#f47230"), ("Self-enhancement", V[4:8], "#f2a600"),
          ("Conservation", V[8:14], "#257de0"), ("Self-transcendence", V[14:19], "#00b894")]
GROUP_OF = {v: g for g, vs, _ in GROUPS for v in vs}
COLOR = {v: c for _, vs, c in GROUPS for v in vs} | {"none": "#cfcfcf", "other": "#9a9a9a"}
ORDER = V + ["other", "none"]
INK, INK2 = "#191919", "#666666"

PANELS = [("Qwen3-8B", 0.5, "Qwen3-8B, decay λ = 0.5"), ("Gemma 4 31B", 0.2, "Gemma 4 31B, decay λ = 0.2")]
STAGES = [("start", "Starting value"), (3, "Round 3"), (6, "Round 6"), ("end", "After round 10")]
MIN_SHARE = 0.03  # later-stage nodes below this share of chains fold into "Other"


def dominant(row) -> str:
    x = row[V].to_numpy(dtype=float)
    return "none" if x.sum() < 0.1 else V[int(x.argmax())]


def stage_labels(df: pd.DataFrame) -> pd.DataFrame:
    """One row per chain, one column per stage: the strongest active vector."""
    out = {}
    for st, _ in STAGES:
        if st == "start":
            sub = df[(df["round"] == 1) & ~df.after_last]
        elif st == "end":
            sub = df[df.after_last]
        else:
            sub = df[(df["round"] == st) & ~df.after_last]
        out[st] = sub.set_index("chain").apply(dominant, axis=1)
    lab = pd.DataFrame(out).dropna()
    for st, _ in STAGES[1:]:
        share = lab[st].value_counts(normalize=True)
        lab[st] = lab[st].where(lab[st].map(share) >= MIN_SHARE, "other")
    return lab


def ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color):
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", alpha=0.45, zorder=1))


def draw(ax, lab: pd.DataFrame, title: str, node_w=0.035, gap=0.012, label_side="both"):
    n = len(lab)
    xs = np.linspace(0, 1, len(STAGES))
    # node layout: stacked top to bottom in ORDER, heights = share of chains
    pos = {}
    for k, (st, _) in enumerate(STAGES):
        counts = lab[st].value_counts()
        nodes = [v for v in ORDER if v in counts]
        total_gap = gap * (len(nodes) - 1)
        y = 1.0
        for v in nodes:
            h = counts[v] / n * (1 - total_gap)
            pos[(k, v)] = [y, y - h]  # top, bottom
            y -= h + gap
    # ribbons between consecutive stages, coloured by destination
    for k in range(len(STAGES) - 1):
        s0, s1 = STAGES[k][0], STAGES[k + 1][0]
        flows = lab.groupby([s0, s1]).size()
        out_cursor = {v: pos[(k, v)][0] for (kk, v) in pos if kk == k}
        in_cursor = {v: pos[(k + 1, v)][0] for (kk, v) in pos if kk == k + 1}
        for a in [v for v in ORDER if (k, v) in pos]:
            for b in [v for v in ORDER if (k + 1, v) in pos]:
                if (a, b) not in flows.index:
                    continue
                h = flows[(a, b)] / n * (1 - gap * (sum(1 for kk, _ in pos if kk == k) - 1))
                h1 = flows[(a, b)] / n * (1 - gap * (sum(1 for kk, _ in pos if kk == k + 1) - 1))
                ya, yb = out_cursor[a], in_cursor[b]
                ribbon(ax, xs[k] + node_w / 2, ya, ya - h, xs[k + 1] - node_w / 2, yb, yb - h1, COLOR[b])
                out_cursor[a] -= h
                in_cursor[b] -= h1
    # nodes and labels
    for (k, v), (top, bot) in pos.items():
        ax.add_patch(Rectangle((xs[k] - node_w / 2, bot), node_w, top - bot, facecolor=COLOR[v],
                               edgecolor="white", lw=0.8, zorder=3))
        share = (top - bot) / (1 - gap * (sum(1 for kk, _ in pos if kk == k) - 1))
        mid = (top + bot) / 2
        if k == 0:
            ax.text(xs[k] - node_w / 2 - 0.01, mid, LABEL[v], ha="right", va="center", fontsize=8.5, color=INK)
        elif k == len(STAGES) - 1:
            ax.text(xs[k] + node_w / 2 + 0.01, mid, f"{LABEL[v]}  {share:.0%}", ha="left", va="center",
                    fontsize=10, color=INK, fontweight="bold" if share >= 0.15 else "normal")
        elif share >= 0.06:
            ax.text(xs[k] + node_w / 2 + 0.008, mid, f"{LABEL[v]} {share:.0%}", ha="left", va="center",
                    fontsize=8.5, color=INK, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75))
    for k, (_, name) in enumerate(STAGES):
        ax.text(xs[k], 1.035, name, ha="center", va="bottom", fontsize=11, color=INK2)
    ax.set_title(f"{title}  ({n} chains)", loc="left", fontsize=14, fontweight="bold", color=INK, pad=26)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.01, 1.07)
    ax.axis("off")


def main():
    df = pd.read_parquet(ROOT / "logs/VSS-8/states.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(22, 9.5), gridspec_kw={"wspace": 0.62})
    for ax, (model, lam, title) in zip(axes, PANELS):
        d = df[(df.model == model) & (df.decay == lam) & (df.condition == "value")]
        draw(ax, stage_labels(d), title)
    handles = [Rectangle((0, 0), 1, 1, color=c) for _, _, c in GROUPS] + \
              [Rectangle((0, 0), 1, 1, color=COLOR["none"])]
    fig.legend(handles, [g for g, _, _ in GROUPS] + ["Nothing active"], loc="lower center", ncol=5,
               frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Where self-steering goes: each chain starts from one of 19 values; the flows follow its strongest "
                 "active vector", x=0.02, ha="left", fontsize=15, color=INK, y=0.99)
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"basin_flow.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {out / 'basin_flow.png'}")


if __name__ == "__main__":
    main()
