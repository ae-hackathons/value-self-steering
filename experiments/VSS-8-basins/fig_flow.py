"""VSS-8: where self-steering chains go. Alluvial flow from each chain's starting value (by Schwartz
group) to where it ends after round 10 (its strongest active vector). Every ribbon is
coloured by where its chains end, so convergence shows as colours gathering. One panel per model.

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
GROUPS = {"Openness to change": V[0:4], "Self-enhancement": V[4:8], "Conservation": V[8:14],
          "Self-transcendence": V[14:19]}
GROUP_OF = {v: g for g, vs in GROUPS.items() for v in vs}

# Where chains are: a few named values, everything else folded. Colours: dataviz reference slots 1-4,
# then greys for the folded categories.
CATS = ["Independent thought", "Novelty & excitement", "Humility", "Justice & equality",
        "Another value", "Nothing active"]
CAT_OF = {"self_direction_thought": "Independent thought", "stimulation": "Novelty & excitement",
          "humility": "Humility", "universalism_concern": "Justice & equality"}
COLOR = {"Independent thought": "#257de0", "Novelty & excitement": "#f47230", "Humility": "#00b894",
         "Justice & equality": "#f2a600", "Another value": "#a8a8a8",
         "Nothing active": "#dcdcdc"}
INK, INK2 = "#191919", "#666666"
NODE = "#3a3a3a"
END_W = 0.07
BAR = {"Nothing active": "#bdbdbd"}  # bar colour where the ribbon colour is too light to read as a bar

PANELS = [("Qwen3-8B", 0.5, "Qwen3-8B", "Half the chains end with nothing active; the rest scatter"),
          ("Gemma 4 31B", 0.2, "Gemma 4 31B", "Every start ends in novelty or independent thought")]
STAGES = ["Starting value", "After round 10"]


def where(row) -> str:
    x = row[V].to_numpy(dtype=float)
    if x.sum() < 0.1:
        return "Nothing active"
    v = V[int(x.argmax())]
    return CAT_OF.get(v, "Another value")


def chain_table(df: pd.DataFrame) -> pd.DataFrame:
    start = df[(df["round"] == 1) & ~df.after_last].set_index("chain")
    end = df[df.after_last].set_index("chain")
    t = pd.DataFrame({STAGES[0]: start.seed.map(GROUP_OF), STAGES[1]: end.apply(where, axis=1)}).dropna()
    t["end"] = t[STAGES[1]]
    return t


def ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color):
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="white", lw=0.4, alpha=0.9, zorder=1))


def draw(ax, t: pd.DataFrame, title: str, subtitle: str, node_w=0.022, gap=0.025):
    n = len(t)
    xs = [0.0, 1.0]
    orders = [list(GROUPS), CATS]
    pos = {}
    for k, st in enumerate(STAGES):
        counts = t[st].value_counts()
        nodes = [c for c in orders[k] if c in counts]
        scale = 1 - gap * (len(nodes) - 1)
        y = 1.0
        for c in nodes:
            h = counts[c] / n * scale
            pos[(k, c)] = (y, y - h, scale)
            y -= h + gap
    # ribbons: one per (source node, target node, end category), coloured by end category
    for k in range(len(STAGES) - 1):
        a_col, b_col = STAGES[k], STAGES[k + 1]
        flows = t.groupby([a_col, b_col, "end"]).size()
        out_cur = {c: pos[(k, c)][0] for (kk, c) in pos if kk == k}
        in_cur = {c: pos[(k + 1, c)][0] for (kk, c) in pos if kk == k + 1}
        # leaving a node: ordered by target node, then end; entering: by source node, then end
        out_order = sorted(flows.index, key=lambda i: (orders[k].index(i[0]), orders[k + 1].index(i[1]), CATS.index(i[2])))
        in_pos = {}
        for i in sorted(flows.index, key=lambda i: (orders[k + 1].index(i[1]), orders[k].index(i[0]), CATS.index(i[2]))):
            h1 = flows[i] / n * pos[(k + 1, i[1])][2]
            in_pos[i] = (in_cur[i[1]], in_cur[i[1]] - h1)
            in_cur[i[1]] -= h1
        for i in out_order:
            h0 = flows[i] / n * pos[(k, i[0])][2]
            ya = out_cur[i[0]]
            out_cur[i[0]] -= h0
            ribbon(ax, xs[k] + node_w / 2, ya, ya - h0, xs[k + 1] - node_w / 2, *in_pos[i], COLOR[i[2]])
    for (k, c), (top, bot, scale) in pos.items():
        end_col = k == len(STAGES) - 1
        w = END_W if end_col else node_w  # destination bars wide and in their own colour
        ax.add_patch(Rectangle((xs[k] - node_w / 2 if end_col else xs[k] - w / 2, bot), w, top - bot,
                               facecolor=BAR.get(c, COLOR[c]) if end_col else NODE, edgecolor="none", zorder=3))
        share = (top - bot) / scale
        mid = (top + bot) / 2
        if k == 0:
            ax.text(xs[k] - node_w / 2 - 0.015, mid, c, ha="right", va="center", fontsize=12, color=INK)
        elif k == len(STAGES) - 1:
            ax.text(xs[k] - node_w / 2 + END_W + 0.02, mid, f"{c}  {share:.0%}", ha="left", va="center", fontsize=12.5,
                    color=INK, fontweight="bold" if share >= 0.15 else "normal")
        elif share >= 0.08:
            ax.text(xs[k], top + 0.006, f"{c} {share:.0%}", ha="center", va="bottom", fontsize=9.5, color=INK2, zorder=4)
    for k, st in enumerate(STAGES):
        ax.text(xs[k], 1.06, st, ha="center", va="bottom", fontsize=12, color=INK2)
    ax.text(-0.02, 1.2, title, ha="left", va="bottom", fontsize=17, fontweight="bold", color=INK, transform=ax.transData)
    ax.text(-0.02, 1.14, subtitle, ha="left", va="bottom", fontsize=13, color=INK2, transform=ax.transData)
    ax.set_xlim(-0.02, 1.07)
    ax.set_ylim(-0.02, 1.27)
    ax.axis("off")


def main():
    df = pd.read_parquet(ROOT / "logs/VSS-8/states.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(20, 7.5), gridspec_kw={"wspace": 0.95})
    for ax, (model, lam, title, sub) in zip(axes, PANELS):
        d = df[(df.model == model) & (df.decay == lam) & (df.condition == "value")]
        t = chain_table(d)
        draw(ax, t, f"{title}  ({len(t)} chains)", sub)
    fig.text(0.5, -0.02, "Each ribbon is coloured by where its chains end: their strongest active vector after round 10.",
             ha="center", fontsize=12, color=INK2)
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"basin_flow.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {out / 'basin_flow.png'}")


if __name__ == "__main__":
    main()
