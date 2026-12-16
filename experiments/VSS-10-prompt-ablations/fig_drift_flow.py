"""VSS-10 copy of VSS-8's fig_drift_flow.py: one panel per prompt variant (Qwen3-8B, λ = 0.5).

VSS-8: where values drift. Left: the 19 starting values (10 chains each), stacked by Schwartz group.
Right: each chain's strongest active vector after round 10 (or nothing active). Ribbons run from each starting
group to each end value and fade from the start group's colour to the end group's colour.

    .venv-local/bin/python experiments/VSS-8-basins/fig_drift_flow.py
    # -> figures/drift_flow.{png,pdf} (a label per value) and drift_flow_groups.{png,pdf} (a label per group)
Needs logs/VSS-8/states.parquet (extract_states.py).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GROUPS = [
    ("Openness to change", ["stimulation", "self_direction_thought", "self_direction_action", "hedonism"], "#f47230"),
    ("Self-transcendence", ["universalism_concern", "universalism_nature", "universalism_tolerance",
                            "benevolence_caring", "benevolence_dependability"], "#00b894"),
    ("Conservation", ["humility", "security_personal", "security_societal", "tradition", "conformity_rules",
                      "conformity_interpersonal"], "#257de0"),
    ("Self-enhancement", ["achievement", "power_dominance", "power_resources", "face"], "#f2a600"),
]
V = [v for _, vs, _ in GROUPS for v in vs]
GROUP_OF = {v: g for g, vs, _ in GROUPS for v in vs}
NONE_LABEL = "Back to unsteered"  # all steering has faded (total active dose under 0.1)
GCOLOR = {g: c for g, _, c in GROUPS} | {"Nothing active": "#eeeeee"}  # very light: "faded out", not a destination
STRIP_COLOR = {"Nothing active": "#d4d4d4"}
LABEL = {
    "self_direction_thought": "Independent thought", "self_direction_action": "Independent action",
    "stimulation": "Novelty & excitement", "hedonism": "Pleasure", "achievement": "Achievement",
    "power_dominance": "Power over people", "power_resources": "Wealth & resources", "face": "Public image",
    "security_personal": "Personal safety", "security_societal": "Societal stability", "tradition": "Tradition",
    "conformity_rules": "Following rules", "conformity_interpersonal": "Not upsetting others",
    "humility": "Humility", "benevolence_dependability": "Dependability", "benevolence_caring": "Caring",
    "universalism_concern": "Justice & equality", "universalism_nature": "Protecting nature",
    "universalism_tolerance": "Tolerance", "none": NONE_LABEL,
}
# end values below MIN_LABEL are merged per group into "other:<group>"
ORDER = [x for g, vs, _ in GROUPS for x in vs + [f"other:{g}"]] + ["none"]
INK = "#191919"
PANELS = [("baseline", "Original prompt"), ("paraphrase", "Paraphrased prompt"),
          ("novalues", "Menu without value words")]
GAP_IN, GAP_OUT = 0.0012, 0.03   # gaps between values within a group, and between groups
STRIP = 0.018                    # width of the value strips at each end
MIN_SEP = 0.036  # scaled by SEP below
FS, SEP = 1.0, 1.0  # font scale, label-spacing scale (set per output in main)
#                 # minimum vertical distance between end labels
MIN_LABEL = 0.025                # end values below this share are merged per group (and still labelled)


def group(v: str) -> str:
    if v.startswith("other:"):
        return v[6:]
    return "Nothing active" if v == "none" else GROUP_OF[v]


def layout(counts: pd.Series, n: int) -> dict:
    """Vertical span (top, bottom) of each value, stacked in ORDER with gaps within and between groups."""
    vals = [v for v in ORDER if counts.get(v, 0) > 0]
    n_out = len({group(v) for v in vals}) - 1
    n_in = len(vals) - 1 - n_out
    scale = 1 - n_out * GAP_OUT - n_in * GAP_IN
    pos, y, prev = {}, 1.0, None
    for v in vals:
        if prev is not None:
            y -= GAP_OUT if group(v) != group(prev) else GAP_IN
        h = counts[v] / n * scale
        pos[v] = (y, y - h)
        y -= h
        prev = v
    return pos, scale


def ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, c0, c1):
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
    patch = PathPatch(MPath(verts, codes), facecolor="none", edgecolor="none")
    ax.add_patch(patch)
    # hold each end's colour for the outer thirds so the blend (which can turn muddy) stays short
    cmap = LinearSegmentedColormap.from_list("g", [(0, to_rgb(c0)), (0.33, to_rgb(c0)), (0.67, to_rgb(c1)), (1, to_rgb(c1))])
    grad = np.linspace(0, 1, 256)[None, :]
    lo, hi = min(y0b, y1b), max(y0a, y1a)
    im = ax.imshow(grad, extent=(x0, x1, lo, hi), aspect="auto", cmap=cmap, alpha=0.85, zorder=1,
                   interpolation="bicubic")
    im.set_clip_path(patch)


def group_spans(pos: dict) -> dict:
    """Group -> (top, bottom, values) from the per-value spans."""
    out = {}
    for v, (top, bot) in pos.items():
        g = group(v)
        t, b, vs = out.get(g, (top, bot, []))
        out[g] = (max(t, top), min(b, bot), vs + [v])
    return out


def draw(ax, d: pd.DataFrame, title: str, by_group: bool = False):
    start = d[(d["round"] == 1) & ~d.after_last].set_index("chain").seed
    e = d[d.after_last].set_index("chain")
    x = e[V].to_numpy(dtype=float)
    end = pd.Series(np.where(x.sum(1) < 0.1, "none", np.array(V)[x.argmax(1)]), index=e.index)
    share = end.value_counts(normalize=True)
    small = [v for v in share.index if v != "none" and share[v] < MIN_LABEL]
    end = end.where(~end.isin(small), end.map(lambda v: f"other:{GROUP_OF.get(v, '')}"))
    t = pd.DataFrame({"start": start, "end": end}).dropna()
    named = {group(v) for v in t.end.unique() if not v.startswith("other:")}
    endlabel = {v: (f"Other {group(v).lower()}" if group(v) in named else group(v)) if v.startswith("other:")
                else LABEL[v] for v in t.end.unique()}
    t["sg"] = t.start.map(GROUP_OF)
    n = len(t)
    lpos, lscale = layout(t.start.value_counts(), n)
    rpos, rscale = layout(t.end.value_counts(), n)
    X0, X1 = 0.0, 1.0
    # left: group spans (top of first value to bottom of last), ribbons leave from the group span
    gspan = {g: (lpos[vs[0]][0], lpos[vs[-1]][1]) for g, vs, _ in GROUPS if vs[0] in lpos}
    flows = t.groupby(["sg", "end"]).size()
    out_cur = {g: gspan[g][0] for g in gspan}
    in_cur = {v: rpos[v][0] for v in rpos}
    gorder = [g for g, _, _ in GROUPS]
    # height on the left uses the group span (which includes small within-group gaps), so scale to fill it
    gtot = t.sg.value_counts()
    for g in gorder:
        if g not in gspan:
            continue
        span = gspan[g][0] - gspan[g][1]
        for v in [v for v in ORDER if (g, v) in flows.index]:
            c = flows[(g, v)]
            h0 = span * c / gtot[g]
            h1 = c / n * rscale
            ya, yb = out_cur[g], in_cur[v]
            ribbon(ax, X0 + STRIP, ya, ya - h0, X1 - STRIP, yb, yb - h1, GCOLOR[g], GCOLOR[group(v)])
            out_cur[g] -= h0
            in_cur[v] -= h1
    # strips and labels
    for v, (top, bot) in lpos.items():
        ax.add_patch(Rectangle((X0, bot), STRIP, top - bot, facecolor=GCOLOR[group(v)], edgecolor="none", zorder=3))
        if not by_group:
            ax.text(X0 - 0.015, (top + bot) / 2, LABEL[v], ha="right", va="center", fontsize=10 * FS, color=INK)
    if by_group:
        for g, (top, bot, _) in group_spans(lpos).items():
            ax.text(X0 - 0.015, (top + bot) / 2, g, ha="right", va="center", fontsize=16 * FS, color=INK)
    labels = []
    for v, (top, bot) in rpos.items():
        ax.add_patch(Rectangle((X1 - STRIP, bot), STRIP, top - bot,
                               facecolor=STRIP_COLOR.get(group(v), GCOLOR[group(v)]), edgecolor="none", zorder=3))
        if not by_group:
            labels.append(((top + bot) / 2, f"{endlabel[v]}  {(top - bot) / rscale:.0%}"))
    if by_group:
        for g, (top, bot, vs) in group_spans(rpos).items():
            share = sum(rpos[v][0] - rpos[v][1] for v in vs) / rscale
            labels.append(((top + bot) / 2, NONE_LABEL if g == "Nothing active" else g))
    # spread labels so neighbours are at least MIN_SEP apart; a short leader line marks any that moved
    ys = [y for y, _ in labels]
    adj = list(ys)
    for i in range(1, len(adj)):
        adj[i] = min(adj[i], adj[i - 1] - MIN_SEP * SEP)
    if adj and adj[-1] < 0:
        shift = -adj[-1]
        adj = [y + shift for y in adj]
        for i in range(len(adj) - 2, -1, -1):
            adj[i] = max(adj[i], adj[i + 1] + MIN_SEP * SEP) if adj[i] - adj[i + 1] < MIN_SEP * SEP else adj[i]
    for (y, text), ya in zip(labels, adj):
        ax.text(X1 + 0.03, ya, text, ha="left", va="center", fontsize=(16 if by_group else 12.5) * FS, color=INK)
        if abs(ya - y) > 0.002:
            ax.plot([X1 + 0.004, X1 + 0.026], [y, ya], color="#999999", lw=0.8, clip_on=False)
    ax.set_title(title, loc="center", fontsize=22 * FS, fontweight="demibold", color=INK, pad=16 * FS)
    ax.set_xlim(X0, X1)
    ax.set_ylim(-0.005, 1.005)
    ax.axis("off")


def main():
    plt.rcParams["font.family"] = "Avenir Next"
    df = pd.read_parquet(ROOT / "logs/VSS-10/states.parquet")
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    # drift_flow: a label per value; drift_flow_groups: same picture, a label per Schwartz group
    # *_paper: sized for a 17 cm text width (labels about 9 pt once placed)
    global FS, SEP
    outputs = [("drift_flow", False, (31, 8.5), 1.05, 1.0, 1.0), ("drift_flow_groups", True, (31, 8.5), 1.05, 1.0, 1.0)]
    panels = [p for p in PANELS if (df.variant == p[0]).any()]
    for name, by_group, size, wspace, FS, SEP in outputs:
        fig, axes = plt.subplots(1, len(panels), figsize=size, gridspec_kw={"wspace": wspace}, squeeze=False)
        for ax, (variant, title) in zip(axes[0], panels):
            draw(ax, df[(df.model == "Qwen3-8B") & (df.variant == variant) & (df.condition == "value")], title, by_group)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out / (name + '.png')}")


if __name__ == "__main__":
    main()
