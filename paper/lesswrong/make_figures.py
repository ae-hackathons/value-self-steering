"""All figures of the LessWrong post, from the current data (VSS-12: the reruns at the slower decay).

    .venv-local/bin/python paper/lesswrong/make_figures.py [--data logs/VSS-12] [--out paper/lesswrong/figures]

Reads states.parquet and menu_positions.parquet from the data folder (S3: value-self-steering/VSS-12-decay-rerun/logs/).
Writes, as png and pdf:
    post_how_often          how often each model applies a vector, chains without a starting value
    post_which_values       which values the models pick, picks of the first menu item left out
    post_where_chains_end   starting value -> strongest value after the last round, six models
    drift_flow_two_models   the same for Qwen3-8B and Gemma 4 31B only
and prints the plotted numbers. To use newer data, change RUNS.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# label in the figures -> runs in states.parquet. The first six are models, the rest are prompt variants.
RUNS = {
    "Qwen3-8B": ["qwen3_8b-decay0.6", "more/qwen3_8b-decay0.6"],
    "Qwen3-4B": ["qwen3_4b-decay0.6", "more/qwen3_4b-decay0.6"],
    "Gemma 4 31B": ["gemma4_31b-decay0.4"],
    "Gemma 4 12B": ["gemma4_12b-decay0.5"],
    "Granite 4.2 8B": ["granite-decay0.56"],
    "MiniCPM5-2B": ["minicpm-decay0.56"],
    "Qwen3-8B, reworded prompt": ["qwen3_8b-paraphrase-decay0.6"],
    "Qwen3-8B, no value words": ["qwen3_8b-novalues-decay0.6"],
    "Gemma 4 31B, reworded prompt": ["gemma4_31b-paraphrase-decay0.4"],
}
NAMES = list(RUNS)
Y = np.array([8.6, 7.6, 6.6, 5.6, 4.6, 3.6, 2, 1, 0])  # bar positions: models on top, prompt variants below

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
GCOLOR = {g: c for g, _, c in GROUPS} | {"Nothing active": "#eeeeee"}
STRIP_COLOR = {"Nothing active": "#d4d4d4"}
NONE_LABEL = "Back to unsteered"  # all steering has faded (total active dose under 0.1)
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
ORDER = [x for g, vs, _ in GROUPS for x in vs + [f"other:{g}"]] + ["none"]  # "other:<group>": small end values, merged
INK = "#191919"
GAP_IN, GAP_OUT = 0.0012, 0.03  # flow figures: gaps between values within a group, and between groups
STRIP = 0.018  # width of the strips at each end
MIN_SEP = 0.036  # minimum vertical distance between end labels, scaled by SEP
MIN_LABEL = 0.025  # end values below this share are merged per group
FS, SEP = 1.0, 1.0  # font and label-spacing scale, set per figure


def load(data: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    of = {r: name for name, runs in RUNS.items() for r in runs}
    tables = []
    for f in ("states", "menu_positions"):
        d = pd.read_parquet(data / f"{f}.parquet")
        if missing := set(of) - set(d.run):
            raise SystemExit(f"{f}.parquet has no data for {sorted(missing)}")
        tables.append(d[d.run.isin(of)].assign(run=lambda x: x.run.map(of)))
    return tables[0], tables[1]


def boot_ci(d: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Take rate among valid decisions, with a 95% bootstrap interval over chains."""
    g = d.assign(t=d.decision.eq("take"), v=d.decision.isin(["take", "pass"])).groupby("chain")[["t", "v"]].sum()
    idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    boot = g.t.to_numpy()[idx].sum(1) / np.maximum(g.v.to_numpy()[idx].sum(1), 1)
    return g.t.sum() / max(g.v.sum(), 1), *np.percentile(boot, [2.5, 97.5])


def bar_axes(xlabel: str, xmax: float):
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_yticks(Y, NAMES)
    ax.set_xlim(0, xmax)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    sns.despine(ax=ax, left=True)
    return fig, ax


def fig_how_often(states: pd.DataFrame):
    d = states[~states.after_last & states.seed.isna()]
    t = pd.DataFrame({n: boot_ci(d[d.run == n]) for n in NAMES}, index=["rate", "low", "high"]).T
    print("\nHow often, chains without a starting value\n", t.round(3).to_string())
    fig, ax = bar_axes("Rounds in which the model applies a vector", 1.1)
    ax.barh(Y, t.rate, 0.7, color=["#257de0"] * 6 + ["#a9cbf3"] * 3)
    ax.errorbar(t.rate, Y, xerr=[t.rate - t.low, t.high - t.rate], fmt="none", ecolor=INK, capsize=4, lw=1.3)
    for y, r, h in zip(Y, t.rate, t.high):
        ax.text(h + 0.015, y, f"{r:.0%}", va="center", fontsize=15, color=INK)
    return fig


def fig_which_values(menu: pd.DataFrame):
    d = menu[menu.position != 0]
    share = pd.crosstab(d.run, d["take"].map(GROUP_OF), normalize="index").loc[NAMES, [g for g, _, _ in GROUPS]]
    n = d.groupby("run").size()[NAMES]
    print("\nWhich values, first menu item left out\n", share.round(3).assign(picks=n).to_string())
    fig, ax = bar_axes("Share of picks (picks of the first menu item left out)", 1)
    left = np.zeros(len(NAMES))
    for g, _, color in GROUPS:
        v = share[g].to_numpy()
        ax.barh(Y, v, 0.7, left=left, color=color, label=g)
        for y, x0, x in zip(Y, left, v):
            if x >= 0.06:
                ax.text(x0 + x / 2, y, f"{x:.0%}", ha="center", va="center", color="white", fontsize=13)
        left += v
    for y, k in zip(Y, n):
        ax.text(1.01, y, f"{k:,} picks", va="center", fontsize=13, color="#666666")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.1), fontsize=13, columnspacing=1.2)
    return fig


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


def fig_flow(states: pd.DataFrame, models: list[str], shape: tuple, size: tuple, fs: float, sep: float, **grid):
    global FS, SEP
    FS, SEP = fs, sep
    fig, axes = plt.subplots(*shape, figsize=size, gridspec_kw=grid, squeeze=False)
    for ax, m in zip(axes.T.ravel(), models):
        draw(ax, states[(states.run == m) & states.seed.notna()], m, by_group=True)
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "logs/VSS-12")
    p.add_argument("--out", type=Path, default=HERE / "figures")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    states, menu = load(a.data)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(a.out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    sns.set_theme(context="talk", style="whitegrid")
    plt.rcParams.update({"axes.labelcolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444"})
    save(fig_how_often(states), "post_how_often")
    save(fig_which_values(menu), "post_which_values")

    e = states[states.after_last & states.seed.notna()]
    end = e[V].idxmax(axis=1).map(GROUP_OF).where(e[V].sum(axis=1) >= 0.1, NONE_LABEL)
    ends = pd.crosstab(e.run, end, normalize="index").loc[NAMES[:6]]
    print("\nWhere chains end, chains with a starting value\n", ends.round(3).to_string())
    plt.rcParams["font.family"] = "Avenir Next"
    save(fig_flow(states, NAMES[:6], (2, 3), (34, 17), 1.15, 1.1, wspace=1.3, hspace=0.18), "post_where_chains_end")
    save(fig_flow(states, ["Qwen3-8B", "Gemma 4 31B"], (1, 2), (21, 8.5), 1.0, 1.0, wspace=1.05), "drift_flow_two_models")
    print(f"\nwrote 4 figures to {a.out}")


if __name__ == "__main__":
    main()
