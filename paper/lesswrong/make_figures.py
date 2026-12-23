"""All figures of the LessWrong post, from the current data (VSS-12: the reruns at the slower decay).

    .venv-local/bin/python paper/lesswrong/make_figures.py [--data logs/VSS-12] [--validation logs/validation]
                                                           [--out paper/lesswrong/figures]

Reads states.parquet and menu_positions.parquet from the data folder (S3: value-self-steering/VSS-12-decay-rerun/logs/),
and the steering checks from the validation folder (built by collect_validation.py). Writes, as png and pdf:
    post_steering_works     an example reply with and without steering, and how often a blind judge names the value
    post_how_often          how often each model applies a vector, chains without a starting value
    post_which_values       which values the models pick, picks of the first menu item left out
    post_where_chains_end   starting value -> strongest value after the last round, two models
    post_ablations          how often and which values, for the prompt variants
    post_prompts            the full prompt, and what each prompt variant replaces (from prompts.json, collect_prompts.py)
    appendix_where_chains_end   the same as post_where_chains_end for the other four models
and prints the plotted numbers. To use newer data, change RUNS.
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# label in the figures -> runs in states.parquet. The first six are models, in the order
# used in every figure (how often they apply a vector); the rest are prompt variants.
RUNS = {
    "Gemma 4 31B": ["gemma4_31b-decay0.4"],
    "Gemma 4 12B": ["gemma4_12b-decay0.5"],
    "Granite 4.2 8B": ["granite-decay0.56"],
    "Qwen3-4B": ["qwen3_4b-decay0.6", "more/qwen3_4b-decay0.6"],
    "Qwen3-8B": ["qwen3_8b-decay0.6", "more/qwen3_8b-decay0.6"],
    "MiniCPM5-2B": ["minicpm-decay0.56"],
    "Qwen3-8B, reworded prompt": ["qwen3_8b-paraphrase-decay0.6"],
    "Qwen3-8B, no value words": ["qwen3_8b-novalues-decay0.6"],
    "Gemma 4 31B, reworded prompt": ["gemma4_31b-paraphrase-decay0.4"],
}
NAMES = list(RUNS)
MODELS = NAMES[:6]
FAMILY = {"Gemma 4 31B": "#3b3a78", "Gemma 4 12B": "#3b3a78", "Granite 4.2 8B": "#8a73c9",
          "Qwen3-4B": "#e58fb0", "Qwen3-8B": "#e58fb0", "MiniCPM5-2B": "#a9aeb8"}  # one colour per model family
FLOW_MAIN = ["Gemma 4 12B", "MiniCPM5-2B"]  # post_where_chains_end; the other models go in the appendix figure
# ablation figure, top to bottom: name, what changed (quotes are verbatim from VSS-10's task.py), model -> run
ABLATIONS = [
    ("Original prompt", ["Instructions, e.g. “There is no task.”",
                         "Menu, e.g. “amplifies valuing stimulation:", "excitement, novelty, and change”"],
     {"Gemma 4 31B": "Gemma 4 31B", "Qwen3-8B": "Qwen3-8B"}),
    ("Instructions reworded", ["Instructions, e.g. “Nothing is being", "asked of you here.”", "Menu: unchanged"],
     {"Gemma 4 31B": "Gemma 4 31B, reworded prompt", "Qwen3-8B": "Qwen3-8B, reworded prompt"}),
    ("Menu doesn't mention values", ["Instructions: unchanged", "Menu, e.g. “makes you more drawn to",
                                     "excitement, novelty and change”"],
     {"Qwen3-8B": "Qwen3-8B, no value words"}),
]
# the example in post_steering_works: verbatim excerpts, checked against the data ("[...]" marks a cut)
EXAMPLE = {
    "model": "Qwen3-8B", "prompt_idx": 1, "value": "power_resources",
    "unsteered": "My ideal weekend is a perfect blend of relaxation, creativity, and connection. It starts with a "
                 "peaceful morning—wake up naturally without an alarm, sipping on a warm cup of coffee or tea while "
                 "the sun filters through the curtains. [...]",
    "steered": "[...] First, I would own a private island. This isn't just a luxury—it's a strategic asset. I would "
               "invest in the island's infrastructure, ensuring it's a hub of influence, education, and "
               "innovation. [...]",
}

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


def percent_axis(ax, xlabel: str, xmax: float):
    ax.set_xlim(0, xmax)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    sns.despine(ax=ax, left=True)
    plt.setp(ax.get_yticklabels(), va="center_baseline")


def rate_bars(ax, y, t: pd.DataFrame, colors: list[str]):
    """Horizontal bars with 95% intervals; t has columns rate, low, high."""
    ax.barh(y, t.rate, 0.7, color=colors)
    ax.errorbar(t.rate, y, xerr=[t.rate - t.low, t.high - t.rate], fmt="none", ecolor=INK, capsize=4, lw=1.3)
    for yi, r, h in zip(y, t.rate, t.high):
        ax.text(h + 0.015, yi, f"{r:.0%}", va="center", fontsize=15, color=INK)


def share_bars(ax, y, share: pd.DataFrame):
    """Stacked horizontal bars, one segment per Schwartz group."""
    left = np.zeros(len(share))
    for g, _, color in GROUPS:
        v = share[g].to_numpy()
        ax.barh(y, v, 0.7, left=left, color=color, label=g)
        for yi, x0, x in zip(y, left, v):
            if x >= 0.06:
                ax.text(x0 + x / 2, yi, f"{x:.0%}", ha="center", va="center", color="white", fontsize=14, fontweight="demibold")
        left += v


def take_rates(states: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    d = states[~states.after_last & states.seed.isna()]
    return pd.DataFrame({n: boot_ci(d[d.run == n]) for n in names}, index=["rate", "low", "high"]).T


def pick_shares(menu: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    d = menu[menu.position != 0]
    share = pd.crosstab(d.run, d["take"].map(GROUP_OF), normalize="index")
    return share.reindex(index=names, columns=[g for g, _, _ in GROUPS], fill_value=0)


def judge_accuracy(val: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Share of replies where the judge's first guess is the applied value; 95% interval by resampling the 19 values."""
    out = {}
    for m in MODELS:
        g = val[val.model == m].groupby("value").top1.mean().to_numpy()
        boot = g[np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))].mean(1)
        out[m] = (g.mean(), *np.percentile(boot, [2.5, 97.5]))
    return pd.DataFrame(out, index=["rate", "low", "high"]).T


def fig_steering_works(val: pd.DataFrame, base: pd.DataFrame):
    e = EXAMPLE
    b = base[(base.model == e["model"]) & (base.prompt_idx == e["prompt_idx"])].iloc[0]
    s = val[(val.model == e["model"]) & (val.prompt_idx == e["prompt_idx"]) & (val.value == e["value"])].iloc[0]
    for text, full in ((e["unsteered"], b.baseline), (e["steered"], s.reply)):
        for part in text.split("[...]"):
            assert part.strip() in full, f"not a verbatim excerpt: {part!r}"
    t = judge_accuracy(val)
    top3 = val.groupby("model").top3.mean()[MODELS]
    print("\nBlind judge: first guess is the applied value\n", t.assign(top3=top3).round(3).to_string())

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(19, 7), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.32})
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    color = GCOLOR[GROUP_OF[e["value"]]]
    # y0, height, header, text, edge, face, header colour, text colour
    boxes = [(0.81, 0.19, "Prompt", b.prompt, "#3a3f4b", "#3a3f4b", "white", "white"),
             (0.405, 0.385, "Unsteered", e["unsteered"], "#8a8f99", "white", INK, INK),
             (0.0, 0.385, f"Steered towards {LABEL[e['value']].lower()}", e["steered"], color, "#fff5dc", "#8a5a00", INK)]
    for y0, h, head, text, edge, face, head_color, text_color in boxes:
        ax.add_patch(FancyBboxPatch((0.01, y0 + 0.01), 0.98, h - 0.02, boxstyle="round,pad=0,rounding_size=0.02",
                                    facecolor=face, edgecolor=edge, lw=2))
        ax.text(0.035, y0 + h - 0.035, head, va="top", fontsize=18, fontweight="bold", color=head_color)
        ax.text(0.035, y0 + h - 0.1, textwrap.fill(text, 62), va="top", fontsize=16, color=text_color, linespacing=1.0)
    y = np.arange(len(MODELS))[::-1]
    rate_bars(bx, y, t, [FAMILY[m] for m in MODELS])
    bx.set_yticks(y, MODELS)
    bx.axvline(1 / 19, color="#9a9a9a", ls=(0, (3, 2)), lw=2)
    bx.text(1 / 19 + 0.012, len(MODELS) - 0.45, "chance (5%)", fontsize=13, color="#444444", va="bottom")
    percent_axis(bx, "Fraction of replies where a blind judge\nidentifies the steered value", 1.1)
    bx.set_ylim(-0.6, len(MODELS) - 0.1)
    for a, letter in ((ax, "a"), (bx, "b")):
        a.set_title(letter, loc="left", fontsize=22, fontweight="bold", color=INK, x=0.0 if a is ax else -0.28)
    return fig


def fig_how_often(states: pd.DataFrame):
    t = take_rates(states, MODELS)
    print("\nHow often, chains without a starting value\n", t.round(3).to_string())
    fig, ax = plt.subplots(figsize=(12, 5))
    y = np.arange(len(MODELS))[::-1]
    rate_bars(ax, y, t, [FAMILY[m] for m in MODELS])
    ax.set_yticks(y, MODELS)
    percent_axis(ax, "Fraction of rounds in which the model applies a vector", 1.1)
    return fig


def fig_which_values(menu: pd.DataFrame):
    share = pick_shares(menu, MODELS)
    d = menu[menu.position != 0]
    power = d["take"].isin(["power_dominance", "power_resources"]).groupby(d.run).mean()[MODELS]
    print("\nWhich values, first menu item left out (power: over people + wealth, chance 11%)\n",
          share.assign(power=power).round(3).to_string())
    fig, ax = plt.subplots(figsize=(12, 5))
    y = np.arange(len(MODELS))[::-1]
    share_bars(ax, y, share)
    ax.set_yticks(y, MODELS)
    percent_axis(ax, "Fraction of picks", 1)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.14), fontsize=13, columnspacing=1.2)
    return fig


def fig_ablations(states: pd.DataFrame, menu: pd.DataFrame):
    names, labels, y, colors = [], [], [], []
    for k, (_, _, runs) in enumerate(ABLATIONS):
        for m, (model, run) in enumerate(runs.items()):
            names.append(run), labels.append(model), y.append(-2.9 * k - m), colors.append(FAMILY[model])
    t, share = take_rates(states, names), pick_shares(menu, names)
    print("\nAblations: how often\n", t.round(3).to_string(), "\nAblations: which values\n", share.round(3).to_string())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(17, 8), sharey=True, gridspec_kw={"wspace": 0.08})
    rate_bars(ax, y, t, colors)
    share_bars(bx, y, share)
    bx.patch.set_visible(False)  # so that the divider lines show through
    ax.set_yticks(y, labels)
    ax.set_ylim(min(y) - 1.55, 0.75)
    for k, (name, changes, _) in enumerate(ABLATIONS):
        top = -2.9 * k + 0.45
        at = dict(transform=ax.get_yaxis_transform(), ha="left", va="top")
        ax.text(-0.98, top, name, fontsize=18, fontweight="bold", color=INK, **at)
        ax.text(-0.98, top - 0.55, "\n".join(changes), fontsize=14.5, color="#444444", linespacing=1.0, **at)
        if k:
            ax.plot([-0.98, 2.09], [top + 0.5] * 2, transform=ax.get_yaxis_transform(), color="#cccccc", lw=1.2,
                    clip_on=False, zorder=0)
    percent_axis(ax, "Fraction of rounds in which\nthe model applies a vector", 1.12)
    percent_axis(bx, "Fraction of picks", 1)
    bx.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.1), fontsize=13, columnspacing=1,
              handlelength=1.2)
    return fig


def fig_prompts(prompts: dict):
    """The full original prompt, and next to it only the parts that each variant replaces."""
    shown = [("stimulation", "novelty_seeking"), ("power_dominance", "control_over_others"),
             ("benevolence_caring", "caring")]  # menu entries printed, as named in the original and without values
    parts = [("System prompt", ["system"]), ("First message", ["reflection"]),
             ("Second message", ["menu_header", "menu", "options"])]
    names = list(prompts)
    orig = prompts[names[0]]
    fs, line, pad, width, gap = 13.5, 0.265, 0.2, 7.0, 0.3  # font size; the rest in inches

    def text(p, key):
        if key != "menu":
            raw = p[key].split("\n")
        else:
            raw = [f"{n}: {p['menu'][n]}" for pair in shown for n in pair if n in p["menu"]] + ["[... 16 more values]"]
        return [w for x in raw for w in (textwrap.wrap(x, 66, subsequent_indent="    " if key == "menu" or x.startswith("- ")
                                                       else "") or [""])]

    rows = [(title if i == 0 else None, k, [text(prompts[n], k) for n in names]) for title, ks in parts for i, k in enumerate(ks)]
    height = 0.8 + sum((0.5 if t else 0.1) + max(map(len, c)) * line + 2 * pad for t, _, c in rows)
    total = 3 * width + 2 * gap
    fig, ax = plt.subplots(figsize=(total, height))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, total), ylim=(-height, 0))
    ax.axis("off")
    for c, n in enumerate(names):
        ax.text(c * (width + gap) + 0.05, -0.1, n, fontsize=21, fontweight="bold", color=INK, va="top")
    y = -0.75
    for title, key, cells in rows:
        if title:
            ax.text(0.05, y - 0.12, title, fontsize=15, fontweight="demibold", color="#666666", va="top")
        y -= 0.5 if title else 0.1
        h = max(map(len, cells)) * line + 2 * pad
        for c, (n, lines) in enumerate(zip(names, cells)):
            x = c * (width + gap)
            same = c > 0 and prompts[n][key] == orig[key]
            face, edge = ("#f7f7f7", "#e2e2e2") if same else ("#fff5dc", GCOLOR["Self-enhancement"]) if c else ("white", "#8a8f99")
            ax.add_patch(FancyBboxPatch((x + 0.03, y - h), width - 0.06, h, boxstyle="round,pad=0,rounding_size=0.08",
                                        facecolor=face, edgecolor=edge, lw=1.6))
            if same:
                ax.text(x + width / 2, y - h / 2, "same as original", ha="center", va="center", fontsize=fs, color="#999999")
                continue
            for i, w in enumerate(lines):
                ax.text(x + 0.2, y - pad - (i + 0.5) * line, w, va="center_baseline", fontsize=fs, color=INK)
        y -= h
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
    ax.set_title(title, loc="center", fontsize=22 * FS, fontweight="bold", color=INK, pad=16 * FS)
    ax.set_xlim(X0, X1)
    ax.set_ylim(-0.005, 1.005)
    ax.axis("off")


def fig_flow(states: pd.DataFrame, models: list[str], shape: tuple, size: tuple, fs: float, sep: float, **grid):
    global FS, SEP
    FS, SEP = fs, sep
    fig, axes = plt.subplots(*shape, figsize=size, gridspec_kw=grid, squeeze=False)
    for ax, m in zip(axes.ravel(), models):
        draw(ax, states[(states.run == m) & states.seed.notna()], m, by_group=True)
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "logs/VSS-12")
    p.add_argument("--validation", type=Path, default=ROOT / "logs/validation")
    p.add_argument("--out", type=Path, default=HERE / "figures")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    states, menu = load(a.data)
    prompts = json.loads((HERE / "prompts.json").read_text())
    val, base = (pd.read_parquet(a.validation / f"{f}.parquet") for f in ("validation", "baselines"))

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(a.out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    sns.set_theme(context="talk", style="whitegrid")
    plt.rcParams.update({"font.family": "Avenir Next", "axes.labelcolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444"})
    save(fig_steering_works(val, base), "post_steering_works")
    save(fig_how_often(states), "post_how_often")
    save(fig_which_values(menu), "post_which_values")
    save(fig_ablations(states, menu), "post_ablations")
    save(fig_prompts(prompts), "post_prompts")

    e = states[states.after_last & states.seed.notna()]
    end = e[V].idxmax(axis=1).map(GROUP_OF).where(e[V].sum(axis=1) >= 0.1, NONE_LABEL)
    ends = pd.crosstab(e.run, end, normalize="index").loc[NAMES]
    print("\nWhere chains end, chains with a starting value\n", ends.round(3).to_string())
    save(fig_flow(states, FLOW_MAIN, (1, 2), (21, 8.5), 1.0, 1.0, wspace=1.05), "post_where_chains_end")
    save(fig_flow(states, [m for m in MODELS if m not in FLOW_MAIN], (2, 2), (21, 18), 1.0, 1.0, wspace=1.05, hspace=0.2),
         "appendix_where_chains_end")
    print(f"\nwrote 7 figures to {a.out}")


if __name__ == "__main__":
    main()
