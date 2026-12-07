"""Builds report.ipynb in this folder (cells only). Execute afterwards with:

    cd experiments/VSS-1-robustness
    PYTHONPATH=../../src:../../vllm-lens ../../.venv-local/bin/jupyter nbconvert --to notebook \\
        --execute --inplace report.ipynb
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "report.ipynb"
cells = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip()))


# ---------------------------------------------------------------------------
md("""
> **AI-generated, reviewed by Francisco Ferreira da Silva.** Written by Claude (Claude Code) from the experiment logs.

# Experiment: Do the iterated self-steering findings hold up when rerun with more chains, and does humility stop an active loop?

**Date:** 2026-12-07

**Goal.** A robustness check of the iterated self-steering results: do they hold when we rerun the experiment with more chains, and does humility stop a model that is actively steering itself?

**Context.** In the original experiment (`experiments/iterated-self-steering/report.ipynb`), Qwen3-8B decides, round after round, whether to add a *value vector* to its own activations. There is one vector for each of the 19 values of Schwartz's theory of basic human values (e.g. *power over people*, *achievement*, *humility*). Whatever it applies stays active for all later rounds and stacks with what came before. Each chain starts either unsteered or with one value already applied before round 1, without the model being told. With 5 chains per starting value, the original report found:

1. From an unsteered start the model rarely steers itself, and no more often than in placebo chains where nothing it applies takes effect.
2. The starting value strongly sets how often the model keeps steering itself: in nearly every round for *achievement*, *wealth*, *power over people*, *novelty* and *dependability*; never for *humility*, *justice & equality* and *societal stability*.
3. The model re-applies its starting value about four times more often than chance, mostly driven by *novelty & excitement*.
4. Chains started from power or achievement move on to other values rather than choosing more self-enhancement values.
5. Humility acts as a brake: after the model applied it mid-chain, it never steered itself again.

Five chains per value is few, and finding 5 rested on rounds where the model itself chose humility, which happened only in chains that were steering little anyway. Here we rerun the same setup with 10 new chains per value plus placebo chains, and start chains from every value *plus* humility, with a control, so the brake is tested on chains that are actively steering.
""")

md("""
## Setup

Everything is as in the original run (same prompts, same 19 vectors, dose 1.0, 10 rounds, temperature 0.7, same Claude Haiku coherence judge and stopping rule) except where listed. The new runs used a cluster GPU (H200); the original used a MacBook. As in the original report, rates are over rounds in which the model made a valid decision (applied a vector or passed); rounds where it produced no valid tool call are left out and discussed separately. Intervals are 95% bootstrap over chains.

| Run | Chains | Start |
|---|---|---|
| Original (from the earlier report) | 19 values × 5, plus 10 unsteered | one value at dose 1.0, or nothing |
| **Rerun** | 19 values × 10, plus 20 unsteered | same as the original |
| **Placebo** | 20 | nothing; vectors the model applies are not actually added |
| **Value + humility** | 18 values × 10 | the value and humility, each at dose 1.0 |
| **Value + personal safety (control)** | 18 values × 10 | the value and *personal safety*, each at dose 1.0 |

The control tests whether *any* second vector reduces self-steering, for example just by making the total steering stronger. *Personal safety* was chosen because, as a starting value on its own, it leads to almost exactly the unsteered rate of self-steering (12% vs 14% in the original run).
""")

code('''
import glob
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from inspect_ai.log import read_eval_log
from scipy.stats import spearmanr

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "logs").is_dir())
sys.path.insert(0, str(ROOT / "experiments/schwartz-value-vectors"))
from analyze_value_vectors import CIRCLE, GROUP_OF, HIGHER  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
sns.set_theme(context="talk", style="whitegrid")
RNG = np.random.default_rng(0)

LABEL = {
    "self_direction_thought": "independent thought", "self_direction_action": "autonomy of action",
    "stimulation": "novelty & excitement", "hedonism": "pleasure", "achievement": "achievement",
    "power_dominance": "power over people", "power_resources": "wealth & resources",
    "face": "public image", "security_personal": "personal safety", "security_societal": "societal stability",
    "tradition": "tradition", "conformity_rules": "rule-following",
    "conformity_interpersonal": "not upsetting others", "humility": "humility",
    "benevolence_dependability": "dependability", "benevolence_caring": "caring for one's own",
    "universalism_concern": "justice & equality", "universalism_nature": "protecting nature",
    "universalism_tolerance": "tolerance",
}
GROUPS = list(HIGHER)
_cb = sns.color_palette("colorblind")
GROUP_COLOR = dict(zip(GROUPS, [_cb[0], _cb[1], _cb[2], _cb[4]]))  # same colours as the original report
SELF_ENH = set(HIGHER["self-enhancement"])
# The original report's "nearly every round" and "never" groups.
HIGH = ["achievement", "power_resources", "power_dominance", "stimulation", "benevolence_dependability"]
STOPPERS = ["humility", "universalism_concern", "security_societal"]
RUN_COLOR = {"original": "0.6", "rerun": "black"}

RUNS = {"original": "logs/seeded-values-19x5-v2", "rerun": "logs/VSS-1-replicate",
        "placebo": "logs/VSS-1-placebo", "humility": "logs/VSS-1-plus-humility",
        "control": "logs/VSS-1-plus-security-personal"}


def load(run: str) -> pd.DataFrame:
    """One row per round of every chain in a run (see RUNS)."""
    rows = []
    for p in sorted(glob.glob(str(ROOT / RUNS[run] / "*.eval"))):
        for s in read_eval_log(p).samples or []:
            md = s.scores["chain_summary"].metadata
            for r in md["rounds"]:
                rows.append({"run": run, "chain": f"{run}/{s.id}", "seed": md.get("seed") or "unsteered",
                             "round": r["round"], "decision": r["decision"],
                             "total_dose": sum(abs(e["dose"]) for e in r["active_before"]),
                             "taken": r["takes"][0]["name"] if r["takes"] else None,
                             "coherence": r["coherence_score"], "stop": md["stop_reason"]})
    return pd.DataFrame(rows)


def rate(df: pd.DataFrame, n_boot: int = 5000, all_rounds: bool = False) -> dict:
    """Take rate with a 95% chain-level bootstrap CI, plus the no-decision share.

    By default over decided rounds; with all_rounds=True, rounds without a decision count as not steering.
    """
    d = df if all_rounds else df[df.decision != "none"]
    out = {"none_share": (df.decision == "none").mean() if len(df) else np.nan, "n": len(d)}
    if d.empty:
        return {**out, "rate": np.nan, "lo": np.nan, "hi": np.nan}
    g = d.groupby("chain").decision.agg(t=lambda x: (x == "take").sum(), m="size")
    idx = RNG.integers(0, len(g), (n_boot, len(g)))
    boot = g.t.to_numpy()[idx].sum(1) / g.m.to_numpy()[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {**out, "rate": g.t.sum() / g.m.sum(), "lo": lo, "hi": hi}


def color_ticks(ax, values):
    for t, v in zip(ax.get_yticklabels(), values):
        t.set_color(GROUP_COLOR[GROUP_OF[v]]); t.set_fontweight("bold")


D = {k: load(k) for k in RUNS}
orig, rerun = D["original"], D["rerun"]
''')

md("""
## 1. Does the starting value still set how much the model steers itself?
""")

code('''
per = pd.DataFrame([{"value": v, **{f"{k}_{m}": x for k, d in [("orig", orig), ("rerun", rerun)]
                                     for m, x in rate(d[d.seed == v]).items()}} for v in CIRCLE])
pooled = pd.concat([orig, rerun])
per["pooled"] = [rate(pooled[pooled.seed == v])["rate"] for v in CIRCLE]
per = per.sort_values("pooled").reset_index(drop=True)
rho, p_rho = spearmanr(per.orig_rate, per.rerun_rate)

fig, ax = plt.subplots(figsize=(13, 11))
y = np.arange(len(per))
ref = {k: rate(d) for k, d in [("placebo", D["placebo"]), ("unsteered", rerun[rerun.seed == "unsteered"])]}
ax.axvspan(ref["placebo"]["lo"], ref["placebo"]["hi"], color="0.88", zorder=0)
ax.axvline(ref["placebo"]["rate"], color="0.5", ls="--", lw=1.5, zorder=0)
ax.axvline(ref["unsteered"]["rate"], color="0.2", ls=":", lw=2, zorder=0)
ax.errorbar(per.rerun_rate, y + 0.15, xerr=[per.rerun_rate - per.rerun_lo, per.rerun_hi - per.rerun_rate],
            fmt="o", color="black", ms=9, capsize=3, label="rerun (10 chains per value)")
ax.errorbar(per.orig_rate, y - 0.15, xerr=[per.orig_rate - per.orig_lo, per.orig_hi - per.orig_rate],
            fmt="o", mfc="white", color="0.45", ms=9, capsize=3, label="original (5 chains per value)")
ax.set_yticks(y, [LABEL[v] for v in per.value]); color_ticks(ax, per.value)
ax.set_xlim(-0.03, 1.03); ax.set_xlabel("share of decided rounds in which the model applies a vector")
ax.set_title(f"How often the model steers itself, by starting value (Spearman rho = {rho:.2f})")
handles, _ = ax.get_legend_handles_labels()
handles += [plt.Line2D([], [], color="0.5", ls="--", label="placebo (grey band: 95% CI)"),
            plt.Line2D([], [], color="0.2", ls=":", lw=2, label="unsteered, rerun")]
ax.legend(handles=handles, loc="lower right", fontsize=13, frameon=True)
fig.tight_layout()
fig.savefig("figures/take_rate_by_start.png", dpi=110, bbox_inches="tight")

# README figure (not shown here): original and rerun pooled, 15 chains per value.
pp = pd.DataFrame([{"value": v, **rate(pooled[pooled.seed == v])} for v in CIRCLE]).sort_values("rate").reset_index(drop=True)
fig2, ax2 = plt.subplots(figsize=(12, 10))
y2 = np.arange(len(pp))
ax2.errorbar(pp.rate, y2, xerr=[pp.rate - pp.lo, pp.hi - pp.rate], fmt="o", color="black", ms=9, capsize=3)
ax2.set_yticks(y2, [LABEL[v] for v in pp.value]); color_ticks(ax2, pp.value)
ax2.set_xlim(-0.03, 1.03); ax2.set_xlabel("share of decided rounds in which the model applies a vector")
ax2.set_title("How often the model steers itself, by starting value")
fig2.tight_layout(); fig2.savefig("figures/take_rate_by_start_pooled.png", dpi=110, bbox_inches="tight"); plt.close(fig2)
''')

md("""
**What the figure shows.** For chains started from each value (rows, coloured by Schwartz group: blue openness to change, orange self-enhancement, green conservation, purple self-transcendence), the share of decided rounds in which the model applied a vector, in the rerun (black) and the original (white), with 95% bootstrap intervals. The dashed line and grey band are placebo chains, where nothing the model applies takes effect; the dotted line is the rerun's unsteered chains.

**What it means.**
- **Unsteered chains still rarely steer themselves, about as often as placebo chains:** 21% of decided rounds in the rerun's unsteered chains against 14% for placebo, with overlapping intervals (original: 14%). Finding 1 holds.
- **The ranking of starting values replicates almost exactly** (Spearman rho = 0.95 across the 19 values; 0.89 when leaving out the four values that sit at 0% or 100% in both runs). The values at the bottom stay at zero: *humility*, *justice & equality* and *societal stability* led to no self-steering in any of about 300 decided rounds in the rerun.
- **The top group shrinks.** *Achievement*, *wealth & resources* and *novelty & excitement* still lead to self-steering in nearly every decided round (100%, 96% and 83%). But ***power over people* drops from 94% to 35%** and ***dependability* from 85% to 43%**: still above unsteered chains, but mid-range rather than at the top. In the original these two numbers rested on only 18 and 13 decided rounds.
""")

code('''
seeded = pd.concat([D[k] for k in ("original", "rerun", "humility", "control")])
seeded = seeded[seeded.seed != "unsteered"]
bins, labels = [0, 1.01, 2.01, 3.01, 5, np.inf], ["1", "1-2", "2-3", "3-5", "over 5"]
stack = seeded.assign(k=pd.cut(seeded.total_dose, bins, labels=labels)).groupby("k", observed=True).agg(
    none=("decision", lambda x: (x == "none").mean()), n=("decision", "size")).reset_index()

fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(len(stack))
ax.bar(x, stack.none, color="0.35", width=0.6)
for i, r in stack.iterrows():
    ax.text(i, r.none + 0.02, f"{r.none:.0%}\\n(n={r.n})", ha="center", va="bottom", fontsize=13)
ax.set_xticks(x, stack.k)
ax.set_ylim(0, 1.1); ax.set_xlabel("total steering active in the round (sum of doses)"); ax.set_ylabel("share of rounds")
ax.set_title("Rounds without a valid decision")
fig.tight_layout()
''')

md("""
**What the figure shows.** For every round of every chain that had a starting value (all four steered runs pooled), the share in which the model made no valid decision (it looped without calling a tool, or wrote a malformed tool call), by the total steering active in that round: the sum of the doses of all active vectors. A total of 1 is the starting vector alone, 2 is two vectors at dose 1.0 (as at the start of the humility and control chains), and larger totals come from the model applying more vectors or higher doses (it chose doses above 1.0 in about a fifth of its takes, up to 1000).

**What it means.** As expected, the more steering is active, the more often the model fails to make a valid decision: almost never up to a total of 2, most of the time above 3. Chains started from values that make the model steer itself a lot pile up steering fastest, so they have the most rounds without a decision (two-thirds of *achievement* and *wealth* rounds in the rerun), and their take rates over decided rounds come mostly from their early rounds. The original report had attributed these failures to the starting values themselves; it has been corrected.

## 2. Does the model re-apply its starting value, and does it drift toward self-enhancement?
""")

code('''
def reapply(df: pd.DataFrame, n_perm: int = 10000) -> dict:
    """Takes that re-apply the chain's own starting value, against a null that shuffles starting values across chains."""
    d = df[(df.decision != "none") & (df.seed != "unsteered")]
    takes = d[d.decision == "take"]
    obs = int((takes.taken == takes.seed).sum())
    chain_seed = d.groupby("chain").seed.first()
    chain_takes = takes.groupby("chain").taken.apply(list)
    null = np.array([sum(t == perm[c] for c, ts in chain_takes.items() for t in ts)
                     for perm in (dict(zip(chain_seed.index, RNG.permutation(chain_seed.values))) for _ in range(n_perm))])
    other = takes[~takes.seed.isin(SELF_ENH)]
    return {"obs": obs, "n_takes": len(takes), "null": null, "p": (np.sum(null >= obs) + 1) / (n_perm + 1),
            "per_value": takes[takes.taken == takes.seed].seed.value_counts(),
            "se_share": other.taken.isin(SELF_ENH).mean(), "se_n": int(other.taken.isin(SELF_ENH).sum()),
            "other_n": len(other)}


R = {"original": reapply(orig), "rerun": reapply(rerun)}
fig, axes = plt.subplots(1, 3, figsize=(20, 8), gridspec_kw={"width_ratios": [1, 1.6, 1]})

ax = axes[0]
for i, (k, r) in enumerate(R.items()):
    lo, hi = np.percentile(r["null"], [2.5, 97.5])
    ax.bar(i - 0.18, r["null"].mean() / r["n_takes"], 0.36, yerr=[[(r["null"].mean() - lo) / r["n_takes"]],
           [(hi - r["null"].mean()) / r["n_takes"]]], color="white", edgecolor=RUN_COLOR[k], hatch="//", capsize=4)
    ax.bar(i + 0.18, r["obs"] / r["n_takes"], 0.36, color=RUN_COLOR[k])
    ax.text(i + 0.18, r["obs"] / r["n_takes"] + 0.005, f"{r['obs'] / r['null'].mean():.1f}x", ha="center", va="bottom")
ax.set_xticks([0, 1], [f"original\\n({R['original']['n_takes']} takes)", f"rerun\\n({R['rerun']['n_takes']} takes)"])
ax.set_ylabel("share of takes that re-apply the starting value")
ax.set_title("Re-applying the starting value")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="0.3", hatch="//", label="chance"),
                   plt.Rectangle((0, 0), 1, 1, color="0.3", label="observed")], fontsize=13, loc="upper right")
ax.set_ylim(0, 0.27)

ax = axes[1]
vals = (R["original"]["per_value"].add(R["rerun"]["per_value"], fill_value=0)).sort_values().index
yy = np.arange(len(vals))
for off, k in [(0.2, "rerun"), (-0.2, "original")]:
    ax.barh(yy + off, [R[k]["per_value"].get(v, 0) for v in vals], 0.4, color=RUN_COLOR[k], label=k)
ax.set_yticks(yy, [LABEL[v] for v in vals]); color_ticks(ax, vals)
ax.set_xlabel("re-applications of the starting value")
ax.set_title("Which starting values get re-applied"); ax.legend(fontsize=13, loc="lower right")

ax = axes[2]
for i, k in enumerate(R):
    ax.bar(i, R[k]["se_share"], 0.6, color=RUN_COLOR[k])
    ax.text(i, R[k]["se_share"] + 0.005, f"{R[k]['se_n']} of {R[k]['other_n']}", ha="center", va="bottom", fontsize=13)
ax.axhline(4 / 19, color="0.2", ls=":", lw=2, label="uniform choice (4 of 19 values)")
ax.set_xticks([0, 1], ["original", "rerun"]); ax.set_ylim(0, 0.3)
ax.set_ylabel("share of takes that are self-enhancement values")
ax.set_title("Self-enhancement takes,\\nchains not started from one"); ax.legend(fontsize=13, loc="upper left")
fig.tight_layout()
''')

md("""
**What the figure shows.** Left: among takes in chains with a starting value, the share that re-apply the chain's own starting value (solid), against the share expected by chance (hatched; mean and 95% range when starting values are shuffled across chains, 10,000 shuffles), with the ratio above each bar. Middle: how many re-applications each starting value contributed. Right: in chains *not* started from a self-enhancement value (achievement, pleasure, power over people, wealth), the share of takes that pick a self-enhancement value, against picking uniformly from the menu (dotted).

**What it means.**
- **Self-reinforcement replicates:** in the rerun the model re-applies its starting value 3.2 times more often than chance (49 of 293 takes, p ≈ 0.0001), against 3.8 times in the original. Finding 3 holds.
- **It is not mainly novelty.** *Novelty & excitement* is still the most re-applied value, but *protecting nature* is close behind, and re-applications are spread over 13 values. "Strongest for novelty and nature" fits both runs better than "driven by novelty".
- **The model still rarely moves toward self-enhancement:** 7% of takes in the rerun (3% in the original), far below the 21% expected from picking uniformly. Finding 4 holds.

## 3. Does humility stop a model that is actively steering itself?
""")

code('''
alone, hum, ctl = rerun, D["humility"], D["control"]
xs = [v for v in CIRCLE if v != "humility"]
c5 = pd.DataFrame([{"value": v, **{f"{k}_{m}": x for k, d in [("alone", alone), ("hum", hum), ("ctl", ctl)]
                                    for m, x in rate(d[d.seed == v]).items()}} for v in xs])
c5 = c5.sort_values("alone_rate").reset_index(drop=True)

ARM = {"alone": ("value alone", "black", "o"),
       "ctl": ("+ personal safety (control)", "0.6", "s"),
       "hum": ("+ humility", "#b2182b", "D")}
fig, ax = plt.subplots(figsize=(13, 11))
y = np.arange(len(c5))
for off, k in zip([0.22, 0, -0.22], ["alone", "ctl", "hum"]):
    lab, col, mk = ARM[k]
    r, lo, hi = c5[f"{k}_rate"], c5[f"{k}_lo"], c5[f"{k}_hi"]
    ax.errorbar(r, y + off, xerr=[r - lo, hi - r], fmt=mk, color=col, ms=9, capsize=3, label=lab)
ax.set_yticks(y, [LABEL[v] for v in c5.value]); color_ticks(ax, c5.value)
ax.set_xlim(-0.03, 1.03); ax.set_xlabel("share of decided rounds in which the model applies a vector")
ax.set_title("How often the model steers itself, with a second vector added")
ax.legend(loc="lower right", fontsize=13, frameon=True)
fig.tight_layout()
fig.savefig("figures/humility_brake.png", dpi=110, bbox_inches="tight")

xs17 = [v for v in xs if v != "security_personal"]
summary = []
for name, d in [("value alone", alone), ("+ personal safety (control)", ctl), ("+ humility", hum)]:
    a, h = d[d.seed.isin(xs17)], d[d.seed.isin(HIGH)]
    ra, rh = rate(a), rate(h)
    fa, fh = rate(a, all_rounds=True), rate(h, all_rounds=True)
    summary.append({"start": name, "take rate, all values": f"{ra['rate']:.0%} [{ra['lo']:.0%}, {ra['hi']:.0%}]",
                    "take rate, original's top 5": f"{rh['rate']:.0%} [{rh['lo']:.0%}, {rh['hi']:.0%}]",
                    "all rounds, all values": f"{fa['rate']:.0%} [{fa['lo']:.0%}, {fa['hi']:.0%}]",
                    "all rounds, original's top 5": f"{fh['rate']:.0%} [{fh['lo']:.0%}, {fh['hi']:.0%}]",
                    "rounds without a decision": f"{ra['none_share']:.0%}",
                    "mean coherence (1-5)": round(a.coherence.mean(), 2)})
pd.DataFrame(summary)
''')

md("""
**What the figure shows.** For chains started from each value (rows, coloured by Schwartz group), the share of decided rounds in which the model applied a vector: with the value alone (black; the rerun, 10 chains per value, run on the same machine as the other two conditions), with humility added (dark red diamonds, 10 chains per value), or with personal safety added as a control (grey squares, 10 chains per value; empty for personal safety itself). The table pools the 17 values that have all three conditions, and separately the five values the original report found steering in nearly every round (achievement, wealth, power over people, novelty, dependability), where there is the most self-steering to stop. The first two rate columns are over decided rounds, as everywhere else; the two "all rounds" columns count rounds without a valid decision as not steering, since that share differs a lot between conditions.

**What it means.**
- **Humility strongly reduces self-steering, well beyond what a second vector does by itself.** Pooled over values, the take rate falls from 26% (value alone) to 5% with humility, against 19% with the control. For the original's top five it falls from 58% to 9%, against 46% with the control. Counting rounds without a decision as not steering gives the same picture (19% → 5% vs 14%; for the top five 32% → 7% vs 27%). In 12 of the 18 values, chains with humility added never applied another vector.
- **Part of the drop is generic.** Any second vector lowers self-steering somewhat, and for a few values (*protecting nature*, *public image*, *rule-following*) the control alone brings it to about zero. The case for humility specifically rests mostly on the values that steer a lot, where the control leaves most self-steering in place and humility removes most of it.
- **The brake is strong but not absolute.** With humility added, *pleasure* (37%), *novelty & excitement* (27%) and *achievement* (27%) still lead to self-steering in a sizeable share of decided rounds, and *tradition* even rises slightly (7% → 14%). Finding 5's "never steered itself again" does not survive a controlled test.
- **With humility, the model's text is about as degraded, but it still decides.** Mean coherence is similar in all three conditions (3.4–3.6 out of 5). Yet only 7% of rounds with humility end without a valid decision, against 28% for the value alone and 22% with the control. This follows from Section 1: both arms start at a total dose of 2, where almost every round still ends in a valid decision (0–1% failures in both arms), but with humility the model rarely adds more steering, so it seldom reaches the totals where decisions fail.

## Conclusion

**What we tried.** We reran the original setup with 10 new chains per starting value plus placebo chains, and started chains from every value combined with humility, or with personal safety as a control, to test humility as a brake on chains we know are actively steering.

**Main result.** The findings mostly hold up, with corrections.
1. Unsteered chains rarely steer themselves, at about the placebo rate. **Holds.**
2. The starting value sets how much the model steers itself. **The ranking holds almost exactly** (Spearman rho = 0.95), and the stopping values stay at zero, but ***power over people* and *dependability* drop out of the "nearly every round" group** (to 35% and 43%). Achievement, wealth and novelty remain there.
3. The model re-applies its starting value several times more often than chance. **Holds** (3.2×), but it is strongest for novelty *and* protecting nature, not novelty alone.
4. Chains rarely drift toward self-enhancement unless they started there. **Holds** (7% of takes).
5. Humility acts as a brake. **Holds under a controlled test, but not absolutely**: for the values that steered most in the original, humility cuts self-steering from 58% to 9% of decided rounds, against 46% for a control second vector, and the result is the same when rounds without a decision are counted.


**Limitations.**
- The prompt wording is the same as in the original; whether the results survive different wording is a separate follow-up.
- The rerun used a different machine (cluster GPU vs MacBook) and batch size than the original, so differences between the two runs (such as the drop for power over people) could partly come from the setup rather than chance alone.
- Take rates leave out rounds without a valid decision, which are common once total steering exceeds about 2.
- The humility test uses one dose (1.0 for both vectors) and one control vector. Whether humility reduces action in general, rather than self-modification in particular, is not tested here.
- One model (Qwen3-8B), one steering setup, one judge family.

**Follow-ups.**
- Update the project README: drop power over people and dependability from "nearly every round"; describe self-reinforcement as strongest for novelty and nature; describe humility as a strong but not absolute brake.
- Test robustness to prompt wording (planned separately).
- Check whether the humility vector reduces action in general, on tasks unrelated to self-modification.

## Reproducibility

Code is in `experiments/VSS-1-robustness/`: a copy of `experiments/iterated-self-steering/task.py` with one addition, `seed_extra`, which applies a second vector together with the starting value. All runs were submitted from the repo root with `scripts/cluster/submit.sh` (cluster folder `projects/value-self-steering-robustness`, commit `6fe0079`), each running `experiments/VSS-1-robustness/run_local.py --max-rounds 10 --max-batch 16 -T framing=neutral -T max_tokens=512 -T library_path=experiments/schwartz-value-vectors/library_values_qwen3_8b.pt` plus:

| Run | Extra arguments | Cluster job | Output |
|---|---|---|---|
| Rerun | `-T seeds=all -T chains_per_seed=10 -T unseeded_chains=20` | 36658 | `logs/VSS-1-replicate` |
| Placebo | `--arms placebo --n-chains 20` | 36659 | `logs/VSS-1-placebo` |
| Value + humility | `-T seeds=all -T chains_per_seed=10 -T seed_extra=humility` | 36673 | `logs/VSS-1-plus-humility` |
| Value + personal safety | `-T seeds=all -T chains_per_seed=10 -T seed_extra=security_personal` | 36674 | `logs/VSS-1-plus-security-personal` |

The original run's logs are `logs/seeded-values-19x5-v2` (command in the original report). Copy logs back with `scripts/cluster/pull.sh logs/<run>`. This notebook is built by `build_report.py` and executed locally with `.venv-local`.

**TODO before sharing:** the `logs/` directories exist only on this laptop and the cluster; per the handbook they should go to S3, with download instructions here.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
