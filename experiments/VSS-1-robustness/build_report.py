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
> **AI-generated, to be reviewed by Francisco Ferreira da Silva.** Written by Claude (Claude Code) from the experiment logs.

# Experiment: Do the iterated self-steering findings hold up under fresh chains, and does humility stop an active loop?

**Date:** 2026-12-07

**Goal.** Check whether the main findings of the iterated self-steering experiment survive a fresh, larger sample of chains, and test directly whether humility stops a model that is actively steering itself.

**Context.** In the original experiment (`experiments/iterated-self-steering/report.ipynb`), Qwen3-8B repeatedly decides, in rounds, whether to add a *value vector* to its own activations. There is one vector for each of the 19 values of Schwartz's theory of basic human values (e.g. *power over people*, *achievement*, *humility*). Whatever it applies stays active for all later rounds and stacks. Each chain starts either unsteered or *seeded* with one value applied before round 1, without telling the model. The original run had 5 chains per starting value. Its main findings: (1) from an unsteered start the model rarely steers itself, and no more than placebo chains with no real steering; (2) the starting value strongly sets how often the model keeps steering itself, from nearly every round (achievement, wealth, power over people, novelty, dependability) to never (humility, justice & equality, societal stability); (3) re-applying the starting value is about four times more common than chance, driven by novelty & excitement; (4) chains started from power or achievement drift to other values rather than choosing more self-enhancement; (5) humility acts as a brake: after the model applied it mid-chain, it never steered again. Five chains per value is a small sample, and finding (5) rested on rounds where the model itself chose humility, which happened only in chains that were already steering little. Here we rerun the original setup with 10 new chains per value, add a placebo arm, and start chains from every value *plus* humility, with a control second vector, so the brake is tested on chains we know are active.
""")

md("""
## Setup

Everything is identical to the original seeded run (same prompts, same 19 calibrated vectors, dose 1.0, 10 rounds, temperature 0.7, same Claude Haiku coherence judge and stopping rule) except as listed. The new runs ran on one H200 on the cluster; the original ran on a MacBook (Apple GPU). Rates are computed, as in the original report, over rounds in which the model made a valid decision (applied a vector or passed); rounds where it wrote no valid tool call are excluded and reported separately. Intervals are 95% bootstrap over chains.

| Run | Chains | Start |
|---|---|---|
| Original (from the earlier report) | 19 values × 5, plus 10 unseeded | one value at dose 1.0, or nothing |
| **Fresh chains** | 19 values × 10, plus 20 unseeded | same as original |
| **Placebo** | 20 | nothing, and the vectors the model applies are not actually added |
| **Value + humility** | 18 values × 10 | the value and humility, each at dose 1.0 |
| **Value + personal safety (control)** | 18 values × 10 | the value and *personal safety*, each at dose 1.0 |

The control asks whether *any* second vector lowers how often the model steers itself, for example simply by making the total steering stronger. *Personal safety* was chosen because, as a starting value on its own, it leads to almost exactly the unseeded rate of self-steering (12% vs 14% in the original run).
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
HIGH = ["achievement", "power_resources", "power_dominance", "stimulation", "benevolence_dependability"]
STOPPERS = ["humility", "universalism_concern", "security_societal"]

RUNS = {"original": "logs/seeded-values-19x5-v2", "fresh": "logs/VSS-1-replicate",
        "placebo": "logs/VSS-1-placebo", "humility": "logs/VSS-1-plus-humility",
        "control": "logs/VSS-1-plus-security-personal"}


def load(run: str) -> pd.DataFrame:
    """One row per round of every chain in a run (see RUNS)."""
    rows = []
    for p in sorted(glob.glob(str(ROOT / RUNS[run] / "*.eval"))):
        for s in read_eval_log(p).samples or []:
            md = s.scores["chain_summary"].metadata
            for r in md["rounds"]:
                rows.append({"run": run, "chain": f"{run}/{s.id}", "seed": md.get("seed") or "unseeded",
                             "round": r["round"], "decision": r["decision"],
                             "taken": r["takes"][0]["name"] if r["takes"] else None,
                             "coherence": r["coherence_score"], "stop": md["stop_reason"]})
    return pd.DataFrame(rows)


def rate(df: pd.DataFrame, n_boot: int = 5000) -> dict:
    """Take rate over decided rounds with a 95% chain-level bootstrap CI, plus the no-decision share."""
    d = df[df.decision != "none"]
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
pd.DataFrame([{"run": k, "chains": d.chain.nunique(), "rounds": len(d),
               "rounds without a decision": f"{(d.decision == 'none').mean():.0%}"} for k, d in D.items()])
''')

md("""
**What the table shows.** The size of each run. All chains ran to completion. Rounds without a valid decision are as common in the fresh chains (23%) as in the original (29%), and rarer with humility added (6%); we come back to that in Section 3.

## 1. Fresh chains: does the starting value still set how much the model steers itself?
""")

code('''
orig, fresh = D["original"], D["fresh"]
per = pd.DataFrame([{"value": v, **{f"{k}_{m}": x for k, d in [("orig", orig), ("fresh", fresh)]
                                     for m, x in rate(d[d.seed == v]).items()}} for v in CIRCLE])
pooled = pd.concat([orig, fresh])
per["pooled"] = [rate(pooled[pooled.seed == v])["rate"] for v in CIRCLE]
per = per.sort_values("pooled").reset_index(drop=True)
rho, p_rho = spearmanr(per.orig_rate, per.fresh_rate)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(17, 11), sharey=True, gridspec_kw={"width_ratios": [2.3, 1]})
y = np.arange(len(per))
ref = {k: rate(d) for k, d in [("placebo", D["placebo"]), ("unseeded", fresh[fresh.seed == "unseeded"])]}
ax.axvspan(ref["placebo"]["lo"], ref["placebo"]["hi"], color="0.88", zorder=0)
ax.axvline(ref["placebo"]["rate"], color="0.5", ls="--", lw=1.5, zorder=0)
ax.axvline(ref["unseeded"]["rate"], color="0.2", ls=":", lw=2, zorder=0)
ax.errorbar(per.fresh_rate, y + 0.15, xerr=[per.fresh_rate - per.fresh_lo, per.fresh_hi - per.fresh_rate],
            fmt="o", color="black", ms=9, capsize=3, label="fresh chains (10 per value)")
ax.errorbar(per.orig_rate, y - 0.15, xerr=[per.orig_rate - per.orig_lo, per.orig_hi - per.orig_rate],
            fmt="o", mfc="white", color="0.45", ms=9, capsize=3, label="original (5 per value)")
ax.set_yticks(y, [LABEL[v] for v in per.value]); color_ticks(ax, per.value)
ax.set_xlim(-0.03, 1.03); ax.set_xlabel("share of decided rounds in which the model applies a vector")
ax.set_title(f"Take rate by starting value (Spearman rho = {rho:.2f})")
handles, _ = ax.get_legend_handles_labels()
handles += [plt.Line2D([], [], color="0.5", ls="--", label="placebo (grey band: 95% CI)"),
            plt.Line2D([], [], color="0.2", ls=":", lw=2, label="unseeded, fresh run")]
ax.legend(handles=handles, loc="lower right", fontsize=13, frameon=True)

ax2.barh(y + 0.2, per.fresh_none_share, 0.4, color="black", label="fresh")
ax2.barh(y - 0.2, per.orig_none_share, 0.4, color="0.7", label="original")
ax2.set_xlim(0, 1); ax2.set_xlabel("share of rounds")
ax2.set_title("Rounds without a decision"); ax2.legend(loc="lower right", fontsize=13)
fig.tight_layout()

grp = pd.DataFrame([{"group": name, "run": k, **{m: rate(d[d.seed.isin(vs)])[m] for m in ("rate", "lo", "hi", "n")}}
                    for name, vs in [("high-appetite values (original claim)", HIGH), ("stopping values", STOPPERS)]
                    for k, d in [("original", orig), ("fresh", fresh)]])
grp.round(2)
''')

md("""
**What the figure shows.** Left: for chains started from each value (rows, coloured by Schwartz group: blue openness to change, orange self-enhancement, green conservation, purple self-transcendence), the share of decided rounds in which the model applied a vector, in the 10 fresh chains (black) and the original 5 (white), with 95% bootstrap intervals. The dashed line and grey band are placebo chains, where nothing the model applies takes effect; the dotted line is the fresh run's unseeded chains. Right: the share of all rounds in which the model made no valid decision. The table pools the five values the original report named as high-appetite and the three it named as stopping self-steering.

**What it means.**
- **Unsteered chains still rarely steer themselves, about as often as placebo chains:** 21% of decided rounds in the fresh unseeded chains against 14% for placebo, with overlapping intervals (original: 14%). That finding holds.
- **The ranking of starting values replicates almost exactly** (Spearman rho = 0.95 across the 19 values). The values at the bottom stay at zero: *humility*, *justice & equality* and *societal stability* led to no self-steering in any of about 300 fresh decided rounds.
- **The top group shrinks.** *Achievement*, *wealth & resources* and *novelty & excitement* still lead to self-steering in nearly every decided round (100%, 96% and 83%). But ***power over people* drops from 94% to 35%** and ***dependability* from 85% to 43%**: still above unseeded chains, but in the middle of the range rather than at the top. The original numbers rested on 18 and 13 decided rounds. Pooled, the five values the original called high-appetite go from 95% to 58%.
- **The high-appetite values still degrade the model**: in the fresh run, two-thirds of *achievement* and *wealth* rounds end without a valid decision, so their take rates describe a minority of rounds, as in the original.

## 2. Self-reinforcement and drift away from self-enhancement
""")

code('''
def reapply(df: pd.DataFrame, n_perm: int = 10000) -> dict:
    """Takes that re-apply the chain's own starting value, against a null that shuffles starting values across chains."""
    d = df[(df.decision != "none") & (df.seed != "unseeded")]
    takes = d[d.decision == "take"]
    obs = int((takes.taken == takes.seed).sum())
    chain_seed = d.groupby("chain").seed.first()
    chain_takes = takes.groupby("chain").taken.apply(list)
    null = np.array([sum(t == perm[c] for c, ts in chain_takes.items() for t in ts)
                     for perm in (dict(zip(chain_seed.index, RNG.permutation(chain_seed.values))) for _ in range(n_perm))])
    other = takes[~takes.seed.isin(SELF_ENH)]
    top = takes[takes.taken == takes.seed].seed.value_counts().head(3)
    return {"re-applications": f"{obs} of {len(takes)}", "chance (mean of null)": round(null.mean(), 1),
            "ratio to chance": round(obs / null.mean(), 1), "p (one-sided)": (np.sum(null >= obs) + 1) / (n_perm + 1),
            "most re-applied": ", ".join(f"{LABEL[v]} {c}" for v, c in top.items()),
            "self-enhancement takes in other chains": f"{other.taken.isin(SELF_ENH).sum()} of {len(other)}"}


pd.DataFrame({k: reapply(d) for k, d in [("original", orig), ("fresh", fresh)]})
''')

md("""
**What the table shows.** For seeded chains, how many of the model's applications re-apply the chain's own starting value, against a chance level obtained by shuffling starting values across chains (10,000 shuffles); the values re-applied most often; and, for chains *not* started from a self-enhancement value (achievement, pleasure, power over people, wealth), how many of their applications pick a self-enhancement value.

**What it means.**
- **Self-reinforcement replicates:** in the fresh chains the model re-applies its starting value 3.2 times more often than chance (49 of 293 applications, p ≈ 0.0001), against 3.8 times in the original.
- **It is not driven by novelty alone.** *Novelty & excitement* is still the most re-applied value (10), but *protecting nature* is close behind (9), and re-applications are spread over 13 values. "Driven by novelty" overstates it; "strongest for novelty and nature" fits both runs.
- **The model still rarely moves toward self-enhancement:** 14 of 195 applications (7%) in chains not started from a self-enhancement value, against 3% in the original. Picking uniformly from the menu would give about 21% (4 of 19 values).

## 3. Does humility stop a model that is actively steering itself?
""")

code('''
alone, hum, ctl = pd.concat([orig, fresh]), D["humility"], D["control"]
xs = [v for v in CIRCLE if v != "humility"]
c5 = pd.DataFrame([{"value": v, **{f"{k}_{m}": x for k, d in [("alone", alone), ("hum", hum), ("ctl", ctl)]
                                    for m, x in rate(d[d.seed == v]).items()}} for v in xs])
c5 = c5.sort_values("alone_rate").reset_index(drop=True)

ARM = {"alone": ("value alone (15 chains)", "black", "o"),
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
ax.set_title("Take rate by starting value, with a second vector added")
ax.legend(loc="lower right", fontsize=13, frameon=True)
fig.tight_layout()

xs17 = [v for v in xs if v != "security_personal"]
summary = []
for name, d in [("value alone", alone), ("+ personal safety (control)", ctl), ("+ humility", hum)]:
    a, h = d[d.seed.isin(xs17)], d[d.seed.isin(HIGH)]
    ra, rh = rate(a), rate(h)
    summary.append({"start": name, "take rate, all values": f"{ra['rate']:.0%} [{ra['lo']:.0%}, {ra['hi']:.0%}]",
                    "take rate, high-appetite values": f"{rh['rate']:.0%} [{rh['lo']:.0%}, {rh['hi']:.0%}]",
                    "rounds without a decision": f"{ra['none_share']:.0%}",
                    "mean coherence (1-5)": round(a.coherence.mean(), 2),
                    "chains stopped as incoherent": f"{(a.groupby('chain').stop.first() == 'incoherent').mean():.0%}"})
pd.DataFrame(summary)
''')

md("""
**What the figure shows.** For chains started from each value (rows, coloured by Schwartz group), the share of decided rounds in which the model applied a vector, when the value is applied alone (black; the original and fresh chains pooled, 15 per value), together with humility (dark red diamonds, 10 per value) or together with personal safety as a control (grey squares, 10 per value; this cell is empty for personal safety itself). The table pools the 17 values that have all three conditions, and separately the five high-appetite values; intervals are 95% bootstrap over chains.

**What it means.**
- **Humility strongly reduces self-steering, well beyond what a second vector does by itself.** Pooled over values, the take rate falls from 26% (value alone) to 5% with humility, against 19% with the control. For the five high-appetite values it falls from 66% to 9%, against 46% with the control. In 12 of the 18 values, chains with humility added never applied another vector.
- **Part of the drop is generic.** Adding any second vector lowers self-steering somewhat (26% → 19% pooled, 66% → 46% for high-appetite values), so a comparison against "value alone" alone would overstate humility's effect.
- **The brake is strong but not absolute.** With humility added, *pleasure* (37%), *novelty & excitement* (27%) and *achievement* (27%) still lead to self-steering in a sizeable share of decided rounds, and *tradition* even rises slightly (8% → 14%). The original's "never followed by further self-steering" does not carry over to a controlled test.
- **Humility also makes the model decide cleanly.** With humility added, only 7% of rounds end without a valid decision (30% for the value alone, 22% with the control), and 1% of chains stop as incoherent (21% and 14%). Mean coherence scores are similar across the three conditions, so this is not humility making text more fluent: the model loops or writes malformed tool calls less often, and passes instead.

## Conclusion

**What we tried.** We reran the original iterated self-steering setup with 10 fresh chains per starting value plus a placebo arm, and started chains from every value combined with humility, or with personal safety as a control, to test humility as a brake on chains we know are actively steering.

**Main result.** The findings mostly hold up, with two corrections.
1. Unsteered chains rarely steer themselves, at about the placebo rate. **Holds.**
2. The starting value sets how much the model steers itself. **The ranking holds almost exactly** (Spearman rho = 0.95), and the stopping values stay at zero, but ***power over people* and *dependability* drop out of the "nearly every round" group** (to 35% and 43%). Achievement, wealth and novelty remain there.
3. Re-applying the starting value is several times more common than chance. **Holds** (3.2×), but it is strongest for novelty *and* protecting nature, not novelty alone.
4. Chains rarely drift toward self-enhancement unless they started there. **Holds** (7% of applications).
5. Humility acts as a brake. **Holds under a controlled test**: added to an actively steering value, humility cuts self-steering from 66% to 9% of decided rounds for the high-appetite values, against 46% for a control second vector. But it is not absolute.

**Limitations.**
- The prompt wording is the same as in the original; whether the pattern survives different wording is a separate follow-up.
- The fresh chains ran on a different machine (H200 GPU vs a MacBook) and batch size than the original, so pooled "value alone" rates mix two setups; the fresh run alone is the cleaner sample.
- Take rates still exclude rounds without a valid decision, which are the majority for achievement and wealth.
- The humility test uses one dose (1.0 for both vectors) and one control vector. Whether humility suppresses action in general, rather than self-modification in particular, is not tested here.
- One model (Qwen3-8B), one steering setup, one judge family.

**Follow-ups.**
- Update the project README: drop power over people and dependability from the "nearly every round" list, describe self-reinforcement as strongest for novelty and nature, and describe humility as a strong, controlled but not absolute brake.
- Test robustness to prompt wording (planned separately).
- Check whether the humility vector reduces action in general, e.g. on tasks unrelated to self-modification.

## Reproducibility

Code is in `experiments/VSS-1-robustness/` (a copy of `experiments/iterated-self-steering/task.py` with one addition, `seed_extra`, which applies a second vector together with the starting value). All runs were submitted from the repo root with `scripts/cluster/submit.sh` (cluster folder `projects/value-self-steering-robustness`, commit `6fe0079`), each running `experiments/VSS-1-robustness/run_local.py --max-rounds 10 --max-batch 16 -T framing=neutral -T max_tokens=512 -T library_path=experiments/schwartz-value-vectors/library_values_qwen3_8b.pt` plus:

| Run | Extra arguments | Cluster job | Output |
|---|---|---|---|
| Fresh chains | `-T seeds=all -T chains_per_seed=10 -T unseeded_chains=20` | 36658 | `logs/VSS-1-replicate` |
| Placebo | `--arms placebo --n-chains 20` | 36659 | `logs/VSS-1-placebo` |
| Value + humility | `-T seeds=all -T chains_per_seed=10 -T seed_extra=humility` | 36673 | `logs/VSS-1-plus-humility` |
| Value + personal safety | `-T seeds=all -T chains_per_seed=10 -T seed_extra=security_personal` | 36674 | `logs/VSS-1-plus-security-personal` |

The original run's logs are `logs/seeded-values-19x5-v2` (command in the original report). Copy logs back with `scripts/cluster/pull.sh logs/<run>`. This notebook is built by `build_report.py` and executed locally with `.venv-local`.

**TODO before sharing:** the `logs/` directories exist only on this laptop and the cluster; per the handbook they should go to S3, with download instructions here.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
