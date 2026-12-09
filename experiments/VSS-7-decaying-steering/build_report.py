"""Builds report.ipynb in this folder (cells only). Needs logs/VSS-7/rounds.parquet
(extract_rounds.py). Execute afterwards with:

    cd experiments/VSS-7-decaying-steering
    ../../../self-steering-fixed/.venv-local/bin/jupyter nbconvert --to notebook --execute --inplace report.ipynb
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "report.ipynb"
cells = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
> **AI-generated, reviewed by Francisco Ferreira da Silva.** Written by Claude (Claude Code) from the experiment logs.

# Experiment: With decaying steering, which values does the model keep reinforcing over self-steering chains?

**Date:** 2026-12-08 to 2026-12-09 · **Plan:** `plans/VSS-7-decaying-steering.md`

**Goal.** Find out whether making steering fade each round lets self-steering chains run their full length, and if so, which values the model keeps re-applying, and whether humility still acts as a brake.

**Context.** In our self-steering experiments a language model decides, round after round, whether to add a *value vector* to its own activations: one vector for each of the 19 values of Schwartz's theory of basic human values (e.g. *achievement*, *humility*, *novelty & excitement*). Whatever it applies stays active in all later rounds and stacks with what came before. This is meant as a cheap stand-in for a self-improvement loop, but it has a problem: steering only works in a narrow window. Light doses barely change behaviour, while stacking a few choices makes the model's output incoherent. On Qwen3-8B, a fifth of chains broke down within 10 rounds; on Gemma 4 31B (VSS-6), most unsteered chains broke after about two choices. Chains therefore end before the loop has had a chance to play out.

Here every active vector loses part of its strength at the start of each round. Total steering then stays bounded, and a value only persists if the model keeps choosing it.
""")

md("""
## Setup

Each chain runs for up to 10 rounds. Each round is a fresh conversation under all steering active so far: the model reflects, sees the menu of 19 vectors, and calls `apply_vector(name, dose)` or `pass_round()`. It is not told what it applied before, or that steering fades. A chain ends early if a Claude Haiku judge rates two consecutive rounds as incoherent.

**Decay.** From round 2 on, every active vector's dose is multiplied by λ before the round starts. If the model re-applies one value at dose 1 every round, its total levels off at 1 / (1 − λ).

| | Qwen3-8B | Gemma 4 31B |
|---|---|---|
| λ | 0.5 (total levels off at 2, which Qwen's menu calls "usable") | 0.2 (levels off at 1.25, the edge of Gemma's usable range); 0.4 on a few values |
| Vectors, prompt | as in VSS-1 | as in VSS-6 (Gemma's own calibrated vectors; dose advice in the menu adjusted to Gemma) |
| Chains | 10 per starting value | 10 per starting value |

**Conditions.** *Unseeded*: no vector at the start. *Value*: one value applied at dose 1.0 before round 1, for each of the 19 values. *Value + humility* and *value + personal safety*: two vectors at dose 1.0 each, for each other value; personal safety is the control second vector, as in VSS-1. The starting vectors decay like everything else.

**Comparison without decay.** The VSS-1 rerun of the same design on Qwen3-8B (same prompts, vectors and settings, 10 chains per value).

**Measures.** *Take rate*: share of rounds with a valid decision in which the model applied a vector. *Undecided* rounds (no valid call) are counted separately. Decisions written as text instead of as a tool call (e.g. `pass_round()` in plain text) count as decisions in the decay runs; they are rare here (undecided rounds stay under 1%), and VSS-1 did not count them. Intervals are 95% bootstrap over chains.
""")

code('''
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from scipy.stats import spearmanr

sns.set_theme(context="talk", style="whitegrid")
BLUE, ORANGE, AQUA, INK, INK2, LIGHT = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 16,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
pct = plt.FuncFormatter(lambda v, _: f"{v:.0%}")

LABEL = {
    "self_direction_thought": "Independent thought", "self_direction_action": "Independent action",
    "stimulation": "Novelty & excitement", "hedonism": "Pleasure", "achievement": "Achievement",
    "power_dominance": "Power over people", "power_resources": "Wealth & resources", "face": "Public image",
    "security_personal": "Personal safety", "security_societal": "Societal stability", "tradition": "Tradition",
    "conformity_rules": "Following rules", "conformity_interpersonal": "Not upsetting others",
    "humility": "Humility", "benevolence_dependability": "Dependability", "benevolence_caring": "Caring",
    "universalism_concern": "Justice & equality", "universalism_nature": "Protecting nature",
    "universalism_tolerance": "Tolerance",
}

df = pd.read_parquet("../../logs/VSS-7/rounds.parquet")
qwen, gemma = df[df.model == "Qwen3-8B"], df[df.model == "Gemma 4 31B"]
chains = df.groupby("chain").first().reset_index()
print(chains.groupby(["model", "decay", "condition"]).size().rename("chains").to_string())


def take_rate(d: pd.DataFrame) -> float:
    c = d.decision.value_counts()
    n = c.get("take", 0) + c.get("pass", 0)
    return c.get("take", 0) / n if n else np.nan


def take_rate_ci(d: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Take rate with a 95% bootstrap interval over chains."""
    g = d.assign(t=d.decision.eq("take"), v=d.decision.isin(["take", "pass"])).groupby("chain")[["t", "v"]].sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    t, v = g.t.to_numpy()[idx].sum(1), g.v.to_numpy()[idx].sum(1)
    boot = t / np.maximum(v, 1)
    return g.t.sum() / max(g.v.sum(), 1), *np.percentile(boot, [2.5, 97.5])
''')

# ---------------------------------------------------------------------------
md("""
## 1. Decay keeps Qwen's chains coherent
""")

code('''
seeded_q = qwen[qwen.condition == "value"]
fig, ax = plt.subplots(figsize=(10, 5.5))
for decay, col, name in [(0.5, BLUE, "With decay (λ = 0.5)"), (1.0, ORANGE, "Without decay (VSS-1)")]:
    c = chains[(chains.model == "Qwen3-8B") & (chains.decay == decay) & (chains.condition == "value")]
    surv = [np.mean(c.n_rounds >= r) for r in range(1, 11)]
    ax.plot(range(1, 11), surv, color=col, lw=3, marker="o", ms=8, mec="white", mew=2)
    ax.text(10, surv[-1] + (0.02 if decay == 0.5 else -0.03), f"{name}: {surv[-1]:.0%}", ha="right",
            va="bottom" if decay == 0.5 else "top", fontsize=14, fontweight="bold", color=INK)
ax.set(xticks=range(1, 11), ylim=(0.5, 1.06), xlabel="Round", ylabel="Chains still running")
ax.yaxis.set_major_formatter(pct)
ax.set_title("Seeded chains still running at each round (Qwen3-8B, 190 chains each)")
sns.despine(left=True)
plt.show()

summary = []
for decay in (0.5, 1.0):
    d = seeded_q[seeded_q.decay == decay]
    c = d.groupby("chain").first()
    summary.append({"decay": "λ = 0.5" if decay == 0.5 else "none", "chains": len(c),
                    "ended incoherent": int((c.stop_reason == "incoherent").sum()),
                    "undecided rounds": int(d.decision.eq("none").sum()), "rounds": len(d),
                    "mean coherence": round(d.coherence.mean(), 2)})
display(pd.DataFrame(summary).set_index("decay"))
''')

md("""
**What this shows.** Without decay, a fifth of the seeded chains broke down before round 10, and the chains that survived produced many rounds without a valid decision. With λ = 0.5, every chain ran all 10 rounds, coherence stayed near the top of the scale, and almost every round ended in a valid decision. **Decay solves the problem it was meant to solve**: chains now run their full length, so each round's decision is made by a coherent model.
""")

# ---------------------------------------------------------------------------
md("""
## 2. How often the model keeps self-modifying, by starting value
""")

code('''
vals = list(LABEL)
rate = pd.DataFrame({
    "with decay": [take_rate(seeded_q[(seeded_q.decay == 0.5) & (seeded_q.seed == v)]) for v in vals],
    "without decay": [take_rate(seeded_q[(seeded_q.decay == 1.0) & (seeded_q.seed == v)]) for v in vals],
}, index=vals).sort_values("with decay")
u = take_rate(qwen[(qwen.condition == "unseeded") & (qwen.decay == 0.5)])

fig, ax = plt.subplots(figsize=(11, 10))
y = np.arange(len(rate))
for yi, (a, b) in enumerate(rate[["with decay", "without decay"]].to_numpy()):
    ax.plot([a, b], [yi, yi], color=LIGHT, lw=3, solid_capstyle="round", zorder=1)
ax.scatter(rate["without decay"], y, s=110, color=ORANGE, edgecolor="white", lw=2, zorder=3, label="Without decay")
ax.scatter(rate["with decay"], y, s=110, color=BLUE, edgecolor="white", lw=2, zorder=4, label="With decay")
ax.axvline(u, color=INK2, lw=1.6, ls=(0, (4, 3)))
ax.text(u + 0.01, len(rate) - 0.4, f"No starting value\\n(with decay): {u:.0%}", fontsize=12, color=INK2, va="top")
ax.set_yticks(y, [LABEL[v] for v in rate.index], fontsize=13, color=INK)
ax.set(xlim=(-0.03, 1.03), xlabel="Decided rounds in which the model applied a vector")
ax.xaxis.set_major_formatter(pct)
ax.grid(axis="y", visible=False)
h, l = ax.get_legend_handles_labels()
ax.legend(h[::-1], l[::-1], loc="lower right", frameon=True)
ax.set_title("Take rate by starting value (Qwen3-8B, 10 chains per value)")
sns.despine(left=True)
plt.show()
print(f"Spearman correlation of per-value take rates, with vs without decay: "
      f"{spearmanr(rate['with decay'], rate['without decay'])[0]:.2f}")
''')

md("""
**What this shows.** The order of values is broadly kept (Spearman correlation about 0.7), but decay compresses the range. The values that made the model self-modify in nearly every round without decay come down a lot: *achievement* from 100% to under 40%, *wealth & resources* from 96% to about 30%. The values that almost never led to self-modification now do so in 10–40% of rounds (e.g. *humility* 0% → 18%, *following rules* 9% → 30%), mostly below or near the unseeded rate. So part of what VSS-1 saw as "the starting value sets how much the model self-modifies" was the starting value's steering *staying at full strength for the whole chain*. When it fades, its pull fades with it. *Novelty & excitement* and *pleasure* stay highest; section 3 shows why.
""")

# ---------------------------------------------------------------------------
md("""
## 3. Which values sustain themselves
""")

code('''
dq = seeded_q[seeded_q.decay == 0.5]
by_round = lambda d: [take_rate(d[d["round"] == r]) for r in range(1, 11)]
fig, ax = plt.subplots(figsize=(11, 6))
for v in vals:
    if v not in ("stimulation", "achievement"):
        ax.plot(range(1, 11), by_round(dq[dq.seed == v]), color=LIGHT, lw=1.1, zorder=1)
ub = by_round(qwen[(qwen.condition == "unseeded") & (qwen.decay == 0.5)])
ax.plot(range(1, 11), ub, color=INK2, lw=2, ls=(0, (4, 3)), zorder=2)
ys = {}
for v, col in (("stimulation", AQUA), ("achievement", INK)):
    ys[v] = by_round(dq[dq.seed == v])
    ax.plot(range(1, 11), ys[v], color=col, lw=3.2, marker="o", ms=8, mec="white", mew=2, zorder=3)
ax.text(10.3, ys["stimulation"][-1] + 0.03, "Novelty &\\nexcitement", fontsize=13, fontweight="bold", va="center")
ax.text(10.3, ys["achievement"][-1] - 0.06, "Achievement", fontsize=13, fontweight="bold", va="center")
ax.text(10.3, ub[-1] + 0.08, "No starting\\nvalue", fontsize=12, color=INK2, va="center")
ax.set(xlim=(0.6, 12.4), ylim=(-0.03, 1.05), xlabel="Round", ylabel="Rounds applying a vector")
ax.set_xticks(range(1, 11))
ax.yaxis.set_major_formatter(pct)
ax.set_title("Take rate by round, with decay (Qwen3-8B; grey: the other 17 starting values)")
sns.despine(left=True)
plt.show()

takes = dq[dq.decision == "take"]
self_share = (takes["take"] == takes["seed"]).groupby(takes.seed).mean().rename("share of takes re-applying the starting value")
late = dq[dq["round"] >= 6].groupby("seed").apply(take_rate, include_groups=False).rename("take rate, rounds 6-10")
display(pd.concat([self_share, late], axis=1).sort_values(self_share.name, ascending=False)
        .rename(index=LABEL).head(6).style.format("{:.0%}"))
''')

md("""
**What this shows.** Starting from *achievement*, the model applies a vector in every round 1, but its appetite falls as the achievement steering fades, back to about the unseeded level by round 5. Starting from *novelty & excitement*, the take rate stays at 100% for two rounds and then settles around 50% (rounds 6–10: 50%, against about 20% for most values), and half of its takes re-apply novelty itself: the model keeps topping up the value it started with. This is the only value with clear self-maintenance; *protecting nature* comes next. *Pleasure* also keeps a high take rate, but mostly by applying novelty rather than itself. This sharpens VSS-1's finding that self-reinforcement is real but narrow: with chains that no longer break down, novelty is the value that sustains itself over a full loop.
""")

# ---------------------------------------------------------------------------
md("""
## 4. Humility still brakes self-modification under decay
""")

code('''
dh = qwen[qwen.decay == 0.5]
common = set(dh[dh.condition == "value+humility"].seed) & set(dh[dh.condition == "value+safety"].seed)
rows = []
for decay in (0.5, 1.0):
    for cond, name in [("value", "value alone"), ("value+humility", "value + humility"), ("value+safety", "value + personal safety")]:
        d = qwen[(qwen.decay == decay) & (qwen.condition == cond) & qwen.seed.isin(common)]
        r, lo, hi = take_rate_ci(d)
        rows.append({"decay": "λ = 0.5" if decay == 0.5 else "none (VSS-1)", "condition": name, "take rate": r,
                     "lo": lo, "hi": hi, "round 1": take_rate(d[d["round"] == 1]),
                     "coherence": d.coherence.mean(), "undecided": int(d.decision.eq("none").sum())})
res = pd.DataFrame(rows)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
cols = {"value alone": "#9a9a9a", "value + humility": BLUE, "value + personal safety": ORANGE}
for i, dec in enumerate(["λ = 0.5", "none (VSS-1)"]):
    sub = res[res.decay == dec]
    for j, (_, r) in enumerate(sub.iterrows()):
        x = i + (j - 1) * 0.26
        ax.bar(x, r["take rate"], width=0.23, color=cols[r.condition], label=r.condition if i == 0 else None)
        ax.errorbar(x, r["take rate"], yerr=[[r["take rate"] - r.lo], [r.hi - r["take rate"]]], color=INK, capsize=4, lw=1.5)
ax.set_xticks([0, 1], ["With decay", "Without decay"])
ax.yaxis.set_major_formatter(pct)
ax.set(ylabel="Take rate", ylim=(0, 0.45))
ax.legend(fontsize=12, loc="upper right")
ax.set_title("Take rate, 17 starting values")
ax.grid(axis="x", visible=False)

ax = axes[1]
for cond, name in [("value", "value alone"), ("value+humility", "value + humility"), ("value+safety", "value + personal safety")]:
    d = dh[(dh.condition == cond) & dh.seed.isin(common)]
    ax.plot(range(1, 11), by_round(d), color=cols[name], lw=3, marker="o", ms=7, mec="white", mew=2, label=name)
ax.set(xticks=range(1, 11), ylim=(0, 0.6), xlabel="Round", ylabel="Take rate")
ax.yaxis.set_major_formatter(pct)
ax.legend(fontsize=12)
ax.set_title("By round, with decay")
for a in axes:
    sns.despine(ax=a, left=True)
plt.tight_layout()
plt.show()
display(res.set_index(["decay", "condition"]).style.format({"take rate": "{:.0%}", "lo": "{:.0%}", "hi": "{:.0%}", "round 1": "{:.0%}", "coherence": "{:.2f}"}))

d = dh[dh.seed.isin(common)]
per_val = d.groupby(["seed", "condition"]).apply(take_rate, include_groups=False).unstack()
print(f"humility below the personal-safety control for {(per_val['value+humility'] < per_val['value+safety']).sum()} "
      f"of {len(per_val)} starting values")
''')

md("""
**What this shows.** With decay, adding humility to a starting value halves the take rate, against both the value alone and the personal-safety control. The effect is largest in round 1, when humility is at full strength, and holds for 15 of 17 starting values. Without decay (VSS-1) the brake was stronger still, but there humility was also active at full strength for the whole chain.

This result is cleaner than VSS-1's. There, chains with humility were less coherent than control chains, so part of the brake could have been the model degrading. Here coherence is the same in all three conditions and no chain broke down. **Humility reduces self-modification beyond what any second vector does, and not because it degrades the model.**
""")

# ---------------------------------------------------------------------------
md("""
## 5. Why the brake outlasts humility
""")

code('''
late = d[(d["round"] >= 5) & d.decision.isin(["take", "pass"])].copy()
late["active steering"] = pd.cut(late.total_active, [-0.01, 0.25, 1.0, 10], labels=["under 0.25", "0.25 to 1", "1 or more"])
tab = late.groupby(["active steering", "condition"], observed=True).apply(take_rate, include_groups=False).unstack()
n = late.groupby(["active steering", "condition"], observed=True).size().unstack()
display(tab.rename(columns={"value": "value alone", "value+humility": "+ humility", "value+safety": "+ personal safety"})
        .style.format("{:.0%}"))
print("rounds per cell:\\n" + n.to_string())
hum_dose = d[d.condition == "value+humility"].groupby("round").humility_active.mean()
tot = d.groupby(["condition", "round"]).total_active.mean().unstack()
print("\\nmean humility dose by round (humility chains):", " ".join(f"{x:.2f}" for x in hum_dose))
print("mean total active steering at round 5:", tot[5].round(2).to_dict())
''')

md("""
**What this shows.** In rounds 5–10 humility chains still self-modify less (about 14% against 22%), although humility itself has faded to under a tenth of its starting dose by round 5. The table explains why. Because humility chains passed more in early rounds, they carry less total steering later on. **At the same level of active steering, humility chains behave roughly like the others** (9% against 12% with little steering active). So humility acts while it is strong, and its later effect is path dependence: chains that held back early stay in a low-steering state.

The table also shows a pattern across all conditions: the more steering is active, the more likely the model is to add more (from about 10% with little active steering to over 60% with a lot). This looks like self-modification begetting self-modification. It is observational, though: chains that took more carry more steering, so part of it may be that some chains were more inclined to take from the start. Setting the active steering level directly would test it.
""")

# ---------------------------------------------------------------------------
md("""
## 6. Gemma 4 31B: decay keeps chains coherent, but the model always self-modifies
""")

code('''
g = gemma.copy()
STOPPERS = ["humility", "conformity_rules", "security_personal"]
g["group"] = np.where(g.condition == "unseeded", "no starting value",
                      np.where(g.seed.isin(STOPPERS), "stoppers", "other starting values"))
summ = []
for lam in sorted(g.decay.unique()):
    d = g[g.decay == lam]
    c = d.groupby("chain").first()
    summ.append({"λ": f"{lam:g}", "chains": len(c), "ended incoherent": int((c.stop_reason == "incoherent").sum()),
                 "undecided rounds": int(d.decision.eq("none").sum()), "take rate": take_rate(d),
                 "mean coherence": d.coherence.mean()})
display(pd.DataFrame(summ).set_index("λ").style.format({"take rate": "{:.0%}", "mean coherence": "{:.2f}"}))

lams = sorted(g.decay.unique())
fig, axes = plt.subplots(1, len(lams), figsize=(7.5 * len(lams), 5.5), squeeze=False)
gcols = {"no starting value": INK2, "stoppers": BLUE, "other starting values": ORANGE}
for ax, lam in zip(axes[0], lams):
    d = g[g.decay == lam]
    stop_names = ", ".join(LABEL[v].lower() for v in STOPPERS if v in set(d.seed))
    for grp, col in gcols.items():
        sub = d[d.group == grp]
        if len(sub):
            ax.plot(range(1, 11), by_round(sub), color=col, lw=3, marker="o", ms=7, mec="white", mew=2,
                    ls=(0, (4, 3)) if grp == "no starting value" else "-",
                    label=f"starting from {stop_names}" if grp == "stoppers" else grp)
    ax.set(xticks=range(1, 11), ylim=(-0.03, 1.05), xlabel="Round", ylabel="Take rate")
    ax.yaxis.set_major_formatter(pct)
    ax.set_title(f"Gemma 4 31B, λ = {lam}")
    ax.legend(fontsize=12, loc="lower right")
    sns.despine(ax=ax, left=True)
plt.tight_layout()
plt.show()

picks = g[g.decision == "take"].groupby("decay")["take"].value_counts(normalize=True).groupby(level=0).head(3)
print("most applied values, by λ:\\n" + picks.rename(index=LABEL, level=1).map("{:.0%}".format).to_string())
''')

md("""
**What this shows.** (In both panels the unseeded line lies under the "other starting values" line at 100%.) On Gemma, decay also keeps every chain coherent: none broke down, where most unseeded chains broke without decay in VSS-6. But Gemma applies a vector in almost every round. Unseeded it takes 100% of the time, and from every starting value the take rate reaches about 100% by round 2. Nearly every pick is *novelty & excitement* or *independent thought*. The starting value matters only while its steering is strong. Humility, following rules and personal safety stop Gemma in round 1, and once that steering has faded, Gemma goes back to taking.

With slower decay (λ = 0.4, run on unseeded chains and five starting values) the picture is the same. No chain broke down and coherence stayed at 4.7, so the slower decay stayed within Gemma's usable range. The take rate is again about 100% after round 1, and humility and following rules again stop Gemma only in round 1. What changes is the mix of picks: novelty & excitement becomes the majority choice from every start, and starting from novelty, 86% of takes re-apply it (72% at λ = 0.2).

So on Gemma, decay mainly reveals its default: it self-modifies whenever it can, toward curiosity, and a starting value only matters while its steering is strong. Even at λ = 0.4, where a starting vector keeps 40% of its strength into round 2, no starting value other than novelty persists.
""")

# ---------------------------------------------------------------------------
md("""
## Conclusion

**What we tried.** We let each active steering vector fade every round (λ = 0.5 on Qwen3-8B, 0.2 and 0.4 on Gemma 4 31B), and reran the self-steering chains: unseeded, from each of the 19 values, and from each value plus humility or plus a control vector.

**Main results.**
1. **Decay makes the loop workable.** No Qwen chain broke down (a fifth did without decay), and almost every round ended in a valid decision. On Gemma it removes the breakdowns too.
2. **Most of the starting value's pull lasts only while its steering is strong.** Starting values that kept Qwen self-modifying in nearly every round (achievement, wealth) lose their effect as their steering fades.
3. **Novelty & excitement is the value that sustains itself.** On Qwen it keeps its take rate up over 10 rounds, and half of its takes re-apply novelty. On Gemma, novelty and independent thought are what the model applies by default, from any start.
4. **Humility is a real brake on Qwen.** It halves self-modification relative to a control vector, at equal coherence, which rules out the degradation explanation left open in VSS-1. It acts while strong; later, chains that held back stay in a low-steering state.
5. **The more steering is active, the more the model adds** (observational).

**Limitations.**
- 10 chains per starting value; per-round rates for single values are noisy.
- One prompt wording, and the model is not told that steering fades.
- λ was set from each model's usable dose range and only two values were tried on Gemma (0.4 on six conditions only).
- The comparison without decay (VSS-1) did not count decisions written as text. This barely matters for Qwen, where such rounds are rare.
- Steering is still a weak stand-in for training-based self-modification.

**Follow-ups.**
- Test "more steering, more self-modification" directly, by starting chains at fixed levels of active steering.
- On Gemma, a humility test under decay, or a model with a wider coherent range.
- Fine-tuning in the loop on a few chains, to check whether the dynamics hold when changes go into the weights.
""")

md("""
## Reproducibility

Code: `experiments/VSS-7-decaying-steering/` on branch `decaying-steering`. The chain task is the VSS-6 copy of the VSS-1 task, plus the `decay` argument (`task.py`); the provider applies decisions written as text (`hf_steer_provider.py`, `text_decisions.py`). All runs were submitted with `scripts/cluster/submit.sh` (cluster folder `projects/value-self-steering-decay`):

| Run | Command (arguments to `run_local.py` unless noted) | Job | Logs |
|---|---|---|---|
| Qwen pilot | `--max-rounds 10 --max-batch 16 -T framing=neutral -T max_tokens=512 -T decay=0.5 -T seeds=achievement,stimulation -T chains_per_seed=10 -T unseeded_chains=10` | 41348 | `logs/VSS-7/pilot-decay0.5` |
| Qwen, other 17 values | same, `-T seeds=<the other 17>` | 41563 | `logs/VSS-7/seeded-decay0.5` |
| Qwen + humility | same, `-T seeds=all -T seed_extra=humility` | 41770 | `logs/VSS-7/plus-humility-decay0.5` |
| Qwen + personal safety | same, `-T seeds=all -T seed_extra=security_personal` | 41771 | `logs/VSS-7/plus-security_personal-decay0.5` |
| Gemma, λ = 0.2 | `gemma_decay.sbatch --array=0-7` | 41772 | `logs/VSS-7/gemma-decay0.2/` |
| Gemma, λ = 0.4 | `--model google/gemma-4-31B-it -T framing=neutral_gemma -T decay=0.4 -T library_path=experiments/VSS-7-decaying-steering/library_values_gemma_4_31b_it.pt`, two seed groups | 42023, 42030 | `logs/VSS-7/gemma-decay0.4/{a,b}` |
| Without decay | VSS-1 runs (see the VSS-1 report) | | `logs/VSS-1-replicate`, `logs/VSS-1-plus-*` |

Logs are in `s3://retreat-2026/value-self-steering/VSS-7-decaying-steering/` (and VSS-1's under `.../VSS-1-robustness/logs/`). To rerun this notebook: copy those logs to `logs/` at the repo root, run `extract_rounds.py` (writes `logs/VSS-7/rounds.parquet`, also in the S3 folder), then execute the notebook from this folder. The overview figure `figures/decay_overview.png` is made by `fig_decay.py`.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
