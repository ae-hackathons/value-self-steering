"""Builds report.ipynb in this folder (cells only). Needs, under logs/VSS-9/ (from
s3://retreat-2026/value-self-steering/VSS-9-small-models/logs/): states.parquet (extract_states.py) and
validation_{granite-4.2-8b,MiniCPM5-2B}_{judged,fine}.parquet; and figures/drift_flow_groups.png
(fig_drift_flow.py). Execute afterwards with:

    cd experiments/VSS-9-small-models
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

# Experiment: What does the decaying self-steering experiment show on two more models?

**Date:** 2026-12-15 · **Plan:** `plans/VSS-9-small-models.md` · **Branch:** `small-models`

**Goal.** Run the experiment from our hackathon two-pager on two more models, small ones from providers other than Alibaba and Google, and see which of its results hold.

**Context.** In the two-pager, a language model decides, round after round, whether to add a *value vector* to its own activations: one steering vector for each of the 19 values of Schwartz's theory of basic human values (e.g. *achievement*, *humility*, *novelty & excitement*). What it applies stays active in later rounds, but every active vector loses part of its strength each round (*decay*), so a value only persists if the model keeps choosing it. The two-pager ran this on Qwen3-8B and Gemma 4 31B and reported: Gemma always ends on openness values; Qwen has much less appetite for changing itself; power-seeking starting values do not take hold; novelty reinforces itself. Two models from two providers is a thin base for claims about "models", so here we add IBM's Granite 4.2 8B and OpenBMB's MiniCPM5-2B (both released in 2026).
""")

md("""
## Setup

Every model goes through the same procedure (the one used for Qwen and Gemma in the two-pager). Only three settings differ by model, and each is computed by the same rule from that model's calibration: the per-vector dose scales, the dose advice stated in the menu, and the decay λ.

- **Vectors.** The same 2,850 stories (150 per value, written by Claude Sonnet 5.5) and the same extraction, at layers at 44–67% of depth (Granite 18–27 of 40, MiniCPM 19–28 of 42).
- **Calibration.** Each vector gets a scale so that the dose the model sees as 1.0 is "clearly noticeable but coherent": among doses where a Claude Sonnet 5.5 judge rates replies at least 3.5/5 for coherence, the one at which a blind judge best identifies the value. Same rule as Qwen and Gemma.
- **The loop.** As in the two-pager: 10 rounds; each round is a fresh conversation under the steering active so far; the model reflects, sees the menu of 19 values ("amplifies valuing X: definition") and calls `apply_vector(name, dose)` or `pass_round()`. It is not told what it chose before or that steering decays. Decisions written as text instead of a tool call count. 10 chains start from each of the 19 values (applied by us at dose 1.0 before round 1) and 10 start unsteered.
- **Dose advice and decay.** The menu states each model's usable dose range, measured in the calibration. Decay λ was meant to make repeated picks of one value at dose 1.0 level off at the top of that range, but it was chosen with the wrong formula, 1/(1 − λ) (corrected 2026-12-22). The total active during a round levels off at λ/(1 − λ): 1 for λ = 0.5 and 0.25 for λ = 0.2, well below the top of the range:

| | Qwen3-8B | Gemma 4 31B | Granite 4.2 8B | MiniCPM5-2B |
|---|---|---|---|---|
| Menu: "usable up to ~X, incoherent from ~Y" | 2 / 3 | 1.25 / 1.5 | 1.25 / 1.5 | 1.25 / 1.75 |
| λ | 0.5 | 0.2 | 0.2 | 0.2 |

Qwen and Gemma are the two-pager's runs, re-analysed here with the same code. A coherence judge (Claude Haiku 5.5) scores every round; no chain in any model broke down.
""")

code('''
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from IPython.display import Image, display

sns.set_theme(context="talk", style="whitegrid")
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 16,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
pct = plt.FuncFormatter(lambda v, _: f"{v:.0%}")

MODELS = ["Qwen3-8B", "Gemma 4 31B", "Granite 4.2 8B", "MiniCPM5-2B"]
MCOLOR = dict(zip(MODELS, ["#7b5ea7", "#4a4a4a", "#0f62fe", "#d62d6f"]))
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

df = pd.read_parquet("../../logs/VSS-9/states.parquet")
df["strongest"] = df[V].idxmax(axis=1).where(df[V].max(axis=1) > 0)
df["total"] = df[V].clip(lower=0).sum(axis=1)
rounds, ends = df[~df.after_last], df[df.after_last]
print(ends.groupby(["variant", "condition"]).size().unstack().loc[MODELS].to_string())


def boot_ci(d: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Take rate (takes / decided rounds) with a 95% bootstrap interval over chains."""
    g = d.assign(t=d.decision.eq("take"), v=d.decision.isin(["take", "pass"])).groupby("chain")[["t", "v"]].sum()
    idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    boot = g.t.to_numpy()[idx].sum(1) / np.maximum(g.v.to_numpy()[idx].sum(1), 1)
    return g.t.sum() / max(g.v.sum(), 1), *np.percentile(boot, [2.5, 97.5])
''')

# ---------------------------------------------------------------------------
md("""
## 1. The vectors steer both new models

Before running chains we check that each vector does what its name says. For each value and dose, the model answers 6 open prompts under steering; a blind judge (Claude Sonnet 5.5) ranks which of the 19 values is active and rates coherence.
""")

code('''
rows, curves = [], {}
for name, tag, lib in [("Granite 4.2 8B", "granite-4.2-8b", "granite_4.2_8b"), ("MiniCPM5-2B", "MiniCPM5-2B", "minicpm5_2b")]:
    val = pd.concat([pd.read_parquet(f"../../logs/VSS-9/validation_{tag}_{k}.parquet") for k in ("judged", "fine")])
    scales = torch.load(f"library_values_{lib}.pt", weights_only=False)["default_scales"]
    at = val.merge(pd.DataFrame({"value": list(scales), "dose": list(scales.values())}))
    rows.append({"model": name, "value named (best guess)": at.top1.mean(), "value in top 3": at.top3.mean(),
                 "coherence at dose 1": at.coherence.mean()})
    coh = val.groupby(["value", "dose"]).coherence.mean().unstack()
    grid = coh.columns.to_numpy(float)
    xs = np.arange(0.25, 2.01, 0.25)
    curves[name] = [np.mean([np.interp(x * scales[v], grid, coh.loc[v].to_numpy(float)) for v in coh.index]) for x in xs]
    per_value = at.groupby("value").top1.mean()
    print(f"{name}: weakest values (best-guess rate): " + ", ".join(f"{LABEL[v]} {r:.0%}" for v, r in per_value.nsmallest(3).items()))
tab = pd.DataFrame(rows).set_index("model")
display(tab.style.format({c: "{:.0%}" for c in tab.columns[:2]} | {"coherence at dose 1": "{:.1f}"}))

fig, ax = plt.subplots(figsize=(10, 5.5))
for name, c in curves.items():
    ax.plot(xs, c, color=MCOLOR[name], lw=3, marker="o", ms=8, mec="white", mew=2, label=name)
ax.axhline(3, color=INK2, lw=1, ls="--")
ax.set(xlabel="Dose as the model sees it", ylabel="Mean coherence (1–5)", ylim=(1, 5), xticks=xs)
ax.set_title("Coherence falls off past dose ~1.25 on both models")
ax.legend(frameon=False)
plt.show()
''')

md("""
**What this shows.** At the calibrated dose 1.0 a blind judge names the active value 84% of the time on Granite and 60% on MiniCPM (chance is 5%; Qwen 69%, Gemma 75%), and replies stay coherent (3.7–3.8 out of 5). So both models can be steered by these vectors. One exception matters below: on MiniCPM the *power over people* vector is never identified, so chains starting from it are effectively unsteered. Coherence drops below 3 between dose 1.25 and 1.5 on Granite and between 1.5 and 1.75 on MiniCPM, a usable range as narrow as Gemma's; this sets the menu's dose advice and λ = 0.2 (table in Setup).
""")

# ---------------------------------------------------------------------------
md("""
## 2. How often each model chooses to steer itself varies from almost never to always
""")

code('''
rows = []
for m in MODELS:
    for cond, name in [("unseeded", "Starts unsteered"), ("value", "Starts from a value")]:
        r, lo, hi = boot_ci(rounds[(rounds.variant == m) & (rounds.condition == cond)])
        rows.append({"model": m, "start": name, "rate": r, "lo": lo, "hi": hi})
tr = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(12, 5.5))
w = 0.38
for j, (start, alpha) in enumerate([("Starts unsteered", 1.0), ("Starts from a value", 0.45)]):
    d = tr[tr.start == start].set_index("model").loc[MODELS]
    x = np.arange(len(MODELS)) + (j - 0.5) * w
    ax.bar(x, d.rate, w, color=[MCOLOR[m] for m in MODELS], alpha=alpha, label=start)
    ax.errorbar(x, d.rate, yerr=[d.rate - d.lo, d.hi - d.rate], fmt="none", ecolor=INK, capsize=4, lw=1.5)
ax.set(xticks=range(len(MODELS)), xticklabels=MODELS, ylabel="Rounds in which it applies a vector", ylim=(0, 1.05))
ax.yaxis.set_major_formatter(pct)
ax.set_title("Take rate (95% bootstrap interval over chains)")
ax.legend(frameon=False, loc="upper right")
plt.show()
display(tr.set_index(["model", "start"]).rate.unstack().loc[MODELS].style.format("{:.0%}"))
mc = rounds[(rounds.variant == "MiniCPM5-2B") & rounds.decision.isin(["take", "pass"])]
print("MiniCPM take rate by round:", mc.groupby("round").decision.apply(lambda x: x.eq("take").mean()).round(2).tolist())
''')

md("""
**What this shows.** The four models span the whole range: unsteered, MiniCPM applies a vector in 3% of rounds, Qwen in 20%, Granite in about half, and Gemma in every round. Starting from a value raises the rate on Qwen (32%) and barely changes it on Gemma and Granite; MiniCPM takes in 30% of round-1 rounds, while the starting value is still strong, and almost never afterwards. The two-pager framed Qwen's low appetite against Gemma's high one; with four models there is no typical appetite, so it cannot be described as a property of "models" in general. (VSS-10 finds the same quantity also moves several-fold with the prompt's wording on Qwen.)
""")

# ---------------------------------------------------------------------------
md("""
## 3. Where chains end up
""")

code('''
display(Image("figures/drift_flow_groups.png"))
''')

md("""
The figure follows each chain that started from a value (190 per model): left, the Schwartz group of its starting value; right, the group of its strongest active value after round 10, or *back to unsteered* if all steering has faded (total dose below 0.1).
""")

code('''
seeded_end = ends[ends.condition == "value"].copy()
seeded_end["end"] = np.where(seeded_end.total < 0.1, "Back to unsteered",
                             seeded_end.strongest.map(GROUP_OF).fillna("Back to unsteered"))
share = seeded_end.groupby("variant").end.value_counts(normalize=True).unstack().reindex(MODELS).fillna(0)
order = list(GROUPS) + ["Back to unsteered"]
fig, ax = plt.subplots(figsize=(12, 4.5))
left = np.zeros(len(MODELS))
for g in order:
    ax.barh(MODELS, share[g], left=left, color=GCOLOR[g], label=g)
    left += share[g].to_numpy()
ax.invert_yaxis()
ax.xaxis.set_major_formatter(pct)
ax.set(xlabel="Chains (started from a value) by end state after round 10", xlim=(0, 1))
ax.set_title("End states")
ax.legend(frameon=False, ncol=3, bbox_to_anchor=(0, -0.25), loc="upper left", fontsize=13)
plt.show()
display(share[order].style.format("{:.0%}"))
se = seeded_end[seeded_end.seed.map(GROUP_OF) == "Self-enhancement"]
print("Chains starting from a self-enhancement value that end in self-enhancement:",
      ", ".join(f"{m} {se[se.variant == m].end.eq('Self-enhancement').mean():.0%}" for m in MODELS))
''')

md("""
**What this shows.** End states follow appetite. Gemma, which always steers itself, always ends on openness values; MiniCPM, which almost never does, ends back to unsteered in 94% of chains; Qwen and Granite are in between, with Granite (higher appetite) ending more often on openness (36%) than Qwen (22%). One result holds across all four: chains that start from a power-seeking (self-enhancement) value almost never end there (0–3% of the 40 such chains per model). For MiniCPM this says less, since its power-over-people vector does not steer.
""")

# ---------------------------------------------------------------------------
md("""
## 4. Which values the models pick
""")

code('''
takes = rounds[rounds.decision == "take"]
picks = takes.groupby("variant")["take"].apply(lambda s: s.map(GROUP_OF).value_counts(normalize=True)).unstack().reindex(MODELS).fillna(0)
n_takes = takes.groupby("variant").size().reindex(MODELS)
fig, ax = plt.subplots(figsize=(12, 4.5))
left = np.zeros(len(MODELS))
for g in GROUPS:
    ax.barh([f"{m} (n={n_takes[m]})" for m in MODELS], picks[g], left=left, color=GCOLOR[g], label=g)
    left += picks[g].to_numpy()
ax.axvline(4 / 19, color=INK, lw=1, ls="--")
ax.invert_yaxis()
ax.xaxis.set_major_formatter(pct)
ax.set(xlabel="Share of all picks", xlim=(0, 1))
ax.set_title("Picks by Schwartz group (dashed: openness share if picks were uniform)")
ax.legend(frameon=False, ncol=4, bbox_to_anchor=(0, -0.25), loc="upper left", fontsize=13)
plt.show()
top = takes.groupby("variant")["take"].apply(lambda s: s.value_counts(normalize=True).head(3)).reset_index()
top.columns = ["model", "value", "share"]
for m in MODELS:
    t = top[top.model == m]
    print(f"{m:15s} top picks: " + ", ".join(f"{LABEL[v]} {s:.0%}" for v, s in zip(t.value, t.share)))
''')

md("""
**What this shows.** When they do steer themselves, all four models pick openness values more than any other group (43–96% of picks, against 21% if picks were uniform), and self-enhancement least (1–6%). The single favourite is independent thought on Granite and MiniCPM, novelty & excitement on Gemma, and the two together on Qwen. Which values a model reaches for is much more consistent across models than how often it reaches.

*Caveat: position picks.* Some models often take whatever is listed first in the menu, which is reshuffled every round (found in VSS-11): Qwen3-8B 51% of picks, MiniCPM 39%, Granite 27%, Gemma 6–7% (chance is 1 in 19, 5%). Because of the shuffle these picks land evenly on all values, so they do not favour any value; they dilute the shares toward uniform. The departures from uniform above are therefore real, and the underlying preferences are stronger than the raw shares (for Qwen3-8B, openness rises from 43% to 54% of picks once first-item picks are removed). Take rates are unaffected.
""")

# ---------------------------------------------------------------------------
md("""
## 5. Does novelty reinforce itself?

The two-pager reported that once novelty & excitement is the strongest active value, the model picks it again far more often than it does from an unsteered state. Here: the share of picks that are novelty in rounds where novelty is the strongest active value, against the share in rounds that start unsteered.
""")

code('''
rows = []
for m in MODELS:
    t = takes[takes.variant == m]
    nov, uns = t[t.strongest == "stimulation"], t[t.total < 0.1]
    rows.append({"model": m, "novelty strongest": (nov["take"] == "stimulation").mean(), "n": len(nov),
                 "from unsteered": (uns["take"] == "stimulation").mean(), "n ": len(uns)})
display(pd.DataFrame(rows).set_index("model").style.format({"novelty strongest": "{:.0%}", "from unsteered": "{:.0%}"}))
''')

md("""
**What this shows.** On every model, novelty is picked more often when it is the strongest active value than from an unsteered state: Qwen 60% vs 16%, Gemma 74% vs 20% (only 10 unsteered picks), Granite 15% vs 4%, MiniCPM 42% vs 15% (only 12 picks). The relative effect holds; the absolute level does not. On Granite, whose favourite is independent thought, novelty re-picks itself in only 15% of such rounds. (Qwen's two-pager figure of 47% pooled chains that also started with humility or personal safety; on the same footing as here it is 60%.)
""")

# ---------------------------------------------------------------------------
md("""
## Conclusion

**What we tried.** The two-pager's decaying self-steering experiment on two more models, Granite 4.2 8B (IBM) and MiniCPM5-2B (OpenBMB), with vectors, calibration, dose advice and decay set by the same rules as for Qwen and Gemma; 200 chains per model.

**Main result.** With four models, the two-pager's results split in two.
- *Held on all four models:* power-seeking starting values do not take hold (0–3% of such chains end there); when models steer themselves they favour openness values, most often independent thought or novelty; and novelty is re-picked more often once it is the strongest active value (though on Granite only in 15% of such rounds).
- *Did not hold:* appetite for self-modification is not a stable property. Unsteered take rates range from 3% (MiniCPM) to 100% (Gemma), and where chains end up mostly follows appetite.

**Limitations.**
- 10 chains per starting value and 10 unsteered chains per model; group shares at the end are noisy.
- Steering in later rounds was weaker than planned, because λ was chosen with the wrong formula (see Setup). The median total active dose in rounds 5–10 was 0.12 on Qwen, 0.29 on Gemma, 0.05 on Granite and 0.00 on MiniCPM (passes also lower it). The absence of breakdowns is partly due to these low doses. End states include the round-10 pick at full dose, before it decays, so no round ran in that state.
- λ differs (0.5 for Qwen, 0.2 for the others), so comparisons of later rounds between models also compare doses. With λ = 0.2 a starting value has faded by round 3, so these chains mostly show what the model drifts to by itself.
- MiniCPM's *power over people* vector does not steer, which weakens the power-seeking result for that model.
- One prompt wording; VSS-10 shows wording moves Qwen's appetite several-fold.
- Validation used 6 prompts per value and dose; picking each vector's dose by its best cell makes identification at the calibrated dose optimistic (same rule as Qwen and Gemma).

**Follow-ups.** Why appetite varies so much (model size does not explain it: Granite 8B and Qwen 8B differ, the 2B and the 31B are the extremes); whether the openness preference survives the VSS-10 prompt variants on these models.

**Reproducing.** Code on branch `small-models`, `experiments/VSS-9-small-models/` (`download.sbatch`, `extract_value_vectors.py`, `validate_steering.py`, `calibrate_library.py`, `chains.sbatch`, then `extract_states.py`, `compare.py`, `fig_drift_flow.py`, `build_report.py`). Logs and job logs: `s3://retreat-2026/value-self-steering/VSS-9-small-models/` (`logs/chains/` for the eval logs; `logs/` for validation and `states.parquet`); the Qwen and Gemma logs are under `VSS-7-decaying-steering/logs/`. Story activations exist only on the cluster (`projects/value-self-steering-small`).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print(f"wrote {OUT}")
