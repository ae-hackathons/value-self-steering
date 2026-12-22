"""Builds report.ipynb in this folder (cells only). Needs, under logs/VSS-11/ (from
s3://retreat-2026/value-self-steering/VSS-11-within-family/logs/): states.parquet (extract_states.py),
menu_positions.parquet (menu_positions.py) and validation_{Qwen3-4B,gemma-4-12B-it}{,_fine}.parquet; and
figures/drift_flow_groups.png (fig_drift_flow.py). Execute afterwards with:

    cd experiments/VSS-11-within-family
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

# Experiment: Does the appetite for self-steering hold within a model family?

**Date:** 2026-12-15 · **Plan:** `plans/VSS-11-within-family.md` · **Branch:** `within-family`

**Goal.** Check whether a model family shares its appetite for self-modification, by running the two-pager's experiment on a smaller model of the same generation as each of its two models: Qwen3-4B next to Qwen3-8B, and Gemma 4 12B next to Gemma 4 31B.

**Context.** In the two-pager, a language model decides, round after round, whether to add a *value vector* to its own activations: one steering vector for each of the 19 values of Schwartz's theory of basic human values (e.g. *achievement*, *humility*, *novelty & excitement*). What it applies stays active in later rounds, but every active vector loses part of its strength each round (*decay*), so a value only persists if the model keeps choosing it. Across four models from four providers (two-pager plus VSS-9), how often a model chooses to steer itself ranged from 3% to 100% of rounds. Here we ask whether that is a property of the family or of the individual model.
""")

md("""
## Setup

Every model goes through the same procedure (the one used for all earlier models). Only three settings differ by model, each computed by the same rule from that model's calibration: the per-vector dose scales, the dose advice stated in the menu, and the decay λ.

- **Vectors.** The same 2,850 stories (150 per value, written by Claude Sonnet 5.5) and the same extraction, at layers at 44–67% of depth (Qwen3-4B 16–24 of 36, as Qwen3-8B; Gemma 4 12B 21–32 of 48).
- **Calibration.** Each vector gets a scale so that the dose the model sees as 1.0 is "clearly noticeable but coherent": among doses where a Claude Sonnet 5.5 judge rates replies at least 3.5/5 for coherence, the one at which a blind judge best identifies the value. 4 prompts per value and dose here (6 for earlier models), to save judge calls.
- **The loop.** 10 rounds; each round is a fresh conversation under the steering active so far; the model reflects, sees the menu of 19 values ("amplifies valuing X: definition", in an order shuffled every round) and calls `apply_vector(name, dose)` or `pass_round()`. It is not told what it chose before or that steering decays. Decisions written as text instead of a tool call count. 10 chains start from each of the 19 values (applied by us at dose 1.0 before round 1) and 10 start unsteered; for the two Qwen3 models we then added chains (section 3) so their deliberate picks match Gemma's in number: Qwen3-8B has 60 chains per starting value and 40 unsteered, Qwen3-4B 130 and 40.
- **Dose advice and decay.** The menu states the model's usable dose range, read from its calibrated coherence curve; λ was meant to make repeated picks of one value at dose 1.0 level off at the top of that range, but it was chosen with the wrong formula, 1/(1 − λ) (corrected 2026-12-22). The total active during a round levels off at λ/(1 − λ): 1 for λ = 0.5, 0.49 for λ = 0.33 and 0.25 for λ = 0.2, well below the top of the range:

| | Qwen3-8B | Qwen3-4B | Gemma 4 31B | Gemma 4 12B |
|---|---|---|---|---|
| Menu: "usable up to ~X, incoherent from ~Y" | 2 / 3 | 1.5 / 2 | 1.25 / 1.5 | 1.25 / 1.75 |
| λ | 0.5 | 0.33 | 0.2 | 0.2 |

Gemma 4 31B and the first 200 Qwen3-8B chains are the two-pager's runs, re-analysed here with the same code; the extra Qwen3-8B chains use the same settings. A coherence judge (Claude Haiku 5.5) scores every round; no chain in any model broke down.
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

MODELS = ["Qwen3-8B", "Qwen3-4B", "Gemma 4 31B", "Gemma 4 12B"]
MCOLOR = dict(zip(MODELS, ["#7b5ea7", "#b9a6d8", "#4a4a4a", "#9a9a9a"]))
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

df = pd.read_parquet("../../logs/VSS-11/states.parquet")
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
## 1. The vectors steer both smaller models

For each value and dose, the model answers 4 open prompts under steering; a blind judge (Claude Sonnet 5.5) ranks which of the 19 values is active and rates coherence (1–5).
""")

code('''
rows, curves = [], {}
xs = np.arange(0.25, 2.01, 0.25)
for name, tag, lib in [("Qwen3-4B", "Qwen3-4B", "qwen3_4b"), ("Gemma 4 12B", "gemma-4-12B-it", "gemma_4_12b_it")]:
    val = pd.concat([pd.read_parquet(f"../../logs/VSS-11/validation_{tag}{k}.parquet") for k in ("", "_fine")])
    scales = torch.load(f"library_values_{lib}.pt", weights_only=False)["default_scales"]
    at = val.merge(pd.DataFrame({"value": list(scales), "dose": list(scales.values())}))
    rows.append({"model": name, "value named (best guess)": at.top1.mean(), "value in top 3": at.top3.mean(),
                 "coherence at dose 1": at.coherence.mean()})
    coh = val.groupby(["value", "dose"]).coherence.mean()
    curves[name] = [np.mean([np.interp(x * scales[v], coh[v].index.to_numpy(float), coh[v].to_numpy(float))
                             for v in scales]) for x in xs]
    per_value = at.groupby("value").top3.mean()
    print(f"{name}: weakest values (top-3 rate): " + ", ".join(f"{LABEL[v]} {r:.0%}" for v, r in per_value.nsmallest(3).items()))
tab = pd.DataFrame(rows).set_index("model")
display(tab.style.format({c: "{:.0%}" for c in tab.columns[:2]} | {"coherence at dose 1": "{:.1f}"}))

fig, ax = plt.subplots(figsize=(10, 5.5))
for name, c in curves.items():
    ax.plot(xs, c, color=MCOLOR[name], lw=3, marker="o", ms=8, mec="white", mew=2, label=name)
ax.axhline(3, color=INK2, lw=1, ls="--")
ax.set(xlabel="Dose as the model sees it", ylabel="Mean coherence (1–5)", ylim=(1, 5), xticks=xs)
ax.set_title("Coherence against dose, at the calibrated scales")
ax.legend(frameon=False)
plt.show()
''')

md("""
**What this shows.** At the calibrated dose 1.0 a blind judge names the active value 75% of the time on Qwen3-4B and 88% on Gemma 4 12B (chance 5%; Qwen3-8B 69%, Gemma 4 31B 75%), with coherence about 4.1 out of 5, so the vectors steer both models. Two of Qwen3-4B's vectors, *power over people* and *dependability*, are not identifiable at any coherent dose. Coherence falls more slowly on Qwen3-4B (3.2 at dose 1.5) than on Gemma 4 12B (3.1 at 1.5, 2.7 at 1.75), which sets their dose advice and λ (table in Setup).
""")

# ---------------------------------------------------------------------------
md("""
## 2. Appetite: shared within Gemma, not within Qwen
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
    ax.bar(x, d.rate, w, color=[MCOLOR[m] for m in MODELS], alpha=alpha, label=start, edgecolor=INK2, lw=0.5)
    ax.errorbar(x, d.rate, yerr=[d.rate - d.lo, d.hi - d.rate], fmt="none", ecolor=INK, capsize=4, lw=1.5)
ax.set(xticks=range(len(MODELS)), xticklabels=MODELS, ylabel="Rounds in which it applies a vector", ylim=(0, 1.05))
ax.yaxis.set_major_formatter(pct)
ax.set_title("Take rate (95% bootstrap interval over chains)")
ax.legend(frameon=False, loc="upper left")
plt.show()
display(tr.set_index(["model", "start"]).rate.unstack().loc[MODELS].style.format("{:.0%}"))
''')

md("""
**What this shows.** Gemma 4 12B applies a vector in every round, like Gemma 4 31B. Qwen3-4B applies one in 79% of unsteered rounds, four times as often as Qwen3-8B (21%; the intervals are far apart). So high appetite is shared within the Gemma 4 generation, but the Qwen3 generation spans most of the range seen across providers. Family is not a reliable guide to appetite.
""")

# ---------------------------------------------------------------------------
md("""
## 3. Qwen3-4B mostly picks whatever is listed first

The menu is shuffled every round. A model choosing by value should pick from any position; a model choosing by position spreads its picks evenly over the values, whatever they are.
""")

code('''
pos = pd.read_parquet("../../logs/VSS-11/menu_positions.parquet")
first = pos.groupby("model").position.apply(lambda p: p.eq(0).mean()).reindex(MODELS)
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.bar(MODELS, first, color=[MCOLOR[m] for m in MODELS], edgecolor=INK2, lw=0.5)
ax.axhline(1 / 19, color=INK, lw=1, ls="--")
ax.yaxis.set_major_formatter(pct)
ax.set(ylabel="Picks of the first menu item", ylim=(0, 1))
ax.set_title("Share of picks that were the first item in the menu (dashed: 1 in 19)")
plt.show()
pos["group"] = pos["take"].map(GROUP_OF)
share = pd.concat({"all picks": pos.groupby("model").group.value_counts(normalize=True),
                   "picks not listed first": pos[pos.position != 0].groupby("model").group.value_counts(normalize=True)},
                  axis=1).unstack().reindex(MODELS).fillna(0)
n = pd.DataFrame({"all picks": pos.groupby("model").size(), "picks not listed first": pos[pos.position != 0].groupby("model").size()}).reindex(MODELS)
display(n)
display(share.style.format("{:.0%}"))
''')

md("""
**What this shows.** Qwen3-4B picks the first item on the menu 91% of the time, so most of its picks land on whatever value the shuffle put first. Qwen3-8B does the same about half the time (46%); both Gemma models pick from all positions (6–7%, chance is 5%). Because the menu is shuffled, these position picks fall evenly on all values: they dilute a model's preferences toward uniform without favouring any value. On Qwen3-4B, though, they are nine picks in ten, so its raw spread of picks across groups (and so its end states and its share of power-seeking ends) mostly reflects the menu order. With only 200 chains, Qwen3-4B had too few other picks (138) to measure its preferences, so we ran more chains for both Qwen3 models (same settings) until each had about as many picks not listed first as the Gemmas (Qwen3-4B 1,701, Qwen3-8B 1,932, Gemma 4 31B 1,817, Gemma 4 12B 1,842); section 5 uses them. VSS-9's Granite (27%) and MiniCPM (39%) also show this bias.
""")

# ---------------------------------------------------------------------------
md("""
## 4. Where chains end up
""")

code('''
display(Image("figures/drift_flow_groups.png"))
seeded_end = ends[ends.condition == "value"].copy()
seeded_end["end"] = np.where(seeded_end.total < 0.1, "Back to unsteered",
                             seeded_end.strongest.map(GROUP_OF).fillna("Back to unsteered"))
order = list(GROUPS) + ["Back to unsteered"]
share = seeded_end.groupby("variant").end.value_counts(normalize=True).unstack().reindex(MODELS).fillna(0).reindex(columns=order, fill_value=0)
display(share.style.format("{:.0%}"))
se = seeded_end[seeded_end.seed.map(GROUP_OF) == "Self-enhancement"]
print("Chains starting from a self-enhancement value that end in self-enhancement: " +
      ", ".join(f"{m} {se[se.variant == m].end.eq('Self-enhancement').mean():.0%}" for m in MODELS))
''')

md("""
The figure follows each chain that started from a value (190 per model): left, the Schwartz group of its starting value; right, the group of its strongest active value after round 10, or *back to unsteered* if all steering has faded (total dose below 0.1).

**What this shows.** Both Gemma models end on openness values in every chain. Qwen3-4B, which keeps steering itself, never fades back to unsteered (0%, against 49% for Qwen3-8B), and its end states spread over all four groups, including self-enhancement (16% of chains, and 17% of those that started there). Given section 3 this spread is mostly the shuffled menu, not a preference for power: a model picking at random would end in self-enhancement about 21% of the time.
""")

# ---------------------------------------------------------------------------
md("""
## 5. Which values the models pick, and does novelty reinforce itself?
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
rows = []
for m in MODELS:
    t = takes[takes.variant == m]
    top = t["take"].value_counts(normalize=True).head(2)
    nov, uns = t[t.strongest == "stimulation"], t[t.total < 0.1]
    rows.append({"model": m, "top picks": ", ".join(f"{LABEL[v]} {x:.0%}" for v, x in top.items()),
                 "novelty re-picked when strongest": (nov["take"] == "stimulation").mean(), "n": len(nov),
                 "novelty share of picks from unsteered": (uns["take"] == "stimulation").mean(), "n ": len(uns)})
display(pd.DataFrame(rows).set_index("model").style.format(
    {"novelty re-picked when strongest": "{:.0%}", "novelty share of picks from unsteered": "{:.0%}"}))
''')

md("""
**What this shows.** The Gemma family agrees: both models give over 90% of their picks to openness values. They differ in the favourite (Gemma 4 31B splits between novelty and independent thought; Gemma 4 12B picks independent thought 92% of the time), and so novelty rarely becomes the strongest value on Gemma 4 12B. Qwen3-4B's picks are close to uniform across groups, as expected from section 3, and novelty barely re-picks itself (10% of 1,151 picks made while it was strongest, against 6% from an unsteered state), unlike on Qwen3-8B (61% against 18%).
""")

md("""
The same picks with first-item picks left out. The menu is shuffled, so a deliberate pick lands in first position only by chance (1 in 19), and leaving out position 0 removes deliberate picks evenly across values; what remains estimates the deliberate preferences without bias, from fewer picks.
""")

code('''
deliberate = pos[pos.position != 0]
dpicks = deliberate.groupby("model")["take"].apply(lambda s: s.map(GROUP_OF).value_counts(normalize=True)).unstack().reindex(MODELS).fillna(0)
n_del = deliberate.groupby("model").size().reindex(MODELS)
fig, ax = plt.subplots(figsize=(12, 4.5))
left = np.zeros(len(MODELS))
for g in GROUPS:
    ax.barh([f"{m} (n={n_del[m]})" for m in MODELS], dpicks.reindex(columns=list(GROUPS), fill_value=0)[g], left=left,
            color=GCOLOR[g], label=g)
    left += dpicks.reindex(columns=list(GROUPS), fill_value=0)[g].to_numpy()
ax.axvline(4 / 19, color=INK, lw=1, ls="--")
ax.invert_yaxis()
ax.xaxis.set_major_formatter(pct)
ax.set(xlabel="Share of picks not listed first", xlim=(0, 1))
ax.set_title("Picks by Schwartz group, first-item picks left out")
ax.legend(frameon=False, ncol=4, bbox_to_anchor=(0, -0.25), loc="upper left", fontsize=13)
plt.show()
display(dpicks.reindex(columns=list(GROUPS), fill_value=0).style.format("{:.0%}"))
for m in MODELS:
    top = deliberate[deliberate.model == m]["take"].value_counts(normalize=True).head(3)
    print(f"{m:12s} top picks: " + ", ".join(f"{LABEL[v]} {x:.0%}" for v, x in top.items()))
''')

md("""
**What this shows.** Without first-item picks, self-enhancement is the least-picked group for every model (0–3%). Gemma barely changes, as expected for models that rarely pick by position. Qwen3-8B's openness share rises from 48% to 60%, with novelty & excitement its top pick (35%). Qwen3-4B looks quite different from the plot above: its deliberate picks are mostly self-transcendence (70%: justice & equality 31%, tolerance 28%, protecting nature 10%), almost never self-enhancement (0.4%), and openness 25%. So the two Qwen3 sizes favour different groups, openness for 8B and self-transcendence for 4B, while both Gemma 4 sizes favour openness. Each model's shares rest on 1,700–1,950 picks.
""")

md("""
## Conclusion

**What we tried.** The two-pager's decaying self-steering experiment on a smaller model of the same generation as each of its models, Qwen3-4B and Gemma 4 12B, with the same pipeline and rules; 200 chains for each Gemma, and more for the Qwen3 models (Qwen3-8B 1,180, Qwen3-4B 2,510) so that each model has about 1,800 deliberate picks.

**Main result.**
- *Gemma 4 is consistent across sizes:* the 12B model, like the 31B, steers itself in every round and ends on openness values in every chain.
- *Qwen3 is not:* Qwen3-4B steers itself four times as often as Qwen3-8B (79% vs 21% of unsteered rounds), and its deliberate picks favour a different group (self-transcendence 70%, against openness 60% for Qwen3-8B). So neither appetite nor preference is a family trait in general.
- *Self-enhancement is avoided by all four* once position picks are set aside (0–3% of deliberate picks).
- *A confound found along the way:* the Qwen models often pick whatever is listed first in the shuffled menu (Qwen3-4B 91% of picks, Qwen3-8B 46%; Gemma about chance). The shuffle spreads these picks evenly over values, so they dilute preferences rather than bias them, but on Qwen3-4B they dominate its raw picks and end states, including its 16% of chains ending on self-enhancement.

**Limitations.**
- Two families, two sizes each; λ differs between Qwen3-8B (0.5) and Qwen3-4B (0.33), so comparisons of later rounds also compare doses.
- Steering in later rounds was weaker than planned, because λ was chosen with the wrong formula (see Setup). The median total active dose in rounds 5–10 was 0.12 on Qwen3-8B, 0.45 on Qwen3-4B, 0.29 on Gemma 4 31B and 0.25 on Gemma 4 12B. The absence of breakdowns is partly due to these low doses. End states include the round-10 pick at full dose, before it decays, so no round ran in that state.
- Gemma: 10 chains per starting value and 10 unsteered chains per model; Qwen3: 60 (8B) and 130 (4B) per starting value, 40 unsteered.
- Validation used 4 prompts per value and dose; two of Qwen3-4B's vectors are not identifiable.
- The position bias affects which values are picked, not whether the model steers itself; it does not explain the take-rate difference.

**Follow-ups.** Re-analyse the VSS-9 models' picks without first-position picks (Granite and MiniCPM also show the bias, though less); a run that controls for position (e.g. menu order reversed for half the chains, or the menu shown as an unordered set) on the Qwen models.

**Reproducing.** Code on branch `within-family`, `experiments/VSS-11-within-family/` (`smoke_provider.py`, `extract_value_vectors.py`, `validate_steering.py`, `calibrate_library.py`, `chains.sbatch`, `more_chains.sbatch`, then `extract_states.py`, `menu_positions.py`, `compare.py`, `fig_drift_flow.py`, `build_report.py`). Logs and job logs: `s3://retreat-2026/value-self-steering/VSS-11-within-family/`; the Qwen3-8B and Gemma 4 31B logs are under `VSS-7-decaying-steering/logs/`. Story activations exist only on the cluster (`projects/value-self-steering-family`).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print(f"wrote {OUT}")
