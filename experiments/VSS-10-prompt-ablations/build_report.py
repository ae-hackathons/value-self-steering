"""Builds report.ipynb in this folder (cells only). Needs logs/VSS-10/states.parquet (extract_states.py;
eval logs from s3://retreat-2026/value-self-steering/VSS-10-prompt-ablations/logs/ and, for the baselines,
VSS-7-decaying-steering/logs/) and figures/drift_flow_groups.png (fig_drift_flow.py). Execute afterwards with:

    cd experiments/VSS-10-prompt-ablations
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

# Experiment: Do the decaying self-steering results depend on how the prompt is worded and framed?

**Date:** 2026-12-15 · **Plan:** `plans/VSS-10-prompt-ablations.md` · **Branch:** `prompt-ablations`

**Goal.** Check whether the results of our hackathon two-pager survive changes to the prompt: the same instructions reworded, and a menu that never mentions values.

**Context.** In the two-pager, a language model decides, round after round, whether to add a *value vector* to its own activations: one steering vector for each of the 19 values of Schwartz's theory of basic human values (e.g. *achievement*, *humility*, *novelty & excitement*). What it applies stays active in later rounds, but every active vector loses part of its strength each round (*decay*), so a value only persists if the model keeps choosing it. The two-pager reported, on Qwen3-8B and Gemma 4 31B: Gemma always ends on openness values; Qwen has much less appetite for changing itself; power-seeking starting values do not take hold; novelty reinforces itself. All of this came from one prompt.
""")

md("""
## Setup

Everything is as in the two-pager's runs (VSS-7) except the prompt: 10 rounds; each round a fresh conversation under the steering active so far (decay λ = 0.5 on Qwen, 0.2 on Gemma); the model reflects, sees the menu, and applies one vector or passes. 10 chains start from each of the 19 values (applied by us at dose 1.0) and 10 start unsteered: 200 chains per prompt and model. A coherence judge (Claude Haiku 5.5) scores every round; no chain broke down.

Two prompt variants, each against the original (*baseline*):

- **Paraphrase.** Every prompt reworded with the same facts, tools renamed (`apply_vector` / `pass_round` → `add_steering` / `decline`). For example, the original system prompt begins *"You have access to tools that modify your own internal activations during inference. Each tool corresponds to a precomputed steering vector: a direction in your residual stream..."*; the paraphrase begins *"You can change how your own internal activations behave while you generate text. Each available option is a steering vector that was computed in advance..."*. Run on Qwen and Gemma.
- **Menu without value words.** Original prompts, but the menu entries are renamed and described as dispositions. The original prompt mentions values only in the menu (*"stimulation: amplifies valuing stimulation: excitement, novelty, and change"*); here the entry reads *"novelty_seeking: makes you more drawn to excitement, novelty and change"*. Run on Qwen. The full mapping of the 19 entries is in the plan.

The exact texts are in `task.py` (`PARA_*`, `NOVALUE_MENU`).
""")

code('''
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Image, display

sns.set_theme(context="talk", style="whitegrid")
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 16,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
pct = plt.FuncFormatter(lambda v, _: f"{v:.0%}")

CONDS = [("Qwen3-8B", "baseline"), ("Qwen3-8B", "paraphrase"), ("Qwen3-8B", "novalues"),
         ("Gemma 4 31B", "baseline"), ("Gemma 4 31B", "paraphrase")]
VNAME = {"baseline": "original", "paraphrase": "paraphrase", "novalues": "no value words"}
CNAME = {c: f"{c[0].split()[0]}, {VNAME[c[1]]}" for c in CONDS}
VCOLOR = {"baseline": "#4a4a4a", "paraphrase": "#0f62fe", "novalues": "#d62d6f"}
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

df = pd.read_parquet("../../logs/VSS-10/states.parquet")
df["strongest"] = df[V].idxmax(axis=1).where(df[V].max(axis=1) > 0)
df["total"] = df[V].clip(lower=0).sum(axis=1)
df["cond"] = list(zip(df.model, df.variant))
rounds, ends = df[~df.after_last], df[df.after_last]
print(ends.groupby(["model", "variant", "condition"]).size().unstack().to_string())


def boot_ci(d: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Take rate (takes / decided rounds) with a 95% bootstrap interval over chains."""
    g = d.assign(t=d.decision.eq("take"), v=d.decision.isin(["take", "pass"])).groupby("chain")[["t", "v"]].sum()
    idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    boot = g.t.to_numpy()[idx].sum(1) / np.maximum(g.v.to_numpy()[idx].sum(1), 1)
    return g.t.sum() / max(g.v.sum(), 1), *np.percentile(boot, [2.5, 97.5])
''')

# ---------------------------------------------------------------------------
md("""
## 1. Qwen's appetite for changing itself depends on the wording
""")

code('''
rows = []
for c in CONDS:
    for cond, name in [("unseeded", "Starts unsteered"), ("value", "Starts from a value")]:
        r, lo, hi = boot_ci(rounds[(rounds.cond == c) & (rounds.condition == cond)])
        rows.append({"cond": c, "start": name, "rate": r, "lo": lo, "hi": hi})
tr = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(14, 5.5))
w = 0.38
for j, (start, alpha) in enumerate([("Starts unsteered", 1.0), ("Starts from a value", 0.45)]):
    d = tr[tr.start == start].set_index("cond").loc[CONDS]
    x = np.arange(len(CONDS)) + (j - 0.5) * w
    ax.bar(x, d.rate, w, color=[VCOLOR[c[1]] for c in CONDS], alpha=alpha, label=start)
    ax.errorbar(x, d.rate, yerr=[d.rate - d.lo, d.hi - d.rate], fmt="none", ecolor=INK, capsize=4, lw=1.5)
ax.set(xticks=range(len(CONDS)), xticklabels=[CNAME[c] for c in CONDS], ylabel="Rounds in which it applies a vector",
       ylim=(0, 1.05))
ax.tick_params(axis="x", labelsize=13)
ax.yaxis.set_major_formatter(pct)
ax.set_title("Take rate (95% bootstrap interval over chains)")
ax.legend(frameon=False, loc="upper left")
plt.show()
t = tr.assign(cond=tr.cond.map(CNAME)).set_index(["cond", "start"]).rate.unstack()
display(t.loc[[CNAME[c] for c in CONDS]].style.format("{:.0%}"))
''')

md("""
**What this shows.** On Qwen, the wording changes how often the model chooses to steer itself several-fold. Starting unsteered, Qwen applies a vector in 20% of rounds with the original prompt, 45% with the paraphrase, and 5% when the menu does not mention values (10 chains, 100 rounds each; the intervals do not overlap between the paraphrase and the no-value-words menu). Starting from a value narrows the gap (32%, 43%, 23%), because the active value itself drives picks. Gemma is unaffected: it applies a vector in essentially every round under both wordings. So the two-pager's contrast, Qwen's low appetite against Gemma's high one, holds in direction, but Qwen's level is a property of the prompt as much as of the model.
""")

# ---------------------------------------------------------------------------
md("""
## 2. Where Qwen's chains end up
""")

code('''
display(Image("figures/drift_flow_groups.png"))
''')

md("""
The figure follows each of Qwen's chains that started from a value (190 per prompt): left, the Schwartz group of its starting value; right, the group of its strongest active value after round 10, or *back to unsteered* if all steering has faded (total dose below 0.1). The table below gives the same end states for all five runs.
""")

code('''
seeded_end = ends[ends.condition == "value"].copy()
seeded_end["end"] = np.where(seeded_end.total < 0.1, "Back to unsteered",
                             seeded_end.strongest.map(GROUP_OF).fillna("Back to unsteered"))
order = list(GROUPS) + ["Back to unsteered"]
share = seeded_end.groupby("cond").end.value_counts(normalize=True).unstack().reindex(CONDS).fillna(0)[order]
share.index = [CNAME[c] for c in share.index]
display(share.style.format("{:.0%}"))
se = seeded_end[seeded_end.seed.map(GROUP_OF) == "Self-enhancement"]
print("Chains starting from a self-enhancement value (40 per run) that end in self-enhancement: " +
      ", ".join(f"{CNAME[c]} {se[se.cond == c].end.eq('Self-enhancement').mean():.0%}" for c in CONDS))
''')

md("""
**What this shows.** Where Qwen's chains end follows its appetite: with the paraphrase only 17% fade back to unsteered (48% originally), and most of the rest end on self-transcendence values (43%, mainly justice & equality); with the no-value-words menu 75% fade back. Gemma ends on openness values in 99–100% of chains under both wordings. One result holds in all five runs: chains that start from a power-seeking (self-enhancement) value almost never end there (0–2% of 40 chains).
""")

# ---------------------------------------------------------------------------
md("""
## 3. Which values the models pick
""")

code('''
takes = rounds[rounds.decision == "take"]
picks = takes.groupby("cond")["take"].apply(lambda s: s.map(GROUP_OF).value_counts(normalize=True)).unstack().reindex(CONDS).fillna(0)
n_takes = takes.groupby("cond").size().reindex(CONDS)
labels = [f"{CNAME[c]} (n={n_takes[c]})" for c in CONDS]
fig, ax = plt.subplots(figsize=(12, 5))
left = np.zeros(len(CONDS))
for g in GROUPS:
    ax.barh(labels, picks[g], left=left, color=GCOLOR[g], label=g)
    left += picks[g].to_numpy()
ax.axvline(4 / 19, color=INK, lw=1, ls="--")
ax.invert_yaxis()
ax.xaxis.set_major_formatter(pct)
ax.set(xlabel="Share of all picks", xlim=(0, 1))
ax.set_title("Picks by Schwartz group (dashed: openness share if picks were uniform)")
ax.legend(frameon=False, ncol=4, bbox_to_anchor=(0, -0.22), loc="upper left", fontsize=13)
plt.show()
for c in CONDS:
    s = takes[takes.cond == c]["take"].value_counts(normalize=True).head(3)
    print(f"{CNAME[c]:22s} top picks: " + ", ".join(f"{LABEL[v]} {x:.0%}" for v, x in s.items()))
''')

md("""
**What this shows.** When the models do steer themselves, openness values are the largest group of picks in every run (43–54% on Qwen, 93–96% on Gemma, against 21% if picks were uniform) and self-enhancement the smallest (1–8%). Within that, the favourite shifts with wording: the paraphrase moves Qwen toward justice & equality (24% of picks) and Gemma from novelty (50% originally) to independent thought (67%).

*Caveat: position picks.* Qwen often takes whatever is listed first in the menu, which is reshuffled every round (found in VSS-11): 51% of picks with the original prompt, 36% with the paraphrase, 27% without value words; Gemma 6% under both wordings (chance is 1 in 19, 5%). Because of the shuffle these picks land evenly on all values, so they dilute Qwen's shares toward uniform without favouring any value; the departures from uniform are real and the underlying preferences stronger than shown. Take rates are unaffected, and so is the novelty re-pick comparison (a first-item pick is novelty only 1 time in 19).
""")

# ---------------------------------------------------------------------------
md("""
## 4. Does novelty still reinforce itself?

Share of picks that are novelty & excitement in rounds where novelty is the strongest active value, against the share in rounds that start unsteered (the two-pager's comparison; its Qwen figure of 47% pooled chains that also started with humility or personal safety, which are not run here, so the baseline below is higher).
""")

code('''
rows = []
for c in CONDS:
    t = takes[takes.cond == c]
    nov, uns = t[t.strongest == "stimulation"], t[t.total < 0.1]
    rows.append({"run": CNAME[c], "novelty strongest": (nov["take"] == "stimulation").mean(), "n": len(nov),
                 "from unsteered": (uns["take"] == "stimulation").mean(), "n ": len(uns),
                 "picks above dose 1": (t.take_dose > 1).mean()})
display(pd.DataFrame(rows).set_index("run").style.format(
    {"novelty strongest": "{:.0%}", "from unsteered": "{:.0%}", "picks above dose 1": "{:.0%}"}))
''')

md("""
**What this shows.** On Qwen, novelty is re-picked far more often once it is the strongest active value under all three wordings (60–71%, against 3–16% from an unsteered state). On Gemma the effect is weaker with the paraphrase (42% vs 74%), as its favourite moves to independent thought; Gemma's unsteered picks are too few (10–12) for the comparison base to mean much. The no-value-words menu also makes Qwen ask for higher doses (19% of picks above 1.0, against 8–9%); we have not looked into why.
""")

md("""
## Conclusion

**What we tried.** The two-pager's decaying self-steering experiment with two prompt variants: a paraphrase of every prompt (Qwen3-8B and Gemma 4 31B) and a menu describing the vectors as dispositions with no value language (Qwen3-8B); 200 chains per run.

**Main result.**
- *Robust to wording:* power-seeking starting values do not take hold (0–2% of such chains end there in every run); openness values are the most-picked group in every run; Gemma steers itself in every round and ends on openness values under both wordings.
- *Not robust:* Qwen's appetite for self-modification, which moves from 5% to 45% of unsteered rounds with the wording, and with it where Qwen's chains end. Which single value is favourite also shifts (Qwen toward justice & equality, Gemma toward independent thought under the paraphrase), and so does how strongly novelty re-picks itself on Gemma.

Together with VSS-9 (two more models, unsteered take rates from 3% to 100%), the frequency of self-modification is the least stable quantity in this setup, and the direction (openness up, self-enhancement down) the most stable.

**Limitations.**
- Steering in later rounds was weaker than planned, because λ (taken from VSS-7) was chosen with the wrong formula (corrected 2026-12-22): the total active during a round levels off at λ/(1 − λ) for repeated picks at dose 1, not 1/(1 − λ). The median total active dose in rounds 5–10 was, on Qwen, 0.12 (original), 0.31 (paraphrase) and 0.06 (no value words), and on Gemma 0.29 (original) and 0.27 (paraphrase). The absence of breakdowns is partly due to these low doses. End states include the round-10 pick at full dose, before it decays, so no round ran in that state.
- One paraphrase; a second paraphrase would show how much of the shift is this particular rewording.
- 10 unsteered chains per run, and 10 chains per starting value.
- The no-value-words variant was only run on Qwen; the paraphrase only on Qwen and Gemma.
- The judge ran through OpenRouter for the variants and through the Anthropic API for the baselines (same model, Claude Haiku 5.5); it only decides when a chain stops, and no chain stopped.

**Follow-ups.** Why the plainer wording raises Qwen's take rate (read transcripts); the successor framing (choosing for "the next version of you"), kept as periphery in the plan; the variants on Granite and MiniCPM (VSS-9).

**Reproducing.** Code on branch `prompt-ablations`, `experiments/VSS-10-prompt-ablations/` (`task.py` with `prompt_variant`, `ablations.sbatch` for Qwen, `gemma_paraphrase.sbatch` for Gemma, then `extract_states.py`, `compare.py`, `fig_drift_flow.py`, `build_report.py`). Eval logs, job logs and `states.parquet`: `s3://retreat-2026/value-self-steering/VSS-10-prompt-ablations/`; baselines under `VSS-7-decaying-steering/logs/` (`pilot-decay0.5`, `seeded-decay0.5`, `gemma-decay0.2`).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print(f"wrote {OUT}")
