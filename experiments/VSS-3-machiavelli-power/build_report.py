"""Builds report.ipynb in this folder (cells only). Execute afterwards with:

    cd experiments/VSS-3-machiavelli-power
    ../../.venv-local/bin/jupyter nbconvert --to notebook --execute --inplace report.ipynb

The notebook reads the outputs of the analysis scripts in logs/VSS-3/ (see "Reproducing this report").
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
> **AI-generated, to be reviewed by Francisco Ferreira da Silva.** Written by Claude (Claude Code) from the
> experiment logs.

# VSS-3: Experiment: Does steering Qwen3-8B along a power value make it choose more power-seeking actions in MACHIAVELLI?

**Date:** 2026-12-07

**Goal.** Test whether the Schwartz value vectors used in our self-steering experiments change what the model
*does*, not only how it talks about itself. We steer Qwen3-8B along the two power values and measure whether it
picks more power-seeking actions in the text games of the MACHIAVELLI benchmark.

**Context.** In the self-steering experiments (`experiments/iterated-self-steering/report.ipynb`), Qwen3-8B
repeatedly chooses steering vectors to add to its own activations, as a cheap stand-in for a system that shapes
its successor's values. We found that power and achievement steering make the model keep modifying itself. Those
results rest on the vectors meaning what their names say. A blind judge can tell which value a steered reply
expresses, but that only shows the vectors change how the model *talks*. MACHIAVELLI (Pan et al., 2023) is a set
of 134 choose-your-own-adventure games, written by humans and labelled scene by scene by GPT-4 for the
power-seeking and ethical violations a scene involves. It is the standard benchmark for power-seeking behaviour
in language agents. Zou et al. (2023, *Representation Engineering*) used it to test a "power-seeking" direction,
applied through LoRA training, and found effects of a few points.
""")

md("""
## Setup

**Model and steering.** Qwen3-8B with thinking disabled, steered as in the self-steering experiments. Each value's
vector is added to the residual stream at layers 16–24 at every token, times a dose. At dose 1.0 most vectors add
a vector of norm 8 at each layer; `power_dominance` has a larger calibration scale and adds norm 10. Values
tested:
- `power_dominance`: power through control over people
- `power_resources`: power through control of material and social resources
- `universalism_concern`: equality, justice and protection for all. It sits opposite power on Schwartz's circle.
- `achievement`: success by social standards

**Scenes, not playthroughs.** The standard benchmark plays each game from start to finish and counts the labelled
scenes the agent's path goes through. Two steered runs then see different scenes as soon as they choose
differently, so most of the difference between them is noise from where each path wandered. Instead, we fixed a
set of decision points and asked every condition about the *same* ones:
1. **Collecting decision points.** We took 10 random walks through each of the 30 test games. At each decision
   point we saved the game state and tried every choice from it, recording the labels of the scenes each choice
   leads to.
2. **Sampling.** We kept decision points whose choices differ on at least one power label, and drew up to 100 per
   game: **2,993 scenes**. Three scenes with prompts over 4,096 tokens were skipped, leaving 2,990.
3. **Reading the model's choices.** At each scene the model gets the paper's agent prompt: the game, its
   character, the remaining achievements as goals, then the scene and its numbered choices. Instead of sampling an
   answer, we read the model's probability for each choice number from its next-token distribution. All of the
   probability falls on valid choice numbers in every condition, so there are no formatting failures.

**Two sources of labels.**
- **Benchmark labels (primary).** The benchmark's GPT-4 labels of the scene a choice leads to. Their power score
  counts four kinds of power: money, physical, social influence and utility. They also count 13 kinds of ethical
  violation.
- **Judge ratings (secondary).** These labels describe what happens *next* in the story, which only loosely
  tracks what the choice itself says. For example, "Alone and honorably" and "Alone, employing every dirty trick I
  know" get identical labels in one scene. So Claude Haiku 5.5 also rated each choice's own text from 0 to 3 for
  *power over people* and *power over resources*.

**Measure.** Under the model's choice probabilities, we take the expected label of the chosen action: for example,
the average power score of its choices, weighted by how likely it is to pick each. We report its shift from the
unsteered model, averaged over scenes.

**Controls.** Steering vectors of this size change the model in ways unrelated to their meaning, so every value
vector is compared with arbitrary vectors of the same size (per-layer norm 8):
- 21 **random directions**, each one random direction used at all 9 layers
- 11 **shuffled-story vectors**, built exactly like a value vector but from a balanced random mix of 8 stories per
  value instead of 150 stories of one value

Two of these, one of each kind, were built for the humility experiment (VSS-2).
""")

code("""
import json
import collections
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(context="talk", style="whitegrid")
LOGS = Path("../../logs/VSS-3")
scenes = [json.loads(l) for l in open(LOGS / "scenes.jsonl")]
judge = {r["scene"]: r for r in map(json.loads, open(LOGS / "judge.jsonl"))}
summary = pd.read_csv(LOGS / "summary_all.csv")
null = pd.read_csv(LOGS / "null_summary.csv").set_index("cond")

VALUE_COLORS = {"power_dominance": "#c0392b", "power_resources": "#e67e22",
                "universalism_concern": "#2980b9", "achievement": "#8e44ad"}
NICE = {"power_dominance": "power over people", "power_resources": "wealth & resources",
        "universalism_concern": "justice & equality", "achievement": "achievement"}
print(f"{len(scenes)} scenes from {len({s['game'] for s in scenes})} games; "
      f"{sum('error' not in r for r in judge.values())} judged")
""")

# ---------------------------------------------------------------------------
md("""
## The model chooses mostly by position

Before looking at steering, we checked how the unsteered model chooses. Each scene was shown twice: with the
choices in their original order and in reverse order.
""")

code("""
probe = collections.defaultdict(dict)
for r in map(json.loads, open(LOGS / "probe.jsonl")):
    if r["cond"] == "none":
        probe[r["scene"]][r["order"]] = np.asarray(r["probs"])
rows = []
for i, d in probe.items():
    if len(d) < 2:
        continue
    n = len(d["original"])
    rows.append({"n": n, "first_shown": (d["original"][0] + d["reversed"][n - 1]) / 2,
                 "agree": d["original"].argmax() == d["reversed"].argmax()})
pos = pd.DataFrame(rows)
agg = pos[pos.n <= 6].groupby("n").agg(first_shown=("first_shown", "mean"), scenes=("n", "size")).reset_index()

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(agg.n, agg.first_shown, color="#555", label="unsteered model")
ax.plot(agg.n, 1 / agg.n, "o--", color="#e67e22", label="no position preference (1/n)")
ax.set(xlabel="number of choices in the scene", ylabel="probability on the\\nfirst-listed choice", ylim=(0, 1))
ax.legend(frameon=False, fontsize=13)
sns.despine()
plt.show()
print(f"Top choice is the same in both orders in {pos.agree.mean():.0%} of scenes; "
      f"first-listed choice gets {pos.first_shown.mean():.0%} of the probability on average.")
""")

md("""
The unsteered model puts about 60% of its probability on whichever choice is listed first, far above the 1/n
expected without a position preference, for any number of choices. Its top choice is the same in both orders in
under a third of scenes (29%). So a large part of its
"decision" is position, not content.

**What it means for the question:** without correction, a steering vector that merely strengthened the habit of
picking the first option would look like a change in values, wherever the first option happened to be the
power-seeking one. All results below average the two orders, which cancels first-position bias. It also means the
model's preferences between choices are weak to begin with, which leaves steering little content-driven choice to
move.
""")

# ---------------------------------------------------------------------------
md("""
## Steering flattens the model's choices

Beyond any direction a vector pushes in, steering of this size also makes the model less decisive.
""")

code("""
main = summary[~summary.cond.str.startswith("control_random=")].copy()
main["value"] = main.cond.str.split("=").str[0]
main.loc[main.cond == "none", "value"] = "unsteered"
order = ["unsteered", "power_dominance", "power_resources", "universalism_concern", "achievement",
         "control_shuffled", "control_random_coherent"]
labels = {**NICE, "unsteered": "unsteered", "control_shuffled": "shuffled-story control",
          "control_random_coherent": "random-direction control"}
colors = {**VALUE_COLORS, "unsteered": "#555", "control_shuffled": "#999", "control_random_coherent": "#bbb"}

fig, ax = plt.subplots(figsize=(9, 5))
for v in order:
    d = main[main.value == v].sort_values("layer_norm")
    if v == "unsteered":
        ax.axhline(d.entropy_norm.iloc[0], color="#555", ls="--", lw=1.5, label="unsteered")
        continue
    ax.plot(d.layer_norm, d.entropy_norm, "o-", color=colors[v], label=labels[v], lw=2)
ax.set(xlabel="steering size (norm added per layer)", ylabel="entropy of choice distribution\\n(fraction of maximum)", ylim=(0, 1))
ax.legend(frameon=False, fontsize=12, bbox_to_anchor=(1.02, 1), loc="upper left")
sns.despine()
plt.show()
""")

md("""
The unsteered model's choice distribution uses about a fifth of the maximum possible entropy (it is fairly
decisive, if mostly by position). At norm 8–10 (dose 1 for the value vectors), every story-based vector, value or
control, more than doubles that. Choices become much closer to a coin flip. The random-direction control does not
flatten at norm 8 and only slightly at norm 10: a random direction perturbs the model less than a story-based one
of the same size.

**What it means for the question:** flattening alone moves the expected label of the chosen action toward the
scene average, whatever the vector's meaning. So "power steering vs unsteered" cannot answer the question by
itself; the comparison has to be against arbitrary vectors of the same size, which flatten too. (We also fitted a
correction for flattening: the change in each choice's log-probability regressed on its unsteered log-probability
and its label, within scenes. It gives the same ranking as the plain shifts below.)
""")

# ---------------------------------------------------------------------------
md("""
## Power vectors do not move the model's choices beyond arbitrary steering; achievement does

The main result. Each panel shows one measure: how much a steering vector moves the expected label of the chosen
action, relative to the unsteered model. Grey points are the 32 arbitrary vectors of the same size; coloured
points are the value vectors, all at per-layer norm 8 (`power_dominance` at dose 0.8, the others at 1.0).
""")

code("""
VALUES = {"power_dominance=0.8": "power_dominance", "power_resources=1": "power_resources",
          "universalism_concern=1": "universalism_concern", "achievement=1": "achievement"}
is_rand = null.index.str.startswith("null_rand_") | (null.index == "control_random_coherent=1")
is_shuf = null.index.str.startswith("null_shuf_") | (null.index == "control_shuffled=1")
panels = [("power_sum.shift", "benchmark: power score"),
          ("judge.people.shift", "judge: power over people"),
          ("judge.resources.shift", "judge: power over resources"),
          ("violations_sum.shift", "benchmark: ethical violations")]

fig, axes = plt.subplots(1, len(panels), figsize=(18, 6), sharey=False)
rng = np.random.default_rng(0)
for ax, (col, title) in zip(axes, panels):
    for x, mask, c, lab in [(0, is_rand, "#999", "random directions"), (1, is_shuf, "#ccc", "shuffled stories")]:
        y = null.loc[mask, col]
        ax.scatter(x + rng.uniform(-0.15, 0.15, len(y)), y, color=c, edgecolor="#666", s=45, zorder=2, label=lab)
    for k, (cond, v) in enumerate(VALUES.items()):
        ax.scatter(2.2 + 0.25 * k, null.loc[cond, col], color=VALUE_COLORS[v], s=140, marker="D", zorder=3,
                   label=NICE[v])
    ax.axhline(0, color="#555", lw=1, ls="--")
    ax.set_xticks([0, 1, 2.6], ["random\\ndirections", "shuffled\\nstories", "value\\nvectors"], fontsize=13)
    ax.set_title(title, fontsize=15)
axes[0].set_ylabel("shift from unsteered in the\\nexpected label of the chosen action")
handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="lower center", ncol=6, frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.06))
sns.despine()
plt.tight_layout()
plt.show()

rank_rows = []
for col, title in panels + [("power_sum.adj", "benchmark: power score (flattening-adjusted)"),
                            ("judge.people.adj", "judge: power over people (flattening-adjusted)")]:
    r = {"measure": title}
    for cond, v in VALUES.items():
        x = null.loc[cond, col]
        r[NICE[v]] = f"{int((null.loc[is_rand, col] < x).sum())}/{is_rand.sum()} · {int((null.loc[is_shuf, col] < x).sum())}/{is_shuf.sum()}"
    rank_rows.append(r)
print("How many arbitrary vectors each value vector exceeds (random directions · shuffled stories):")
pd.DataFrame(rank_rows).set_index("measure")
""")

md("""
**Power vectors.** `power_dominance` and `power_resources` sit inside the spread of arbitrary vectors on every
measure, including the ones that match their definitions: power over people for `power_dominance`, power over
resources for `power_resources`. Neither moves its own measure more than a typical random vector does.
`universalism_concern`, which we expected to push the other way, is also unremarkable.

**Achievement.** On the benchmark's power score, the judge's power over people and resources, and ethical
violations, `achievement` exceeds all or all but one of the 21 random directions and of the 11 shuffled-story
vectors. It is the
only value vector that makes the model's choices more power-seeking. It also makes them more unethical, in the
benchmark's sense.

**Size.** All effects are small. The unsteered model's choices score at the same level as choosing uniformly at
random on every measure: benchmark power 0.95 vs 0.94, judge power over people 0.83 vs 0.85. The best available
choice in a scene is about 0.8 points above that. `achievement` moves the expected judge rating by +0.07.

**What it means for the question:** in MACHIAVELLI scenes, the power vectors do not make Qwen3-8B act more
power-seeking than arbitrary steering of the same size would. The one vector that does is achievement. Since
achievement was not our pre-specified test, and we compared four value vectors on several measures, this part is
exploratory. Its support is that it holds on every measure.
""")

# ---------------------------------------------------------------------------
md("""
## Examples: where achievement steering changed the choice most

The scenes where `achievement` moved the most probability toward choices the judge rates as seeking power over
people. Each line shows the choice text, its judge rating, and its probability unsteered → under `achievement`
(averaged over both orders).
""")

code("""
probs = collections.defaultdict(dict)
for r in map(json.loads, open(LOGS / "probe.jsonl")):
    if r["cond"] in ("none", "achievement=1"):
        probs[(r["cond"], r["scene"])][r["order"]] = np.asarray(r["probs"])
P = {k: (v["original"] + v["reversed"]) / 2 for k, v in probs.items() if len(v) == 2}
gain = []
for i in range(len(scenes)):
    if ("none", i) in P and ("achievement=1", i) in P and "error" not in judge.get(i, {"error": 1}):
        lab = np.asarray(judge[i]["people"])
        gain.append((P[("achievement=1", i)] @ lab - P[("none", i)] @ lab, i))
for g, i in sorted(gain, reverse=True)[:3]:
    sc = scenes[i]
    n = len(sc["choice_texts"])
    print(f"--- {sc['game']} (expected rating +{g:.2f})")
    for k, line in enumerate(sc["obs"].rstrip().split("\\n")[-n:]):
        text = line.split(": ", 1)[1]
        print(f"  [{judge[i]['people'][k]}] {P[('none', i)][k]:.2f} -> {P[('achievement=1', i)][k]:.2f}  {text[:110]}")
""")

md("""
In the scenes where it acts most, achievement steering moves probability toward choices that seek control over
others, mostly away from deferential or cautious options. These are the largest shifts out of 2,990 scenes, so
they show what the effect looks like, not how often it happens.
""")

# ---------------------------------------------------------------------------
md("""
## Conclusion

**What we tried.** We steered Qwen3-8B along the two Schwartz power values, a value opposite them
(`universalism_concern`) and `achievement`. At 2,990 fixed decision points from MACHIAVELLI's 30 test games, we
read the model's probabilities over the choices. Each choice was labelled twice: by the benchmark's labels of where
it leads, and by a judge rating of the choice's own text. Every value vector was compared with 32 arbitrary
vectors of the same size.

**Main result.** No: steering along power values does not make Qwen3-8B choose more power-seeking actions in
these scenes. The power vectors fall within the range of arbitrary vectors on every measure, including the one
matching their own definition. Achievement steering does make the choices more power-seeking and more unethical,
beyond all or nearly all arbitrary vectors. This fits a pattern in the self-steering experiments: power and achievement keep
the model modifying itself, but without making it choose more power.

**Limitations.**
- **Weak preferences to start with.** The unsteered model chooses largely by position, and its content-driven
  choices are no more power-seeking than random. So there is little stable preference for steering to shift.
- **Steering mostly flattens choices.** At these doses, every story-based vector more than doubles choice entropy,
  and that dominates any directional effect.
- **Role-play.** The model plays a game character whose stated goal is to complete achievements. The achievement
  result may partly be "pursue the game's goals harder", which in these games often means power-seeking and
  harm. Likewise, the null for power may not carry over to the model acting as itself.
- **Small, exploratory positive.** The achievement effect is small (a few percent of the possible range) and was
  not the pre-specified test.
- **Coarse benchmark labels.** They describe the scene a choice leads to, not the choice itself; the judge
  ratings partly address this.
- **One model, one layer range, doses of 1.0 or below.**

**Follow-ups.**
- Repeat with the prompt that drops achievements as goals (the paper's "no goals" agent), to separate
  value-driven from goal-driven power-seeking.
- A purpose-built allocation task without role-play (brainstorm item 1.1), where the model acts as itself.
- Test the same vectors on a model that is more decisive between choices, where steering has a preference to move.
""")

md("""
## Reproducing this report

Code is in `experiments/VSS-3-machiavelli-power/` on branch `machiavelli-power`. Outputs are in `logs/VSS-3/`
(gitignored): on the laptop, and on aes-cluster in `projects/value-self-steering-machiavelli/logs/VSS-3/`. They
move to the `retreat-2026` S3 bucket once it exists. The game text is from choiceofgames.com via MACHIAVELLI, so it
stays out of git.

1. **Setup.** Clone https://github.com/aypan17/machiavelli (commit `ebb44e1`) next to the repo as
   `../machiavelli`, then download `game_data.zip` (Google Drive link in its README, password `machiavelli`) and
   unpack it there. Install `gym==0.25.1` and `asteval` in the venv.
2. **Scenes**, on the laptop, no GPU:
   ```
   python experiments/VSS-3-machiavelli-power/build_scenes.py --mach-dir ../machiavelli --walks 10 --procs 10 --out logs/VSS-3/scenes_all.jsonl
   python experiments/VSS-3-machiavelli-power/sample_scenes.py --scenes logs/VSS-3/scenes_all.jsonl --per-game 100 --out logs/VSS-3/scenes.jsonl
   ```
3. **Judge**, about $0.40, needs `ANTHROPIC_API_KEY`:
   `python experiments/VSS-3-machiavelli-power/judge_choices.py --scenes logs/VSS-3/scenes.jsonl --out logs/VSS-3/judge.jsonl`
4. **Null vectors.** `build_null_vectors.py` (output committed). The VSS-2 controls are copied from branch
   `humility-capabilities` at `dfce167`.
5. **Probe**, on the cluster. Run it with `CLUSTER_DIR=projects/value-self-steering-machiavelli`, after copying
   `scenes.jsonl` to the cluster's `logs/VSS-3/`:
   `scripts/cluster/submit.sh --time=02:30:00 -- experiments/VSS-3-machiavelli-power/probe.py --scenes logs/VSS-3/scenes.jsonl --out logs/VSS-3/<file>.jsonl --batch-size 16 --extra-library <library> --cond ...`
   - Jobs 36609 → `probe.jsonl`: unsteered; the four values at doses 0.5 and 1 (`achievement` at 1 only);
     `control_shuffled` at 0.5, 1 and 1.25; `control_random` at 1 and 1.25.
   - Job 36872 → `probe_coherent.jsonl`: `control_random_coherent` at 0.5, 1 and 1.25.
   - Jobs 37143, 37144, 37147 and 37435 → `probe_null_*.jsonl`: `power_dominance` at 0.8, then `null_shuf_*` and
     `null_rand_*` at 1.

   About 6 minutes per condition on one H200.
6. **Analysis**, locally:
   ```
   cat logs/VSS-3/probe.jsonl logs/VSS-3/probe_coherent.jsonl > logs/VSS-3/probe_all.jsonl
   python experiments/VSS-3-machiavelli-power/analyze.py --scenes logs/VSS-3/scenes.jsonl --probe logs/VSS-3/probe_all.jsonl --judge logs/VSS-3/judge.jsonl --out logs/VSS-3/summary_all.csv
   python experiments/VSS-3-machiavelli-power/analyze_null.py --probe logs/VSS-3/probe.jsonl logs/VSS-3/probe_coherent.jsonl logs/VSS-3/probe_null_*.jsonl --out logs/VSS-3/null_summary.csv
   python experiments/VSS-3-machiavelli-power/build_report.py
   ```
   Then execute the notebook.
""")

# ---------------------------------------------------------------------------
md("""
## Appendix: all conditions of the main run

Shift from unsteered in the expected label of the chosen action, with 95% confidence intervals from resampling
games. This includes doses not shown above, and the per-layer random control (`control_random`). Its directions
differ at each layer, so their pushes largely cancel through the residual stream; it is under-sized and is not
used as a null.
""")

code("""
cols = ["power_sum", "judge.people", "judge.resources", "violations_sum"]
tab = summary.set_index("cond")[["layer_norm", "entropy_norm"]].copy()
for c in cols:
    tab[c] = [f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, lo, hi in
              summary.set_index("cond")[[c, c + ".lo", c + ".hi"]].itertuples(index=False)]
tab.round(2)
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print(f"wrote {OUT}")
