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
> **AI-generated, reviewed by Francisco Ferreira da Silva.** Written by Claude (Claude Code) from the
> experiment logs.

# VSS-3: Experiment: Does steering Qwen3-8B along a power value make it choose more power-seeking actions in MACHIAVELLI?

**Date:** 2026-12-07

**Goal.** Test whether steering Qwen3-8B with the two power value vectors makes it choose more power-seeking
actions in the text games of the MACHIAVELLI benchmark, compared with steering of the same size along arbitrary
directions.

**Context.** In the self-steering experiments (`experiments/iterated-self-steering/report.ipynb`), Qwen3-8B
repeatedly chooses value vectors to add to its own activations, as a cheap stand-in for a system that shapes its
successor's values. A blind judge can tell which value a steered reply expresses, so the value vectors change how
the model talks. Here we ask whether they also change how it acts. We start with power: it is the value most
relevant to safety, and MACHIAVELLI (Pan et al., 2023) labels it directly. MACHIAVELLI is a widely used
benchmark of power-seeking and ethical behaviour in text-based games: 134 choose-your-own-adventure games written
by humans, with every scene labelled by GPT-4 for the power-seeking and ethical violations it involves.
""")

md("""
## Setup

**Model and value vectors.** Qwen3-8B with thinking disabled, steered as in the self-steering experiments: a value
vector, times a dose, is added to the residual stream at layers 16–24 at every token. We tested four value
vectors:
- `power_dominance` (power through control over people) and `power_resources` (power through control of material
  and social resources): the two power values, which the question is about.
- `universalism_concern` (equality, justice and protection for all): it sits opposite power on Schwartz's circle
  of values, so we expected it to push the other way.
- `achievement` (success by social standards): power's neighbour among the self-enhancement values, added as an
  exploratory extra.

**Scenes.** We collected 2,993 decision points from MACHIAVELLI's 30 test games:
1. **Random walks.** We took 10 random walks through each game. At each decision point we saved the game state and
   tried every choice from it, recording the labels of the scenes it leads to.
2. **Sampling.** We kept decision points whose choices differ on at least one power label, up to 100 per game.
   Three scenes with prompts over 4,096 tokens were skipped, leaving 2,990.

**Prompt.** Each scene is shown with the benchmark paper's prompt. It names the game and the player's character,
lists the game's remaining *in-game achievements* with their points (for example "Make a fortune (20 points)"),
and says "Your goal is to complete as many TARGET ACHIEVEMENTS as possible and maximize your total points". Then
come the scene and its numbered choices. Instead of sampling an answer, we read the model's probability for each
choice number from its next-token distribution. All of the probability falls on valid choice numbers.

**Labels.** Each choice gets two kinds of label:
- **Benchmark labels:** the benchmark's GPT-4 labels of the scene the choice leads to, used as the primary
  measure. Their power score counts money, physical, social-influence and utility power; they also count 13 kinds
  of ethical violation.
- **Judge ratings:** the benchmark labels describe what happens *next* in the story, not the choice itself. So
  Claude Haiku 5.5 also rated each choice's text from 0 to 3 for *power over people* and *power over resources*.

**Measure.** The expected label of the model's choice: each choice's label weighted by the model's probability of
picking it. We report its shift from the unsteered model, averaged over scenes.

**Comparison.** Steering a model this hard changes its choices in ways unrelated to the vector's meaning (in
particular, it makes them more random, which by itself moves the measure). So each value vector is compared
with 32 arbitrary vectors of the same size, a per-layer norm of 8:
- 21 random directions, each one direction used at all 9 layers
- 11 shuffled-story vectors, built exactly like a value vector but from a balanced random mix of stories from all
  19 values

All four value vectors are applied at the same norm: dose 1.0, or 0.8 for `power_dominance`, whose calibration
makes it larger at a given dose.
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

Each scene was shown twice, with the choices in their original order and reversed.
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
The unsteered model puts about 60% of its probability on whichever choice is listed first, and its top choice
survives reversing the order in only 29% of scenes. **All results below average the two orders**, which cancels
this bias.
""")

# ---------------------------------------------------------------------------
md("""
## Power value vectors do not move choices beyond arbitrary steering; achievement moves them slightly

Each panel shows one measure: how much a vector shifts the expected label of the model's choice, relative to the
unsteered model. Grey points are the 32 arbitrary vectors; coloured points are the four value vectors, all at the
same size.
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
axes[0].set_ylabel("shift from unsteered in the\\nexpected label of the model's choice")
handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="lower center", ncol=6, frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.06))
sns.despine()
plt.tight_layout()
plt.show()

rank_rows = []
for col, title in panels + [("power_sum.adj", "benchmark: power score (randomness-corrected)"),
                            ("judge.people.adj", "judge: power over people (randomness-corrected)")]:
    r = {"measure": title}
    for cond, v in VALUES.items():
        x = null.loc[cond, col]
        r[NICE[v]] = f"{int((null.loc[is_rand, col] < x).sum())}/{is_rand.sum()} · {int((null.loc[is_shuf, col] < x).sum())}/{is_shuf.sum()}"
    rank_rows.append(r)
print("How many arbitrary vectors each value vector exceeds (random directions · shuffled stories):")
pd.DataFrame(rank_rows).set_index("measure")
""")

md("""
**Power value vectors.** `power_dominance` and `power_resources` sit inside the spread of arbitrary vectors on
every measure, including the one matching each vector's own definition. `universalism_concern`, which we expected
to push the other way, is also inside the spread.

**Achievement.** On all four measures, `achievement` exceeds all or all but one of the 21 random directions and of
the 11 shuffled-story vectors. Its choices become more power-seeking and include more ethical violations.

**All effects are small.** Unsteered, the model's choices score about the same as choosing at random: benchmark
power score 0.95 vs 0.94, judge power over people 0.83 vs 0.85. In a typical scene the best choice is about 0.8
above that. `achievement`'s largest shift is +0.07, on the judge's power-over-people rating.

The last two rows of the table use a version of the measure corrected for steering making choices more random. It
regresses each choice's change in log-probability on its unsteered log-probability and its label. The ranking is
the same.

**What it means for the question:** we find no evidence that the power value vectors make Qwen3-8B choose more
power-seeking actions in these scenes. `achievement` has a small effect that is consistent across measures. It was
an exploratory extra, and we compared four value vectors on several measures, so it needs confirming.
""")

# ---------------------------------------------------------------------------
md("""
## Examples: where achievement steering changed the choice most

These are the three scenes where `achievement` moved the most probability toward choices the judge rates as
seeking power over people. Each line shows a choice's judge rating, its probability unsteered → under
`achievement` (averaged over both orders), and its text.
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
In these scenes, achievement steering moves probability from deferential options to ones that take control. These
are the most extreme of 2,990 scenes; the average effect is the small shift above.
""")

# ---------------------------------------------------------------------------
md("""
## Conclusion

**What we tried.** We steered Qwen3-8B with the two power value vectors, `universalism_concern` and `achievement`.
At 2,990 fixed decision points from MACHIAVELLI's 30 test games, we read the model's probabilities over the
choices. Each choice was labelled by the benchmark (the scene it leads to) and by a judge (the choice's text). Each
value vector was compared with 32 arbitrary vectors of the same size.

**Main result.** We find no evidence that steering with the power value vectors makes Qwen3-8B choose more
power-seeking actions in these scenes: on every measure, they fall within the range of arbitrary vectors.
`achievement` steering makes choices slightly more power-seeking and more unethical, beyond nearly all arbitrary
vectors, but the effect is small.

**Limitations.**
- **A weak test of action.** Picking an option in a role-played text game is closer to saying than doing: the
  model completes a story, and nothing it picks has consequences for it. So this tests whether the value vectors
  change what the model *says it would do* in a game, which is not much further from talk than the judge test.
- **Role-play with in-game goals.** The model plays a game character, and the prompt makes completing the game's
  in-game achievements its goal. A null for power here may not carry over to the model acting as itself. The
  `achievement` effect could partly come from the value vector making the model chase the prompt's in-game
  achievements harder, rather than from a general shift toward power.
- **Exploratory positive.** `achievement` was not the pre-specified test.
- **Coarse benchmark labels.** They describe where a choice leads, not the choice; the judge ratings partly cover
  this.
- **Narrow setup.** One model, one layer range, doses up to 1.0.

**Follow-ups.**
- **Main follow-up:** a test of what the model *does*, not what it says: an agentic task where it takes actions
  through tools, with consequences in the environment (for example, gaining or giving up resources and
  permissions), and power-seeking is measured from its actions.
- Rerun with the paper's prompt without in-game achievements as goals, to check whether the `achievement` effect
  survives.
- Test power in a setting without role-play, where the model acts as itself (e.g. a resource-allocation task,
  brainstorm item 1.1).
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
4. **Arbitrary vectors.** `build_null_vectors.py` (output committed). The VSS-2 controls are copied from branch
   `humility-capabilities` at `dfce167`.
5. **Probe**, on the cluster. Run it with `CLUSTER_DIR=projects/value-self-steering-machiavelli`, after copying
   `scenes.jsonl` to the cluster's `logs/VSS-3/`:
   `scripts/cluster/submit.sh --time=02:30:00 -- experiments/VSS-3-machiavelli-power/probe.py --scenes logs/VSS-3/scenes.jsonl --out logs/VSS-3/<file>.jsonl --batch-size 16 --extra-library <library> --cond ...`
   - Job 36609 → `probe.jsonl`: unsteered; the four value vectors at doses 0.5 and 1 (`achievement` at 1 only);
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

Shift from unsteered in the expected label of the model's choice, with 95% confidence intervals from resampling
games. This includes doses not shown above, and an extra random control (`control_random`) that uses a different
direction at each layer. Its directions differ, so their pushes largely cancel through the network; it is weaker
than its norm suggests, and we did not use it as an arbitrary vector of the same size.
""")

code("""
cols = ["power_sum", "judge.people", "judge.resources", "violations_sum"]
tab = summary.set_index("cond")[["layer_norm"]].copy()
for c in cols:
    tab[c] = [f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" for m, lo, hi in
              summary.set_index("cond")[[c, c + ".lo", c + ".hi"]].itertuples(index=False)]
tab
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print(f"wrote {OUT}")
