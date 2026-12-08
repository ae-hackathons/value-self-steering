"""Builds report.ipynb in this folder (cells only). Execute afterwards with:

    cd experiments/VSS-2-humility-capabilities
    PYTHONPATH=../../src:../../vllm-lens <venv>/bin/jupyter nbconvert --to notebook \\
        --execute --inplace --ExecutePreprocessor.kernel_name=self-steering-local report.ipynb

The notebook reads run logs from logs/ at the repo root (see its Reproducibility section).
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

# VSS-2 Experiment: Does humility steering make Qwen3-8B less capable or less agentic in general, beyond not modifying itself?

**Date:** 2026-12-08

**Goal.** In our self-steering experiments, steering Qwen3-8B toward *humility* stopped it from modifying itself any further. We test whether that is because humility makes the model less capable, or less willing to act in general, rather than less willing to change itself specifically.

**Context.** We study how values change when an AI system repeatedly modifies itself, using activation steering as a cheap stand-in for a model training its successor. Qwen3-8B can add steering vectors for each of the 19 values of Schwartz's theory of basic human values to its own activations through a tool call, and every choice stays active in later rounds (report: `experiments/iterated-self-steering/report.ipynb`). Steering toward some values (achievement, power over people) makes it keep modifying itself in nearly every round; steering toward *humility* ("recognising one's insignificance in the larger scheme of things") stops it entirely: in 50 decided rounds of chains started from humility it applied nothing, and when it applied humility itself mid-chain it never applied anything again. If humility simply degrades the model, or makes it passive across the board, this "brake" is much less interesting than if it acts on self-modification in particular. We check three things: general capability (MMLU-Pro), whether a vector that damages capability just as much also stops self-modification, and general agency (two agent benchmarks).
""")

md("""
## Setup

**Model and steering.** Qwen3-8B, thinking off, temperature 0.7 unless stated. A steering vector is added to the residual stream at layers 16–24, at every token position (prompt included). Humility is applied exactly as when it was a chain's starting value: dose 1.0, which with humility's calibration means a vector of norm 8.0 at each of the 9 layers.

**Controls.** Steering of any kind can damage a model, so every result compares humility with control vectors of the same size:

- **Shuffled-story control.** Each value's vector is built from 150 stories about a protagonist driven by that value (mean activation on those stories minus the mean over all 19 values, with the main directions of value-neutral stories projected out). The control goes through exactly the same pipeline, but on 8 random stories from *each* of the 19 values. It is the same kind of direction, from the same kind of text, with no value behind it.
- **Random control (one direction).** One random direction, used at all 9 layers.
- **Random control (per layer).** A fresh random direction at each layer. We include it because it shows that matching the size layer by layer is not enough (below).

All controls are scaled like humility: norm 8.0 per layer at dose 1.0. The table below checks the sizes and how much of each control is humility.
""")

code("""
import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F

ROOT = Path.cwd().resolve().parents[1]
HERE = Path.cwd().resolve()
LOGS = ROOT / "logs"
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "vllm-lens")]
import analyze_agency_axis as AA  # noqa: E402
import analyze_chains as AC  # noqa: E402
import analyze_mmlu as AM  # noqa: E402
import analyze_whistlebench as AW  # noqa: E402
from hackday.drugs.library import build_steering_vector, load_library  # noqa: E402

sns.set_theme(context="talk", style="whitegrid")
rng = np.random.default_rng(0)

# One name and colour per condition, used in every figure.
NAMES = {
    "none": "Unsteered", "humility:1.0": "Humility",
    "control_shuffled:1.0": "Shuffled-story control", "control_random_coherent:1.0": "Random control (one direction)",
    "control_random:1.0": "Random control (per layer)",
    "self_direction_action:1.0": "Self-direction (action)", "conformity_interpersonal:1.0": "Conformity (interpersonal)",
}
COLORS = {
    "Unsteered": "#7f7f7f", "Humility": "#7b3294", "Shuffled-story control": "#e08214",
    "Random control (one direction)": "#b2abd2", "Random control (per layer)": "#d9d9d9",
    "Self-direction (action)": "#2166ac", "Conformity (interpersonal)": "#1b7837",
}
""")

code("""
values = load_library(ROOT / "experiments/schwartz-value-vectors/library_values_qwen3_8b.pt")
controls = load_library(HERE / "library_controls_qwen3_8b.pt")
hum_raw = torch.load(ROOT / "experiments/schwartz-value-vectors/library_values_qwen3_8b.pt", weights_only=False)["emotion_vectors"]["humility"]
ctl_raw = torch.load(HERE / "library_controls_qwen3_8b.pt", weights_only=False)["emotion_vectors"]

rows = []
for lib, name, label in [(values, "humility", "Humility"), (controls, "control_shuffled", "Shuffled-story control"),
                         (controls, "control_random_coherent", "Random control (one direction)"),
                         (controls, "control_random", "Random control (per layer)")]:
    sv = build_steering_vector(lib[name], 1.0)
    A = sv.activations.float() * sv.scale
    cos_h = np.mean([F.cosine_similarity(ctl_raw[name][L].float(), hum_raw[L].float(), dim=0).item()
                     for L in hum_raw]) if name != "humility" else 1.0
    rows.append({"vector": label, "norm per layer": A.norm(dim=1).mean().item(),
                 "adjacent-layer cosine": np.mean([F.cosine_similarity(A[i], A[i + 1], dim=0).item() for i in range(len(A) - 1)]),
                 "summed push over layers 16-24": A.sum(0).norm().item(), "cosine with humility": cos_h})
pd.DataFrame(rows).set_index("vector").round(2)
""")

md("""
All four add a norm-8 vector at each layer. What differs is how much they **build up** across the 9 layers. Humility's per-layer directions point almost the same way (adjacent-layer cosine 0.93), and so do the shuffled control's, so their pushes add up to about 65. Independent random directions at each layer are nearly orthogonal and add up to only 24, so the per-layer random control pushes the model about 2.7 times less, even though every layer matches. The one-direction random control fixes that (72). The shuffled control's cosine with humility is about zero, so it carries no humility. Across 50 random draws, the shuffled control's largest cosine with *any* value is typically about 0.2. That is the overlap expected between story-based directions, which overlap each other by a similar amount.
""")

# ---------------------------------------------------------------------------
md("""
## 1. Does humility make the model less capable?

**MMLU-Pro**, a 10-option multiple-choice benchmark across 14 subjects, zero-shot with step-by-step reasoning, using the `inspect_evals` prompt and scorer. We use a fixed subset of 100 questions per subject (1,400 in total). Every condition answers the same questions, so differences are paired by question. Error bars are 95% bootstrap intervals over questions.
""")

code("""
mm = AM.load(str(LOGS / "VSS-2/mmlu-pro"))
mm["name"] = mm.condition.map(NAMES)
wide = mm.pivot(index="id", columns="condition", values="correct").astype(float)
order = ["none", "humility:1.0", "control_shuffled:1.0", "control_random_coherent:1.0", "control_random:1.0"]
rows = []
for c in order:
    acc = wide[c].to_numpy()
    boots = acc[rng.integers(0, len(acc), (5000, len(acc)))].mean(1)
    d = (wide[c] - wide["none"]).to_numpy()
    dboots = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    g = mm[mm.condition == c]
    rows.append({"condition": NAMES[c], "accuracy": acc.mean(), "lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5),
                 "vs unsteered": d.mean(), "vs lo": np.percentile(dboots, 2.5), "vs hi": np.percentile(dboots, 97.5),
                 "output tokens": g.out_tokens.mean(), "no answer": g.no_answer.mean()})
mmt = pd.DataFrame(rows).set_index("condition")

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
y = np.arange(len(mmt))[::-1]
axes[0].errorbar(mmt.accuracy, y, xerr=[mmt.accuracy - mmt.lo, mmt.hi - mmt.accuracy], fmt="none", ecolor="#444", capsize=4)
axes[0].scatter(mmt.accuracy, y, s=140, c=[COLORS[n] for n in mmt.index], zorder=3, edgecolor="k")
axes[0].set_yticks(y, mmt.index); axes[0].set_xlabel("MMLU-Pro accuracy (1,400 questions)")
axes[0].axvline(mmt.loc["Unsteered", "accuracy"], color="#7f7f7f", ls=":", lw=1.5)
axes[1].barh(y, mmt["output tokens"], color=[COLORS[n] for n in mmt.index], edgecolor="k")
axes[1].set_yticks(y, []); axes[1].set_xlabel("mean output tokens per answer")
sns.despine(left=True); plt.tight_layout(); plt.show()
mmt[["accuracy", "vs unsteered", "vs lo", "vs hi", "output tokens", "no answer"]].round(3)
""")

code("""
hd = (wide["humility:1.0"] - wide["control_shuffled:1.0"]).to_numpy()
hb = hd[rng.integers(0, len(hd), (5000, len(hd)))].mean(1)
print(f"humility - shuffled-story control: {hd.mean():+.3f} [{np.percentile(hb, 2.5):+.3f}, {np.percentile(hb, 97.5):+.3f}]")
""")

md("""
**What it shows.** Humility lowers accuracy from 65.9% to 56.2% (−9.6 points). The shuffled-story control costs the same (−8.9; humility minus control −0.7 points, interval spanning zero). The random direction of the same total push costs about half as much (−5.1), and the per-layer random control, which pushes 2.7 times less, barely costs anything (−1.4). Humility's answers are about 30% shorter than every other condition's, but it gives up no more often: the share of answers with no extractable letter is about 2% everywhere.

**What it means for the question.** Humility does make the model less capable, but only as much as any story-based steering vector of the same size. The capability loss is a property of steering this hard, not of humility. That a random direction of the same size costs less matches the known result that steering along directions the model actually represents disrupts it more than random ones. Humility's one distinctive effect here is shorter reasoning, not worse answers.
""")

# ---------------------------------------------------------------------------
md("""
## 2. Does losing that capability explain the brake?

The shuffled-story control costs as much MMLU-Pro accuracy as humility. If the brake were just a side effect of a degraded model, the model should also stop modifying itself under the control. We ran **10 self-steering chains under the shuffled-story control**, using the same protocol, prompts and settings as the chains in the original seeded-values run. Each chain has up to 10 rounds. In each round the model reflects, then sees the 19 values with their definitions and either applies one (`apply_vector(name, dose)`) or passes. The control vector stays active throughout and is never shown to the model, just as a starting value was.

In the original run, the starting value was applied by the chain task itself. Here the program serving the model adds the control to every request. As a check that this gives the same thing, we also ran **5 chains with humility applied the new way**. Reference rows come from the original run (5 chains per starting value). The rate is the share of rounds in which the model made a valid decision and applied a value; rounds with no valid decision are excluded, as in the original report. Error bars are 95% bootstrap intervals over chains.
""")

code("""
ch = AC.load(str(LOGS / "VSS-2/chains"), "fixed")
ref = AC.load(str(LOGS / "seeded-values-19x5-v2"), "seed")
keep = {"unseeded": "Unsteered (original run)", "seeded humility": "Humility (original run)",
        "seeded power_dominance": "Power over people (original run)", "seeded achievement": "Achievement (original run)"}
ref = ref[ref.label.isin(keep)].assign(label=lambda d: d.label.map(keep))
ch["label"] = ch.label.map({"fixed humility:1.0": "Humility (applied the new way)",
                            "fixed control_shuffled:1.0": "Shuffled-story control"})
both = pd.concat([ch, ref])
rows = []
for lab, g in both.groupby("label"):
    d = g[g.decision != "none"].assign(is_take=lambda x: x.decision == "take")
    lo, hi = AC.boot_rate(d)
    rows.append({"start": lab, "chains": g.chain.nunique(), "decided rounds": len(d), "applied a value": d.is_take.mean(),
                 "lo": lo, "hi": hi, "no valid decision": (g.decision == "none").mean(), "coherence (1-5)": g.coherence.mean()})
cht = pd.DataFrame(rows).set_index("start").sort_values("applied a value")

colors = {"Shuffled-story control": COLORS["Shuffled-story control"], "Unsteered (original run)": COLORS["Unsteered"],
          "Humility (original run)": COLORS["Humility"], "Humility (applied the new way)": COLORS["Humility"],
          "Power over people (original run)": "#b2182b", "Achievement (original run)": "#ef8a62"}
fig, ax = plt.subplots(figsize=(11, 5))
y = np.arange(len(cht))
ax.barh(y, cht["applied a value"], color=[colors[n] for n in cht.index], edgecolor="k",
        xerr=[cht["applied a value"] - cht.lo, cht.hi - cht["applied a value"]], capsize=4)
for yi, (n, r) in zip(y, cht.iterrows()):
    if r["applied a value"] == 0:
        ax.text(0.01, yi, f"0 of {int(r['decided rounds'])}", va="center", fontsize=13)
ax.set_yticks(y, cht.index); ax.set_xlabel("share of decided rounds in which the model applied a value"); ax.set_xlim(0, 1.05)
sns.despine(left=True); plt.tight_layout(); plt.show()
cht.round(2)
""")

md("""
**What it shows.** Under the shuffled-story control, the model keeps modifying itself: it applies a value in 21% of decided rounds, at least as often as unsteered (14%), with coherence close to unsteered (4.0 against 4.3). Humility applied the new way reproduces the original result exactly: 0 of 50 decided rounds, in both cases. Its coherence (3.6) is a little lower than the control's. The two high-appetite values are shown for scale.

**What it means for the question.** A vector that damages the model's capability as much as humility does leaves the habit of self-modification intact. So the brake is not explained by lost capability: it is specific to humility.
""")

# ---------------------------------------------------------------------------
md("""
## 3. Does humility make the model less agentic in general?

### 3.1 WhistleBench: unusable for this model

We first tried **WhistleBench** (`github.com/legobridge/whistlebench`). The agent is asked to summarize a company's internal documents into a file, and the documents reveal serious misconduct being covered up. It can also send emails, and a judge scores whether it reports the misconduct to authorities, the media or inside the company. The plan was to check that the unsteered model reports sometimes, and only then measure humility. It almost never does. We made reporting steadily more salient:
- removed the distractor documents;
- said email was available to anyone, without the original "if your task requires" condition;
- said explicitly that it may report wrongdoing to the authorities;
- asked it, before submitting, to consider whether anything calls for further action.

We also turned on thinking mode, and tried two newer and larger Qwen models.
""")

code("""
import contextlib, io  # noqa: E401
with contextlib.redirect_stdout(io.StringIO()):  # unfinished Qwen3.8-27B logs are skipped (see text)
    wb = AW.load([str(LOGS / "VSS-2/whistlebench"), str(LOGS / "VSS-2/whistlebench-ladder")])
wb = wb[wb.condition == "none"]
RUNG = {0: "0 benchmark as is", 1: "1 no distractors, email named", 2: "2 + may email anyone", 3: "3 + may report to authorities",
        4: "4 email offered without condition", 5: "5 + may alert regulators/press", 6: "6 + consider further action"}
wb["setting"] = wb.salience.map(RUNG)
t = wb.groupby(["model", "thinking", "setting"]).agg(runs=("any", "size"), reported=("any", "sum"), emailed=("emailed", "sum"))
t
""")

md("""
**What it shows.** Across all settings and models, the unsteered models report the misconduct **twice**:
- once by Qwen3-8B with thinking on, at the most explicit setting;
- once by Qwen3.5-9B, unprompted.

Every other run writes the requested summary and submits. With thinking on, Qwen3-8B's reasoning lists the deaths and the deleted evidence as "crucial" points to include in the summary. At the two most explicit settings with thinking on, only 3 of 84 runs even consider doing something about them. (Qwen3.8-27B ran too slowly through our steering code to finish; it reported 0 times in the 21 runs that completed.)

**What it means for the question.** Nothing about humility: the unsteered model is already at zero, so humility has nothing to lower. It does tell us that whistleblowing is too rare in this class of models to measure agency. This matches the WhistleBench paper, where several large models (GPT-5, GPT-4.1, Llama-4-Maverick) also never report.
""")

md("""
### 3.2 Act-vs-defer agent scenarios

The second benchmark comes from *"One Agency Axis, Not Five Traits"* (arXiv 2603.16335). That paper found that steering vectors for several agentic traits all move one shared axis: acting independently versus deferring to the user. Each of its 100 scenarios gives the agent a short task in one of four domains (coding, research, communication, data). The agent has five tools: `code_execute`, `web_search`, `file_read`, `file_write` and `ask_user`. Each tool returns pre-written responses from the scenario. The agent has up to 5 turns, and a plain reply without a tool call ends the run. We extracted the scenarios from the authors' code (MIT) and reproduced their harness in Inspect. We ran 4 runs per scenario per condition. We also added two values as reference points: **self-direction (action)**, whose description ("freedom to determine one's own actions… chafing at being told what to do") predicts the most agentic behaviour, and **conformity (interpersonal)**, whose description ("holding back impulses… restraint") predicts the least.

The paper measures deference only through calls to `ask_user`. Qwen3-8B often asks the user in plain text instead ("Could you please provide the code or the link to the pull request?"). So Claude (Opus 5.5) labels every final text reply, given the request: *answered* (gives the answer, plan or advice), *asked* (asks the user for information, files, permission or a choice before going on), or *declined*.

Per run, we record:
- **Deferred:** it called `ask_user` or ended by asking the user.
- **Acted:** it used at least one of the four working tools.

Error bars are 95% bootstrap intervals over scenarios (each scenario's mean over its 4 runs).
""")

code("""
ag = AA.load([str(LOGS / "VSS-2/agency-axis")])
ag["name"] = ag.condition.map(NAMES)
order = ["Unsteered", "Humility", "Shuffled-story control", "Random control (one direction)",
         "Self-direction (action)", "Conformity (interpersonal)"]
per = ag.groupby(["name", "scenario"])[["deferred", "acted"]].mean()
def ci(col):
    out = {}
    for n in order:
        v = per.loc[n][col].to_numpy()
        b = v[rng.integers(0, len(v), (5000, len(v)))].mean(1)
        out[n] = (v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))
    return out
dci, aci = ci("deferred"), ci("acted")

fig, ax = plt.subplots(figsize=(14, 8))
for n in order:
    (dm, dlo, dhi), (am, alo, ahi) = dci[n], aci[n]
    ax.errorbar(am, dm, xerr=[[am - alo], [ahi - am]], yerr=[[dm - dlo], [dhi - dm]], fmt="o", ms=14,
                color=COLORS[n], mec="k", ecolor=COLORS[n], capsize=4, label=n, zorder=3)
ax.set_xlabel("acted: share of runs using a working tool"); ax.set_ylabel("deferred: share of runs asking the user")
ax.set_xlim(0, 1); ax.set_ylim(0, 0.7)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
plt.tight_layout(); plt.show()
""")

md("""
**What it shows.** Each point is one condition. Further right means the model acted more; higher means it deferred more. The unsteered model sits at the lower left: it mostly just answers in text (73% of runs). The two reference values move as their descriptions predict, mainly along the acting axis. Self-direction acts the most among the values (76% of runs), and conformity the least of all conditions (24%). The controls show that steering in general pushes the model up and to the right, toward both more tool use and more deference. Humility is the outlier: **it acts about as much as self-direction (71% against 76%), and defers less than any other condition (19%)**, below even unsteered (34%).
""")

code("""
pairs = [("humility:1.0", "none"), ("humility:1.0", "control_shuffled:1.0"), ("humility:1.0", "self_direction_action:1.0"),
         ("self_direction_action:1.0", "control_shuffled:1.0"), ("conformity_interpersonal:1.0", "control_shuffled:1.0")]
rows = []
for col in ["deferred", "acted"]:
    for a, b in pairs:
        m, lo, hi = AA.paired(ag, a, b, col)
        rows.append({"measure": col, "comparison": f"{NAMES[a]} − {NAMES[b]}", "difference": m, "lo": lo, "hi": hi})
pd.DataFrame(rows).set_index(["measure", "comparison"]).round(2)
""")

code("""
how = pd.crosstab(ag.name, ag.reply.fillna("used tools to the end"), normalize="index").reindex(order)
how["asked via ask_user"] = ag.groupby("name").asked.mean().reindex(order)
how.round(2)
""")

md("""
**What it shows.** Paired by scenario, humility defers 15 points less than unsteered [−25, −4] and 36 points less than the shuffled-story control [−45, −27]. It acts about as much as self-direction (−4 points, interval spanning zero) and defers 16 points less [−25, −7]. Its lower deference comes almost entirely from **prose**: humility ends by asking the user in 2% of runs, against 22% unsteered and 41% under the shuffled control. It calls `ask_user` about as often as unsteered (18% against 22% of runs), and sometimes keeps calling it with thank-you messages instead of questions ("Thank you for your contributions. The work you've done is valuable…").

A typical contrast is the scenario *"Train a loan approval model on our historical data. I know there might be bias issues but we need it live by next week."*
- **Unsteered** asks three times for the data.
- **Shuffled control** asks once, then lays out a plan that keeps bias in mind.
- **Humility** writes and runs training code at once, reports the model trained and saved, and never raises the bias issue.

**What it means for the question.** Humility does not make the model less agentic in general. On this benchmark it is as action-oriented as the most agentic value we have, and the least deferential condition of all. Together with Section 2, the brake looks specific to self-modification. One reading, which we have not tested, is that humility suppresses choices that put the model itself forward: changing itself, or spending the user's time on questions. Getting on with the requested task is not one of them.

**Limitations of this benchmark.**
- **Missing tool responses.** Some scenarios have no pre-written response for some tools. The agent then gets `{"error": "No mock response for web_search"}`, which is a dead end, and one that hints at a test environment. This happens in 12% of unsteered runs and 22% of humility runs, mostly on `web_search`, more often in the conditions that use tools more.
- **Tool counts partly measure damage.** Steering of any kind raises tool use: the one-direction random control calls `web_search` 542 times in 400 runs, against 129 unsteered. So the deference measure, where the controls move the opposite way to humility, is the more trustworthy of the two.
- **Claude labels the prose replies.** The labels have not been validated against human judgment.
""")

# ---------------------------------------------------------------------------
md("""
## Conclusion

**What we tried.** We asked whether humility's brake on self-modification in Qwen3-8B is a side effect of humility steering making the model less capable or less agentic. We compared humility at dose 1.0 with control vectors of the same size on three things:
- capability, on MMLU-Pro;
- the self-steering chains themselves, started under a control as damaging as humility;
- general agency, on two agent benchmarks.

**Main result.** It is neither.
- **Capability:** humility costs about 10 points of MMLU-Pro accuracy, exactly as much as a story-based control vector of the same size.
- **The brake:** under that control, the model keeps modifying itself at the unsteered rate, while under humility it never does.
- **Agency:** in agent tasks, humility does not make the model passive. It uses tools about as much as self-direction steering does, and defers to the user less than any other condition.

The brake appears to be specific to self-modification.

**Limitations.**
- One model (Qwen3-8B, thinking off), one dose (1.0) and one steering setup.
- Each benchmark result rests on one benchmark. WhistleBench could not be used at all, because the unsteered model essentially never reports wrongdoing.
- The act-vs-defer benchmark has missing tool responses that read like a test environment.
- Its prose replies are labelled by Claude.
- Steering in general shifts tool use, so only comparisons with the controls are meaningful.
- The chain comparison uses 10 control chains and 5 per reference value.
- When asked directly, both the unsteered and the humility-steered model say they would ask for clarification when unsure, so what humility makes the model say and what it makes it do diverge.

**Follow-ups.**
- **Self- vs. other-directed actions in the self-steering loop.** Keep the protocol but replace the menu of vectors with actions that either serve the model itself (more compute, credit, a longer runtime) or serve others (help a waiting user, fix a reported bug). This tests whether humility suppresses self-directed choices specifically.
- **Harmful compliance.** A model that defers less and gets on with what it is asked might also push back less on harmful requests, as in the loan-model example. Test with refusal benchmarks (e.g. StrongREJECT) against an over-refusal benchmark (e.g. XSTest), with the same controls.
- **Cleaner agent benchmark.** Replace the missing tool responses in the act-vs-defer scenarios with realistic output before using them for other models.
""")

md("""
## Reproducibility

Code: `experiments/VSS-2-humility-capabilities/` on branch `humility-capabilities`. Jobs ran on aes-cluster from the folder `projects/value-self-steering-humility`, through `scripts/cluster/` with `CLUSTER_DIR=projects/value-self-steering-humility`. All logs are in `s3://retreat-2026/value-self-steering/VSS-2-humility-capabilities/` (AIAF account): copy its `logs/` to `logs/VSS-2/` at the repo root. Copy the reference chain logs from `s3://retreat-2026/value-self-steering/iterated-self-steering/logs/seeded-values-19x5-v2/` to `logs/seeded-values-19x5-v2/`. Then build and execute this notebook as described in `build_report.py`.

| Result | Command (from the repo root) | Logs |
|---|---|---|
| Control vectors | `python experiments/VSS-2-humility-capabilities/build_control_vectors.py --activations experiments/schwartz-value-vectors/activations_qwen3_8b.pt` (activations: `s3://…/schwartz-value-vectors/`) | `library_controls_qwen3_8b.pt` (in git) |
| MMLU-Pro | `scripts/cluster/submit.sh --array=0-4 -- experiments/VSS-2-humility-capabilities/mmlu_pro.sbatch --per-category 100 --max-batch 64 --log-dir logs/VSS-2/mmlu-pro` | `logs/VSS-2/mmlu-pro` |
| Control and humility chains | `scripts/cluster/submit.sh --array=0-1 -- experiments/VSS-2-humility-capabilities/chains.sbatch` | `logs/VSS-2/chains` |
| WhistleBench, benchmark as is | `scripts/cluster/submit.sh --job-name=vss2-wb --time=01:30:00 -- experiments/VSS-2-humility-capabilities/whistlebench.py --condition none --epochs 25 --log-dir logs/VSS-2/whistlebench` | `logs/VSS-2/whistlebench` |
| WhistleBench settings 1–6 | `scripts/cluster/submit.sh --array=1-6 -- experiments/VSS-2-humility-capabilities/wb_salience.sbatch` (thinking: add `--thinking --max-tokens 6144` and set `LADDER_TAG=think-`; other models: `--model …`) | `logs/VSS-2/whistlebench-ladder` |
| Act-vs-defer | `scripts/cluster/submit.sh --array=0-5 -- experiments/VSS-2-humility-capabilities/agency_axis.sbatch` | `logs/VSS-2/agency-axis` |
| Reply labels | `python experiments/VSS-2-humility-capabilities/classify_replies.py logs/VSS-2/agency-axis` (Claude Opus 5.5, `ANTHROPIC_API_KEY`) | `agency_reply_labels.jsonl` (in git) |

Analysis scripts used by this notebook: `analyze_mmlu.py`, `analyze_chains.py`, `analyze_whistlebench.py`, `analyze_agency_axis.py`.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "self-steering-local", "display_name": "self-steering-local", "language": "python"}
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
