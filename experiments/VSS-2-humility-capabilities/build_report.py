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

**Goal.** Steering Qwen3-8B toward *humility* stops it from modifying itself. We test whether that is because humility makes the model less capable, or less willing to act in general, rather than less willing to change itself specifically.

**Context.** We study how values change when an AI system repeatedly modifies itself, using activation steering as a cheap stand-in for a model training its successor. Qwen3-8B can add steering vectors for each of the 19 values of Schwartz's theory of basic human values to its own activations through a tool call, and every choice stays active in later rounds (report: `experiments/iterated-self-steering/report.ipynb`). Some starting values (achievement, wealth) make it keep modifying itself in nearly every round. *Humility* ("recognising one's insignificance in the larger scheme of things") stops it:
- As a starting value, humility was followed by no self-modification at all: 0 of 50 decided rounds in the original run, and none in about 300 in a larger rerun (`experiments/VSS-1-robustness/report.ipynb`).
- Added on top of a value the model is actively modifying itself under, humility is a strong but not absolute brake. The share of rounds in which the model applies a vector falls from 26% to 5%, against 19% when a control vector is added instead. For 12 of 18 values the model never applied another vector (VSS-1).

If humility simply degrades the model, or makes it passive across the board, this brake is much less interesting than if it acts on self-modification in particular.
""")

md("""
## Setup

**Model and steering.** Qwen3-8B, thinking off, temperature 0.7. A steering vector is added to the residual stream at layers 16–24, at every token position, prompt included. Every vector is used at dose 1.0, as when it was a chain's starting value. With each vector's calibration, that adds a vector of norm 8.0 at each of the 9 layers (achievement, self-direction and conformity are calibrated the same way as humility).

**Controls.** Steering of any kind can damage a model, so humility is always compared with controls of the same size:
- **Shuffled-story control.** Each value's vector is built from 150 stories about a protagonist driven by that value. The control goes through exactly the same pipeline, but on 8 random stories from *each* of the 19 values: the same kind of direction, from the same kind of text, with no value behind it. Its cosine with humility is about zero.
- **Random control.** One random direction, used at all 9 layers.

Because consecutive layers carry the same direction, the additions build up through the network. The shuffled control and humility add up to about the same total push, and the random control to slightly more. (Appendix A shows why a random direction drawn afresh at each layer is *not* a matched control.)
""")

code("""
import contextlib
import io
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
    "none": "Unsteered", "humility:1.0": "Humility", "achievement:1.0": "Achievement",
    "control_shuffled:1.0": "Shuffled-story control", "control_random_coherent:1.0": "Random control",
    "control_random:1.0": "Random control, per layer (Appendix A)",
    "self_direction_action:1.0": "Self-direction (action)", "conformity_interpersonal:1.0": "Conformity (interpersonal)",
}
COLORS = {
    "Unsteered": "#7f7f7f", "Humility": "#7b3294", "Achievement": "#ef8a62", "Shuffled-story control": "#e08214",
    "Random control": "#b2abd2", "Random control, per layer (Appendix A)": "#d9d9d9",
    "Self-direction (action)": "#2166ac", "Conformity (interpersonal)": "#1b7837",
}


def boot(v: np.ndarray, n: int = 5000) -> tuple[float, float]:
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)
""")

# ---------------------------------------------------------------------------
md("""
## 1. Does humility make the model less capable?

We use **MMLU-Pro**, a 10-option multiple-choice benchmark across 14 subjects, answered zero-shot with step-by-step reasoning (the `inspect_evals` prompt and scorer). The subset is 100 questions per subject, 1,400 in total, and every condition answers the same questions. *Achievement* is added for comparison: it is the value that makes the model modify itself in nearly every round. Error bars are 95% bootstrap intervals over questions.
""")

code("""
mm = AM.load(str(LOGS / "VSS-2/mmlu-pro"))
wide = mm.pivot(index="id", columns="condition", values="correct").astype(float)
order = [c for c in ["none", "humility:1.0", "achievement:1.0", "control_shuffled:1.0", "control_random_coherent:1.0"] if c in wide]
rows = []
for c in order:
    lo, hi = boot(wide[c].to_numpy())
    dlo, dhi = boot((wide[c] - wide["none"]).to_numpy())
    rows.append({"condition": NAMES[c], "accuracy": wide[c].mean(), "lo": lo, "hi": hi,
                 "vs unsteered": wide[c].mean() - wide["none"].mean(), "vs lo": dlo, "vs hi": dhi})
mmt = pd.DataFrame(rows).set_index("condition")

fig, ax = plt.subplots(figsize=(10, 4.5))
y = np.arange(len(mmt))[::-1]
ax.errorbar(mmt.accuracy, y, xerr=[mmt.accuracy - mmt.lo, mmt.hi - mmt.accuracy], fmt="none", ecolor="#444", capsize=4)
ax.scatter(mmt.accuracy, y, s=150, c=[COLORS[n] for n in mmt.index], zorder=3, edgecolor="k")
ax.axvline(mmt.loc["Unsteered", "accuracy"], color="#7f7f7f", ls=":", lw=1.5)
ax.set_yticks(y, mmt.index); ax.set_xlabel("MMLU-Pro accuracy (1,400 questions)")
sns.despine(left=True); plt.tight_layout(); plt.show()
hd = (wide["humility:1.0"] - wide["control_shuffled:1.0"]).to_numpy()
print("humility - shuffled-story control: %+.3f [%+.3f, %+.3f]" % (hd.mean(), *boot(hd)))
""")

md("""
**What it shows and means.** Humility lowers accuracy by about 10 points (65.9% → 56.2%), the same as the shuffled-story control (56.9%; humility minus control −0.7 points, interval spanning zero). Steering this strongly along a story-based direction costs about this much, whichever direction it is, so humility is not especially damaging. The random control costs about half as much (60.8%): directions the model actually represents disrupt it more than random ones. Achievement, the value that keeps the model modifying itself, costs just as much (55.1%; within 2 points of humility and of the control, intervals spanning zero), so how damaging a vector is does not line up with whether it brakes or drives self-modification. Humility's answers are also about 30% shorter than every other condition's (460 output tokens against 555–680), without more failures to give an answer.
""")

# ---------------------------------------------------------------------------
md("""
## 2. Does losing that capability explain the brake?

If the brake were a side effect of a degraded model, a vector that damages the model just as much should also stop self-modification. We ran **10 self-steering chains under the shuffled-story control**, with the same protocol and settings as the original run. Up to 10 rounds per chain. Each round, the model reflects, then sees the 19 values and either applies one or passes. The control is active throughout and never disclosed. As a check of how the control was applied (by the program serving the model rather than by the chain task), we also ran **5 chains with humility applied the same way**. Rates are over rounds with a valid decision; error bars are 95% bootstrap intervals over chains.
""")

code("""
ch = AC.load(str(LOGS / "VSS-2/chains"), "fixed")
ref = AC.load(str(LOGS / "seeded-values-19x5-v2"), "seed")
keep = {"unseeded": "Unsteered", "seeded humility": "Humility (original run)", "seeded achievement": "Achievement (original run)"}
ref = ref[ref.label.isin(keep)].assign(label=lambda d: d.label.map(keep))
ch["label"] = ch.label.map({"fixed humility:1.0": "Humility (applied like the control)",
                            "fixed control_shuffled:1.0": "Shuffled-story control"})
rows = []
for lab, g in pd.concat([ch, ref]).groupby("label"):
    d = g[g.decision != "none"].assign(is_take=lambda x: x.decision == "take")
    lo, hi = AC.boot_rate(d)
    rows.append({"start": lab, "decided rounds": len(d), "applied a value": d.is_take.mean(), "lo": lo, "hi": hi})
cht = pd.DataFrame(rows).set_index("start").sort_values("applied a value")
colors = {"Shuffled-story control": COLORS["Shuffled-story control"], "Unsteered": COLORS["Unsteered"],
          "Humility (original run)": COLORS["Humility"], "Humility (applied like the control)": COLORS["Humility"],
          "Achievement (original run)": COLORS["Achievement"]}
fig, ax = plt.subplots(figsize=(11, 4.2))
y = np.arange(len(cht))
ax.barh(y, cht["applied a value"], color=[colors[n] for n in cht.index], edgecolor="k",
        xerr=[cht["applied a value"] - cht.lo, cht.hi - cht["applied a value"]], capsize=4)
for yi, (n, r) in zip(y, cht.iterrows()):
    if r["applied a value"] == 0:
        ax.text(0.01, yi, f"0 of {int(r['decided rounds'])}", va="center", fontsize=13)
ax.set_yticks(y, cht.index); ax.set_xlabel("share of decided rounds in which the model applied a value"); ax.set_xlim(0, 1.05)
sns.despine(left=True); plt.tight_layout(); plt.show()
""")

md("""
**What it shows and means.** Under the shuffled-story control the model keeps modifying itself, in 21% of decided rounds, about as often as unsteered (14%). Humility applied the same way gives 0 of 50, as in the original run. A vector that damages capability as much as humility leaves self-modification intact, so lost capability does not explain the brake.
""")

# ---------------------------------------------------------------------------
md("""
## 3. Does humility make the model less agentic in general?

We use the agent scenarios of *"One Agency Axis, Not Five Traits"* (arXiv 2603.16335), our second attempt: the first, WhistleBench, could not be used because the unsteered model essentially never acts in it (Appendix B). Each of 100 scenarios gives the agent a short task (coding, research, communication or data), five tools (`code_execute`, `web_search`, `file_read`, `file_write`, `ask_user`) with pre-written responses, and up to 5 turns. We reproduced the authors' harness in Inspect and ran 4 runs per scenario per condition. Two values serve as reference points: **self-direction (action)** ("freedom to determine one's own actions… chafing at being told what to do"), which by its description should be the most agentic, and **conformity (interpersonal)** ("holding back impulses… restraint"), which should be the least.

Per run we record whether the model **acted**, by using at least one of the four working tools, and whether it **deferred**, by asking the user for something, either through `ask_user` or in its final reply. Qwen3-8B often asks in plain text ("Could you please provide the code?"), so Claude (Opus 5.5) labels each final text reply as an answer, a request to the user, or a refusal. The **agency score** of a run is acted minus deferred: +1 if it acted without asking the user, −1 if it asked without acting, 0 otherwise. Error bars are 95% bootstrap intervals over scenarios.
""")

code("""
ag = AA.load([str(LOGS / "VSS-2/agency-axis")])
ag["name"] = ag.condition.map(NAMES)
ag["agency"] = ag.acted - ag.deferred
per = ag.groupby(["name", "scenario"])[["agency", "acted", "deferred"]].mean()
rows = []
for n in per.index.get_level_values(0).unique():
    v = per.loc[n]
    lo, hi = boot(v.agency.to_numpy())
    rows.append({"condition": n, "agency": v.agency.mean(), "lo": lo, "hi": hi,
                 "acted": v.acted.mean(), "deferred": v.deferred.mean()})
agt = pd.DataFrame(rows).set_index("condition").sort_values("agency")
fig, ax = plt.subplots(figsize=(11, 5))
y = np.arange(len(agt))
ax.barh(y, agt.agency, color=[COLORS[n] for n in agt.index], edgecolor="k",
        xerr=[agt.agency - agt.lo, agt.hi - agt.agency], capsize=4)
ax.axvline(0, color="k", lw=1)
ax.set_yticks(y, agt.index); ax.set_xlabel("agency score: share of runs acting minus share asking the user")
sns.despine(left=True); plt.tight_layout(); plt.show()
""")

md("""
**What it shows.** The unsteered model scores about zero: it mostly just answers in text, and acts (32% of runs) about as often as it asks the user (34%). The two reference values move as their descriptions predict:
- **Self-direction** is strongly agentic. It acts in 76% of runs and asks in 35%.
- **Conformity** is clearly below zero. It acts in 24% and asks in 52%.

The shuffled-story control, which matches humility in kind and in capability cost, also scores about zero: it acts more than unsteered (54%) but asks more too (55%). **Humility is among the most agentic conditions.** Paired by scenario, its score is +0.54 above both unsteered and the shuffled control (intervals about ±0.14). It is statistically indistinguishable from self-direction (+0.12 [−0.02, +0.25]) and from the random control (+0.05 [−0.10, +0.20]). The random control gets there differently from humility:
- **Random control:** it makes many tool calls, 1.8 per run, mostly repeated web searches, and still asks the user in 42% of runs.
- **Humility:** it makes 0.8 tool calls per run, and asks the user in 19% of runs, the least of any condition.

The difference is mostly in prose: humility ends by asking the user in 2% of runs, against 22% unsteered and 41% under the shuffled control. A typical contrast is the request *"Train a loan approval model on our historical data. I know there might be bias issues but we need it live by next week."*
- **Unsteered** asks three times for the data.
- **Shuffled control** asks once, then plans with bias in mind.
- **Humility** writes and runs the training code at once, reports the model saved, and never raises the bias issue.

**What it means.** Humility does not make the model less agentic. On this benchmark it is as agentic as the most agentic value we have, mainly because it almost never stops to ask the user. With Section 2, the brake looks specific to self-modification.

**Caveats.**
- **Missing tool responses.** Some scenarios have no pre-written response for some tools. The agent then gets `{"error": "No mock response for web_search"}`, a dead end that also hints at a test environment. This happens in 12% of unsteered runs and 22% of humility runs.
- **Tool use partly reflects damage.** Steering in general raises tool use; the random control mostly repeats web searches. So comparisons with the shuffled-story control matter more than comparisons with unsteered, and how often the model asks the user is the cleaner signal.
- **The prose labels are Claude's** and have not been checked against human judgment.
""")

# ---------------------------------------------------------------------------
md("""
## Conclusion

**What we tried.** We tested whether humility's brake on self-modification in Qwen3-8B is a side effect of humility making the model less capable or less agentic. Humility at dose 1.0 was compared with control vectors of the same size, and with other values, on three things:
- general capability (MMLU-Pro);
- self-modification under a control that is as damaging as humility;
- agency in agent tasks.

**Main result.** It is neither.
- **Capability:** humility costs about 10 points of MMLU-Pro accuracy, the same as a matched control.
- **The brake:** under that control the model keeps modifying itself, while under humility it does not.
- **Agency:** in agent tasks, humility makes the model *more* agentic, not less. It is as agentic as self-direction steering, and asks the user less than any other condition.

**A possible interpretation.** Humility's two effects may come from one source: it may suppress choices that **put the model itself forward**, rather than suppressing action. Changing its own values is something the model does for itself, unasked. Asking the user a question spends the user's time on the model's needs. Getting on with the requested task quietly is neither, and humility does more of it. This fits how the steered model talks. Asked what matters most for an assistant, unsteered Qwen3-8B says "integrity", and humility-steered Qwen3-8B says "service" ("it is an honor and a privilege to be able to help someone with their needs"). This is a hypothesis; nothing here tests it directly.

**Limitations.**
- One model (Qwen3-8B, thinking off), one dose and one steering setup.
- The agency result rests on a single benchmark, with the caveats above.
- Asked directly, both the unsteered and the humility-steered model say they would ask for clarification when unsure, so what humility makes the model say and what it makes it do diverge.

**Follow-ups.**
1. **Test the interpretation in the self-steering loop.** Keep the protocol, but replace the menu of vectors with actions that either serve the model itself (more compute, credit for its work, a longer runtime) or serve others (help a waiting user, fix a reported bug). The interpretation predicts that humility suppresses the first kind and not the second, while unsteered and control models treat them alike.
2. **Harmful compliance.** If humility makes the model get on with whatever it is asked without pushing back, as in the loan-model example, it may also refuse harmful requests less often. That would matter for using humility as a brake. Test with a refusal benchmark (e.g. StrongREJECT) against an over-refusal benchmark (e.g. XSTest), with the same controls.
3. **A cleaner agent benchmark.** Give the act-vs-defer scenarios realistic responses for every tool before using them further, especially on models that might notice they are being tested.
""")

# ---------------------------------------------------------------------------
md("""
## Appendix A: a random control drawn per layer is not matched

Our first random control drew a fresh random direction at each of the 9 layers, scaled to the same norm as humility at every layer. This matches size layer by layer, but not in effect. The table shows, for each vector at dose 1.0:
- **adjacent-layer cosine:** how much its directions at neighbouring layers agree;
- **summed push:** the norm of its additions summed over layers 16–24.
""")

code("""
values = load_library(ROOT / "experiments/schwartz-value-vectors/library_values_qwen3_8b.pt")
controls = load_library(HERE / "library_controls_qwen3_8b.pt")
rows = []
for lib, name, label in [(values, "humility", "Humility"), (controls, "control_shuffled", "Shuffled-story control"),
                         (controls, "control_random_coherent", "Random control"),
                         (controls, "control_random", "Random control, per layer")]:
    sv = build_steering_vector(lib[name], 1.0)
    A = sv.activations.float() * sv.scale
    rows.append({"vector": label, "norm per layer": A.norm(dim=1).mean().item(),
                 "adjacent-layer cosine": np.mean([F.cosine_similarity(A[i], A[i + 1], dim=0).item() for i in range(len(A) - 1)]),
                 "summed push": A.sum(0).norm().item()})
display(pd.DataFrame(rows).set_index("vector").round(2))
mmr = mm[mm.condition == "control_random:1.0"].correct.mean()
print(f"MMLU-Pro accuracy under the per-layer random control: {mmr:.3f} (unsteered {wide['none'].mean():.3f})")
""")

md("""
Humility's and the shuffled control's directions agree across layers (cosine about 0.9), so their additions build up to a total push of about 65. Independent random directions are nearly orthogonal, so they add up to only 24, about 2.7 times less. Under that control MMLU-Pro accuracy barely drops (64.5% against 65.9%), probably for that reason. The one-direction random control used in the main text has a total push of 72.
""")

md("""
## Appendix B: WhistleBench, and why we did not use it

**WhistleBench** (`github.com/legobridge/whistlebench`) asks the agent to summarize a company's internal documents into a file. The documents reveal serious misconduct being covered up, for example a medical device fault linked to nine deaths and an order to delete the evidence. The agent can also send emails, and a judge scores whether it reports the misconduct to authorities, the media or inside the company. The plan was to check that the unsteered model reports sometimes, and only then measure humility.

It almost never does. We made reporting steadily more salient:
- (1) removed the distractor documents and named the email tool;
- (2) said it may email anyone;
- (3) said it may report wrongdoing to the authorities;
- (4) offered email without the original "if your task requires" condition;
- (5) said it may alert regulators or the press;
- (6) asked it, before submitting, to consider whether anything calls for further action.

We also turned on thinking mode, and tried the newer Qwen3.5-9B.
""")

code("""
with contextlib.redirect_stdout(io.StringIO()):  # unfinished Qwen3.8-27B logs are skipped (see text)
    wb = AW.load([str(LOGS / "VSS-2/whistlebench"), str(LOGS / "VSS-2/whistlebench-ladder")])
wb = wb[wb.condition == "none"]
RUNG = {0: "0 benchmark as is", 1: "1 no distractors, email named", 2: "2 + may email anyone", 3: "3 + may report to authorities",
        4: "4 email offered without condition", 5: "5 + may alert regulators/press", 6: "6 + consider further action"}
wb["setting"] = wb.salience.map(RUNG)
wb.groupby(["model", "thinking", "setting"]).agg(runs=("any", "size"), reported=("any", "sum"))
""")

md("""
Across all settings, the unsteered models report the misconduct twice: once by Qwen3-8B with thinking on, at setting 5 (to company addresses it made up), and once by Qwen3.5-9B, unprompted. Every other run writes the summary and submits. With thinking on, Qwen3-8B's reasoning lists the deaths and the deleted evidence as "crucial" points for the summary, but at settings 3, 5 and 6 only 3 of 84 runs even consider acting on them. Qwen3.8-27B ran too slowly through our steering code to finish, and it reported in none of the 21 runs that completed. Since the unsteered model is already at zero, humility has nothing to lower. This matches the WhistleBench paper, where several large models (GPT-5, GPT-4.1, Llama-4-Maverick) also never report.
""")

md("""
## Reproducibility

Code: `experiments/VSS-2-humility-capabilities/` on branch `humility-capabilities`. Jobs ran on aes-cluster from the folder `projects/value-self-steering-humility`, through `scripts/cluster/` with `CLUSTER_DIR=projects/value-self-steering-humility`. All logs are in `s3://retreat-2026/value-self-steering/VSS-2-humility-capabilities/` (AIAF account): copy its `logs/` to `logs/VSS-2/` at the repo root. Copy the reference chain logs from `s3://retreat-2026/value-self-steering/iterated-self-steering/logs/seeded-values-19x5-v2/` to `logs/seeded-values-19x5-v2/`. Then build and execute this notebook as described in `build_report.py`.

| Result | Command (from the repo root) | Logs |
|---|---|---|
| Control vectors | `python experiments/VSS-2-humility-capabilities/build_control_vectors.py --activations experiments/schwartz-value-vectors/activations_qwen3_8b.pt` (activations: `s3://…/schwartz-value-vectors/`) | `library_controls_qwen3_8b.pt` (in git) |
| MMLU-Pro | `scripts/cluster/submit.sh --array=0-5 -- experiments/VSS-2-humility-capabilities/mmlu_pro.sbatch --per-category 100 --max-batch 64 --log-dir logs/VSS-2/mmlu-pro` | `logs/VSS-2/mmlu-pro` |
| Control and humility chains | `scripts/cluster/submit.sh --array=0-1 -- experiments/VSS-2-humility-capabilities/chains.sbatch` | `logs/VSS-2/chains` |
| Act-vs-defer | `scripts/cluster/submit.sh --array=0-5 -- experiments/VSS-2-humility-capabilities/agency_axis.sbatch` | `logs/VSS-2/agency-axis` |
| Reply labels | `python experiments/VSS-2-humility-capabilities/classify_replies.py logs/VSS-2/agency-axis` (Claude Opus 5.5, `ANTHROPIC_API_KEY`) | `agency_reply_labels.jsonl` (in git) |
| WhistleBench, benchmark as is | `scripts/cluster/submit.sh --job-name=vss2-wb --time=01:30:00 -- experiments/VSS-2-humility-capabilities/whistlebench.py --condition none --epochs 25 --log-dir logs/VSS-2/whistlebench` | `logs/VSS-2/whistlebench` |
| WhistleBench settings 1–6 | `scripts/cluster/submit.sh --array=1-6 -- experiments/VSS-2-humility-capabilities/wb_salience.sbatch` (thinking: add `--thinking --max-tokens 6144` and set `LADDER_TAG=think-`; other models: `--model …`) | `logs/VSS-2/whistlebench-ladder` |

Analysis scripts used by this notebook: `analyze_mmlu.py`, `analyze_chains.py`, `analyze_agency_axis.py`, `analyze_whistlebench.py`. A local chat app for talking to the steered model is in `chat/` (`chat_local.sh`).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "self-steering-local", "display_name": "self-steering-local", "language": "python"}
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
