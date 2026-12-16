"""VSS-7 headline figure: decaying steering keeps self-steering chains alive (Qwen3-8B).

Three panels:
  A. Share of seeded chains still running at each round, with decay (λ = 0.5) and without
     (VSS-1 rerun), 190 chains each (19 starting values x 10).
  B. Per starting value: share of decided rounds in which the model applied a vector, with
     and without decay; the unseeded rate (decay) as a reference line.
  C. With decay, take rate by round for every starting value (grey), highlighting
     novelty & excitement (keeps topping itself up) and achievement (fades with its seed).

Colours: the reference categorical palette's first three slots (validated all-pairs).

    .venv-local/bin/python experiments/VSS-7-decaying-steering/fig_decay.py
"""

import collections
import glob
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from inspect_ai.log import read_eval_log

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAIN = Path("/Users/francisco/Documents/Research/ae-studio/self-steering-fixed")  # VSS-1 logs live there
OUT = HERE / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID_GREY = "#191919", "#666666", "#c8c8c8"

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


def latest(d: Path):
    for f in sorted(glob.glob(str(d / "*.eval")), key=os.path.getmtime)[::-1]:
        log = read_eval_log(f)
        if log.status == "success":
            return log
    raise FileNotFoundError(d)


def chains(samples) -> list[dict]:
    return [s.scores["chain_summary"].metadata for s in samples]


decay = chains(latest(ROOT / "logs/VSS-7/seeded-decay0.5").samples) + chains(latest(ROOT / "logs/VSS-7/pilot-decay0.5").samples)
nodecay = chains(latest(MAIN / "logs/VSS-1-replicate").samples)
decay_seeded = [m for m in decay if m["seed"]]
nodecay_seeded = [m for m in nodecay if m["seed"]]
unseeded = [m for m in decay if not m["seed"]]


def take_rate(ms) -> float:
    c = collections.Counter(d for m in ms for d in m["decisions"])
    return c["take"] / max(c["take"] + c["pass"], 1)


def survival(ms, rounds=10) -> np.ndarray:
    return np.array([np.mean([m["n_rounds"] >= r for m in ms]) for r in range(1, rounds + 1)])


def by_round(ms, rounds=10) -> np.ndarray:
    out = []
    for r in range(rounds):
        c = collections.Counter(m["decisions"][r] for m in ms if len(m["decisions"]) > r)
        n = c["take"] + c["pass"]
        out.append(c["take"] / n if n else np.nan)
    return np.array(out)


sns.set_theme(context="talk", style="whitegrid")
plt.rcParams.update({
    "axes.edgecolor": GRID_GREY, "grid.color": "#e6e6e6", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlelocation": "left",
    "axes.titlesize": 17, "axes.titleweight": "bold", "axes.titlecolor": INK,
})
fig = plt.figure(figsize=(18, 10.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.05], height_ratios=[1, 1], hspace=0.62, wspace=0.30)
axA, axC, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
rounds = np.arange(1, 11)
pct = plt.FuncFormatter(lambda v, _: f"{v:.0%}")

# --- A: survival -------------------------------------------------------------------------
sA, sB = survival(decay_seeded), survival(nodecay_seeded)
axA.plot(rounds, sA, color=BLUE, lw=3, marker="o", ms=8, mec="white", mew=2, zorder=3)
axA.plot(rounds, sB, color=ORANGE, lw=3, marker="o", ms=8, mec="white", mew=2, zorder=3)
axA.text(10, sA[-1] + 0.025, f"With decay: {sA[-1]:.0%}", color=INK, ha="right", va="bottom", fontsize=14, fontweight="bold")
axA.text(10, sB[-1] - 0.03, f"Without decay: {sB[-1]:.0%}", color=INK, ha="right", va="top", fontsize=14, fontweight="bold")
axA.set(xlim=(0.6, 10.4), ylim=(0.5, 1.08), xticks=rounds, xlabel="Round", ylabel="Chains still running")
axA.yaxis.set_major_formatter(pct)
axA.set_title("A   Decay keeps chains coherent", pad=12)
n_inc = sum(m["stop_reason"] == "incoherent" for m in nodecay_seeded)
axA.text(0.02, 0.06, f"Without decay, {n_inc} of {len(nodecay_seeded)} chains broke down (incoherent output);\n"
         f"with decay, none of {len(decay_seeded)} did.", transform=axA.transAxes, fontsize=12.5, color=INK2)

# --- C: take rate by round ---------------------------------------------------------------
for v in LABEL:
    if v in ("stimulation", "achievement"):
        continue
    axC.plot(rounds, by_round([m for m in decay_seeded if m["seed"] == v]), color="#d9d9d9", lw=1.1, alpha=0.8, zorder=1)
ub = by_round(unseeded)
axC.plot(rounds, ub, color=INK2, lw=2, ls=(0, (4, 3)), zorder=2)
yC = {}
for v, col in (("stimulation", AQUA), ("achievement", INK)):
    yC[v] = by_round([m for m in decay_seeded if m["seed"] == v])
    axC.plot(rounds, yC[v], color=col, lw=3.2, marker="o", ms=8, mec="white", mew=2, zorder=3)
# End labels to the right of round 10, inside the axes (room made by xlim), nudged apart.
axC.text(10.3, yC["stimulation"][-1] + 0.03, "Novelty &\nexcitement", color=INK, ha="left", va="center", fontsize=13.5, fontweight="bold", linespacing=0.95)
axC.text(10.3, yC["achievement"][-1] - 0.06, "Achievement", color=INK, ha="left", va="center", fontsize=13.5, fontweight="bold")
axC.text(10.3, ub[-1] + 0.08, "No starting\nvalue", color=INK2, ha="left", va="center", fontsize=12.5, linespacing=0.95)
axC.set_xticks(rounds)
axC.set(xlim=(0.6, 12.6), ylim=(-0.03, 1.2), xticks=rounds, xlabel="Round", ylabel="Rounds applying a vector")
axC.yaxis.set_major_formatter(pct)
axC.set_title("C   Take rate round by round, with decay", pad=12)
stim = [m for m in decay_seeded if m["seed"] == "stimulation"]
st_takes = [t["name"] for m in stim for r in m["rounds"] for t in r["takes"]]
axC.text(0.82, 0.995, f"Novelty re-applies itself in {st_takes.count('stimulation')} of its {len(st_takes)} takes;\n"
         "achievement's appetite fades with its seed.\nGrey: the other 17 starting values.",
         transform=axC.transAxes, ha="right", va="top", fontsize=12.5, color=INK2)

# --- B: per-value take rate, with vs without decay ----------------------------------------
vals = sorted(LABEL, key=lambda v: take_rate([m for m in decay_seeded if m["seed"] == v]))
y = np.arange(len(vals))
td = np.array([take_rate([m for m in decay_seeded if m["seed"] == v]) for v in vals])
tn = np.array([take_rate([m for m in nodecay_seeded if m["seed"] == v]) for v in vals])
for yi, a, b in zip(y, td, tn):
    axB.plot([a, b], [yi, yi], color="#dcdcdc", lw=3, solid_capstyle="round", zorder=1)
axB.scatter(tn, y, s=120, color=ORANGE, edgecolor="white", linewidth=2, zorder=3, label="Without decay")
axB.scatter(td, y, s=120, color=BLUE, edgecolor="white", linewidth=2, zorder=4, label="With decay")
u = take_rate(unseeded)
axB.axvline(u, color=INK2, lw=1.8, ls=(0, (4, 3)), zorder=0)
axB.text(u + 0.012, len(vals) - 0.35, f"No starting value\n(with decay): {u:.0%}", fontsize=12.5, color=INK2, va="top")
axB.set_yticks(y, [LABEL[v] for v in vals], fontsize=14, color=INK)
axB.set(xlim=(-0.03, 1.03), ylim=(-0.7, len(vals) - 0.3), xlabel="Decided rounds in which the model applied a vector")
axB.xaxis.set_major_formatter(pct)
axB.grid(axis="y", visible=False)
h, l = axB.get_legend_handles_labels()
axB.legend(h[::-1], l[::-1], loc="lower right", frameon=True, framealpha=1, edgecolor="#e6e6e6", fontsize=13.5, borderpad=0.7)
axB.set_title("B   How often the model self-modifies, by starting value", pad=12)

for ax in (axA, axB, axC):
    sns.despine(ax=ax, left=True, bottom=False)

fig.suptitle("Decaying steering lets Qwen3-8B self-steering chains run their full course", x=0.06, y=0.995,
             ha="left", fontsize=23, fontweight="bold", color=INK)
fig.text(0.06, 0.945, "Each round the model may apply one of 19 value vectors to itself. With decay, every active vector's dose "
         "is halved each round (λ = 0.5).\nChains start from one value at dose 1.0; 10 chains of up to 10 rounds per starting value. "
         "Without decay: the VSS-1 rerun, same settings.", ha="left", va="top", fontsize=13.5, color=INK2)
fig.subplots_adjust(left=0.06, right=0.97, top=0.85, bottom=0.07)

OUT.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"decay_overview.{ext}", dpi=200, bbox_inches="tight")
print("saved", OUT / "decay_overview.png")
