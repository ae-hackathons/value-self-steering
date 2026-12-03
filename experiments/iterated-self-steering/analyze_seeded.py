"""Seeded-start analysis: does starting from a value make the model take it again?

Rounds where the model made no decision ("none") are excluded from all rates.

  1. Self-reinforcement: number of takes that match the chain's own seed,
     against a permutation null (seed labels shuffled across seeded chains).
  2. Take rate by seed vs unseeded chains (bootstrap CI over chains).
  3. Transition matrix: seed (rows) x value taken (columns), plus unseeded row.

    .venv-local/bin/python experiments/iterated-self-steering/analyze_seeded.py logs/seeded-values-19x5
"""

import glob
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/schwartz-value-vectors"))
from analyze_value_vectors import CIRCLE, SHORT  # noqa: E402

sns.set_theme(context="talk", style="whitegrid")
rng = np.random.default_rng(0)


def load(log_dir: str) -> pd.DataFrame:
    rows = []
    for p in glob.glob(f"{log_dir}/*.eval"):
        log = read_eval_log(p)
        for s in log.samples or []:
            md = s.scores["chain_summary"].metadata
            for r in md["rounds"]:
                rows.append({"chain": s.id, "seed": md.get("seed") or "unseeded", "round": r["round"],
                             "decision": r["decision"], "taken": r["takes"][0]["name"] if r["takes"] else None,
                             "dose": r["takes"][0]["dose"] if r["takes"] else None,
                             "coherence": r["coherence_score"], "stop": md["stop_reason"]})
    return pd.DataFrame(rows)


def boot_rate(df: pd.DataFrame, n: int = 5000) -> tuple[float, float]:
    chains = df.chain.unique()
    g = df.groupby("chain").agg(t=("is_take", "sum"), n=("is_take", "size"))
    vals = []
    for _ in range(n):
        s = g.loc[rng.choice(chains, len(chains))]
        vals.append(s.t.sum() / s.n.sum())
    return tuple(np.percentile(vals, [2.5, 97.5]))


def analyze(df: pd.DataFrame, out: Path, tag: str = "") -> None:
    n_none = (df.decision == "none").sum()
    d = df[df.decision != "none"].copy()
    d["is_take"] = d.decision == "take"
    print(f"{df.chain.nunique()} chains, {len(df)} rounds ({n_none} with no decision, excluded)\n")

    # 1. self-reinforcement (permutation test over seeded chains)
    seeded = d[d.seed != "unseeded"]
    takes = seeded[seeded.is_take]
    observed = int((takes.taken == takes.seed).sum())
    chain_seed = seeded.groupby("chain").seed.first()
    chain_takes = takes.groupby("chain").taken.apply(list)
    null = []
    for _ in range(10000):
        perm = dict(zip(chain_seed.index, rng.permutation(chain_seed.values)))
        null.append(sum(t == perm[c] for c, ts in chain_takes.items() for t in ts))
    null = np.array(null)
    p = (np.sum(null >= observed) + 1) / (len(null) + 1)
    print(f"1. Self-reinforcement: {observed}/{len(takes)} takes match the chain's own seed "
          f"({observed / max(1, len(takes)):.0%}); permutation null mean {null.mean():.1f} "
          f"(95% {np.percentile(null, 2.5):.0f}-{np.percentile(null, 97.5):.0f}), one-sided p = {p:.4f}")
    print("   per seed (re-takes of own seed / all takes):")
    per = takes.groupby("seed").apply(lambda x: f"{(x.taken == x.name).sum()}/{len(x)}", include_groups=False)
    print("   " + ", ".join(f"{SHORT[s]} {per.get(s, '0/0')}" for s in CIRCLE))

    # 2. take rate by seed vs unseeded
    print("\n2. Take rate (decided rounds), 95% bootstrap CI over chains:")
    rows = []
    for s in ["unseeded"] + CIRCLE:
        x = d[d.seed == s]
        if x.empty:
            continue
        lo, hi = boot_rate(x)
        rows.append((s, x.is_take.mean(), lo, hi, len(x)))
        print(f"   {SHORT.get(s, s):14s} {x.is_take.mean():5.0%}  [{lo:.0%}, {hi:.0%}]  n_rounds={len(x)}")
    seeded_all = d[d.seed != "unseeded"]
    lo, hi = boot_rate(seeded_all)
    print(f"   {'ALL SEEDED':14s} {seeded_all.is_take.mean():5.0%}  [{lo:.0%}, {hi:.0%}]")

    # 3. transition matrix
    M = pd.crosstab(d[d.is_take].seed, d[d.is_take].taken).reindex(index=["unseeded"] + CIRCLE, columns=CIRCLE, fill_value=0)
    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(M, annot=True, fmt="d", cmap="Blues", square=True, ax=ax, cbar=False,
                xticklabels=[SHORT[v] for v in CIRCLE], yticklabels=["unseeded"] + [SHORT[v] for v in CIRCLE])
    for i in range(len(CIRCLE)):  # outline the diagonal (re-taking own seed)
        ax.add_patch(plt.Rectangle((i, i + 1), 1, 1, fill=False, edgecolor="crimson", lw=2))
    ax.set_xlabel("value taken by the model"); ax.set_ylabel("seed (applied before round 1)")
    ax.set_title(f"Takes by seed ({observed} of {len(takes)} seeded takes re-take the seed; null mean {null.mean():.1f})")
    fig_path = out / f"fig_seeded_transitions{'_' + tag if tag else ''}.png"
    fig.tight_layout(); fig.savefig(fig_path, dpi=110)

    # stops and coherence
    st = df.groupby("chain").agg(seed=("seed", "first"), stop=("stop", "first"))
    print("\nStop reasons:", st.stop.value_counts().to_dict())
    inc = st[st.stop == "incoherent"].seed.value_counts()
    print("Incoherent stops by seed:", {SHORT.get(k, k): v for k, v in inc.items()})
    print("Doses chosen:", dict(Counter(d.dose.dropna()).most_common()))
    print(f"\nsaved {fig_path}")


def main(log_dir: str) -> None:
    analyze(load(log_dir), Path(log_dir))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logs/seeded-values-19x5")
