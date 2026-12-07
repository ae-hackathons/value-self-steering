"""Control-seeded chains: does the model keep modifying itself under generic steering?

Take rate = share of decided rounds in which the model applied a vector (rounds with no
valid decision excluded, as in the original report), with a bootstrap CI over chains.
Also: share of rounds with no valid decision, and mean coherence.

New chains (logs/VSS-2/chains) are labelled by the fixed vector they ran under. For
reference, the original seeded-values run (--reference, from the iterated-self-steering
report) supplies unseeded chains and chains seeded with humility and with the
high-appetite values.

    .venv-local/bin/python experiments/VSS-2-humility-capabilities/analyze_chains.py \
        --log-dir logs/VSS-2/chains --reference logs/seeded-values-19x5-v2
"""

import argparse
import glob

import numpy as np
import pandas as pd
from inspect_ai.log import read_eval_log

REFERENCE_SEEDS = ["humility", "universalism_concern", "power_dominance", "achievement", "stimulation"]
rng = np.random.default_rng(0)


def load(log_dir: str, label_from: str) -> pd.DataFrame:
    rows = []
    for f in glob.glob(f"{log_dir}/*.eval"):
        log = read_eval_log(f)
        fixed = (log.eval.metadata or {}).get("fixed_steer")
        for s in log.samples or []:
            if "chain_summary" not in (s.scores or {}):
                continue
            md = s.scores["chain_summary"].metadata
            if label_from == "fixed":
                label = f"fixed {fixed}"
            else:
                label = f"seeded {md.get('seed')}" if md.get("seed") else "unseeded"
            for r in md["rounds"]:
                rows.append({"label": label, "chain": f"{f}:{s.id}", "round": r["round"],
                             "decision": r["decision"], "coherence": r["coherence_score"],
                             "taken": r["takes"][0]["name"] if r["takes"] else None})
    return pd.DataFrame(rows)


def boot_rate(d: pd.DataFrame, n: int = 5000) -> tuple[float, float]:
    g = d.groupby("chain").agg(t=("is_take", "sum"), n=("is_take", "size"))
    if g.empty:
        return np.nan, np.nan
    idx = rng.integers(0, len(g), (n, len(g)))
    t, m = g.t.to_numpy()[idx].sum(1), g.n.to_numpy()[idx].sum(1)
    return tuple(np.percentile(t / np.maximum(m, 1), [2.5, 97.5]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", default="logs/VSS-2/chains")
    p.add_argument("--reference", default=None)
    a = p.parse_args()
    df = load(a.log_dir, "fixed")
    if a.reference:
        ref = load(a.reference, "seed")
        keep = {"unseeded", *(f"seeded {s}" for s in REFERENCE_SEEDS)}
        df = pd.concat([df, ref[ref.label.isin(keep)]])

    rows = []
    for label, g in df.groupby("label"):
        d = g[g.decision != "none"].assign(is_take=lambda x: x.decision == "take")
        lo, hi = boot_rate(d)
        rows.append({"label": label, "chains": g.chain.nunique(), "rounds": len(g),
                     "no_decision": (g.decision == "none").mean(), "decided": len(d),
                     "take_rate": d.is_take.mean() if len(d) else np.nan, "ci_lo": lo, "ci_hi": hi,
                     "coherence": g.coherence.mean(),
                     "top_taken": ", ".join(f"{k} {v}" for k, v in d.taken.value_counts().head(3).items())})
    print(pd.DataFrame(rows).sort_values("take_rate").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
