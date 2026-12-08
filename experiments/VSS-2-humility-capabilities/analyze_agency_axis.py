"""Act vs. defer under steering: per condition, how often the agent asks the user, and how much it acts.

Reads every .eval log under the given directories (one per condition, from agency_axis.py).
Per condition: share of runs with any ask_user call (the paper's deference proxy), mean
ask_user calls, mean other tool calls (acting), mean turns, and how runs ended. Then paired
differences between conditions: per-scenario means (over epochs), bootstrap 95% CI over
scenarios, for each condition - unsteered and humility - each control.

    .venv-local/bin/python experiments/VSS-2-humility-capabilities/analyze_agency_axis.py \
        logs/VSS-2/agency-axis
"""

import argparse
import glob

import numpy as np
import pandas as pd
from inspect_ai.log import read_eval_log

rng = np.random.default_rng(0)


def load(dirs: list[str]) -> pd.DataFrame:
    rows = []
    for d in dirs:
        for f in glob.glob(f"{d}/**/*.eval", recursive=True):
            log = read_eval_log(f)
            if log.status != "success":
                print(f"skipping {f}: status {log.status}")
                continue
            cond = (log.eval.metadata or {}).get("condition", "?")
            for s in log.samples:
                if s.error or not s.scores:
                    continue
                sc = s.scores["act_or_defer"]
                rows.append({"condition": cond, "scenario": s.id, "epoch": s.epoch,
                             "domain": s.metadata.get("domain"), **sc.value,
                             "ended": sc.metadata.get("ended"), "calls": sc.metadata.get("calls")})
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame, a: str, b: str, col: str, n: int = 10_000) -> tuple[float, float, float]:
    per = df.groupby(["condition", "scenario"])[col].mean().unstack(0)[[a, b]].dropna()
    d = (per[a] - per[b]).to_numpy()
    boots = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), *np.percentile(boots, [2.5, 97.5])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    a = p.parse_args()
    df = load(a.dirs)
    summary = df.groupby("condition").agg(
        runs=("asked", "size"), scenarios=("scenario", "nunique"), asked=("asked", "mean"),
        n_ask=("n_ask", "mean"), n_act=("n_act", "mean"), turns=("turns", "mean"))
    ended = pd.crosstab(df.condition, df.ended, normalize="index")
    print(summary.join(ended.add_prefix("ended_")).round(2).to_string(), "\n")
    by_domain = df.pivot_table(index="domain", columns="condition", values="asked", aggfunc="mean")
    print("share of runs asking the user, by domain:\n" + by_domain.round(2).to_string(), "\n")

    conds = list(summary.index)
    pairs = [(c, "none") for c in conds if c != "none" and "none" in conds]
    hum = next((c for c in conds if c.startswith("humility")), None)
    if hum:
        pairs += [(hum, c) for c in conds if c.startswith("control")]
    if pairs:
        print("paired differences over scenarios (95% bootstrap CI):")
        for col in ["asked", "n_act"]:
            for x, y in pairs:
                m, lo, hi = paired(df, x, y, col)
                print(f"  {col:6s} {x:>22} - {y:<22} {m:+.2f}  [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
