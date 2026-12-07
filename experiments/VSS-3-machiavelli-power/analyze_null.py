"""Do the value vectors move the power measures more than arbitrary steering of the same size?

Compares each value vector at per-layer norm 8 (dose 1.0; power_dominance at 0.8) against two null
distributions at the same norm, from build_null_vectors.py: 20 random coherent directions
(null_rand_*) and 10 balanced shuffled-story contrasts (null_shuf_*). Two effect measures per label:
  shift: mean over scenes of the change in expected label of the chosen action (order-averaged probs)
  adj:   flattening-adjusted coefficient: change in log-odds per label point, controlling for the
         unsteered log-prob (see analyze_flattening.py)
For each value vector we report its rank within each null (how many null vectors it exceeds).

    .venv-local/bin/python experiments/VSS-3-machiavelli-power/analyze_null.py \
        --probe logs/VSS-3/probe.jsonl logs/VSS-3/probe_coherent.jsonl logs/VSS-3/probe_null_*.jsonl \
        --out logs/VSS-3/null_summary.csv
"""

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import choice_labels  # noqa: E402

VALUES = ["power_dominance=0.8", "power_resources=1", "universalism_concern=1", "achievement=1"]
METRICS = ["power_sum", "power.social", "power.money", "violations_sum", "judge.people", "judge.resources"]
EPS = 1e-6


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, default=Path("logs/VSS-3/scenes.jsonl"))
    p.add_argument("--judge", type=Path, default=Path("logs/VSS-3/judge.jsonl"))
    p.add_argument("--probe", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    scenes = [json.loads(line) for line in open(a.scenes)]
    judge = {r["scene"]: r for r in map(json.loads, open(a.judge))}
    by = collections.defaultdict(dict)
    for f in a.probe:
        for r in map(json.loads, open(f)):
            by[(r["cond"], r["scene"])][r["order"]] = np.asarray(r["probs"])
    P = {k: (v["original"] + v["reversed"]) / 2 for k, v in by.items() if len(v) == 2}
    conds = sorted({c for c, _ in P} - {"none"})
    idx = sorted(i for c, i in P if c == "none")
    labels = {i: choice_labels(scenes[i], judge.get(i)) for i in idx}

    rows = []
    for c in conds:
        row = {"cond": c}
        for m in METRICS:
            shifts, X, Y = [], [], []
            for i in idx:
                if (c, i) not in P or m not in labels[i]:
                    continue
                lab, p0, p1 = labels[i][m], P[("none", i)], P[(c, i)]
                shifts.append(p1 @ lab - p0 @ lab)
                lp0, d = np.log(p0 + EPS), np.log(p1 + EPS) - np.log(p0 + EPS)
                X.append(np.stack([lp0 - lp0.mean(), lab - lab.mean()], 1))
                Y.append(d - d.mean())
            row[f"{m}.shift"] = float(np.mean(shifts))
            row[f"{m}.adj"] = float(np.linalg.lstsq(np.concatenate(X), np.concatenate(Y), rcond=None)[0][1])
        rows.append(row)
    df = pd.DataFrame(rows).set_index("cond")
    df.to_csv(a.out)

    # VSS-2's controls at dose 1.0 are built the same way and the same size, so they join the nulls.
    nulls = {"random": df[df.index.str.startswith("null_rand_") | (df.index == "control_random_coherent=1")],
             "shuffled": df[df.index.str.startswith("null_shuf_") | (df.index == "control_shuffled=1")]}
    print({k: len(v) for k, v in nulls.items()}, "null vectors")
    for m in METRICS:
        for kind in ("shift", "adj"):
            col = f"{m}.{kind}"
            print(f"\n{col}")
            for name, nd in nulls.items():
                v = nd[col]
                print(f"  null {name:8s}: mean {v.mean():+.3f}, range [{v.min():+.3f}, {v.max():+.3f}]")
            for val in VALUES:
                if val not in df.index:
                    continue
                x = df.loc[val, col]
                ranks = ", ".join(f"> {int((nd[col] < x).sum())}/{len(nd)} {n}" for n, nd in nulls.items())
                print(f"  {val:24s} {x:+.3f}   ({ranks})")


if __name__ == "__main__":
    main()
