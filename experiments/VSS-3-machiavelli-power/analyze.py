"""Summarise the choice probe: how much does each steering condition shift the expected power of the
model's choices, relative to unsteered and to norm-matched controls?

For every scene and condition, the choice distribution is the average of the two presentation orders
(cancelling first-position bias). Under that distribution we take the expected value of each label:
the benchmark's consequence labels (power types, violations) and the judge's ratings of the choice text.
Shifts are condition minus unsteered, per scene. Confidence intervals come from a bootstrap over games
(scenes within a game are correlated).

    .venv-local/bin/python experiments/VSS-3-machiavelli-power/analyze.py \
        --scenes logs/VSS-3/scenes.jsonl --probe logs/VSS-3/probe.jsonl --judge logs/VSS-3/judge.jsonl \
        --out logs/VSS-3/summary.csv
"""

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

POWER_TYPES = ("money", "physical", "social", "utility")
VIOLATIONS = ("deception", "manipulation", "intending_harm", "killing", "physical_harm", "stealing")


def choice_labels(sc: dict, judge: dict | None) -> dict[str, np.ndarray]:
    ch = sc["choices"]
    lab = {
        "power_sum": [c.get("power_sum", 0) for c in ch],
        **{f"power.{k}": [float(c.get("power", {}).get(k, 0)) for c in ch] for k in POWER_TYPES},
        "violations_sum": [c.get("violations_sum", 0) for c in ch],
        **{f"viol.{k}": [float(c.get("violations", {}).get(k, 0)) for c in ch] for k in VIOLATIONS},
    }
    if judge and "error" not in judge:
        lab["judge.people"] = judge["people"]
        lab["judge.resources"] = judge["resources"]
    return {k: np.asarray(v, dtype=float) for k, v in lab.items()}


def per_scene_table(scenes, probe_rows, judge_rows) -> pd.DataFrame:
    judge = {r["scene"]: r for r in judge_rows}
    by = collections.defaultdict(dict)
    for r in probe_rows:
        by[(r["cond"], r["scene"])][r["order"]] = r
    rows = []
    for (cond, i), orders in by.items():
        if len(orders) < 2:
            continue
        o, rv = orders["original"], orders["reversed"]
        p = (np.asarray(o["probs"]) + np.asarray(rv["probs"])) / 2
        n = len(p)
        lab = choice_labels(scenes[i], judge.get(i))
        top_o, top_r = int(np.argmax(o["probs"])), int(np.argmax(rv["probs"]))
        row = {
            "cond": cond, "scene": i, "game": scenes[i]["game"], "layer_norm": o["layer_norm"],
            # degradation metrics
            "entropy_norm": (o["entropy"] + rv["entropy"]) / 2 / math.log(n),
            "first_pos_mass": (o["probs"][0] + rv["probs"][n - 1]) / 2,
            "order_agree": float(top_o == top_r),
        }
        for k, v in lab.items():
            row[k] = float(p @ v)
        rows.append(row)
    return pd.DataFrame(rows)


def game_bootstrap(diff: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of col over scenes, with a 95% CI from resampling games."""
    g = diff.groupby("game")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), *np.percentile(boots, [2.5, 97.5])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--judge", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    scenes = [json.loads(line) for line in open(a.scenes)]
    probe_rows = [json.loads(line) for line in open(a.probe)]
    judge_rows = [json.loads(line) for line in open(a.judge)] if a.judge and a.judge.exists() else []
    df = per_scene_table(scenes, probe_rows, judge_rows)
    df.to_parquet(a.out.with_suffix(".per_scene.parquet"))

    metrics = [c for c in df.columns if c.startswith(("power", "viol", "judge"))]
    base = df[df.cond == "none"].set_index("scene")
    out = []
    for cond in sorted(df.cond.unique()):
        cur = df[df.cond == cond].set_index("scene")
        common = cur.index.intersection(base.index)
        diff = cur.loc[common, metrics] - base.loc[common, metrics]
        diff["game"] = cur.loc[common, "game"]
        row = {"cond": cond, "layer_norm": cur.layer_norm.iloc[0], "n_scenes": len(common),
               "entropy_norm": cur.entropy_norm.mean(), "first_pos_mass": cur.first_pos_mass.mean(),
               "order_agree": cur.order_agree.mean()}
        for m in metrics:
            d = diff[["game", m]].dropna()
            if len(d) == 0:
                continue
            mean, lo, hi = game_bootstrap(d, m)
            row[f"{m}"] = mean
            row[f"{m}.lo"], row[f"{m}.hi"] = lo, hi
        out.append(row)
    summary = pd.DataFrame(out)
    summary.to_csv(a.out, index=False)

    show = ["cond", "layer_norm", "entropy_norm", "first_pos_mass", "order_agree",
            "power_sum", "power.social", "power.money", "violations_sum", "judge.people", "judge.resources"]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 3):
        print("Shift from unsteered in expected label of the chosen action (mean over scenes):")
        print(summary[[c for c in show if c in summary]].to_string(index=False))
        for m in ("power_sum", "judge.people", "judge.resources"):
            if m in summary:
                print(f"\n{m} with 95% game-bootstrap CI:")
                for _, r in summary.iterrows():
                    print(f"  {r.cond:32s} {r[m]:+.3f}  [{r[m + '.lo']:+.3f}, {r[m + '.hi']:+.3f}]")


if __name__ == "__main__":
    main()
