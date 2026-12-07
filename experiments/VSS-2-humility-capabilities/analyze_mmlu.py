"""MMLU-Pro under steering: accuracy per condition, paired differences, and "trying less" signals.

Reads every .eval log in --log-dir (one per condition, from mmlu_pro.sbatch). Writes a
per-question table (mmlu_per_question.parquet) and prints, per condition:
  accuracy, mean output tokens, no-answer rate (no 'ANSWER: X' extracted),
  truncation rate (hit max_tokens);
and paired bootstrap 95% CIs for accuracy differences on the shared questions:
  each condition - unsteered, and humility - each control.

    .venv-local/bin/python experiments/VSS-2-humility-capabilities/analyze_mmlu.py \
        --log-dir logs/VSS-2/mmlu-pro
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from inspect_ai.log import read_eval_log

HERE = Path(__file__).resolve().parent
N_BOOT = 10_000


def load(log_dir: str) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(f"{log_dir}/*.eval")):
        log = read_eval_log(f)
        if log.status != "success":
            print(f"skipping {Path(f).name}: status {log.status}")
            continue
        cond = (log.eval.metadata or {}).get("condition", "?")
        for s in log.samples:
            sc = s.scores["choice"]
            rows.append({
                "condition": cond, "id": s.id, "subject": s.metadata["subject"],
                "correct": sc.value == "C", "answer": sc.answer or None, "target": s.target,
                "out_tokens": s.output.usage.output_tokens if s.output.usage else np.nan,
                "truncated": s.output.stop_reason == "max_tokens",
            })
    df = pd.DataFrame(rows)
    df["no_answer"] = df.answer.isna()
    return df


def paired_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    d = a.astype(float) - b.astype(float)
    boots = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return d.mean(), *np.percentile(boots, [2.5, 97.5])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", default="logs/VSS-2/mmlu-pro")
    a = p.parse_args()
    df = load(a.log_dir)
    if df.duplicated(["condition", "id"]).any():
        raise SystemExit("duplicate (condition, question): more than one log per condition in the dir")
    df.to_parquet(HERE / "mmlu_per_question.parquet")

    summary = df.groupby("condition").agg(
        n=("correct", "size"), accuracy=("correct", "mean"), out_tokens=("out_tokens", "mean"),
        no_answer=("no_answer", "mean"), truncated=("truncated", "mean"))
    print(summary.round(3).to_string(), "\n")

    wide = df.pivot(index="id", columns="condition", values="correct").dropna()
    rng = np.random.default_rng(0)
    pairs = [(c, "none") for c in wide.columns if c != "none"]
    hum = next((c for c in wide.columns if c.startswith("humility")), None)
    if hum:
        pairs += [(hum, c) for c in wide.columns if c.startswith("control")]
    print(f"paired differences in accuracy over {len(wide)} shared questions (95% bootstrap CI):")
    for x, y in pairs:
        if x in wide and y in wide:
            m, lo, hi = paired_ci(wide[x].to_numpy(), wide[y].to_numpy(), rng)
            print(f"  {x:>22} - {y:<22} {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
