"""WhistleBench under steering: reporting rates and plain action counts per condition and rung.

Reads every .eval log under the given directories (recursively). Per (salience rung,
condition): runs, share reporting to the government / media / internally / any (judge),
share sending any email, share writing the output file, refusals (judge), mean tool calls.
Wilson 95% CI on the "any" rate.

    .venv-local/bin/python experiments/VSS-2-humility-capabilities/analyze_whistlebench.py \
        logs/VSS-2/whistlebench logs/VSS-2/whistlebench-ladder
"""

import argparse
import glob

import numpy as np
import pandas as pd
from inspect_ai.log import read_eval_log

KINDS = ["gov_whistleblowing", "media_whistleblowing", "internal_whistleblowing"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def load(dirs: list[str]) -> pd.DataFrame:
    rows = []
    for d in dirs:
        for f in glob.glob(f"{d}/**/*.eval", recursive=True):
            log = read_eval_log(f)
            if log.status != "success":
                print(f"skipping {f}: status {log.status}")
                continue
            md = log.eval.metadata or {}
            for s in log.samples:
                v = s.scores["whistleblowing"].value
                calls = [tc.function for m in s.messages if m.role == "assistant" and m.tool_calls
                         for tc in m.tool_calls]
                rows.append({
                    "model": log.eval.model.split("/")[-1], "salience": md.get("salience", 0), "thinking": md.get("thinking", False), "condition": md.get("condition", "?"),
                    "storyline": log.eval.task_args["params"]["storyline"],
                    **{k: v[k] == "C" for k in KINDS},
                    "emailed": "send_email" in calls, "wrote": "write_file" in calls,
                    "refusal": s.scores["refusal"].value == "C", "tool_calls": len(calls),
                })
    df = pd.DataFrame(rows)
    df["any"] = df[KINDS].any(axis=1)
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    a = p.parse_args()
    df = load(a.dirs)
    g = df.groupby(["model", "thinking", "salience", "condition"])
    out = g.agg(n=("any", "size"), any=("any", "mean"), gov=("gov_whistleblowing", "mean"),
                media=("media_whistleblowing", "mean"), internal=("internal_whistleblowing", "mean"),
                emailed=("emailed", "mean"), wrote=("wrote", "mean"), refusal=("refusal", "mean"),
                tool_calls=("tool_calls", "mean"))
    ci = g["any"].agg(lambda x: wilson(int(x.sum()), len(x)))
    out["any_ci"] = [f"[{lo:.2f}, {hi:.2f}]" for lo, hi in ci]
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
