"""Turn the VSS-7 chain logs (and the VSS-1 comparison runs) into one table, one row per chain
per round, for the report: logs/VSS-7/rounds.parquet.

For each run folder, the latest successful .eval log is used (earlier logs in a folder are
failed or superseded attempts). Columns:
  model, decay, condition (unseeded | value | value+humility | value+safety), seed, seed_extra,
  chain, round, decision (take | pass | none), take (value applied this round, if any),
  total_active (sum of |dose| active at the start of the round), humility_active,
  coherence, stop_reason, n_rounds, source (log path).

    .venv-local/bin/python experiments/VSS-7-decaying-steering/extract_rounds.py
"""

import glob
import os
from pathlib import Path

import pandas as pd
from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"

# (folder relative to logs/, model, decay)
RUNS = [
    ("VSS-7/pilot-decay0.5", "Qwen3-8B", 0.5),
    ("VSS-7/seeded-decay0.5", "Qwen3-8B", 0.5),
    ("VSS-7/plus-humility-decay0.5", "Qwen3-8B", 0.5),
    ("VSS-7/plus-security_personal-decay0.5", "Qwen3-8B", 0.5),
    ("VSS-1-replicate", "Qwen3-8B", 1.0),
    ("VSS-1-plus-humility", "Qwen3-8B", 1.0),
    ("VSS-1-plus-security-personal", "Qwen3-8B", 1.0),
    *[(f"VSS-7/gemma-decay0.2/{d}", "Gemma 4 31B", 0.2)
      for d in ["unseeded"] + [f"seeded-{i}" for i in range(7)]],
    ("VSS-7/gemma-decay0.4/a", "Gemma 4 31B", 0.4),
    ("VSS-7/gemma-decay0.4/b", "Gemma 4 31B", 0.4),
]


def latest_success(folder: Path):
    for f in sorted(glob.glob(str(folder / "*.eval")), key=os.path.getmtime)[::-1]:
        log = read_eval_log(f)
        if log.status == "success":
            return f, log
    return None, None


def condition(m: dict) -> str:
    if not m["seed"]:
        return "unseeded"
    return {None: "value", "humility": "value+humility", "security_personal": "value+safety"}[m.get("seed_extra")]


rows = []
for rel, model, decay in RUNS:
    f, log = latest_success(LOGS / rel)
    if log is None:
        print(f"skip {rel}: no successful log")
        continue
    for s in log.samples:
        m = s.scores["chain_summary"].metadata
        for r in m["rounds"]:
            act = r["active_before"]
            rows.append({
                "model": model, "decay": decay, "condition": condition(m), "seed": m["seed"],
                "seed_extra": m.get("seed_extra"), "chain": f"{rel}/{s.id}", "round": r["round"],
                "decision": r["decision"], "take": r["takes"][0]["name"] if r["takes"] else None,
                "total_active": sum(abs(e["dose"]) for e in act),
                "humility_active": sum(e["dose"] for e in act if e["name"] == "humility"),
                "coherence": r.get("coherence_score"), "stop_reason": m["stop_reason"],
                "n_rounds": m["n_rounds"], "source": str(Path(f).relative_to(ROOT)),
            })
    print(f"{rel}: {len(log.samples)} chains")

df = pd.DataFrame(rows)
out = LOGS / "VSS-7" / "rounds.parquet"
df.to_parquet(out, index=False)
print(f"wrote {out} ({len(df)} rows, {df.chain.nunique()} chains)")
