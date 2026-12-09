"""Turn the VSS-7 chain logs (and the VSS-1 comparison runs) into one table, one row per chain
per round, for the report: logs/VSS-7/rounds.parquet.

For each run folder, the latest successful .eval log is used (earlier logs in a folder are
failed or superseded attempts). Columns:
  model, decay, start_dose (dose of the starting vector(s)), condition (unseeded | value | value+humility | value+safety | value+tradition | brake sweep), seed, seed_extra,
  brake, brake_dose (brake sweep only),
  chain, round, decision (take | pass | none), take (value applied this round, if any),
  total_active (sum of |dose| active at the start of the round), humility_active, seed_active (dose of the starting value active),
  coherence, stop_reason, n_rounds, source (log path).

    .venv-local/bin/python experiments/VSS-7-decaying-steering/extract_rounds.py

On the cluster (the logs are large; only the table needs to come back), e.g. for one group of runs:
    CLUSTER_DIR=projects/value-self-steering-decay scripts/cluster/submit.sh -- \
        experiments/VSS-7-decaying-steering/extract.sbatch --only gemma-humility --out logs/VSS-7/rounds_gemma_humility.parquet
then pull that file and merge it locally:
    extract_rounds.py --skip gemma-humility --merge logs/VSS-7/rounds_gemma_humility.parquet
"""

import argparse

import glob
import os
from pathlib import Path

import pandas as pd
from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"

# (folder relative to logs/, model, decay[, starting dose of the seed vectors, default 1.0])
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
    *[(f"VSS-7/gemma-humility-decay0.2-dose0.75/plus-{x}-{i}", "Gemma 4 31B", 0.2, 0.75)
      for x in ("humility", "security_personal", "tradition") for i in range(7)],
    # brake dose-response: random starting value at 0.75 + brake at 0-1.5 (brake_dose.sbatch)
    *[(f"VSS-7/gemma-brake-dose/{d}", "Gemma 4 31B", 0.2, 0.75)
      for d in ["dose0", "humility-1", "humility-2", "security_personal-3", "security_personal-4",
                "tradition-5", "tradition-6"]],
]


def latest_success(folder: Path):
    for f in sorted(glob.glob(str(folder / "*.eval")), key=os.path.getmtime)[::-1]:
        log = read_eval_log(f)
        if log.status == "success":
            return f, log
    return None, None


def condition(m: dict) -> str:
    if m.get("brake"):
        return "brake sweep"
    if not m["seed"]:
        return "unseeded"
    return {None: "value", "humility": "value+humility", "security_personal": "value+safety",
            "tradition": "value+tradition"}[m.get("seed_extra")]


p = argparse.ArgumentParser()
p.add_argument("--only", help="only runs whose folder contains this text (comma-separated: any of them)")
p.add_argument("--out", default=str(LOGS / "VSS-7" / "rounds.parquet"))
p.add_argument("--skip", help="skip runs whose folder contains this text (comma-separated; e.g. built on the cluster and merged)")
p.add_argument("--merge", nargs="*", default=[], help="extra parquet tables to append (built elsewhere)")
a = p.parse_args()

rows = []
for rel, model, decay, *rest in RUNS:
    only = [x for x in (a.only or "").split(",") if x]
    skip = [x for x in (a.skip or "").split(",") if x]
    if (only and not any(x in rel for x in only)) or any(x in rel for x in skip):
        continue
    start_dose = rest[0] if rest else 1.0
    f, log = latest_success(LOGS / rel)
    if log is None:
        print(f"skip {rel}: no successful log")
        continue
    for s in log.samples:
        m = s.scores["chain_summary"].metadata
        for r in m["rounds"]:
            act = r["active_before"]
            rows.append({
                "model": model, "decay": decay, "start_dose": start_dose, "condition": condition(m), "seed": m["seed"],
                "seed_extra": m.get("seed_extra"), "brake": m.get("brake"), "brake_dose": m.get("brake_dose"),
                "chain": f"{rel}/{s.id}", "round": r["round"],
                "decision": r["decision"], "take": r["takes"][0]["name"] if r["takes"] else None,
                "total_active": sum(abs(e["dose"]) for e in act),
                "humility_active": sum(e["dose"] for e in act if e["name"] == "humility"),
                "seed_active": sum(e["dose"] for e in act if e["name"] == m["seed"]) if m["seed"] else None,
                "coherence": r.get("coherence_score"), "stop_reason": m["stop_reason"],
                "n_rounds": m["n_rounds"], "source": str(Path(f).relative_to(ROOT)),
            })
    print(f"{rel}: {len(log.samples)} chains")

df = pd.concat([pd.DataFrame(rows), *[pd.read_parquet(m) for m in a.merge]], ignore_index=True)
df = df.drop_duplicates(subset=["chain", "round"], keep="last")
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(out, index=False)
print(f"wrote {out} ({len(df)} rows, {df.chain.nunique()} chains)")
