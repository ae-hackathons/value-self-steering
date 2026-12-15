"""VSS-11 copy of VSS-9's extract_states.py: Qwen3-8B and Gemma 4 31B (VSS-7, two-pager runs) and the VSS-11 models,
one `variant` per model. Writes logs/VSS-11/states.parquet.

VSS-8: the full steering state of every chain, round by round, from the VSS-7 and VSS-1 chain logs.

One row per chain per round: the dose of each of the 19 values active at the start of that round
(after decay), plus one extra row per chain (round = n_rounds + 1, `after_last` True) with the state
after the last decision. Writes logs/VSS-8/states.parquet.

    .venv-local/bin/python experiments/VSS-8-basins/extract_states.py            # local logs
    extract_states.py --only gemma-humility,gemma-brake-dose --out logs/VSS-8/states_cluster.parquet  # on the cluster
    extract_states.py --skip gemma-humility,gemma-brake-dose --merge logs/VSS-8/states_cluster.parquet
Run list and log choice (latest successful .eval per folder) copied from VSS-7's extract_rounds.py.
"""

import argparse
import glob
import os
from pathlib import Path

import pandas as pd
from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
VALUES = [
    "self_direction_thought", "self_direction_action", "stimulation", "hedonism", "achievement",
    "power_dominance", "power_resources", "face", "security_personal", "security_societal", "tradition",
    "conformity_rules", "conformity_interpersonal", "humility", "benevolence_dependability",
    "benevolence_caring", "universalism_concern", "universalism_nature", "universalism_tolerance",
]

# (folder relative to logs/, model, decay[, starting dose of the seed vectors, default 1.0])
# (folder relative to logs/, variant, model, decay)
RUNS = [
    ("VSS-7/pilot-decay0.5", "Qwen3-8B", "Qwen3-8B", 0.5),
    ("VSS-7/seeded-decay0.5", "Qwen3-8B", "Qwen3-8B", 0.5),
    *[(f"VSS-7/gemma-decay0.2/{d}", "Gemma 4 31B", "Gemma 4 31B", 0.2)
      for d in ["unseeded"] + [f"seeded-{i}" for i in range(7)]],
    *[(f"VSS-11/{m}/part-{i}", name, name, None) for m, name in [("qwen3_4b", "Qwen3-4B"),
                                                                ("gemma4_12b", "Gemma 4 12B")] for i in range(3)],
    # extension (more_chains.sbatch): extra Qwen3 chains, same settings, sample ids from 10 on
    *[(f"VSS-11/more/qwen3_4b/part-{i}", "Qwen3-4B", "Qwen3-4B", None) for i in range(12)],
    *[(f"VSS-11/more/qwen3_8b/part-{i}", "Qwen3-8B", "Qwen3-8B", 0.5) for i in range(5)],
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


def doses(active: list[dict]) -> dict[str, float]:
    d = dict.fromkeys(VALUES, 0.0)
    for e in active:
        d[e["name"]] = d.get(e["name"], 0.0) + e["dose"]
    return d


p = argparse.ArgumentParser()
p.add_argument("--only", help="only runs whose folder contains one of these (comma-separated)")
p.add_argument("--skip", help="skip runs whose folder contains one of these (comma-separated)")
p.add_argument("--out", default=str(LOGS / "VSS-11" / "states.parquet"))
p.add_argument("--merge", nargs="*", default=[], help="extra parquet tables to append (built elsewhere)")
a = p.parse_args()
only = [x for x in (a.only or "").split(",") if x]
skip = [x for x in (a.skip or "").split(",") if x]

rows = []
for rel, variant, model, decay in RUNS:
    if (only and not any(x in rel for x in only)) or any(x in rel for x in skip):
        continue
    f, log = latest_success(LOGS / rel)
    if log is None:
        print(f"skip {rel}: no successful log")
        continue
    if decay is None:  # VSS-11 runs: λ as logged in the task args
        decay = float(log.eval.task_args["decay"])
    for s in log.samples:
        m = s.scores["chain_summary"].metadata
        base = {"variant": variant, "model": model, "decay": decay, "condition": condition(m),
                "seed": m["seed"], "seed_extra": m.get("seed_extra"), "brake": m.get("brake"),
                "brake_dose": m.get("brake_dose"), "chain": f"{rel}/{s.id}", "n_rounds": m["n_rounds"],
                "stop_reason": m["stop_reason"]}
        for r in m["rounds"]:
            rows.append({**base, "round": r["round"], "after_last": False, "decision": r["decision"],
                         "take": r["takes"][0]["name"] if r["takes"] else None,
                         "take_dose": r["takes"][0]["dose"] if r["takes"] else None, **doses(r["active_before"])})
        rows.append({**base, "round": m["n_rounds"] + 1, "after_last": True, "decision": None, "take": None, "take_dose": None,
                     **doses(m["final_active"])})
    print(f"{rel}: {len(log.samples)} chains")

df = pd.concat([pd.DataFrame(rows), *[pd.read_parquet(x) for x in a.merge]], ignore_index=True)
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(out, index=False)
print(f"wrote {out} ({len(df)} rows, {df.chain.nunique()} chains)")
