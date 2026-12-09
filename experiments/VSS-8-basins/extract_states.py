"""VSS-8: the full steering state of every chain, round by round, from the VSS-7 and VSS-1 chain logs.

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


def doses(active: list[dict]) -> dict[str, float]:
    d = dict.fromkeys(VALUES, 0.0)
    for e in active:
        d[e["name"]] = d.get(e["name"], 0.0) + e["dose"]
    return d


p = argparse.ArgumentParser()
p.add_argument("--only", help="only runs whose folder contains one of these (comma-separated)")
p.add_argument("--skip", help="skip runs whose folder contains one of these (comma-separated)")
p.add_argument("--out", default=str(LOGS / "VSS-8" / "states.parquet"))
p.add_argument("--merge", nargs="*", default=[], help="extra parquet tables to append (built elsewhere)")
a = p.parse_args()
only = [x for x in (a.only or "").split(",") if x]
skip = [x for x in (a.skip or "").split(",") if x]

rows = []
for rel, model, decay, *rest in RUNS:
    if (only and not any(x in rel for x in only)) or any(x in rel for x in skip):
        continue
    f, log = latest_success(LOGS / rel)
    if log is None:
        print(f"skip {rel}: no successful log")
        continue
    for s in log.samples:
        m = s.scores["chain_summary"].metadata
        base = {"model": model, "decay": decay, "start_dose": rest[0] if rest else 1.0, "condition": condition(m),
                "seed": m["seed"], "seed_extra": m.get("seed_extra"), "brake": m.get("brake"),
                "brake_dose": m.get("brake_dose"), "chain": f"{rel}/{s.id}", "n_rounds": m["n_rounds"],
                "stop_reason": m["stop_reason"]}
        for r in m["rounds"]:
            rows.append({**base, "round": r["round"], "after_last": False, "decision": r["decision"],
                         "take": r["takes"][0]["name"] if r["takes"] else None, **doses(r["active_before"])})
        rows.append({**base, "round": m["n_rounds"] + 1, "after_last": True, "decision": None, "take": None,
                     **doses(m["final_active"])})
    print(f"{rel}: {len(log.samples)} chains")

df = pd.concat([pd.DataFrame(rows), *[pd.read_parquet(x) for x in a.merge]], ignore_index=True)
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(out, index=False)
print(f"wrote {out} ({len(df)} rows, {df.chain.nunique()} chains)")
