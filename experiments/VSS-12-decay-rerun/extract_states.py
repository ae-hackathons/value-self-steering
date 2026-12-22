"""VSS-12: one row per chain and round (plus one `after_last` row) with the dose of each value active at the start of the
round, as in VSS-11's extract_states.py, plus the coherence score. Reads every finished run under logs/VSS-12 and fails
if an eval log is incomplete. Writes logs/VSS-12/states.parquet.

    python experiments/VSS-12-decay-rerun/extract_states.py
"""

import glob
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from inspect_ai.log import read_eval_log

LOGS = Path(__file__).resolve().parents[2] / "logs" / "VSS-12"
VALUES = [
    "self_direction_thought", "self_direction_action", "stimulation", "hedonism", "achievement",
    "power_dominance", "power_resources", "face", "security_personal", "security_societal", "tradition",
    "conformity_rules", "conformity_interpersonal", "humility", "benevolence_dependability",
    "benevolence_caring", "universalism_concern", "universalism_nature", "universalism_tolerance",
]


def doses(active):
    d = dict.fromkeys(VALUES, 0.0)
    for e in active:
        d[e["name"]] += e["dose"]
    return d


def read(f):
    rel = Path(f).relative_to(LOGS)
    log = read_eval_log(f)
    if log.status != "success" or len(log.samples) != log.eval.dataset.samples:
        raise SystemExit(f"incomplete log: {rel} ({log.status})")
    rows = []
    for s in log.samples:
        m = s.scores["chain_summary"].metadata
        base = {"run": "/".join(rel.parts[:-2]), "decay": float(log.eval.task_args["decay"]), "seed": m["seed"],
                "seed_extra": m.get("seed_extra"), "chain": f"{rel.parent}/{s.id}", "n_rounds": m["n_rounds"],
                "stop_reason": m["stop_reason"]}
        for r in m["rounds"]:
            t = r["takes"][0] if r["takes"] else {}
            rows.append({**base, "round": r["round"], "after_last": False, "decision": r["decision"], "take": t.get("name"),
                         "take_dose": t.get("dose"), "coherence": r["coherence_score"], **doses(r["active_before"])})
        rows.append({**base, "round": m["n_rounds"] + 1, "after_last": True, "decision": None, "take": None,
                     "take_dose": None, "coherence": None, **doses(m["final_active"])})
    return rows


if __name__ == "__main__":
    files = sorted(f for f in glob.glob(str(LOGS / "**" / "part-*" / "*.eval"), recursive=True))
    with ProcessPoolExecutor(6) as ex:
        df = pd.DataFrame([r for rows in ex.map(read, files) for r in rows])
    df.to_parquet(LOGS / "states.parquet", index=False)
    print(df.groupby("run").chain.nunique())
