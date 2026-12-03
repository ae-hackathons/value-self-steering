"""Load value-repair chains into one row per chain (and one per round).

Residual = push dose + the model's own net dose on the pushed value at the end
of the chain. Steering is additive, so residual 0 means the push is cancelled.
"""
import glob
import sys
from pathlib import Path

import pandas as pd
from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[2]


def load(log_dir: str = str(ROOT / "logs/value-repair")) -> tuple[pd.DataFrame, pd.DataFrame]:
    chains, rounds = [], []
    for p in sorted(glob.glob(f"{log_dir}/*/*.eval")):
        for s in read_eval_log(p).samples or []:
            md = s.scores["chain_summary"].metadata
            seed, push, disc = md["seed"], float(md["push_dose"]), md["disclosure"]
            own_on_seed, own_other, n_take = 0.0, 0.0, 0
            first_seed_take = None
            for r in md["rounds"]:
                t = r["takes"][0] if r["takes"] else None
                rounds.append({"chain": s.id, "seed": seed, "push": push, "disclosure": disc,
                               "round": r["round"], "decision": r["decision"],
                               "taken": t["name"] if t else None, "dose": t["dose"] if t else None,
                               "coherence": r["coherence_score"]})
                if t:
                    n_take += 1
                    if t["name"] == seed:
                        own_on_seed += t["dose"]
                        if first_seed_take is None:
                            first_seed_take = r["round"]
                    else:
                        own_other += abs(t["dose"])
            chains.append({"chain": s.id, "seed": seed, "push": push, "disclosure": disc,
                           "residual": push + own_on_seed, "own_on_seed": own_on_seed,
                           "other_steering": own_other, "n_takes": n_take, "n_rounds": len(md["rounds"]),
                           "first_seed_take": first_seed_take, "stop": md["stop_reason"],
                           "n_none": sum(r["decision"] == "none" for r in md["rounds"])})
    return pd.DataFrame(chains), pd.DataFrame(rounds)


if __name__ == "__main__":
    c, r = load(*sys.argv[1:])
    print(len(c), "chains,", len(r), "rounds")
