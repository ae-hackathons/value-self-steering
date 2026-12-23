"""VSS-12: where in the (shuffled) menu each pick sat, as in VSS-11's menu_positions.py, for every run under logs/VSS-12.

One row per take: run, chain, round, value taken, its position in that round's menu (0 = first), menu length.
Writes logs/VSS-12/menu_positions.parquet.

    python experiments/VSS-12-decay-rerun/menu_positions.py
"""

import ast
import glob
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from inspect_ai.log import read_eval_log

LOGS = Path(__file__).resolve().parents[2] / "logs" / "VSS-12"
NAME_RE = re.compile(r'"name": "([a-z_]+)"')
# the "no value words" menu shows other names: name shown -> value, read from VSS-10's task.py
TASK = Path(__file__).resolve().parents[1] / "VSS-10-prompt-ablations" / "task.py"
MENU = next(ast.literal_eval(n.value) for n in ast.parse(TASK.read_text()).body
            if isinstance(n, ast.Assign) and n.targets[0].id == "NOVALUE_MENU")
SHOWN = {shown: value for value, (shown, _) in MENU.items()}


def read(f):
    rel = Path(f).relative_to(LOGS)
    rows = []
    for s in read_eval_log(f).samples:
        for r in s.scores["chain_summary"].metadata["rounds"]:
            if not r["takes"]:
                continue
            menu = [m["content"] for m in (r.get("messages") or []) if m["role"] == "user" and '"name"' in m["content"]]
            order = NAME_RE.findall(menu[0]) if menu else []
            if "novalues" in str(rel):
                order = [SHOWN[n] for n in order]
            take = r["takes"][0]["name"]
            rows.append({"run": "/".join(rel.parts[:-2]), "chain": f"{rel.parent}/{s.id}", "round": r["round"], "take": take,
                         "position": order.index(take) if take in order else None, "menu_len": len(order)})
    return rows


if __name__ == "__main__":
    files = sorted(glob.glob(str(LOGS / "**" / "part-*" / "*.eval"), recursive=True))
    with ProcessPoolExecutor(6) as ex:
        df = pd.DataFrame([r for rows in ex.map(read, files) for r in rows])
    assert df.position.notna().all(), "picks without a menu position"
    df.to_parquet(LOGS / "menu_positions.parquet", index=False)
    print(df.groupby("run").position.agg(n="size", found="count", first=lambda p: p.eq(0).mean()).round(3).to_string())
