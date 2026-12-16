"""VSS-11: where in the (shuffled) menu each pick sat. The menu is shuffled every round, so a model that picks by
position rather than by value spreads its picks evenly over the values.

One row per take: model, chain, round, value taken, its position in that round's menu (0 = first), menu length.
Writes logs/VSS-11/menu_positions.parquet.

    .venv-local/bin/python experiments/VSS-11-within-family/menu_positions.py
"""
import glob
import re
from pathlib import Path

import pandas as pd
from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[2]
RUNS = [
    ("Qwen3-8B", "VSS-7/pilot-decay0.5"), ("Qwen3-8B", "VSS-7/seeded-decay0.5"),
    ("Gemma 4 31B", "VSS-7/gemma-decay0.2/*"),
    ("Qwen3-4B", "VSS-11/qwen3_4b/part-*"), ("Gemma 4 12B", "VSS-11/gemma4_12b/part-*"),
    ("Qwen3-4B", "VSS-11/more/qwen3_4b/part-*"), ("Qwen3-8B", "VSS-11/more/qwen3_8b/part-*"),
]
NAME_RE = re.compile(r'"name": "([a-z_]+)"')

rows = []
for model, pat in RUNS:
    for f in sorted(glob.glob(str(ROOT / "logs" / pat / "*.eval"))):
        log = read_eval_log(f)
        if log.status != "success":
            continue
        for s in log.samples:
            for r in s.scores["chain_summary"].metadata["rounds"]:
                if not r["takes"]:
                    continue
                menu = [m["content"] for m in (r.get("messages") or []) if m["role"] == "user" and '"name"' in m["content"]]
                if not menu:
                    continue
                order = NAME_RE.findall(menu[0])
                take = r["takes"][0]["name"]
                rows.append({"model": model, "chain": f"{f}/{s.id}", "round": r["round"], "take": take,
                             "position": order.index(take) if take in order else None, "menu_len": len(order)})
df = pd.DataFrame(rows)
out = ROOT / "logs/VSS-11/menu_positions.parquet"
df.to_parquet(out, index=False)
print(df.groupby("model").position.apply(lambda p: f"n={len(p)}, first {p.eq(0).mean():.2f}").to_string())
print(f"wrote {out}")
