"""Analyse a seeded run while it is still going.

Finished chains come from the .eval log (exact round records). Running chains
are rebuilt from Inspect's live sample buffer: per chain, events in order; each
round ends with the coherence-judge call (Haiku, or the Sonnet fallback) whose
reply contains "SCORE: n"; the round's decision is the tool call(s) made before
it (a successful apply_vector -> take, pass_round -> pass, else none). Events
are logged twice in the buffer (pending + final), so they are de-duplicated by
uuid. Then runs analyze_seeded.analyze() on the combined table.

    .venv-local/bin/python experiments/iterated-self-steering/partial_seeded.py logs/seeded-values-19x5-v2
"""

import glob
import json
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_seeded import analyze, load  # noqa: E402

BUFFER = Path.home() / "Library/Application Support/inspect_ai/samplebuffer"


def judge_text(con, ev: dict) -> str:
    content = (((ev.get("output") or {}).get("choices") or [{}])[0].get("message") or {}).get("content")
    if isinstance(content, list):
        content = " ".join(c.get("text", "") for c in content if c.get("type") == "text")
    content = content or ""
    for h in re.findall(r"attachment://([0-9a-f]+)", content):
        row = con.execute("select content from attachments where hash=?", (h,)).fetchone()
        if row:
            content = content.replace(f"attachment://{h}", row[0])
    return content


def from_buffer(eval_path: Path, done: set[str]) -> pd.DataFrame:
    dbs = list(BUFFER.glob(f"*/{eval_path.name}.*.db"))
    if not dbs:
        return pd.DataFrame()
    con = sqlite3.connect(f"file:{dbs[0]}?mode=ro", uri=True)
    rows, seen = [], set()
    state: dict[str, dict] = {}
    for sid, data in con.execute("select sample_id, data from events order by id"):
        if sid in done:
            continue
        ev = json.loads(data)
        if ev.get("pending") or ev.get("uuid") in seen:
            continue
        seen.add(ev.get("uuid"))
        st = state.setdefault(sid, {"round": 0, "takes": [], "pass": False})
        if ev.get("event") == "tool":
            if ev.get("function") == "apply_vector" and not str(ev.get("result", "")).startswith("ERROR") and not st["takes"]:
                st["takes"].append(ev.get("arguments", {}))
            elif ev.get("function") == "pass_round":
                st["pass"] = True
        elif ev.get("event") == "model" and str(ev.get("model", "")).startswith("anthropic/"):
            m = re.search(r"SCORE:\s*([1-5])", judge_text(con, ev))
            if not m:
                continue  # failed judge attempt; the retry/fallback closes the round
            st["round"] += 1
            t = st["takes"][0] if st["takes"] else None
            seed = sid.split("-", 1)[1].rsplit("-", 1)[0] if sid.startswith("seed-") else "unseeded"
            rows.append({"chain": sid, "seed": seed, "round": st["round"],
                         "decision": "take" if t else ("pass" if st["pass"] else "none"),
                         "taken": t["name"] if t else None, "dose": t.get("dose") if t else None,
                         "coherence": int(m.group(1)), "stop": "running"})
            st["takes"], st["pass"] = [], False
    return pd.DataFrame(rows)


def main(log_dir: str) -> None:
    eval_path = Path(glob.glob(f"{log_dir}/*.eval")[0])
    finished = load(log_dir)
    done = set(finished.chain) if not finished.empty else set()
    running = from_buffer(eval_path, done)
    df = pd.concat([finished, running], ignore_index=True)
    per_chain = df.groupby("chain")["round"].max()
    print(f"finished chains: {len(done)} | running chains: {running.chain.nunique() if not running.empty else 0} | "
          f"rounds so far per chain: min {per_chain.min()}, median {per_chain.median():.0f}, max {per_chain.max()}")
    analyze(df, Path(log_dir), tag="partial")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logs/seeded-values-19x5-v2")
