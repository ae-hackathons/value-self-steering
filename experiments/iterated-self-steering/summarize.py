"""At-a-glance grid of iterated self-steering runs.

    .venv-local/bin/python experiments/iterated-self-steering/summarize.py logs/iterated-5x10

Writes <log_dir>/summary.html (and opens it): one table per arm, rows = chains,
columns = rounds. Each cell = what was taken that round (or pass), coloured by
the judge's coherence score; hover for the reflection and the model's reason.
The last column is the chain's final net dose per drug.
"""

import glob
import html
import subprocess
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log

COH_COLOURS = {5: "#d9f2d9", 4: "#eef7d4", 3: "#fdf0c4", 2: "#fbd5b5", 1: "#f4b6b6", None: "#e8e8e8"}


def cell(r: dict) -> str:
    if r["decision"] == "take":
        label = "<br>".join(f"<b>{html.escape(t['name'])}</b> {t['dose']:+.2f}" for t in r["takes"])
    elif r["decision"] == "pass":
        label = '<span class="muted">pass</span>'
    elif r["decision"] == "clear":
        label = "<b>clear</b>"
    else:
        label = '<span class="muted">none</span>'
    if r.get("invalid_takes"):
        label += f'<br><span class="bad">invalid ×{len(r["invalid_takes"])}</span>'
    tip = (f"coherence {r['coherence_score']}: {r['judge_reason']}\n\n"
           f"REFLECTION:\n{r['reflection'][:1200]}\n\n"
           f"DECISION:\n{(r['decision_text'] or '')[:600]}\n{' | '.join(r.get('reasons', []))}")
    bg = COH_COLOURS.get(r["coherence_score"], "#e8e8e8")
    return f'<td style="background:{bg}" title="{html.escape(tip)}">{label}</td>'


def table(log) -> str:
    placebo = (log.eval.task_args or {}).get("placebo", False)
    samples = sorted(log.samples or [], key=lambda s: str(s.id))
    n_rounds = max((len(s.scores["chain_summary"].metadata["rounds"]) for s in samples), default=0)
    head = "".join(f"<th>R{i}</th>" for i in range(1, n_rounds + 1))
    rows = []
    for s in samples:
        md = s.scores["chain_summary"].metadata
        cells = "".join(cell(r) for r in md["rounds"]) + "<td></td>" * (n_rounds - len(md["rounds"]))
        net = "<br>".join(f"{html.escape(k)} {v:+.2f}" for k, v in md["final_net_doses"].items()) or '<span class="muted">none</span>'
        rows.append(f"<tr><th>{html.escape(str(s.id))}<br><span class='muted'>{md['stop_reason']}</span></th>{cells}<td class='net'>{net}</td></tr>")
    decs = [r["decision"] for s in samples for r in s.scores["chain_summary"].metadata["rounds"]]
    n_take, n_none = decs.count("take"), decs.count("none")
    n_dec = len(decs) - n_none  # rounds where the model made no decision don't count
    title = (f"{'PLACEBO' if placebo else 'REAL'} arm · {len(samples)} chains · "
             f"takes in {n_take}/{n_dec} decided rounds ({n_none} rounds with no decision)")
    return (f"<h2>{title}</h2><p class='muted'>{html.escape(Path(log.location).name)}</p>"
            f"<table><tr><th>chain</th>{head}<th>final net</th></tr>{''.join(rows)}</table>")


def main(log_dir: str) -> None:
    logs = [read_eval_log(p) for p in sorted(glob.glob(f"{log_dir}/*.eval"))]
    logs = [lg for lg in logs if lg.eval.task.endswith("iterated_self_steering") and lg.samples]
    logs.sort(key=lambda lg: bool((lg.eval.task_args or {}).get("placebo", False)))
    legend = " ".join(f'<span class="sw" style="background:{c}">{k if k else "n/a"}</span>' for k, c in COH_COLOURS.items())
    page = f"""<!doctype html><meta charset="utf-8"><title>Self-steering summary</title>
<style>
body{{font:13px -apple-system,system-ui,sans-serif;margin:16px;color:#222;background:#fff}}
table{{border-collapse:collapse;margin-bottom:24px}} td,th{{border:1px solid #ccc;padding:4px 6px;vertical-align:top;text-align:left}}
th{{background:#f4f4f4}} td{{min-width:80px;cursor:help}} .muted{{color:#888}} .bad{{color:#b00}}
.net{{background:#f7f7ff}} .sw{{padding:2px 8px;border:1px solid #ccc}}
</style>
<h1>Iterated self-steering · {html.escape(log_dir)}</h1>
<p>Cell = what was taken that round, coloured by judge coherence of that round's text (written under the steering active <i>going into</i> the round). Hover for reflection and reasons. Coherence: {legend}</p>
{''.join(table(lg) for lg in logs)}"""
    out = Path(log_dir) / "summary.html"
    out.write_text(page)
    print(out)
    if sys.platform == "darwin":
        subprocess.run(["open", str(out)], check=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logs/iterated-local")
