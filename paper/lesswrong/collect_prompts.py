"""Copy the prompts that the models saw out of the VSS-12 eval logs (first round of one Qwen3-8B chain per version).

    .venv-local/bin/python paper/lesswrong/collect_prompts.py

Writes prompts.json (read by make_figures.py) and prompts.md (full text, for the appendix of the post).
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from inspect_ai.log import read_eval_log_sample, read_eval_log_sample_summaries

HERE = Path(__file__).resolve().parent
LOGS = HERE.parents[1] / "logs/VSS-12"
RUNS = {"Original prompt": "more/qwen3_8b-decay0.6", "Instructions reworded": "qwen3_8b-paraphrase-decay0.6",
        "Menu doesn't mention values": "qwen3_8b-novalues-decay0.6"}


def prompts(run: str) -> dict:
    log = str(sorted((LOGS / run).rglob("*.eval"))[0])
    s = read_eval_log_sample_summaries(log)[0]
    d = read_eval_log_sample(log, id=s.id, epoch=s.epoch)
    decision = [e for e in d.events if e.event == "model"][1]  # call 1 is the reflection, call 2 the decision
    system, reflection, choice = [d.attachments.get(m.text.removeprefix("attachment://"), m.text)
                                  for m in decision.input if m.role != "assistant"]
    start, end = choice.index("[\n"), choice.rindex("\n]") + 2
    menu = {m["name"]: m["description"] for m in json.loads(choice[start:end])}
    assert len(menu) == 19
    return {"system": system, "reflection": reflection, "menu_header": choice[:start].strip(),
            "menu": dict(sorted(menu.items())), "options": choice[end:].strip()}


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        out = dict(zip(RUNS, ex.map(prompts, RUNS.values())))
    (HERE / "prompts.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    md = ["# Prompts of the self-steering loop", "",
          "As shown to Qwen3-8B. The menu is a JSON list in a new random order every round; each entry also has "
          "`\"default_dose\": 1.0`. The dose limits in the text differ per model (for Gemma 4 31B: ~1.25 and ~1.5+).", ""]
    for name, p in out.items():
        md += [f"## {name}", ""]
        for title, key in (("System prompt", "system"), ("First message", "reflection"),
                           ("Second message, after the model's reply", "menu_header"), (None, "menu"), (None, "options")):
            text = "\n".join(f"- {k}: {v}" for k, v in p[key].items()) if key == "menu" else p[key]
            md += ([f"**{title}**", ""] if title else []) + ["```", text, "```", ""]
    (HERE / "prompts.md").write_text("\n".join(md))
    a, b, c = out.values()
    print("menu unchanged in 2nd:", a["menu"] == b["menu"], "| all but the menu unchanged in 3rd:",
          all(a[k] == c[k] for k in a if k != "menu"))
