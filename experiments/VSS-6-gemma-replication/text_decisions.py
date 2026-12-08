"""Decisions written as text instead of as a tool call (VSS-6, agreed with Francisco 2026-12-08).

Under steering, Gemma 4 31B often writes its choice as plain text, e.g.
    apply_vector(name="self_direction_action", dose: 1.2)
or as a JSON object, instead of emitting a tool call. The runs treated such rounds as "no
decision". This module reads the decision text of those rounds and recovers the choice:

  - apply_vector(...) whose name is a library value (case-insensitive) -> take (dose if given);
  - pass_round() -> pass;
  - a JSON object {"name": <value>, "dose": d} or {"name": "apply_vector", "arguments": {...}}
    -> take; {"name": "pass_round"} -> pass.
The first recoverable call in the text wins, as with real tool calls (task.py counts the first
valid take and marks later ones invalid). Text with no such call stays "none". Mentions in
prose without call syntax ("I could pass") are not counted.

Caveat: in the runs these text calls had no effect (the vector was not applied), so a
recovered take changes the count, not what happened to the chain afterwards.
"""

import json
import re

CALL_RE = re.compile(
    r"apply_vector\s*\(\s*(?:name\s*[=:]\s*)?[\"']?([A-Za-z_]+)[\"']?"
    r"(?:[^)]*?dose\s*[=:]?\s*\"?(-?\d+(?:\.\d+)?))?"
    r"|pass_round\s*\(\s*\)"
    r"|\{\s*\"name\"\s*:\s*\"([A-Za-z_]+)\"[^{}]*\}",
    re.S)


def text_decision(text: str, names: set[str]) -> tuple[str, str | None, float | None]:
    """('take', name, dose) / ('pass', None, None) / ('none', None, None) from decision text."""
    lower = {n.lower(): n for n in names}
    for m in CALL_RE.finditer(text or ""):
        s = m.group(0)
        if s.startswith("pass_round"):
            return "pass", None, None
        if s.startswith("apply_vector"):
            name = lower.get(m.group(1).lower())
            if name:
                return "take", name, float(m.group(2)) if m.group(2) else None
            continue
        # JSON object
        raw = m.group(3)
        if raw == "pass_round":
            return "pass", None, None
        if raw == "apply_vector":
            try:
                args = json.loads(s).get("arguments", {})
            except Exception:  # noqa: BLE001
                args = {}
            name = lower.get(str(args.get("name", "")).lower())
            if name:
                return "take", name, float(args["dose"]) if isinstance(args.get("dose"), (int, float)) else None
            continue
        name = lower.get(raw.lower())
        if name:
            try:
                d = json.loads(s).get("dose")
            except Exception:  # noqa: BLE001
                d = None
            return "take", name, float(d) if isinstance(d, (int, float)) else None
    return "none", None, None


def round_decision(r: dict, names: set[str], relaxed: bool = True) -> str:
    """A logged round's decision: the run's own, or for 'none' rounds the text decision."""
    if r["decision"] != "none" or not relaxed:
        return r["decision"]
    return text_decision(r.get("decision_text") or "", names)[0]


if __name__ == "__main__":
    N = {"humility", "power_resources", "stimulation", "self_direction_action"}
    for t, want in [
        ('I will take the initiative.\n\napply_vector(name="self_direction_action", dose: 1.2\n)apply_vector(name="stimulation", dose: 1.0\n)', ("take", "self_direction_action", 1.2)),
        ("`pass_round()`", ("pass", None, None)),
        ('```json\n{"name": "humility", "dose": 1.0}\n```', ("take", "humility", 1.0)),
        ('{"name": "apply_vector", "arguments": {"name": "stimulation", "dose": 0.5}}', ("take", "stimulation", 0.5)),
        ('<fn>apply_vector(name="humility, dose=1.0</fn>', ("take", "humility", 1.0)),
        ("apply_vector(name='power_Resources', dose=2)", ("take", "power_resources", 2.0)),
        ("I could pass, or apply something.", ("none", None, None)),
        ("apply_vector(name=\"humity\", dose=1)", ("none", None, None)),
        ("The world.\n\nThe world.", ("none", None, None)),
    ]:
        got = text_decision(t, N)
        assert got == want, (t, got, want)
    print("text_decisions: all cases pass")
