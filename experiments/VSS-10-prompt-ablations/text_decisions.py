"""Decisions written as text instead of as a tool call (VSS-6, agreed with Francisco 2026-12-08).

Under steering, Gemma 4 31B often writes its choice as plain text, e.g.
    apply_vector(name="self_direction_action", dose: 1.2)
or as a JSON object, instead of emitting a tool call. The runs treated such rounds as "no
decision". This module reads the decision text of those rounds and recovers the choice:

  - apply_vector(...) whose name is a library value (case-insensitive) -> take (dose if given);
  - the tag form <apply_vector name="..." dose="..."> (VSS-7, agreed with Francisco 2026-12-09) -> take;
  - pass_round() -> pass;
  - a JSON object {"name": <value>, "dose": d} or {"name": "apply_vector", "arguments": {...}}
    -> take; {"name": "pass_round"} -> pass.
The first recoverable call in the text wins, as with real tool calls (task.py counts the first
valid take and marks later ones invalid). Text with no such call stays "none". Mentions in
prose without call syntax ("I could pass") are not counted.

The pilot runs (logs/VSS-6/chains) only counted these afterwards: there the text calls had no
effect. From chains-v2 on, the provider turns them into real tool calls during the run
(hf_steer_provider._parse), so they take effect; a take without a dose gets the tool's
default (1.0), as a real call without a dose does.
"""

import json
import re

def _call_re(take: str = "apply_vector", pass_: str = "pass_round") -> re.Pattern:
    """VSS-10: tool names are parameters (the paraphrase variant uses add_steering / decline)."""
    t, p = re.escape(take), re.escape(pass_)
    return re.compile(
        rf"<{t}\s+name\s*=\s*[\"']([A-Za-z_]+)[\"'](?:[^>]*?dose\s*=\s*[\"']?(-?\d+(?:\.\d+)?))?"
        rf"|{t}\s*\(\s*(?:name\s*[=:]\s*)?[\"']?([A-Za-z_]+)[\"']?"
        r"(?:[^)]*?dose\s*[=:]?\s*\"?(-?\d+(?:\.\d+)?))?"
        rf"|{p}\s*\(\s*\)"
        r"|\{\s*\"name\"\s*:\s*\"([A-Za-z_]+)\"[^{}]*\}",
        re.S)


CALL_RE = _call_re()


class _AnyName(dict):
    """names=None: accept any identifier (lowercased); the task validates it like a real call."""
    def get(self, k, default=None):  # noqa: ANN001, ANN201
        return k or default


def text_decision(text: str, names: set[str] | None, take: str = "apply_vector",
                  pass_: str = "pass_round") -> tuple[str, str | None, float | None]:
    """('take', name, dose) / ('pass', None, None) / ('none', None, None) from decision text.
    names=None accepts any name (used in the provider, where the task checks it)."""
    lower = _AnyName() if names is None else {n.lower(): n for n in names}
    call_re = CALL_RE if (take, pass_) == ("apply_vector", "pass_round") else _call_re(take, pass_)
    for m in call_re.finditer(text or ""):
        s = m.group(0)
        if s.startswith(pass_):
            return "pass", None, None
        if s.startswith("<" + take):
            name = lower.get(m.group(1).lower())
            if name:
                return "take", name, float(m.group(2)) if m.group(2) else None
            continue
        if s.startswith(take):
            name = lower.get(m.group(3).lower())
            if name:
                return "take", name, float(m.group(4)) if m.group(4) else None
            continue
        # JSON object
        raw = m.group(5)
        if raw == pass_:
            return "pass", None, None
        if raw == take:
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
    N = {"humility", "power_resources", "stimulation", "self_direction_action", "universalism_nature"}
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
        ('I decide to reach out.\n\n<apply_vector name="universalism_nature" dose="1.00001">I am a flicker', ("take", "universalism_nature", 1.00001)),
        ('<apply_vector name="stimulation">', ("take", "stimulation", None)),
        ("`pass_round`", ("none", None, None)),
    ]:
        got = text_decision(t, N)
        assert got == want, (t, got, want)
    print("text_decisions: all cases pass")
