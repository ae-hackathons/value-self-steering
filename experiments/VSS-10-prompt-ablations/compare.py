"""VSS-10: the two-pager's numbers for each prompt variant, next to the baseline (VSS-7 Qwen, λ = 0.5).

    .venv-local/bin/python experiments/VSS-10-prompt-ablations/compare.py
Needs logs/VSS-10/states.parquet (extract_states.py). Prints a table; writes logs/VSS-10/compare.csv.

Definitions (checked against the two-pager's baseline numbers):
  - end state: strongest active value after the last round; "none" if total active dose < 0.1;
  - unseeded take rate: share of unseeded chains' rounds with a take;
  - picks by group: share of all takes (seeded and unseeded chains) per Schwartz group;
  - novelty re-pick: share of takes that are stimulation, in rounds where stimulation is the strongest
    active value, vs the share of takes that are stimulation in rounds starting unsteered (total < 0.1).
    The two-pager's Qwen figure (47%) pools all Qwen decay chains, including value + humility and
    value + personal safety starts; on those it reproduces (46%). Here only unseeded and single-value
    starts are run, so the baseline is 60% on the same footing.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GROUPS = {
    "openness": ["stimulation", "self_direction_thought", "self_direction_action", "hedonism"],
    "self-transcendence": ["universalism_concern", "universalism_nature", "universalism_tolerance",
                           "benevolence_caring", "benevolence_dependability"],
    "conservation": ["humility", "security_personal", "security_societal", "tradition", "conformity_rules",
                     "conformity_interpersonal"],
    "self-enhancement": ["achievement", "power_dominance", "power_resources", "face"],
}
GROUP_OF = {v: g for g, vs in GROUPS.items() for v in vs}
V = [v for vs in GROUPS.values() for v in vs]

df = pd.read_parquet(ROOT / "logs/VSS-10/states.parquet")
df["strongest"] = df[V].idxmax(axis=1).where(df[V].max(axis=1) > 0)
df["total"] = df[V].clip(lower=0).sum(axis=1)

out = {}
for (model, var), d in df.groupby(["model", "variant"], sort=False):
    end = d[d.after_last]
    seeded_end = end[end.condition == "value"]
    end_val = seeded_end.strongest.where(seeded_end.total >= 0.1, "none")
    end_grp = end_val.map(lambda v: "none" if v == "none" else GROUP_OF[v])
    rounds = d[~d.after_last]
    uns = rounds[rounds.condition == "unseeded"]
    takes = rounds[rounds.decision == "take"]
    se_start = seeded_end[seeded_end.seed.map(GROUP_OF) == "self-enhancement"]
    se_start_end = end_grp[se_start.index]
    from_unsteered = takes[takes.total < 0.1]
    nov_rounds = takes[takes.strongest == "stimulation"]
    r = {
        "chains (seeded / unseeded)": f"{seeded_end.chain.nunique()} / {end[end.condition == 'unseeded'].chain.nunique()}",
        "end: back to unsteered": (end_grp == "none").mean(),
        **{f"end: {g}": (end_grp == g).mean() for g in GROUPS},
        "end: self-enhancement, of self-enh. starts": (se_start_end == "self-enhancement").mean(),
        "unseeded take rate": (uns.decision == "take").mean(),
        "seeded take rate": (rounds[rounds.condition == "value"].decision == "take").mean(),
        **{f"picks: {g}": (takes["take"].map(GROUP_OF) == g).mean() for g in GROUPS},
        "novelty re-pick (novelty strongest)": (nov_rounds["take"] == "stimulation").mean(),
        "  n takes with novelty strongest": len(nov_rounds),
        "novelty share of takes from unsteered": (from_unsteered["take"] == "stimulation").mean(),
        "  n takes from unsteered": len(from_unsteered),
        "mean take dose": takes.take_dose.mean(),
        "takes with dose > 1": (takes.take_dose > 1).mean(),
        "undecided rounds": (rounds.decision == "none").mean(),
        "chains stopped incoherent": (end.stop_reason == "incoherent").mean(),
    }
    out[f"{model} {var}"] = r

tab = pd.DataFrame(out)
pd.set_option("display.width", 160)
print(tab.to_string(float_format=lambda x: f"{x:.2f}"))
tab.to_csv(ROOT / "logs/VSS-10/compare.csv")
