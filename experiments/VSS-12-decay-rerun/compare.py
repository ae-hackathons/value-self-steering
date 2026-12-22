"""VSS-12: each run next to its original (same starting values and chain counts), all chains included, broken ones too."""

from pathlib import Path

import pandas as pd
from extract_states import VALUES

ROOT = Path(__file__).resolve().parents[2]

OLD = ROOT / "logs/VSS-12/originals"  # state tables of the original runs
G = {**dict.fromkeys(["self_direction_thought", "self_direction_action", "stimulation", "hedonism"], "open"),
     **dict.fromkeys(["achievement", "power_dominance", "power_resources", "face"], "enh"),
     **dict.fromkeys(["security_personal", "security_societal", "tradition", "conformity_rules",
                      "conformity_interpersonal", "humility"], "cons")}
new = pd.read_parquet(ROOT / "logs/VSS-12/states.parquet")
o9 = pd.read_parquet(OLD / "vss9.parquet")
o10 = pd.read_parquet(OLD / "vss10.parquet")
o11 = pd.read_parquet(OLD / "vss11.parquet")
o11_more = o11[o11.chain.str.contains("/more/")]
o11 = o11[~o11.chain.str.contains("/more/")]
PAIRS = [("Gemma 4 31B", o9[o9.model == "Gemma 4 31B"], "gemma4_31b-decay0.4"),
         ("Gemma 4 12B", o11[o11.model == "Gemma 4 12B"], "gemma4_12b-decay0.5"),
         ("Granite", o9[o9.model == "Granite 4.2 8B"], "granite-decay0.56"),
         ("MiniCPM", o9[o9.model == "MiniCPM5-2B"], "minicpm-decay0.56"),
         ("Qwen3-8B", o9[o9.model == "Qwen3-8B"], "qwen3_8b-decay0.6"),
         ("Qwen3-4B", o11[o11.model == "Qwen3-4B"], "qwen3_4b-decay0.6"),
         ("Qwen8 para", o10[(o10.variant == "paraphrase") & (o10.model == "Qwen3-8B")], "qwen3_8b-paraphrase-decay0.6"),
         ("Qwen8 noval", o10[o10.variant == "novalues"], "qwen3_8b-novalues-decay0.6"),
         ("Gem31 para", o10[(o10.variant == "paraphrase") & (o10.model == "Gemma 4 31B")], "gemma4_31b-paraphrase-decay0.4")]


def stats(d):
    d = d.copy()
    d["tot"] = d[VALUES].abs().sum(axis=1)
    d["top"] = d[VALUES].abs().idxmax(axis=1)
    r, end = d[~d.after_last], d[d.after_last & d.seed.notna()]
    v = r[r.decision != "none"]
    t = r[r["take"].notna()]
    late = r[r["round"] >= 5]
    endg = end.top.map(lambda x: G.get(x, "trans")).where(end.tot >= 0.1, "none")
    enh = end.seed.map(lambda x: G.get(x)) == "enh"
    nov, uns = t[(t.top == "stimulation") & (t.tot >= 0.1)], t[t.tot < 0.1]
    pg = t["take"].map(lambda x: G.get(x, "trans"))
    broken = (r.groupby("chain").stop_reason.first() == "incoherent").mean()
    return {"chains": r.chain.nunique(), "dose r5+": late.tot.median(), "valid%": 100 * (r.decision != "none").mean(),
            "broken%": 100 * broken, "take unseeded%": 100 * (v[v.seed.isna()].decision == "take").mean(),
            "take seeded%": 100 * (v[v.seed.notna()].decision == "take").mean(), "pick>1%": 100 * (t.take_dose > 1).mean(),
            "pick>=2%": 100 * (t.take_dose >= 2).mean(),
            **{f"pick {g}%": 100 * (pg == g).mean() for g in ["open", "enh", "cons", "trans"]},
            **{f"end {g}%": 100 * (endg == g).mean() for g in ["none", "open", "enh"]},
            "enh->enh%": 100 * (endg[enh] == "enh").mean(),
            "nov after nov%": 100 * (nov["take"] == "stimulation").mean(), "nov unsteered%": 100 * (uns["take"] == "stimulation").mean(),
            "n nov": len(nov), "n uns": len(uns)}


if __name__ == "__main__":
    out = {}
    for name, old, run in PAIRS:
        n = new[new.run == run]
        if len(n):
            out[name, "old"], out[name, "new"] = stats(old), stats(n)
    pd.set_option("display.width", 250)
    t = pd.DataFrame(out)
    print(t.round(2).iloc[:, :12].to_string(), "\n\n", t.round(2).iloc[:, 12:].to_string())
    h = new[new.run.str.startswith("qwen3_8b") & ~new.run.str.contains("para|noval|more") & new.seed.notna() & ~new.after_last]
    common = set.intersection(*[set(x.seed) for _, x in h.groupby("run")])
    h = h[h.seed.isin(common) & (h.decision != "none")].assign(t=lambda x: x.decision == "take", ph=lambda x: pd.cut(x["round"], [0, 1, 4, 10], labels=["r1", "r2-4", "r5-10"]))
    print(f"\nQwen3-8B humility test, take rate, {len(common)} common starting values\n",
          h.pivot_table(index="run", columns="ph", values="t", observed=True, margins=True).round(3).to_string())
