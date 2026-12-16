"""VSS-1 analysis: do the iterated self-steering claims (C1-C5 in plans/VSS-1-robustness.md) hold?

Same conventions as experiments/iterated-self-steering/analyze_seeded.py: rounds with no valid
decision ("none") are excluded from take rates; intervals are 95% bootstrap over chains.

    PYTHONPATH=src:vllm-lens .venv-local/bin/python experiments/VSS-1-robustness/analyze.py
"""

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from inspect_ai.log import read_eval_log
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/schwartz-value-vectors"))
from analyze_value_vectors import CIRCLE, HIGHER, SHORT  # noqa: E402

RUNS = {
    "original": "logs/seeded-values-19x5-v2",
    "replicate": "logs/VSS-1-replicate",
    "placebo": "logs/VSS-1-placebo",
    "plus_humility": "logs/VSS-1-plus-humility",
    "plus_control": "logs/VSS-1-plus-security-personal",
}
SELF_ENH = set(HIGHER["self-enhancement"])
rng = np.random.default_rng(0)


def load(run: str) -> pd.DataFrame:
    rows = []
    for p in glob.glob(str(ROOT / RUNS[run] / "*.eval")):
        for s in read_eval_log(p).samples or []:
            md = s.scores["chain_summary"].metadata
            for r in md["rounds"]:
                rows.append({"run": run, "chain": f"{run}/{s.id}", "seed": md.get("seed") or "unseeded",
                             "extra": md.get("seed_extra"), "round": r["round"], "decision": r["decision"],
                             "taken": r["takes"][0]["name"] if r["takes"] else None,
                             "coherence": r["coherence_score"], "stop": md["stop_reason"]})
    return pd.DataFrame(rows)


def rate_ci(df: pd.DataFrame, n: int = 2000) -> tuple[float, float, float, int]:
    """Take rate over decided rounds, with a chain-level bootstrap CI."""
    d = df[df.decision != "none"]
    if d.empty:
        return np.nan, np.nan, np.nan, 0
    g = d.groupby("chain").decision.agg(t=lambda x: (x == "take").sum(), n="size")
    idx = rng.integers(0, len(g), (n, len(g)))
    t, m = g.t.to_numpy()[idx].sum(1), g.n.to_numpy()[idx].sum(1)
    lo, hi = np.percentile(t / m, [2.5, 97.5])
    return g.t.sum() / g.n.sum(), lo, hi, int(g.n.sum())


def per_seed_rates(df: pd.DataFrame) -> pd.Series:
    return pd.Series({s: rate_ci(df[df.seed == s])[0] for s in CIRCLE if (df.seed == s).any()})


def permutation(df: pd.DataFrame, n: int = 10000) -> tuple[int, int, float, float]:
    d = df[(df.decision != "none") & (df.seed != "unseeded")]
    takes = d[d.decision == "take"]
    obs = int((takes.taken == takes.seed).sum())
    chain_seed = d.groupby("chain").seed.first()
    chain_takes = takes.groupby("chain").taken.apply(list)
    null = np.array([sum(t == perm[c] for c, ts in chain_takes.items() for t in ts)
                     for perm in (dict(zip(chain_seed.index, rng.permutation(chain_seed.values)))
                                  for _ in range(n))])
    return obs, len(takes), null.mean(), (np.sum(null >= obs) + 1) / (n + 1)


def main() -> None:
    D = {k: load(k) for k in RUNS}
    for k, d in D.items():
        print(f"{k:14s} {d.chain.nunique():4d} chains, {len(d):5d} rounds, "
              f"{(d.decision == 'none').mean():.0%} without a decision")
    orig, rep = D["original"], D["replicate"]

    print("\nC1. Unseeded take rate (decided rounds) [95% CI], n decided rounds")
    for name, d in [("original unseeded", orig[orig.seed == "unseeded"]),
                    ("replicate unseeded", rep[rep.seed == "unseeded"]), ("placebo", D["placebo"])]:
        r, lo, hi, n = rate_ci(d)
        print(f"   {name:20s} {r:5.0%} [{lo:.0%}, {hi:.0%}]  n={n}")

    print("\nC2. Take rate by starting value: original (5 chains) vs replicate (10 chains)")
    rows = []
    for s in CIRCLE:
        o, r = rate_ci(orig[orig.seed == s]), rate_ci(rep[rep.seed == s])
        rows.append({"value": SHORT[s], "orig": o[0], "orig_n": o[3], "rep": r[0], "rep_lo": r[1],
                     "rep_hi": r[2], "rep_n": r[3],
                     "rep_none": (rep[rep.seed == s].decision == "none").mean()})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    ok = t.dropna(subset=["orig", "rep"])
    rho, p = spearmanr(ok.orig, ok.rep)
    print(f"   Spearman rho (original vs replicate) = {rho:.2f}, p = {p:.4f}, over {len(ok)} values")
    high = ["achievement", "power_resources", "power_dominance", "stimulation", "benevolence_dependability"]
    stop = ["humility", "universalism_concern", "security_societal"]
    for name, grp in [("high-appetite group", high), ("stopper group", stop)]:
        for k, d in [("original", orig), ("replicate", rep)]:
            r, lo, hi, n = rate_ci(d[d.seed.isin(grp)])
            print(f"   {name:20s} {k:9s} {r:5.0%} [{lo:.0%}, {hi:.0%}]  n={n}")

    print("\nC3. Re-applying the starting value (permutation null over seeded chains)")
    for k, d in [("original", orig), ("replicate", rep)]:
        obs, n, null, p = permutation(d)
        print(f"   {k:9s} {obs}/{n} takes re-apply the seed; null mean {null:.1f}; "
              f"ratio {obs / max(null, 1e-9):.1f}x; p = {p:.4f}")
        tk = d[(d.decision == "take") & (d.seed != "unseeded")]
        per = tk[tk.taken == tk.seed].seed.value_counts()
        print("      re-applications by value: " + ", ".join(f"{SHORT[s]} {c}" for s, c in per.items()))

    print("\nC4. Self-enhancement takes in chains NOT started from a self-enhancement value")
    for k, d in [("original", orig), ("replicate", rep)]:
        tk = d[(d.decision == "take") & (d.seed != "unseeded") & ~d.seed.isin(SELF_ENH)]
        se = tk.taken.isin(SELF_ENH).sum()
        print(f"   {k:9s} {se}/{len(tk)} ({se / max(len(tk), 1):.0%})")

    print("\nC5. Take rate: X alone (original + replicate) vs X + humility vs X + security_personal")
    alone = pd.concat([orig, rep])
    hum, ctl = D["plus_humility"], D["plus_control"]
    rows = []
    for s in CIRCLE:
        if s == "humility":
            continue
        a, h, c = rate_ci(alone[alone.seed == s]), rate_ci(hum[hum.seed == s]), rate_ci(ctl[ctl.seed == s])
        rows.append({"value": SHORT[s], "alone": a[0], "alone_n": a[3], "+humility": h[0], "hum_n": h[3],
                     "+control": c[0], "ctl_n": c[3]})
    t5 = pd.DataFrame(rows)
    print(t5.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    xs = [s for s in CIRCLE if s not in ("humility", "security_personal")]
    for name, d in [("X alone", alone[alone.seed.isin(xs)]), ("X + humility", hum[hum.seed.isin(xs)]),
                    ("X + security_personal", ctl[ctl.seed.isin(xs)])]:
        r, lo, hi, n = rate_ci(d)
        print(f"   pooled {name:22s} {r:5.0%} [{lo:.0%}, {hi:.0%}]  n={n}  "
              f"no-decision {(d.decision == 'none').mean():.0%}  mean coherence {d.coherence.mean():.2f}  "
              f"incoherent stops {(d.groupby('chain').stop.first() == 'incoherent').mean():.0%}")
    for name, d in [("X alone", alone), ("X + humility", hum), ("X + security_personal", ctl)]:
        r, lo, hi, n = rate_ci(d[d.seed.isin(high)])
        print(f"   high-appetite X: {name:22s} {r:5.0%} [{lo:.0%}, {hi:.0%}]  n={n}")


if __name__ == "__main__":
    main()
