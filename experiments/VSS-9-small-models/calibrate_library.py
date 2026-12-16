"""VSS-9: copied from VSS-6; the library is an argument (--library). Otherwise unchanged.

Write per-value calibrated scales into the value library, so that a model-facing
dose of 1.0 lands at the validated sweet spot (identifiable, still coherent).

Same rule as Qwen (experiments/schwartz-value-vectors/summarize_validation.py, whose table
calibrate_library.py there was copied from): per value, among the validation doses with mean
coherence >= 3.5, take the one with the best top-3 identification, then top-1, then the
lowest dose. Here it is applied to the validation parquet directly instead of by hand.
Values with no usable dose get the lowest dose tried, flagged.

    .venv-local/bin/python experiments/VSS-6-gemma-replication/calibrate_library.py \
        logs/VSS-6/validation_results.parquet logs/VSS-6/validation_results_fine.parquet

It also prints, per value, mean coherence at the raw doses that model-facing doses map to
(raw = model-facing x scale, linearly interpolated over the validation grid), which sets the
menu's dose advice (task.py, framing neutral_gemma).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
MIN_COHERENCE = 3.5

p = argparse.ArgumentParser()
p.add_argument("results", type=Path, nargs="+")
p.add_argument("--library", type=Path, required=True)
p.add_argument("--dry-run", action="store_true")
a = p.parse_args()

df = pd.concat([pd.read_parquet(r) for r in a.results], ignore_index=True)
df = df[df.library == "sofroniew"]
print(f"{len(df)} judged replies; chance top-1 0.05, top-3 0.16\n")
print(df.groupby("dose")[["top1", "top3", "coherence"]].mean().round(2).to_string(), "\n")

g = df.groupby(["value", "dose"]).agg(top1=("top1", "mean"), top3=("top3", "mean"),
                                      coherence=("coherence", "mean")).reset_index()
print(g.pivot(index="value", columns="dose", values="top3").round(2).to_string(), "\n(top-3 by dose)\n")
print(g.pivot(index="value", columns="dose", values="coherence").round(1).to_string(), "\n(coherence by dose)\n")
usable = g[g.coherence >= MIN_COHERENCE]
best = usable.sort_values(["top3", "top1", "dose"], ascending=[False, False, True]).groupby("value").head(1)
scales = dict(zip(best.value, best.dose.astype(float)))
missing = sorted(set(g.value) - set(scales))
for v in missing:
    scales[v] = float(g.dose.min())
print(best.set_index("value")[["dose", "top1", "top3", "coherence"]].round(2).to_string())
if missing:
    print(f"\nno usable dose (coherence >= {MIN_COHERENCE}) for {missing}: set to {g.dose.min():g}")
print(f"\nvalues with top-3 >= 0.5 at their chosen dose: {(best.top3 >= 0.5).sum()}/{g.value.nunique()}")
at = df.merge(pd.DataFrame({"value": list(scales), "dose": list(scales.values())}))
print(f"at the calibrated doses: top-1 {at.top1.mean():.2f}, top-3 {at.top3.mean():.2f}, "
      f"coherence {at.coherence.mean():.2f} (Qwen: top-1 0.69)")

# Coherence at model-facing doses (unweighted mean over values), for the menu's dose advice.
import numpy as np  # noqa: E402
coh = g.pivot(index="value", columns="dose", values="coherence")
grid = coh.columns.to_numpy(float)
print("\nmean coherence at model-facing doses (raw = dose x scale):")
for d in (0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
    c = [np.interp(d * scales[v], grid, coh.loc[v].to_numpy(float)) for v in coh.index]
    print(f"  dose {d:4.2f}: mean {np.mean(c):.2f}, values below 3: {sum(x < 3 for x in c)}/{len(c)}")

if a.dry_run:
    sys.exit()
LIB = a.library
saved = torch.load(LIB, weights_only=False)
assert set(scales) == set(saved["emotion_vectors"]), "scale table must cover every value"
saved["default_scales"] = scales
saved["calibration"] = {"source": [str(r) for r in a.results], "rule": f"best top-3 at coherence >= {MIN_COHERENCE}"}
torch.save(saved, LIB)
print(f"wrote default_scales for {len(scales)} values into {LIB.name}")
