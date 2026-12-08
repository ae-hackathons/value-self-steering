"""Write per-value calibrated scales into the Gemma value library, so that a model-facing
dose of 1.0 lands at the validated sweet spot (identifiable, still coherent).

Same rule as Qwen (experiments/schwartz-value-vectors/summarize_validation.py, whose table
calibrate_library.py there was copied from): per value, among the validation doses with mean
coherence >= 3.5, take the one with the best top-3 identification, then top-1, then the
lowest dose. Here it is applied to the validation parquet directly instead of by hand.
Values with no usable dose get the lowest dose tried, flagged.

    .venv-local/bin/python experiments/VSS-6-gemma-replication/calibrate_library.py \
        logs/VSS-6/validation_results.parquet
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
LIB = HERE / "library_values_gemma_4_31b_it.pt"
MIN_COHERENCE = 3.5

p = argparse.ArgumentParser()
p.add_argument("results", type=Path)
p.add_argument("--dry-run", action="store_true")
a = p.parse_args()

df = pd.read_parquet(a.results)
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

if a.dry_run:
    sys.exit()
saved = torch.load(LIB, weights_only=False)
assert set(scales) == set(saved["emotion_vectors"]), "scale table must cover every value"
saved["default_scales"] = scales
saved["calibration"] = {"source": str(a.results), "rule": f"best top-3 at coherence >= {MIN_COHERENCE}"}
torch.save(saved, LIB)
print(f"wrote default_scales for {len(scales)} values into {LIB.name}")
