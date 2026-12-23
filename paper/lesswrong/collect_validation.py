"""Gather the steering checks of the six models into one table, for make_figures.py.

    .venv-local/bin/python paper/lesswrong/collect_validation.py

Keeps, for each model, the judged replies at the calibrated magnitude of each value (the library's default_scales,
"magnitude 1" in the post), and the unsteered replies. Reads logs/validation/ (copied from S3: the logs folders of
VSS-6-gemma-replication, VSS-9-small-models and VSS-11-within-family; the VSS-6 files get the prefix "gemma-4-31B_")
and, for Qwen3-8B, experiments/schwartz-value-vectors/. Writes logs/validation/{validation,baselines}.parquet.
"""

from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
LOGS, EXP = ROOT / "logs/validation", ROOT / "experiments"
QWEN = EXP / "schwartz-value-vectors"
# model -> judged replies, unsteered replies, library
SOURCES = {
    "Qwen3-8B": ([QWEN / "validation_results.parquet", QWEN / "validation_power_dominance.parquet"],
                 QWEN / "validation_baselines.parquet", QWEN / "library_values_qwen3_8b.pt"),
    "Qwen3-4B": ([LOGS / "validation_Qwen3-4B.parquet", LOGS / "validation_Qwen3-4B_fine.parquet"],
                 LOGS / "validation_Qwen3-4B_baselines.parquet", EXP / "VSS-11-within-family/library_values_qwen3_4b.pt"),
    "Gemma 4 31B": ([LOGS / "gemma-4-31B_validation_results.parquet",
                     LOGS / "gemma-4-31B_validation_results_fine.parquet"],
                    LOGS / "gemma-4-31B_validation_results_baselines.parquet",
                    EXP / "VSS-6-gemma-replication/library_values_gemma_4_31b_it.pt"),
    "Gemma 4 12B": ([LOGS / "validation_gemma-4-12B-it.parquet", LOGS / "validation_gemma-4-12B-it_fine.parquet"],
                    LOGS / "validation_gemma-4-12B-it_baselines.parquet",
                    EXP / "VSS-11-within-family/library_values_gemma_4_12b_it.pt"),
    "Granite 4.2 8B": ([LOGS / "validation_granite-4.2-8b_judged.parquet", LOGS / "validation_granite-4.2-8b_fine.parquet"],
                       LOGS / "validation_granite-4.2-8b_baselines.parquet",
                       EXP / "VSS-9-small-models/library_values_granite_4.2_8b.pt"),
    "MiniCPM5-2B": ([LOGS / "validation_MiniCPM5-2B_judged.parquet", LOGS / "validation_MiniCPM5-2B_fine.parquet"],
                    LOGS / "validation_MiniCPM5-2B_baselines.parquet",
                    EXP / "VSS-9-small-models/library_values_minicpm5_2b.pt"),
}

rows, bases = [], []
for model, (files, base, lib) in SOURCES.items():
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    scales = torch.load(lib, weights_only=False)["default_scales"]
    at = pd.DataFrame({"value": list(scales), "dose": [float(s) for s in scales.values()]})
    d = d[d.library == "sofroniew"].drop(columns="model", errors="ignore").merge(at)
    per_value = d.groupby("value").size()
    assert len(per_value) == 19 and per_value.nunique() == 1, (model, per_value.to_dict())
    rows.append(d.assign(model=model))
    bases.append(pd.read_parquet(base).assign(model=model).rename_axis("prompt_idx").reset_index())
v = pd.concat(rows, ignore_index=True)
v.to_parquet(LOGS / "validation.parquet", index=False)
pd.concat(bases, ignore_index=True).to_parquet(LOGS / "baselines.parquet", index=False)
print(v.groupby("model", sort=False).agg(replies=("top1", "size"), top1=("top1", "mean"), top3=("top3", "mean"),
                                         coherence=("coherence", "mean")).round(3).to_string())
