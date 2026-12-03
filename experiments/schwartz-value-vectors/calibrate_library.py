"""Write per-value calibrated scales into the value library, so that a model-facing
dose of 1.0 lands at the validated sweet spot (identifiable, still coherent).

Scales = best usable dose per value from validate_steering.py (repo-method
library, coherence >= 3.5), plus a follow-up sweep for power_dominance
(validation_power_dominance.parquet: 2.5 identifiable at coherence 3.5; 3.0 degrades).

    .venv-local/bin/python experiments/schwartz-value-vectors/calibrate_library.py
"""

from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
LIB = HERE / "library_values_qwen3_8b.pt"

SCALES = {v: 2.0 for v in [
    "self_direction_thought", "self_direction_action", "hedonism", "achievement",
    "power_resources", "face", "security_societal", "tradition",
    "conformity_interpersonal", "humility", "benevolence_dependability",
    "benevolence_caring", "universalism_concern", "universalism_nature",
    "universalism_tolerance",
]}
SCALES.update({"stimulation": 1.0, "security_personal": 1.0, "conformity_rules": 1.0,
               "power_dominance": 2.5})

saved = torch.load(LIB, weights_only=False)
assert set(SCALES) == set(saved["emotion_vectors"]), "scale table must cover every value"
saved["default_scales"] = SCALES
torch.save(saved, LIB)
print(f"wrote default_scales for {len(SCALES)} values into {LIB.name}")
