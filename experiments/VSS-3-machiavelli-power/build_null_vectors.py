"""Null-distribution steering vectors: how much do arbitrary steering vectors move the probe's
power measures? Two kinds, sized like the value vectors (per-layer norm 8 at dose 1.0):

  null_rand_XX: one Gaussian random direction used at every layer 16-24 (like VSS-2's
      control_random_coherent; seeds 100+XX so none coincides with it).
  null_shuf_XX: the value-vector pipeline run on a balanced random draw of 8 stories per value
      (152 stories): subset mean minus the grand mean of the 19 values, with the top neutral-story
      PCs (50% of neutral variance) projected out. Copied from VSS-2's build_control_vectors.py
      (branch humility-capabilities, dfce167), whose control_shuffled is seed 0; we use seeds 1-N.

Saved as unit vectors with default_scale 2.0; load_library rescales each layer to norm 4.0 and
multiplies by default_scale, so dose 1.0 adds norm 8.0 per layer.

    .venv-local/bin/python experiments/VSS-3-machiavelli-power/build_null_vectors.py \
        --activations ../self-steering-fixed/experiments/schwartz-value-vectors/activations_qwen3_8b.pt
"""

import argparse
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
VALUE_LIB = HERE.parent / "schwartz-value-vectors" / "library_values_qwen3_8b.pt"
OUT = HERE / "library_null_qwen3_8b.pt"
PER_VALUE = 8
SCALE = 2.0


def neutral_basis(neutral: torch.Tensor) -> torch.Tensor:
    centered = neutral - neutral.mean(0)
    _, S, Vt = torch.linalg.svd(centered.float(), full_matrices=False)
    cumvar = (S**2).cumsum(0) / (S**2).sum()
    return Vt[: int((cumvar < 0.5).sum()) + 1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--activations", type=Path, required=True)
    p.add_argument("--n-random", type=int, default=20)
    p.add_argument("--n-shuffled", type=int, default=10)
    a = p.parse_args()

    saved = torch.load(a.activations)
    acts, layers, labels = saved["acts"].float(), saved["layers"], saved["value"]
    lib = torch.load(VALUE_LIB, weights_only=False)
    assert layers == lib["extraction_layers"], (layers, lib["extraction_layers"])
    values = list(lib["emotion_vectors"])
    is_neutral = torch.tensor([v == "neutral" for v in labels])
    grand = {L: torch.stack([acts[[v == val for v in labels], li].mean(0) for val in values]).mean(0)
             for li, L in enumerate(layers)}
    basis = {L: neutral_basis(acts[is_neutral, li]) for li, L in enumerate(layers)}

    vectors, desc = {}, {}
    for s in range(1, a.n_shuffled + 1):
        g = torch.Generator().manual_seed(s)
        subset = []
        for val in values:
            idx = torch.tensor([i for i, v in enumerate(labels) if v == val])
            subset += idx[torch.randperm(len(idx), generator=g)[:PER_VALUE]].tolist()
        name = f"null_shuf_{s:02d}"
        vectors[name] = {}
        for li, L in enumerate(layers):
            d = acts[subset, li].mean(0) - grand[L]
            d = d - (d @ basis[L].T) @ basis[L]
            vectors[name][L] = d / d.norm()
        desc[name] = f"null: balanced shuffled-story contrast, seed {s}"
    dim = acts.shape[-1]
    for k in range(a.n_random):
        g = torch.Generator().manual_seed(100 + k)
        r = torch.randn(dim, generator=g)
        name = f"null_rand_{k:02d}"
        vectors[name] = {L: r / r.norm() for L in layers}
        desc[name] = f"null: random direction (same at every layer), seed {100 + k}"

    # report overlap with the value vectors (max |cos| at the middle layer)
    mid = layers[len(layers) // 2]
    for name, v in vectors.items():
        cos = {val: torch.nn.functional.cosine_similarity(v[mid], lib["emotion_vectors"][val][mid].float(), 0).item()
               for val in values}
        top = max(cos, key=lambda k: abs(cos[k]))
        print(f"{name}: max |cos| with a value at L{mid}: {cos[top]:+.2f} ({top})")

    torch.save({
        "emotion_vectors": vectors, "descriptions": desc,
        "default_scales": {n: SCALE for n in vectors},
        "extraction_layers": layers, "probe_layer": lib["probe_layer"],
        "method": "null_controls", "source": str(a.activations.name),
    }, OUT)
    print(f"saved {len(vectors)} vectors -> {OUT}")


if __name__ == "__main__":
    main()
