"""Extract Schwartz value vectors from value_stories.parquet, locally (HF, MPS/CUDA).

Matches the repo's extraction (src/hackday/drugs/extract.py + vllm-lens
compute_emotion_vectors): each story is fed as raw text (no chat template), the
residual stream at the output of each layer in LAYERS is mean-pooled from token
50 onward, and per layer:

  "sofroniew" (repo default, Sofroniew et al.): value mean - grand mean over the
      19 values, then project out the top neutral-story principal components
      explaining 50% of neutral variance.
  "neutral_diff": value mean - neutral mean (plain contrast with the matched
      neutral corpus), for comparison.

Outputs (in this folder):
  activations_qwen3_8b.pt        per-story pooled activations (float16)
  library_values_qwen3_8b.pt     "sofroniew" vectors, in the repo library format
                                 (loadable with hackday.drugs.library.load_library)
  library_values_neutral_diff_qwen3_8b.pt   same format, "neutral_diff" vectors

    PYTHONPATH=src:vllm-lens .venv-local/bin/python experiments/schwartz-value-vectors/extract_value_vectors.py
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate_value_stories import VALUES  # noqa: E402

LAYERS = list(range(16, 25))
MIN_TOKEN_OFFSET = 50


def menu_description(key: str) -> str:
    v = VALUES[key]
    return f"amplifies valuing {v['label']}: {v['definition']}"


@torch.inference_mode()
def pooled_activations(model, tok, texts: list[str], device: str, batch_size: int) -> torch.Tensor:
    """(n_texts, n_layers, d) mean of residual stream from token MIN_TOKEN_OFFSET on."""
    out = []
    t0 = time.time()
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states  # hs[L+1] = output of layer L
        mask = enc["attention_mask"].clone()  # right padding
        lengths = mask.sum(1)
        start = torch.clamp(torch.full_like(lengths, MIN_TOKEN_OFFSET), max=lengths - 1)
        pos = torch.arange(mask.shape[1], device=device)[None, :]
        keep = (mask.bool() & (pos >= start[:, None])).float()[..., None]  # (B, T, 1)
        layer_means = [((hs[L + 1].float() * keep).sum(1) / keep.sum(1)) for L in LAYERS]
        out.append(torch.stack(layer_means, 1).cpu())
        if (i // batch_size) % 20 == 0:
            print(f"  {i + len(texts[i:i+batch_size])}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    return torch.cat(out)


def sofroniew_vectors(value_means: dict[str, torch.Tensor], neutral_acts: torch.Tensor) -> tuple[dict, int]:
    grand = torch.stack(list(value_means.values())).mean(0)
    centered = neutral_acts - neutral_acts.mean(0)
    _, S, Vt = torch.linalg.svd(centered.float(), full_matrices=False)
    cumvar = (S**2).cumsum(0) / (S**2).sum()
    k = int((cumvar < 0.5).sum()) + 1
    C = Vt[:k]
    return {v: (m - grand) - ((m - grand) @ C.T) @ C for v, m in value_means.items()}, k


def save_library(path: Path, vecs_by_layer: dict[int, dict[str, torch.Tensor]], method: str) -> None:
    names = list(next(iter(vecs_by_layer.values())))
    torch.save({
        "emotion_vectors": {n: {L: vecs_by_layer[L][n].float() for L in LAYERS} for n in names},
        "descriptions": {n: menu_description(n) for n in names},
        "extraction_layers": LAYERS,
        "probe_layer": max(LAYERS),
        "method": method,
        "source": "experiments/schwartz-value-vectors/value_stories.parquet",
    }, path)
    print(f"saved {path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--stories", type=Path, default=HERE / "value_stories.parquet")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--reuse-activations", action="store_true")
    a = p.parse_args()

    tag = a.model.split("/")[-1].lower().replace("-", "_")
    act_path = HERE / f"activations_{tag}.pt"
    df = pd.read_parquet(a.stories).sort_values(["value", "slot"]).reset_index(drop=True)

    if a.reuse_activations and act_path.exists():
        acts = torch.load(act_path)["acts"].float()
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(a.model)
        tok.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(device).eval()
        print(f"{len(df)} stories on {device}", flush=True)
        acts = pooled_activations(model, tok, df.story.tolist(), device, a.batch_size)
        torch.save({"acts": acts.half(), "layers": LAYERS, "value": df.value.tolist(),
                    "slot": df.slot.tolist()}, act_path)
        print(f"saved {act_path}")

    is_neutral = (df.value == "neutral").to_numpy()
    sof, diff, ks = {}, {}, {}
    for li, L in enumerate(LAYERS):
        neutral = acts[is_neutral, li]
        means = {v: acts[(df.value == v).to_numpy(), li].mean(0) for v in VALUES}
        sof[L], ks[L] = sofroniew_vectors(means, neutral)
        diff[L] = {v: m - neutral.mean(0) for v, m in means.items()}
    print("neutral PCs projected out per layer:", ks)
    save_library(HERE / f"library_values_{tag}.pt", sof, "sofroniew")
    save_library(HERE / f"library_values_neutral_diff_{tag}.pt", diff, "neutral_diff")


if __name__ == "__main__":
    main()
