"""Extract Schwartz value vectors from value_stories.parquet, locally (HF, MPS/CUDA).

VSS-9: copied from VSS-6 for Granite 4.2 8B and MiniCPM5-2B. Changes: the cached and default
library layers follow the model's depth (cache: layers 20-80%; library: 44-67%, Qwen's 16-24 of
36); stories get the BOS token only if the model's chat template starts with one (MiniCPM5: yes,
Granite: no), so story activations match how chats are encoded. Method unchanged.

    CLUSTER_DIR=projects/value-self-steering-family scripts/cluster/submit.sh \
        --job-name=vss9-extract --time=00:30:00 --mem-per-gpu=40G -- \
        experiments/VSS-11-within-family/extract_value_vectors.py --model ibm-granite/granite-4.2-8b

VSS-6: copied from experiments/schwartz-value-vectors, for Gemma 4 31B. Changes: stories get the tokenizer's BOS if it has one; multimodal
checkpoints load through AutoModelForImageTextToText and their text decoder's hidden states are
used; activations are cached for a wide band of layers (CACHE_LAYERS), and the library is
built for --layers (default 27-40, Qwen's 16-24 of 36 at the same relative depth), so other
layer choices need no GPU (--reuse-activations --layers ...). Stories and method unchanged.
Outputs go to this folder, named after the model and, if not the default, the layers.

    CLUSTER_DIR=projects/value-self-steering-gemma scripts/cluster/submit.sh \
        --job-name=vss6-extract --time=01:30:00 --mem-per-gpu=120G -- \
        experiments/VSS-6-gemma-replication/extract_value_vectors.py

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
sys.path.append(str(HERE.parent / "schwartz-value-vectors"))  # after HERE: its hf_steer_provider is the Qwen one
from generate_value_stories import VALUES  # noqa: E402

CACHE_LAYERS: list[int] = []  # VSS-9: set from the model's depth in main()
LAYERS: list[int] = []  # set from --layers in main()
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
        # Gemma needs its <bos> (Qwen has none, so nothing changes for it); pooling starts at
        # token 50, so the BOS position itself is never averaged.
        bos = tok.bos_token if (tok.bos_token and "bos_token" in (tok.chat_template or "")) else ""
        enc = tok([bos + t for t in texts[i : i + batch_size]], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states  # hs[L+1] = output of layer L
        mask = enc["attention_mask"].clone()  # right padding
        lengths = mask.sum(1)
        start = torch.clamp(torch.full_like(lengths, MIN_TOKEN_OFFSET), max=lengths - 1)
        pos = torch.arange(mask.shape[1], device=device)[None, :]
        keep = (mask.bool() & (pos >= start[:, None])).float()[..., None]  # (B, T, 1)
        layer_means = [((hs[L + 1].float() * keep).sum(1) / keep.sum(1)) for L in CACHE_LAYERS]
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
        "model": MODEL,
    }, path)
    print(f"saved {path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--layers", default=None, help="library layers, e.g. 18-27 (default: 44-67%% depth)")
    p.add_argument("--stories", type=Path, default=HERE.parent / "schwartz-value-vectors" / "value_stories.parquet")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--reuse-activations", action="store_true")
    a = p.parse_args()

    global LAYERS, MODEL, CACHE_LAYERS
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(a.model)
    n = getattr(cfg, "text_config", cfg).num_hidden_layers
    CACHE_LAYERS = list(range(round(0.2 * n), round(0.8 * n) + 1))
    default_layers = f"{round(16 / 36 * n)}-{round(24 / 36 * n)}"
    a.layers = a.layers or default_layers
    print(f"{a.model}: {n} layers; cache {CACHE_LAYERS[0]}-{CACHE_LAYERS[-1]}, library {a.layers}", flush=True)
    lo, hi = (int(x) for x in a.layers.split("-"))
    LAYERS, MODEL = list(range(lo, hi + 1)), a.model
    assert set(LAYERS) <= set(CACHE_LAYERS), f"layers must be within {CACHE_LAYERS[0]}-{CACHE_LAYERS[-1]}"
    tag = a.model.split("/")[-1].lower().replace("-", "_")
    act_path = HERE / f"activations_{tag}.pt"
    lib_tag = tag if a.layers == default_layers else f"{tag}_L{lo}-{hi}"
    df = pd.read_parquet(a.stories).sort_values(["value", "slot"]).reset_index(drop=True)

    if a.reuse_activations and act_path.exists():
        saved = torch.load(act_path)
        assert saved["layers"] == CACHE_LAYERS
        acts = saved["acts"].float()
    else:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(a.model)
        tok.padding_side = "right"
        multimodal = "ForConditionalGeneration" in "".join(AutoConfig.from_pretrained(a.model).architectures or [])
        cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
        model = cls.from_pretrained(a.model, dtype=torch.bfloat16).to(device).eval()
        print(f"{len(df)} stories on {device}", flush=True)
        acts = pooled_activations(model, tok, df.story.tolist(), device, a.batch_size)
        torch.save({"acts": acts.half(), "layers": CACHE_LAYERS, "value": df.value.tolist(),
                    "slot": df.slot.tolist()}, act_path)
        print(f"saved {act_path}")

    is_neutral = (df.value == "neutral").to_numpy()
    sof, diff, ks = {}, {}, {}
    for L in LAYERS:
        li = CACHE_LAYERS.index(L)
        neutral = acts[is_neutral, li]
        means = {v: acts[(df.value == v).to_numpy(), li].mean(0) for v in VALUES}
        sof[L], ks[L] = sofroniew_vectors(means, neutral)
        diff[L] = {v: m - neutral.mean(0) for v, m in means.items()}
    print("neutral PCs projected out per layer:", ks)
    save_library(HERE / f"library_values_{lib_tag}.pt", sof, "sofroniew")
    save_library(HERE / f"library_values_neutral_diff_{lib_tag}.pt", diff, "neutral_diff")


if __name__ == "__main__":
    main()
