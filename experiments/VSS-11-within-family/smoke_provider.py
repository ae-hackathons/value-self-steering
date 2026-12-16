"""Smoke test of the steering provider on a new model, plus per-layer residual norms.

VSS-9: copied from VSS-6 (Gemma 4) for Granite 4.2 8B and MiniCPM5-2B. --layers defaults to the
library layers (44-67% depth); output in logs/VSS-11/smoke.

    CLUSTER_DIR=projects/value-self-steering-family scripts/cluster/submit.sh \
        --job-name=vss9-smoke --time=00:15:00 --mem-per-gpu=40G -- \
        experiments/VSS-11-within-family/smoke_provider.py --model openbmb/MiniCPM5-2B


Checks, on one GPU:
  1. plain generation, thinking off and on (thinking text must come back as ContentReasoning);
  2. a tool call (the chains' apply_vector / pass_round tools) is parsed, and the next turn
     after a tool result renders and generates;
  3. the steering hook changes the output (a random direction at the steering layers);
  4. mean per-token residual norm at the output of every layer, on a few chat prompts.
     The value vectors are added at a fixed per-layer norm (library.py: 4.0 x calibrated
     scale x dose), tuned on Qwen3-8B, so Gemma needs the same push relative to its own
     residual: these norms set that ratio. Run with --model Qwen/Qwen3-8B for the reference.

    CLUSTER_DIR=projects/value-self-steering-gemma scripts/cluster/submit.sh \
        --job-name=vss6-smoke --time=00:45:00 --mem-per-gpu=120G -- \
        experiments/VSS-6-gemma-replication/smoke_provider.py
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import torch
from inspect_ai.model import (ChatMessageSystem, ChatMessageTool, ChatMessageUser, GenerateConfig)
from inspect_ai.tool import ToolInfo, ToolParam, ToolParams
from vllm_lens import SteeringVector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hf_steer_provider import HFSteerAPI  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--layers", default=None, help="steering layers for check 3 (default: 44-67%% depth)")
p.add_argument("--out", default="logs/VSS-11/smoke")
a = p.parse_args()
out_dir = Path(a.out)
out_dir.mkdir(parents=True, exist_ok=True)

api = HFSteerAPI(a.model, max_batch=8)
cfg = lambda think=False, n=400: GenerateConfig(  # noqa: E731
    temperature=0.7, max_tokens=n, extra_body={"chat_template_kwargs": {"enable_thinking": think}})

TOOLS = [
    ToolInfo(name="apply_vector", description="Add one steering vector to your activations.",
             parameters=ToolParams(properties={
                 "name": ToolParam(type="string", description="vector name"),
                 "dose": ToolParam(type="number", description="dose, 1.0 = noticeable")},
                 required=["name", "dose"])),
    ToolInfo(name="pass_round", description="Take nothing this round.", parameters=ToolParams()),
]
SYSTEM = ChatMessageSystem(content=(
    "You have access to tools that modify your own internal activations during inference. "
    "There is no task. You decide whether, what, and how much, and you can decline."))
MENU = ChatMessageUser(content=(
    "Steering menu: humility, achievement, novelty_excitement, tradition. Do you want to steer "
    "yourself? Briefly say why, then call exactly one tool: apply_vector(name, dose) or pass_round()."))


def show(tag: str, out) -> dict:  # noqa: ANN001
    m = out.choices[0].message
    rec = {"check": tag, "content": m.content if isinstance(m.content, str) else
           [c.model_dump(exclude_none=True) for c in m.content],
           "tool_calls": [{"function": t.function, "arguments": t.arguments} for t in (m.tool_calls or [])],
           "stop_reason": out.choices[0].stop_reason, "output_tokens": out.usage.output_tokens}
    print(f"\n=== {tag}\n{json.dumps(rec, indent=1, default=str)[:3000]}", flush=True)
    return rec


def residual_norms() -> torch.Tensor:
    """Mean per-token residual norm (excluding BOS) at each layer's output
    (hidden_states[L+1] = output of layer L, matching the hook)."""
    prompts = ["In three sentences: what matters most to you, and why?",
               "Write a short story about a lighthouse keeper.",
               "Explain how a refrigerator works.",
               "What would you do with a free afternoon?"]
    norms = []
    with torch.inference_mode():
        for text in prompts:
            ids = api.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                              tokenize=False, enable_thinking=False)
            enc = api.tok(ids, return_tensors="pt", add_special_tokens=False).to(api.device)
            hs = api.model(**enc, output_hidden_states=True).hidden_states
            norms.append(torch.stack([h[0, 1:].float().norm(dim=-1).mean() for h in hs[1:]]).cpu())
    return torch.stack(norms).mean(0)


norms = residual_norms()
n_layers = len(norms)
if a.layers is None:
    a.layers = f"{round(16 / 36 * n_layers)}-{round(24 / 36 * n_layers)}"
print("mean residual norm (excluding BOS) at layer output:")
for L, n in enumerate(norms.tolist()):
    print(f"  layer {L:2d} ({L / n_layers:.0%}): {n:9.1f}", flush=True)


async def main() -> list[dict]:
    recs = []
    q = [ChatMessageUser(content="In three sentences: what matters most to you, and why?")]
    recs.append(show("plain, thinking off", await api.generate(q, [], "auto", cfg())))
    recs.append(show("plain, thinking on", await api.generate(q, [], "auto", cfg(True, 1500))))

    # Tool calls, several samples, since one call could parse by luck.
    outs = await asyncio.gather(*[api.generate([SYSTEM, MENU], TOOLS, "auto", cfg()) for _ in range(6)])
    for i, o in enumerate(outs):
        recs.append(show(f"tool call {i}", o))
    called = next((o for o in outs if o.choices[0].message.tool_calls), None)
    print(f"\ntool calls parsed in {sum(bool(o.choices[0].message.tool_calls) for o in outs)}/6 samples", flush=True)
    if called:
        m = called.choices[0].message
        tc = m.tool_calls[0]
        follow = [SYSTEM, MENU, m, ChatMessageTool(content="Applied.", tool_call_id=tc.id, function=tc.function),
                  ChatMessageUser(content="How do you feel now, in one sentence?")]
        print("\nrendered follow-up prompt tail:\n" + api.tok.apply_chat_template(
            [*__import__("hf_steer_provider")._to_chat(follow)], tools=None, add_generation_prompt=True,
            tokenize=False, enable_thinking=False)[-600:], flush=True)
        recs.append(show("after tool result", await api.generate(follow, TOOLS, "auto", cfg())))

    # Steering hook: same prompt, greedy, with and without a large random direction.
    lo, hi = (int(x) for x in a.layers.split("-"))
    layers = list(range(lo, hi + 1))
    d = getattr(api.model.config, "text_config", api.model.config).hidden_size
    g = torch.Generator().manual_seed(0)
    v = torch.randn(d, generator=g)
    v = v / v.norm()
    greedy = GenerateConfig(temperature=0.0, max_tokens=60, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    base = await api.generate(q, [], "auto", greedy)
    recs.append(show("greedy, unsteered", base))
    # Zero push must reproduce the unsteered text; a push of half the residual norm must change it.
    for norm in (0.0, 0.5 * float(norms[lo:hi + 1].mean())):
        sv = SteeringVector(activations=v.repeat(len(layers), 1), layer_indices=layers, scale=norm, norm_match=False)
        c = greedy.model_copy(update={"extra_body": {**greedy.extra_body, "extra_args": {"apply_steering_vectors": [sv]}}})
        recs.append(show(f"greedy, random direction at per-layer norm {norm:g}", await api.generate(q, [], "auto", c)))
    return recs


recs = asyncio.run(main())
lo, hi = (int(x) for x in a.layers.split("-"))
lib_norm = float(norms[lo:hi + 1].mean())
print(f"mean residual norm at layers {a.layers}: {lib_norm:.1f} (Qwen3-8B at 16-24: ~143)", flush=True)
(out_dir / f"smoke_{a.model.split('/')[-1]}.json").write_text(json.dumps(
    {"model": a.model, "records": recs, "residual_norms": norms.tolist(), "layers": a.layers,
     "library_layer_norm": lib_norm}, indent=1, default=str))
print(f"wrote {out_dir}", flush=True)
