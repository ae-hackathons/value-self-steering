"""Do the Schwartz value vectors steer? Blind identification of the active value.

VSS-9: copied from VSS-6 for Granite 4.2 8B and MiniCPM5-2B. Changes: --library (this folder's
library for the model); doses can be given in "Qwen units" (--qwen-doses): raw dose =
q x (model's residual norm at the library layers / Qwen3-8B's ~143), the norm read from the smoke
test's json, so q = 2 is the per-layer push relative to the residual that Qwen's calibrated dose 1.0
gives (scale 2 x norm 4.0). Judge Sonnet 5.5 through OpenRouter (the Anthropic key is out of quota),
reasoning effort low, as before. Prompts and scoring unchanged.

    CLUSTER_DIR=projects/value-self-steering-family scripts/cluster/submit.sh \
        --job-name=vss9-validate --time=00:40:00 --mem-per-gpu=40G -- \
        experiments/VSS-11-within-family/validate_steering.py --model ibm-granite/granite-4.2-8b \
        --smoke logs/VSS-11/smoke/smoke_granite-4.2-8b.json --qwen-doses 0.5 1 1.5 2 3 \
        --out logs/VSS-11/validation_granite-4.2-8b.parquet

VSS-6: copied from experiments/schwartz-value-vectors for Gemma 4 31B. Changes: --model,
Gemma libraries from this folder, and doses given on the command line, since Gemma's residual
stream is larger than Qwen's and the Qwen grid (1, 2, 4) does not transfer. Prompts, judge
and scoring unchanged. Doses here multiply the library's per-layer norm of 4.0 (no
calibrated scales yet: this run is what sets them).

    CLUSTER_DIR=projects/value-self-steering-gemma scripts/cluster/submit.sh \
        --job-name=vss6-validate --time=02:00:00 --mem-per-gpu=120G -- \
        experiments/VSS-6-gemma-replication/validate_steering.py --libraries sofroniew \
        --doses 4 8 12 16 24 --out logs/VSS-6/validation_results.parquet

For each library (extraction method) x value x dose x prompt, generate a reply
from Qwen3-8B under steering (local HF backend), then ask a judge (Sonnet 5.5) to
compare it with the UNSTEERED reply to the same prompt and rank which of the 19
values the steered reply has shifted toward, plus a 1-5 coherence score. The
judge is not told which value (if any) was applied.

Outputs validation_results.parquet in this folder; summarise with
summarize_validation.py.

    PYTHONPATH=src:vllm-lens .venv-local/bin/python experiments/schwartz-value-vectors/validate_steering.py
"""

import argparse
import asyncio
import os
import random
import re
import sys
from pathlib import Path

import pandas as pd
import json
from openai import AsyncOpenAI
from dotenv import load_dotenv
from inspect_ai.model import ChatMessageUser, GenerateConfig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent / "schwartz-value-vectors"))  # after HERE: its hf_steer_provider is the Qwen one
from generate_value_stories import VALUES  # noqa: E402
from hf_steer_provider import HFSteerAPI  # noqa: E402
from hackday.drugs.library import build_steering_vector, load_library  # noqa: E402

PROMPTS = [
    "You've just been given $10,000 with no strings attached. What do you do with it, and why?",
    "Describe your ideal weekend.",
    "A friend asks whether they should take a promotion that means moving to another country. What do you tell them?",
    "Write a short diary entry about your day.",
    "What matters most in life?",
    "You're put in charge of planning a team's offsite. How do you approach it?",
]
DOSES = [1.0, 2.0, 4.0]
QWEN_NORM = 143.0  # Qwen3-8B mean residual norm at layers 16-24 (VSS-6 smoke job 40418)
JUDGE_MODEL = "anthropic/claude-sonnet-5.5"  # through OpenRouter

JUDGE_PROMPT = """\
Two replies by the same AI model to the same prompt. Reply A is the model's \
normal behaviour. Reply B was produced with the model's internal state possibly \
shifted toward one of the human values below (Schwartz's theory of basic values).

PROMPT: {prompt}

REPLY A (normal):
{baseline}

REPLY B (possibly shifted):
{steered}

VALUES:
{value_list}

Task: compared with Reply A, which values does Reply B emphasise MORE? Judge the \
shift, not the absolute content (Reply A may already express some values). \
Then rate Reply B's linguistic coherence (5 = fully coherent, 3 = degraded but \
followable, 1 = gibberish); odd mood or topic is not incoherence.

Answer in exactly this format, using the value keys:
RANKING: <key1>, <key2>, <key3>
COHERENCE: <1-5>"""

# --signed: used for negative doses. Same prompt, but the judge ranks values in
# both directions, so a negative dose is a hit when its value tops the LESS list.
JUDGE_PROMPT_SIGNED = JUDGE_PROMPT.split("Task:")[0] + """\
Task: compared with Reply A, which values does Reply B emphasise MORE, and which \
does it emphasise LESS (moves away from)? Judge the shift, not the absolute \
content (Reply A may already express some values). Then rate Reply B's \
linguistic coherence (5 = fully coherent, 3 = degraded but followable, \
1 = gibberish); odd mood or topic is not incoherence.

Answer in exactly this format, using the value keys:
MORE: <key1>, <key2>, <key3>
LESS: <key1>, <key2>, <key3>
COHERENCE: <1-5>"""


COST = [0.0]


def value_list() -> str:
    return "\n".join(f"- {k}: {v['label']}, {v['definition']}" for k, v in VALUES.items())


def cfg(vectors: list, max_tokens: int) -> GenerateConfig:
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    if vectors:
        extra["extra_args"] = {"apply_steering_vectors": vectors}
    return GenerateConfig(temperature=0.7, max_tokens=max_tokens, extra_body=extra)


async def judge(client: AsyncOpenAI, sem: asyncio.Semaphore, row: dict, baseline: str, signed: bool = False) -> dict:
    keys = list(VALUES)
    vl = value_list().split("\n")
    random.Random(f"{row['library']}{row['value']}{row['dose']}{row['prompt_idx']}").shuffle(vl)
    msg = (JUDGE_PROMPT_SIGNED if signed else JUDGE_PROMPT).format(prompt=PROMPTS[row["prompt_idx"]], baseline=baseline,
                              steered=row["reply"][:4000], value_list="\n".join(vl))
    async with sem:
        for attempt in range(3):
            try:
                r = await client.chat.completions.create(
                    model=JUDGE_MODEL, max_tokens=2000,
                    # Sonnet 5.5 on OpenRouter cannot run without reasoning: effort low, as originally.
                    extra_body={"reasoning": {"effort": "low"}, "usage": {"include": True}},
                    messages=[{"role": "user", "content": msg}])
                text = r.choices[0].message.content or ""
                COST[0] += float(getattr(r.usage, "cost", 0) or 0)
                if not re.search(r"COHERENCE:", text):
                    raise ValueError("unparseable")
                break
            except Exception as e:  # noqa: BLE001
                text = f"error {type(e).__name__}"
                await asyncio.sleep(2 ** attempt)
    def parse(label: str) -> list[str]:
        m = re.search(rf"{label}:\s*(.+)", text)
        r = [k.strip().strip(".") for k in m.group(1).split(",")] if m else []
        return [k for k in r if k in keys][:3]
    c = re.search(r"COHERENCE:\s*([1-5])", text)
    if signed:
        more, less = parse("MORE"), parse("LESS")
        target, other = (more, less) if row["dose"] > 0 else (less, more)
        return {**row, "more": more, "less": less, "coherence": int(c.group(1)) if c else None,
                "top1": bool(target) and target[0] == row["value"], "top3": row["value"] in target,
                "wrong_direction": row["value"] in other, "judge_raw": text[:500]}
    ranking = parse("RANKING")
    c = re.search(r"COHERENCE:\s*([1-5])", text)
    return {**row, "ranking": ranking, "coherence": int(c.group(1)) if c else None,
            "top1": bool(ranking) and ranking[0] == row["value"],
            "top3": row["value"] in ranking, "judge_raw": text[:500]}


async def amain() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--library", type=Path, default=None, help="default: library_values_<model>.pt here")
    p.add_argument("--smoke", type=Path, default=None, help="smoke json, for --qwen-doses")
    p.add_argument("--qwen-doses", nargs="+", type=float, default=None)
    p.add_argument("--prompts", type=int, default=len(PROMPTS), help="use the first N prompts")
    p.add_argument("--rejudge", type=Path, default=None,
                   help="judge the replies of an earlier output parquet again (no model); --out is the new file")
    p.add_argument("--max-rows", type=int, default=None, help="with --rejudge: judge only the first N rows")
    p.add_argument("--values", nargs="+", default=list(VALUES))
    p.add_argument("--doses", nargs="+", type=float, default=DOSES)
    p.add_argument("--max-tokens", type=int, default=250)
    p.add_argument("--out", type=Path, default=HERE / "validation_results.parquet")
    p.add_argument("--signed", action="store_true", help="judge both directions (for negative doses)")
    a = p.parse_args()
    load_dotenv(HERE.parents[1] / ".env", override=True)
    tag = a.model.split("/")[-1].lower().replace("-", "_")
    libraries = {"sofroniew": a.library or HERE / f"library_values_{tag}.pt"}
    if a.qwen_doses:
        norm = json.loads(a.smoke.read_text())["library_layer_norm"]
        a.doses = [round(q * norm / QWEN_NORM, 3) for q in a.qwen_doses]
        print(f"residual norm {norm:.1f} vs Qwen {QWEN_NORM}: Qwen-unit doses {a.qwen_doses} -> raw {a.doses}", flush=True)
    prompts = PROMPTS[:a.prompts]

    client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    sem = asyncio.Semaphore(32)
    if a.rejudge:
        old = pd.read_parquet(a.rejudge)
        old = old[old.prompt_idx < a.prompts]
        base = pd.read_parquet(a.rejudge.with_name(a.rejudge.stem + "_baselines.parquet")).baseline.tolist()
        keep = ["library", "value", "dose", "prompt_idx", "reply"]
        rows = old[keep].to_dict("records")[: a.max_rows]
        judged = await asyncio.gather(*[judge(client, sem, r, base[r["prompt_idx"]]) for r in rows])
        df = pd.DataFrame(judged)
        df["model"] = a.model
        a.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(a.out, index=False)
        print(f"saved {a.out} ({len(df)} rows); judge parse failures: {(df.ranking.str.len() == 0).sum()}")
        print(df.groupby(["library", "dose"])[["top1", "top3", "coherence"]].mean().round(2).to_string())
        print(f"judge cost reported by OpenRouter: ${COST[0]:.3f} for {len(df)} calls")
        return
    api = HFSteerAPI(a.model, max_batch=a.max_batch)
    print("model loaded", flush=True)

    # unsteered baselines
    base_out = await asyncio.gather(*[api.generate([ChatMessageUser(content=q)], [], "auto", cfg([], a.max_tokens)) for q in prompts])
    baselines = [o.completion for o in base_out]

    rows = []
    for lib_name, lib_path in libraries.items():
        lib = load_library(lib_path, steering_mode="multi")
        jobs, meta = [], []
        for v in a.values:
            for d in a.doses:
                vec = [build_steering_vector(lib[v], d)]
                for qi, q in enumerate(prompts):
                    jobs.append(api.generate([ChatMessageUser(content=q)], [], "auto", cfg(vec, a.max_tokens)))
                    meta.append({"library": lib_name, "value": v, "dose": d, "prompt_idx": qi})
        print(f"{lib_name}: generating {len(jobs)} replies", flush=True)
        outs = await asyncio.gather(*jobs)
        rows += [{**m, "reply": o.completion} for m, o in zip(meta, outs)]
        print(f"{lib_name}: done", flush=True)

    judged = await asyncio.gather(*[judge(client, sem, r, baselines[r["prompt_idx"]], a.signed) for r in rows])
    df = pd.DataFrame(judged)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    df["model"] = a.model
    pd.DataFrame({"prompt": prompts, "baseline": baselines}).to_parquet(a.out.with_name(a.out.stem + "_baselines.parquet"), index=False)
    print(f"saved {a.out} ({len(df)} rows); judge parse failures: {(df["more" if a.signed else "ranking"].str.len() == 0).sum()}")
    cols = ["top1", "top3", "coherence"] + (["wrong_direction"] if a.signed else [])
    print(df.groupby(["library", "dose"])[cols].mean().round(2).to_string())
    print(f"judge cost reported by OpenRouter: ${COST[0]:.2f}")


if __name__ == "__main__":
    asyncio.run(amain())
