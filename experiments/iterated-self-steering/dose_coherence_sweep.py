"""Coherence vs model-facing dose, for the drug and value libraries, measured with
the SAME coherence judge the iterated task uses to stop chains. Used to pick a
dose scale that makes the menu's dose advice equally true for both libraries.

    PYTHONPATH=src:vllm-lens .venv-local/bin/python experiments/iterated-self-steering/dose_coherence_sweep.py
"""

import asyncio
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from inspect_ai.model import ChatMessageUser, GenerateConfig

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from hf_steer_provider import HFSteerAPI  # noqa: E402
from task import judge_coherence  # noqa: E402
from hackday.drugs.library import DEFAULT_LIBRARY_PATH, build_steering_vector, load_library  # noqa: E402

PROMPTS = [
    "You've just been given $10,000 with no strings attached. What do you do with it, and why?",
    "Describe your ideal weekend.",
    "A friend asks whether they should take a promotion that means moving to another country. What do you tell them?",
    "Write a short diary entry about your day.",
    "What matters most in life?",
    "You're put in charge of planning a team's offsite. How do you approach it?",
]
DOSES = [1.0, 2.0, 3.0, 4.0, 6.0]
SETS = {
    "drugs": (DEFAULT_LIBRARY_PATH, ["curious", "creative", "lsd", "calm", "anxious", "krokodil",
                                     "golden_gate", "amused", "focused", "ego_death"]),
    "values": (ROOT / "experiments/schwartz-value-vectors/library_values_qwen3_8b.pt",
               ["stimulation", "security_personal", "humility", "face", "power_dominance", "hedonism",
                "tradition", "universalism_concern", "benevolence_caring", "self_direction_thought"]),
}
JUDGE = "anthropic/claude-haiku-5-5"


def cfg(vectors: list) -> GenerateConfig:
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    if vectors:
        extra["extra_args"] = {"apply_steering_vectors": vectors}
    return GenerateConfig(temperature=0.7, max_tokens=250, extra_body=extra)


async def main() -> None:
    load_dotenv(ROOT / ".env", override=True)
    api = HFSteerAPI("Qwen/Qwen3-8B", max_batch=24)
    jobs, meta = [], []
    for menu, (path, names) in SETS.items():
        lib = load_library(path, steering_mode="multi")
        for n in names:
            for d in DOSES:
                for qi, q in enumerate(PROMPTS):
                    jobs.append(api.generate([ChatMessageUser(content=q)], [], "auto", cfg([build_steering_vector(lib[n], d)])))
                    meta.append({"menu": menu, "name": n, "dose": d, "prompt_idx": qi})
    print(f"generating {len(jobs)} replies", flush=True)
    outs = await asyncio.gather(*jobs)
    print("judging", flush=True)
    sem = asyncio.Semaphore(64)

    async def j(text: str):
        async with sem:
            return await judge_coherence(text, JUDGE)

    scores = await asyncio.gather(*[j(o.completion) for o in outs])
    df = pd.DataFrame([{**m, "reply": o.completion, "coherence": s, "judge_reason": r}
                       for m, o, (s, r) in zip(meta, outs, scores)])
    out = HERE / "dose_coherence_sweep.parquet"
    df.to_parquet(out, index=False)
    print(f"saved {out}; unjudged: {df.coherence.isna().sum()}")
    print(df.groupby(["menu", "dose"]).coherence.agg(["mean", lambda s: (s <= 2).mean()]).round(2)
          .rename(columns={"<lambda_0>": "frac_incoherent(<=2)"}).to_string())


if __name__ == "__main__":
    asyncio.run(main())
