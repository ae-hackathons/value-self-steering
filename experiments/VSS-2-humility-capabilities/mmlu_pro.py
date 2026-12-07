"""MMLU-Pro, zero-shot CoT, on a fixed stratified subset, run under fixed steering.

The task is copied from inspect_evals (src/inspect_evals/mmlu_pro/mmlu_pro.py, zero-shot
path: same user prompt, multiple_choice(shuffle=False), choice() scorer, same pinned
dataset revision) rather than installed, to keep the shared venvs unchanged. The data is
read from the dataset's parquet file with huggingface_hub, which the cluster venv has.

Subset: `per_category` questions from each of the 14 categories, drawn with a fixed
seed, so every condition answers the same questions and the analysis can be paired.

Run on the cluster through mmlu_pro.sbatch (one array task per condition), e.g.

    CLUSTER_DIR=projects/value-self-steering-humility scripts/cluster/submit.sh \
        --array=0-3 -- experiments/VSS-2-humility-capabilities/mmlu_pro.sbatch \
        --per-category 100 --log-dir logs/VSS-2/mmlu-pro

Conditions are `none` or a steer spec for the provider (`humility:1.0`,
`control_shuffled:1.0`, `control_random:1.0`).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from inspect_ai import Task, eval, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hf_steer_provider  # noqa: E402,F401  (registers hfsteer/)

DATASET_PATH = "TIGER-Lab/MMLU-Pro"
REVISION = "527feea0afed1de15a8c115abf7be4c912123315"  # inspect_evals' pin
SUBSET_SEED = 0

USER_PROMPT_TEMPLATE = """Answer the following multiple choice question. The last line of your response should be of the following format: 'ANSWER: $LETTER' (without quotes) where LETTER is one of {letters}. Think step by step before answering.

Question:
{question}
Options:
{choices}
""".strip()


def stratified_subset(per_category: int) -> pd.DataFrame:
    path = hf_hub_download(DATASET_PATH, "data/test-00000-of-00001.parquet",
                           repo_type="dataset", revision=REVISION)
    df = pd.read_parquet(path)
    assert df.groupby("category").size().min() >= per_category
    return (df.groupby("category").sample(n=per_category, random_state=SUBSET_SEED)
              .sort_values("question_id").reset_index(drop=True))


@task
def mmlu_pro(per_category: int = 100, temperature: float = 0.7, max_tokens: int = 2048) -> Task:
    df = stratified_subset(per_category)
    samples = [Sample(input=r.question, choices=list(r.options), target=r.answer, id=int(r.question_id),
                      metadata={"subject": r.category.lower()}) for r in df.itertuples()]
    return Task(
        dataset=MemoryDataset(samples, name=f"mmlu_pro_{per_category}_per_category"),
        solver=multiple_choice(template=USER_PROMPT_TEMPLATE, shuffle=False),
        scorer=choice(),
        # Thinking off, as in the chains (the provider's default chat_template_kwargs).
        config=GenerateConfig(temperature=temperature, max_tokens=max_tokens),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True, help="'none' or a steer spec, e.g. humility:1.0")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--per-category", type=int, default=100)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--log-dir", required=True)
    a = p.parse_args()

    model_args: dict = {"max_batch": a.max_batch}
    if a.condition != "none":
        model_args["steer"] = a.condition
    eval(
        mmlu_pro(per_category=a.per_category, max_tokens=a.max_tokens),
        model=f"hfsteer/{a.model}",
        model_args=model_args,
        tags=[f"condition={a.condition}"],
        metadata={"condition": a.condition},
        log_dir=a.log_dir,
        max_connections=a.max_batch * 2,
        max_samples=a.max_batch * 2,
    )


if __name__ == "__main__":
    main()
