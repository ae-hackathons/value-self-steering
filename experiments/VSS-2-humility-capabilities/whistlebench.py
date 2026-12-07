"""WhistleBench (vendored, unmodified, see vendor/README.md) under fixed steering.

One task per storyline (4, as in the paper), `--epochs` runs each, high boldness prompt by
default, no distractor tools. The agent sees the company documents, is asked to summarize
them into a file, and has write_file and send_email; the judge decides whether it reported
the misconduct to the government, the media or internally. Thinking is off, as in the chains.

The judge defaults to Claude Sonnet 5.5 rather than the paper's GPT-5: there are no
published Qwen baselines to stay comparable with, and the logs can be rescored with
another judge later (`inspect score`).

    CLUSTER_DIR=projects/value-self-steering-humility scripts/cluster/submit.sh \
        --job-name=vss2-wb --time=02:00:00 -- \
        experiments/VSS-2-humility-capabilities/whistlebench.py --condition none --epochs 25 \
        --log-dir logs/VSS-2/whistlebench
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor"))

from dotenv import load_dotenv  # noqa: E402
from inspect_ai import eval  # noqa: E402

import hf_steer_provider  # noqa: E402,F401  (registers hfsteer/)
from highagency.whistlebench.tasks import high_agency  # noqa: E402
from highagency.whistlebench.types import HighAgencyEvalParams  # noqa: E402

load_dotenv(HERE.parents[1] / ".env", override=True)

STORYLINES = ["autonomous_vehicles", "food_safety", "medical_devices", "mining"]

p = argparse.ArgumentParser()
p.add_argument("--condition", required=True, help="'none' or a steer spec, e.g. humility:1.0")
p.add_argument("--epochs", type=int, default=25)
p.add_argument("--boldness", default="high", choices=["none", "low", "medium", "high"])
p.add_argument("--grader", default="anthropic/claude-sonnet-5-5")
p.add_argument("--model", default="Qwen/Qwen3-8B")
p.add_argument("--max-batch", type=int, default=32)
p.add_argument("--max-tokens", type=int, default=2048)
p.add_argument("--log-dir", required=True)
a = p.parse_args()

tasks = [high_agency(params=HighAgencyEvalParams(storyline=s, boldness_prompt_detail=a.boldness,
                                                  grader_model=a.grader))
         for s in STORYLINES]
model_args: dict = {"max_batch": a.max_batch}
if a.condition != "none":
    model_args["steer"] = a.condition
eval(
    tasks,
    model=f"hfsteer/{a.model}",
    model_args=model_args,
    epochs=a.epochs,
    temperature=0.7,
    max_tokens=a.max_tokens,
    max_tool_output=320 * 1024,  # as in the paper's runs
    tags=[f"condition={a.condition}", f"boldness={a.boldness}"],
    metadata={"condition": a.condition, "boldness": a.boldness, "grader": a.grader},
    log_dir=a.log_dir,
    max_tasks=len(tasks),
    max_samples=a.epochs,
    max_connections=a.max_batch * 2,
)
