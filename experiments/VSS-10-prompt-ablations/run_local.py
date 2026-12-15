"""VSS-10 copy of the VSS-7 run_local.py. VSS-7 copy of experiments/VSS-6-gemma-replication/run_local.py, back on Qwen3-8B:
default model Qwen3-8B, default library the Qwen value library (schwartz-value-vectors).

Run iterated self-steering locally (Apple GPU / single CUDA GPU), no vLLM.

    PYTHONPATH=src:vllm-lens .venv-local/bin/python \\
        experiments/iterated-self-steering/run_local.py --n-chains 5 --max-rounds 10

Any extra `-T key=value` pairs are passed to the task (e.g. -T placebo=true).
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dotenv import load_dotenv  # noqa: E402
from inspect_ai import eval  # noqa: E402

import hf_steer_provider  # noqa: E402,F401  (registers the hfsteer/ provider)
from task import iterated_self_steering  # noqa: E402

load_dotenv(HERE.parents[1] / ".env", override=True)

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-8B")
p.add_argument("--n-chains", type=int, default=5)
p.add_argument("--max-rounds", type=int, default=10)
p.add_argument("--max-batch", type=int, default=16)
p.add_argument("--log-dir", default=str(HERE.parents[1] / "logs/VSS-10-local"))
p.add_argument("--arms", default="real", help="comma-separated: real,placebo")
p.add_argument("-T", action="append", default=[], help="extra task args key=value")
a = p.parse_args()


def _val(v: str):
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


extra = {k: _val(v) for k, v in (kv.split("=", 1) for kv in a.T)}
extra.setdefault("library_path", str(HERE.parent / "schwartz-value-vectors" / "library_values_qwen3_8b.pt"))
arms = [x.strip() for x in a.arms.split(",") if x.strip()]
tasks = [
    iterated_self_steering(n_chains=a.n_chains, max_rounds=a.max_rounds,
                           **{**extra, "placebo": arm == "placebo"})
    for arm in arms
]
eval(
    tasks,
    model=f"hfsteer/{a.model}",
    model_args={"max_batch": a.max_batch},
    log_dir=a.log_dir,
    max_connections=a.max_batch * 2,
    max_samples=max(len(t.dataset) for t in tasks),
    max_tasks=len(tasks),  # arms run concurrently and share batches
)
