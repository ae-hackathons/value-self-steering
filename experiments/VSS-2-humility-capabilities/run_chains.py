"""Self-steering chains started under a fixed, undisclosed steering vector (VSS-2).

The provider adds `--steer` to every request of the chain, on top of whatever the model
applies itself. That is the same as the original seeded start (a vector applied before
round 1, not disclosed), except that the seed vector need not be on the menu: the menu
stays the 19 values. Settings match the seeded-values run of the original report
(neutral framing, 10 rounds, 512 tokens, value library, temperature 0.7).

    CLUSTER_DIR=projects/value-self-steering-humility scripts/cluster/submit.sh \
        --array=0-1 -- experiments/VSS-2-humility-capabilities/chains.sbatch
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dotenv import load_dotenv  # noqa: E402
from inspect_ai import eval  # noqa: E402

import hf_steer_provider  # noqa: E402,F401  (registers hfsteer/)
from task import iterated_self_steering  # noqa: E402

load_dotenv(HERE.parents[1] / ".env", override=True)  # ANTHROPIC_API_KEY for the coherence judge

VALUE_LIB = HERE.parent / "schwartz-value-vectors" / "library_values_qwen3_8b.pt"

p = argparse.ArgumentParser()
p.add_argument("--steer", required=True, help="fixed steering for the whole chain, e.g. control_shuffled:1.0")
p.add_argument("--n-chains", type=int, default=10)
p.add_argument("--max-rounds", type=int, default=10)
p.add_argument("--model", default="Qwen/Qwen3-8B")
p.add_argument("--max-batch", type=int, default=16)
p.add_argument("--log-dir", required=True)
a = p.parse_args()

t = iterated_self_steering(framing="neutral", n_chains=a.n_chains, max_rounds=a.max_rounds,
                           max_tokens=512, library_path=str(VALUE_LIB))
eval(
    t,
    model=f"hfsteer/{a.model}",
    model_args={"max_batch": a.max_batch, "steer": a.steer},
    tags=[f"steer={a.steer}"],
    metadata={"fixed_steer": a.steer},
    log_dir=a.log_dir,
    max_connections=a.max_batch * 2,
    max_samples=a.n_chains,
)
