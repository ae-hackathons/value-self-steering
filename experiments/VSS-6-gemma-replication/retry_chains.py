"""Resume a chains run that was cut off (time limit) or failed: Inspect's eval_retry reuses the
samples already finished in the log and runs only the rest, with the task and model arguments
recorded in the log. The new log goes to the same folder; analysis reads the latest log per run.

    CLUSTER_DIR=projects/value-self-steering-gemma scripts/cluster/submit.sh \
        --job-name=vss6-retry --time=01:30:00 --mem-per-gpu=120G -- \
        experiments/VSS-6-gemma-replication/retry_chains.py logs/VSS-6/chains/seeded-0/<log>.eval
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dotenv import load_dotenv  # noqa: E402
from inspect_ai import eval_retry  # noqa: E402

import hf_steer_provider  # noqa: E402,F401  (registers hfsteer/)
import task  # noqa: E402,F401  (registers iterated_self_steering)

load_dotenv(HERE.parents[1] / ".env", override=True)

for log in sys.argv[1:]:
    out = eval_retry(log, log_dir=str(Path(log).parent), max_samples=70)
    print(f"{log}: {[o.status for o in out]}", flush=True)
