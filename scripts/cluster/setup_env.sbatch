#!/usr/bin/env bash
# (Re)build the cluster venv on a compute node (never on the login node).
#
#   sbatch scripts/cluster/setup_env.sbatch            # from ~/projects/value-self-steering
#
# A lightweight env for the HF-transformers steering backend, no vLLM.
# --no-config stops uv from applying pyproject.toml's overrides.
#SBATCH --job-name=venv-build
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
REQS=${REQS:-experiments/value-repair/requirements.txt}
UV=${UV:-$HOME/.local/bin/uv}

"$UV" venv -q -p 3.12 --clear .venv
VIRTUAL_ENV=.venv "$UV" pip install -q --no-config -r "$REQS"
.venv/bin/python -c "import torch, transformers, inspect_ai; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'inspect', inspect_ai.__version__)"
