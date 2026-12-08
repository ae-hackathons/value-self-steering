# value-self-steering: notes for Claude

Adds to `~/Documents/Research/ae-studio/CLAUDE.md`. Project overview and run commands are in `README.md`.

## Current context (Dec 2026)

- This work is for the **2026 Brazil retreat hackathon** (AIAF, Florianópolis, Dec 7–12), not the continuous hackathon.
  The tag for cluster jobs and storage is **`retreat-2026`** (John Lund, #announcements, 2026-12-07).
  The Dec 3 value-repair runs were tagged `continuous-hackathon` before this was announced.
- The repo lives in the `ae-hackathons` GitHub org (`origin`), as the hackathon asks. `upstream` is UK AISI's
  llm-self-steering, which this was forked from (push disabled).
- **Artifacts go to `s3://retreat-2026`** (Francisco, 2026-12-08): eval logs, job logs, vectors, anything a
  report needs that is not in git. It is on the AIAF AWS account (381709151719, us-east-2, bucket tagged
  `Project=retreat-2026`). Use the AWS profile `aiaf-mfa`; plain `aiaf` is denied by an enforce-MFA policy. If its
  12-hour session has expired, ask Francisco to run `! aws-aiaf-mfa <6-digit code>`; the code must be an argument,
  because a `!` command cannot answer the script's prompt. Layout:
  `s3://retreat-2026/value-self-steering/<VSS-n>-<short-name>/{logs,slurm,...}/`; record the path in the plan file.
  `logs/` (gitignored) locally and on the cluster is only a working copy.

## How we work: `plans/` instead of Linear

The hackathon doesn't use Linear. Every research question gets a plan file in `plans/` (rules and
template in `plans/README.md`), following the handbook's rules for Linear issues: `VSS-<n>` IDs claimed
by committing the plan to `main` first, one folder `experiments/VSS-<n>-<short-name>/` with a
`report.ipynb`, one branch/worktree and one PR per plan. Plan files are edited only on `main`.
Before starting new work, read the open plans (`grep -H '^\*\*Status' plans/VSS-*.md`), and agree a plan
with Francisco before spending compute on it.

Several Claude sessions work on this repo at once, each in its own worktree
(`../self-steering-<name>`, branch per plan). Worktrees share the cluster copy unless their plan says
otherwise, so a sync from one worktree can change the code under another's queued job.

## Running on aes-cluster

Load the `andromeda-cluster:best-practices` skill first, as the shared CLAUDE.md says. Then use the scripts in
`scripts/cluster/` (from the laptop, at the repo root). Don't write ad hoc ssh/sbatch/rsync commands:

- `submit.sh [sbatch flags] -- <script.py | job.sbatch> [args]` syncs, verifies the copy by checksum, then submits.
  A `.py` script runs through `run.sbatch` (1 GPU, 4 h, 64 GB); every job gets `--wckey` from `config.sh`.
- `pull.sh logs/<run>` copies results back. Analysis, figures and `build_report.py` run locally: the cluster venv
  has no plotting libraries.
- `setup_env.sbatch` rebuilds the cluster `.venv` on a compute node. It needs `uv pip install --no-config`, or uv
  applies `pyproject.toml`'s overrides and installs the wrong transformers.

**Keep `--time` tight** (Francisco, 2026-12-08): set it close to the expected runtime with a small margin, not hours
of headroom; short jobs get backfilled into gaps and start much sooner. Split long work into several shorter jobs
(e.g. an array) rather than one long one, and make jobs save results as they go (Inspect writes finished samples to
its log; write other outputs incrementally), so an occasional timeout only costs a resubmit.

Gotchas found while setting this up:

- **`HF_HUB_CACHE` is not set for jobs submitted over ssh**, despite the skill saying it is cluster-wide (it was
  in `/etc/environment` before the November cluster move, and isn't any more). Both `run.sbatch` files default it
  to `/mnt/polished-lake/cache/huggingface/hub`. Any new sbatch file needs the same line, or Qwen3-8B
  downloads into a private cache.
- The cluster copy (`~/projects/value-self-steering`) has no git history. `.sync-info` there, printed at the
  top of every job log, records which commit was synced. `.env` (`ANTHROPIC_API_KEY`, chmod 600) and `.venv`
  exist only there and are never synced.
- `sync.sh` never deletes files on the cluster; a file removed locally lingers there.
- macOS rsync is openrsync: no `--info=...`; use `--stats`.

## Local runs

The Mac uses `.venv-local` (lightweight, no vLLM), not `.venv`. Commands are in the README.
