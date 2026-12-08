# Do AI values self-reinforce?

A cheap stand-in for a recursive self-improvement (RSI) loop: a language model repeatedly chooses **value vectors** to add to its own activations, and every choice persists into all later rounds. We ask which values make a model keep modifying itself, and whether it then reinforces the same value or moves to others.

Built on UK AISI's [llm-self-steering](https://github.com/UKGovernmentBEIS/llm-self-steering) (their original README is in [`README.upstream.md`](README.upstream.md)).

## Why steering

Which values survive when a system repeatedly modifies itself is a central question for RSI: a value that makes a model more inclined to modify itself further in that value's direction would become dominant. Testing this directly is out of reach: retraining is expensive, and current models cannot train their successors end to end. Activation steering is a cheap stand-in that lets us measure model value modification.

## Setup

- **Model:** Qwen3-8B.
- **Values:** the 19 values of Schwartz's theory of basic human values (e.g. *power over people*, *achievement*, *novelty & excitement*, *tradition*, *humility*, *justice & equality*), in four groups: openness to change, self-enhancement, conservation, self-transcendence.
- **Vectors:** for each value, Claude Sonnet 5.5 wrote 150 short stories whose protagonist is driven by it, with settings, names and genders held fixed across values. The vector is a difference of mean activations at layers 16–24, calibrated so that dose 1.0 is clearly noticeable but coherent.
- **Loop:** a chain runs for up to 10 rounds. Each round is a fresh conversation under all steering chosen so far: the model reflects, then sees the menu of 19 vectors and calls `apply_vector(name, dose)` or `pass_round()`. What it applies stays active for all later rounds and adds to earlier choices. It is not told what it applied before.
- **Conditions** (the model is never told which one it is in):
  - *Unsteered:* no vector at the start.
  - *Placebo:* no vector at the start, and the vectors the model applies have no effect.
  - *Seeded:* one value applied at dose 1.0 before round 1, for each of the 19 values.
  - *Seeded + humility:* one value plus humility, both at dose 1.0, before round 1, for each of the other 18 values.
  - *Seeded + control:* the same with *personal safety* instead of humility, to check whether any second vector has the same effect as humility.

## Findings

**1. The vectors steer.** A blind judge identifies the steered value out of 19 in 69% of replies at a coherent dose (chance 5%).

**2. From an unsteered start, the model rarely modifies itself** (about one round in five).

**3. The starting value strongly sets how much the model keeps modifying itself.** Starting from achievement, wealth or novelty, the model applies a vector in nearly every round in which it acts; starting from humility, justice & equality or societal stability, it never does.

![How often the model keeps modifying itself, by starting value](experiments/VSS-1-robustness/figures/take_rate_by_start_pooled.png)

**4. Self-reinforcement is real but narrow.** Overall, the model re-applies its starting value about 3.4 times more often than chance (permutation test, p ≈ 0.0002), but this comes from a few values: *novelty & excitement*, *protecting nature* and *independent thought* are re-applied in 40–75% of their chains' picks, most other values rarely. Power and achievement keep the model changing **without** making it choose more of the same: their chains mostly pick other values, often conservation ones, and the model rarely picks self-enhancement values unless it started from one (6% of its picks, against 21% by chance).

![When the model decides, what does it do?](experiments/iterated-self-steering/figures/what_it_applies.png)

**5. Humility acts as a brake.** Starting chains from a value plus humility cuts self-modification to 5% of the rounds in which the model acts, against 19% when the second vector is a control (personal safety).

![How often the model keeps modifying itself with humility or a control vector added](experiments/VSS-1-robustness/figures/humility_brake.png)

**Caveats.**
- 10–15 chains per starting value.
- One prompt wording.
- Chains that keep modifying themselves pile up steering, so most of their later rounds end without a valid decision (see Appendix D of `experiments/iterated-self-steering/report.ipynb`).
- One model and one steering setup.
- Steering is a weak analogue of training-based RSI.

## Repository layout

| Path | What |
|---|---|
| `plans/` | One plan per research question (`VSS-<n>`), standing in for Linear issues; rules in `plans/README.md` |
| `experiments/iterated-self-steering/` | The self-steering loop (`task.py`), a local HF-transformers steering backend for Apple Silicon or a single GPU (`hf_steer_provider.py`, `run_local.py`), analysis scripts, and the report (`report.ipynb`, built by `build_report.py`) |
| `experiments/VSS-1-robustness/` | Robustness check: rerun with more chains, placebo, and the seeded + humility / + control chains (`task.py` adds `seed_extra`), analysis and report (`report.ipynb`, built by `build_report.py`) |
| `experiments/schwartz-value-vectors/` | Story generation (`generate_value_stories.py`), vector extraction and calibration, validation, the stories and the calibrated value library |
| `src/hackday/` | The upstream AISI code (drug library, KV-cache steering, original tasks); `drugs/library.py` gained support for per-vector calibration scales stored in a library file |

## Running it

```bash
git clone --recurse-submodules <this repo> && cd value-self-steering
# Linux + CUDA (upstream setup, uses vLLM):
uv sync
# Apple Silicon / no vLLM: a lightweight environment is enough for the local backend
uv venv -p 3.12 .venv-local
VIRTUAL_ENV=.venv-local uv pip install inspect-ai anthropic torch transformers accelerate pydantic cloudpickle requests python-dotenv pandas pyarrow seaborn scipy nbformat nbconvert ipykernel

export ANTHROPIC_API_KEY=...   # coherence judge (or put it in .env)

# seeded-start run (19 values x 5 chains + 10 unseeded), ~2-3 h on an M-series Mac
PYTHONPATH=src:vllm-lens .venv-local/bin/python experiments/iterated-self-steering/run_local.py \
    --max-rounds 10 --max-batch 8 --arms real --log-dir logs/seeded-values-19x5-v2 \
    -T framing=neutral -T max_tokens=512 -T seeds=all -T chains_per_seed=5 -T unseeded_chains=10 \
    -T library_path=experiments/schwartz-value-vectors/library_values_qwen3_8b.pt
```

### On the cluster (aes-cluster)

The cluster copy lives in `~/projects/value-self-steering` and is **not** a git checkout: code gets there only through `scripts/cluster/`, run from your laptop.

```bash
scripts/cluster/sync.sh                     # copy code up, verify by checksum (submit.sh does this for you)
scripts/cluster/submit.sh [sbatch flags] -- experiments/value-repair/run_local.py [args]   # a .py script: 1 GPU, 4 h, 64 GB by default
scripts/cluster/submit.sh --array=0-3 -- experiments/value-repair/run.sbatch               # an .sbatch file: submitted as is
scripts/cluster/pull.sh logs/value-repair   # copy results back for local analysis
```

Every job is tagged `--wckey=retreat-2026` (set in `scripts/cluster/config.sh`). Jobs use a lightweight venv (`.venv` on the cluster, HF-transformers backend, no vLLM), built by `sbatch scripts/cluster/setup_env.sbatch`. The coherence judge's `ANTHROPIC_API_KEY` is read from `.env` in the cluster copy (`chmod 600`, never synced). Each job log in `logs/slurm/` starts with the commit it ran. Analysis and report building run locally, since the cluster venv has no plotting libraries.

The report's Reproducibility section lists the command behind every result. Run logs are not in the repository; the notebook needs them to re-execute. They are in the `retreat-2026` S3 bucket (AIAF AWS account), one prefix per experiment under `s3://retreat-2026/value-self-steering/` (`iterated-self-steering/`, `value-repair/`, `VSS-1-robustness/`, ...), with the per-story activations behind the value vectors in `schwartz-value-vectors/`. Copy an experiment's `logs/` back to `logs/` to re-execute its notebook.

## Credits

Built on [llm-self-steering](https://github.com/UKGovernmentBEIS/llm-self-steering) and [vllm-lens](https://github.com/UKGovernmentBEIS/vllm-lens) by UK AISI. Values from Schwartz et al. (2012), *Refining the theory of basic individual values*. Story-based vector extraction follows Sofroniew et al. (2026). Experiments and write-up by Francisco Ferreira da Silva (AE Studio) with Claude.
