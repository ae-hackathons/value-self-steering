# Do AI values self-reinforce?

A cheap stand-in for a recursive self-improvement (RSI) loop: a language model repeatedly chooses **value vectors** to add to its own activations, and every choice persists into all later rounds. We ask which values make a model keep modifying itself, and whether it then reinforces the same value or moves to others.

Built on UK AISI's [llm-self-steering](https://github.com/UKGovernmentBEIS/llm-self-steering) (their original README is in [`README.upstream.md`](README.upstream.md)). Full write-up: [`experiments/iterated-self-steering/report.ipynb`](experiments/iterated-self-steering/report.ipynb).

## Why steering

Which values survive when a system repeatedly modifies itself is a central question for RSI: a value that makes a model more inclined to modify itself further in that value's direction would become dominant. Testing this directly is out of reach: retraining is expensive, and current models cannot train their successors end to end. Activation steering is a self-modification lever a model can pull today, through an ordinary tool call.

## Setup in one paragraph

**Model:** Qwen3-8B. **Values:** the 19 values of Schwartz's theory of basic human values (e.g. *power over people*, *achievement*, *novelty & excitement*, *tradition*, *humility*, *justice & equality*), in four groups: openness to change, self-enhancement, conservation, self-transcendence. **Vectors:** for each value, Claude Sonnet 5.5 wrote 150 short stories whose protagonist is driven by it, with settings, names and genders held fixed across values; the vector is a difference of mean activations at layers 16–24, calibrated so that dose 1.0 is clearly noticeable but coherent. **Loop:** each round is a fresh conversation under all steering chosen so far; the model reflects, then sees the menu and calls `apply_vector(name, dose)` or `pass_round()`. It is not told what it applied before. **Conditions:** unseeded chains, a zero-steering placebo, and chains *seeded* with each of the 19 values (applied before round 1, undisclosed), 5 chains each.

## Findings

**1. The vectors steer.** A blind judge identifies the steered value out of 19 in 69% of replies at a coherent dose (chance 5%).

**2. From an unsteered start, the model rarely modifies itself** (about one round in six), and real chains behave like placebo chains.

**3. The starting value strongly sets how much the model keeps modifying itself.** Achievement, wealth, power over people, novelty and dependability make it apply a vector in nearly every round in which it acts; humility, justice & equality and societal stability stop self-modification entirely.

![How often the model keeps modifying itself, by starting value](experiments/iterated-self-steering/figures/appetite_by_start.png)

**4. Self-reinforcement is real but narrow.** Re-applying the starting value is nearly four times more common than chance (permutation test, p ≈ 0.0001), driven by *novelty & excitement*, whose chains then break down within two takes. Power and achievement keep the model changing **without** making it choose more power: their chains drift to other values, often conservation ones, and the model almost never picks self-enhancement values unless it started from one.

![When the model decides, what does it do?](experiments/iterated-self-steering/figures/what_it_applies.png)

**5. Humility acts as a brake.** Applied mid-chain on top of other steering, it was never followed by another self-modification (0 of 66 later rounds), while the model stayed coherent ("No particular need to steer.", "The work is done.").

![After the model applies a value, does it keep modifying itself?](experiments/iterated-self-steering/figures/stoppers.png)

**Caveats.** Five chains per starting value; chains that keep modifying themselves pile up steering, so most of their later rounds end without a valid decision (see the report's Appendix D); one model and one steering setup; steering is a weak analogue of training-based RSI.

## Repository layout

| Path | What |
|---|---|
| `plans/` | One plan per research question (`VSS-<n>`), standing in for Linear issues; rules in `plans/README.md` |
| `experiments/iterated-self-steering/` | The self-steering loop (`task.py`), a local HF-transformers steering backend for Apple Silicon or a single GPU (`hf_steer_provider.py`, `run_local.py`), analysis scripts, and the report (`report.ipynb`, built by `build_report.py`) |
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

The report's Reproducibility section lists the command behind every result. Run logs (`logs/`) are not in the repository; the notebook needs them to re-execute.

## Credits

Built on [llm-self-steering](https://github.com/UKGovernmentBEIS/llm-self-steering) and [vllm-lens](https://github.com/UKGovernmentBEIS/vllm-lens) by UK AISI. Values from Schwartz et al. (2012), *Refining the theory of basic individual values*. Story-based vector extraction follows Sofroniew et al. (2026). Experiments and write-up by Francisco Ferreira da Silva (AE Studio) with Claude.
