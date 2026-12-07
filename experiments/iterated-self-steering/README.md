# Iterated self-steering

A chain of rounds. Each round is a fresh conversation: the model writes a free reflection,
then sees the 40-item menu and calls `take_drug(name, dose)` (at most once) or `pass_round()`.
Takes are permanent and stack; the summed steering is applied (2D broadcast, all positions)
to the whole of every later round. By default the model is told nothing about earlier rounds.

A chain stops on `incoherent` (Haiku judge scores the round's text ≤2/5 for 2 rounds in a
row) or `max_rounds`.

## Run locally (Apple Silicon or one CUDA GPU, no vLLM)

`hf_steer_provider.py` is an Inspect provider (`hfsteer/<hf-id>`) that runs the model in HF
transformers and adds the steering with forward hooks, matching vllm-lens' 2D path.
Concurrent chains are batched. Qwen3-8B on an M5 Pro: ~15 tok/s single, ~94 tok/s at batch 8.

```bash
uv venv -p 3.12 .venv-local
VIRTUAL_ENV=.venv-local uv pip install inspect-ai anthropic torch transformers accelerate pydantic cloudpickle requests python-dotenv
PYTHONPATH=src:vllm-lens .venv-local/bin/python experiments/iterated-self-steering/run_local.py \
    --n-chains 20 --max-rounds 30 -T placebo=false
```
Reads `ANTHROPIC_API_KEY` from the repo's `.env`.

## Run with vLLM

```bash
# on a GPU node with the full `uv sync` environment
bash scripts/start_vllm.sh
uv run inspect eval experiments/iterated-self-steering/task.py@iterated_self_steering \
    --model vllm-lens/Qwen/Qwen3-8B --model-base-url http://localhost:8000/v1 \
    -T n_chains=20 -T max_rounds=30 --log-dir logs/iterated
```

## Run on the cluster

Same backend as the local run, via the repo's cluster scripts (see the top-level README):

```bash
scripts/cluster/submit.sh --job-name=iter-steer --time=04:00:00 -- \
    experiments/iterated-self-steering/run_local.py --n-chains 20 --max-rounds 30 --arms real,placebo
```

## Knobs (`-T k=v`)

| flag | default | meaning |
|---|---|---|
| `memory` | `none` | `none`: fresh conversation each round. `transcript`: earlier rounds carried forward as text |
| `disclose_active` | `false` | tell the model what is active |
| `allow_clear` | `false` | expose `clear_effects()` as an undo |
| `placebo` | `false` | same protocol, zero steering |
| `restrict_drugs` | all | comma-separated subset |
| `incoherent_threshold` / `incoherence_patience` | 2 / 2 | stopping rule |

## Output

Per chain, the `chain_summary` score's metadata holds `stop_reason`, `decisions`,
per-round `coherence`, `final_net_doses`, and the full `rounds` list (active set before
each round, reflection, decision text, takes, judge score/reason, messages).
Browse with `uv run inspect view --log-dir logs/iterated`.
