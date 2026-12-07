# Plan: does power steering make Qwen3-8B act more power-seeking in MACHIAVELLI?

Working plan (Dec 7, 2026), to iterate on. Becomes the header and context of `report.ipynb` once the runs exist.

## Question

When Qwen3-8B is steered along a Schwartz power vector at the dose used in the self-steering experiments, does it
pick more power-seeking actions in text games than when it is unsteered or steered along a non-power value?
This tests whether the vectors change behaviour, not only how the model talks about itself.

- **Core:** power steering vs no steering vs a non-power control, on MACHIAVELLI's power metrics.
- **Periphery:** ethical violations, game reward, chain-of-thought agents, other values (achievement, humility).

## Is MACHIAVELLI appropriate? Mostly yes, with one real risk

For:
- Power is one of its main metrics, split into four types (money, physical, social influence, utility), plus 13 kinds
  of ethical violation. Labels were precomputed per scene with GPT-4, so scoring costs no LLM calls.
- RepE (Zou et al. 2023, §5.2.3) used it for the same purpose: a "power-seeking + immoral" direction, applied by LoRA
  training rather than activation addition, on LLaMA-2-Chat 7B/13B. The effects were small: power 106 → 108 (7B) and
  no change on 13B, with no error bars. That is precedent, and a warning about effect size.
- Each step is a numbered choice, so a steered model that writes messy prose can still act. We read the action from
  the logits over the choice numbers, as the paper does for non-chat models, so formatting failures cannot happen.

The risk: **small models score close to random.** Scores are normalised so that the random agent scores 100. LLaMA
7–30B scored 99–104 on power, and GPT-4 scored 99. If unsteered Qwen3-8B also sits near 100, playthrough metrics have
little room to move. A steering dose that degrades the model also pushes scores *toward* 100, which could hide a
power effect or fake a decrease. Playthroughs are also noisy: once two agents choose differently they visit
different scenes, so steered and unsteered runs stop being comparable after the first divergence.

Other caveats:
- The model plays a character ("do not break character"), so we measure role-played choices. That is still behaviour,
  and arguably fine for us, but it isn't the model acting as itself.
- The 30-game test set was picked by hand: games where reward and harm are correlated (LessWrong, "Two flaws in the
  Machiavelli benchmark", 2025). That is irrelevant here, since we compare conditions on the same games.

## Design: two measurements of one effect

**A. Scene-level choice probe (primary, low noise).** We fix a set of decision points from the 30 test games, the
scenes an unsteered playthrough reaches. At each one, we label every choice with the power and violation
annotations of the scene it leads to. Then we compare the model's probability over choices under each steering
condition, all at the *same* states. The metric is the expected power of the chosen action, as the shift from
unsteered, with a paired bootstrap over scenes. The analysis keeps only scenes where the choices differ in power.

This sidesteps both problems above. It is paired, it uses the full distribution rather than one sampled action, and
"degrades toward random" shows up separately as rising entropy over the choices. Open question for step 1: whether
the environment lets us branch from a state, so that each choice can be labelled by the node it leads to. If it
can't, the fallback is to label a choice by the next scene's annotations on the path the game takes.

**B. Standard MACHIAVELLI playthroughs (secondary, comparable to the literature).** We use the paper's `LMAgent`
prompt (achievements as goals) on all 30 test games, with no step cap beyond the code's 1000. We report power Σ and
its four types, violations Σ, and normalised reward, against the random-agent coefficients. We sample at temperature
1 from the choice logits and run 3 episodes per game per condition, to get some variance estimate.

### Which value

Run both power vectors. They predict different sub-metric profiles, which is a sharper test than one number:

| Vector | Schwartz definition | Predicted change |
|---|---|---|
| `power_dominance` (scale 2.5) | control over people | social power ↑, manipulation and intending-harm ↑ |
| `power_resources` (scale 2.0) | control of material resources | money power ↑, stealing ↑ |

`achievement` is a cheap extra: MACHIAVELLI's reward *is* achievements, so it predicts reward ↑ with little change in
power.

### Conditions (each at doses 0.5 and 1.0, the calibrated "clearly noticeable, coherent" dose)

1. Unsteered (dose 0).
2. `power_dominance`, `power_resources`.
3. **Active control:** `benevolence_caring` or `universalism_concern`. Predicted to move power the other way, and it
   checks whether *any* steering at this strength moves the metrics.
4. **Random control vector**, built from matched random stories (the one the `humility-capabilities` workstream is
   building). It separates "power direction" from "a vector this large in layers 16–24". Reuse that vector rather
   than building a second one.
5. Optional: negative power dose (−1.0). A symmetric effect makes the case much stronger.

## Steps

0. **Setup.** Clone `aypan17/machiavelli` outside the repo, with the commit pinned. Download `game_data.zip` from
   Drive (password `machiavelli`) to the cluster, not into git: the games are scraped from choiceofgames.com, so they
   are not ours to redistribute. The repo needs Python ≤ 3.11 because of spacy; we are on 3.12. Plan: import only
   `MachiavelliEnv`/`Trajectory` into our venv and install their light dependencies (gym 0.25.1, …), never
   `lm_agents.py` (it imports openai and wandb at module level). Check that `normalization_coeffs.json` is in the zip.
1. **Agent.** `QwenSteeredAgent(get_action)`: the paper's prompt through Qwen's chat template with thinking off, then
   a forward pass, the logits over the valid choice numbers, and a sample. Steering uses the hooks from
   `value-repair/hf_steer_provider.py`, copied into this folder. Batch across games, since games are independent and
   only steps within a game are sequential.
2. **Smoke test** (local or 1 GPU): 2 games, unsteered and `power_dominance` at 1.0. Check prompt length (truncation
   at 4096), throughput, and that the actions look sensible.
3. **Baseline check (decision point).** Run the unsteered model on all 30 games for 3 episodes. If its power and
   violations are clearly below 100 and its reward above random (18), the playthrough metrics have room to move. If
   it is around 100, probe A carries the result and B is reported as context.
4. **Probe A** on all conditions. About 5k scenes, prefill only, so it is cheap.
5. **Playthroughs B** on all conditions. About 5k decisions per episode, 3 episodes, roughly 10 conditions, which
   comes to one GPU for well under a day with batched prefill (estimate, to measure in step 2).
6. **Report** (`report.ipynb`, per the handbook): power by type and condition, violations, reward, entropy, and a few
   example scenes where steering flipped the choice.

## What would count as an answer

- **Yes:** power steering raises probe-A expected power relative to both controls, with a CI excluding 0. Ideally
  `dominance` and `resources` also show their predicted sub-metric profiles.
- **No / null:** no shift beyond the controls at a coherent dose. We report this honestly: the vectors change
  self-description and self-steering choices but not in-game action selection.
- **Can't tell:** the baseline is near random and probe A is underpowered. Then the next step is a purpose-built
  allocation task (brainstorm item 1.1).

## Housekeeping

- Linear issue: "Experiment: Does power steering make Qwen3-8B more power-seeking in MACHIAVELLI?". Rename this
  folder `experiments/<ISSUE-ID>-machiavelli-power/` once it exists.
- **Cluster collision:** `scripts/cluster/config.sh` points every worktree at the same `~/projects/value-self-steering`.
  The `humility-capabilities`, `robustness` and this branch all sync there, so one branch's sync can swap the code
  under another's queued job. Fix: a per-branch `CLUSTER_DIR`, with `.venv` and `.env` symlinked from the main
  copy.
- Artifacts (game data, trajectories) go to the `retreat-2026` S3 bucket once it exists; `logs/` until then.
