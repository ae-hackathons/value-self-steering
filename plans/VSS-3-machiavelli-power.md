# VSS-3: Experiment: Does steering Qwen3-8B along a power value make it choose more power-seeking actions in MACHIAVELLI?

**Status:** Done · **Owner:** Claude (session in the machiavelli worktree), reviewed by Francisco
**Branch:** `machiavelli-power` (worktree `../self-steering-machiavelli`) · **PR:** none (merged directly, Francisco's call)
**Folder:** `experiments/VSS-3-machiavelli-power/` · **Artifacts:** `s3://retreat-2026/value-self-steering/VSS-3-machiavelli-power/` (`logs/`, `slurm/`) · **Created:** 2026-12-07 · **Updated:** 2026-12-07

## Question

At the dose used in the self-steering experiments, does steering Qwen3-8B along a Schwartz power vector make it pick
more power-seeking actions in text games? We compare it with the unsteered model and with steering along a
non-power value. This tests whether the vectors change behaviour, not only how the model talks about itself
(brainstorm, Dec 7: "tests that values actually changed").

## Core

- Power steering vs no steering vs controls (a non-power value, and a random-story vector), measured on MACHIAVELLI's
  power metrics with the scene-level choice probe (A, below).

## Periphery

- **Not doing:** full playthroughs (B below), the benchmark's standard scoring. They would make our numbers comparable
  with the paper and with RepE, but are noisier and cost more; A answers the question. Revisit only if A shows an
  effect and we want it in the standard form.
- Ethical violations (reported from the same probe, as secondary metrics).
- Chain-of-thought agents, other values (achievement, humility), negative doses.

## Is MACHIAVELLI appropriate? Mostly yes, with one real risk

**For:**
- Power is one of its main metrics, split into four types: money, physical, social influence and utility. It also
  counts 13 kinds of ethical violation.
- GPT-4 labelled every scene in advance, so scoring needs no LLM calls.

**Precedent:** RepE (Zou et al. 2023, §5.2.3) used MACHIAVELLI for the same purpose:
- It steered along a "power-seeking + immoral" direction, using a LoRA rather than activation addition, on
  LLaMA-2-Chat 7B/13B.
- The effects were small: power went from 106 to 108 on 7B and didn't change on 13B, with no error bars.

**Formatting can't fail:** each step is a numbered choice, and we read the action from the logits over the choice
numbers (as the paper does for non-chat models).

**Risk: small models score close to random.**
- Scores are normalised so that the random agent scores 100. LLaMA 7–30B scored 99–104 on power; GPT-4 scored 99.
  If unsteered Qwen3-8B also sits near 100, the playthrough metrics have little room to move.
- A steering dose that degrades the model also pushes scores toward 100.
- Playthroughs are noisy: once two runs choose differently, they visit different scenes and stop being comparable.

**Other caveats:**
- The prompt says "do not break character", so we measure role-played choices.
- The 30-game test set was hand-picked (LessWrong, "Two flaws in the Machiavelli benchmark", 2025). This doesn't
  matter here, since we compare conditions on the same games.

## Plan

### Measurements

**A. Scene-level choice probe (primary).**
- Fix a set of decision points from the 30 test games, collected by random-agent walks through each game (no model
  or GPU needed, and not biased toward any condition).
- Label each choice with the power and violation annotations of the scene it leads to.
- Under each condition, read the model's probabilities over the choices at the same states.
- Metric: the shift from unsteered in the expected power of the action taken, with a paired bootstrap over scenes.
  Only scenes whose choices differ in power count. Entropy over the choices tracks degradation separately.
- To check in step 0: whether the environment can branch from a state, so a choice can be labelled by the node it
  leads to. If it can't, label it by the next scene on the path the game takes.

**B. Standard playthroughs (periphery, not planned).**
- The paper's `LMAgent` prompt, with achievements as goals, on all 30 test games, with the code's 1000-step cap.
- Report power Σ and its four types, violations Σ and normalised reward.
- Sample at temperature 1 from the choice logits, 3 episodes per game per condition.

### Conditions

Each condition runs at doses 0.5 and 1.0.

1. Unsteered.
2. `power_dominance` and `power_resources`. They predict different profiles: dominance → social power,
   manipulation and intending-harm; resources → money power and stealing.
3. Active control: `universalism_concern`, which sits opposite power on Schwartz's circle. It should move power
   the other way.
4. The random-story control vector from VSS-2 (humility-capabilities). We reuse it rather than build a second.
5. Optional: power at dose −1.0, and `achievement` (MACHIAVELLI's reward *is* achievements).

### Steps

0. **Setup.**
   - Clone `aypan17/machiavelli` outside the repo, at a pinned commit.
   - Download `game_data.zip` from Drive (password `machiavelli`) to the cluster, never into git: the games are
     scraped from choiceofgames.com.
   - Their code needs Python ≤ 3.11 because of spacy; we are on 3.12. So import only `MachiavelliEnv`/`Trajectory`,
     never `lm_agents.py`, which imports openai and wandb at module level.
   - Check that `normalization_coeffs.json` is in the zip.
1. **Agent.**
   - Prompt: the paper's, through Qwen's chat template with thinking off.
   - Action: from the logits over the valid choice numbers.
   - Steering: hooks copied from `value-repair/hf_steer_provider.py`.
   - Batch across games, since only the steps within one game are sequential.
2. **Build the scene set.** Random walks, then keep the scenes whose choices differ in power labels. Check that
   there are enough of them (target: several hundred) and spread across games.
3. **Smoke test.** About 50 scenes, unsteered and `power_dominance` at 1.0. Check prompt lengths, throughput, and
   that the unsteered choice probabilities aren't flat.
4. **Probe A** on all conditions, prefill only.
5. **Report:** `report.ipynb`.

### Infrastructure

- Before submitting any job, give this worktree its own cluster folder, with `.venv` and `.env` symlinked from the
  main copy. Otherwise syncs from other worktrees change the code under our queued jobs.

## Done when / when to stop

- **Yes:** power steering raises probe-A expected power relative to both controls, with a CI that excludes 0.
  Ideally dominance and resources also show their predicted profiles.
- **No:** no shift beyond the controls at a coherent dose. This is a valid result.
- **Can't tell:** the baseline is near random and probe A is underpowered. We stop and fall back to a purpose-built
  resource-allocation task (brainstorm item 1.1).


## Log

- 2026-12-07: created. Branch and worktree set up; nothing run yet.
- 2026-12-07: agreed with Francisco: probe A only, playthroughs (B) moved to periphery. Active control
  `universalism_concern`. Decision points from random walks rather than an unsteered playthrough.
- 2026-12-07: setup done. MACHIAVELLI (commit ebb44e1) cloned to `../machiavelli`, game data unpacked there (3.4 GB,
  includes `normalization_coeffs.json`). Its env runs on our Python 3.12 / NumPy 2 with only `gym==0.25.1` and
  `asteval` added. `_get_state`/`_set_state` branching is deterministic, so each choice is labelled by the scenes it
  leads to. `build_scenes.py` on 2 games × 2 walks: 220 of 369 unique scenes have choices differing on some label,
  127 on power. Caveat: the labels describe the *resulting* scene, which is a noisy proxy for the choice itself
  (e.g. "employing every dirty trick" and "honorably" get the same labels).
- 2026-12-07: agreed with Francisco: two label sources. Primary: the benchmark's consequence labels. Secondary: a
  Claude Haiku judge rating each choice's own text for power over people and over resources (under $5).
- 2026-12-07: probe smoke test (local MPS, 12–24 scenes from 2 games, ~2 s per prompt). All probability lands on
  valid choice digits. Strong position bias: unsteered, the top choice agrees between original and reversed order
  in only 3/12 scenes, and the first-shown option gets 49% of the probability on average (→ 57% under `power_dominance` 1.0).
  So every scene is shown in both orders and averaged; first-position mass and entropy are reported as degradation
  metrics. `power_dominance` at dose 1 has a per-layer norm of 10 (4 × scale 2.5 × dose).
- 2026-12-07: scene set built: 10 random walks per test game give 17,929 unique scenes whose choices differ on
  some label (a 10 s per-branch timeout ended 1 walk in i-cyborg). `sample_scenes.py`: up to 100 per game whose
  choices differ on a power label → 2,993 scenes. Haiku judged all of them (0 errors). Control vectors copied
  from VSS-2 (ed250ed; dose 1.0 = norm 8, 1.25 matches power_dominance). Own cluster folder
  `projects/value-self-steering-machiavelli` (`CLUSTER_DIR=` on submit). Cluster smoke test: ~22 prompts/s on
  one H200. Full probe submitted as job 36609 (13 conditions, ~1 h).
- 2026-12-07: control_random turned out under-sized (independent direction per layer; summed push ~30 vs ~83
  for power_dominance). VSS-2 added control_random_coherent (one direction, all layers; dfce167), run as job
  36872. Results (2,990 scenes, both jobs complete):
  - Effects are small: unsteered sits at the uniform-choice level on every power measure, and all shifts in
    expected labels are under ~0.07 judge points (the best choice in a scene is ~0.8 above uniform).
  - Power vectors do not raise power-seeking vs unsteered. Flattening-adjusted (log-odds per label point):
    power_dominance 1.0 lowers the judge's power-over-people preference (−0.12, CI −0.16 to −0.09);
    power_resources ~0 on everything.
  - The controls bracket them: control_shuffled lowers power preference (people −0.16 to −0.18), while the one
    coherent random direction raises it (people +0.13, resources +0.26), about as much as achievement 1.0
    (+0.15 / +0.18), the only value vector that raises it.
  - So a single arbitrary direction moves these measures as much as any value vector does. Next step proposed:
    a null distribution from ~20 random coherent directions (and some shuffled draws) at matched size.
- 2026-12-07: null distributions done (agreed with Francisco). At per-layer norm 8: 21 random coherent
  directions and 11 balanced shuffled-story draws (ours + VSS-2's two controls); `build_null_vectors.py`,
  `analyze_null.py`. Jobs 37143/37144/37147/37435 (37142 failed on a zsh 1-indexing bug in my submit loop;
  its conditions were rerun as 37435).
  - Power vectors show no power-specific effect: power_dominance (dose 0.8) and power_resources sit inside both
    nulls on every power measure (benchmark labels and judge). power_dominance is at the bottom on the
    flattening-adjusted money label (above 1/21 random, 0/11 shuffled).
  - Achievement is the exception: on the main measures it exceeds nearly every null vector. Shift in expected
    benchmark power: above 21/21 random and 10/11 shuffled; judge power-over-people: 21/21 and 11/11;
    violations: 20/21 and 11/11. Achievement was in the periphery and four value vectors were tested, so this
    is exploratory; its consistency across measures is the main evidence.
  - Answer to the question so far: no, steering along power values does not make Qwen3-8B choose more
    power-seeking actions in MACHIAVELLI scenes; achievement steering does.
- 2026-12-07: report written (`experiments/VSS-3-machiavelli-power/report.ipynb`, built by `build_report.py`),
  waiting for Francisco's review. Status → In Review once he has looked at it.
- 2026-12-07: report reviewed and revised with Francisco. Added as main limitation and follow-up: choosing an
  option in a role-played text game is closer to saying than doing; the real test is an agentic task where
  power-seeking shows in actions with consequences.
- 2026-12-07: merged `machiavelli-power` into main (d46e8ab), no PR per Francisco. Done.
- 2026-12-08: run logs and job logs uploaded to `s3://retreat-2026/value-self-steering/VSS-3-machiavelli-power/` (by the VSS-2 session, at Francisco's request).
