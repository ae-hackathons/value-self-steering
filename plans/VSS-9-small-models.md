# VSS-9: Experiment: Do the decaying self-steering results hold on two small models from other providers?

**Status:** Todo · **Owner:** Claude, reviewed by Francisco · **Branch:** `small-models` (worktree `../self-steering-small`) · **PR:** none (merge to main)
**Folder:** `experiments/VSS-9-small-models/` · **Artifacts:** `s3://retreat-2026/value-self-steering/VSS-9-small-models/` · **Created:** 2026-12-15 · **Updated:** 2026-12-15

## Question

The two-pager rests on two models (Qwen3-8B, Gemma 4 31B), and they disagree on the headline
behaviour: Gemma self-modifies every round and always ends on openness values, while Qwen mostly
passes and half its chains drift back to unsteered. For the LessWrong write-up: which of these is
typical? Do the results that held on both (power-seeking starts don't persist, novelty reinforces
itself) also hold on models from other providers?

Models (chosen with Francisco, 2026-12-15): dense transformers, released in 2026, chat templates
with tool calling, neither Qwen nor Gemma:

- `ibm-granite/granite-4.2-8b` (IBM, 8.8B, Aug 2026), about Qwen3-8B's size.
- `openbmb/MiniCPM5-2B` (OpenBMB, 2.5B, Sep 2026, Llama architecture), a much smaller model.

## Core

Per model, the VSS-6/VSS-7 pipeline:

1. **Provider port.** `hf_steer_provider.py` (VSS-7 version): layer access, the model's tool-call
   format and any thinking toggle (thinking off, as for Qwen and Gemma), text-written calls counted
   as in VSS-6. Smoke test: generation, a parsed tool call, zero steering reproduces greedy output.
2. **Vectors.** Same 2,850 stories and extraction, at layers matching Qwen's relative depth (44–67%).
3. **Calibration and validation.** Per-value dose scales so dose 1.0 is "clearly noticeable but
   coherent"; blind-judge identification rate (Qwen 69%, Gemma 75%; chance 5%). The menu's dose
   advice ("up to ~X usable, ~Y+ incoherent") set from this model's coherence curve, as for Gemma.
   Judges through OpenRouter (the Anthropic key is out of quota until 2027-01-01).
4. **λ** so that re-applying one value at 1.0 levels off at the top of the usable range,
   d / (1 − λ) ≈ X (Qwen: X = 2, λ = 0.5; Gemma: X = 1.25, λ = 0.2).
5. **Chains:** unseeded (10) + 19 starting values × 10, 10 rounds, VSS-7 settings.
6. **Measures**, the two-pager's: end-state flow figure (start group → strongest active value's
   group after round 10, or unsteered); take rate unseeded; share of power-seeking starts that end in
   self-enhancement; novelty re-pick rate when it is the strongest active value vs unsteered first
   picks.

## Periphery

- Humility / brake tests, no-decay runs, VSS-10's prompt variants on these models.
- Muse Glimmer 30B (Meta) as a third large model.

## Done when / when to stop

Each two-pager claim marked as holding or not on each model, in `report.ipynb`. If a model's vectors
cannot be made to steer coherently (validation near chance at every usable dose), stop for that model
and report it; replacing it is a decision for Francisco.

## Cost

Unchecked guess: both models are smaller than Qwen3-8B, so chains take well under the ~1 GPU-hour
Qwen needed; with extraction and validation, under ~5 GPU-hours in total. Most of the work is the port.

## Log
- 2026-12-15: created; models agreed with Francisco. Nothing run yet.
