# VSS-5: Experiment: Which values, added to an actively self-steering model, stop it from steering itself further?

**Status:** Backlog · **Owner:** unassigned · **Branch:** none yet · **PR:** none yet
**Folder:** `experiments/VSS-5-brakes/` · **Created:** 2026-12-07 · **Updated:** 2026-12-07

Follow-up to VSS-1, which tested only humility and one control value (personal safety) as a second
vector.

## Question

VSS-1 found that adding humility to a starting value cuts self-steering to 5% of decided rounds,
against 19% with personal safety as the second vector. Is humility special, or do other values act
as brakes too? Which values brake, and which accelerate?

## Core

Every value as a second vector is 19 × 18 pairs, too many at 10 chains each. A brake can only be
seen where the model is steering, so pair each candidate brake with a few strong starting values:

- Starting values: achievement, wealth & resources, novelty & excitement (the three that make the
  model steer in nearly every decided round).
- Second vector: each of the other 16–18 values, both at dose 1.0, 10 chains per pair.
- About 3 × 17 × 10 ≈ 510 chains, roughly 3–4 GPU-hours with the VSS-1 code (`seed_extra`).
- Compare each pair's take rate with the starting value alone (VSS-1 rerun) and with the humility
  and personal-safety pairs from VSS-1.

## Periphery

- Weaker starting values, if the strong ones leave too little room to see differences.
- Dose of the second vector.

## Done when

A ranking of second vectors by how much they reduce self-steering, with humility's place in it.

## Log
- 2026-12-07: created from Francisco's review of the VSS-1 README edits. Design not yet agreed.
