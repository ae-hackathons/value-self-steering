# Plans: our own Linear

The hackathon doesn't use Linear, so each research question gets a plan file here instead. The
rules are the alignment handbook's rules for Linear issues (see `~/Documents/Research/ae-studio/CLAUDE.md`),
with a file standing in for the issue.

## Rules

- **One plan per research question**, in `plans/VSS-<n>-<short-name>.md`. The title starts with its
  type: `Experiment:`, `Chore:` or `Spike:`. The body states the question, what is core and what is
  periphery, and is scoped to one week or less. Several runs answering one question share one plan.
- **IDs are claimed on main.** Take the next free number (`ls plans/`), create the file in the main
  checkout and commit it to `main` straight away, before starting work, so two sessions never take
  the same number.
- **Plan files are edited only on `main`**, in the main checkout, in commits that touch nothing but
  `plans/`. Never edit them on a feature branch: status has to live in one place. Keep the header
  current (status, branch, PR) and add dated entries to the log as the work moves.
- **One folder per plan:** `experiments/VSS-<n>-<short-name>/`, holding the scripts and a required
  `report.ipynb` (the handbook's report rules apply: header, a takeaway after every figure,
  conclusion, "AI generated, reviewed by <name>"). Work happens in scripts; the notebook holds the
  final analysis and figures. Older folders (`iterated-self-steering`, `schwartz-value-vectors`,
  `value-repair`) predate this and keep their names.
- **One branch and worktree per plan**, merged through a PR linked from the plan.
- **Statuses:** `Backlog`, `Todo`, `In Progress`, `In Review`, `Done`, `Canceled`. A null result,
  or "could not be answered, and why", is a valid way to finish.
- **Discuss before running.** A plan is agreed with Francisco before compute is spent on it.

List every plan with its status: `grep -H '^\*\*Status' plans/VSS-*.md`

## Template

```markdown
# VSS-<n>: Experiment: <the question, as a question>

**Status:** Todo · **Owner:** <who> · **Branch:** <branch> (worktree `../<dir>`) · **PR:** none yet
**Folder:** `experiments/VSS-<n>-<short-name>/` · **Created:** <YYYY-MM-DD> · **Updated:** <YYYY-MM-DD>

## Question
## Core
## Periphery
## Plan
## Done when / when to stop
## Log
- <YYYY-MM-DD>: created.
```
