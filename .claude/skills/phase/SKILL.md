---
name: phase
description: Run one SPEC.md implementation phase end to end (plan, implement, test, report Done-when). Use when the user types /phase N.
argument-hint: "[phase number 0-7]"
disable-model-invocation: true
---

# Run SPEC.md Phase $ARGUMENTS

Follow these steps in order. Do not skip any and do not start another phase.

## 1. Orient
- Read `results/PROGRESS.md` if it exists. If the previous phase is not marked PASSED or FALLBACK-APPLIED, stop and tell the user.
- Re-read SPEC.md §6 "Phase $ARGUMENTS", plus every section it references (§4.x, §7, §8, §11).
- List the files you will create or modify. **Never** list `online_training.py`, `utils.py`, or anything in `*_pre_data/`.

## 2. Plan (wait for approval)
Present:
- Files and functions to add or change, with one line each on why (cite the spec section).
- New flags and their defaults. Defaults must keep the original/legacy behaviour.
- Tests you will write (names + what each asserts).
- Exact commands to run the phase's experiments, with an estimated runtime.
- Risks and the phase's fallback from the spec.

Then **stop and wait for the user to approve.**

## 3. Implement
- Small, focused commits. Type hints and short docstrings that cite spec sections (e.g. `# SPEC §4.4`).
- Put every new behaviour behind a flag in `ueft/config.py`. No forked training loops.
- Reuse the cached initial checkpoints in `ckpt/`. Never retrain the initial model if a checkpoint exists.
- Anything unclear: add `TODO(spec): <question>` and ask the user. Do not invent components.

## 4. Verify
- `pytest -q` must pass (and run in under 2 minutes on CPU).
- Run a **smoke run** on a reduced stream (first 6,000 stream rows, one seed) and show its JSON summary.
- Hand the user the full-run commands. Don't run multi-hour jobs inside this session unless the user asks.

## 5. Report and stop
Once the user has full-run results, invoke the `gate-check` skill. Then append to `results/PROGRESS.md`:

```
## Phase $ARGUMENTS — <PASSED | FAILED | FALLBACK-APPLIED>  (date)
- What changed: …
- Done-when results: <criterion → number vs target → pass/fail>
- Deviations from spec: … (or "none")
- Open issues / TODO(spec): …
```

Stop. Do not begin the next phase.
