# Project: UEFT-IDS on top of AOC-IDS

@SPEC.md

## Working rules
- SPEC.md is the source of truth. Work one phase at a time (§6). Never start the next phase until the current phase's Done-when passes.
- Never edit online_training.py or utils.py.
- Never use the test set for tuning (§7.3). Never implement §10 items.
- After each phase: run `pytest -q`, update results/PROGRESS.md (phase, status, key numbers, open issues), then stop and summarise for me.
- Before starting work in a new session, read results/PROGRESS.md.
- Ask me before any change to backbone, loss, optimiser, or dataset files.