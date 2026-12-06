---
name: results-report
description: Aggregate results JSONs into thesis-ready tables, plots and an honest findings summary versus the AOC-IDS paper. Use when the user types /results-report.
disable-model-invocation: true
---

# Results report

## 1. Aggregate
Run (or write, if missing) `scripts/aggregate.py`. Produce:
- `results/tables/main.md`: arms A0–A5 (A6 if present) × {NSL, UNSW}. Columns: Acc, Prec, Rec, F1, **FPR**, FPR@95TPR, AUROC, ECE, mean pseudo-label precision over the last 10 rounds. Values as mean ± SD over 5 seeds, 2 decimals.
- Add a "Paper" row with AOC-IDS's published values (NSL 88.90 / 90.81, UNSW 89.19 / 90.14; FPR reconstructed ≈ 20.7 / 11.3) labelled as reported, not re-run.
- `results/tables/shift.md`: S1/S2 results for A0, A3, A4.
- `results/tables/flip_sweep.md`: the λ sensitivity sweep.

## 2. Statistics
- A3 vs A0 and A5 vs A0: paired Wilcoxon signed-rank over seeds on FPR and F1. Report p-values **and** the mean paired difference. State plainly that n = 5 gives low power.
- Never round a non-significant difference into a claim.

## 3. Plots (matplotlib, 300 dpi PNG + PDF, `results/plots/`)
The six plots in SPEC §8. Same colour per arm in every plot; mean line with ±SD shaded band; axis labels with units; no titles inside the image (captions go in the thesis).

## 4. Findings summary (`results/FINDINGS.md`)
- For each SPEC §9 target: met / not met, with the number.
- Which component drove the FPR change (A1 vs A0 = decision head; A2 vs A0 = gate; A3 = combined).
- Negative or mixed results stated directly (e.g. "XAI agreement did not improve FPR; kept as analyst explanation only").
- A threats-to-validity list: per-split scaling (G7), 5 seeds, constructed shift streams, a single backbone.
- No adjectives like "significant" unless p < 0.05; no claims beyond the tables.
