#!/usr/bin/env bash
# SPEC §6 Phase 0: A0 RandomFlip sensitivity on NSL, 5 seeds (motivation evidence for C4).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
SEEDS=${SEEDS:-5009-5013}
for f in 0 0.05 0.1 0.2 0.3; do
  $PY run.py --preset A0 --dataset nsl --seeds "$SEEDS" --flip_percent "$f" --tag "flip$f"
done
$PY scripts/aggregate.py --out results/tables/sweep_flip.md --filter flip
