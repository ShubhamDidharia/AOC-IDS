#!/usr/bin/env bash
# Phase 4 reduced dev runs (NSL, seeds 5009-5011, first 20k stream rows): static A4 + S1/S2 for A0, A3, A4.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
C="--dataset nsl --seeds ${SEEDS:-5009-5011} --stream_limit ${LIMIT:-20000}"
$PY run.py --preset A4 $C
for shift in benign_holdout family_holdout; do
  for arm in A0 A3 A4; do
    $PY run.py --preset $arm --shift $shift $C
  done
done
