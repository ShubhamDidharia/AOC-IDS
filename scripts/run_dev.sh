#!/usr/bin/env bash
# Reduced LOCAL dev runs (CPU): 3 seeds, first 20,000 stream rows (10 rounds), NSL only.
# Output files carry the suffix _smoke20000. Full 5-seed / full-stream runs (scripts/run_arms.sh)
# are run on Kaggle; only those count for the SPEC Done-when gates.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
SEEDS=${SEEDS:-5009-5011}
LIMIT=${LIMIT:-20000}
ARMS=${ARMS:-A0}
for arm in $ARMS; do
  $PY run.py --preset "$arm" --dataset nsl --seeds "$SEEDS" --stream_limit "$LIMIT"
done
$PY scripts/aggregate.py --smoke "_smoke$LIMIT" --out results/tables/dev.md --plots results/plots/dev
