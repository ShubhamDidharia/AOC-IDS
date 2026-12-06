#!/usr/bin/env bash
# SPEC §6 Phase 0 / Phase 7. Runs the arms implemented so far x datasets x seeds 5009-5013.
# Phase 0: A0 only. UNSW is run with both 300 and 800 initial epochs (SPEC §2 G9).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
SEEDS=${SEEDS:-5009-5013}

$PY run.py --preset A0 --dataset nsl  --seeds "$SEEDS"
$PY run.py --preset A0 --dataset unsw --seeds "$SEEDS" --epochs 800 --flip_percent 0.05 --sample_interval 2784 --tag e800
$PY run.py --preset A0 --dataset unsw --seeds "$SEEDS" --epochs 300 --flip_percent 0.05 --sample_interval 2784 --tag e300
$PY scripts/aggregate.py
