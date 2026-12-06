#!/usr/bin/env bash
# SPEC §6 Phase 7: final runs. Arms A0–A5 (+A6) x {nsl, unsw} x seeds 5009–5013, full stream, frozen
# hyperparameters (ueft/config.py presets), plus the shift streams (§7.2) and the labelled analyst arm.
# Only these full runs count for the Done-when gates and the thesis tables (local runs are dev proxies).
#
# Env overrides:
#   PY=python  SEEDS=5009-5013  CUDA=0
#   UNSW_EPOCHS=800      initial epochs for UNSW (SPEC §2 G9). A0 runs at both 800 and 300 so the choice can be
#                        made from REPRO.md; set this to the winner and re-run the UNSW arms if it is 300.
#   STAGES="grid repro arms shift analyst deviations sweep aggregate"   any subset, in this order.
#   GRID_LIMIT=0         stream_limit for the §7.3 grid (0 = full stream; e.g. 20000 for a cheaper grid).
# grid: scripts/grid.py tunes tau_acc x conf_hi_a x buffer_mult on tuning seeds 101,102 (NSL, stream ground truth
# only) and writes results/grid/winner.json. If that file exists, its flags are added to EVERY run below (they only
# act on the gated arms), so all arms and both datasets use the same frozen values. Delete it to use the presets.
#   ARMS="A0 A1 A3 A4 A5 A6"  SHIFT_ARMS="A0 A3 A4 A5"
#   A2 is left out by default: after the Phase 1 K = 1 fallback its flags equal A3's, so its runs would be
#   bit-identical (add it to ARMS to show that explicitly).
# Runs reuse the cached post-initial-training checkpoint per (dataset, seed) (ckpt/), so every arm starts
# from the same model. A run whose result JSON already exists is skipped (safe to resume after a timeout).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
SEEDS=${SEEDS:-5009-5013}
CUDA=${CUDA:-0}
UNSW_EPOCHS=${UNSW_EPOCHS:-800}
STAGES=${STAGES:-"grid repro arms shift analyst deviations sweep aggregate"}
GRID_LIMIT=${GRID_LIMIT:-0}
ARMS=${ARMS:-"A0 A1 A3 A4 A5 A6"}
SHIFT_ARMS=${SHIFT_ARMS:-"A0 A3 A4 A5"}

NSL="--dataset nsl"
UNSW="--dataset unsw --epochs $UNSW_EPOCHS --flip_percent 0.05 --sample_interval 2784"   # README command (G9)

has() { [[ " $STAGES " == *" $1 "* ]]; }

if has grid; then
  $PY scripts/grid.py --cuda "$CUDA" --stream_limit "$GRID_LIMIT"
fi
GRID_FLAGS=""
if [[ -f results/grid/winner.json ]]; then
  GRID_FLAGS=$($PY -c "import json; print(' '.join(json.load(open('results/grid/winner.json'))['flags']))")
  echo "frozen grid flags: $GRID_FLAGS"
fi

# run ARM DATASET-FLAGS [extra flags...]; skips seeds whose result file exists
run() {
  local arm=$1 ds=$2; shift 2
  $PY run.py --preset "$arm" $ds --seeds "$SEEDS" --cuda "$CUDA" --skip_existing $GRID_FLAGS "$@"
}

if has repro; then   # Phase 0 reproduction: UNSW at both epoch settings (tagged)
  run A0 "$NSL"
  run A0 "--dataset unsw --epochs 800 --flip_percent 0.05 --sample_interval 2784" --tag e800
  run A0 "--dataset unsw --epochs 300 --flip_percent 0.05 --sample_interval 2784" --tag e300
fi

if has arms; then    # main ablation table (static streams)
  for arm in $ARMS; do
    run "$arm" "$NSL"
    run "$arm" "$UNSW"
  done
fi

if has shift; then   # S1 benign-mode holdout (both datasets), S2 attack-family holdout (NSL only)
  for arm in $SHIFT_ARMS; do
    run "$arm" "$NSL"  --shift benign_holdout
    run "$arm" "$UNSW" --shift benign_holdout
    run "$arm" "$NSL"  --shift family_holdout
  done
fi

if has analyst; then # separate, clearly labelled arm: USES stream labels (review_budget, SPEC §4.4)
  run A4 "$NSL"  --shift benign_holdout --review_budget 0.10 --tag rb0.10
  run A4 "$UNSW" --shift benign_holdout --review_budget 0.10 --tag rb0.10
fi

if has deviations; then  # full-run evidence for each recorded deviation vs the spec setting (results/PROGRESS.md)
  run A1 "$NSL"  --prototypes auto --tag kauto        # Phase 1: spec multi-prototype K (fallback chose K = 1)
  run A1 "$UNSW" --prototypes auto --tag kauto
  run A3 "$NSL"  --calib single --tag t1              # Phase 2: spec single temperature (chosen: classwise)
  run A3 "$NSL"  --fix_pi 0.5 --tag pi05              # Phase 3: fixed mixing weight (tested, not adopted)
  run A5 "$NSL"  --buffer_mult 3 --tag m3             # Phase 5: spec reservoir cap 3·|X0| (chosen: 0.2)
fi

if has sweep; then   # Phase 0 motivation: A0 RandomFlip sensitivity, NSL
  for f in 0 0.05 0.1 0.2 0.3; do
    run A0 "$NSL" --flip_percent "$f" --tag "flip$f"
  done
fi

if has aggregate; then
  $PY scripts/aggregate.py --plots results/plots
fi
