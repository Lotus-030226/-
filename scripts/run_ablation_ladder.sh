#!/usr/bin/env bash
set -uo pipefail
# Run the Stage 0 ablation ladder on the PC, one rung at a time (seed 42, batch 32, no test evaluation).
# Usage: scripts/run_ablation_ladder.sh   (logs to outputs/logs/ladder.log)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$SCRIPT_DIR/run_remote_train.sh"
COMMON=(--wait --seed 42 --batch-size 32 --skip-test)

rung() {  # name step overrides...
    local name="$1" step="$2"; shift 2
    local args=()
    for o in "$@"; do args+=(--set "$o"); done
    "$RUN" "${COMMON[@]}" --name "$name" --ablation-step "$step" ${args[@]+"${args[@]}"}
    echo "RUNG_${name}_EXIT=$?"
}

BASE=(train.dice_weight=0 train.optimizer=adam train.scheduler=constant train.use_augment=false)
rung abl-r0-baseline   "R0 baseline: CE, Adam, constant lr, no augmentation" "${BASE[@]}"
rung abl-r1-dice       "R1 + soft Dice loss"                                 train.optimizer=adam train.scheduler=constant train.use_augment=false
rung abl-r2-adamw      "R2 + AdamW (weight decay)"                           train.scheduler=constant train.use_augment=false
rung abl-r3-cosine     "R3 + warmup and cosine schedule"                     train.use_augment=false
rung abl-r4-augment    "R4 + rotation/scale augmentation (current version)"
# Baseline with two more seeds (the current version already has seeds 43 and 44 from the multi-seed run).
for sd in 43 44; do
    "$RUN" --wait --seed "$sd" --batch-size 32 --skip-test --name "abl-r0-baseline-s$sd" --ablation-step "R0 baseline: CE, Adam, constant lr, no augmentation" \
        --set train.dice_weight=0 --set train.optimizer=adam --set train.scheduler=constant --set train.use_augment=false
    echo "RUNG_abl-r0-baseline-s${sd}_EXIT=$?"
done
echo "LADDER_DONE"
