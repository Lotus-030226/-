#!/usr/bin/env bash
set -uo pipefail
# E2.2b borderline re-run (seeds 43, 44), then Stage 3 (loss function): one change per run on top of R4. Seed 42 unless noted.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$SCRIPT_DIR/run_remote_train.sh"
rung() {  # name seed step override...
    local name="$1" seed="$2" step="$3"; shift 3
    local args=(); for o in "$@"; do args+=(--set "$o"); done
    "$RUN" --wait --seed "$seed" --batch-size 32 --skip-test --name "$name" --ablation-step "$step" ${args[@]+"${args[@]}"}
    echo "RUNG_${name}_EXIT=$?"
}
rung s2-e22b-intens-s43 43 "E2.2b + intensity and gamma augmentation" train.intensity_aug=true
rung s2-e22b-intens-s44 44 "E2.2b + intensity and gamma augmentation" train.intensity_aug=true
rung s3-e31-sample   42 "E3.1 + per-slice Dice"                  train.dice_mode=sample
rung s3-e31-hybrid   42 "E3.1 + hybrid batch/per-slice Dice"    train.dice_mode=hybrid
rung s3-e32a-topk    42 "E3.2a + top-k cross-entropy (20 pct)"  train.ce_mode=topk
rung s3-e32a-focal   42 "E3.2a + focal cross-entropy (gamma 2)" train.ce_mode=focal
rung s3-e32b-tv06    42 "E3.2b + Tversky beta 0.6"              train.tversky_beta=0.6
rung s3-e32b-tv07    42 "E3.2b + Tversky beta 0.7"              train.tversky_beta=0.7
rung s3-e33-cw       42 "E3.3 + class weights 1/1.5/1.3/1"      "train.class_weights=[1.0, 1.5, 1.3, 1.0]"
echo "STAGE_DONE"
