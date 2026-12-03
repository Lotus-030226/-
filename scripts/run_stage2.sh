#!/usr/bin/env bash
set -uo pipefail
# Stage 2 (data and preprocessing): one change per run on top of the R4 baseline. Seed 42, batch 32, no test evaluation.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$SCRIPT_DIR/run_remote_train.sh"
rung() {  # name step override
    local name="$1" step="$2" ov="$3"
    "$RUN" --wait --seed 42 --batch-size 32 --skip-test --name "$name" --ablation-step "$step" --set "$ov"
    echo "RUNG_${name}_EXIT=$?"
}
rung s2-e21-ctx3      "E2.1 + 2.5D three-slice context"          train.slice_context=3
rung s2-e22a-shift    "E2.2a + random translation 10 percent"    train.translate_frac=0.10
rung s2-e22b-intens   "E2.2b + intensity and gamma augmentation" train.intensity_aug=true
rung s2-e23-oversmall "E2.3 + oversample small targets"          train.oversample_small=true
echo "STAGE_DONE"
