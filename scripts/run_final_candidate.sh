#!/usr/bin/env bash
set -uo pipefail
# Final candidate: ACDC plus all M&Ms cases. Seed 42 already exists as run x1-mnms-all (same config).
# Runs seeds 43 and 44 so the candidate has 3 seeds. Batch 32, no test evaluation.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$SCRIPT_DIR/run_remote_train.sh"
X=data/MNMS_preprocessed_2D_v2
for s in 43 44; do
    "$RUN" --wait --seed "$s" --batch-size 32 --skip-test --name "final-cand-s$s" \
        --ablation-step "A: final candidate, ACDC + all M&Ms, seed $s" \
        --set "train.extra_sources=[{path: $X}]"
    echo "RUNG_final-cand-s${s}_EXIT=$?"
done
echo "FINALCAND_DONE"
