#!/usr/bin/env bash
set -uo pipefail
# Leave-one-vendor-out with extra seeds (43, 44) for all four vendors. Seed 42 runs already exist.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$SCRIPT_DIR/run_remote_train.sh"
X=data/MNMS_preprocessed_2D_v2
for s in 43 44; do
    for v in Siemens Philips GE Canon; do
        lv=$(echo "$v" | tr 'A-Z' 'a-z')
        "$RUN" --wait --seed "$s" --batch-size 32 --skip-test --name "lovo-$lv-s$s" \
            --ablation-step "LOVO: ACDC + M&Ms without $v, seed $s" \
            --set "train.extra_sources=[{path: $X, exclude_vendors: [$v]}]"
        echo "RUNG_lovo-${lv}-s${s}_EXIT=$?"
    done
done
echo "LOVOSEEDS_DONE"
