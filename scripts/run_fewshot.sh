#!/usr/bin/env bash
set -uo pipefail
# Few-shot vendor adaptation: train on ACDC plus M&Ms without VENDOR plus N VENDOR cases.
# Evaluate later with: cmr eval-extra --vendors <VENDOR> --exclude-cases-from <run dir of the largest N>.
# Batch 32, no test evaluation; ACDC val picks the best epoch.
# Environment: VENDOR (default Canon), SEEDS (default 42), NS (default "5 10 20").
# Run names: Canon keeps the old names (fewshot-canon-n<N>[-s<seed>]); another vendor uses fewshot-<vendor>-n<N>[-s<seed>].
# The seed also picks the vendor cases, so each seed has its own held-out set; smaller N sets sit inside larger N sets.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$SCRIPT_DIR/run_remote_train.sh"
X=data/MNMS_preprocessed_2D_v2
V="${VENDOR:-Canon}"
LV="$(echo "$V" | tr 'A-Z' 'a-z')"
for S in ${SEEDS:-42}; do
    for N in ${NS:-5 10 20}; do
        NAME="fewshot-$LV-n$N"
        [ "$S" = 42 ] || NAME="$NAME-s$S"
        "$RUN" --wait --seed "$S" --batch-size 32 --skip-test --name "$NAME" --ablation-step "FEWSHOT: ACDC + M&Ms without $V + $N $V cases, seed $S" \
            --set "train.extra_sources=[{path: $X, exclude_vendors: [$V]}, {path: $X, include_vendors: [$V], n_cases: $N}]"
        echo "RUNG_${NAME}_EXIT=$?"
    done
done
echo "FEWSHOT_DONE"
