#!/usr/bin/env bash
set -euo pipefail

# One-time copy of raw ACDC data from Mac to PC (ml-pc).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_NAME="$(basename "$ROOT")"
REMOTE_HOST="${CMR_REMOTE_HOST:-ml-pc}"
REMOTE_DIR="\$HOME/projects/$(printf '%q' "$PROJECT_NAME")"
RSYNC_REMOTE_DIR="projects/${PROJECT_NAME}"
LOCAL_ACDC="$ROOT/data/ACDC"

DRY_RUN=()
for arg in "$@"; do
    case "$arg" in
        --dry-run|-n)
            DRY_RUN=(--dry-run --itemize-changes)
            ;;
        --help|-h)
            echo "Usage: $(basename "$0") [--dry-run]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

if [[ ! -d "$LOCAL_ACDC" ]]; then
    echo "Raw ACDC directory not found: $LOCAL_ACDC" >&2
    exit 1
fi

if [[ ${#DRY_RUN[@]} -eq 0 ]]; then
    ssh "$REMOTE_HOST" "bash -lc $(printf '%q' "set -euo pipefail; mkdir -p ${REMOTE_DIR}/data/ACDC")"
fi

rsync -az --progress \
    ${DRY_RUN[@]+"${DRY_RUN[@]}"} \
    "$LOCAL_ACDC/" \
    "${REMOTE_HOST}:${RSYNC_REMOTE_DIR}/data/ACDC/"
