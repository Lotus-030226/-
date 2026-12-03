#!/usr/bin/env bash
set -euo pipefail

# Forward read-only live view ports from PC (ml-pc) to Mac localhost:
#   6006: TensorBoard
#   5001: PC local mlflow ui (read-only view; Mac is the only permanent MLflow store)
#   8080: Optuna dashboard
REMOTE_HOST="${CMR_REMOTE_HOST:-ml-pc}"
DRY_RUN=false

for arg in "$@"; do
    case "$arg" in
        --dry-run|-n)
            DRY_RUN=true
            ;;
        --help|-h)
            echo "Usage: $(basename "$0") [--dry-run]"
            echo "  Forwards 6006 (TensorBoard), 5001 (PC mlflow ui), and 8080 (optuna-dashboard) from ${REMOTE_HOST}."
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

CMD=(
    ssh -N
    -o ExitOnForwardFailure=yes
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=3
    -L 6006:localhost:6006
    -L 5001:localhost:5001
    -L 8080:localhost:8080
    "$REMOTE_HOST"
)

if [[ "$DRY_RUN" == true ]]; then
    echo "[dry-run] ${CMD[*]}"
    exit 0
fi

echo "Opening read-only live-view SSH tunnel to ${REMOTE_HOST}:"
echo "  TensorBoard:      http://localhost:6006"
echo "  PC MLflow UI:     http://localhost:5001  (start on PC: uv run cmr tracking ui --port 5001)"
echo "  Optuna dashboard: http://localhost:8080"
echo "Press Ctrl-C to close the tunnel."
exec "${CMD[@]}"
