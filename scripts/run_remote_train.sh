#!/usr/bin/env bash
set -euo pipefail

# Syncs code, run uv sync on ml-pc, and launches cmr train (or cmr tune with --tune) in a tmux session.
# With --wait, keeps the Mac awake (caffeinate -i), polls for TRAIN_EXIT every 60 s,
# retries failed ssh polls 3 times (5, 15, 45 s), detects unexpected tmux exit (exits 3
# with remote log tail, no pull), enforces --max-wait-hours (default 48), and runs
# scripts/pull_results.sh ONLY when REMOTE_EXIT == 0.
# Note: For long runs directly on Mac, prevent sleep with:
#   caffeinate -i uv run cmr train --name mac-run
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_NAME="$(basename "$ROOT")"
REMOTE_HOST="${CMR_REMOTE_HOST:-ml-pc}"
REMOTE_DIR="\$HOME/projects/$(printf '%q' "$PROJECT_NAME")"
CAFF_PID=""

# Uses a login shell with strict flags on the PC so ~/.local/bin (uv) is on PATH.
remote() { ssh "$REMOTE_HOST" "bash -lc $(printf '%q' "set -euo pipefail; $1")"; }

# Reads git HEAD and dirty status on Mac and prints CMR_GIT_* env assignments.
collect_local_git_env() {
    local repo_dir="${1:-$ROOT}"
    local commit=""
    local dirty="false"
    local status_out=""

    if command -v git >/dev/null 2>&1 && git -C "$repo_dir" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        commit="$(git -C "$repo_dir" rev-parse HEAD 2>/dev/null || true)"
        status_out="$(git -C "$repo_dir" status --porcelain 2>/dev/null || true)"
        if [[ -n "$status_out" ]]; then
            dirty="true"
        fi
    fi

    if [[ -n "$commit" ]]; then
        printf 'CMR_GIT_COMMIT=%q CMR_GIT_DIRTY=%q' "$commit" "$dirty"
    fi
}

# Retries a remote ssh poll command 3 times (sleep 5, 15, 45 s) before giving up.
poll_remote_with_retry() {
    local cmd="$1"
    local -a delays=(5 15 45)
    local rc=0
    local out=""

    if [[ -n "${CMR_SSH_RETRY_DELAYS:-}" ]]; then
        read -r -a delays <<< "${CMR_SSH_RETRY_DELAYS}"
    fi

    if out="$(remote "$cmd")"; then
        printf '%s' "$out"
        return 0
    else
        rc=$?
    fi

    if [[ ${#delays[@]} -gt 0 ]]; then
        local attempt=0
        local delay
        for delay in "${delays[@]}"; do
            attempt=$((attempt + 1))
            echo "Warning: ssh poll failed (exit ${rc}); retry ${attempt}/${#delays[@]} in ${delay}s..." >&2
            "${CMR_SLEEP_CMD:-sleep}" "$delay"
            if out="$(remote "$cmd")"; then
                printf '%s' "$out"
                return 0
            else
                rc=$?
            fi
        done
    fi

    echo "Error: ssh poll failed after ${#delays[@]} retries (exit ${rc})." >&2
    return "$rc"
}

main() {
    local DRY_RUN=false
    local REPLACE=false
    local WAIT=false
    local POLL_INTERVAL=60
    local MAX_WAIT_HOURS=48
    local MODE="train"
    local RUN_NAME=""
    local STUDY_NAME=""
    local -a SUB_ARGS=()
    local arg

    while [[ $# -gt 0 ]]; do
        arg="$1"
        case "$arg" in
            --dry-run)
                DRY_RUN=true
                shift
                ;;
            --replace)
                REPLACE=true
                shift
                ;;
            --tune)
                MODE="tune"
                shift
                ;;
            --wait)
                WAIT=true
                shift
                ;;
            --poll-interval)
                POLL_INTERVAL="${2:?--poll-interval requires seconds}"
                shift 2
                ;;
            --max-wait-hours)
                MAX_WAIT_HOURS="${2:?--max-wait-hours requires hours}"
                shift 2
                ;;
            --help|-h)
                echo "Usage: $(basename "$0") [--dry-run] [--replace] [--tune] [--wait] [--poll-interval SEC] [--max-wait-hours HRS] [cmr train|tune args...]"
                echo "  --tune            Launch 'cmr tune' in tmux session '${PROJECT_NAME}-tune' instead of 'cmr train'."
                echo "  --wait            Keep Mac awake (caffeinate -i), poll for TRAIN_EXIT every 60 s, then run pull_results.sh on exit 0."
                echo "  --poll-interval   Seconds between status polls (integer >= 5, default: 60)."
                echo "  --max-wait-hours  Maximum hours to wait with --wait before stopping without pulling (default: 48)."
                exit 0
                ;;
            --name)
                RUN_NAME="${2:-}"
                SUB_ARGS+=("$1")
                if [[ $# -ge 2 ]]; then
                    SUB_ARGS+=("$2")
                    shift 2
                else
                    shift
                fi
                ;;
            --name=*)
                RUN_NAME="${arg#--name=}"
                SUB_ARGS+=("$arg")
                shift
                ;;
            --study)
                STUDY_NAME="${2:-}"
                SUB_ARGS+=("$1")
                if [[ $# -ge 2 ]]; then
                    SUB_ARGS+=("$2")
                    shift 2
                else
                    shift
                fi
                ;;
            --study=*)
                STUDY_NAME="${arg#--study=}"
                SUB_ARGS+=("$arg")
                shift
                ;;
            *)
                SUB_ARGS+=("$arg")
                shift
                ;;
        esac
    done

    if [[ -n "$RUN_NAME" && ! "$RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
        echo "Invalid --name value: '${RUN_NAME}'. Only letters, digits, '_' and '-' are allowed." >&2
        exit 2
    fi
    if [[ -n "$STUDY_NAME" && ! "$STUDY_NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
        echo "Invalid --study value: '${STUDY_NAME}'. Only letters, digits, '_' and '-' are allowed." >&2
        exit 2
    fi
    if ! [[ "$POLL_INTERVAL" =~ ^[0-9]{1,6}$ ]] || (( 10#$POLL_INTERVAL < 5 )); then
        echo "Invalid --poll-interval value: '${POLL_INTERVAL}'. Must be an integer >= 5." >&2
        exit 2
    fi
    if ! [[ "$MAX_WAIT_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "Invalid --max-wait-hours value: '${MAX_WAIT_HOURS}'. Must be a positive number." >&2
        exit 2
    fi
    POLL_INTERVAL=$(( 10#$POLL_INTERVAL ))
    local MAX_WAIT_SECONDS
    MAX_WAIT_SECONDS="$(awk -v h="$MAX_WAIT_HOURS" 'BEGIN { s = int(h * 3600 + 0.5); if (s < 1) s = 1; print s }')"

    local SESSION_NAME="${PROJECT_NAME}-${MODE}"

    local QUOTED_ARGS=""
    local a
    if [[ ${#SUB_ARGS[@]} -gt 0 ]]; then
        for a in "${SUB_ARGS[@]}"; do
            QUOTED_ARGS+=" $(printf '%q' "$a")"
        done
    fi

    local TIMESTAMP
    TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
    local LOG_DIR LOG_PATH CMR_CMD
    if [[ "$MODE" == "tune" ]]; then
        LOG_DIR="outputs/optuna"
        LOG_PATH="${LOG_DIR}/tune_${TIMESTAMP}.log"
        CMR_CMD="uv run cmr tune${QUOTED_ARGS}"
    else
        LOG_DIR="outputs/runs"
        LOG_PATH="${LOG_DIR}/train_${TIMESTAMP}.log"
        CMR_CMD="uv run cmr train${QUOTED_ARGS}"
    fi

    local GIT_ENV_PREFIX
    GIT_ENV_PREFIX="$(collect_local_git_env "$ROOT")"
    if [[ -n "$GIT_ENV_PREFIX" ]]; then
        CMR_CMD="${GIT_ENV_PREFIX} ${CMR_CMD}"
    fi

    local REMOTE_CMD="cd ${REMOTE_DIR} && mkdir -p ${LOG_DIR} && set -o pipefail && ${CMR_CMD} 2>&1 | tee ${LOG_PATH}; echo TRAIN_EXIT=\$? | tee -a ${LOG_PATH}"

    local PULL_HINT="scripts/pull_results.sh"
    if [[ -n "$RUN_NAME" ]]; then
        PULL_HINT="scripts/pull_results.sh ${RUN_NAME}"
    fi

    if [[ "$DRY_RUN" == true ]]; then
        echo "[dry-run] mode: ${MODE}"
        echo "[dry-run] check tmux session: ${SESSION_NAME} (replace=${REPLACE})"
        "$SCRIPT_DIR/sync_to_pc.sh" --dry-run
        echo "[dry-run] ssh ${REMOTE_HOST} \"cd ${REMOTE_DIR} && uv sync\""
        echo "[dry-run] tmux session: ${SESSION_NAME}"
        echo "[dry-run] remote log: ${REMOTE_HOST}:${REMOTE_DIR}/${LOG_PATH}"
        echo "[dry-run] remote command: ${REMOTE_CMD}"
        if [[ "$WAIT" == true ]]; then
            echo "[dry-run] wait: caffeinate -i, poll ${LOG_PATH} for TRAIN_EXIT every ${POLL_INTERVAL}s (max ${MAX_WAIT_HOURS}h), exit 3 if tmux dies without TRAIN_EXIT, pull only when REMOTE_EXIT == 0: ${PULL_HINT}"
        else
            echo "[dry-run] after completion, pull with: ${PULL_HINT}"
        fi
        exit 0
    fi

    # Checks whether an active session already exists before syncing or updating the venv.
    if remote "tmux has-session -t $(printf '%q' "$SESSION_NAME") 2>/dev/null"; then
        if [[ "$REPLACE" == true ]]; then
            echo "Stopping existing tmux session: ${SESSION_NAME}"
            remote "tmux kill-session -t $(printf '%q' "$SESSION_NAME")"
        else
            echo "tmux session '${SESSION_NAME}' is already running on ${REMOTE_HOST}." >&2
            echo "Attach with: ssh -t ${REMOTE_HOST} tmux attach -t ${SESSION_NAME}" >&2
            echo "Pass --replace to stop the existing session and start a new run." >&2
            exit 1
        fi
    fi

    "$SCRIPT_DIR/sync_to_pc.sh"

    remote "cd ${REMOTE_DIR} && uv sync"
    remote "tmux new-session -d -s $(printf '%q' "$SESSION_NAME") $(printf '%q' "bash -lc $(printf '%q' "$REMOTE_CMD")")"

    echo "Remote ${MODE} started in tmux session: ${SESSION_NAME}"
    echo "Remote log:"
    echo "  ${REMOTE_HOST}:${REMOTE_DIR}/${LOG_PATH}"
    echo "Attach:"
    echo "  ssh -t ${REMOTE_HOST} tmux attach -t ${SESSION_NAME}"
    echo "Read-only live view tunnel (TensorBoard 6006 / PC MLflow UI 5001 / Optuna 8080):"
    echo "  scripts/tunnel.sh"

    if [[ "$WAIT" != true ]]; then
        echo "When finished, pull results to Mac:"
        echo "  ${PULL_HINT}"
        exit 0
    fi

    # Keeps the Mac awake while waiting for the remote run to finish.
    if command -v caffeinate >/dev/null 2>&1; then
        caffeinate -i -w "$$" >/dev/null 2>&1 &
        CAFF_PID=$!
        trap '[[ -n "${CAFF_PID:-}" ]] && kill "$CAFF_PID" 2>/dev/null || true' EXIT
    fi

    echo "Waiting for TRAIN_EXIT in ${REMOTE_HOST}:${REMOTE_DIR}/${LOG_PATH} (polling every ${POLL_INTERVAL}s, max ${MAX_WAIT_HOURS}h)..."
    local WAIT_START
    WAIT_START="$(date +%s)"
    local REMOTE_EXIT=""
    local LINE=""
    local TMUX_STATE=""
    local NOW=""
    local rc=0
    while true; do
        rc=0
        LINE="$(poll_remote_with_retry "grep -E '^TRAIN_EXIT=' ${REMOTE_DIR}/${LOG_PATH} 2>/dev/null | tail -n 1 || true")" || rc=$?
        if (( rc != 0 )); then
            exit "$rc"
        fi
        if [[ "$LINE" =~ ^TRAIN_EXIT=([0-9]+)$ ]]; then
            REMOTE_EXIT="${BASH_REMATCH[1]}"
            break
        fi

        rc=0
        TMUX_STATE="$(poll_remote_with_retry "if tmux has-session -t $(printf '%q' "$SESSION_NAME") 2>/dev/null; then echo alive; else echo dead; fi")" || rc=$?
        if (( rc != 0 )); then
            exit "$rc"
        fi
        if [[ "$TMUX_STATE" != "alive" ]]; then
            # Re-checks once in case TRAIN_EXIT was flushed right as tmux exited.
            rc=0
            LINE="$(poll_remote_with_retry "grep -E '^TRAIN_EXIT=' ${REMOTE_DIR}/${LOG_PATH} 2>/dev/null | tail -n 1 || true")" || rc=$?
            if (( rc != 0 )); then
                exit "$rc"
            fi
            if [[ "$LINE" =~ ^TRAIN_EXIT=([0-9]+)$ ]]; then
                REMOTE_EXIT="${BASH_REMATCH[1]}"
                break
            fi
            echo "Error: remote tmux session '${SESSION_NAME}' exited without writing TRAIN_EXIT." >&2
            echo "--- Remote log tail (${REMOTE_HOST}:${REMOTE_DIR}/${LOG_PATH}) ---" >&2
            poll_remote_with_retry "tail -n 40 ${REMOTE_DIR}/${LOG_PATH} 2>/dev/null || echo '(remote log unavailable)'" >&2 || true
            exit 3
        fi

        NOW="$(date +%s)"
        if (( NOW - WAIT_START >= MAX_WAIT_SECONDS )); then
            echo "Error: exceeded --max-wait-hours=${MAX_WAIT_HOURS} without TRAIN_EXIT; stopping wait (no pull)." >&2
            echo "Remote tmux session '${SESSION_NAME}' is still active. Pull manually later with: ${PULL_HINT}" >&2
            exit 124
        fi

        sleep "$POLL_INTERVAL"
    done

    echo "Remote ${MODE} finished with TRAIN_EXIT=${REMOTE_EXIT}."
    if [[ "$REMOTE_EXIT" -eq 0 ]]; then
        if [[ -n "$RUN_NAME" ]]; then
            "$SCRIPT_DIR/pull_results.sh" "$RUN_NAME"
        else
            "$SCRIPT_DIR/pull_results.sh"
        fi
    else
        echo "Remote ${MODE} failed (TRAIN_EXIT=${REMOTE_EXIT}); skipping pull." >&2
    fi
    exit "$REMOTE_EXIT"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
