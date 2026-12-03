#!/usr/bin/env bash
set -euo pipefail

# Pull training runs, PC MLflow store, Optuna DB snapshots, and tuned configs from PC (ml-pc)
# into staging (outputs/_incoming/pc/), verify checkpoint SHA-256 hashes in staging before
# copying into Mac permanent storage, check for run-dir conflicts, import MLflow runs,
# merge Optuna studies, and copy tuned configs without overwriting Mac files (Addendum J).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_NAME="$(basename "$ROOT")"
REMOTE_HOST="${CMR_REMOTE_HOST:-ml-pc}"
REMOTE_DIR="\$HOME/projects/$(printf '%q' "$PROJECT_NAME")"
RSYNC_REMOTE_BASE="${REMOTE_HOST}:projects/${PROJECT_NAME}"
STAGING_REL="outputs/_incoming/pc"
STAGING_DIR="${ROOT}/${STAGING_REL}"

DRY_RUN=false
CLEANUP_REMOTE=false
RUN_NAME=""

for arg in "$@"; do
    case "$arg" in
        --dry-run|-n)
            DRY_RUN=true
            ;;
        --cleanup-remote)
            CLEANUP_REMOTE=true
            ;;
        --help|-h)
            echo "Usage: $(basename "$0") [--dry-run] [--cleanup-remote] [run_name]"
            echo "  Pulls runs, MLflow store, Optuna DB snapshots, and configs/tuned/ into ${STAGING_REL}/."
            echo "  Verifies checkpoint SHA-256 in staging before copying into outputs/runs/ (no mixed folders)."
            echo "  --cleanup-remote  Delete the PC copy of <run_name> only after non-empty SHA-256 verification and import pass."
            exit 0
            ;;
        -*)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
        *)
            if [[ -n "$RUN_NAME" ]]; then
                echo "Expected at most one run_name argument." >&2
                exit 2
            fi
            RUN_NAME="$arg"
            ;;
    esac
done

if [[ -n "$RUN_NAME" && ! "$RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "Invalid run_name: '$RUN_NAME'. Only letters, digits, '_' and '-' are allowed." >&2
    exit 2
fi

if [[ "$CLEANUP_REMOTE" == true && -z "$RUN_NAME" ]]; then
    echo "--cleanup-remote requires an explicit run_name so PC runs are not deleted blindly." >&2
    exit 2
fi

remote() { ssh "$REMOTE_HOST" "bash -lc $(printf '%q' "set -euo pipefail; $1")"; }

# Run a remote 'test' expression. Return 0 or 1; stop on ssh or shell errors (exit > 1),
# so a lost connection is never read as "directory not present".
remote_test() {
    local rc=0
    remote "test $1" || rc=$?
    if (( rc > 1 )); then
        echo "Remote check failed (exit ${rc}): test $1" >&2
        exit "$rc"
    fi
    return "$rc"
}

if [[ "$DRY_RUN" == true ]]; then
    echo "[dry-run] staging directory: ${STAGING_DIR} (${STAGING_REL}/)"
    if [[ -n "$RUN_NAME" ]]; then
        echo "[dry-run] 1. stage run (--delete): ${RSYNC_REMOTE_BASE}/outputs/runs/${RUN_NAME}/ -> ${STAGING_REL}/runs/${RUN_NAME}/"
        echo "[dry-run] 2. verify staging SHA-256: uv run cmr tracking verify-hashes ${STAGING_REL}/checkpoints.sha256 --root ${STAGING_REL}/runs/${RUN_NAME}"
        echo "[dry-run] 3. check conflict & copy verified run: check-conflict then rsync --ignore-existing ${STAGING_REL}/runs/${RUN_NAME}/ -> outputs/runs/${RUN_NAME}/ and re-verify Mac copy"
    else
        echo "[dry-run] 1. stage runs (--delete): ${RSYNC_REMOTE_BASE}/outputs/runs/ -> ${STAGING_REL}/runs/"
        echo "[dry-run] 2. verify staging SHA-256: uv run cmr tracking verify-hashes ${STAGING_REL}/checkpoints.sha256 --root ${STAGING_REL}/runs"
        echo "[dry-run] 3. check conflict & copy verified runs: check-conflict then rsync --ignore-existing ${STAGING_REL}/runs/ -> outputs/runs/ and re-verify Mac copy"
    fi
    echo "[dry-run] 4. snapshot & import PC MLflow store: ${RSYNC_REMOTE_BASE}/outputs/mlflow/ -> ${STAGING_REL}/mlflow/ -> uv run cmr tracking sync --from ${STAGING_REL}/mlflow --source-label pc"
    echo "[dry-run] 5. snapshot & merge PC Optuna DBs (sqlite3 backup API): ${RSYNC_REMOTE_BASE}/outputs/optuna/ -> ${STAGING_REL}/optuna/ -> uv run cmr tracking merge-optuna --from ${STAGING_REL}/optuna/<db>"
    echo "[dry-run] 6. pull configs/tuned/ (no overwrite; conflicting PC files saved as <study>.pc.yaml)"
    if [[ "$CLEANUP_REMOTE" == true ]]; then
        echo "[dry-run] 7. cleanup PC copy (only if manifest non-empty, both verify-hashes pass, and MLflow import succeeds): rm -rf ${REMOTE_DIR}/outputs/runs/${RUN_NAME}"
    fi
    exit 0
fi

mkdir -p "$STAGING_DIR/runs" "$STAGING_DIR/mlflow" "$STAGING_DIR/optuna" "$STAGING_DIR/tuned" \
    "$ROOT/outputs/runs" "$ROOT/outputs/optuna" "$ROOT/configs/tuned"

STAGING_HASH_OK=false
MAC_HASH_OK=false
MLFLOW_IMPORT_OK=false

# 1. Stage run folder(s) with --delete and capture remote checkpoint SHA-256 manifest.
MANIFEST_PATH="$STAGING_DIR/checkpoints.sha256"
if [[ -n "$RUN_NAME" ]]; then
    mkdir -p "$STAGING_DIR/runs/${RUN_NAME}"
    rsync -az --delete "${RSYNC_REMOTE_BASE}/outputs/runs/${RUN_NAME}/" "$STAGING_DIR/runs/${RUN_NAME}/"
    remote "cd ${REMOTE_DIR}/outputs/runs/$(printf '%q' "$RUN_NAME") && find . -type f \\( -name '*.pt' -o -name '*.joblib' \\) -print0 | xargs -0 -r sha256sum" > "$MANIFEST_PATH"
    VERIFY_STAGING="$STAGING_DIR/runs/${RUN_NAME}"
    VERIFY_PERM="$ROOT/outputs/runs/${RUN_NAME}"
else
    rsync -az --delete "${RSYNC_REMOTE_BASE}/outputs/runs/" "$STAGING_DIR/runs/"
    remote "cd ${REMOTE_DIR}/outputs/runs && find . -type f \\( -name '*.pt' -o -name '*.joblib' \\) -print0 | xargs -0 -r sha256sum" > "$MANIFEST_PATH"
    VERIFY_STAGING="$STAGING_DIR/runs"
    VERIFY_PERM="$ROOT/outputs/runs"
fi

# 2. Verify staging copy FIRST before touching Mac permanent outputs/runs/.
if [[ -s "$MANIFEST_PATH" ]]; then
    echo "Verifying checkpoint SHA-256 hashes in staging..."
    (cd "$ROOT" && uv run cmr tracking verify-hashes "$MANIFEST_PATH" --root "$VERIFY_STAGING" --require-non-empty)
    STAGING_HASH_OK=true
else
    echo "No .pt or .joblib checkpoints found in pulled run(s)."
    if [[ "$CLEANUP_REMOTE" == true ]]; then
        echo "Warning: checkpoint manifest is empty; the PC copy will NOT be deleted (step 7 refuses)." >&2
    fi
fi

# 3. Refuse to mix differing existing run directories, then copy verified files to Mac and re-verify.
if [[ -n "$RUN_NAME" ]]; then
    if [[ -e "$ROOT/outputs/runs/${RUN_NAME}" ]]; then
        (cd "$ROOT" && uv run cmr tracking check-conflict "$STAGING_DIR/runs/${RUN_NAME}" "$ROOT/outputs/runs/${RUN_NAME}")
    fi
    mkdir -p "$ROOT/outputs/runs/${RUN_NAME}"
    rsync -az --ignore-existing "$STAGING_DIR/runs/${RUN_NAME}/" "$ROOT/outputs/runs/${RUN_NAME}/"
else
    shopt -s nullglob
    for staged_run in "$STAGING_DIR"/runs/*; do
        [[ -d "$staged_run" ]] || continue
        rbase="$(basename "$staged_run")"
        if [[ -e "$ROOT/outputs/runs/${rbase}" ]]; then
            (cd "$ROOT" && uv run cmr tracking check-conflict "$staged_run" "$ROOT/outputs/runs/${rbase}")
        fi
    done
    shopt -u nullglob
    rsync -az --ignore-existing "$STAGING_DIR/runs/" "$ROOT/outputs/runs/"
fi

if [[ -s "$MANIFEST_PATH" ]]; then
    echo "Verifying checkpoint SHA-256 hashes in Mac permanent store..."
    (cd "$ROOT" && uv run cmr tracking verify-hashes "$MANIFEST_PATH" --root "$VERIFY_PERM" --require-non-empty)
    MAC_HASH_OK=true
fi

# 4. Snapshot and pull PC MLflow store into staging, then import into Mac store (idempotent).
if remote_test "-d ${REMOTE_DIR}/outputs/mlflow"; then
    SNAP_MLFLOW="${REMOTE_DIR}/outputs/_snapshot_mlflow"
    remote "cd ${REMOTE_DIR} && rm -rf ${SNAP_MLFLOW} && mkdir -p ${SNAP_MLFLOW} && uv run python -c \"import pathlib, sqlite3
src = pathlib.Path('outputs/mlflow/mlflow.db')
dst = pathlib.Path('outputs/_snapshot_mlflow/mlflow.db')
if src.is_file():
    with sqlite3.connect(src) as s, sqlite3.connect(dst) as d:
        s.backup(d)\""
    rm -f "$STAGING_DIR/mlflow/mlflow.db" "$STAGING_DIR/mlflow/mlflow.db-wal" "$STAGING_DIR/mlflow/mlflow.db-shm"
    rsync -az --delete --exclude='mlflow.db*' "${RSYNC_REMOTE_BASE}/outputs/mlflow/" "$STAGING_DIR/mlflow/"
    if remote_test "-f ${SNAP_MLFLOW}/mlflow.db"; then
        rsync -az "${RSYNC_REMOTE_BASE}/outputs/_snapshot_mlflow/mlflow.db" "$STAGING_DIR/mlflow/mlflow.db"
    fi
    remote "rm -rf ${SNAP_MLFLOW}"
    if [[ -f "$STAGING_DIR/mlflow/mlflow.db" ]]; then
        echo "Importing PC MLflow runs into Mac store..."
        (cd "$ROOT" && uv run cmr tracking sync --from "$STAGING_DIR/mlflow" --source-label pc)
    fi
    MLFLOW_IMPORT_OK=true
else
    MLFLOW_IMPORT_OK=true
fi

# 5. Snapshot PC Optuna DBs via Python sqlite3 backup API, pull with --delete, and merge into Mac DBs.
if remote_test "-d ${REMOTE_DIR}/outputs/optuna"; then
    SNAP_OPTUNA="${REMOTE_DIR}/outputs/_snapshot_optuna"
    remote "cd ${REMOTE_DIR} && rm -rf ${SNAP_OPTUNA} && mkdir -p ${SNAP_OPTUNA} && uv run python -c \"import pathlib, sqlite3
src_dir = pathlib.Path('outputs/optuna')
dst_dir = pathlib.Path('outputs/_snapshot_optuna')
for db in sorted(src_dir.glob('*.db')):
    with sqlite3.connect(db) as s, sqlite3.connect(dst_dir / db.name) as d:
        s.backup(d)\""
    rsync -az --delete "${RSYNC_REMOTE_BASE}/outputs/_snapshot_optuna/" "$STAGING_DIR/optuna/"
    remote "rm -rf ${SNAP_OPTUNA}"
    shopt -s nullglob
    for db_file in "$STAGING_DIR"/optuna/*.db; do
        db_name="$(basename "$db_file")"
        echo "Merging Optuna DB ${db_name} into Mac store..."
        (cd "$ROOT" && uv run cmr tracking merge-optuna --from "$db_file" --to "$ROOT/outputs/optuna/${db_name}")
    done
    shopt -u nullglob
fi

# 6. Pull PC configs/tuned/ without overwriting differing Mac files (<study>.pc.yaml).
if remote_test "-d ${REMOTE_DIR}/configs/tuned"; then
    rsync -az --delete "${RSYNC_REMOTE_BASE}/configs/tuned/" "$STAGING_DIR/tuned/"
    shopt -s nullglob
    for src_cfg in "$STAGING_DIR"/tuned/*.yaml; do
        base="$(basename "$src_cfg")"
        stem="${base%.yaml}"
        dst_cfg="$ROOT/configs/tuned/${base}"
        if [[ ! -e "$dst_cfg" ]]; then
            cp "$src_cfg" "$dst_cfg"
        elif ! cmp -s "$src_cfg" "$dst_cfg"; then
            cp "$src_cfg" "$ROOT/configs/tuned/${stem}.pc.yaml"
            echo "Preserved existing ${base}; saved differing PC tuned config as ${stem}.pc.yaml"
        fi
    done
    shopt -u nullglob
fi

# 7. Optional PC cleanup only when manifest is non-empty and both hash checks and MLflow import succeeded.
if [[ "$CLEANUP_REMOTE" == true ]]; then
    if [[ ! -s "$MANIFEST_PATH" ]]; then
        echo "Refusing --cleanup-remote: checkpoint manifest is missing or empty (${MANIFEST_PATH})." >&2
        exit 1
    fi
    if [[ "$STAGING_HASH_OK" != true || "$MAC_HASH_OK" != true || "$MLFLOW_IMPORT_OK" != true ]]; then
        echo "Refusing --cleanup-remote: verification or MLflow import did not succeed." >&2
        exit 1
    fi
    echo "Hash checks and import passed; removing PC copy: ${REMOTE_DIR}/outputs/runs/${RUN_NAME}"
    remote "rm -rf -- ${REMOTE_DIR}/outputs/runs/$(printf '%q' "$RUN_NAME")"
fi

echo "Pull complete. Staging: ${STAGING_DIR}"
