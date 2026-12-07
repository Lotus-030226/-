"""Synchronizes offline MLflow runs to a remote tracking store. Repeated runs give the same result."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import time
from typing import Any, Sequence

from .env import sha256_file
from .store import (
    check_server_health,
    ensure_local_store_dirs,
    is_http_uri,
    local_store_paths,
    resolve_local_root,
    sqlite_uri_for_path,
)


@dataclass
class SyncReport:
    """Holds the summary of an offline-to-server synchronization pass."""

    local_uri: str
    remote_uri: str
    dry_run: bool
    found_unsynced: int = 0
    copied: int = 0
    skipped_already_synced: int = 0
    skipped_running: int = 0
    id_map: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "local_uri": self.local_uri,
            "remote_uri": self.remote_uri,
            "dry_run": self.dry_run,
            "found_unsynced": self.found_unsynced,
            "copied": self.copied,
            "skipped_already_synced": self.skipped_already_synced,
            "skipped_running": self.skipped_running,
            "id_map": dict(self.id_map),
        }


def _chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _search_all_runs(client: Any, experiment_id: str) -> list[Any]:
    runs: list[Any] = []
    token: str | None = None
    while True:
        page = client.search_runs(
            experiment_ids=[experiment_id],
            max_results=1000,
            page_token=token,
        )
        runs.extend(page)
        token = getattr(page, "token", None)
        if not token:
            break
    return runs


def _order_parents_first(runs: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """Orders (experiment_name, run) pairs so parent runs precede their child runs."""
    by_id = {run.info.run_id: (exp_name, run) for exp_name, run in runs}
    ordered: list[tuple[str, Any]] = []
    visited: set[str] = set()

    def visit(run_id: str) -> None:
        if run_id in visited or run_id not in by_id:
            return
        exp_name, run = by_id[run_id]
        parent_id = run.data.tags.get("mlflow.parentRunId")
        if parent_id and parent_id in by_id and parent_id != run_id:
            visit(parent_id)
        visited.add(run_id)
        ordered.append((exp_name, run))

    for _, run in sorted(runs, key=lambda pair: pair[1].info.start_time or 0):
        visit(run.info.run_id)
    return ordered


def sync_offline_runs(
    *,
    local_uri: str | None = None,
    local_root: Path | str | None = None,
    remote_uri: str,
    remote_artifact_location: str | None = None,
    tag_prefix: str = "exp",
    timeout_s: float = 2.0,
    dry_run: bool = False,
) -> SyncReport:
    """Copies unsynced offline runs (params, tags, full metric history, artifacts) once."""
    if not remote_uri:
        raise ValueError("remote_uri is required for sync")

    if local_uri is None:
        db_path, _ = local_store_paths(local_root)
        resolved_local_uri = sqlite_uri_for_path(db_path)
        if not db_path.is_file():
            return SyncReport(
                local_uri=resolved_local_uri,
                remote_uri=remote_uri,
                dry_run=dry_run,
            )
    else:
        resolved_local_uri = local_uri

    if resolved_local_uri == remote_uri:
        raise ValueError("local_uri and remote_uri must point to different stores")

    if is_http_uri(remote_uri):
        ok, detail = check_server_health(remote_uri, timeout_s=timeout_s)
        if not ok:
            raise ConnectionError(f"Tracking server unreachable at {remote_uri}: {detail}")

    from mlflow.entities import Metric, Param, RunTag
    from mlflow.tracking import MlflowClient

    local_client = MlflowClient(tracking_uri=resolved_local_uri)
    remote_client = MlflowClient(tracking_uri=remote_uri)

    offline_key = f"{tag_prefix}.offline"
    synced_key = f"{tag_prefix}.synced_to"
    synced_from_key = f"{tag_prefix}.synced_from_local"

    report = SyncReport(
        local_uri=resolved_local_uri,
        remote_uri=remote_uri,
        dry_run=dry_run,
    )

    known_id_map: dict[str, str] = {}
    to_sync: list[tuple[str, Any]] = []

    for exp in local_client.search_experiments():
        for run in _search_all_runs(local_client, exp.experiment_id):
            tags = run.data.tags
            if tags.get(offline_key) != "true":
                continue
            existing_remote = tags.get(synced_key)
            if existing_remote:
                known_id_map[run.info.run_id] = existing_remote
                report.skipped_already_synced += 1
            else:
                to_sync.append((exp.name, run))

    ordered = _order_parents_first(to_sync)
    report.found_unsynced = len(ordered)
    if dry_run or not ordered:
        return report

    resolved_remote_artifact = remote_artifact_location
    if resolved_remote_artifact is None and remote_uri.startswith("sqlite:///"):
        db_rel = remote_uri[len("sqlite:///") :]
        art_dir = (Path(db_rel).resolve().parent / "artifacts").resolve()
        art_dir.mkdir(parents=True, exist_ok=True)
        resolved_remote_artifact = art_dir.as_uri()

    remote_exp_cache: dict[str, str] = {}

    def _get_or_create_remote_exp(name: str) -> str:
        if name in remote_exp_cache:
            return remote_exp_cache[name]
        existing = remote_client.get_experiment_by_name(name)
        exp_id = (
            existing.experiment_id
            if existing is not None
            else remote_client.create_experiment(name, artifact_location=resolved_remote_artifact)
        )
        remote_exp_cache[name] = exp_id
        return exp_id

    for exp_name, run in ordered:
        local_run_id = run.info.run_id
        remote_exp_id = _get_or_create_remote_exp(exp_name)

        src_tags = dict(run.data.tags)
        run_name = src_tags.pop("mlflow.runName", None) or getattr(run.info, "run_name", None)
        if "mlflow.parentRunId" in src_tags:
            local_parent = src_tags["mlflow.parentRunId"]
            if local_parent in known_id_map:
                src_tags["mlflow.parentRunId"] = known_id_map[local_parent]
            else:
                src_tags.pop("mlflow.parentRunId", None)

        src_tags[synced_from_key] = local_run_id
        remote_run = remote_client.create_run(
            experiment_id=remote_exp_id,
            start_time=run.info.start_time,
            tags=src_tags,
            run_name=run_name,
        )
        remote_run_id = remote_run.info.run_id

        # Copies params.
        params = [Param(k, v) for k, v in run.data.params.items()]
        for chunk in _chunked(params, 100):
            remote_client.log_batch(remote_run_id, params=chunk)

        # Copies full metric history for every logged metric key.
        metrics: list[Metric] = []
        for metric_key in sorted(run.data.metrics.keys()):
            for point in local_client.get_metric_history(local_run_id, metric_key):
                metrics.append(Metric(point.key, point.value, point.timestamp, point.step))
        for chunk in _chunked(metrics, 1000):
            remote_client.log_batch(remote_run_id, metrics=chunk)

        # Copies artifacts recursively if present.
        top_artifacts = local_client.list_artifacts(local_run_id)
        if top_artifacts:
            with tempfile.TemporaryDirectory() as tmp:
                downloaded = Path(local_client.download_artifacts(local_run_id, "", dst_path=tmp))
                if downloaded.is_dir() and any(downloaded.iterdir()):
                    remote_client.log_artifacts(remote_run_id, str(downloaded))

        status = getattr(run.info, "status", "FINISHED") or "FINISHED"
        if status == "RUNNING":
            status = "FINISHED"
        remote_client.set_terminated(remote_run_id, status=status, end_time=run.info.end_time)

        # Marks local run as synced so future runs skip it.
        local_client.log_batch(local_run_id, tags=[RunTag(synced_key, remote_run_id)])
        known_id_map[local_run_id] = remote_run_id
        report.id_map[local_run_id] = remote_run_id
        report.copied += 1

    return report


def _resolve_source_store(source: Path | str) -> tuple[str, Path | None]:
    """Resolves a pulled MLflow folder, SQLite DB file, or sqlite URI to (uri, artifacts_dir)."""
    raw = str(source).strip()
    if raw.startswith("sqlite:///"):
        db_file = Path(raw[len("sqlite:///") :]).resolve()
        art_dir = db_file.parent / "artifacts"
        return raw, (art_dir if art_dir.is_dir() else None)

    path = Path(raw).resolve()
    if path.is_dir():
        db_file = path / "mlflow.db"
        if not db_file.is_file():
            raise FileNotFoundError(f"No mlflow.db found in source directory: {path}")
        art_dir = path / "artifacts"
        return sqlite_uri_for_path(db_file), (art_dir if art_dir.is_dir() else None)
    if path.is_file():
        art_dir = path.parent / "artifacts"
        return sqlite_uri_for_path(path), (art_dir if art_dir.is_dir() else None)
    raise FileNotFoundError(f"Source MLflow store not found: {source}")


def _find_staged_artifact_dir(
    artifacts_dir: Path | None,
    experiment_id: str,
    run_id: str,
) -> Path | None:
    """Locates staged artifacts for a run pulled from another machine."""
    if artifacts_dir is None or not artifacts_dir.is_dir():
        return None
    candidates = (
        artifacts_dir / str(experiment_id) / str(run_id) / "artifacts",
        artifacts_dir / str(run_id) / "artifacts",
        artifacts_dir / str(experiment_id) / str(run_id),
        artifacts_dir / str(run_id),
    )
    for cand in candidates:
        if cand.is_dir() and any(cand.iterdir()):
            return cand
    return None


def import_runs_from_store(
    source: Path | str,
    *,
    dest_root: Path | str | None = None,
    dest_uri: str | None = None,
    source_label: str = "pc",
    tag_prefix: str = "exp",
    dry_run: bool = False,
) -> SyncReport:
    """Imports runs from a staged/pulled MLflow store into the permanent store once.

    The destination store tracks idempotency with '{tag_prefix}.imported_run_id'.
    Thus a re-import of an unchanged or freshly re-pulled staging DB copies nothing twice.
    """
    src_uri, src_artifacts_dir = _resolve_source_store(source)

    if dest_uri is not None:
        resolved_dest_uri = dest_uri
        resolved_dest_art: str | None = None
        if dest_uri.startswith("sqlite:///"):
            art_dir = (Path(dest_uri[len("sqlite:///") :]).resolve().parent / "artifacts").resolve()
            art_dir.mkdir(parents=True, exist_ok=True)
            resolved_dest_art = art_dir.as_uri()
    else:
        db_path, art_dir = ensure_local_store_dirs(dest_root)
        resolved_dest_uri = sqlite_uri_for_path(db_path)
        resolved_dest_art = art_dir.resolve().as_uri()

    if src_uri == resolved_dest_uri:
        raise ValueError("Source and destination MLflow stores must differ")

    from mlflow.entities import Metric, Param, RunTag
    from mlflow.tracking import MlflowClient

    src_client = MlflowClient(tracking_uri=src_uri)
    dest_client = MlflowClient(tracking_uri=resolved_dest_uri)

    synced_from_key = f"{tag_prefix}.synced_from"
    imported_id_key = f"{tag_prefix}.imported_run_id"
    import_state_key = f"{tag_prefix}.import_state"
    legacy_local_key = f"{tag_prefix}.synced_from_local"

    # Builds map of source_run_id -> dest_run_id for completed imports only.
    already_imported: dict[str, str] = {}
    for exp in dest_client.search_experiments():
        for run in _search_all_runs(dest_client, exp.experiment_id):
            tags = run.data.tags
            if tags.get(import_state_key) == "partial":
                continue
            orig_id = tags.get(imported_id_key) or tags.get(legacy_local_key)
            if orig_id:
                already_imported[orig_id] = run.info.run_id

    report = SyncReport(
        local_uri=src_uri,
        remote_uri=resolved_dest_uri,
        dry_run=dry_run,
    )

    all_src_runs: list[tuple[str, Any]] = []
    for exp in src_client.search_experiments():
        for run in _search_all_runs(src_client, exp.experiment_id):
            all_src_runs.append((exp.name, run))

    src_by_id: dict[str, Any] = {run.info.run_id: run for _, run in all_src_runs}
    running_ids: set[str] = {
        run.info.run_id
        for _, run in all_src_runs
        if str(getattr(run.info, "status", "") or "").upper() == "RUNNING"
    }

    def _is_or_has_running_ancestor(run_id: str) -> bool:
        cur: str | None = run_id
        seen: set[str] = set()
        while cur and cur not in seen:
            if cur in running_ids:
                return True
            seen.add(cur)
            cur_run = src_by_id.get(cur)
            if cur_run is None:
                break
            cur = cur_run.data.tags.get("mlflow.parentRunId")
        return False

    to_import: list[tuple[str, Any]] = []
    for exp_name, run in all_src_runs:
        if _is_or_has_running_ancestor(run.info.run_id):
            report.skipped_running += 1
            continue
        if run.info.run_id in already_imported:
            report.skipped_already_synced += 1
        else:
            to_import.append((exp_name, run))

    ordered = _order_parents_first(to_import)
    report.found_unsynced = len(ordered)
    if dry_run or not ordered:
        return report

    dest_exp_cache: dict[str, str] = {}

    def _get_or_create_dest_exp(name: str) -> str:
        if name in dest_exp_cache:
            return dest_exp_cache[name]
        existing = dest_client.get_experiment_by_name(name)
        exp_id = (
            existing.experiment_id
            if existing is not None
            else dest_client.create_experiment(name, artifact_location=resolved_dest_art)
        )
        dest_exp_cache[name] = exp_id
        return exp_id

    for exp_name, run in ordered:
        src_run_id = run.info.run_id
        dest_exp_id = _get_or_create_dest_exp(exp_name)

        dst_tags = dict(run.data.tags)
        run_name = dst_tags.pop("mlflow.runName", None) or getattr(run.info, "run_name", None)
        if "mlflow.parentRunId" in dst_tags:
            src_parent = dst_tags["mlflow.parentRunId"]
            if src_parent in already_imported:
                dst_tags["mlflow.parentRunId"] = already_imported[src_parent]
            else:
                dst_tags.pop("mlflow.parentRunId", None)

        dst_tags[synced_from_key] = source_label
        dst_tags[import_state_key] = "partial"
        # Defers imported_id_key until params, metrics, artifacts, and termination all succeed.
        dst_tags.pop(imported_id_key, None)

        dest_run = dest_client.create_run(
            experiment_id=dest_exp_id,
            start_time=run.info.start_time,
            tags=dst_tags,
            run_name=run_name,
        )
        dest_run_id = dest_run.info.run_id

        try:
            params = [Param(k, v) for k, v in run.data.params.items()]
            for chunk in _chunked(params, 100):
                dest_client.log_batch(dest_run_id, params=chunk)

            metrics: list[Metric] = []
            for metric_key in sorted(run.data.metrics.keys()):
                for point in src_client.get_metric_history(src_run_id, metric_key):
                    metrics.append(Metric(point.key, point.value, point.timestamp, point.step))
            for chunk in _chunked(metrics, 1000):
                dest_client.log_batch(dest_run_id, metrics=chunk)

            # Copies artifacts via MLflow URI first, then fall back to staged local artifact tree.
            # Only source-side read errors trigger the fallback; destination write errors propagate.
            with tempfile.TemporaryDirectory() as tmp:
                downloaded: Path | None = None
                try:
                    if src_client.list_artifacts(src_run_id):
                        cand = Path(src_client.download_artifacts(src_run_id, "", dst_path=tmp))
                        if cand.is_dir() and any(cand.iterdir()):
                            downloaded = cand
                except Exception:
                    downloaded = None

                if downloaded is not None:
                    dest_client.log_artifacts(dest_run_id, str(downloaded))
                else:
                    staged_dir = _find_staged_artifact_dir(
                        src_artifacts_dir, run.info.experiment_id, src_run_id
                    )
                    if staged_dir is not None:
                        dest_client.log_artifacts(dest_run_id, str(staged_dir))

            status = getattr(run.info, "status", "FINISHED") or "FINISHED"
            dest_client.set_terminated(dest_run_id, status=status, end_time=run.info.end_time)

            # Marks import complete and write idempotency key after all run data copies.
            dest_client.log_batch(
                dest_run_id,
                tags=[
                    RunTag(imported_id_key, src_run_id),
                    RunTag(import_state_key, "complete"),
                ],
            )
        except BaseException:
            try:
                dest_client.delete_run(dest_run_id)
            except Exception:
                pass
            raise

        already_imported[src_run_id] = dest_run_id
        report.id_map[src_run_id] = dest_run_id
        report.copied += 1

    return report


def compute_file_hashes(
    paths: Sequence[Path | str],
    *,
    base_dir: Path | str | None = None,
) -> dict[str, str]:
    """Computes SHA-256 hex digests for a sequence of files."""
    base = Path(base_dir).resolve() if base_dir is not None else None
    hashes: dict[str, str] = {}
    for raw in paths:
        path = Path(raw).resolve()
        digest = sha256_file(path)
        if digest is None:
            raise FileNotFoundError(f"Cannot hash missing file: {path}")
        key = path.relative_to(base).as_posix() if (base is not None and path.is_relative_to(base)) else path.name
        hashes[key] = digest
    return hashes


def verify_file_hashes(
    expected_hashes: dict[str, str],
    root_dir: Path | str,
) -> tuple[bool, list[str]]:
    """Verifies SHA-256 digests of files under root_dir, rejecting paths or symlinks outside root."""
    root = Path(root_dir).resolve()
    errors: list[str] = []
    for rel_path, expected in sorted(expected_hashes.items()):
        rel_obj = Path(rel_path)
        if rel_obj.is_absolute():
            errors.append(f"Path escapes root (absolute path): {rel_path}")
            continue
        candidate = root / rel_obj
        try:
            resolved = candidate.resolve()
        except OSError as exc:
            errors.append(f"Unresolvable path {rel_path}: {exc}")
            continue
        if not resolved.is_relative_to(root):
            errors.append(f"Path or symlink escapes root: {rel_path}")
            continue
        if not resolved.is_file():
            errors.append(f"Missing file: {rel_path}")
            continue
        actual = sha256_file(resolved)
        if actual != expected.lower().strip():
            errors.append(
                f"Hash mismatch for {rel_path}: expected {expected}, got {actual}"
            )
    return len(errors) == 0, errors


def _parse_manifest_entries(manifest_path: Path | str) -> tuple[dict[str, str] | None, list[str]]:
    manifest = Path(manifest_path)
    if not manifest.is_file():
        return None, [f"Manifest file not found: {manifest}"]

    expected: dict[str, str] = {}
    for line_no, raw_line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            return None, [f"Invalid manifest line {line_no}: {raw_line!r}"]
        digest, rel = parts[0].strip(), parts[1].strip().lstrip("*")
        expected[rel] = digest
    return expected, []


def verify_checkpoint_manifest(
    manifest_path: Path | str,
    root_dir: Path | str,
    *,
    allow_empty: bool = True,
) -> tuple[bool, list[str]]:
    """Parses a standard sha256sum manifest file and verifies all listed files under root_dir."""
    expected, parse_errors = _parse_manifest_entries(manifest_path)
    if expected is None:
        return False, parse_errors
    if not expected:
        if not allow_empty:
            return False, [f"Manifest is empty: {manifest_path}"]
        return True, []
    return verify_file_hashes(expected, root_dir)


def can_cleanup_remote(
    manifest_path: Path | str,
    *,
    staging_verified: bool,
    dest_verified: bool,
    import_ok: bool,
) -> tuple[bool, str]:
    """Returns (True, 'ok') only when manifest is non-empty and all checks and imports passed."""
    expected, parse_errors = _parse_manifest_entries(manifest_path)
    if expected is None:
        return False, "; ".join(parse_errors)
    if not expected:
        return False, f"Refusing remote cleanup: manifest is empty ({manifest_path})"
    if not staging_verified or not dest_verified:
        return False, "Refusing remote cleanup: SHA-256 verification did not pass on both copies"
    if not import_ok:
        return False, "Refusing remote cleanup: tracking import reported errors"
    return True, "ok"


def _dir_file_manifest(folder: Path) -> dict[str, str]:
    root = folder.resolve()
    manifest: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        digest = sha256_file(path)
        if digest is not None:
            manifest[rel] = digest
    return manifest


def check_run_dir_conflict(
    staging_dir: Path | str,
    dest_dir: Path | str,
) -> tuple[bool, list[str]]:
    """Returns (has_conflict, reasons) when dest_dir exists and its manifest differs from staging_dir."""
    dest = Path(dest_dir)
    if not dest.exists():
        return False, []
    if not dest.is_dir():
        return True, [f"Destination exists and is not a directory: {dest}"]
    dest_manifest = _dir_file_manifest(dest)
    if not dest_manifest:
        return False, []

    stage = Path(staging_dir)
    if not stage.is_dir():
        return True, [f"Staging directory not found: {stage}"]
    stage_manifest = _dir_file_manifest(stage)

    reasons: list[str] = []
    for rel in sorted(set(stage_manifest) | set(dest_manifest)):
        in_stage = rel in stage_manifest
        in_dest = rel in dest_manifest
        if in_stage and not in_dest:
            reasons.append(f"File present in staging but missing in destination: {rel}")
        elif in_dest and not in_stage:
            reasons.append(f"File present in destination but missing in staging: {rel}")
        elif stage_manifest[rel] != dest_manifest[rel]:
            reasons.append(f"File content differs for {rel}")
    if reasons:
        date_stamp = time.strftime("%Y%m%d")
        reasons.append(
            f"Resolve an incomplete Mac run folder: move {dest} to "
            f"outputs/_failed-{date_stamp}/ or delete it, then pull again."
        )
    return len(reasons) > 0, reasons


def sqlite_backup(src_db: Path | str, dst_db: Path | str) -> Path:
    """Creates a consistent SQLite copy using the sqlite3 online backup API."""
    src_path = Path(src_db).resolve()
    dst_path = Path(dst_db).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Source SQLite database not found: {src_path}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(src_path)) as src_conn, sqlite3.connect(str(dst_path)) as dst_conn:
        src_conn.backup(dst_conn)
    return dst_path


_BACKUP_STAMP_RE = re.compile(r"\.bak-(\d{8}-\d{6})(?:-(\d+))?$")


def _backup_sort_key(path: Path) -> tuple[int, str, int, int, str]:
    """Returns a chronological sort key for SQLite backup files."""
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    match = _BACKUP_STAMP_RE.search(path.name)
    if match:
        stamp = match.group(1)
        seq = int(match.group(2)) if match.group(2) else 1
        return (1, stamp, seq, mtime_ns, path.name)
    return (0, "", 0, mtime_ns, path.name)


def _prune_sqlite_backups(
    db_path: Path,
    *,
    keep: int = 5,
    protect: Path | None = None,
) -> list[Path]:
    """Deletes older <db>.bak-* files and keeps only the latest backups."""
    if keep < 1 or not db_path.parent.is_dir():
        return []
    backups = [p for p in db_path.parent.glob(f"{db_path.name}.bak-*") if p.is_file()]
    if len(backups) <= keep:
        return []
    ordered = sorted(backups, key=_backup_sort_key)
    protected = protect.resolve() if protect is not None else None
    removed: list[Path] = []
    for candidate in ordered[: len(ordered) - keep]:
        if protected is not None and candidate.resolve() == protected:
            continue
        try:
            candidate.unlink()
            removed.append(candidate)
        except OSError:
            pass
    return removed


def _backup_sqlite_db(db_path: Path, *, max_backups: int = 5) -> Path:
    """Backs up a SQLite file and keeps only the latest max_backups copies."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    prefix = f"{db_path.name}.bak-{stamp}"
    max_seq = 0
    if db_path.parent.is_dir():
        for existing in db_path.parent.glob(f"{prefix}*"):
            match = _BACKUP_STAMP_RE.search(existing.name)
            if match and match.group(1) == stamp:
                seq = int(match.group(2)) if match.group(2) else 1
                max_seq = max(max_seq, seq)
    candidate = (
        db_path.with_name(prefix)
        if max_seq == 0
        else db_path.with_name(f"{prefix}-{max_seq + 1}")
    )
    try:
        created = sqlite_backup(db_path, candidate)
    except sqlite3.Error:
        shutil.copy2(db_path, candidate)
        created = candidate
    _prune_sqlite_backups(db_path, keep=max_backups, protect=created)
    return created


@dataclass
class OptunaMergeReport:
    """Holds the summary of merging Optuna studies from a staged SQLite DB into the permanent DB."""

    source_db: str
    dest_db: str
    dry_run: bool
    backup_path: str | None = None
    studies_created: int = 0
    studies_merged: int = 0
    trials_added: int = 0
    trials_skipped: int = 0
    per_study: dict[str, dict[str, int | str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_db": self.source_db,
            "dest_db": self.dest_db,
            "dry_run": self.dry_run,
            "backup_path": self.backup_path,
            "studies_created": self.studies_created,
            "studies_merged": self.studies_merged,
            "trials_added": self.trials_added,
            "trials_skipped": self.trials_skipped,
            "per_study": dict(self.per_study),
        }


def _trial_fingerprint(trial: Any) -> str:
    """Builds a deterministic key from trial number, params, values, and state."""
    payload = {
        "number": int(trial.number),
        "params": dict(trial.params),
        "values": list(trial.values) if trial.values is not None else None,
        "state": str(trial.state),
    }
    return json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))


def _resolve_optuna_source_db(source: Path | str) -> Path:
    raw = str(source).strip()
    if raw.startswith("sqlite:///"):
        db_file = Path(raw[len("sqlite:///") :]).resolve()
    else:
        path = Path(raw).resolve()
        db_file = (path / "optuna.db") if path.is_dir() else path
    if not db_file.is_file():
        raise FileNotFoundError(f"Source Optuna DB not found: {db_file}")
    return db_file


def _copy_finished_trial(optuna_mod: Any, trial: Any, user_attrs: dict[str, Any]) -> Any:
    values = list(trial.values) if trial.values is not None else None
    single_val = values[0] if (values is not None and len(values) == 1) else None
    multi_vals = values if (values is not None and len(values) > 1) else None
    return optuna_mod.trial.create_trial(
        state=trial.state,
        value=single_val,
        values=multi_vals,
        params=dict(trial.params),
        distributions=dict(trial.distributions),
        user_attrs=user_attrs,
        system_attrs=dict(trial.system_attrs),
        intermediate_values=dict(trial.intermediate_values),
    )


def merge_optuna_db(
    source: Path | str,
    *,
    dest_db: Path | str | None = None,
    dest_root: Path | str | None = None,
    dry_run: bool = False,
) -> OptunaMergeReport:
    """Merges studies and finished trials from a staged Optuna SQLite DB into the permanent DB.

    Validates study directions before any write. Backs up an existing destination DB
    to <db>.bak-<timestamp>. Copies only finished trials (COMPLETE, PRUNED, FAIL) for
    new and existing studies. Deduplicates by trial_uuid or fingerprint.
    """
    import optuna
    from optuna.trial import TrialState

    src_file = _resolve_optuna_source_db(source)
    if dest_db is not None:
        dst_file = Path(dest_db).resolve()
    else:
        dst_file = resolve_local_root(dest_root) / "outputs" / "optuna" / "optuna.db"
    if src_file == dst_file:
        raise ValueError("Source and destination Optuna DB paths must differ")

    src_uri = sqlite_uri_for_path(src_file)
    dst_uri = sqlite_uri_for_path(dst_file)
    report = OptunaMergeReport(
        source_db=str(src_file),
        dest_db=str(dst_file),
        dry_run=dry_run,
    )

    src_summaries = optuna.study.get_all_study_summaries(storage=src_uri)
    if not src_summaries:
        return report

    existing_dst_names: set[str] = set()
    if dst_file.is_file():
        existing_dst_names = {
            s.study_name for s in optuna.study.get_all_study_summaries(storage=dst_uri)
        }

    # Validates first: the directions must match for every existing study before any write.
    for summary in src_summaries:
        name = summary.study_name
        if name in existing_dst_names:
            src_study = optuna.load_study(study_name=name, storage=src_uri)
            dst_study = optuna.load_study(study_name=name, storage=dst_uri)
            if list(src_study.directions) != list(dst_study.directions):
                raise ValueError(
                    f"Direction mismatch for study {name!r}: "
                    f"source={list(src_study.directions)} vs destination={list(dst_study.directions)}"
                )

    if not dry_run:
        plan = merge_optuna_db(source, dest_db=dst_file, dry_run=True)
        if plan.trials_added == 0 and plan.studies_created == 0:
            report.studies_merged = plan.studies_merged
            report.trials_skipped = plan.trials_skipped
            report.per_study = plan.per_study
            return report
        if dst_file.is_file():
            if plan.trials_added > 0:
                backup_file = _backup_sqlite_db(dst_file, max_backups=5)
                report.backup_path = str(backup_file)
        else:
            dst_file.parent.mkdir(parents=True, exist_ok=True)

    finished_states = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)

    for summary in src_summaries:
        name = summary.study_name
        src_study = optuna.load_study(study_name=name, storage=src_uri)
        src_trials = src_study.get_trials(deepcopy=False)

        if name not in existing_dst_names:
            finished_trials = [t for t in src_trials if t.state in finished_states]
            skipped_unfinished = len(src_trials) - len(finished_trials)

            if not dry_run:
                if skipped_unfinished == 0:
                    optuna.copy_study(
                        from_study_name=name,
                        from_storage=src_uri,
                        to_storage=dst_uri,
                        to_study_name=name,
                    )
                else:
                    new_dst = optuna.create_study(
                        study_name=name,
                        storage=dst_uri,
                        directions=list(src_study.directions),
                    )
                    for uk, uv in src_study.user_attrs.items():
                        new_dst.set_user_attr(uk, uv)
                    for trial in finished_trials:
                        user_attrs = dict(trial.user_attrs)
                        if not user_attrs.get("trial_uuid"):
                            user_attrs["_merged_trial_fp"] = _trial_fingerprint(trial)
                        new_dst.add_trial(_copy_finished_trial(optuna, trial, user_attrs))
                existing_dst_names.add(name)

            report.studies_created += 1
            report.trials_added += len(finished_trials)
            report.trials_skipped += skipped_unfinished
            report.per_study[name] = {
                "action": "copied_study",
                "added": len(finished_trials),
                "skipped": skipped_unfinished,
            }
            continue

        dst_study = optuna.load_study(study_name=name, storage=dst_uri)
        dst_trials = dst_study.get_trials(deepcopy=False)
        dst_uuids = {
            str(t.user_attrs["trial_uuid"])
            for t in dst_trials
            if t.user_attrs.get("trial_uuid")
        }
        dst_fps = {_trial_fingerprint(t) for t in dst_trials}
        dst_merged_fps = {
            str(t.user_attrs["_merged_trial_fp"])
            for t in dst_trials
            if t.user_attrs.get("_merged_trial_fp")
        }

        added = 0
        skipped = 0
        for trial in src_trials:
            if trial.state not in finished_states:
                skipped += 1
                continue

            t_uuid = trial.user_attrs.get("trial_uuid")
            fp = _trial_fingerprint(trial)
            if (t_uuid and str(t_uuid) in dst_uuids) or (fp in dst_fps) or (fp in dst_merged_fps):
                skipped += 1
                continue

            if not dry_run:
                user_attrs = dict(trial.user_attrs)
                if not t_uuid:
                    user_attrs["_merged_trial_fp"] = fp
                dst_study.add_trial(_copy_finished_trial(optuna, trial, user_attrs))

            if t_uuid:
                dst_uuids.add(str(t_uuid))
            dst_fps.add(fp)
            dst_merged_fps.add(fp)
            added += 1

        report.studies_merged += 1
        report.trials_added += added
        report.trials_skipped += skipped
        report.per_study[name] = {
            "action": "merged_study",
            "added": added,
            "skipped": skipped,
        }

    return report
