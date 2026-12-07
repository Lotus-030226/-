"""Resolves the tracking store URI, checks health and status, and starts the offline UI."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from dotenv import dotenv_values

DEFAULT_LOCAL_DB_REL = Path("outputs") / "mlflow" / "mlflow.db"
DEFAULT_LOCAL_ARTIFACTS_REL = Path("outputs") / "mlflow" / "artifacts"


@dataclass(frozen=True)
class TrackingTarget:
    """Holds the resolved MLflow tracking backend target."""

    uri: str
    artifact_location: str | None
    is_offline: bool
    configured_uri: str | None
    reason: str
    local_db_path: Path
    local_artifacts_dir: Path


def sqlite_uri_for_path(db_path: Path | str) -> str:
    """Returns a SQLAlchemy SQLite URI for an absolute path."""
    resolved = Path(db_path).resolve()
    return f"sqlite:///{resolved.as_posix()}"


def resolve_local_root(local_root: Path | str | None = None) -> Path:
    """Resolves local tracking root: explicit local_root > TRACKING_LOCAL_ROOT > cwd."""
    if local_root is not None:
        return Path(local_root).resolve()
    env_root = os.environ.get("TRACKING_LOCAL_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    return Path.cwd().resolve()


def local_store_paths(local_root: Path | str | None = None) -> tuple[Path, Path]:
    """Returns local SQLite DB path and artifacts directory under resolved local root."""
    base = resolve_local_root(local_root)
    return base / DEFAULT_LOCAL_DB_REL, base / DEFAULT_LOCAL_ARTIFACTS_REL


def ensure_local_store_dirs(local_root: Path | str | None = None) -> tuple[Path, Path]:
    """Creates parent folders for the local SQLite store and artifacts directory."""
    db_path, artifacts_dir = local_store_paths(local_root)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return db_path, artifacts_dir


def is_http_uri(uri: str | None) -> bool:
    """Returns True if uri uses http or https."""
    if not uri:
        return False
    scheme = urlparse(uri).scheme.lower()
    return scheme in ("http", "https")


def read_configured_uri(
    *,
    env_uri: str | None = None,
    env_file: Path | str | None = None,
    local_root: Path | str | None = None,
    use_environ: bool = True,
) -> str | None:
    """Resolves MLFLOW_TRACKING_URI from explicit arg, environment, or .env file."""
    if env_uri is not None:
        cleaned = env_uri.strip()
        return cleaned or None
    if use_environ:
        val = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
        if val:
            return val
    base = resolve_local_root(local_root)
    dotenv_path = Path(env_file) if env_file is not None else base / ".env"
    if dotenv_path.is_file():
        values = dotenv_values(dotenv_path)
        raw = values.get("MLFLOW_TRACKING_URI")
        if raw and raw.strip():
            return raw.strip()
    return None


def check_server_health(uri: str, timeout_s: float = 2.0) -> tuple[bool, str]:
    """Checks whether an HTTP MLflow tracking server responds within timeout_s."""
    if not is_http_uri(uri):
        return True, "non_http_uri"
    base = uri.rstrip("/")
    last_error = "unknown_error"
    for endpoint in ("/health", "/version"):
        url = f"{base}{endpoint}"
        req = Request(url, method="GET")
        try:
            with urlopen(req, timeout=float(timeout_s)) as resp:
                status = getattr(resp, "status", 200)
                if 200 <= int(status) < 300:
                    return True, f"ok:{endpoint}"
                last_error = f"http_{status}:{endpoint}"
        except HTTPError as exc:
            if exc.code == 404:
                last_error = f"http_404:{endpoint}"
                continue
            return False, f"http_{exc.code}:{endpoint}"
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            return False, f"{type(exc).__name__}: {exc}"
    return False, last_error


def resolve_tracking_uri(
    *,
    env_uri: str | None = None,
    local_root: Path | str | None = None,
    timeout_s: float = 2.0,
    env_file: Path | str | None = None,
    use_environ: bool = True,
) -> TrackingTarget:
    """Resolves tracking URI with automatic offline SQLite fallback."""
    db_path, artifacts_dir = local_store_paths(local_root)
    configured = read_configured_uri(
        env_uri=env_uri,
        env_file=env_file,
        local_root=local_root,
        use_environ=use_environ,
    )

    if configured:
        if is_http_uri(configured):
            ok, detail = check_server_health(configured, timeout_s=timeout_s)
            if ok:
                return TrackingTarget(
                    uri=configured,
                    artifact_location=None,
                    is_offline=False,
                    configured_uri=configured,
                    reason=f"server_reachable ({detail})",
                    local_db_path=db_path,
                    local_artifacts_dir=artifacts_dir,
                )
            ensure_local_store_dirs(local_root)
            return TrackingTarget(
                uri=sqlite_uri_for_path(db_path),
                artifact_location=artifacts_dir.resolve().as_uri(),
                is_offline=True,
                configured_uri=configured,
                reason=f"server_unreachable ({detail})",
                local_db_path=db_path,
                local_artifacts_dir=artifacts_dir,
            )
        direct_art_loc: str | None = None
        if configured.startswith("sqlite:///"):
            art_dir = (Path(configured[len("sqlite:///") :]).resolve().parent / "artifacts").resolve()
            art_dir.mkdir(parents=True, exist_ok=True)
            direct_art_loc = art_dir.as_uri()
        return TrackingTarget(
            uri=configured,
            artifact_location=direct_art_loc,
            is_offline=False,
            configured_uri=configured,
            reason="configured_direct_uri",
            local_db_path=db_path,
            local_artifacts_dir=artifacts_dir,
        )

    ensure_local_store_dirs(local_root)
    return TrackingTarget(
        uri=sqlite_uri_for_path(db_path),
        artifact_location=artifacts_dir.resolve().as_uri(),
        is_offline=True,
        configured_uri=None,
        reason="no_uri_configured",
        local_db_path=db_path,
        local_artifacts_dir=artifacts_dir,
    )


def count_local_runs(
    db_path: Path,
    *,
    tag_prefix: str = "exp",
) -> dict[str, int]:
    """Counts total, offline, and unsynced runs in a local SQLite MLflow store."""
    if not db_path.is_file():
        return {"total_runs": 0, "offline_runs": 0, "unsynced_runs": 0}
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=sqlite_uri_for_path(db_path))
        experiments = client.search_experiments()
        total = 0
        offline = 0
        unsynced = 0
        offline_key = f"{tag_prefix}.offline"
        synced_key = f"{tag_prefix}.synced_to"
        for exp in experiments:
            token: str | None = None
            while True:
                page = client.search_runs(
                    experiment_ids=[exp.experiment_id],
                    max_results=1000,
                    page_token=token,
                )
                for run in page:
                    total += 1
                    tags = run.data.tags
                    if tags.get(offline_key) == "true":
                        offline += 1
                        if synced_key not in tags:
                            unsynced += 1
                token = getattr(page, "token", None)
                if not token:
                    break
        return {"total_runs": total, "offline_runs": offline, "unsynced_runs": unsynced}
    except Exception:
        return {"total_runs": 0, "offline_runs": 0, "unsynced_runs": 0}


def tracking_status(
    *,
    local_root: Path | str | None = None,
    env_uri: str | None = None,
    env_file: Path | str | None = None,
    tag_prefix: str = "exp",
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Inspects configured tracking server health and local offline store counts."""
    target = resolve_tracking_uri(
        env_uri=env_uri,
        local_root=local_root,
        timeout_s=timeout_s,
        env_file=env_file,
    )
    counts = count_local_runs(target.local_db_path, tag_prefix=tag_prefix)
    return {
        "configured_uri": target.configured_uri,
        "active_uri": target.uri,
        "is_offline": target.is_offline,
        "reason": target.reason,
        "local_db_path": str(target.local_db_path),
        "local_db_exists": target.local_db_path.is_file(),
        "local_artifacts_dir": str(target.local_artifacts_dir),
        **counts,
    }


def build_offline_ui_command(
    local_root: Path | str | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 5001,
) -> list[str]:
    """Builds the command list to start MLflow UI on the local SQLite store."""
    db_path, artifacts_dir = ensure_local_store_dirs(local_root)
    return [
        sys.executable,
        "-m",
        "mlflow",
        "ui",
        "--backend-store-uri",
        sqlite_uri_for_path(db_path),
        "--default-artifact-root",
        artifacts_dir.resolve().as_uri(),
        "--host",
        str(host),
        "--port",
        str(int(port)),
    ]


def launch_offline_ui(
    local_root: Path | str | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 5001,
) -> int:
    """Starts MLflow UI against the local offline SQLite store."""
    cmd = build_offline_ui_command(local_root, host=host, port=port)
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)
