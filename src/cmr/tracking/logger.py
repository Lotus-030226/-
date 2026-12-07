"""Wraps MLflow logging so failures never stop a run, and resolves Model Registry artifacts."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Sequence
import warnings

from .env import flatten_params
from .store import TrackingTarget, resolve_local_root, resolve_tracking_uri


def _now_ms() -> int:
    return int(time.time() * 1000)


def _chunked(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def configure_system_metrics(
    enabled: bool = True,
    *,
    sampling_interval: float = 5.0,
) -> bool:
    """Configures MLflow system metrics logging flag and sampling interval safely."""
    try:
        import mlflow

        if enabled:
            if hasattr(mlflow, "set_system_metrics_sampling_interval"):
                mlflow.set_system_metrics_sampling_interval(float(sampling_interval))
            if hasattr(mlflow, "enable_system_metrics_logging"):
                mlflow.enable_system_metrics_logging()
                return True
        else:
            if hasattr(mlflow, "disable_system_metrics_logging"):
                mlflow.disable_system_metrics_logging()
                return False
    except Exception as exc:
        warnings.warn(
            f"System metrics configuration failed ({type(exc).__name__}: {exc}); continuing.",
            RuntimeWarning,
            stacklevel=2,
        )
    return False


class SafeTracker:
    """Wraps MLflow client calls so tracking failures never interrupt a run."""

    def __init__(
        self,
        experiment_name: str,
        *,
        run_name: str | None = None,
        tracking_uri: str | None = None,
        local_root: Path | str | None = None,
        env_file: Path | str | None = None,
        parent_run_id: str | None = None,
        tags: dict[str, Any] | None = None,
        tag_prefix: str = "exp",
        timeout_s: float = 2.0,
        enabled: bool = True,
        log_system_metrics: bool = False,
        system_metrics_interval: float = 5.0,
    ) -> None:
        self.experiment_name = experiment_name
        self.run_name = run_name
        self._explicit_uri = tracking_uri
        self.local_root = resolve_local_root(local_root)
        self.env_file = Path(env_file) if env_file is not None else None
        self.parent_run_id = parent_run_id
        self._initial_tags = dict(tags or {})
        self.tag_prefix = tag_prefix
        self.timeout_s = float(timeout_s)
        self.enabled = bool(enabled)
        self.log_system_metrics = bool(log_system_metrics)
        self.system_metrics_interval = float(system_metrics_interval)

        self._target: TrackingTarget | None = None
        self._client: Any = None
        self._run_id: str | None = None
        self._artifact_uri: str | None = None
        self._system_metrics_enabled = False
        self._system_monitor: Any = None
        self._ended = False

    @property
    def run_id(self) -> str | None:
        return self._run_id

    @property
    def active(self) -> bool:
        return self.enabled and self._client is not None and self._run_id is not None and not self._ended

    @property
    def is_offline(self) -> bool:
        return bool(self._target.is_offline) if self._target is not None else False

    @property
    def tracking_uri(self) -> str | None:
        return self._target.uri if self._target is not None else None

    @property
    def target(self) -> TrackingTarget | None:
        return self._target

    @property
    def system_metrics_enabled(self) -> bool:
        return self._system_metrics_enabled

    def _warn(self, action: str, exc: Exception) -> None:
        warnings.warn(
            f"Tracking {action} failed ({type(exc).__name__}: {exc}); continuing without interruption.",
            RuntimeWarning,
            stacklevel=3,
        )

    def _start_system_monitor(self) -> None:
        if not self.log_system_metrics or self._run_id is None:
            return
        self._system_metrics_enabled = configure_system_metrics(
            True, sampling_interval=self.system_metrics_interval
        )
        try:
            from mlflow.system_metrics.system_metrics_monitor import SystemMetricsMonitor

            target_uri = self._target.uri if self._target is not None else None
            try:
                monitor = SystemMetricsMonitor(
                    self._run_id,
                    sampling_interval=self.system_metrics_interval,
                    samples_before_logging=1,
                    tracking_uri=target_uri,
                )
            except TypeError:  # older MLflow without these keyword arguments
                monitor = SystemMetricsMonitor(self._run_id)
            if hasattr(monitor, "client"):
                monitor.client = self._client
            monitor.start()
            self._system_monitor = monitor
        except Exception as exc:
            self._warn("system_metrics_start", exc)
            self._system_monitor = None

    def _stop_system_monitor(self) -> None:
        if self._system_monitor is None:
            return
        try:
            self._system_monitor.finish()
        except Exception as exc:
            self._warn("system_metrics_finish", exc)
        finally:
            self._system_monitor = None

    def start(self) -> SafeTracker:
        """Resolves backend URI and opens an MLflow run without raising on failure."""
        if not self.enabled or self._run_id is not None:
            return self
        try:
            from mlflow.tracking import MlflowClient

            self._target = resolve_tracking_uri(
                env_uri=self._explicit_uri,
                local_root=self.local_root,
                timeout_s=self.timeout_s,
                env_file=self.env_file,
            )
            self._client = MlflowClient(tracking_uri=self._target.uri)

            exp = self._client.get_experiment_by_name(self.experiment_name)
            if exp is None:
                exp_id = self._client.create_experiment(
                    self.experiment_name,
                    artifact_location=self._target.artifact_location,
                )
            else:
                exp_id = exp.experiment_id

            run_tags: dict[str, str] = {
                str(k): str(v) for k, v in self._initial_tags.items() if v is not None
            }
            if self._target.is_offline:
                run_tags[f"{self.tag_prefix}.offline"] = "true"
            if self.parent_run_id:
                run_tags["mlflow.parentRunId"] = self.parent_run_id
            if self.log_system_metrics:
                run_tags[f"{self.tag_prefix}.system_metrics"] = "true"
                run_tags[f"{self.tag_prefix}.system_metrics_interval_s"] = str(
                    self.system_metrics_interval
                )

            run = self._client.create_run(
                experiment_id=exp_id,
                start_time=_now_ms(),
                tags=run_tags,
                run_name=self.run_name,
            )
            self._run_id = run.info.run_id
            self._artifact_uri = run.info.artifact_uri
            self._start_system_monitor()
        except Exception as exc:
            self._warn("start", exc)
            self._client = None
            self._run_id = None
        return self

    def __enter__(self) -> SafeTracker:
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        status = "FAILED" if exc_type is not None else "FINISHED"
        self.end(status=status)

    def end(self, status: str = "FINISHED") -> None:
        """Terminates the MLflow run safely."""
        if self._ended:
            return
        self._ended = True
        self._stop_system_monitor()
        if self._client is None or self._run_id is None:
            return
        try:
            self._client.set_terminated(self._run_id, status=status, end_time=_now_ms())
        except Exception as exc:
            self._warn("end", exc)

    def log_params(self, params: dict[str, Any], *, flatten: bool = True) -> None:
        """Logs run parameters safely in batches."""
        if not self.active or not params:
            return
        try:
            from mlflow.entities import Param

            flat = flatten_params(params) if flatten else {
                str(k): str(v)[:500] for k, v in params.items() if v is not None
            }
            items = [Param(k, v) for k, v in flat.items()]
            for chunk in _chunked(items, 100):
                self._client.log_batch(self._run_id, params=chunk)
        except Exception as exc:
            self._warn("log_params", exc)

    def set_tags(self, tags: dict[str, Any]) -> None:
        """Sets run tags safely in batches."""
        if not self.active or not tags:
            return
        try:
            from mlflow.entities import RunTag

            items = [RunTag(str(k), str(v)) for k, v in tags.items() if v is not None]
            for chunk in _chunked(items, 100):
                self._client.log_batch(self._run_id, tags=chunk)
        except Exception as exc:
            self._warn("set_tags", exc)

    def log_metrics(self, metrics: dict[str, float | int | None], step: int | None = None) -> None:
        """Logs finite numeric metrics safely. None and NaN values are skipped."""
        if not self.active or not metrics:
            return
        try:
            from mlflow.entities import Metric

            ts = _now_ms()
            step_int = int(step) if step is not None else 0
            items: list[Any] = []
            for key, value in metrics.items():
                if value is None or isinstance(value, bool):
                    continue
                fval = float(value)
                if not math.isfinite(fval):
                    continue
                items.append(Metric(str(key), fval, ts, step_int))
            for chunk in _chunked(items, 1000):
                self._client.log_batch(self._run_id, metrics=chunk)
        except Exception as exc:
            self._warn("log_metrics", exc)

    def log_metric(self, key: str, value: float | int | None, step: int | None = None) -> None:
        """Logs one finite numeric metric safely."""
        self.log_metrics({key: value}, step=step)

    def log_artifact(self, local_path: Path | str, artifact_path: str | None = None) -> None:
        """Logs one local file as an MLflow artifact safely."""
        if not self.active:
            return
        path = Path(local_path)
        if not path.is_file():
            return
        try:
            self._client.log_artifact(self._run_id, str(path), artifact_path=artifact_path)
        except Exception as exc:
            self._warn(f"log_artifact({path.name})", exc)

    def log_artifacts(self, local_dir: Path | str, artifact_path: str | None = None) -> None:
        """Logs a local directory recursively as MLflow artifacts safely."""
        if not self.active:
            return
        folder = Path(local_dir)
        if not folder.is_dir():
            return
        try:
            self._client.log_artifacts(self._run_id, str(folder), artifact_path=artifact_path)
        except Exception as exc:
            self._warn(f"log_artifacts({folder.name})", exc)

    def log_dict(self, payload: dict[str, Any], artifact_file: str) -> None:
        """Serializes a mapping to JSON and logs it as an artifact safely."""
        if not self.active:
            return
        try:
            rel = Path(artifact_file)
            sub_dir = rel.parent.as_posix() if str(rel.parent) not in ("", ".") else None
            with tempfile.TemporaryDirectory() as tmp:
                tmp_file = Path(tmp) / rel.name
                tmp_file.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
                    encoding="utf-8",
                )
                self._client.log_artifact(self._run_id, str(tmp_file), artifact_path=sub_dir)
        except Exception as exc:
            self._warn(f"log_dict({artifact_file})", exc)

    def register_artifact_model(
        self,
        model_name: str,
        local_path: Path | str,
        *,
        artifact_path: str = "model",
        alias: str | None = "champion",
    ) -> str | None:
        """Uploads a model file artifact, registers a model version, and sets an optional alias."""
        if not self.active:
            return None
        path = Path(local_path)
        if not path.is_file():
            return None
        try:
            from mlflow.exceptions import MlflowException

            self._client.log_artifact(self._run_id, str(path), artifact_path=artifact_path)
            try:
                self._client.create_registered_model(model_name)
            except MlflowException as exc:
                if getattr(exc, "error_code", "") != "RESOURCE_ALREADY_EXISTS":
                    raise

            source = (
                f"{self._artifact_uri.rstrip('/')}/{artifact_path}"
                if self._artifact_uri
                else f"runs:/{self._run_id}/{artifact_path}"
            )
            mv = self._client.create_model_version(
                name=model_name,
                source=source,
                run_id=self._run_id,
            )
            if alias:
                self._client.set_registered_model_alias(model_name, alias, mv.version)
            return str(mv.version)
        except Exception as exc:
            self._warn(f"register_model({model_name})", exc)
            return None


def _pick_downloaded_file(downloaded: Path, suffixes: Sequence[str] | None = None) -> Path:
    if downloaded.is_file():
        return downloaded
    files = sorted(p for p in downloaded.rglob("*") if p.is_file())
    if suffixes:
        wanted = tuple(s.lower() for s in suffixes)
        matching = [p for p in files if p.suffix.lower() in wanted]
        if matching:
            return matching[0]
    if not files:
        raise FileNotFoundError(f"No model artifact file found in {downloaded}")
    return files[0]


_SAFE_CACHE_PART_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_cache_subdir(base_cache: Path, name: str) -> Path:
    """Creates a validated cache subdirectory strictly inside base_cache."""
    root = base_cache.resolve()
    if (
        not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or ".." in name
        or not _SAFE_CACHE_PART_RE.fullmatch(name)
    ):
        raise ValueError(f"Unsafe model cache path component: {name!r}")
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise ValueError(f"Model cache path escapes cache root: {name!r}")
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def _assert_within_cache(base_cache: Path, file_path: Path) -> Path:
    root = base_cache.resolve()
    resolved = file_path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Resolved model artifact escapes cache root: {file_path}")
    return resolved


def resolve_model_uri(
    uri_or_path: Path | str,
    *,
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
    env_file: Path | str | None = None,
    timeout_s: float = 2.0,
    filename_suffixes: Sequence[str] | None = None,
    cache_dir: Path | str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Resolves a local path, models:/name@alias, models:/name/ver, or runs:/id/path."""
    raw = str(uri_or_path).strip()
    if not raw.startswith(("models:/", "runs:/")):
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        return path, {}

    from mlflow.tracking import MlflowClient

    target = resolve_tracking_uri(
        env_uri=tracking_uri,
        local_root=local_root,
        timeout_s=timeout_s,
        env_file=env_file,
    )
    client = MlflowClient(tracking_uri=target.uri)

    base_cache = (
        Path(cache_dir).resolve()
        if cache_dir is not None
        else (target.local_artifacts_dir.parent / "model_cache").resolve()
    )
    base_cache.mkdir(parents=True, exist_ok=True)

    if raw.startswith("models:/"):
        spec = raw[len("models:/") :]
        alias: str | None = None
        if "@" in spec:
            model_name, alias = spec.split("@", 1)
            if not _SAFE_CACHE_PART_RE.fullmatch(model_name) or ".." in model_name:
                raise ValueError(f"Unsafe model name in URI {raw!r}")
            mv = client.get_model_version_by_alias(model_name, alias)
        elif "/" in spec:
            model_name, version = spec.split("/", 1)
            if not _SAFE_CACHE_PART_RE.fullmatch(model_name) or ".." in model_name:
                raise ValueError(f"Unsafe model name in URI {raw!r}")
            mv = client.get_model_version(model_name, version)
        else:
            raise ValueError(
                f"Invalid model URI {raw!r}. Use models:/<name>@<alias> or models:/<name>/<version>."
            )

        dst = _safe_cache_subdir(base_cache, f"{model_name}_v{mv.version}")
        run_id = mv.run_id
        downloaded_path: Path | None = None
        if run_id:
            try:
                downloaded = client.download_artifacts(run_id, "model", dst_path=str(dst))
                downloaded_path = Path(downloaded)
            except Exception:
                downloaded_path = None
        if downloaded_path is None:
            import mlflow

            downloaded = mlflow.artifacts.download_artifacts(
                artifact_uri=mv.source,
                tracking_uri=target.uri,
                dst_path=str(dst),
            )
            downloaded_path = Path(downloaded)

        model_file = _assert_within_cache(
            base_cache, _pick_downloaded_file(downloaded_path, suffixes=filename_suffixes)
        )
        return model_file, {
            "model_uri": raw,
            "model_name": model_name,
            "model_version": str(mv.version),
            "model_alias": alias,
            "source_run_id": run_id,
            "tracking_uri": target.uri,
        }

    # runs:/<run_id>/<artifact_subpath>
    spec = raw[len("runs:/") :]
    if "/" not in spec:
        raise ValueError(f"Invalid runs URI {raw!r}. Expected runs:/<run_id>/<artifact_path>.")
    run_id, subpath = spec.split("/", 1)
    if subpath.startswith(("/", "\\")) or ".." in Path(subpath).parts:
        raise ValueError(f"Unsafe artifact subpath in URI {raw!r}")
    dst = _safe_cache_subdir(base_cache, f"run_{run_id}")
    downloaded = client.download_artifacts(run_id, subpath, dst_path=str(dst))
    model_file = _assert_within_cache(
        base_cache, _pick_downloaded_file(Path(downloaded), suffixes=filename_suffixes)
    )
    return model_file, {
        "model_uri": raw,
        "source_run_id": run_id,
        "tracking_uri": target.uri,
    }
