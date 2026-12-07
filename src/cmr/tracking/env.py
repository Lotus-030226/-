"""Collects environment, hardware, git, and reproducibility hash tags."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
from typing import Any


def sha256_file(path: Path | str | None) -> str | None:
    """Returns SHA-256 hex digest of a file, or None if missing or unreadable."""
    if path is None:
        return None
    try:
        file_path = Path(path)
        if not file_path.is_file():
            return None
        digest = hashlib.sha256()
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def sha256_dict(payload: dict[str, Any]) -> str:
    """Returns deterministic SHA-256 hex digest of a JSON-serializable mapping."""
    canonical = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def flatten_params(
    mapping: dict[str, Any],
    *,
    prefix: str = "",
    max_len: int = 500,
) -> dict[str, str]:
    """Flattens nested config dicts into dot-separated string parameter pairs."""
    flat: dict[str, str] = {}
    for key, value in mapping.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_params(value, prefix=full_key, max_len=max_len))
        elif isinstance(value, (list, tuple)):
            text = json.dumps(value, default=str)
            flat[full_key] = text[:max_len]
        elif value is None:
            flat[full_key] = "null"
        else:
            flat[full_key] = str(value)[:max_len]
    return flat


def _lookup_git_env(suffix: str, env_prefix: str | None = None) -> str | None:
    """Looks up a git env override by explicit prefix, standard name, or *_GIT_<suffix>."""
    candidates: list[str] = []
    if env_prefix:
        candidates.append(f"{env_prefix.strip().upper()}_GIT_{suffix}")
    candidates.extend([f"TRACKING_GIT_{suffix}", f"GIT_{suffix}"])
    for key in candidates:
        val = os.environ.get(key)
        if val is not None and val.strip():
            return val.strip()
    tail = f"_GIT_{suffix}"
    for key in sorted(os.environ):
        if key.endswith(tail) and len(key) > len(tail):
            val = os.environ.get(key)
            if val is not None and val.strip():
                return val.strip()
    return None


def _git_info_from_env(env_prefix: str | None = None) -> tuple[str | None, bool | None]:
    """Reads commit hash and dirty flag from git environment variables."""
    commit = _lookup_git_env("COMMIT", env_prefix=env_prefix)
    raw_dirty = _lookup_git_env("DIRTY", env_prefix=env_prefix)
    dirty: bool | None = None
    if raw_dirty is not None:
        lowered = raw_dirty.lower()
        if lowered in ("true", "1", "yes"):
            dirty = True
        elif lowered in ("false", "0", "no"):
            dirty = False
    return commit, dirty


def git_info(
    repo_root: Path | str | None = None,
    *,
    env_prefix: str | None = None,
) -> tuple[str | None, bool | None]:
    """Returns (commit_hash, is_dirty) from git, or fall back to env overrides."""
    cwd = str(Path(repo_root).resolve()) if repo_root is not None else None
    commit: str | None = None
    dirty: bool | None = None
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit = rev.stdout.strip() or None if rev.returncode == 0 else None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None

    if commit is None or dirty is None:
        env_commit, env_dirty = _git_info_from_env(env_prefix=env_prefix)
        if commit is None:
            commit = env_commit
        if dirty is None:
            dirty = env_dirty
    return commit, dirty


def total_ram_gb() -> float | None:
    """Returns total host RAM in gigabytes using standard library interfaces."""
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024**3), 2)
    except (OSError, ValueError, AttributeError):
        pass

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / (1024**2), 2)
        except (OSError, ValueError, IndexError):
            pass

    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                return round(int(proc.stdout.strip()) / (1024**3), 2)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    return None


def _torch_hardware_tags(device: str | None = None) -> dict[str, str]:
    """Collects PyTorch, GPU, CUDA, and cuDNN tags without mutating RNG state."""
    tags: dict[str, str] = {}
    try:
        import torch

        tags["env.torch"] = str(torch.__version__)
        cuda_ver = getattr(torch.version, "cuda", None)
        tags["env.cuda"] = str(cuda_ver) if cuda_ver else "none"

        has_cuda = bool(torch.cuda.is_available())
        has_mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        resolved_device = device or ("cuda" if has_cuda else "mps" if has_mps else "cpu")
        tags["env.device"] = str(resolved_device)

        if has_cuda:
            try:
                tags["env.gpu"] = str(torch.cuda.get_device_name(0))
            except Exception:
                tags["env.gpu"] = "cuda_unknown"
            try:
                cudnn_ver = torch.backends.cudnn.version()
                tags["env.cudnn"] = str(cudnn_ver) if cudnn_ver is not None else "none"
            except Exception:
                tags["env.cudnn"] = "none"
        elif has_mps and str(resolved_device).startswith("mps"):
            tags["env.gpu"] = "Apple MPS"
            tags["env.cudnn"] = "none"
        else:
            tags["env.gpu"] = "none"
            tags["env.cudnn"] = "none"
    except Exception:
        tags["env.torch"] = "unavailable"
        tags["env.device"] = str(device or "unknown")
        tags["env.gpu"] = "none"
        tags["env.cuda"] = "none"
        tags["env.cudnn"] = "none"
    return tags


def collect_environment_tags(
    *,
    repo_root: Path | str | None = None,
    data_manifest: Path | str | None = None,
    lock_file: Path | str | None = None,
    config: dict[str, Any] | None = None,
    seed: int | None = None,
    device: str | None = None,
) -> dict[str, str]:
    """Collects reproducible environment, hardware, git, and hash tags safely.

    Never raises. Catches failures per field and returns partial tags.
    """
    tags: dict[str, str] = {}
    root: Path | None = None
    try:
        root = Path(repo_root).resolve() if repo_root is not None else None
    except Exception:
        root = None

    try:
        tags["env.host"] = socket.gethostname()
    except Exception:
        tags["env.host"] = "unknown"

    try:
        tags["env.os"] = f"{platform.system()} {platform.release()} ({platform.machine()})"
    except Exception:
        pass

    try:
        tags["env.python"] = platform.python_version()
    except Exception:
        pass

    try:
        cpu_name = platform.processor() or platform.machine() or "unknown"
        tags["env.cpu"] = cpu_name
    except Exception:
        pass

    try:
        cpu_count = os.cpu_count()
        if cpu_count is not None:
            tags["env.cpu_count"] = str(cpu_count)
    except Exception:
        pass

    try:
        ram = total_ram_gb()
        tags["env.ram_gb"] = f"{ram:.2f}" if ram is not None else "unknown"
    except Exception:
        tags["env.ram_gb"] = "unknown"

    try:
        tags.update(_torch_hardware_tags(device=device))
    except Exception:
        pass

    try:
        commit, dirty = git_info(root)
        if commit is not None:
            tags["git.commit"] = commit
        if dirty is not None:
            tags["git.dirty"] = "true" if dirty else "false"
    except Exception:
        pass

    try:
        resolved_lock = Path(lock_file) if lock_file is not None else (root / "uv.lock" if root else None)
        lock_hash = sha256_file(resolved_lock)
        if lock_hash is not None:
            tags["hash.uv_lock"] = lock_hash
    except Exception:
        pass

    try:
        manifest_hash = sha256_file(data_manifest)
        if manifest_hash is not None:
            tags["hash.data_manifest"] = manifest_hash
    except Exception:
        pass

    if config is not None:
        try:
            tags["hash.config"] = sha256_dict(config)
        except Exception:
            pass

    if seed is not None:
        try:
            tags["run.seed"] = str(int(seed))
        except Exception:
            pass

    return tags
