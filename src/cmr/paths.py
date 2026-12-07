"""Project path resolution from .env using pathlib.Path only."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_safe_name(value: str, label: str = "name") -> str:
    """Validates that value is a safe single-segment identifier matching ^[A-Za-z0-9_-]+$."""
    if not isinstance(value, str) or not SAFE_NAME_RE.fullmatch(value):
        raise ValueError(
            f"Invalid {label}: {value!r}. Only letters, digits, '_' and '-' are allowed."
        )
    return value

DEFAULT_REL_PATHS = {
    "DATA_DIR": "./data",
    "ACDC_DIR": "./data/ACDC",
    "PREPROCESSED_DIR": "./data/ACDC_preprocessed_2D_v2",
    "OUTPUT_DIR": "./outputs",
    "CHECKPOINT_DIR": "./checkpoints",
}


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved project directories as pathlib.Path instances."""

    root: Path
    data_dir: Path
    acdc_dir: Path
    preprocessed_dir: Path
    output_dir: Path
    checkpoint_dir: Path
    config_dir: Path


def tracking_root() -> Path:
    """Returns TRACKING_LOCAL_ROOT if set in the environment, else PROJECT_ROOT."""
    env_root = os.environ.get("TRACKING_LOCAL_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    return PROJECT_ROOT


def resolve_path(value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    """Resolves a path value against base if it is relative."""
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (base / candidate).resolve()


def get_paths(
    root: Path | None = None,
    env_file: Path | None = None,
    *,
    use_environ: bool = True,
) -> ProjectPaths:
    """Loads .env from the project root and returns resolved pathlib.Path values."""
    base = Path(root).resolve() if root is not None else PROJECT_ROOT
    env_path = Path(env_file) if env_file is not None else base / ".env"

    values: dict[str, str] = dict(DEFAULT_REL_PATHS)
    if env_path.is_file():
        for key, val in dotenv_values(env_path).items():
            if key in DEFAULT_REL_PATHS and val:
                values[key] = val
    if use_environ:
        for key in DEFAULT_REL_PATHS:
            env_val = os.environ.get(key)
            if env_val:
                values[key] = env_val

    return ProjectPaths(
        root=base,
        data_dir=resolve_path(values["DATA_DIR"], base),
        acdc_dir=resolve_path(values["ACDC_DIR"], base),
        preprocessed_dir=resolve_path(values["PREPROCESSED_DIR"], base),
        output_dir=resolve_path(values["OUTPUT_DIR"], base),
        checkpoint_dir=resolve_path(values["CHECKPOINT_DIR"], base),
        config_dir=(base / "configs").resolve(),
    )
