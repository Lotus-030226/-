"""Unit tests for cmr.paths and cmr.config."""
from __future__ import annotations

from pathlib import Path

from cmr.config import deep_merge, load_config
from cmr.paths import ProjectPaths, get_paths


def test_get_paths_resolves_relative_env_values(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATA_DIR=./custom_data\n"
        "ACDC_DIR=./custom_data/ACDC\n"
        "PREPROCESSED_DIR=./custom_data/v2\n"
        "OUTPUT_DIR=./custom_out\n"
        "CHECKPOINT_DIR=./custom_ckpt\n",
        encoding="utf-8",
    )
    paths = get_paths(root=tmp_path, env_file=env_file, use_environ=False)
    assert isinstance(paths, ProjectPaths)
    assert paths.data_dir == (tmp_path / "custom_data").resolve()
    assert paths.acdc_dir == (tmp_path / "custom_data/ACDC").resolve()
    assert paths.preprocessed_dir == (tmp_path / "custom_data/v2").resolve()
    assert paths.output_dir == (tmp_path / "custom_out").resolve()
    assert paths.checkpoint_dir == (tmp_path / "custom_ckpt").resolve()
    for field in (paths.root, paths.data_dir, paths.acdc_dir, paths.preprocessed_dir, paths.output_dir, paths.checkpoint_dir):
        assert isinstance(field, Path)


def test_load_default_config_and_deep_merge() -> None:
    cfg = load_config()
    assert cfg["seed"] == 42
    assert cfg["preprocess"]["target_spacing_xy_mm"] == 1.25
    assert cfg["preprocess"]["target_size"] == 256
    assert cfg["model"]["init_features"] == 32

    merged = deep_merge(cfg, {"train": {"epochs": 2}})
    assert merged["train"]["epochs"] == 2
    assert merged["train"]["batch_size"] == cfg["train"]["batch_size"]
    assert cfg["train"]["epochs"] == 60
