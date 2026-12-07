"""Tests train_unet tracking invariance, failure safety, seeds, registry, and tune_unet."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import warnings

from mlflow.tracking import MlflowClient
import pytest
import torch

from cmr.seg.infer import UNetPredictor
from cmr.seg.train import train_unet, train_unet_seeds
from cmr.seg.tune import tune_unet
from cmr.tracking import resolve_model_uri, resolve_tracking_uri
from cmr.utils.device import get_device_config


def _make_synthetic_dataset(root: Path, *, n_train: int = 4, n_val: int = 2, with_corrupt_test: bool = False) -> Path:
    """Creates tiny 32x32 synthetic .pt slices and preprocess_split.json."""
    gen = torch.Generator().manual_seed(123)
    for split, count in (("train", n_train), ("val", n_val)):
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            img = torch.randn((1, 32, 32), generator=gen, dtype=torch.float32)
            lbl = torch.zeros((32, 32), dtype=torch.long)
            lbl[6:14, 6:14] = 1
            lbl[14:24, 14:24] = 2
            lbl[17:21, 17:21] = 3
            torch.save(
                {"image": img, "label": lbl, "meta": {"patient": f"p{i}", "frame": f"p{i}_f01", "slice": 0}},
                folder / f"p{i:03d}_slice00.pt",
            )
    if with_corrupt_test:
        test_dir = root / "test"
        test_dir.mkdir(parents=True, exist_ok=True)
        (test_dir / "corrupt_slice00.pt").write_bytes(b"not-a-valid-torch-file")
    (root / "preprocess_split.json").write_text(
        json.dumps({"patients": {"train": ["p0"], "val": ["p1"], "test": []}}) + "\n",
        encoding="utf-8",
    )
    return root


def _tiny_config(epochs: int = 2) -> dict:
    return {
        "seed": 42,
        "model": {
            "architecture": "unet",
            "in_channels": 1,
            "num_classes": 4,
            "init_features": 4,
            "target_size": [32, 32],
            "pixel_mm": 1.25,
        },
        "train": {
            "epochs": epochs,
            "batch_size": 2,
            "lr": 1e-3,
            "warmup_epochs": 0,
            "weight_decay": 1e-4,
            "eta_min": 1e-6,
            "ce_weight": 1.0,
            "dice_weight": 1.0,
            "use_augment": True,
            "augment_prob": 0.5,
            "rotate_angle": 10.0,
            "scale_range": [0.95, 1.05],
        },
    }


def _read_history_rows(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            {k: (float(v) if v not in ("", None) else float("nan")) for k, v in row.items()}
            for row in csv.DictReader(handle)
        ]


def test_train_numerical_invariance_with_and_without_tracking(tmp_path: Path) -> None:
    """Checks that tracking does not change any training numbers or checkpoint weights for the same seed."""
    data_dir = _make_synthetic_dataset(tmp_path / "data")
    cfg = _tiny_config(epochs=2)
    cpu_cfg = get_device_config("cpu")

    run_no_track = train_unet(
        cfg,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs_off",
        run_name="notrack",
        device_cfg=cpu_cfg,
        track=False,
    )
    run_tracked = train_unet(
        cfg,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs_on",
        run_name="tracked",
        device_cfg=cpu_cfg,
        track=True,
        local_root=tmp_path / "store",
    )

    hist_a = _read_history_rows(run_no_track / "history.csv")
    hist_b = _read_history_rows(run_tracked / "history.csv")
    assert len(hist_a) == len(hist_b) == 2

    timing_keys = {
        "epoch_seconds",
        "data_wait_seconds",
        "compute_seconds",
        "slices_per_second",
        "peak_memory_mb",
    }
    for row_a, row_b in zip(hist_a, hist_b):
        assert timing_keys.issubset(row_b.keys())
        assert row_b["epoch_seconds"] >= 0.0
        assert row_b["data_wait_seconds"] >= 0.0
        assert row_b["compute_seconds"] >= 0.0
        assert row_b["slices_per_second"] > 0.0
        for key in row_a:
            if key in timing_keys:
                continue
            assert row_a[key] == pytest.approx(row_b[key], abs=1e-7)

    # Checks the performance tags on the tracked MLflow run.
    m_tracked = json.loads((run_tracked / "metrics.json").read_text(encoding="utf-8"))
    target = resolve_tracking_uri(local_root=tmp_path / "store")
    client = MlflowClient(tracking_uri=target.uri)
    ml_run = client.get_run(m_tracked["mlflow_run_id"])
    for tag_key in (
        "perf.num_workers",
        "perf.pin_memory",
        "perf.batch_size",
        "perf.amp_dtype",
        "perf.compile",
        "perf.first_epoch_seconds",
        "cmr.system_metrics",
    ):
        assert tag_key in ml_run.data.tags

    ckpt_a = torch.load(run_no_track / "best.pt", map_location="cpu", weights_only=True)
    ckpt_b = torch.load(run_tracked / "best.pt", map_location="cpu", weights_only=True)
    assert ckpt_a["epoch"] == ckpt_b["epoch"]
    assert ckpt_a["best_dice"] == pytest.approx(ckpt_b["best_dice"], abs=1e-7)
    for k in ckpt_a["model_state_dict"]:
        assert torch.equal(ckpt_a["model_state_dict"][k], ckpt_b["model_state_dict"][k])


def test_train_survives_tracking_log_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that a failing MLflow call during training warns and does not stop training."""
    data_dir = _make_synthetic_dataset(tmp_path / "data")
    cfg = _tiny_config(epochs=1)
    cpu_cfg = get_device_config("cpu")

    def _fail_batch(self, *args, **kwargs):
        raise RuntimeError("simulated network outage")

    monkeypatch.setattr(MlflowClient, "log_batch", _fail_batch)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_dir = train_unet(
            cfg,
            data_dir=data_dir,
            runs_dir=tmp_path / "runs",
            run_name="resilient",
            device_cfg=cpu_cfg,
            track=True,
            local_root=tmp_path / "store",
        )

    assert (run_dir / "best.pt").is_file()
    assert (run_dir / "metrics.json").is_file()
    assert len(caught) >= 1


def test_train_offline_fallback_and_model_registry_resolution(tmp_path: Path) -> None:
    """Checks that offline train logs cmr.offline=true and --register makes models:/cmr-unet2d@champion work."""
    data_dir = _make_synthetic_dataset(tmp_path / "data")
    cfg = _tiny_config(epochs=1)
    cpu_cfg = get_device_config("cpu")
    store_root = tmp_path / "store"

    run_dir = train_unet(
        cfg,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs",
        run_name="reg-run",
        device_cfg=cpu_cfg,
        track=True,
        tracking_uri="http://127.0.0.1:1",
        local_root=store_root,
        register=True,
        register_alias="champion",
    )

    metrics_data = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    run_id = metrics_data["mlflow_run_id"]
    assert run_id is not None

    target = resolve_tracking_uri(env_uri="http://127.0.0.1:1", local_root=store_root, timeout_s=0.2)
    client = MlflowClient(tracking_uri=target.uri)
    run = client.get_run(run_id)
    assert run.data.tags.get("cmr.offline") == "true"

    resolved_ckpt, meta = resolve_model_uri(
        "models:/cmr-unet2d@champion",
        tracking_uri="http://127.0.0.1:1",
        local_root=store_root,
        timeout_s=0.2,
        filename_suffixes=(".pt",),
    )
    assert meta["source_run_id"] == run_id
    predictor = UNetPredictor(checkpoint=resolved_ckpt, device_cfg=cpu_cfg, batch_size=2)
    assert predictor.model is not None


def test_train_unet_seeds_creates_group_summary(tmp_path: Path) -> None:
    """Checks that repeated seeds run under one group tag and export mean ± SD summary."""
    data_dir = _make_synthetic_dataset(tmp_path / "data")
    cfg = _tiny_config(epochs=1)
    cpu_cfg = get_device_config("cpu")

    payload = train_unet_seeds(
        cfg,
        seeds=[42, 43],
        data_dir=data_dir,
        runs_dir=tmp_path / "runs",
        group_name="ablation-a",
        device_cfg=cpu_cfg,
        track=True,
        local_root=tmp_path / "store",
    )
    assert payload["group_name"] == "ablation-a"
    assert len(payload["runs"]) == 2
    assert payload["summary"]["best_val_dice"]["n"] == 2
    assert payload["summary"]["best_val_dice"]["sd"] is not None
    assert Path(payload["summary_path"]).is_file()


def test_tune_unet_two_trials_one_epoch_never_uses_test_split(tmp_path: Path) -> None:
    """Checks that tune_unet runs 2 trials x 1 epoch on synthetic data, logs nested runs, and skips test split."""
    data_dir = _make_synthetic_dataset(tmp_path / "data", with_corrupt_test=True)
    cfg = _tiny_config(epochs=1)
    cpu_cfg = get_device_config("cpu")
    store_root = tmp_path / "store"
    best_out = tmp_path / "configs" / "tuned" / "syn_study.yaml"

    tune_cfg = {
        "study": {
            "experiment_name": "cmr-tune-test",
            "storage": "outputs/optuna/optuna.db",
            "pruner": {"type": "median", "n_startup_trials": 5, "n_warmup_steps": 5},
            "sampler_seed": 42,
        },
        "objective": {"metric": "val/global_dice", "direction": "maximize"},
        "search_space": {
            "lr": {"target": "train.lr", "type": "float", "low": 1e-4, "high": 3e-3, "log": True},
            "batch_size": {"target": "train.batch_size", "type": "categorical", "choices": [2]},
        },
    }

    res = tune_unet(
        "syn_study",
        base_config=cfg,
        tune_config=tune_cfg,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs",
        n_trials=2,
        epochs=1,
        storage_path=tmp_path / "optuna.db",
        best_config_out=best_out,
        device_cfg=cpu_cfg,
        track=True,
        local_root=store_root,
    )

    assert res["n_trials_total"] == 2
    assert res["n_complete"] == 2
    assert res["prune_checks"] == 2
    assert best_out.is_file()
    assert res["parent_run_id"] is not None

    # Confirm nested MLflow runs exist under the study parent run.
    target = resolve_tracking_uri(local_root=store_root)
    client = MlflowClient(tracking_uri=target.uri)
    exp = client.get_experiment_by_name("cmr-tune-test")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == res["parent_run_id"]]
    assert len(children) == 2


def test_train_skips_env_tags_when_untracked_and_ends_tracker_on_early_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that when track=False, env tags are skipped; when setup fails after start(), tracker.end() still runs."""
    import cmr.seg.train as train_mod
    from cmr.tracking import SafeTracker

    data_dir = _make_synthetic_dataset(tmp_path / "data")
    cfg = _tiny_config(epochs=1)
    cpu_cfg = get_device_config("cpu")

    def _forbid_env(*args, **kwargs):
        raise AssertionError("collect_environment_tags must not be called when track=False")

    with monkeypatch.context() as mp:
        mp.setattr(train_mod, "collect_environment_tags", _forbid_env)
        rdir = train_unet(
            cfg,
            data_dir=data_dir,
            runs_dir=tmp_path / "runs_notrack",
            run_name="skip-env",
            device_cfg=cpu_cfg,
            track=False,
        )
        assert (rdir / "best.pt").is_file()

    # Fails during dataset loading right after active_tracker.start().
    ended_statuses: list[str] = []
    orig_end = SafeTracker.end

    def _spy_end(self, status: str = "FINISHED") -> None:
        ended_statuses.append(status)
        orig_end(self, status=status)

    def _fail_dataset(*args, **kwargs):
        raise RuntimeError("injected dataset load error")

    monkeypatch.setattr(SafeTracker, "end", _spy_end)
    monkeypatch.setattr(train_mod, "ACDCDataset", _fail_dataset)

    with pytest.raises(RuntimeError, match="injected dataset load error"):
        train_unet(
            cfg,
            data_dir=data_dir,
            runs_dir=tmp_path / "runs_fail",
            run_name="early-fail",
            device_cfg=cpu_cfg,
            track=True,
            local_root=tmp_path / "store",
        )
    assert ended_statuses == ["FAILED"]
