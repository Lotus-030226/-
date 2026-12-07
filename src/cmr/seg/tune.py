"""Project-layer Optuna tuning for 2D U-Net using the generic cmr.tracking.tune runner."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cmr.config import load_config
from cmr.paths import PROJECT_ROOT, tracking_root, validate_safe_name
from cmr.seg.train import train_unet
from cmr.tracking import (
    SafeTracker,
    TrialReporter,
    apply_params_to_config,
    collect_environment_tags,
    run_optuna_study,
)
from cmr.utils.device import DeviceConfig, get_device_config


def tune_unet(
    study_name: str,
    *,
    base_config: dict[str, Any],
    tune_config: dict[str, Any] | None = None,
    tune_config_path: Path | str | None = None,
    data_dir: Path | str,
    runs_dir: Path | str,
    n_trials: int = 10,
    epochs: int | None = None,
    limit: int | None = None,
    storage_path: Path | str | None = None,
    best_config_out: Path | str | None = None,
    seed: int | None = None,
    device_cfg: DeviceConfig | None = None,
    track: bool = True,
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
) -> dict[str, Any]:
    """Tunes 2D U-Net hyperparameters on validation Dice only (test split is never used)."""
    validate_safe_name(study_name, "study name")
    track_root = Path(local_root).resolve() if local_root is not None else tracking_root()

    tcfg = (
        tune_config
        if tune_config is not None
        else load_config(tune_config_path or (PROJECT_ROOT / "configs" / "tune.yaml"))
    )
    study_cfg = tcfg.get("study", {})
    obj_cfg = tcfg.get("objective", {})
    search_space = tcfg.get("search_space", {})
    if not search_space:
        raise ValueError("tune_config must define a non-empty search_space")

    objective_metric = str(obj_cfg.get("metric", "val/global_dice"))
    direction = str(obj_cfg.get("direction", "maximize"))
    experiment_name = str(study_cfg.get("experiment_name", "cmr-tune"))
    pruner_cfg = study_cfg.get("pruner", {"type": "median", "n_startup_trials": 5, "n_warmup_steps": 5})
    sampler_seed = int(seed if seed is not None else study_cfg.get("sampler_seed", base_config.get("seed", 42)))

    resolved_storage = (
        Path(storage_path)
        if storage_path is not None
        else track_root / str(study_cfg.get("storage", "outputs/optuna/optuna.db"))
    )
    resolved_best_out = (
        Path(best_config_out)
        if best_config_out is not None
        else track_root / "configs" / "tuned" / f"{study_name}.yaml"
    )

    cfg_device = device_cfg or get_device_config()
    runs_root = Path(runs_dir)
    runs_root.mkdir(parents=True, exist_ok=True)
    data_path = Path(data_dir)

    env_tags = (
        collect_environment_tags(
            repo_root=PROJECT_ROOT,
            data_manifest=data_path / "preprocess_split.json",
            config=base_config,
            seed=sampler_seed,
            device=str(cfg_device.device),
        )
        if track
        else {}
    )

    def _objective_fn(
        trial_number: int,
        sampled_params: dict[str, Any],
        reporter: TrialReporter,
        child_tracker: SafeTracker,
    ) -> dict[str, float | int | None]:
        trial_cfg = apply_params_to_config(
            base_config,
            sampled_params,
            search_space=search_space,
        )
        if epochs is not None:
            trial_cfg.setdefault("train", {})["epochs"] = int(epochs)
        if seed is not None:
            trial_cfg["seed"] = int(seed)

        def _on_epoch(ep: int, ep_metrics: dict[str, float]) -> None:
            if objective_metric in ep_metrics:
                reporter.report(ep_metrics[objective_metric], step=ep)

        run_dir = train_unet(
            trial_cfg,
            data_dir=data_path,
            runs_dir=runs_root,
            run_name=f"{study_name}-trial-{trial_number:03d}",
            device_cfg=cfg_device,
            limit=limit,
            track=track,
            tracker=child_tracker,
            evaluate_test=False,  # Test split is never used during tuning.
            epoch_callback=_on_epoch,
        )

        metrics_data = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        out: dict[str, float | int | None] = {
            "val/global_dice": metrics_data.get("best_val_dice"),
            "best/epoch": metrics_data.get("best_epoch"),
        }
        val_summary = metrics_data.get("val") or {}
        if isinstance(val_summary.get("dice"), dict):
            for cname, val in val_summary["dice"].items():
                out[f"val/global_dice_{cname}"] = val
        if "miou" in val_summary:
            out["val/miou"] = val_summary["miou"]
        return out

    return run_optuna_study(
        study_name=study_name,
        search_space=search_space,
        objective_fn=_objective_fn,
        objective_metric=objective_metric,
        direction=direction,
        n_trials=n_trials,
        storage_path=resolved_storage,
        pruner_config=pruner_cfg,
        sampler_seed=sampler_seed,
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
        local_root=track_root,
        tag_prefix="cmr",
        base_config=base_config,
        best_config_out=resolved_best_out,
        extra_tags={**env_tags, "cmr.command": "tune"},
        track=track,
    )
