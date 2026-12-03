"""Generic Optuna hyperparameter tuning runner with pruning and nested MLflow runs."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import tempfile
from typing import Any, Callable
import uuid

import yaml

from .logger import SafeTracker
from .store import resolve_local_root, sqlite_uri_for_path


class TrialReporter:
    """Report intermediate validation metrics to Optuna and trigger pruning."""

    def __init__(self, trial: Any) -> None:
        self.trial = trial
        self.reported_steps: list[tuple[int, float]] = []
        self.prune_checks: int = 0

    def report(self, value: float, step: int) -> None:
        """Report objective value at step and raise TrialPruned when pruned."""
        import optuna

        if value is None or not math.isfinite(float(value)):
            return
        fval = float(value)
        step_int = int(step)
        self.reported_steps.append((step_int, fval))
        self.trial.report(fval, step=step_int)
        self.prune_checks += 1
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"Pruned at step {step_int} with value {fval:.6f}")


def sample_from_space(trial: Any, search_space: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Sample hyperparameters from a YAML-defined search space dict."""
    sampled: dict[str, Any] = {}
    for name, spec in search_space.items():
        ptype = str(spec.get("type", "")).lower()
        if ptype == "float":
            low = float(spec["low"])
            high = float(spec["high"])
            use_log = bool(spec.get("log", False))
            step = spec.get("step")
            if step is not None and not use_log:
                sampled[name] = trial.suggest_float(name, low, high, step=float(step))
            else:
                sampled[name] = trial.suggest_float(name, low, high, log=use_log)
        elif ptype == "int":
            low = int(spec["low"])
            high = int(spec["high"])
            use_log = bool(spec.get("log", False))
            step = spec.get("step")
            if step is not None and not use_log:
                sampled[name] = trial.suggest_int(name, low, high, step=int(step))
            else:
                sampled[name] = trial.suggest_int(name, low, high, log=use_log)
        elif ptype == "categorical":
            choices = list(spec["choices"])
            sampled[name] = trial.suggest_categorical(name, choices)
        else:
            raise ValueError(f"Unsupported search space type for {name!r}: {ptype!r}")
    return sampled


def _set_nested(mapping: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cursor = mapping
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value


def apply_params_to_config(
    base_config: dict[str, Any],
    params: dict[str, Any],
    *,
    search_space: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply sampled parameters onto a deep copy of base_config."""
    merged = deepcopy(base_config)
    for name, value in params.items():
        target = name
        if search_space and name in search_space and search_space[name].get("target"):
            target = str(search_space[name]["target"])
        _set_nested(merged, target, value)
    return merged


def _build_pruner(pruner_cfg: dict[str, Any] | None) -> Any:
    import optuna

    cfg = pruner_cfg or {}
    kind = str(cfg.get("type", "median")).lower()
    if kind == "none":
        return optuna.pruners.NopPruner()
    if kind == "median":
        return optuna.pruners.MedianPruner(
            n_startup_trials=int(cfg.get("n_startup_trials", 5)),
            n_warmup_steps=int(cfg.get("n_warmup_steps", 5)),
            interval_steps=int(cfg.get("interval_steps", 1)),
        )
    raise ValueError(f"Unsupported pruner type: {kind!r}")


def _atomic_write_yaml(dest: Path, payload: dict[str, Any]) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(payload, sort_keys=False)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{dest.name}.tmp-",
        dir=dest.parent,
        delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
        handle.write(text)
    try:
        tmp_path.replace(dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def run_optuna_study(
    *,
    study_name: str,
    search_space: dict[str, dict[str, Any]],
    objective_fn: Callable[[int, dict[str, Any], TrialReporter, SafeTracker], dict[str, float | int | None]],
    objective_metric: str,
    direction: str = "maximize",
    n_trials: int = 10,
    storage_path: Path | str | None = None,
    pruner_config: dict[str, Any] | None = None,
    sampler_seed: int | None = 42,
    experiment_name: str = "tuning",
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
    env_file: Path | str | None = None,
    tag_prefix: str = "exp",
    base_config: dict[str, Any] | None = None,
    best_config_out: Path | str | None = None,
    extra_tags: dict[str, str] | None = None,
    track: bool = True,
    log_system_metrics: bool = True,
    system_metrics_interval: float = 5.0,
) -> dict[str, Any]:
    """Run or resume an Optuna study with pruning and nested MLflow runs.

    objective_fn(trial_number, sampled_params, reporter, child_tracker) returns a
    metric dict containing objective_metric. Only validation metrics should be used.
    """
    import optuna

    if direction not in ("maximize", "minimize"):
        raise ValueError(f"direction must be 'maximize' or 'minimize', got {direction!r}")
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    root = resolve_local_root(local_root)
    db_file = Path(storage_path).resolve() if storage_path is not None else root / "outputs" / "optuna" / "optuna.db"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    storage_uri = sqlite_uri_for_path(db_file)

    sampler = optuna.samplers.TPESampler(seed=sampler_seed)
    pruner = _build_pruner(pruner_config)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_uri,
        direction=direction,
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    parent_tags: dict[str, Any] = {
        f"{tag_prefix}.study_name": study_name,
        f"{tag_prefix}.objective_metric": objective_metric,
        f"{tag_prefix}.direction": direction,
        f"{tag_prefix}.optuna_storage": str(db_file),
        **(extra_tags or {}),
    }

    total_prune_checks = 0

    with SafeTracker(
        experiment_name,
        run_name=f"study-{study_name}",
        tracking_uri=tracking_uri,
        local_root=root,
        env_file=env_file,
        tags=parent_tags,
        tag_prefix=tag_prefix,
        enabled=track,
    ) as parent_tracker:
        parent_tracker.log_params(
            {
                "study_name": study_name,
                "objective_metric": objective_metric,
                "direction": direction,
                "n_trials_requested": n_trials,
                "sampler_seed": sampler_seed,
            }
        )

        def _optuna_objective(trial: Any) -> float:
            nonlocal total_prune_checks
            if "trial_uuid" not in trial.user_attrs:
                trial.set_user_attr("trial_uuid", uuid.uuid4().hex)
            params = sample_from_space(trial, search_space)
            reporter = TrialReporter(trial)
            child_tags = {
                f"{tag_prefix}.study_name": study_name,
                f"{tag_prefix}.trial_number": str(trial.number),
                **(extra_tags or {}),
            }

            child_tracker = SafeTracker(
                experiment_name,
                run_name=f"{study_name}-trial-{trial.number:03d}",
                tracking_uri=tracking_uri,
                local_root=root,
                env_file=env_file,
                parent_run_id=parent_tracker.run_id,
                tags=child_tags,
                tag_prefix=tag_prefix,
                enabled=track,
                log_system_metrics=log_system_metrics,
                system_metrics_interval=system_metrics_interval,
            )
            child_tracker.start()
            child_status = "KILLED"
            try:
                child_tracker.log_params(params)
                metrics = objective_fn(trial.number, params, reporter, child_tracker)
                total_prune_checks += reporter.prune_checks
                if objective_metric not in metrics or metrics[objective_metric] is None:
                    raise ValueError(
                        f"Trial {trial.number} did not return objective metric {objective_metric!r}"
                    )
                obj_val = float(metrics[objective_metric])
                if not math.isfinite(obj_val):
                    raise ValueError(
                        f"Trial {trial.number} returned non-finite objective {objective_metric!r}: {obj_val}"
                    )
                child_tracker.log_metrics(metrics)
                child_tracker.set_tags({f"{tag_prefix}.trial_state": "COMPLETE"})
                child_status = "FINISHED"
                return obj_val
            except optuna.TrialPruned:
                total_prune_checks += reporter.prune_checks
                child_tracker.set_tags(
                    {
                        f"{tag_prefix}.trial_state": "PRUNED",
                        f"{tag_prefix}.pruned": "true",
                    }
                )
                child_status = "KILLED"
                raise
            except Exception as exc:
                total_prune_checks += reporter.prune_checks
                child_tracker.set_tags(
                    {
                        f"{tag_prefix}.trial_state": "FAIL",
                        f"{tag_prefix}.error": f"{type(exc).__name__}: {exc}"[:250],
                    }
                )
                child_status = "FAILED"
                raise
            finally:
                child_tracker.end(status=child_status)

        study.optimize(_optuna_objective, n_trials=int(n_trials))

        complete_trials = [
            t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
        ]
        pruned_trials = [
            t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED
        ]

        best_value: float | None = None
        best_params: dict[str, Any] = {}
        best_trial_number: int | None = None
        saved_best_path: str | None = None

        if complete_trials:
            best_trial = study.best_trial
            best_value = float(best_trial.value) if best_trial.value is not None else None
            best_params = dict(best_trial.params)
            best_trial_number = int(best_trial.number)

            parent_tracker.log_metrics(
                {
                    f"best/{objective_metric}": best_value,
                    "study/n_trials_total": len(study.trials),
                    "study/n_complete": len(complete_trials),
                    "study/n_pruned": len(pruned_trials),
                }
            )
            parent_tracker.set_tags(
                {
                    f"{tag_prefix}.best_trial_number": str(best_trial_number),
                }
            )

            if best_config_out is not None:
                merged_best = apply_params_to_config(
                    base_config or {},
                    best_params,
                    search_space=search_space,
                )
                merged_best["tuning"] = {
                    "study_name": study_name,
                    "objective_metric": objective_metric,
                    "direction": direction,
                    "best_value": best_value,
                    "best_trial_number": best_trial_number,
                    "best_params": best_params,
                }
                dest = _atomic_write_yaml(Path(best_config_out), merged_best)
                saved_best_path = str(dest)
                parent_tracker.log_artifact(dest)

        result = {
            "study_name": study_name,
            "storage_uri": storage_uri,
            "storage_path": str(db_file),
            "objective_metric": objective_metric,
            "direction": direction,
            "n_trials_total": len(study.trials),
            "n_complete": len(complete_trials),
            "n_pruned": len(pruned_trials),
            "prune_checks": total_prune_checks,
            "best_trial_number": best_trial_number,
            "best_value": best_value,
            "best_params": best_params,
            "best_config_path": saved_best_path,
            "parent_run_id": parent_tracker.run_id,
        }
        parent_tracker.log_dict(result, "study_summary.json")

    return result
