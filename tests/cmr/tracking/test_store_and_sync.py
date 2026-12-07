"""Tests offline fallback, safe logging, idempotent sync, env tags, and model URIs."""
from __future__ import annotations

from pathlib import Path
import subprocess
import warnings

import mlflow
from mlflow.tracking import MlflowClient
import optuna
import pytest

from cmr.paths import PROJECT_ROOT as CMR_PROJECT_ROOT, tracking_root
from cmr.tracking import (
    SafeTracker,
    build_offline_ui_command,
    collect_environment_tags,
    compute_file_hashes,
    configure_system_metrics,
    import_runs_from_store,
    merge_optuna_db,
    resolve_local_root,
    resolve_model_uri,
    resolve_tracking_uri,
    sha256_file,
    sqlite_uri_for_path,
    sync_offline_runs,
    tracking_status,
    verify_checkpoint_manifest,
    verify_file_hashes,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def test_offline_fallback_tags_run_when_server_unreachable(tmp_path: Path) -> None:
    """Checks that unreachable HTTP tracking URI falls back to local SQLite and tags cmr.offline=true."""
    target = resolve_tracking_uri(
        env_uri="http://127.0.0.1:1",
        local_root=tmp_path,
        timeout_s=0.25,
    )
    assert target.is_offline is True
    assert target.local_db_path.parent.is_dir()

    with SafeTracker(
        "offline-exp",
        run_name="run-offline",
        tracking_uri="http://127.0.0.1:1",
        local_root=tmp_path,
        tag_prefix="cmr",
        timeout_s=0.25,
    ) as tracker:
        assert tracker.is_offline is True
        tracker.log_params({"lr": 1e-3})
        tracker.log_metrics({"loss": 0.5, "missing": None, "nan_val": float("nan")}, step=1)
        run_id = tracker.run_id

    assert run_id is not None
    client = MlflowClient(tracking_uri=target.uri)
    run = client.get_run(run_id)
    assert run.data.tags.get("cmr.offline") == "true"
    assert run.data.params.get("lr") == "0.001"
    assert run.data.metrics["loss"] == pytest.approx(0.5)
    assert "missing" not in run.data.metrics
    assert "nan_val" not in run.data.metrics

    status = tracking_status(
        local_root=tmp_path,
        env_uri="http://127.0.0.1:1",
        tag_prefix="cmr",
        timeout_s=0.25,
    )
    assert status["is_offline"] is True
    assert status["offline_runs"] == 1
    assert status["unsynced_runs"] == 1


def test_log_failure_warns_and_never_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that mid-run MLflow errors emit a warning and allow execution to finish."""
    sample_file = tmp_path / "note.txt"
    sample_file.write_text("hello", encoding="utf-8")

    with SafeTracker("safe-exp", local_root=tmp_path, tag_prefix="cmr") as tracker:
        assert tracker.active

        def _boom(*args, **kwargs):
            raise RuntimeError("simulated tracking server failure")

        monkeypatch.setattr(tracker._client, "log_batch", _boom)
        monkeypatch.setattr(tracker._client, "log_artifact", _boom)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tracker.log_params({"a": 1})
            tracker.log_metrics({"m": 0.9}, step=1)
            tracker.set_tags({"k": "v"})
            tracker.log_artifact(sample_file)

        assert len(caught) == 4


def test_sync_offline_runs_copies_once_with_history_nested_and_artifacts(tmp_path: Path) -> None:
    """Checks that sync_offline_runs copies params, tags, metric history, nested links, and artifacts once."""
    local_root = tmp_path / "local"
    remote_db = tmp_path / "remote" / "mlflow.db"
    remote_db.parent.mkdir(parents=True, exist_ok=True)
    remote_uri = sqlite_uri_for_path(remote_db)

    artifact_file = tmp_path / "history.txt"
    artifact_file.write_text("epoch,loss\n1,0.5\n", encoding="utf-8")

    with SafeTracker(
        "sync-exp",
        run_name="parent-run",
        local_root=local_root,
        tag_prefix="cmr",
    ) as parent:
        parent.log_params({"mode": "parent"})
        parent.log_metrics({"val/score": 0.70}, step=1)
        parent.log_metrics({"val/score": 0.85}, step=2)
        parent.log_artifact(artifact_file)
        parent_id = parent.run_id

        with SafeTracker(
            "sync-exp",
            run_name="child-run",
            local_root=local_root,
            parent_run_id=parent_id,
            tag_prefix="cmr",
        ) as child:
            child.log_params({"trial": 0})
            child.log_metrics({"val/score": 0.80}, step=1)
            child_id = child.run_id

    first = sync_offline_runs(
        local_root=local_root,
        remote_uri=remote_uri,
        tag_prefix="cmr",
    )
    assert first.found_unsynced == 2
    assert first.copied == 2
    assert parent_id in first.id_map
    assert child_id in first.id_map

    # Verifies remote store has full metric history, artifact, and remapped parent link.
    remote_client = MlflowClient(tracking_uri=remote_uri)
    remote_parent = remote_client.get_run(first.id_map[parent_id])
    remote_child = remote_client.get_run(first.id_map[child_id])
    assert remote_parent.data.params["mode"] == "parent"
    history = remote_client.get_metric_history(remote_parent.info.run_id, "val/score")
    assert [p.step for p in sorted(history, key=lambda x: x.step)] == [1, 2]
    assert remote_child.data.tags.get("mlflow.parentRunId") == remote_parent.info.run_id
    downloaded = Path(
        remote_client.download_artifacts(remote_parent.info.run_id, "history.txt", dst_path=str(tmp_path / "dl"))
    )
    assert downloaded.read_text(encoding="utf-8") == "epoch,loss\n1,0.5\n"

    # Checks that the second sync copies nothing new.
    second = sync_offline_runs(
        local_root=local_root,
        remote_uri=remote_uri,
        tag_prefix="cmr",
    )
    assert second.found_unsynced == 0
    assert second.copied == 0
    assert second.skipped_already_synced == 2


def test_environment_tags_and_offline_ui_command(tmp_path: Path) -> None:
    """Checks that collect_environment_tags gathers hardware/version/hash fields and UI command targets local DB."""
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"split": 1}\n', encoding="utf-8")
    lock = tmp_path / "uv.lock"
    lock.write_text("version = 1\n", encoding="utf-8")

    tags = collect_environment_tags(
        data_manifest=manifest,
        lock_file=lock,
        config={"seed": 42, "lr": 1e-3},
        seed=42,
        device="cpu",
    )
    for key in (
        "env.host",
        "env.os",
        "env.python",
        "env.cpu",
        "env.ram_gb",
        "env.torch",
        "env.device",
        "env.gpu",
        "env.cuda",
        "env.cudnn",
        "hash.config",
        "hash.uv_lock",
        "hash.data_manifest",
        "run.seed",
    ):
        assert key in tags and tags[key]

    cmd = build_offline_ui_command(tmp_path, host="127.0.0.1", port=5055)
    assert "mlflow" in cmd and "ui" in cmd
    assert "--port" in cmd and "5055" in cmd


def test_register_and_resolve_models_uri(tmp_path: Path) -> None:
    """Checks that Model Registry registration and models:/<name>@champion resolution work on local SQLite."""
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"synthetic-checkpoint-bytes")

    with SafeTracker("reg-exp", local_root=tmp_path, tag_prefix="cmr") as tracker:
        ver = tracker.register_artifact_model("demo-model", weights, alias="champion")
        run_id = tracker.run_id
    assert ver is not None

    resolved_path, meta = resolve_model_uri(
        "models:/demo-model@champion",
        local_root=tmp_path,
        filename_suffixes=(".pt",),
    )
    assert resolved_path.is_file()
    assert resolved_path.read_bytes() == b"synthetic-checkpoint-bytes"
    assert meta["source_run_id"] == run_id
    assert meta["model_alias"] == "champion"


def test_system_metrics_flag_enabled_without_gpu(tmp_path: Path) -> None:
    """Checks that the system-metrics logging flag is enabled safely even on CPU-only machines."""
    try:
        with SafeTracker(
            "sys-metrics-exp",
            run_name="cpu-run",
            local_root=tmp_path,
            tag_prefix="cmr",
            log_system_metrics=True,
            system_metrics_interval=5.0,
        ) as tracker:
            assert tracker.system_metrics_enabled is True
            run_id = tracker.run_id
            assert run_id is not None

        if hasattr(mlflow, "is_system_metrics_logging_enabled"):
            assert mlflow.is_system_metrics_logging_enabled() is True

        target = resolve_tracking_uri(local_root=tmp_path)
        client = MlflowClient(tracking_uri=target.uri)
        run = client.get_run(run_id)
        assert run.data.tags.get("cmr.system_metrics") == "true"
        assert run.data.tags.get("cmr.system_metrics_interval_s") == "5.0"
    finally:
        configure_system_metrics(False)


def test_sync_from_imports_temp_store_once_and_tags_source(tmp_path: Path) -> None:
    """Checks that import_runs_from_store (--from) copies a PC store once and skips repeats."""
    pc_root = tmp_path / "pc_staging"
    mac_root = tmp_path / "mac_perm"

    note = tmp_path / "metrics.json"
    note.write_text('{"best_val_dice": 0.91}\n', encoding="utf-8")

    with SafeTracker("pc-exp", run_name="pc-parent", local_root=pc_root, tag_prefix="cmr") as parent:
        parent.log_params({"lr": 0.001})
        parent.log_metrics({"val/global_dice": 0.80}, step=1)
        parent.log_metrics({"val/global_dice": 0.91}, step=2)
        parent.log_artifact(note)
        parent_id = parent.run_id

        with SafeTracker(
            "pc-exp",
            run_name="pc-child",
            local_root=pc_root,
            parent_run_id=parent_id,
            tag_prefix="cmr",
        ) as child:
            child.log_metrics({"val/global_dice": 0.88}, step=1)
            child_id = child.run_id

    pc_mlflow_dir = pc_root / "outputs" / "mlflow"
    first = import_runs_from_store(
        pc_mlflow_dir,
        dest_root=mac_root,
        source_label="pc",
        tag_prefix="cmr",
    )
    assert first.found_unsynced == 2
    assert first.copied == 2
    assert parent_id in first.id_map
    assert child_id in first.id_map

    mac_target = resolve_tracking_uri(local_root=mac_root)
    mac_client = MlflowClient(tracking_uri=mac_target.uri)
    imported_parent = mac_client.get_run(first.id_map[parent_id])
    imported_child = mac_client.get_run(first.id_map[child_id])
    assert imported_parent.data.tags.get("cmr.synced_from") == "pc"
    assert imported_child.data.tags.get("mlflow.parentRunId") == imported_parent.info.run_id
    hist = mac_client.get_metric_history(imported_parent.info.run_id, "val/global_dice")
    assert [p.step for p in sorted(hist, key=lambda p: p.step)] == [1, 2]
    dl = Path(
        mac_client.download_artifacts(imported_parent.info.run_id, "metrics.json", dst_path=str(tmp_path / "dl"))
    )
    assert "0.91" in dl.read_text(encoding="utf-8")

    # Checks that a second import of the same unmodified staging store imports nothing.
    second = import_runs_from_store(
        pc_mlflow_dir,
        dest_root=mac_root,
        source_label="pc",
        tag_prefix="cmr",
    )
    assert second.found_unsynced == 0
    assert second.copied == 0
    assert second.skipped_already_synced == 2


def test_pull_results_dry_run_prints_staging_path() -> None:
    """Checks that pull_results.sh --dry-run prints outputs/_incoming/pc/ without SSH."""
    script = PROJECT_ROOT / "scripts" / "pull_results.sh"
    proc = subprocess.run(
        ["bash", str(script), "--dry-run", "demo_run"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "outputs/_incoming/pc" in proc.stdout
    assert "cmr tracking sync --from" in proc.stdout
    assert "cmr tracking merge-optuna --from" in proc.stdout
    assert proc.stdout.index("verify staging SHA-256") < proc.stdout.index("copy verified run")

    # Checks that the script rejects --cleanup-remote without a specific run_name.
    bad = subprocess.run(
        ["bash", str(script), "--dry-run", "--cleanup-remote"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert bad.returncode != 0


def test_checkpoint_hash_check_functions(tmp_path: Path) -> None:
    """Checks that SHA-256 hash verification passes on intact files and catches corruption/missing."""
    run_dir = tmp_path / "run_a"
    run_dir.mkdir(parents=True)
    ckpt = run_dir / "best.pt"
    ckpt.write_bytes(b"checkpoint-payload-v1")

    hashes = compute_file_hashes([ckpt], base_dir=run_dir)
    assert "best.pt" in hashes and len(hashes["best.pt"]) == 64

    ok, errors = verify_file_hashes(hashes, run_dir)
    assert ok is True and errors == []

    manifest = tmp_path / "checkpoints.sha256"
    manifest.write_text(f"{hashes['best.pt']}  ./best.pt\n", encoding="utf-8")
    ok_m, err_m = verify_checkpoint_manifest(manifest, run_dir)
    assert ok_m is True and err_m == []

    # Corrupts the file and checks that the hash check catches it.
    ckpt.write_bytes(b"corrupted-bytes")
    ok_bad, err_bad = verify_checkpoint_manifest(manifest, run_dir)
    assert ok_bad is False
    assert any("Hash mismatch" in msg for msg in err_bad)

    # Checks that a missing file also fails cleanly.
    ok_miss, err_miss = verify_file_hashes({"missing.pt": hashes["best.pt"]}, run_dir)
    assert ok_miss is False
    assert any("Missing file" in msg for msg in err_miss)


def test_system_metrics_are_written_to_the_resolved_store(tmp_path: Path) -> None:
    """Checks that system metrics go to the store of the run, not to the MLflow default."""
    import time

    from mlflow.tracking import MlflowClient

    from cmr.tracking import SafeTracker
    from cmr.tracking.store import local_store_paths

    tracker = SafeTracker(
        experiment_name="sysmon",
        run_name="probe",
        local_root=tmp_path,
        log_system_metrics=True,
        system_metrics_interval=0.2,
    ).start()
    time.sleep(1.5)
    run_id = tracker.run_id
    tracker.end()
    db_path, _ = local_store_paths(tmp_path)
    client = MlflowClient(f"sqlite:///{db_path}")
    metrics = client.get_run(run_id).data.metrics
    assert any(k.startswith("system/") for k in metrics)


def test_local_root_precedence_and_tracking_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that explicit local_root wins over TRACKING_LOCAL_ROOT; None falls back to env then cwd."""
    env_dir = tmp_path / "from_env"
    explicit_dir = tmp_path / "explicit"
    monkeypatch.setenv("TRACKING_LOCAL_ROOT", str(env_dir))

    assert resolve_local_root(explicit_dir) == explicit_dir.resolve()
    assert resolve_local_root(None) == env_dir.resolve()
    assert tracking_root() == env_dir.resolve()

    monkeypatch.delenv("TRACKING_LOCAL_ROOT", raising=False)
    assert resolve_local_root(None) == Path.cwd().resolve()
    assert tracking_root() == CMR_PROJECT_ROOT


def test_merge_optuna_db_copies_new_and_merges_existing_idempotently(tmp_path: Path) -> None:
    """Checks that merge_optuna_db copies new studies and merges unseen trials into existing studies once."""
    pc_db = tmp_path / "pc_optuna.db"
    mac_db = tmp_path / "mac_optuna.db"
    pc_uri = sqlite_uri_for_path(pc_db)
    mac_uri = sqlite_uri_for_path(mac_db)

    # Creates a Mac study with 1 trial.
    mac_shared = optuna.create_study(study_name="shared_study", storage=mac_uri, direction="maximize")
    mac_shared.add_trial(
        optuna.trial.create_trial(
            params={"lr": 0.001},
            distributions={"lr": optuna.distributions.FloatDistribution(1e-4, 1e-2, log=True)},
            value=0.80,
            user_attrs={"trial_uuid": "mac-uuid-1"},
        )
    )

    # Creates a PC DB with a new study and a shared_study. The shared_study holds a new uuid trial, a trial without trial_uuid, and a pruned trial.
    pc_new = optuna.create_study(study_name="new_study", storage=pc_uri, direction="maximize")
    for idx, val in enumerate((0.82, 0.86)):
        pc_new.add_trial(
            optuna.trial.create_trial(
                params={"lr": 0.001 * (idx + 1)},
                distributions={"lr": optuna.distributions.FloatDistribution(1e-4, 1e-2, log=True)},
                value=val,
                user_attrs={"trial_uuid": f"pc-new-{idx}"},
            )
        )

    pc_shared = optuna.create_study(study_name="shared_study", storage=pc_uri, direction="maximize")
    pc_shared.add_trial(
        optuna.trial.create_trial(
            params={"lr": 0.002},
            distributions={"lr": optuna.distributions.FloatDistribution(1e-4, 1e-2, log=True)},
            value=0.89,
            user_attrs={"trial_uuid": "pc-uuid-2"},
        )
    )
    pc_shared.add_trial(
        optuna.trial.create_trial(
            params={"lr": 0.003},
            distributions={"lr": optuna.distributions.FloatDistribution(1e-4, 1e-2, log=True)},
            value=0.85,
        )  # trial without trial_uuid
    )
    pc_shared.add_trial(
        optuna.trial.create_trial(
            state=optuna.trial.TrialState.PRUNED,
            params={"lr": 0.005},
            distributions={"lr": optuna.distributions.FloatDistribution(1e-4, 1e-2, log=True)},
            intermediate_values={1: 0.40},
            user_attrs={"trial_uuid": "pc-uuid-pruned"},
        )
    )

    first = merge_optuna_db(pc_db, dest_db=mac_db)
    assert first.studies_created == 1
    assert first.studies_merged == 1
    assert first.trials_added == 5

    loaded_new = optuna.load_study(study_name="new_study", storage=mac_uri)
    loaded_shared = optuna.load_study(study_name="shared_study", storage=mac_uri)
    assert len(loaded_new.trials) == 2
    assert len(loaded_shared.trials) == 4

    # Checks that the second merge is a complete no-op.
    second = merge_optuna_db(pc_db, dest_db=mac_db)
    assert second.studies_created == 0
    assert second.trials_added == 0
    assert second.trials_skipped == 5
    assert len(optuna.load_study(study_name="shared_study", storage=mac_uri).trials) == 4


def test_sha256_file_returns_none_on_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that sha256_file returns None instead of raising when a file cannot be opened."""
    target = tmp_path / "unreadable.bin"
    target.write_bytes(b"data")

    orig_open = Path.open

    def _deny(self, *args, **kwargs):
        if self == target:
            raise PermissionError("denied")
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _deny)
    assert sha256_file(target) is None
