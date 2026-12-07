"""Tests tracking and timing regressions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from mlflow.tracking import MlflowClient
import optuna
import pytest
import torch

from cmr.paths import PROJECT_ROOT
from cmr.seg.train import _sync_device, compute_split_hash, git_commit_hash, train_unet
from cmr.tracking.env import collect_environment_tags, git_info
from cmr.tracking.store import sqlite_uri_for_path
from cmr.tracking.sync import (
    check_run_dir_conflict,
    import_runs_from_store,
    merge_optuna_db,
)
from cmr.utils.device import DeviceConfig, get_device_config


def _make_mlflow_store(root: Path, name: str) -> tuple[Path, str, MlflowClient]:
    store_dir = root / name
    (store_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    uri = sqlite_uri_for_path(store_dir / "mlflow.db")
    return store_dir, uri, MlflowClient(tracking_uri=uri)


def _create_study_with_trials(db_path: Path, study_name: str, values: list[float]) -> None:
    storage = sqlite_uri_for_path(db_path)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
    )
    for idx, val in enumerate(values):
        trial = optuna.trial.create_trial(
            state=optuna.trial.TrialState.COMPLETE,
            value=val,
            params={"lr": 1e-3 * (idx + 1)},
            distributions={"lr": optuna.distributions.FloatDistribution(1e-5, 1.0)},
            user_attrs={"trial_uuid": f"uuid-{study_name}-{val:.4f}-{idx}"},
        )
        study.add_trial(trial)


def test_step1_import_state_partial_then_complete_and_reimport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks that partial runs stay re-importable and finished imports transition partial -> complete."""
    src_dir, _, src_client = _make_mlflow_store(tmp_path, "src_mlflow")
    _, dst_uri, dst_client = _make_mlflow_store(tmp_path, "dst_mlflow")

    src_exp = src_client.create_experiment("cmr-followups")
    src_run = src_client.create_run(experiment_id=src_exp, run_name="run-a")
    src_run_id = src_run.info.run_id
    src_client.log_param(src_run_id, "epochs", "5")
    src_client.log_metric(src_run_id, "val/dice", 0.85, step=1)
    src_client.set_terminated(src_run_id, status="FINISHED")

    # Seeds a leftover partial run in the destination to simulate an interrupted import.
    dst_exp = dst_client.create_experiment("cmr-followups")
    stale_partial = dst_client.create_run(
        experiment_id=dst_exp,
        run_name="run-a-stale",
        tags={
            "cmr.imported_run_id": src_run_id,
            "cmr.import_state": "partial",
        },
    )
    dst_client.set_terminated(stale_partial.info.run_id, status="FAILED")

    observed_create_states: list[str | None] = []
    orig_create_run = MlflowClient.create_run

    def spy_create_run(self: MlflowClient, *args, **kwargs):
        tags = kwargs.get("tags") or {}
        observed_create_states.append(tags.get("cmr.import_state"))
        return orig_create_run(self, *args, **kwargs)

    monkeypatch.setattr(MlflowClient, "create_run", spy_create_run)

    report = import_runs_from_store(src_dir, dest_uri=dst_uri, tag_prefix="cmr")
    assert report.found_unsynced == 1
    assert report.copied == 1
    assert report.skipped_already_synced == 0
    assert observed_create_states == ["partial"]

    dest_run_id = report.id_map[src_run_id]
    dest_run = dst_client.get_run(dest_run_id)
    assert dest_run.data.tags.get("cmr.import_state") == "complete"
    assert dest_run.data.tags.get("cmr.imported_run_id") == src_run_id
    assert dest_run.data.params.get("epochs") == "5"

    # Checks that the second sync sees the completed run and skips it.
    report_again = import_runs_from_store(src_dir, dest_uri=dst_uri, tag_prefix="cmr")
    assert report_again.copied == 0
    assert report_again.skipped_already_synced == 1


def test_step2_merge_optuna_db_backup_only_on_new_trials_and_keep_latest_5(tmp_path: Path) -> None:
    """Checks that the Mac DB backup runs only when new trials exist and keeps only the latest 5 backups."""
    src_db = tmp_path / "src" / "optuna.db"
    dst_db = tmp_path / "dst" / "optuna.db"
    src_db.parent.mkdir(parents=True)
    dst_db.parent.mkdir(parents=True)

    _create_study_with_trials(src_db, "unet_study", [0.70])
    first = merge_optuna_db(src_db, dest_db=dst_db)
    assert first.trials_added == 1
    assert first.backup_path is None  # Destination DB did not exist yet.

    # Checks that a re-merge with zero new trials creates no backup.
    noop = merge_optuna_db(src_db, dest_db=dst_db)
    assert noop.trials_added == 0
    assert noop.backup_path is None
    assert list(dst_db.parent.glob("optuna.db.bak-*")) == []

    # Adds 7 new trials across 7 merges. Backups stay capped at 5.
    created_backups: list[Path] = []
    for step in range(1, 8):
        storage = sqlite_uri_for_path(src_db)
        study = optuna.load_study(study_name="unet_study", storage=storage)
        study.add_trial(
            optuna.trial.create_trial(
                state=optuna.trial.TrialState.COMPLETE,
                value=0.70 + 0.01 * step,
                params={"lr": 1e-4 * step},
                distributions={"lr": optuna.distributions.FloatDistribution(1e-5, 1.0)},
                user_attrs={"trial_uuid": f"uuid-step-{step}"},
            )
        )
        rep = merge_optuna_db(src_db, dest_db=dst_db)
        assert rep.trials_added == 1
        assert rep.backup_path is not None
        created_path = Path(rep.backup_path)
        assert created_path.is_file()
        created_backups.append(created_path)
        current_backups = list(dst_db.parent.glob("optuna.db.bak-*"))
        assert len(current_backups) <= 5

    remaining = sorted(dst_db.parent.glob("optuna.db.bak-*"))
    assert len(remaining) == 5
    assert not created_backups[0].exists()
    assert not created_backups[1].exists()
    for kept in created_backups[-5:]:
        assert kept.is_file()

    # Checks that another no-op merge creates no new backup and keeps the 5 backups.
    noop_after = merge_optuna_db(src_db, dest_db=dst_db)
    assert noop_after.trials_added == 0
    assert noop_after.backup_path is None
    assert sorted(dst_db.parent.glob("optuna.db.bak-*")) == remaining


def test_step3_sync_skips_children_of_running_parent(tmp_path: Path) -> None:
    """Checks that child runs under a RUNNING parent are skipped until the parent terminates."""
    src_dir, _, src_client = _make_mlflow_store(tmp_path, "src_mlflow")
    _, dst_uri, dst_client = _make_mlflow_store(tmp_path, "dst_mlflow")

    exp_id = src_client.create_experiment("cmr-nested")
    parent = src_client.create_run(experiment_id=exp_id, run_name="study-parent")
    child = src_client.create_run(
        experiment_id=exp_id,
        run_name="trial-0",
        tags={"mlflow.parentRunId": parent.info.run_id},
    )
    src_client.set_terminated(child.info.run_id, status="FINISHED")

    grandchild = src_client.create_run(
        experiment_id=exp_id,
        run_name="trial-0-sub",
        tags={"mlflow.parentRunId": child.info.run_id},
    )
    src_client.set_terminated(grandchild.info.run_id, status="FINISHED")

    standalone = src_client.create_run(experiment_id=exp_id, run_name="standalone")
    src_client.set_terminated(standalone.info.run_id, status="FINISHED")

    first = import_runs_from_store(src_dir, dest_uri=dst_uri, tag_prefix="cmr")
    assert first.copied == 1
    assert first.skipped_running == 3
    assert set(first.id_map.keys()) == {standalone.info.run_id}

    # Terminates parent, then sync again: parent and children import with intact links.
    src_client.set_terminated(parent.info.run_id, status="FINISHED")
    second = import_runs_from_store(src_dir, dest_uri=dst_uri, tag_prefix="cmr")
    assert second.copied == 3
    assert second.skipped_running == 0
    assert second.skipped_already_synced == 1

    dest_parent_id = second.id_map[parent.info.run_id]
    dest_child_id = second.id_map[child.info.run_id]
    dest_grandchild_id = second.id_map[grandchild.info.run_id]
    assert dst_client.get_run(dest_child_id).data.tags.get("mlflow.parentRunId") == dest_parent_id
    assert dst_client.get_run(dest_grandchild_id).data.tags.get("mlflow.parentRunId") == dest_child_id


def test_step4_run_remote_train_wait_ssh_poll_retry(tmp_path: Path) -> None:
    """Checks that poll_remote_with_retry retries failed ssh polls 3 times with 5, 15, 45 s backoff."""
    script_path = PROJECT_ROOT / "scripts" / "run_remote_train.sh"
    sleep_log = tmp_path / "sleeps.log"
    attempts_file = tmp_path / "attempts.txt"

    # Case 1: two failures, then success on retry 2.
    shell_recover = f"""
set -euo pipefail
source "{script_path}"
ATTEMPTS_FILE="{attempts_file}"
SLEEP_LOG="{sleep_log}"
echo 0 > "$ATTEMPTS_FILE"
: > "$SLEEP_LOG"
fake_sleep() {{ echo "$1" >> "$SLEEP_LOG"; }}
CMR_SLEEP_CMD="fake_sleep"
remote() {{
    local n
    n="$(cat "$ATTEMPTS_FILE")"
    n=$((n + 1))
    echo "$n" > "$ATTEMPTS_FILE"
    if (( n < 3 )); then
        return 255
    fi
    echo "TRAIN_EXIT=0"
}}
out="$(poll_remote_with_retry "echo ok")"
printf '%s' "$out"
"""
    res_ok = subprocess.run(
        ["/bin/bash", "-c", shell_recover],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert res_ok.stdout == "TRAIN_EXIT=0"
    assert sleep_log.read_text(encoding="utf-8").splitlines() == ["5", "15"]
    assert attempts_file.read_text(encoding="utf-8").strip() == "3"

    # Case 2: all attempts fail (1 initial + 3 retries, sleep 5, 15, 45). Then the code gives up.
    shell_fail = f"""
set -euo pipefail
source "{script_path}"
ATTEMPTS_FILE="{attempts_file}"
SLEEP_LOG="{sleep_log}"
echo 0 > "$ATTEMPTS_FILE"
: > "$SLEEP_LOG"
fake_sleep() {{ echo "$1" >> "$SLEEP_LOG"; }}
CMR_SLEEP_CMD="fake_sleep"
remote() {{
    local n
    n="$(cat "$ATTEMPTS_FILE")"
    n=$((n + 1))
    echo "$n" > "$ATTEMPTS_FILE"
    return 255
}}
poll_remote_with_retry "echo fail"
"""
    res_fail = subprocess.run(
        ["/bin/bash", "-c", shell_fail],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_fail.returncode == 255
    assert sleep_log.read_text(encoding="utf-8").splitlines() == ["5", "15", "45"]
    assert attempts_file.read_text(encoding="utf-8").strip() == "4"


def test_step5_check_run_dir_conflict_resolution_hint(tmp_path: Path) -> None:
    """Checks that conflict reasons tell the user how to resolve an incomplete Mac run folder."""
    staging_dir = tmp_path / "staging" / "run1"
    dest_dir = tmp_path / "dest" / "run1"
    staging_dir.mkdir(parents=True)
    dest_dir.mkdir(parents=True)

    (staging_dir / "best.pt").write_bytes(b"ckpt")
    (staging_dir / "metrics.json").write_text("{}", encoding="utf-8")
    (dest_dir / "best.pt").write_bytes(b"ckpt")

    has_conflict, reasons = check_run_dir_conflict(staging_dir, dest_dir)
    assert has_conflict is True
    joined = " ".join(reasons)
    assert "outputs/_failed-" in joined
    assert "delete it" in joined
    assert "pull again" in joined


def test_step6_git_env_vars_fallback_and_shell_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks that run_remote_train.sh emits CMR_GIT_* and Python uses them when git is unavailable."""
    script_path = PROJECT_ROOT / "scripts" / "run_remote_train.sh"

    # Shell helper reads git HEAD and dirty flag on Mac. Use a throwaway repository so the test
    # also passes in a release tree that has no git history.
    repo = tmp_path / "repo"
    repo.mkdir()
    for cmd in (
        ["git", "init", "-q"],
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "--allow-empty", "-m", "x"],
    ):
        subprocess.run(cmd, cwd=repo, check=True, capture_output=True)
    shell_cmd = f"""
set -euo pipefail
source "{script_path}"
collect_local_git_env "{repo}"
"""
    proc = subprocess.run(
        ["/bin/bash", "-c", shell_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CMR_GIT_COMMIT=" in proc.stdout
    assert "CMR_GIT_DIRTY=true" in proc.stdout or "CMR_GIT_DIRTY=false" in proc.stdout

    # Tests the Python fallback when the git executable is missing (PC without git).
    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git not installed")

    monkeypatch.setattr("cmr.tracking.env.subprocess.run", missing_git)
    monkeypatch.setattr("cmr.seg.train.subprocess.run", missing_git)

    fake_sha = "0123456789abcdef0123456789abcdef01234567"
    monkeypatch.setenv("CMR_GIT_COMMIT", fake_sha)
    monkeypatch.setenv("CMR_GIT_DIRTY", "true")

    assert git_info(tmp_path) == (fake_sha, True)
    tags = collect_environment_tags(repo_root=tmp_path)
    assert tags.get("git.commit") == fake_sha
    assert tags.get("git.dirty") == "true"
    assert git_commit_hash(tmp_path) == fake_sha

    monkeypatch.setenv("CMR_GIT_DIRTY", "false")
    assert git_info(tmp_path) == (fake_sha, False)
    tags_clean = collect_environment_tags(repo_root=tmp_path)
    assert tags_clean.get("git.dirty") == "false"


def test_step7_split_sha256_canonical_json_and_raw_fallback(tmp_path: Path) -> None:
    """Checks that compute_split_hash hashes canonical JSON and falls back to raw bytes on invalid JSON."""
    dir_a = tmp_path / "split_a"
    dir_b = tmp_path / "split_b"
    dir_raw = tmp_path / "split_raw"
    dir_a.mkdir()
    dir_b.mkdir()
    dir_raw.mkdir()

    (dir_a / "preprocess_split.json").write_bytes(
        b'{\r\n  "val": ["p2"],\r\n  "train": ["p1"]\r\n}\r\n'
    )
    (dir_b / "preprocess_split.json").write_text(
        '{"train":["p1"],"val":["p2"]}',
        encoding="utf-8",
    )

    expected = hashlib.sha256(
        json.dumps({"train": ["p1"], "val": ["p2"]}, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    assert compute_split_hash(dir_a) == expected
    assert compute_split_hash(dir_b) == expected

    raw_bytes = b"not valid json {{\n"
    (dir_raw / "preprocess_split.json").write_bytes(raw_bytes)
    assert compute_split_hash(dir_raw) == hashlib.sha256(raw_bytes).hexdigest()


def test_step9_train_mps_synchronize_before_timing_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks that MPS calls torch.mps.synchronize() before each timing read while CUDA keeps cuda.synchronize()."""
    calls: list[str] = []

    fake_mps = SimpleNamespace(synchronize=lambda: calls.append("mps"))
    monkeypatch.setattr(torch, "mps", fake_mps, raising=False)
    mps_cfg = DeviceConfig(
        device=torch.device("mps"),
        amp_dtype=None,
        use_grad_scaler=False,
        pin_memory=False,
        num_workers=0,
        compile=False,
    )
    _sync_device(mps_cfg)
    assert calls == ["mps"]

    # Checks that the CUDA path keeps calling torch.cuda.synchronize(device).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: calls.append(f"cuda:{dev}"))
    cuda_cfg = DeviceConfig(
        device=torch.device("cuda"),
        amp_dtype=torch.bfloat16,
        use_grad_scaler=False,
        pin_memory=True,
        num_workers=0,
        compile=False,
    )
    _sync_device(cuda_cfg)
    assert calls == ["mps", "cuda:cuda"]

    # Also verifies that train_unet synchronizes MPS before timing reads when MPS is available.
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        monkeypatch.undo()
        events: list[str] = []
        orig_mps_sync = torch.mps.synchronize
        orig_perf_counter = time.perf_counter

        def spy_mps_sync() -> None:
            events.append("mps_sync")
            orig_mps_sync()

        def spy_perf_counter() -> float:
            events.append("perf_counter")
            return orig_perf_counter()

        monkeypatch.setattr(torch.mps, "synchronize", spy_mps_sync)
        monkeypatch.setattr("cmr.seg.train.time.perf_counter", spy_perf_counter)

        data_dir = tmp_path / "preprocessed"
        for split, n_slices in (("train", 4), ("val", 2)):
            sdir = data_dir / split
            sdir.mkdir(parents=True)
            for i in range(n_slices):
                img = torch.randn(1, 16, 16, dtype=torch.float32)
                lab = torch.zeros(16, 16, dtype=torch.long)
                lab[4:12, 4:12] = 2
                torch.save(
                    {"image": img, "label": lab, "meta": {"patient": f"p{i}", "frame": f"p{i}_f01", "slice": 0}},
                    sdir / f"p{i}_f01_slice00.pt",
                )
        (data_dir / "preprocess_split.json").write_text(json.dumps({"version": "v2"}), encoding="utf-8")

        cfg = {
            "seed": 42,
            "model": {"architecture": "unet", "in_channels": 1, "num_classes": 4, "init_features": 4, "target_size": [16, 16], "pixel_mm": 1.25},
            "train": {"epochs": 1, "batch_size": 2, "lr": 1e-3, "warmup_epochs": 0, "use_augment": False},
        }
        train_unet(
            cfg,
            data_dir=data_dir,
            runs_dir=tmp_path / "runs",
            run_name="mps-sync-check",
            device_cfg=get_device_config("mps"),
            limit=4,
            track=False,
        )
        # 2 batches in 1 epoch: ep_t0 + 2*(data_wait + compute + batch_wait_reset) + train_loop + ep_end >= 9 syncs.
        sync_indices = [idx for idx, ev in enumerate(events) if ev == "mps_sync"]
        assert len(sync_indices) >= 9
        for idx in sync_indices:
            assert idx + 1 < len(events) and events[idx + 1] == "perf_counter"
