"""Tests tracking hardening: sync safety, path checks, and tuning cleanup."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

from mlflow.tracking import MlflowClient
import optuna
import pytest
import torch

from cmr.report import export_cmr_report
from cmr.seg.train import train_unet
from cmr.seg.tune import tune_unet
from cmr.tracking import (
    SafeTracker,
    can_cleanup_remote,
    check_run_dir_conflict,
    collect_environment_tags,
    compare_runs_or_groups,
    compute_file_hashes,
    format_comparison_markdown,
    import_runs_from_store,
    merge_optuna_db,
    resolve_model_uri,
    resolve_tracking_uri,
    run_optuna_study,
    sqlite_uri_for_path,
    verify_checkpoint_manifest,
    verify_file_hashes,
)
from cmr.utils.device import get_device_config

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _make_tiny_dataset(root: Path) -> Path:
    gen = torch.Generator().manual_seed(7)
    for split, count in (("train", 4), ("val", 2)):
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
    (root / "preprocess_split.json").write_text(
        json.dumps({"patients": {"train": ["p0"], "val": ["p1"], "test": []}}) + "\n",
        encoding="utf-8",
    )
    return root


def _tiny_cfg() -> dict:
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
            "epochs": 1,
            "batch_size": 2,
            "lr": 1e-3,
            "warmup_epochs": 0,
            "weight_decay": 1e-4,
            "eta_min": 1e-6,
            "ce_weight": 1.0,
            "dice_weight": 1.0,
            "use_augment": False,
        },
    }


# --- import_runs_from_store skips RUNNING runs, stays idempotent, and deletes a partial run on error ---


def test_import_skips_running_and_deletes_partial_run_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pc_root = tmp_path / "pc"
    mac_root = tmp_path / "mac"

    # Creates one FINISHED run and one still-RUNNING run in PC store.
    with SafeTracker("exp-item1", run_name="done-run", local_root=pc_root, tag_prefix="cmr") as done:
        done.log_metrics({"val/score": 0.9}, step=1)
        done_id = done.run_id

    live = SafeTracker("exp-item1", run_name="running-run", local_root=pc_root, tag_prefix="cmr").start()
    live.log_metrics({"val/score": 0.5}, step=1)
    running_id = live.run_id
    assert running_id is not None

    pc_mlflow = pc_root / "outputs" / "mlflow"
    report = import_runs_from_store(pc_mlflow, dest_root=mac_root, tag_prefix="cmr")
    assert report.skipped_running == 1
    assert report.copied == 1
    assert done_id in report.id_map
    assert running_id not in report.id_map

    # Finishes the second run, then injects an error during set_terminated on import.
    live.end(status="FINISHED")
    orig_term = MlflowClient.set_terminated

    def _fail_term(self, run_id, *args, **kwargs):
        raise RuntimeError("simulated disk full during termination")

    with monkeypatch.context() as mp:
        mp.setattr(MlflowClient, "set_terminated", _fail_term)
        with pytest.raises(RuntimeError, match="simulated disk full"):
            import_runs_from_store(pc_mlflow, dest_root=mac_root, tag_prefix="cmr")

    # Checks that the code deleted the partial destination run and did not mark it as imported.
    mac_target = resolve_tracking_uri(local_root=mac_root)
    mac_client = MlflowClient(tracking_uri=mac_target.uri)
    exp = mac_client.get_experiment_by_name("exp-item1")
    active_runs = mac_client.search_runs([exp.experiment_id])
    assert len(active_runs) == 1
    assert active_runs[0].data.tags.get("cmr.imported_run_id") == done_id

    # Checks that a retry after the error imports the second run cleanly.
    retry = import_runs_from_store(pc_mlflow, dest_root=mac_root, tag_prefix="cmr")
    assert retry.copied == 1
    assert running_id in retry.id_map


# --- merge_optuna_db copies finished trials only, checks the direction, and backs up the Mac DB ---


def test_merge_optuna_finished_only_direction_check_and_backup(tmp_path: Path) -> None:
    pc_db = tmp_path / "pc_optuna.db"
    mac_db = tmp_path / "mac_optuna.db"
    pc_uri = sqlite_uri_for_path(pc_db)
    mac_uri = sqlite_uri_for_path(mac_db)

    # Creates a Mac study with direction=maximize.
    mac_s = optuna.create_study(study_name="dir_study", storage=mac_uri, direction="maximize")
    t0 = mac_s.ask()
    t0.suggest_float("lr", 1e-4, 1e-2)
    mac_s.tell(t0, 0.80)

    # Gives dir_study a mismatched direction on the PC. The code must raise before it writes.
    pc_bad = optuna.create_study(study_name="dir_study", storage=pc_uri, direction="minimize")
    tb = pc_bad.ask()
    tb.suggest_float("lr", 1e-4, 1e-2)
    pc_bad.tell(tb, 0.20)

    with pytest.raises(ValueError, match="Direction mismatch"):
        merge_optuna_db(pc_db, dest_db=mac_db)
    assert len(optuna.load_study(study_name="dir_study", storage=mac_uri).trials) == 1

    # Creates a fresh PC DB with a new study of 1 COMPLETE + 1 RUNNING trial.
    pc_db2 = tmp_path / "pc_optuna2.db"
    pc_uri2 = sqlite_uri_for_path(pc_db2)
    live_study = optuna.create_study(study_name="live_study", storage=pc_uri2, direction="maximize")
    tc = live_study.ask()
    tc.suggest_float("lr", 1e-4, 1e-2)
    live_study.tell(tc, 0.87)
    tr = live_study.ask()  # left RUNNING
    tr.suggest_float("lr", 1e-4, 1e-2)

    rep = merge_optuna_db(pc_db2, dest_db=mac_db)
    assert rep.studies_created == 1
    assert rep.trials_added == 1
    assert rep.trials_skipped == 1
    assert rep.backup_path is not None and Path(rep.backup_path).is_file()
    assert ".bak-" in Path(rep.backup_path).name

    merged_live = optuna.load_study(study_name="live_study", storage=mac_uri)
    assert len(merged_live.trials) == 1
    assert merged_live.trials[0].state == optuna.trial.TrialState.COMPLETE


# --- An empty or missing manifest refuses cleanup ---


def test_empty_manifest_refuses_remote_cleanup(tmp_path: Path) -> None:
    empty_manifest = tmp_path / "empty.sha256"
    empty_manifest.write_text("", encoding="utf-8")
    ok_empty, errs_empty = verify_checkpoint_manifest(empty_manifest, tmp_path, allow_empty=False)
    assert ok_empty is False and errs_empty

    allow_del, reason = can_cleanup_remote(
        empty_manifest, staging_verified=True, dest_verified=True, import_ok=True
    )
    assert allow_del is False and "empty" in reason.lower()

    # Checks that a missing manifest also refuses cleanup.
    allow_miss, _ = can_cleanup_remote(
        tmp_path / "missing.sha256", staging_verified=True, dest_verified=True, import_ok=True
    )
    assert allow_miss is False

    # Checks that a non-empty manifest still refuses cleanup when import_ok is False.
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"ok")
    h = compute_file_hashes([ckpt], base_dir=tmp_path)["best.pt"]
    valid_manifest = tmp_path / "valid.sha256"
    valid_manifest.write_text(f"{h}  best.pt\n", encoding="utf-8")

    allow_bad_import, _ = can_cleanup_remote(
        valid_manifest, staging_verified=True, dest_verified=True, import_ok=False
    )
    assert allow_bad_import is False

    allow_ok, _ = can_cleanup_remote(
        valid_manifest, staging_verified=True, dest_verified=True, import_ok=True
    )
    assert allow_ok is True


# --- Conflict detection, run_remote_train validation, and the tracking_root of the tuned config ---


def test_run_dir_conflict_detection_and_script_validation(tmp_path: Path) -> None:
    stage = tmp_path / "staging" / "run1"
    dest = tmp_path / "perm" / "run1"
    stage.mkdir(parents=True)
    (stage / "best.pt").write_bytes(b"v1")

    # Checks that a non-existent dest gives no conflict.
    conflict, reasons = check_run_dir_conflict(stage, dest)
    assert conflict is False and reasons == []

    # Checks that an identical dest gives no conflict.
    dest.mkdir(parents=True)
    (dest / "best.pt").write_bytes(b"v1")
    conflict_same, _ = check_run_dir_conflict(stage, dest)
    assert conflict_same is False

    # Checks that different content in dest gives a conflict.
    (dest / "best.pt").write_bytes(b"different-run")
    conflict_diff, reasons_diff = check_run_dir_conflict(stage, dest)
    assert conflict_diff is True and reasons_diff

    # Validates script input. The script exits 2 locally without touching SSH.
    script = PROJECT_ROOT / "scripts" / "run_remote_train.sh"
    for bad_args in (
        ["--name", "../evil"],
        ["--tune", "--study", "bad/study"],
        ["--wait", "--poll-interval", "2"],
        ["--wait", "--poll-interval", "abc"],
    ):
        proc = subprocess.run(
            ["bash", str(script), *bad_args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert proc.returncode == 2, f"Expected exit 2 for {bad_args}, got {proc.returncode}"


# --- Path traversal, symlink escape, cache root, and export filename sanitization ---


def test_path_checks_in_verify_hashes_model_uri_and_export(tmp_path: Path) -> None:
    root = tmp_path / "run_root"
    root.mkdir()
    outside = tmp_path / "secret.pt"
    outside.write_bytes(b"outside-secret")
    outside_hash = compute_file_hashes([outside])["secret.pt"]

    # 1. Rejects parent traversal.
    ok_trav, errs_trav = verify_file_hashes({"../secret.pt": outside_hash}, root)
    assert ok_trav is False
    assert any("escapes root" in e for e in errs_trav)

    # 2. Rejects an absolute path.
    ok_abs, errs_abs = verify_file_hashes({str(outside): outside_hash}, root)
    assert ok_abs is False
    assert any("escapes root" in e for e in errs_abs)

    # 3. Rejects a symlink that points outside the root.
    link = root / "link.pt"
    link.symlink_to(outside)
    ok_sym, errs_sym = verify_file_hashes({"link.pt": outside_hash}, root)
    assert ok_sym is False
    assert any("escapes root" in e for e in errs_sym)

    # 4. resolve_model_uri rejects traversal in runs:/ and models:/ URIs.
    with pytest.raises(ValueError):
        resolve_model_uri("runs:/../escape/model.pt", local_root=tmp_path)
    with pytest.raises(ValueError):
        resolve_model_uri("runs:/abc123/../../etc/passwd", local_root=tmp_path)
    with pytest.raises(ValueError):
        resolve_model_uri("models:/../evil@champion", local_root=tmp_path)

    # 5. export_cmr_report sanitizes unsafe run labels so figures never escape out_dir.
    with SafeTracker("exp-san", run_name="../../evil/run", local_root=tmp_path, tag_prefix="cmr") as tr:
        tr.log_metrics({"val/global_dice": 0.85}, step=1)
        rid_evil = tr.run_id
    with SafeTracker("exp-san", run_name="safe-run", local_root=tmp_path, tag_prefix="cmr") as tr2:
        tr2.log_metrics({"val/global_dice": 0.88}, step=1)
        rid_safe = tr2.run_id

    out_dir = tmp_path / "export_san"
    written = export_cmr_report([rid_evil, rid_safe], out_dir, local_root=tmp_path)
    for path_str in written.values():
        assert Path(path_str).resolve().is_relative_to(out_dir.resolve())


# --- The strict split policy of compare excludes test/* metrics, and train tags cmr.split=train_val ---


def test_compare_strict_excludes_test_metrics_and_train_tags_split(tmp_path: Path) -> None:
    data_dir = _make_tiny_dataset(tmp_path / "data")
    cfg = _tiny_cfg()
    cpu_cfg = get_device_config("cpu")
    store_root = tmp_path / "store"

    r1 = train_unet(
        cfg,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs",
        run_name="train-a",
        device_cfg=cpu_cfg,
        track=True,
        local_root=store_root,
    )
    m1 = json.loads((r1 / "metrics.json").read_text(encoding="utf-8"))
    target = resolve_tracking_uri(local_root=store_root)
    client = MlflowClient(tracking_uri=target.uri)
    run_obj = client.get_run(m1["mlflow_run_id"])
    assert run_obj.data.tags.get("cmr.split") == "train_val"

    # Logs two train_val runs that also contain test/* metrics.
    with SafeTracker(
        "cmp-exp",
        run_name="cand-a",
        local_root=store_root,
        tags={"cmr.split": "train_val"},
        tag_prefix="cmr",
    ) as ta:
        ta.log_metrics({"val/global_dice": 0.82, "test/global_dice": 0.81, "test/loss": 0.30})
        id_a = ta.run_id
    with SafeTracker(
        "cmp-exp",
        run_name="cand-b",
        local_root=store_root,
        tags={"cmr.split": "train_val"},
        tag_prefix="cmr",
    ) as tb:
        tb.log_metrics({"val/global_dice": 0.86, "test/global_dice": 0.85, "test/loss": 0.25})
        id_b = tb.run_id

    res = compare_runs_or_groups(
        id_a,
        id_b,
        local_root=store_root,
        tag_prefix="cmr",
        split_policy="strict",
    )
    scalar_names = {row["metric"] for row in res["scalar_comparison"]}
    assert "val/global_dice" in scalar_names
    assert "test/global_dice" not in scalar_names
    assert "test/loss" not in scalar_names
    assert set(res["excluded_test_metrics"]) == {"test/global_dice", "test/loss"}
    md = format_comparison_markdown(res)
    assert "Strict split policy excluded test metrics" in md


# --- run_optuna_study ends child_tracker as KILLED on BaseException, and collect_environment_tags stays safe ---


def test_optuna_base_exception_ends_child_tracker_killed_and_env_tags_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket
    import cmr.tracking.env as env_mod
    import cmr.seg.tune as seg_tune_mod

    # 1. collect_environment_tags catches internal errors and returns partial tags.
    with monkeypatch.context() as mp:
        mp.setattr(socket, "gethostname", lambda: (_ for _ in ()).throw(RuntimeError("host fail")))
        mp.setattr(env_mod, "git_info", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("git fail")))
        partial = collect_environment_tags(seed=99, device="cpu")
        assert partial.get("env.host") == "unknown"
        assert partial.get("run.seed") == "99"
        assert "env.python" in partial

    # 2. run_optuna_study calls child_tracker.end(status="KILLED") on KeyboardInterrupt.
    child_ids: list[str] = []

    def _interrupt_obj(trial_num, params, reporter, child_tracker):
        if child_tracker.run_id:
            child_ids.append(child_tracker.run_id)
        raise KeyboardInterrupt("user cancelled")

    with pytest.raises(KeyboardInterrupt):
        run_optuna_study(
            study_name="kb_int",
            search_space={"x": {"type": "categorical", "choices": [1]}},
            objective_fn=_interrupt_obj,
            objective_metric="val/score",
            direction="maximize",
            n_trials=1,
            storage_path=tmp_path / "kb.db",
            experiment_name="kb-exp",
            local_root=tmp_path,
            log_system_metrics=False,
        )

    assert len(child_ids) == 1
    target = resolve_tracking_uri(local_root=tmp_path)
    client = MlflowClient(tracking_uri=target.uri)
    child_run = client.get_run(child_ids[0])
    assert child_run.info.status == "KILLED"

    # 3. tune_unet skips collect_environment_tags when track=False and writes best_config under local_root.
    data_dir = _make_tiny_dataset(tmp_path / "tune_data")
    tune_root = tmp_path / "tune_root"
    tune_cfg = {
        "study": {"experiment_name": "skip-env", "storage": "outputs/optuna/optuna.db", "sampler_seed": 1},
        "objective": {"metric": "val/global_dice", "direction": "maximize"},
        "search_space": {"batch_size": {"target": "train.batch_size", "type": "categorical", "choices": [2]}},
    }
    with monkeypatch.context() as mp:
        mp.setattr(
            seg_tune_mod,
            "collect_environment_tags",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call env tags when track=False")),
        )
        res = tune_unet(
            "notrack_study",
            base_config=_tiny_cfg(),
            tune_config=tune_cfg,
            data_dir=data_dir,
            runs_dir=tmp_path / "tune_runs",
            n_trials=1,
            epochs=1,
            device_cfg=get_device_config("cpu"),
            track=False,
            local_root=tune_root,
        )
    assert Path(res["best_config_path"]) == tune_root / "configs" / "tuned" / "notrack_study.yaml"
    assert Path(res["best_config_path"]).is_file()


# --- A destination artifact write error deletes the partial run ---


def test_import_artifact_write_error_deletes_partial_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pc_root = tmp_path / "pc"
    mac_root = tmp_path / "mac"
    note = tmp_path / "note.txt"
    note.write_text("artifact\n", encoding="utf-8")
    with SafeTracker("exp-art", run_name="art-run", local_root=pc_root, tag_prefix="cmr") as tr:
        tr.log_metrics({"val/score": 0.7}, step=1)
        tr.log_artifact(note)
        src_id = tr.run_id

    def _fail_log_artifacts(self, run_id, local_dir, artifact_path=None):
        raise OSError("simulated destination write failure")

    pc_mlflow = pc_root / "outputs" / "mlflow"
    with monkeypatch.context() as mp:
        mp.setattr(MlflowClient, "log_artifacts", _fail_log_artifacts)
        with pytest.raises(OSError, match="simulated destination write failure"):
            import_runs_from_store(pc_mlflow, dest_root=mac_root, tag_prefix="cmr")

    mac_client = MlflowClient(tracking_uri=resolve_tracking_uri(local_root=mac_root).uri)
    exp = mac_client.get_experiment_by_name("exp-art")
    assert mac_client.search_runs([exp.experiment_id]) == []

    retry = import_runs_from_store(pc_mlflow, dest_root=mac_root, tag_prefix="cmr")
    assert retry.copied == 1
    dest_id = retry.id_map[src_id]
    assert [a.path for a in mac_client.list_artifacts(dest_id)] == ["note.txt"]


# --- Shell scripts run with stubbed ssh/rsync (no network access) ---

_SSH_STUB = """#!/bin/bash
printf '%s\\n' "$*" >> "$STUB_LOG"
case "$*" in
    *has-session*) exit 1 ;;
    *test\\\\\\ -d*|*test\\\\\\ -f*) exit 1 ;;
    *grep*) echo "TRAIN_EXIT=${STUB_TRAIN_EXIT:-0}" ;;
esac
exit 0
"""


def _stub_project(tmp_path: Path, script: str, extra_stubs: dict[str, str] | None = None) -> tuple[Path, dict[str, str]]:
    """Copies one script into a throwaway project and puts ssh/rsync/caffeinate stubs first on PATH."""
    proj = tmp_path / "proj"
    (proj / "scripts").mkdir(parents=True)
    target = proj / "scripts" / script
    target.write_text((PROJECT_ROOT / "scripts" / script).read_text(encoding="utf-8"), encoding="utf-8")
    target.chmod(0o755)
    for name, body in (extra_stubs or {}).items():
        stub_script = proj / "scripts" / name
        stub_script.write_text(body, encoding="utf-8")
        stub_script.chmod(0o755)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "ssh": _SSH_STUB,
        "rsync": "#!/bin/bash\nprintf 'rsync %s\\n' \"$*\" >> \"$STUB_LOG\"\nexit 0\n",
        "caffeinate": "#!/bin/bash\nexit 0\n",
        "uv": "#!/bin/bash\nprintf 'uv %s\\n' \"$*\" >> \"$STUB_LOG\"\nexit 0\n",
    }
    for name, body in stubs.items():
        stub = bin_dir / name
        stub.write_text(body, encoding="utf-8")
        stub.chmod(0o755)

    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(tmp_path),
        "STUB_LOG": str(tmp_path / "stub.log"),
        "CMR_REMOTE_HOST": "stub-host.invalid",
    }
    return proj, env


def test_pull_results_empty_manifest_refuses_remote_cleanup(tmp_path: Path) -> None:
    proj, env = _stub_project(tmp_path, "pull_results.sh")
    proc = subprocess.run(
        ["/bin/bash", str(proj / "scripts" / "pull_results.sh"), "--cleanup-remote", "run1"],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        check=False,
    )
    log = (tmp_path / "stub.log").read_text(encoding="utf-8")
    assert proc.returncode == 1, proc.stderr
    assert "manifest is missing or empty" in proc.stderr
    assert "sha256sum" in log  # The manifest step ran (empty output from the stub).
    ssh_lines = [line for line in log.splitlines() if not line.startswith(("rsync ", "uv "))]
    assert not any("rm" in line and "outputs/runs/run1" in line for line in ssh_lines)
    assert (proj / "outputs" / "_incoming" / "pc" / "checkpoints.sha256").read_text() == ""


@pytest.mark.parametrize(("train_exit", "expect_pull"), [("0", True), ("1", False)])
def test_run_remote_train_wait_pulls_only_on_zero_exit(
    tmp_path: Path, train_exit: str, expect_pull: bool
) -> None:
    marker = tmp_path / "pulled.txt"
    proj, env = _stub_project(
        tmp_path,
        "run_remote_train.sh",
        extra_stubs={
            "sync_to_pc.sh": "#!/bin/bash\nexit 0\n",
            "pull_results.sh": f"#!/bin/bash\nprintf '%s\\n' \"$*\" > {marker}\n",
        },
    )
    env["STUB_TRAIN_EXIT"] = train_exit
    proc = subprocess.run(
        ["/bin/bash", str(proj / "scripts" / "run_remote_train.sh"), "--wait", "--name", "run1"],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        check=False,
    )
    assert proc.returncode == int(train_exit), proc.stderr
    assert marker.exists() is expect_pull
    if expect_pull:
        assert marker.read_text().strip() == "run1"
