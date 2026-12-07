"""Unit and training tests for M&Ms preprocessing and multi-source training."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
import torch
from torch.utils.data import RandomSampler, WeightedRandomSampler
import yaml

from cmr.cli import main as cli_main
from cmr.data.extra_sources import (
    MNMS_DEFAULT_CSV,
    MNMS_LABEL_REMAP,
    ExtraSourceSpec,
    compute_lv_myo_contact_fraction,
    load_extra_source,
    parse_extra_sources,
    preprocess_mnms,
    remap_mnms_labels,
)
from cmr.data.preprocess import PIPELINE_VERSION, TARGET_SIZE
from cmr.seg.train import build_train_dataset, build_train_loader, train_unet
from cmr.utils.device import get_device_config


def _make_ring_mask(shape_xyz: tuple[int, int, int]) -> np.ndarray:
    """Creates a 3D M&Ms mask with LV (1) inside MYO (2) and RV (3) beside MYO."""
    h, w, z = shape_xyz
    mask = np.zeros((h, w, z), dtype=np.uint8)
    cy, cx = h // 2, w // 2
    mask[cy - 5 : cy + 5, cx - 5 : cx + 5, :] = 2  # MYO ring
    mask[cy - 2 : cy + 2, cx - 2 : cx + 2, :] = 1  # M&Ms LV -> remaps to 3
    mask[cy - 2 : cy + 2, cx + 6 : min(w, cx + 9), :] = 3  # M&Ms RV -> remaps to 1
    return mask


def _write_4d_case(
    case_dir: Path,
    code: str,
    *,
    ed: int,
    es: int,
    n_frames: int = 6,
    shape_xyz: tuple[int, int, int] = (24, 24, 2),
    affine: np.ndarray | None = None,
    ed_mask: np.ndarray | None = None,
    es_mask: np.ndarray | None = None,
    seed: int = 0,
    marker_pos: tuple[int, int] | None = None,
    gt_shape_xyz: tuple[int, int, int] | None = None,
) -> None:
    """Writes synthetic 4D image and label NIfTI files for one M&Ms case."""
    case_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    img_4d = rng.normal(50.0, 5.0, size=(*shape_xyz, n_frames)).astype(np.float32)
    # Gives ED and ES distinct mean intensities so tests can verify frame selection.
    if 0 <= ed < n_frames:
        img_4d[:, :, :, ed] += 20.0
    if 0 <= es < n_frames:
        img_4d[:, :, :, es] -= 15.0
    if marker_pos is not None:
        my, mx = marker_pos
        if 0 <= ed < n_frames:
            img_4d[my : my + 3, mx : mx + 3, :, ed] = 500.0
        if 0 <= es < n_frames:
            by = shape_xyz[0] - my - 3
            bx = shape_xyz[1] - mx - 3
            img_4d[by : by + 3, bx : bx + 3, :, es] = 500.0

    g_shape = gt_shape_xyz or shape_xyz
    gt_4d = np.zeros((*g_shape, n_frames), dtype=np.uint8)
    if 0 <= ed < n_frames:
        gt_4d[:, :, :, ed] = _make_ring_mask(g_shape) if ed_mask is None else ed_mask
    if 0 <= es < n_frames:
        gt_4d[:, :, :, es] = _make_ring_mask(g_shape) if es_mask is None else es_mask

    aff = np.diag([1.25, 1.25, 10.0, 1.0]) if affine is None else affine
    nib.save(nib.Nifti1Image(img_4d, aff), str(case_dir / f"{code}_sa.nii.gz"))
    nib.save(nib.Nifti1Image(gt_4d, aff), str(case_dir / f"{code}_sa_gt.nii.gz"))


def _write_mnms_csv(raw_dir: Path, rows: list[dict[str, Any]]) -> Path:
    """Writes a UTF-8 BOM CSV with M&Ms columns."""
    fieldnames = [
        "External code",
        "VendorName",
        "Vendor",
        "Centre",
        "ED",
        "ES",
        "Age",
        "Pathology",
        "Sex",
        "Height",
        "Weight",
    ]
    csv_path = raw_dir / MNMS_DEFAULT_CSV
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            full = {k: "" for k in fieldnames}
            full.update(row)
            writer.writerow(full)
    return csv_path


def _make_fake_mnms_tree(root: Path) -> tuple[Path, Path]:
    """Creates a small synthetic M&Ms directory with labeled, unlabeled, and edge cases."""
    raw_dir = root / "mnms_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "External code": "C001",
            "VendorName": "Philips",
            "Vendor": "A",
            "Centre": "1",
            "ED": "1",
            "ES": "4",
            "Pathology": "DCM",
        },
        {
            "External code": "C002",
            "VendorName": "Siemens",
            "Vendor": "B",
            "Centre": "2",
            "ED": "0",
            "ES": "3",
            "Pathology": "HCM",
        },
        {
            "External code": "C003",
            "VendorName": "Canon",
            "Vendor": "C",
            "Centre": "3",
            "ED": "2",
            "ES": "5",
            "Pathology": "NOR",
        },
        {
            "External code": "U001",
            "VendorName": "GE",
            "Vendor": "D",
            "Centre": "4",
            "ED": "0",
            "ES": "2",
            "Pathology": "NOR",
        },
    ]
    csv_path = _write_mnms_csv(raw_dir, rows)

    # C001 (Training/Labeled): both ED and ES labeled, asymmetric marker at top-left.
    # Use a flipped/swapped PIR-like affine to verify orientation stays unchanged.
    pir_affine = np.array(
        [
            [0.0, 0.0, -10.0, 0.0],
            [-1.25, 0.0, 0.0, 0.0],
            [0.0, -1.25, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    _write_4d_case(
        raw_dir / "Training" / "Labeled" / "C001",
        "C001",
        ed=1,
        es=4,
        affine=pir_affine,
        seed=1,
        marker_pos=(2, 2),
    )

    # C002 (Validation): ED labeled, ES empty label (must skip ES with empty_label).
    _write_4d_case(
        raw_dir / "Validation" / "C002",
        "C002",
        ed=0,
        es=3,
        es_mask=np.zeros((24, 24, 2), dtype=np.uint8),
        seed=2,
    )

    # C003 (Testing): ED labeled, ES index out of range (n_frames=4, ES=5).
    _write_4d_case(
        raw_dir / "Testing" / "C003",
        "C003",
        ed=2,
        es=5,
        n_frames=4,
        seed=3,
    )

    # U001 (Training/Unlabeled): all-zero label file; must be skipped.
    _write_4d_case(
        raw_dir / "Training" / "Unlabeled" / "U001",
        "U001",
        ed=0,
        es=2,
        ed_mask=np.zeros((24, 24, 2), dtype=np.uint8),
        es_mask=np.zeros((24, 24, 2), dtype=np.uint8),
        seed=4,
    )
    return raw_dir, csv_path


def _make_preprocessed_acdc_dir(base_dir: Path, *, size: int = 32, n_train: int = 4, n_val: int = 2) -> Path:
    """Creates a small synthetic preprocessed ACDC folder with train/, val/, and split JSON."""
    rng = np.random.default_rng(100)
    for split, count in (("train", n_train), ("val", n_val)):
        split_dir = base_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            pid = f"patient{idx + 1:03d}"
            frame = f"{pid}_frame01"
            img = torch.from_numpy(rng.normal(0.0, 1.0, size=(1, size, size)).astype(np.float32))
            lab = torch.zeros((size, size), dtype=torch.long)
            lab[8:20, 8:20] = 2
            lab[11:17, 11:17] = 3
            lab[10:16, 21:26] = 1
            torch.save(
                {
                    "image": img,
                    "label": lab,
                    "meta": {"patient": pid, "frame": frame, "slice": idx % 2, "n_slices": 2},
                },
                split_dir / f"{frame}_slice{idx % 2:02d}.pt",
            )
    split_record = {
        "version": PIPELINE_VERSION,
        "seed": 42,
        "patients": {"train": ["patient001"], "val": ["patient002"], "test": []},
    }
    (base_dir / "preprocess_split.json").write_text(json.dumps(split_record), encoding="utf-8")
    return base_dir


def _make_fake_extra_dir(
    base_dir: Path,
    *,
    cases: list[tuple[str, str, int]],
    size: int = 32,
) -> tuple[Path, str]:
    """Creates a fake preprocessed extra folder with train/ slices and manifest."""
    train_dir = base_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(200)
    included: dict[str, dict[str, Any]] = {}
    for code, vendor, n_slices in cases:
        frame = f"{code}_frameED"
        for s in range(n_slices):
            img = torch.from_numpy(rng.normal(0.0, 1.0, size=(1, size, size)).astype(np.float32))
            lab = torch.zeros((size, size), dtype=torch.long)
            lab[6:18, 6:18] = 2
            lab[9:15, 9:15] = 3
            lab[9:15, 19:24] = 1
            torch.save(
                {
                    "image": img,
                    "label": lab,
                    "meta": {
                        "patient": code,
                        "frame": frame,
                        "slice": s,
                        "n_slices": n_slices,
                        "source": "mnms",
                        "vendor": vendor,
                        "centre": "1",
                        "phase": "ED",
                        "pathology": "DCM",
                    },
                },
                train_dir / f"{frame}_slice{s:02d}.pt",
            )
        included[code] = {"vendor": vendor, "slices": n_slices}

    manifest_path = base_dir / "preprocess_extra_manifest.json"
    manifest_path.write_text(
        json.dumps({"source": "mnms", "included_cases": included}, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return base_dir, manifest_sha


def _read_train_losses(run_dir: Path) -> list[float]:
    with (run_dir / "history.csv").open("r", encoding="utf-8", newline="") as handle:
        return [float(row["train_loss"]) for row in csv.DictReader(handle)]


def _base_train_config(*, epochs: int = 2, extra_sources: Any = ..., slice_context: int = 1) -> dict[str, Any]:
    train_cfg: dict[str, Any] = {
        "epochs": epochs,
        "batch_size": 2,
        "lr": 1e-3,
        "warmup_epochs": 0,
        "use_augment": False,
        "slice_context": slice_context,
    }
    if extra_sources is not ...:
        train_cfg["extra_sources"] = extra_sources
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
        "train": train_cfg,
    }


def test_remap_mnms_labels_table_and_validation() -> None:
    arr = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    remapped = remap_mnms_labels(arr)
    assert remapped.dtype == np.uint8
    assert np.array_equal(remapped, np.array([[0, 3], [2, 1]], dtype=np.uint8))
    assert MNMS_LABEL_REMAP == {0: 0, 1: 3, 2: 2, 3: 1}

    with pytest.raises(ValueError):
        remap_mnms_labels(np.array([0, 4], dtype=np.uint8))


def test_preprocess_mnms_synthetic_tree(tmp_path: Path) -> None:
    raw_dir, csv_path = _make_fake_mnms_tree(tmp_path)
    out_dir = tmp_path / "mnms_2d"
    manifest = preprocess_mnms(raw_dir, out_dir)

    assert (out_dir / "preprocess_extra_manifest.json").is_file()
    assert (out_dir / "qa_overlays.png").is_file()
    assert manifest["pipeline_version"] == PIPELINE_VERSION
    assert manifest["csv_sha256"] == hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert manifest["label_remap"] == {"0": 0, "1": 3, "2": 2, "3": 1}

    # C001 (ED+ES = 4 slices), C002 (ED = 2 slices), C003 (ED = 2 slices).
    assert manifest["counts"]["included_cases"] == 3
    assert manifest["counts"]["volumes"] == 4
    assert manifest["counts"]["slices"] == 8
    assert manifest["slices_per_vendor"] == {"Canon": 2, "Philips": 4, "Siemens": 2}
    assert manifest["slices_per_centre"] == {"1": 4, "2": 2, "3": 2}

    # Unlabeled U001 must be skipped and never written to train/.
    assert any(s["case"] == "U001" and s["reason"] == "unlabeled_split" for s in manifest["skipped_cases"])
    assert not list((out_dir / "train").glob("U001*"))

    # Empty ES label on C002 and out-of-range ES on C003 must be recorded as skipped phases.
    skipped_phase_reasons = {(p["case"], p["phase"]): p["reason"] for p in manifest["skipped_phases"]}
    assert skipped_phase_reasons[("C002", "ES")] == "empty_label"
    assert skipped_phase_reasons[("C003", "ES")] == "phase_index_out_of_range"

    # Checks slice file names, tensor shapes, dtypes, metadata keys, and remapped labels.
    pt_files = sorted((out_dir / "train").glob("*.pt"))
    assert len(pt_files) == 8
    c001_ed_path = out_dir / "train" / "C001_frameED_slice00.pt"
    assert c001_ed_path.is_file()
    sample = torch.load(c001_ed_path, map_location="cpu", weights_only=True)
    assert set(sample.keys()) == {"image", "label", "meta"}
    assert sample["image"].shape == (1, TARGET_SIZE, TARGET_SIZE)
    assert sample["image"].dtype == torch.float32
    assert sample["label"].shape == (TARGET_SIZE, TARGET_SIZE)
    assert sample["label"].dtype == torch.int64
    assert set(sample["label"].unique().tolist()) == {0, 1, 2, 3}
    assert sample["meta"] == {
        "patient": "C001",
        "frame": "C001_frameED",
        "slice": 0,
        "n_slices": 2,
        "source": "mnms",
        "vendor": "Philips",
        "centre": "1",
        "phase": "ED",
        "pathology": "DCM",
    }

    # Orientation preservation and CSV ED/ES frame selection:
    # ED marker at (2, 2) stays top-left; ES marker at (19, 19) stays bottom-right despite PIR affine.
    img_np = sample["image"].squeeze(0).numpy()
    max_y, max_x = np.unravel_index(int(np.argmax(img_np)), img_np.shape)
    center = TARGET_SIZE // 2
    assert max_y < center and max_x < center

    es_sample = torch.load(out_dir / "train" / "C001_frameES_slice00.pt", map_location="cpu", weights_only=True)
    es_img = es_sample["image"].squeeze(0).numpy()
    es_max_y, es_max_x = np.unravel_index(int(np.argmax(es_img)), es_img.shape)
    assert es_max_y >= center and es_max_x >= center

    # LV sits inside MYO after remap, so contact fraction must be high (>= 0.3).
    assert manifest["mean_lv_myo_contact"] is not None
    assert manifest["mean_lv_myo_contact"] >= 0.8


def test_preprocess_mnms_warns_on_low_lv_myo_contact_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_dir = tmp_path / "bad_remap_raw"
    raw_dir.mkdir()
    _write_mnms_csv(
        raw_dir,
        [
            {
                "External code": "B001",
                "VendorName": "Philips",
                "Vendor": "A",
                "Centre": "1",
                "ED": "0",
                "ES": "1",
                "Pathology": "NOR",
            }
        ],
    )
    # Places M&Ms label 1 (remapped LV=3) far away from MYO=2 so contact fraction is 0.
    separated = np.zeros((24, 24, 2), dtype=np.uint8)
    separated[2:6, 2:6, :] = 1
    separated[16:20, 16:20, :] = 2
    _write_4d_case(
        raw_dir / "Training" / "Labeled" / "B001",
        "B001",
        ed=0,
        es=1,
        ed_mask=separated,
        es_mask=separated,
    )

    out_dir = tmp_path / "bad_out"
    rc = cli_main(
        [
            "preprocess-extra",
            "--source",
            "mnms",
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(out_dir),
            "--limit-cases",
            "1",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "WARNING:" in captured.out
    remapped_sep = remap_mnms_labels(separated)
    assert compute_lv_myo_contact_fraction([remapped_sep[:, :, 0]]) == 0.0


def test_train_empty_extra_sources_matches_old_path_exact(tmp_path: Path) -> None:
    data_dir = _make_preprocessed_acdc_dir(tmp_path / "acdc_2d")
    runs_dir = tmp_path / "runs"
    cpu = get_device_config("cpu")

    run_old = train_unet(
        _base_train_config(epochs=2),
        data_dir=data_dir,
        runs_dir=runs_dir,
        run_name="old_path",
        device_cfg=cpu,
        track=False,
        evaluate_test=False,
    )
    run_empty = train_unet(
        _base_train_config(epochs=2, extra_sources=[]),
        data_dir=data_dir,
        runs_dir=runs_dir,
        run_name="empty_extra",
        device_cfg=cpu,
        track=False,
        evaluate_test=False,
    )

    losses_old = _read_train_losses(run_old)
    losses_empty = _read_train_losses(run_empty)
    assert len(losses_old) == 2
    assert losses_empty == pytest.approx(losses_old, rel=0.0, abs=0.0)


def test_extra_sources_fraction_vendor_filter_and_slice_context(tmp_path: Path) -> None:
    extra_dir, _ = _make_fake_extra_dir(
        tmp_path / "mnms_2d",
        cases=[
            ("M001", "Philips", 2),
            ("M002", "Philips", 2),
            ("M003", "Siemens", 2),
            ("M004", "Canon", 2),
            ("M005", "GE", 2),
            ("M006", "Canon", 2),
        ],
    )

    # fraction=0.5 picks whole cases (3 of 6 -> 6 slices) deterministically for one seed.
    spec_half = ExtraSourceSpec(path=extra_dir, fraction=0.5)
    run_a = load_extra_source(spec_half, seed=42, slice_context=1)
    run_b = load_extra_source(spec_half, seed=42, slice_context=1)
    assert run_a.selected_cases == run_b.selected_cases
    assert len(run_a.selected_cases) == 3
    assert run_a.n_slices == 6
    # Verifies whole cases: each selected case contributes all 2 of its slices.
    for cid in run_a.selected_cases:
        assert sum(name.startswith(f"{cid}_") for name in run_a.filenames) == 2

    # exclude_vendors removes all Canon cases (M004, M006).
    spec_excl = ExtraSourceSpec(path=extra_dir, exclude_vendors=("Canon",))
    loaded_excl = load_extra_source(spec_excl, seed=42, slice_context=1)
    assert loaded_excl.selected_cases == ["M001", "M002", "M003", "M005"]
    assert loaded_excl.n_slices == 8

    # include_vendors keeps only Philips cases (M001, M002).
    spec_incl = ExtraSourceSpec(path=extra_dir, include_vendors=("Philips",))
    loaded_incl = load_extra_source(spec_incl, seed=42, slice_context=3)
    assert loaded_incl.selected_cases == ["M001", "M002"]
    assert loaded_incl.images.shape == (4, 3, 32, 32)


def test_extra_sources_train_lengths_weights_sampler_and_tags(tmp_path: Path) -> None:
    data_dir = _make_preprocessed_acdc_dir(tmp_path / "acdc_2d", n_train=4, n_val=2)
    extra_dir, manifest_sha = _make_fake_extra_dir(
        tmp_path / "mnms_2d",
        cases=[
            ("M001", "Philips", 2),
            ("M002", "Siemens", 2),
            ("M003", "Canon", 2),
        ],
    )

    # Weight == 1.0 keeps the standard RandomSampler (shuffle=True).
    specs_unit = parse_extra_sources(
        [{"path": str(extra_dir), "exclude_vendors": ["Canon"], "weight": 1.0}]
    )
    train_set, source_weights, extra_count = build_train_dataset(
        data_dir, specs_unit, seed=42, slice_context=1
    )
    assert len(train_set) == 4 + 4
    assert extra_count == 4
    assert source_weights is None
    loader_unit = build_train_loader(
        train_set,
        batch_size=2,
        shuffle_gen=torch.Generator().manual_seed(42),
        dl_kwargs={"num_workers": 0, "pin_memory": False},
        source_weights=source_weights,
    )
    assert isinstance(loader_unit.sampler, RandomSampler)
    assert not isinstance(loader_unit.sampler, WeightedRandomSampler)

    # Weight != 1.0 switches to WeightedRandomSampler with per-source weights.
    specs_weighted = parse_extra_sources(
        [{"path": str(extra_dir), "exclude_vendors": ["Canon"], "weight": 0.5}]
    )
    train_set_w, source_weights_w, extra_count_w = build_train_dataset(
        data_dir, specs_weighted, seed=42, slice_context=1
    )
    assert extra_count_w == 4
    assert source_weights_w is not None
    assert source_weights_w.tolist() == [1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5]
    loader_weighted = build_train_loader(
        train_set_w,
        batch_size=2,
        shuffle_gen=torch.Generator().manual_seed(42),
        dl_kwargs={"num_workers": 0, "pin_memory": False},
        source_weights=source_weights_w,
    )
    assert isinstance(loader_weighted.sampler, WeightedRandomSampler)

    # Full train_unet run checks train/val slice counts, config.yaml record, and tracker tags.
    captured_tags: dict[str, str] = {}

    class _DummyTracker:
        run_id = "dummy-run"

        def set_tags(self, tags: dict[str, Any]) -> None:
            for k, v in tags.items():
                if v is not None:
                    captured_tags[str(k)] = str(v)

        def log_params(self, params: dict[str, Any], *, flatten: bool = True) -> None:
            pass

        def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
            pass

        def log_artifact(self, local_path: Path | str, artifact_path: str | None = None) -> None:
            pass

    cfg = _base_train_config(
        epochs=1,
        extra_sources=[{"path": str(extra_dir), "exclude_vendors": ["Canon"], "weight": 0.5}],
        slice_context=3,
    )
    run_dir = train_unet(
        cfg,
        data_dir=data_dir,
        runs_dir=tmp_path / "runs",
        run_name="with_extra",
        device_cfg=get_device_config("cpu"),
        track=False,
        tracker=_DummyTracker(),  # type: ignore[arg-type]
        evaluate_test=False,
    )

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["train_slices"] == 8
    assert metrics["extra_train_slices"] == 4
    assert metrics["val_slices"] == 2

    saved_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved_cfg["data"]["extra_train_slices"] == 4
    assert saved_cfg["data"]["extra_manifest_sha256"] == manifest_sha
    parsed_extra_json = json.loads(saved_cfg["data"]["extra_sources"])
    assert len(parsed_extra_json) == 1
    assert parsed_extra_json[0]["exclude_vendors"] == ["Canon"]
    assert parsed_extra_json[0]["weight"] == 0.5

    assert captured_tags["data.extra_sources"] == saved_cfg["data"]["extra_sources"]
    assert captured_tags["data.extra_train_slices"] == "4"
    assert captured_tags["data.extra_manifest_sha256"] == manifest_sha


def test_extra_sources_n_cases_selection_and_validation(tmp_path: Path) -> None:
    extra_dir, _ = _make_fake_extra_dir(
        tmp_path / "mnms_2d",
        cases=[(f"C{i:03d}", "Canon", 1) for i in range(6)] + [("P001", "Philips", 1)],
    )
    spec = ExtraSourceSpec(path=extra_dir, include_vendors=("Canon",), n_cases=3)
    a = load_extra_source(spec, seed=42, slice_context=1)
    b = load_extra_source(spec, seed=42, slice_context=1)
    assert len(a.selected_cases) == 3 and a.selected_cases == b.selected_cases
    assert all(c.startswith("C") for c in a.selected_cases)
    big = ExtraSourceSpec(path=extra_dir, include_vendors=("Canon",), n_cases=50)
    assert len(load_extra_source(big, seed=42).selected_cases) == 6

    specs = parse_extra_sources([{"path": str(extra_dir), "n_cases": 4}])
    assert specs[0].n_cases == 4
    for bad in (0, -1, True, 2.5):
        with pytest.raises(ValueError):
            parse_extra_sources([{"path": str(extra_dir), "n_cases": bad}])
    with pytest.raises(ValueError):
        parse_extra_sources([{"path": str(extra_dir), "n_cases": 2, "fraction": 0.5}])


def test_train_writes_extra_cases_json_and_eval_excludes(tmp_path: Path) -> None:
    from cmr.analysis.eval_extra import evaluate_extra_source

    data_dir = _make_preprocessed_acdc_dir(tmp_path / "acdc_2d", n_train=4, n_val=2)
    extra_dir, _ = _make_fake_extra_dir(
        tmp_path / "mnms_2d",
        cases=[("P001", "Philips", 2)] + [(f"C{i:03d}", "Canon", 2) for i in range(5)],
    )
    cfg = _base_train_config(
        epochs=1,
        extra_sources=[
            {"path": str(extra_dir), "exclude_vendors": ["Canon"]},
            {"path": str(extra_dir), "include_vendors": ["Canon"], "n_cases": 2},
        ],
    )
    run_dir = train_unet(
        cfg, data_dir=data_dir, runs_dir=tmp_path / "runs", run_name="fs",
        device_cfg=get_device_config("cpu"), track=False, evaluate_test=False,
    )
    data = json.loads((run_dir / "extra_cases.json").read_text(encoding="utf-8"))
    assert data["sources"][0]["case_ids"] == ["P001"]
    used = data["sources"][1]["case_ids"]
    assert len(used) == 2 and all(c.startswith("C") for c in used)

    ckpt = tmp_path / "m.pt"
    from cmr.seg.model import UNet
    model = UNet(n_channels=1, n_classes=4, init_features=4)
    torch.save({"epoch": 1, "model_state_dict": model.state_dict(),
                "config": {"in_channels": 1, "num_classes": 4, "init_features": 4}}, ckpt)
    for src in (run_dir, run_dir / "extra_cases.json"):
        res = evaluate_extra_source(ckpt, extra_dir, vendors=["Canon"], out_dir=tmp_path / "out",
                                    device="cpu", exclude_cases_from=src)
        assert res["n_excluded_cases"] == 2 and res["n_evaluated_cases"] == 3 and res["n_cases"] == 3
        rows = (tmp_path / "out" / "per_case.csv").read_text().splitlines()[1:]
        assert not set(used) & {r.split(",")[0] for r in rows}
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["n_excluded_cases"] == 2


def test_extra_sources_n_cases_nesting(tmp_path: Path) -> None:
    extra_dir, _ = _make_fake_extra_dir(tmp_path / "m", cases=[(f"C{i:03d}", "Canon", 1) for i in range(8)])
    small = load_extra_source(ExtraSourceSpec(path=extra_dir, n_cases=2), seed=42).selected_cases
    large = load_extra_source(ExtraSourceSpec(path=extra_dir, n_cases=4), seed=42).selected_cases
    assert set(small) <= set(large)


@pytest.mark.parametrize("kind", ["missing", "bad_json", "empty_obj", "empty_ids", "list_top", "no_overlap"])
def test_eval_exclude_cases_from_bad_input_raises(tmp_path: Path, kind: str) -> None:
    from cmr.analysis.eval_extra import evaluate_extra_source
    from cmr.seg.model import UNet

    extra_dir, _ = _make_fake_extra_dir(
        tmp_path / "m", cases=[("P001", "Philips", 1), ("C001", "Canon", 1), ("C002", "Canon", 1)]
    )
    f = tmp_path / "extra_cases.json"
    payloads = {
        "bad_json": "{not json",
        "empty_obj": "{}",
        "empty_ids": json.dumps({"sources": [{"index": 0, "case_ids": []}]}),
        "list_top": "[]",
        "no_overlap": json.dumps({"sources": [{"index": 0, "case_ids": ["P001"]}]}),
    }
    if kind != "missing":
        f.write_text(payloads[kind], encoding="utf-8")
    ckpt = tmp_path / "m.pt"
    model = UNet(n_channels=1, n_classes=4, init_features=4)
    torch.save({"epoch": 1, "model_state_dict": model.state_dict(),
                "config": {"in_channels": 1, "num_classes": 4, "init_features": 4}}, ckpt)
    with pytest.raises(ValueError):
        evaluate_extra_source(ckpt, extra_dir, vendors=["Canon"], out_dir=tmp_path / "o",
                              device="cpu", exclude_cases_from=f)
