"""Unit tests for cmr.viz.figures, cmr.pipeline, and cmr.cli on synthetic data."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch

from cmr.cli import build_parser, main as cli_main
from cmr.clinical.metrics import CLASSES
from cmr.disease.classifier import DiseaseClassifier, save_classifier
from cmr.pipeline import evaluate_cohort, fit_classifier_pipeline, predict_case
from cmr.seg.model import UNet
from cmr.utils.device import get_device_config
from cmr.viz.figures import (
    plot_bullseye,
    plot_clinical_agreement,
    plot_confusion_matrix,
    plot_mask_overlay,
    plot_training_curves,
)


def _create_synthetic_acdc_patient(parent: Path, pid: str, group: str = "NOR") -> tuple[Path, np.ndarray, np.ndarray]:
    pdir = parent / pid
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "Info.cfg").write_text(
        f"ED: 1\nES: 2\nGroup: {group}\nHeight: 175.0\nNbFrame: 10\nWeight: 70.0\n",
        encoding="utf-8",
    )
    ed = np.zeros((64, 64, 6), dtype=np.uint8)
    es = np.zeros((64, 64, 6), dtype=np.uint8)
    ii, jj = np.indices((64, 64))
    for k in range(6):
        lv_r = 7.0 + 0.8 * k
        myo_r = lv_r + 5.0
        dist_lv = np.hypot(ii - 32.0, jj - 32.0)
        dist_rv = np.hypot(ii - (32.0 + myo_r + 2.5), jj - 32.0)

        sl_ed = np.zeros((64, 64), dtype=np.uint8)
        sl_ed[dist_rv <= 9.0] = 1
        sl_ed[dist_lv <= myo_r] = 2
        sl_ed[dist_lv <= lv_r] = 3
        ed[:, :, k] = sl_ed

        sl_es = np.zeros((64, 64), dtype=np.uint8)
        sl_es[dist_rv <= 7.0] = 1
        sl_es[dist_lv <= lv_r * 0.72 + 7.5] = 2
        sl_es[dist_lv <= lv_r * 0.72] = 3
        es[:, :, k] = sl_es

    affine = np.diag([1.0, 1.0, 8.0, 1.0])
    for frame, mask in ((1, ed), (2, es)):
        img_data = mask.astype(np.float32) * 50.0 + 10.0
        img_nii = nib.Nifti1Image(img_data, affine)
        img_nii.header.set_xyzt_units("mm")
        mask_nii = nib.Nifti1Image(mask, affine)
        mask_nii.header.set_xyzt_units("mm")
        nib.save(img_nii, str(pdir / f"{pid}_frame{frame:02d}.nii.gz"))
        nib.save(mask_nii, str(pdir / f"{pid}_frame{frame:02d}_gt.nii.gz"))
    return pdir, ed, es


def _create_box_acdc_patient(
    parent: Path,
    pid: str,
    group: str,
    dims: tuple[int, int, int, int, int],
    height_cm: float,
    weight_kg: float,
) -> Path:
    """Creates a tiny 20x20x2 synthetic ACDC patient with disjoint LV/MYO/RV boxes."""
    lv_ed_w, lv_es_w, rv_ed_w, rv_es_w, myo_w = dims
    pdir = parent / pid
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "Info.cfg").write_text(
        f"ED: 1\nES: 2\nGroup: {group}\nHeight: {height_cm:.1f}\nNbFrame: 10\nWeight: {weight_kg:.1f}\n",
        encoding="utf-8",
    )
    ed = np.zeros((20, 20, 2), dtype=np.uint8)
    es = np.zeros((20, 20, 2), dtype=np.uint8)
    ed[0:lv_ed_w, 0:6, :] = 3
    es[0:lv_es_w, 0:6, :] = 3
    ed[10 : 10 + myo_w, 0:6, :] = 2
    es[10 : 10 + myo_w, 0:6, :] = 2
    ed[0:rv_ed_w, 8:14, :] = 1
    es[0:rv_es_w, 8:14, :] = 1

    affine = np.diag([2.0, 2.0, 10.0, 1.0])
    for frame, mask in ((1, ed), (2, es)):
        img_nii = nib.Nifti1Image(mask.astype(np.float32) * 30.0 + 5.0, affine)
        img_nii.header.set_xyzt_units("mm")
        mask_nii = nib.Nifti1Image(mask, affine)
        mask_nii.header.set_xyzt_units("mm")
        nib.save(img_nii, str(pdir / f"{pid}_frame{frame:02d}.nii.gz"))
        nib.save(mask_nii, str(pdir / f"{pid}_frame{frame:02d}_gt.nii.gz"))
    return pdir


def _save_tiny_checkpoint(path: Path) -> Path:
    model = UNet(n_channels=1, n_classes=4, init_features=4)
    torch.save(
        {
            "epoch": 1,
            "best_dice": 0.5,
            "model_state_dict": model.state_dict(),
            "config": {"in_channels": 1, "num_classes": 4, "init_features": 4},
        },
        path,
    )
    return path


def _make_synthetic_classifier(seed: int = 42) -> DiseaseClassifier:
    rng = np.random.default_rng(seed)
    centers = np.array(
        [
            [75, 28, 63, 80, 32, 60, 65, 1.05, 1.15, 0.85, 2.2],
            [105, 68, 35, 85, 36, 58, 72, 0.80, 0.55, 0.65, 1.0],
            [145, 105, 28, 110, 60, 45, 80, 0.76, 0.57, 0.52, 0.72],
            [70, 22, 69, 75, 28, 63, 135, 1.07, 1.27, 1.85, 5.8],
            [82, 34, 58, 150, 98, 35, 70, 1.82, 2.88, 0.80, 1.9],
        ],
        dtype=float,
    )
    X_parts, y_parts = [], []
    for label, center in zip(CLASSES, centers):
        X_parts.append(center + rng.normal(0.0, 2.0, size=(5, 11)))
        y_parts.extend([label] * 5)
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    pipe.fit(np.vstack(X_parts), y_parts)
    return DiseaseClassifier(estimator=pipe, kind="lr", params={"C": 1.0})


class _FixedPredictor:
    """Deterministic stub predictor returning pre-set native-grid masks in sequence."""

    def __init__(self, masks: list[np.ndarray]) -> None:
        self._masks = masks
        self._idx = 0

    def predict(self, image: np.ndarray, spacing) -> tuple[np.ndarray, dict]:
        mask = self._masks[self._idx % len(self._masks)]
        self._idx += 1
        return mask.copy(), {"original_shape": list(image.shape)}


def test_all_viz_figures_write_pngs(tmp_path: Path) -> None:
    aha_rows = [
        {"segment_id": s, "thickness_ED_median_mm": 8.0 + 0.2 * s} for s in range(1, 17)
    ] + [{"segment_id": 17, "thickness_ED_median_mm": None}]
    p1 = plot_bullseye(aha_rows, "thickness_ED_median_mm", tmp_path / "bull.png", "Test bullseye")
    assert p1.stat().st_size > 0

    img = np.random.default_rng(0).normal(0, 1, size=(32, 32, 4)).astype(np.float32)
    mask = np.zeros((32, 32, 4), dtype=np.uint8)
    mask[10:20, 10:20, 2] = 3
    p2 = plot_mask_overlay(img, mask, img, mask, tmp_path / "overlay.png")
    assert p2.stat().st_size > 0

    hist = {
        "epoch": np.array([1.0, 2.0]),
        "train_loss": np.array([1.2, 0.8]),
        "val_loss": np.array([1.3, 0.9]),
        "train_dice": np.array([0.5, 0.7]),
        "val_dice": np.array([0.45, 0.68]),
        "train_miou": np.array([0.4, 0.6]),
        "val_miou": np.array([0.38, 0.55]),
        "train_pa": np.array([0.9, 0.95]),
        "val_pa": np.array([0.89, 0.94]),
    }
    p3 = plot_training_curves(hist, tmp_path / "curves.png", best_epoch=2)
    assert p3.stat().st_size > 0

    cm = np.eye(5, dtype=int)
    p4 = plot_confusion_matrix(cm, CLASSES, tmp_path / "confusion.png", gt_cm=cm)
    assert p4.stat().st_size > 0

    paired = {
        k: {
            "mae": 1.0,
            "bias": 0.2,
            "loa95": [-1.5, 1.9],
            "patient_errors": [{"case_id": "p1", "gt": 50.0, "prediction": 51.0, "signed_error": 1.0}],
        }
        for k in ("lv_edv_ml", "rv_edv_ml", "lv_ef_pct", "rv_ef_pct")
    }
    p5 = plot_clinical_agreement(paired, tmp_path / "agreement.png")
    assert p5.stat().st_size > 0


def test_predict_case_and_evaluate_cohort_with_classifier(tmp_path: Path) -> None:
    acdc_dir = tmp_path / "ACDC"
    pdir, ed_mask, es_mask = _create_synthetic_acdc_patient(acdc_dir / "testing", "patient101", group="NOR")
    clf_path = save_classifier(_make_synthetic_classifier(), tmp_path / "clf.joblib")
    cpu_cfg = get_device_config("cpu")

    case_out = tmp_path / "cases" / "patient101"
    payload = predict_case(
        pdir,
        predictor=_FixedPredictor([ed_mask, es_mask]),
        classifier_path=clf_path,
        out_dir=case_out,
        device_cfg=cpu_cfg,
    )
    expected_case_files = {
        "case.json",
        "clinical_metrics.csv",
        "disease_candidates.csv",
        "aha17.png",
        "mask_overlay.png",
        "mask.nii.gz",
    }
    assert {p.name for p in case_out.iterdir()} == expected_case_files
    case_json = json.loads((case_out / "case.json").read_text(encoding="utf-8"))
    assert case_json["case_id"] == "patient101"
    assert case_json["aha17"][-1]["segment_id"] == 17
    assert case_json["aha17"][-1]["status"] == "unavailable"
    assert payload["disease_candidates"]["decision_status"] == "review_required"
    assert payload["disease_candidates"]["predicted_label"] is None
    assert payload["disease_candidates"]["top_candidate"] in CLASSES
    assert abs(sum(payload["disease_candidates"]["class_scores"].values()) - 1.0) < 1e-6

    with (case_out / "disease_candidates.csv").open(encoding="utf-8") as f:
        dis_rows = list(csv.DictReader(f))
    assert len(dis_rows) == 1
    assert dis_rows[0]["top_candidate"] in CLASSES
    assert dis_rows[0]["predicted_label"] == ""

    eval_out = tmp_path / "eval" / "smoke"
    summary = evaluate_cohort(
        acdc_dir,
        predictor=_FixedPredictor([ed_mask, es_mask]),
        classifier_path=clf_path,
        out_dir=eval_out,
        split="testing",
        device_cfg=cpu_cfg,
    )
    assert {p.name for p in eval_out.iterdir()} == {
        "clinical_metrics.csv",
        "clinical_summary.csv",
        "disease_candidates.csv",
        "segmentation_metrics.csv",
        "segmentation_summary.csv",
        "aha_segment_summary.csv",
        "summary.json",
        "figures",
    }
    assert (eval_out / "figures" / "aha17_patient101.png").is_file()
    assert (eval_out / "figures" / "mask_comparison_patient101.png").is_file()
    assert (eval_out / "figures" / "confusion.png").is_file()
    assert (eval_out / "figures" / "agreement.png").is_file()
    assert summary["n_patients"] == 1
    assert summary["disease"]["gt"]["scored_patients"] == 1
    assert summary["disease"]["unet"]["scored_patients"] == 1
    seg = summary["segmentation"]
    assert seg["per_volume_mean_dice"] == pytest.approx(1.0)
    assert seg["per_volume_dice"]["LV"] == pytest.approx(1.0)
    assert seg["global_dice"]["mean"] == pytest.approx(1.0)
    assert "global_dice" in seg["dice_definitions"]


def test_evaluate_cohort_global_dice_known_value(tmp_path: Path) -> None:
    acdc_dir = tmp_path / "ACDC"
    pdir = acdc_dir / "testing" / "patient101"
    pdir.mkdir(parents=True)
    (pdir / "Info.cfg").write_text(
        "ED: 1\nES: 2\nGroup: NOR\nHeight: 170.0\nNbFrame: 10\nWeight: 70.0\n",
        encoding="utf-8",
    )
    # Volume 1 (ED): RV TP=2, FP=2, FN=2 (Dice=0.5); MYO TP=4; LV TP=4
    gt1 = np.zeros((8, 8, 2), dtype=np.uint8)
    pred1 = np.zeros((8, 8, 2), dtype=np.uint8)
    gt1[0, 0:4, 0] = 1
    pred1[0, 2:4, 0] = 1
    pred1[1, 0:2, 0] = 1
    gt1[2, 0:4, 0] = 2
    pred1[2, 0:4, 0] = 2
    gt1[3, 0:4, 0] = 3
    pred1[3, 0:4, 0] = 3

    # Volume 2 (ES): RV TP=12, FP=0, FN=0 (Dice=1.0); MYO TP=2, FN=2 (Dice=2/3); LV TP=2 (Dice=1.0)
    gt2 = np.zeros((8, 8, 2), dtype=np.uint8)
    pred2 = np.zeros((8, 8, 2), dtype=np.uint8)
    gt2[0:3, 0:4, 1] = 1
    pred2[0:3, 0:4, 1] = 1
    gt2[2, 0:4, 0] = 2
    pred2[2, 0:2, 0] = 2
    gt2[3, 0:2, 0] = 3
    pred2[3, 0:2, 0] = 3

    affine = np.diag([1.0, 1.0, 8.0, 1.0])
    for frame, mask in ((1, gt1), (2, gt2)):
        for suffix, data in (("", mask.astype(np.float32) * 10.0), ("_gt", mask)):
            nii = nib.Nifti1Image(data, affine)
            nii.header.set_xyzt_units("mm")
            nib.save(nii, str(pdir / f"patient101_frame{frame:02d}{suffix}.nii.gz"))

    summary = evaluate_cohort(
        acdc_dir,
        predictor=_FixedPredictor([pred1, pred2]),
        out_dir=tmp_path / "eval_global",
        split="testing",
        device_cfg=get_device_config("cpu"),
    )
    seg = summary["segmentation"]
    # RV: per-volume mean = (0.5 + 1.0) / 2 = 0.75; global = 2*(2+12) / (28+2+2) = 28/32 = 0.875
    assert seg["per_volume_dice"]["RV"] == pytest.approx(0.75)
    assert seg["global_dice"]["RV"] == pytest.approx(28.0 / 32.0)
    assert seg["global_dice"]["MYO"] == pytest.approx(12.0 / 14.0)
    assert seg["global_dice"]["LV"] == pytest.approx(1.0)
    assert seg["global_dice"]["mean"] == pytest.approx((28.0 / 32.0 + 12.0 / 14.0 + 1.0) / 3.0)


def test_fit_classifier_pipeline_smoke(tmp_path: Path) -> None:
    acdc_dir = tmp_path / "ACDC"
    class_dims = {
        "NOR": (6, 2, 6, 2, 3),
        "MINF": (8, 6, 6, 2, 3),
        "DCM": (10, 8, 8, 5, 3),
        "HCM": (5, 2, 5, 2, 7),
        "RV": (6, 2, 10, 7, 3),
    }
    pid_num = 1
    for group, dims in class_dims.items():
        for j in range(6):
            _create_box_acdc_patient(
                acdc_dir / "training",
                f"patient{pid_num:03d}",
                group,
                dims,
                height_cm=165.0 + 2.0 * j,
                weight_kg=62.0 + 3.0 * j,
            )
            pid_num += 1
        _create_box_acdc_patient(
            acdc_dir / "testing",
            f"patient{pid_num + 100:03d}",
            group,
            dims,
            height_cm=172.0,
            weight_kg=70.0,
        )

    out_clf = tmp_path / "checkpoints" / "disease.joblib"
    result = fit_classifier_pipeline(
        acdc_dir,
        out_path=out_clf,
        seed=42,
        outer_folds=3,
        inner_folds=2,
        evaluate_test=True,
    )
    assert out_clf.is_file()
    assert result["selected_kind"] in ("lr", "rf")
    assert result["oof_evaluation"]["all_attempted"] == 30
    assert result["test_gt_evaluation"]["all_attempted"] == 5

    # Without overwrite=True, re-fitting onto an existing file must raise FileExistsError.
    with pytest.raises(FileExistsError):
        fit_classifier_pipeline(
            acdc_dir,
            out_path=out_clf,
            seed=42,
            outer_folds=3,
            inner_folds=2,
            evaluate_test=False,
        )
    with pytest.raises(FileExistsError):
        cli_main(
            [
                "fit-classifier",
                "--acdc-dir",
                str(acdc_dir),
                "--out",
                str(out_clf),
                "--outer-folds",
                "3",
                "--inner-folds",
                "2",
                "--no-eval-test",
            ]
        )

    # With overwrite=True it succeeds atomically.
    fit_classifier_pipeline(
        acdc_dir,
        out_path=out_clf,
        seed=42,
        outer_folds=3,
        inner_folds=2,
        evaluate_test=False,
        overwrite=True,
    )

    with pytest.raises(FileNotFoundError):
        fit_classifier_pipeline(
            acdc_dir,
            out_path=tmp_path / "checkpoints" / "other.joblib",
            outer_folds=3,
            inner_folds=2,
            checkpoint_path=tmp_path / "missing.pt",
        )


def test_evaluate_leaves_no_output_on_error_and_checks_grid(tmp_path: Path) -> None:
    acdc_dir = tmp_path / "ACDC"
    pdir, _, _ = _create_synthetic_acdc_patient(acdc_dir / "testing", "patient101", group="NOR")
    eval_parent = tmp_path / "eval_runs"
    eval_out = eval_parent / "should_not_exist"

    class _BoomPredictor:
        def predict(self, image: np.ndarray, spacing):
            raise RuntimeError("injected evaluation failure")

    with pytest.raises(RuntimeError, match="injected evaluation failure"):
        evaluate_cohort(
            acdc_dir,
            predictor=_BoomPredictor(),
            out_dir=eval_out,
            split="testing",
            device_cfg=get_device_config("cpu"),
        )
    assert not eval_out.exists()
    assert list(eval_parent.iterdir()) == []

    # Corrupt ES affine so grid check fails BEFORE inference is ever called.
    es_path = pdir / "patient101_frame02.nii.gz"
    es_img = nib.load(str(es_path))
    bad_es = nib.Nifti1Image(np.asarray(es_img.dataobj), np.diag([2.0, 2.0, 8.0, 1.0]))
    bad_es.header.set_xyzt_units("mm")
    nib.save(bad_es, str(es_path))

    called = False

    class _NeverCalledPredictor:
        def predict(self, image: np.ndarray, spacing):
            nonlocal called
            called = True
            return np.zeros(image.shape, dtype=np.uint8), {}

    with pytest.raises(ValueError, match="Affine mismatch"):
        evaluate_cohort(
            acdc_dir,
            predictor=_NeverCalledPredictor(),
            out_dir=eval_out,
            split="testing",
            device_cfg=get_device_config("cpu"),
        )
    assert called is False
    assert not eval_out.exists()
    assert list(eval_parent.iterdir()) == []


def test_cli_rejects_path_traversal_names(tmp_path: Path) -> None:
    acdc_dir = tmp_path / "ACDC"
    _create_synthetic_acdc_patient(acdc_dir / "testing", "patient101", group="NOR")
    ckpt = _save_tiny_checkpoint(tmp_path / "tiny.pt")

    with pytest.raises(ValueError, match="eval name"):
        cli_main(
            [
                "evaluate",
                "--acdc-dir",
                str(acdc_dir),
                "--checkpoint",
                str(ckpt),
                "--name",
                "../escape",
                "--device",
                "cpu",
            ]
        )

    with pytest.raises(ValueError, match="Invalid patient ID"):
        cli_main(
            [
                "predict",
                "../patient101",
                "--acdc-dir",
                str(acdc_dir),
                "--checkpoint",
                str(ckpt),
                "--device",
                "cpu",
            ]
        )

    # Unsafe patient directory name must be rejected by predict_case.
    bad_dir, ed_mask, es_mask = _create_synthetic_acdc_patient(tmp_path, "patient.bad", group="NOR")
    with pytest.raises(ValueError, match="case name"):
        predict_case(
            bad_dir,
            predictor=_FixedPredictor([ed_mask, es_mask]),
            out_dir=tmp_path / "out_bad",
            device_cfg=get_device_config("cpu"),
        )


def test_cli_parser_predict_and_missing_explicit_paths(tmp_path: Path) -> None:
    parser = build_parser()
    parsed = parser.parse_args(["train", "--epochs", "1", "--limit", "8"])
    assert parsed.command == "train"
    assert parsed.epochs == 1
    assert parsed.limit == 8

    acdc_dir = tmp_path / "ACDC"
    pdir, _, _ = _create_synthetic_acdc_patient(acdc_dir / "testing", "patient101")
    ckpt = _save_tiny_checkpoint(tmp_path / "tiny.pt")
    out_dir = tmp_path / "cli_case"
    rc = cli_main(
        ["predict", str(pdir), "--checkpoint", str(ckpt), "--out-dir", str(out_dir), "--device", "cpu"]
    )
    assert rc == 0
    assert (out_dir / "case.json").is_file()

    # Explicit missing --checkpoint or --classifier must raise FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        cli_main(["predict", str(pdir), "--checkpoint", str(tmp_path / "nope.pt"), "--out-dir", str(out_dir)])
    with pytest.raises(FileNotFoundError):
        cli_main(
            [
                "predict",
                str(pdir),
                "--checkpoint",
                str(ckpt),
                "--classifier",
                str(tmp_path / "nope.joblib"),
                "--out-dir",
                str(out_dir),
            ]
        )
    with pytest.raises(FileNotFoundError):
        cli_main(
            [
                "evaluate",
                "--acdc-dir",
                str(acdc_dir),
                "--checkpoint",
                str(ckpt),
                "--classifier",
                str(tmp_path / "nope.joblib"),
                "--out-dir",
                str(tmp_path / "eval_bad"),
            ]
        )
    with pytest.raises(FileNotFoundError):
        cli_main(
            [
                "fit-classifier",
                "--acdc-dir",
                str(acdc_dir),
                "--checkpoint",
                str(tmp_path / "nope.pt"),
            ]
        )
