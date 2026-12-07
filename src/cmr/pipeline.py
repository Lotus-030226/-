"""End-to-end CMR pipelines: predict_case(), evaluate_cohort(), and fit_classifier_pipeline()."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import torch

from cmr.aha.config import AHAConfig
from cmr.aha.metrics import (
    SEGMENT_17_REASON,
    SEGMENT_LEVEL,
    SEGMENT_NAMES,
    thickness_columns,
    thickness_stat_from_config,
)
from cmr.aha.run import run_aha
from cmr.paths import PROJECT_ROOT, SAFE_NAME_RE, tracking_root, validate_safe_name
from cmr.clinical.metrics import (
    ALL_FEATURES,
    CLASSES,
    G11_FEATURES,
    feature_values_dict,
    measure_global,
    paired_metric_errors,
    summarize_regional,
)
from cmr.data.acdc import (
    discover_patients,
    find_patient_dir,
    get_phase_paths,
    load_nifti_volume,
    read_patient_group,
    read_patient_metadata,
    save_nifti_mask,
)
from cmr.data.dicom_io import CineVolume, mirror_needed
from cmr.data.phase_select import (
    PhaseChoice,
    apply_transform,
    choose_ed_es,
    choose_orientation,
    lv_cavity_volumes_ml,
    predict_all_phases,
    transform_name,
    transform_spacing,
)
from cmr.data.volume_loader import load_cine
from cmr.disease.classifier import (
    DiseaseClassifier,
    evaluate_predictions,
    load_classifier,
    nested_cv_fit,
    save_classifier,
)
from cmr.seg.infer import UNetPredictor
from cmr.seg.metrics import (
    finalize_global_counts,
    finalize_global_dice,
    init_global_counts,
    update_global_counts,
    volume_segmentation_metrics,
)
from cmr.tracking import SafeTracker, collect_environment_tags, resolve_model_uri, sha256_file
from cmr.utils.device import DeviceConfig, clear_cache, get_device_config
from cmr.viz.figures import (
    plot_bullseye,
    plot_clinical_agreement,
    plot_confusion_matrix,
    plot_mask_overlay,
)


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.floating):
        v = float(value)
        return None if not math.isfinite(v) else v
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return _sanitize_json(value.tolist())
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_sanitize_json(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean = {
                k: ("" if v is None else v)
                for k, v in row.items()
                if k in fieldnames
            }
            writer.writerow(clean)
    return path


def _aha_config_from_dict(cfg: dict[str, Any] | None) -> tuple[AHAConfig, float, float]:
    aha_dict = (cfg or {}).get("aha", {})
    aha_cfg = AHAConfig(
        min_lv_area_mm2=float(aha_dict.get("min_lv_area_mm2", 25.0)),
        min_myo_area_mm2=float(aha_dict.get("min_myo_area_mm2", 25.0)),
        min_myo_enclosure_ratio=float(aha_dict.get("min_myo_enclosure_ratio", 0.80)),
        rvip_max_contact_distance_mm=float(aha_dict.get("rvip_max_contact_distance_mm", 3.0)),
        rvip_min_confidence=float(aha_dict.get("rvip_min_confidence", 0.60)),
        rvip_max_inter_slice_angle_jump_deg=float(
            aha_dict.get("rvip_max_inter_slice_angle_jump_deg", 35.0)
        ),
        rvip_smoothing_radius=int(aha_dict.get("rvip_smoothing_radius", 1)),
        apical_max=float(aha_dict.get("apical_max", 1.0 / 3.0)),
        mid_max=float(aha_dict.get("mid_max", 2.0 / 3.0)),
        min_segment_samples=int(aha_dict.get("min_segment_samples", 3)),
    )
    step_mm = float(aha_dict.get("laplace_step_mm", 0.1))
    max_length_mm = float(aha_dict.get("laplace_max_length_mm", 50.0))
    return aha_cfg, step_mm, max_length_mm


def _measure_case_from_masks(
    case_id: str,
    ed_mask: np.ndarray,
    es_mask: np.ndarray,
    affine: np.ndarray,
    *,
    height_cm: float | None,
    weight_kg: float | None,
    source: str,
    aha_cfg: AHAConfig,
    step_mm: float,
    max_length_mm: float,
    compute_aha: bool = True,
) -> dict[str, Any]:
    global_metrics = measure_global(
        ed_mask,
        es_mask,
        affine,
        height_cm=height_cm,
        weight_kg=weight_kg,
        coverage_complete=False,
    )
    if compute_aha:
        aha_result = run_aha(
            ed_mask,
            es_mask,
            affine,
            case_id=case_id,
            source=source,
            config=aha_cfg,
            step_mm=step_mm,
            max_length_mm=max_length_mm,
        )
        regional_metrics = summarize_regional(aha_result["rows"], aha_result["local_ed_samples"])
        if aha_result["qc_status"] == "warn":
            for item in regional_metrics.values():
                if item["value"] is not None:
                    item["status"] = "warn"
                    item["reason"] = "case_AHA_QC_warning"
    else:
        aha_result = None
        regional_metrics = {}

    features = {**global_metrics, **regional_metrics}
    lv_ef_status = global_metrics["lv_ef_pct"]["status"]
    rv_ef_status = global_metrics["rv_ef_pct"]["status"]
    measurement_qc = "fail" if ("fail" in (lv_ef_status, rv_ef_status)) else "warn"

    return {
        "case_id": case_id,
        "source": source,
        "features": features,
        "measurement_qc": measurement_qc,
        "aha_qc": aha_result["qc_status"] if aha_result is not None else "unavailable",
        "aha_rows": aha_result["rows"] if aha_result is not None else [],
        "aha_result": aha_result,
    }


@dataclass
class _CaseInput:
    """Everything the output writer needs for one case, from ACDC or from cine input."""

    case_id: str
    ed_data: np.ndarray
    es_data: np.ndarray
    ed_pred: np.ndarray
    es_pred: np.ndarray
    affine: np.ndarray
    header: Any
    spacing_mm: tuple[float, float, float]
    grid_policy: str
    height_cm: float | None
    weight_kg: float | None
    ed_frame: int
    es_frame: int | None
    extra_metadata: dict[str, Any]
    extra_qc: dict[str, Any] = field(default_factory=dict)


@dataclass
class CineAnalysis:
    """Result of loading a cine input and running the model on all its phases.

    data and masks have shape (i, j, k, t) after the in-plane transform. Phase indices are 0-based.
    """

    volume: CineVolume
    data: np.ndarray
    masks: np.ndarray
    spacing_mm: tuple[float, float, float]
    transform: tuple[bool, bool, bool]
    orientation_scores: list[dict[str, Any]]
    choice: PhaseChoice
    handedness: dict[str, Any] = field(default_factory=dict)

    def to_case_input(self, *, height_cm: float | None, weight_kg: float | None) -> _CaseInput:
        ed = self.choice.ed
        es = self.choice.es
        # One phase only: ES stays empty. An empty ES mask gives empty (never zero) ES metrics.
        es_mask = self.masks[..., es] if es is not None else np.zeros_like(self.masks[..., ed])
        es_data = self.data[..., es] if es is not None else self.data[..., ed]
        vol = self.volume
        extra = {
            "source_kind": vol.source_kind,
            "n_phases": int(self.data.shape[3]),
            "n_slices": int(self.data.shape[2]),
            "phase_choice": {
                "source": self.choice.source,
                "reliable": self.choice.reliable,
                "es_ed_lv_volume_ratio": self.choice.es_ed_ratio,
                "reason": self.choice.reason,
            },
            "orientation": {
                "applied_transform": transform_name(self.transform),
                "guard_ran": bool(self.orientation_scores),
                "handedness": self.handedness,
                "scores": self.orientation_scores,
            },
            "series": {k: v for k, v in vol.series_summary.items() if k != "series_key"},
            "warnings": list(vol.warnings),
        }
        return _CaseInput(
            case_id=vol.case_id,
            ed_data=self.data[..., ed],
            es_data=es_data,
            ed_pred=self.masks[..., ed],
            es_pred=es_mask,
            affine=np.diag([-self.spacing_mm[0], -self.spacing_mm[1], self.spacing_mm[2], 1.0])
            if vol.source_kind == "dicom"
            else self.volume.affine,
            header=None,
            spacing_mm=self.spacing_mm,
            grid_policy="dicom_header_spacing" if vol.source_kind == "dicom" else vol.series_summary.get("grid_policy", "nifti"),
            height_cm=height_cm,
            weight_kg=weight_kg,
            ed_frame=ed + 1,
            es_frame=None if es is None else es + 1,
            extra_metadata=extra,
            extra_qc=(
                {}
                if self.handedness.get("decided_by") == "header"
                else {
                    "aha_orientation": "unverified",
                    "aha_orientation_reason": self.handedness.get("reason", "orientation_not_checked"),
                }
            ),
        )


def analyze_cine(
    path: Path | str,
    predictor: UNetPredictor,
    *,
    series_uid: str | None = None,
    ed_frame: int | None = None,
    es_frame: int | None = None,
    case_id: str | None = None,
    orientation_guard: str = "auto",
    strict_phases: bool = True,
) -> CineAnalysis:
    """Loads cine input, fixes the in-plane orientation, predicts all phases, and chooses ED and ES.

    ed_frame and es_frame are 1-based hints. orientation_guard is "auto" (on for DICOM, off for
    NIfTI), "on", or "off".
    """
    if orientation_guard not in ("auto", "on", "off"):
        raise ValueError("orientation_guard must be auto, on, or off")
    vol = load_cine(path, series=series_uid, predictor=predictor, case_id=case_id)
    use_guard = orientation_guard == "on" or (orientation_guard == "auto" and vol.source_kind == "dicom")
    transform = (False, False, False)
    scores: list[dict[str, Any]] = []
    n_dot_apex = vol.series_summary.get("n_dot_apex") if vol.source_kind == "dicom" else None
    mirror = mirror_needed(n_dot_apex)
    handedness: dict[str, Any] = {"n_dot_apex": None if n_dot_apex is None else round(float(n_dot_apex), 3)}
    if not use_guard:
        handedness.update(decided_by="none", reason="orientation_guard_off_or_no_header")
    elif mirror is None:
        handedness.update(
            decided_by="model_only",
            reason="header_cannot_decide_mirror" if vol.source_kind == "dicom" else "no_dicom_header",
        )
    else:
        handedness.update(decided_by="header", mirror_applied=bool(mirror))
    if use_guard:
        transform, all_scores = choose_orientation(predictor, vol.data, vol.spacing_mm, mirror)
        scores = [s.to_dict() for s in all_scores]
    data = apply_transform(vol.data, transform)
    spacing = transform_spacing(vol.spacing_mm, transform)
    masks = predict_all_phases(predictor, data, spacing)
    volumes = lv_cavity_volumes_ml(masks, spacing)
    choice = choose_ed_es(
        volumes,
        ed=None if ed_frame is None else ed_frame - 1,
        es=None if es_frame is None else es_frame - 1,
        strict=strict_phases,
    )
    return CineAnalysis(vol, data, masks, spacing, transform, scores, choice, handedness)


def _resolve_predictor(
    predictor: UNetPredictor | None,
    checkpoint_path: Path | str | None,
    cfg_device: DeviceConfig,
    batch_size: int,
) -> UNetPredictor:
    resolved_ckpt = checkpoint_path
    if predictor is None and checkpoint_path is not None:
        resolved_ckpt, _ = resolve_model_uri(
            checkpoint_path,
            local_root=tracking_root(),
            filename_suffixes=(".pt", ".pth", ".ckpt"),
        )
    return predictor or UNetPredictor(checkpoint=resolved_ckpt, device_cfg=cfg_device, batch_size=batch_size)


def is_acdc_case(case_ref: str | Path, acdc_dir: Path | str | None = None) -> bool:
    """True if case_ref is an ACDC patient folder (has Info.cfg) or a patient ID under acdc_dir."""
    candidate = Path(case_ref)
    if candidate.is_dir():
        return (candidate / "Info.cfg").is_file()
    if acdc_dir is not None and SAFE_NAME_RE.fullmatch(str(case_ref)):
        return any((Path(acdc_dir) / split / str(case_ref)).is_dir() for split in ("testing", "training"))
    return False


def predict_case(
    case_ref: str | Path,
    *,
    checkpoint_path: Path | str | None = None,
    predictor: UNetPredictor | None = None,
    classifier_path: Path | str | None = None,
    classifier: DiseaseClassifier | None = None,
    acdc_dir: Path | str | None = None,
    out_dir: Path | str,
    device_cfg: DeviceConfig | None = None,
    batch_size: int = 8,
    config: dict[str, Any] | None = None,
    series_uid: str | None = None,
    ed_frame: int | None = None,
    es_frame: int | None = None,
    case_id: str | None = None,
    height_cm: float | None = None,
    weight_kg: float | None = None,
    orientation_guard: str = "auto",
    analysis: CineAnalysis | None = None,
) -> dict[str, Any]:
    """Runs U-Net -> clinical metrics -> AHA17 -> disease candidates for one case.

    case_ref is an ACDC patient folder or ID, or any cine input (DICOM file, folder, zip, NIfTI).
    These options apply to cine input only:
    - series_uid, ed_frame and es_frame (1-based), case_id, height_cm, weight_kg
    - orientation_guard ("auto", "on", "off")
    - analysis
    The function writes exactly these files under out_dir:
    case.json, clinical_metrics.csv, disease_candidates.csv,
    aha17.png, mask_overlay.png, and mask.nii.gz.
    """
    cfg_device = device_cfg or get_device_config()
    if analysis is None and is_acdc_case(case_ref, acdc_dir):
        if any(v is not None for v in (series_uid, ed_frame, es_frame, case_id)):
            raise ValueError("series, ed, es and case_id options apply to DICOM and NIfTI input only")
        patient_dir = find_patient_dir(case_ref, Path(acdc_dir) if acdc_dir is not None else None)
        validate_safe_name(patient_dir.name, "case name")
        meta = read_patient_metadata(patient_dir)
        paths = get_phase_paths(patient_dir, meta)
        ed_img = load_nifti_volume(paths["ed_image"], is_mask=False)
        es_img = load_nifti_volume(paths["es_image"], is_mask=False)
        if ed_img.data.shape != es_img.data.shape:
            raise ValueError(f"ED and ES shapes differ for {meta.patient_id}")
        seg_predictor = _resolve_predictor(predictor, checkpoint_path, cfg_device, batch_size)
        ed_pred, _ = seg_predictor.predict(ed_img.data, ed_img.spacing_mm)
        es_pred, _ = seg_predictor.predict(es_img.data, es_img.spacing_mm)
        case = _CaseInput(
            case_id=meta.patient_id,
            ed_data=ed_img.data,
            es_data=es_img.data,
            ed_pred=ed_pred,
            es_pred=es_pred,
            affine=ed_img.affine,
            header=ed_img.header,
            spacing_mm=ed_img.spacing_mm,
            grid_policy=ed_img.grid_policy,
            height_cm=meta.height_cm,
            weight_kg=meta.weight_kg,
            ed_frame=meta.ed_frame,
            es_frame=meta.es_frame,
            extra_metadata={},
        )
    else:
        if analysis is None:
            seg_predictor = _resolve_predictor(predictor, checkpoint_path, cfg_device, batch_size)
            analysis = analyze_cine(
                case_ref,
                seg_predictor,
                series_uid=series_uid,
                ed_frame=ed_frame,
                es_frame=es_frame,
                case_id=case_id,
                orientation_guard=orientation_guard,
            )
        case = analysis.to_case_input(height_cm=height_cm, weight_kg=weight_kg)
    return _finish_case(
        case,
        out_dir=out_dir,
        classifier_path=classifier_path,
        classifier=classifier,
        cfg_device=cfg_device,
        config=config,
    )


def _finish_case(
    case: _CaseInput,
    *,
    out_dir: Path | str,
    classifier_path: Path | str | None,
    classifier: DiseaseClassifier | None,
    cfg_device: DeviceConfig,
    config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Measure, classify, and write all case outputs."""
    case_id = case.case_id
    ed_pred, es_pred = case.ed_pred, case.es_pred
    aha_cfg, step_mm, max_length_mm = _aha_config_from_dict(config)
    measured = _measure_case_from_masks(
        case_id,
        ed_pred,
        es_pred,
        case.affine,
        height_cm=case.height_cm,
        weight_kg=case.weight_kg,
        source="prediction",
        aha_cfg=aha_cfg,
        step_mm=step_mm,
        max_length_mm=max_length_mm,
        compute_aha=True,
    )

    clf = classifier
    if clf is None and classifier_path is not None:
        clf_file, _ = resolve_model_uri(
            classifier_path,
            local_root=tracking_root(),
            filename_suffixes=(".joblib", ".pkl"),
        )
        clf = load_classifier(clf_file)

    if clf is not None:
        disease_pred = clf.predict_one(
            measured["features"], qc_status=measured["measurement_qc"], case_id=case_id
        )
    else:
        disease_pred = {
            "case_id": case_id,
            "decision_status": "insufficient_data",
            "predicted_label": None,
            "top_candidate": None,
            "candidate_ranking": [],
            "class_scores": {},
            "top_margin": None,
            "entropy": None,
            "review_reasons": ["CLASSIFIER_NOT_PROVIDED"],
            "model_kind": None,
            "feature_profile": "G11",
            "limitations": [
                "Research classification candidate, not a clinical diagnosis.",
            ],
        }

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    # 1. mask.nii.gz (4D native grid: frame 0 = ED, frame 1 = ES)
    stacked_mask = np.stack([ed_pred, es_pred], axis=3)
    save_nifti_mask(
        stacked_mask,
        case.affine,
        dest / "mask.nii.gz",
        reference_header=case.header,
    )

    # 2. aha17.png
    plot_bullseye(
        measured["aha_rows"],
        thickness_columns(thickness_stat_from_config(config))[0],
        dest / "aha17.png",
        f"{case_id} — ED Laplace thickness (mm)",
        unit="mm",
    )

    # 3. mask_overlay.png
    plot_mask_overlay(
        case.ed_data,
        ed_pred,
        case.es_data,
        es_pred,
        dest / "mask_overlay.png",
        title=f"{case_id}: U-Net native voxel grid",
        spacing=case.spacing_mm,
    )

    # 4. clinical_metrics.csv
    vals = feature_values_dict(measured["features"])
    clin_fields = ["case_id", "measurement_qc", "aha_qc", *ALL_FEATURES]
    _write_csv(
        dest / "clinical_metrics.csv",
        clin_fields,
        [
            {
                "case_id": case_id,
                "measurement_qc": measured["measurement_qc"],
                "aha_qc": measured["aha_qc"],
                **vals,
            }
        ],
    )

    # 5. disease_candidates.csv
    dis_fields = [
        "case_id",
        "decision_status",
        "predicted_label",
        "top_candidate",
        "top_margin",
        "measurement_qc",
        "aha_qc",
        "review_reasons",
        *[f"score_{c}" for c in CLASSES],
    ]
    dis_row = {
        "case_id": case_id,
        "decision_status": disease_pred["decision_status"],
        "predicted_label": disease_pred["predicted_label"],
        "top_candidate": disease_pred["top_candidate"],
        "top_margin": disease_pred["top_margin"],
        "measurement_qc": measured["measurement_qc"],
        "aha_qc": measured["aha_qc"],
        "review_reasons": ";".join(disease_pred["review_reasons"]),
        **{f"score_{c}": disease_pred["class_scores"].get(c) for c in CLASSES},
    }
    _write_csv(dest / "disease_candidates.csv", dis_fields, [dis_row])

    # 6. case.json (input for downstream RAG-LLM report generation)
    case_payload = {
        "schema_version": "2.0",
        "case_id": case_id,
        "clinical_validation": False,
        "note": "Research outputs only; candidates are not clinical diagnoses. Missing metrics stay null.",
        "metadata": {
            "ed_frame": case.ed_frame,
            "es_frame": case.es_frame,
            "height_cm": case.height_cm,
            "weight_kg": case.weight_kg,
            "spacing_mm": list(case.spacing_mm),
            "grid_policy": case.grid_policy,
            "mask_file": {"path": "mask.nii.gz", "frames": ["ED", "ES"], "axis": 3},
            **case.extra_metadata,
        },
        "qc": {
            "measurement_status": measured["measurement_qc"],
            "aha_status": measured["aha_qc"],
            **case.extra_qc,
        },
        "clinical_metrics": measured["features"],
        "aha17": measured["aha_rows"],
        "disease_candidates": disease_pred,
    }
    _write_json(dest / "case.json", case_payload)
    clear_cache(cfg_device)
    return case_payload


def _extract_checkpoint_run_id(ckpt_path: Path | str | None) -> str | None:
    """Reads optional mlflow_run_id stored inside a checkpoint bundle."""
    if ckpt_path is None:
        return None
    try:
        bundle = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
        if isinstance(bundle, dict):
            rid = bundle.get("mlflow_run_id")
            return str(rid) if rid else None
    except Exception:
        return None
    return None


def _mean_sd(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    arr = np.asarray(values, dtype=float)
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else None
    return mean_v, sd_v


def evaluate_cohort(
    acdc_dir: Path | str,
    *,
    checkpoint_path: Path | str | None = None,
    predictor: UNetPredictor | None = None,
    classifier_path: Path | str | None = None,
    classifier: DiseaseClassifier | None = None,
    out_dir: Path | str,
    split: str = "testing",
    patients: list[str] | None = None,
    figure_patients: list[str] | None = None,
    n_figure_patients: int = 3,
    device_cfg: DeviceConfig | None = None,
    batch_size: int = 8,
    config: dict[str, Any] | None = None,
    collision_safe: bool = False,
    track: bool = True,
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
    experiment_name: str = "cmr-evaluate",
    model_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluates U-Net, clinical metrics, AHA17, and disease classifier on an ACDC split.

    Writes clinical_metrics.csv, clinical_summary.csv, disease_candidates.csv,
    segmentation_metrics.csv, segmentation_summary.csv, aha_segment_summary.csv,
    summary.json, and figures/ atomically into a temp folder before moving to out_dir.
    """
    cohorts = discover_patients(acdc_dir, splits=(split,))
    patient_dirs = cohorts.get(split, [])
    if patients is not None:
        wanted = set(patients)
        patient_dirs = [p for p in patient_dirs if p.name in wanted]
    if not patient_dirs:
        raise ValueError(f"No patients found in {Path(acdc_dir) / split}")

    resolved_ckpt: Path | None = None
    resolved_model_meta: dict[str, Any] = dict(model_meta or {})
    if predictor is None and checkpoint_path is not None:
        resolved_ckpt, uri_meta = resolve_model_uri(
            checkpoint_path,
            tracking_uri=tracking_uri,
            local_root=local_root or tracking_root(),
            filename_suffixes=(".pt", ".pth", ".ckpt"),
        )
        resolved_model_meta = {**uri_meta, **resolved_model_meta}
    elif checkpoint_path is not None:
        resolved_ckpt = Path(checkpoint_path)

    cfg_device = device_cfg or get_device_config()
    seg_predictor = predictor or UNetPredictor(
        checkpoint=resolved_ckpt, device_cfg=cfg_device, batch_size=batch_size
    )
    clf = classifier
    if clf is None and classifier_path is not None:
        clf_file, _ = resolve_model_uri(
            classifier_path,
            tracking_uri=tracking_uri,
            local_root=local_root or tracking_root(),
            filename_suffixes=(".joblib", ".pkl"),
        )
        clf = load_classifier(clf_file)

    aha_cfg, step_mm, max_length_mm = _aha_config_from_dict(config)
    thick_ed_col, thick_es_col = thickness_columns(thickness_stat_from_config(config))
    dest = Path(out_dir)
    if not collision_safe and dest.exists():
        raise FileExistsError(f"Evaluation output directory already exists: {dest}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{dest.name}.tmp-", dir=dest.parent))
    try:
        fig_dir = staging_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)

        selected_fig_ids = (
            set(figure_patients)
            if figure_patients is not None
            else {p.name for p in patient_dirs[: max(0, int(n_figure_patients))]}
        )

        seg_rows: list[dict[str, Any]] = []
        clin_rows: list[dict[str, Any]] = []
        dis_rows: list[dict[str, Any]] = []
        global_counts = init_global_counts()
        global_counts_by_phase = {
            "ED": init_global_counts(),
            "ES": init_global_counts(),
        }

        gt_vals_by_id: dict[str, dict[str, float | None]] = {}
        pred_vals_by_id: dict[str, dict[str, float | None]] = {}
        aha_ed_abs_errors: list[float] = []
        aha_es_abs_errors: list[float] = []
        aha_wt_abs_errors: list[float] = []
        aha_seg_signed_errors: dict[int, dict[str, list[float]]] = {
            seg_id: {"ed": [], "es": [], "wt": []} for seg_id in range(1, 17)
        }
        gt_dis_eval_rows: list[dict[str, Any]] = []
        pred_dis_eval_rows: list[dict[str, Any]] = []
        inference_times: list[float] = []

        key_metrics = (
            "lv_edv_ml",
            "lv_esv_ml",
            "lv_ef_pct",
            "rv_edv_ml",
            "rv_esv_ml",
            "rv_ef_pct",
            "lv_mass_ed_g",
            "lv_edvi_ml_m2",
            "lv_mass_index_g_m2",
            "ed_segment_median_mm",
            "wt_segment_median_pct",
        )

        t0 = time.monotonic()
        for idx, pdir in enumerate(patient_dirs, 1):
            meta = read_patient_metadata(pdir)
            pid = meta.patient_id
            group = read_patient_group(pdir)
            paths = get_phase_paths(pdir, meta)
            if paths["ed_mask"] is None or paths["es_mask"] is None:
                raise FileNotFoundError(f"Ground truth masks required for evaluation: {pdir}")

            print(f"[{idx}/{len(patient_dirs)}] Evaluating {pid}", flush=True)
            ed_img = load_nifti_volume(paths["ed_image"], is_mask=False)
            es_img = load_nifti_volume(paths["es_image"], is_mask=False)
            ed_gt = load_nifti_volume(paths["ed_mask"], is_mask=True)
            es_gt = load_nifti_volume(paths["es_mask"], is_mask=True)

            ref_shape = ed_img.data.shape
            ref_affine = ed_img.affine
            for vol_label, vol in (("ES image", es_img), ("ED GT mask", ed_gt), ("ES GT mask", es_gt)):
                if vol.data.shape != ref_shape:
                    raise ValueError(
                        f"Shape mismatch for {pid}: ED image {ref_shape} vs {vol_label} {vol.data.shape}"
                    )
                if not np.allclose(vol.affine, ref_affine, rtol=0.0, atol=1e-5):
                    raise ValueError(f"Affine mismatch for {pid}: ED image vs {vol_label}")

            t_inf = time.perf_counter()
            ed_pred, _ = seg_predictor.predict(ed_img.data, ed_img.spacing_mm)
            es_pred, _ = seg_predictor.predict(es_img.data, es_img.spacing_mm)
            inf_seconds = float(time.perf_counter() - t_inf)
            inference_times.append(inf_seconds)

            # Segmentation metrics on native voxel grid.
            phase_seg: dict[tuple[str, str], dict[str, Any]] = {}
            for phase, gt_arr, pred_arr in (("ED", ed_gt.data, ed_pred), ("ES", es_gt.data, es_pred)):
                update_global_counts(global_counts, gt_arr, pred_arr)
                update_global_counts(global_counts_by_phase[phase], gt_arr, pred_arr)
                metrics_3d = volume_segmentation_metrics(gt_arr, pred_arr, ed_img.affine)
                for struct in ("RV", "MYO", "LV"):
                    m = metrics_3d[struct]
                    phase_seg[(phase, struct)] = m
                    seg_rows.append(
                        {
                            "case_id": pid,
                            "phase": phase,
                            "structure": struct,
                            "dice": m["dice"],
                            "iou": m["iou"],
                            "precision": m["precision"],
                            "recall": m["recall"],
                            "hd95_mm": m["hd95_mm"],
                            "assd_mm": m["assd_mm"],
                            "gt_voxels": m["gt_voxels"],
                            "pred_voxels": m["pred_voxels"],
                            "volume_error_ml": m["volume_error_ml"],
                            "status": m["status"],
                            "reason": m["reason"],
                        }
                    )

            # Clinical + AHA metrics for both GT and U-Net.
            gt_measured = _measure_case_from_masks(
                pid, ed_gt.data, es_gt.data, ed_img.affine,
                height_cm=meta.height_cm, weight_kg=meta.weight_kg, source="gt",
                aha_cfg=aha_cfg, step_mm=step_mm, max_length_mm=max_length_mm, compute_aha=True,
            )
            pred_measured = _measure_case_from_masks(
                pid, ed_pred, es_pred, ed_img.affine,
                height_cm=meta.height_cm, weight_kg=meta.weight_kg, source="prediction",
                aha_cfg=aha_cfg, step_mm=step_mm, max_length_mm=max_length_mm, compute_aha=True,
            )

            gt_vals = feature_values_dict(gt_measured["features"])
            pred_vals = feature_values_dict(pred_measured["features"])
            gt_vals_by_id[pid] = gt_vals
            pred_vals_by_id[pid] = pred_vals

            # Paired AHA regional ED, ES, and WT errors across segments 1..16 (segment 17 unavailable).
            gt_aha_map = {r["segment_id"]: r for r in gt_measured["aha_rows"]}
            pred_aha_map = {r["segment_id"]: r for r in pred_measured["aha_rows"]}
            for seg_id in range(1, 17):
                g_row, p_row = gt_aha_map.get(seg_id, {}), pred_aha_map.get(seg_id, {})
                if g_row.get("status") not in ("pass", "warn") or p_row.get("status") not in ("pass", "warn"):
                    continue
                for col, short, abs_bucket in (
                    (thick_ed_col, "ed", aha_ed_abs_errors),
                    (thick_es_col, "es", aha_es_abs_errors),
                    ("wall_thickening_pct", "wt", aha_wt_abs_errors),
                ):
                    gv, pv = g_row.get(col), p_row.get(col)
                    if gv is not None and pv is not None:
                        err = float(pv) - float(gv)
                        if math.isfinite(err):
                            aha_seg_signed_errors[seg_id][short].append(err)
                            abs_bucket.append(abs(err))

            clin_row: dict[str, Any] = {
                "case_id": pid,
                "inference_time_seconds": inf_seconds,
                "gt_measurement_qc": gt_measured["measurement_qc"],
                "unet_measurement_qc": pred_measured["measurement_qc"],
                "gt_aha_qc": gt_measured["aha_qc"],
                "unet_aha_qc": pred_measured["aha_qc"],
            }
            for name in key_metrics:
                gv, pv = gt_vals.get(name), pred_vals.get(name)
                clin_row[f"gt_{name}"] = gv
                clin_row[f"unet_{name}"] = pv
                clin_row[f"error_{name}"] = (pv - gv) if (gv is not None and pv is not None) else None
            for phase in ("ED", "ES"):
                for struct in ("RV", "MYO", "LV"):
                    clin_row[f"dice_{phase}_{struct}"] = phase_seg[(phase, struct)]["dice"]
            clin_rows.append(clin_row)

            # Disease candidates (if classifier provided).
            if clf is not None:
                gt_dis = clf.predict_one(gt_measured["features"], qc_status=gt_measured["measurement_qc"], case_id=pid)
                pred_dis = clf.predict_one(
                    pred_measured["features"], qc_status=pred_measured["measurement_qc"], case_id=pid
                )
                if group is not None:
                    gt_dis_eval_rows.append({**gt_dis, "label": group})
                    pred_dis_eval_rows.append({**pred_dis, "label": group})
                paired_ok = bool(gt_dis["class_scores"] and pred_dis["class_scores"])
                dis_rows.append(
                    {
                        "case_id": pid,
                        "dataset_label_FOR_EVALUATION": group,
                        "gt_top_candidate": gt_dis["top_candidate"],
                        "unet_top_candidate": pred_dis["top_candidate"],
                        "candidate_changed": (gt_dis["top_candidate"] != pred_dis["top_candidate"]) if paired_ok else None,
                        "unet_decision_status": pred_dis["decision_status"],
                        "unet_measurement_qc": pred_measured["measurement_qc"],
                        **{f"gt_score_{c}": gt_dis["class_scores"].get(c) for c in CLASSES},
                        **{f"unet_score_{c}": pred_dis["class_scores"].get(c) for c in CLASSES},
                    }
                )
            else:
                dis_rows.append(
                    {
                        "case_id": pid,
                        "dataset_label_FOR_EVALUATION": group,
                        "gt_top_candidate": None,
                        "unet_top_candidate": None,
                        "candidate_changed": None,
                        "unet_decision_status": "insufficient_data",
                        "unet_measurement_qc": pred_measured["measurement_qc"],
                        **{f"gt_score_{c}": None for c in CLASSES},
                        **{f"unet_score_{c}": None for c in CLASSES},
                    }
                )

            if pid in selected_fig_ids:
                plot_bullseye(
                    pred_measured["aha_rows"],
                    thick_ed_col,
                    fig_dir / f"aha17_{pid}.png",
                    f"{pid} — U-Net ED Laplace thickness (mm)",
                    unit="mm",
                )
                plot_mask_overlay(
                    ed_img.data,
                    ed_pred,
                    es_img.data,
                    es_pred,
                    fig_dir / f"mask_comparison_{pid}.png",
                    title=f"{pid}: GT vs U-Net (native voxel grid)",
                    gt_ed=ed_gt.data,
                    gt_es=es_gt.data,
                    spacing=ed_img.spacing_mm,
                )

        # Writes per-case CSV tables into staging folder.
        seg_fields = [
            "case_id",
            "phase",
            "structure",
            "dice",
            "iou",
            "precision",
            "recall",
            "hd95_mm",
            "assd_mm",
            "gt_voxels",
            "pred_voxels",
            "volume_error_ml",
            "status",
            "reason",
        ]
        _write_csv(staging_dir / "segmentation_metrics.csv", seg_fields, seg_rows)

        clin_fields = list(clin_rows[0].keys())
        _write_csv(staging_dir / "clinical_metrics.csv", clin_fields, clin_rows)

        dis_fields = list(dis_rows[0].keys())
        _write_csv(staging_dir / "disease_candidates.csv", dis_fields, dis_rows)

        # Aggregates segmentation summaries (overall and per phase x structure).
        all_dice = [float(r["dice"]) for r in seg_rows if r["dice"] is not None]
        per_volume_dice: dict[str, float | None] = {}
        for struct in ("RV", "MYO", "LV"):
            vals_s = [float(r["dice"]) for r in seg_rows if r["structure"] == struct and r["dice"] is not None]
            per_volume_dice[struct] = float(np.mean(vals_s)) if vals_s else None
        global_dice = finalize_global_dice(global_counts)
        global_metrics_all = finalize_global_counts(global_counts)
        global_by_phase = {
            phase: finalize_global_counts(counts)
            for phase, counts in global_counts_by_phase.items()
        }

        seg_summary_rows: list[dict[str, Any]] = []
        by_phase_structure: dict[str, dict[str, Any]] = {}
        for phase in ("ED", "ES"):
            by_phase_structure[phase] = {}
            for struct in ("RV", "MYO", "LV"):
                sub = [r for r in seg_rows if r["phase"] == phase and r["structure"] == struct]
                dice_vals = [float(r["dice"]) for r in sub if r["dice"] is not None]
                iou_vals = [float(r["iou"]) for r in sub if r["iou"] is not None]
                prec_vals = [float(r["precision"]) for r in sub if r["precision"] is not None]
                rec_vals = [float(r["recall"]) for r in sub if r["recall"] is not None]
                hd95_vals = [float(r["hd95_mm"]) for r in sub if r["hd95_mm"] is not None]
                assd_vals = [float(r["assd_mm"]) for r in sub if r["assd_mm"] is not None]
                vol_errs = [float(r["volume_error_ml"]) for r in sub if r["volume_error_ml"] is not None]

                d_m, d_s = _mean_sd(dice_vals)
                i_m, i_s = _mean_sd(iou_vals)
                p_m, p_s = _mean_sd(prec_vals)
                r_m, r_s = _mean_sd(rec_vals)
                h_m, h_s = _mean_sd(hd95_vals)
                a_m, a_s = _mean_sd(assd_vals)
                v_m, v_s = _mean_sd(vol_errs)
                v_mae = float(np.mean(np.abs(vol_errs))) if vol_errs else None
                g_struct = global_by_phase[phase]["structures"][struct]

                entry = {
                    "phase": phase,
                    "structure": struct,
                    "n_valid": len(dice_vals),
                    "global_dice": g_struct["dice"],
                    "global_iou": g_struct["iou"],
                    "global_precision": g_struct["precision"],
                    "global_recall": g_struct["recall"],
                    "per_volume_dice_mean": d_m,
                    "per_volume_dice_sd": d_s,
                    "iou_mean": i_m,
                    "iou_sd": i_s,
                    "precision_mean": p_m,
                    "precision_sd": p_s,
                    "recall_mean": r_m,
                    "recall_sd": r_s,
                    "hd95_mm_mean": h_m,
                    "hd95_mm_sd": h_s,
                    "assd_mm_mean": a_m,
                    "assd_mm_sd": a_s,
                    "volume_error_ml_mean": v_m,
                    "volume_error_ml_sd": v_s,
                    "volume_error_ml_mae": v_mae,
                }
                by_phase_structure[phase][struct] = entry
                seg_summary_rows.append(entry)
        _write_csv(
            staging_dir / "segmentation_summary.csv",
            list(seg_summary_rows[0].keys()),
            seg_summary_rows,
        )

        # Clinical summary table.
        paired_errors = paired_metric_errors(gt_vals_by_id, pred_vals_by_id, key_metrics)
        plot_clinical_agreement(paired_errors, fig_dir / "agreement.png")
        clin_summary_rows: list[dict[str, Any]] = []
        for name, detail in paired_errors.items():
            loa = detail.get("loa95")
            clin_summary_rows.append(
                {
                    "metric": name,
                    "unit": detail.get("unit", ""),
                    "error_unit": detail.get("error_unit", ""),
                    "paired_n": detail["paired_n"],
                    "mae": detail["mae"],
                    "bias": detail["bias"],
                    "pearson_r": detail.get("pearson_r"),
                    "pearson_p": detail.get("pearson_p"),
                    "loa95_low": loa[0] if loa else None,
                    "loa95_high": loa[1] if loa else None,
                }
            )
        _write_csv(
            staging_dir / "clinical_summary.csv",
            list(clin_summary_rows[0].keys()),
            clin_summary_rows,
        )

        # AHA per-segment MAE summary (segment 17 stays unavailable).
        aha_seg_rows: list[dict[str, Any]] = []
        for seg_id in range(1, 18):
            if seg_id == 17:
                aha_seg_rows.append(
                    {
                        "segment_id": 17,
                        "segment_name": SEGMENT_NAMES[17],
                        "level": SEGMENT_LEVEL[17],
                        "status": "unavailable",
                        "reason": SEGMENT_17_REASON,
                        "ed_paired_n": 0,
                        "ed_mae_mm": None,
                        "ed_bias_mm": None,
                        "es_paired_n": 0,
                        "es_mae_mm": None,
                        "es_bias_mm": None,
                        "wt_paired_n": 0,
                        "wt_mae_pp": None,
                        "wt_bias_pp": None,
                    }
                )
                continue
            ed_errs = aha_seg_signed_errors[seg_id]["ed"]
            es_errs = aha_seg_signed_errors[seg_id]["es"]
            wt_errs = aha_seg_signed_errors[seg_id]["wt"]
            aha_seg_rows.append(
                {
                    "segment_id": seg_id,
                    "segment_name": SEGMENT_NAMES[seg_id],
                    "level": SEGMENT_LEVEL[seg_id],
                    "status": "available" if (ed_errs or es_errs or wt_errs) else "unavailable",
                    "reason": None if (ed_errs or es_errs or wt_errs) else "no_paired_segments",
                    "ed_paired_n": len(ed_errs),
                    "ed_mae_mm": float(np.mean(np.abs(ed_errs))) if ed_errs else None,
                    "ed_bias_mm": float(np.mean(ed_errs)) if ed_errs else None,
                    "es_paired_n": len(es_errs),
                    "es_mae_mm": float(np.mean(np.abs(es_errs))) if es_errs else None,
                    "es_bias_mm": float(np.mean(es_errs)) if es_errs else None,
                    "wt_paired_n": len(wt_errs),
                    "wt_mae_pp": float(np.mean(np.abs(wt_errs))) if wt_errs else None,
                    "wt_bias_pp": float(np.mean(wt_errs)) if wt_errs else None,
                }
            )
        _write_csv(
            staging_dir / "aha_segment_summary.csv",
            list(aha_seg_rows[0].keys()),
            aha_seg_rows,
        )

        gt_dis_eval = evaluate_predictions(gt_dis_eval_rows) if gt_dis_eval_rows else None
        pred_dis_eval = evaluate_predictions(pred_dis_eval_rows) if pred_dis_eval_rows else None
        if gt_dis_eval is not None and pred_dis_eval is not None:
            plot_confusion_matrix(
                pred_dis_eval["confusion_matrix"],
                CLASSES,
                fig_dir / "confusion.png",
                gt_cm=gt_dis_eval["confusion_matrix"],
                gt_title=f"GT features (Acc {gt_dis_eval['accuracy']:.1%})" if gt_dis_eval["accuracy"] is not None else "GT features",
                pred_title=f"U-Net features (Acc {pred_dis_eval['accuracy']:.1%})" if pred_dis_eval["accuracy"] is not None else "U-Net features",
            )
        else:
            plot_confusion_matrix(
                np.zeros((len(CLASSES), len(CLASSES)), dtype=int),
                CLASSES,
                fig_dir / "confusion.png",
                pred_title="Classifier not provided",
            )

        inf_mean, inf_sd = _mean_sd(inference_times)
        inner_cv_scores = (
            dict(clf.metadata.get("mean_inner_macro_f1", {}))
            if clf is not None and isinstance(clf.metadata, dict)
            else None
        )

        summary = {
            "clinical_validation": False,
            "split": split,
            "n_patients": len(patient_dirs),
            "runtime_seconds": float(time.monotonic() - t0),
            "inference_time_per_patient_seconds": {
                "mean": inf_mean,
                "sd": inf_sd,
                "median": float(np.median(inference_times)) if inference_times else None,
                "total": float(np.sum(inference_times)) if inference_times else None,
                "n": len(inference_times),
            },
            "segmentation": {
                "per_volume_mean_dice": float(np.mean(all_dice)) if all_dice else None,
                "per_volume_dice": per_volume_dice,
                "global_dice": global_dice,
                "global_metrics": global_metrics_all,
                "by_phase_structure": by_phase_structure,
                "n_scored_structures": len(all_dice),
                "dice_definitions": (
                    "per_volume_dice: mean of 3D native-grid Dice computed per patient and phase (ED, ES); "
                    "global_dice: 2*TP/(2*TP+FP+FN) from TP, FP, and FN summed across all native-grid volumes."
                ),
            },
            "clinical": {
                name: {
                    "mae": detail["mae"],
                    "bias": detail["bias"],
                    "pearson_r": detail.get("pearson_r"),
                    "pearson_p": detail.get("pearson_p"),
                    "loa95": detail["loa95"],
                    "paired_n": detail["paired_n"],
                }
                for name, detail in paired_errors.items()
            },
            "aha": {
                "ed_regional_thickness_mae_mm": float(np.mean(aha_ed_abs_errors)) if aha_ed_abs_errors else None,
                "es_regional_thickness_mae_mm": float(np.mean(aha_es_abs_errors)) if aha_es_abs_errors else None,
                "wt_regional_mae_pp": float(np.mean(aha_wt_abs_errors)) if aha_wt_abs_errors else None,
                "paired_segments": len(aha_ed_abs_errors),
                "per_segment": aha_seg_rows,
            },
            "disease": {
                "gt": gt_dis_eval,
                "unet": pred_dis_eval,
                "inner_cv_scores": inner_cv_scores,
            },
            "figure_patients": sorted(selected_fig_ids),
        }
        _write_json(staging_dir / "summary.json", summary)

        if collision_safe:
            candidate = dest
            counter = 1
            while candidate.exists():
                counter += 1
                candidate = dest.with_name(f"{dest.name}-{counter}")
            staging_dir.rename(candidate)
            final_dest = candidate
        else:
            if dest.exists():
                raise FileExistsError(f"Evaluation output directory already exists: {dest}")
            staging_dir.rename(dest)
            final_dest = dest

        if track:
            ckpt_sha = sha256_file(resolved_ckpt)
            source_run_id = resolved_model_meta.get("source_run_id") or _extract_checkpoint_run_id(resolved_ckpt)
            env_tags = collect_environment_tags(
                repo_root=PROJECT_ROOT,
                config=config,
                device=str(cfg_device.device),
            )
            eval_tags: dict[str, Any] = {
                **env_tags,
                "cmr.command": "evaluate",
                "cmr.split": split,
                "cmr.out_dir": final_dest.name,
            }
            if ckpt_sha:
                eval_tags["cmr.checkpoint_sha256"] = ckpt_sha
            if resolved_ckpt is not None:
                eval_tags["cmr.checkpoint_path"] = str(resolved_ckpt)
            if source_run_id:
                eval_tags["cmr.source_run_id"] = str(source_run_id)
            if resolved_model_meta.get("model_uri"):
                eval_tags["cmr.model_uri"] = str(resolved_model_meta["model_uri"])

            with SafeTracker(
                experiment_name,
                run_name=final_dest.name,
                tracking_uri=tracking_uri,
                local_root=local_root or tracking_root(),
                tags=eval_tags,
                tag_prefix="cmr",
                enabled=True,
            ) as tracker:
                tracker.log_params(
                    {
                        "split": split,
                        "n_patients": len(patient_dirs),
                        "batch_size": batch_size,
                        "checkpoint": str(checkpoint_path or ""),
                        "classifier": str(classifier_path or ""),
                    }
                )
                logged: dict[str, float | int | None] = {
                    "seg/per_volume_mean_dice": summary["segmentation"]["per_volume_mean_dice"],
                    "seg/global_dice_mean": global_dice.get("mean"),
                    "seg/global_dice_RV": global_dice.get("RV"),
                    "seg/global_dice_MYO": global_dice.get("MYO"),
                    "seg/global_dice_LV": global_dice.get("LV"),
                    "seg/per_volume_dice_RV": per_volume_dice.get("RV"),
                    "seg/per_volume_dice_MYO": per_volume_dice.get("MYO"),
                    "seg/per_volume_dice_LV": per_volume_dice.get("LV"),
                    "aha/ed_mae_mm": summary["aha"]["ed_regional_thickness_mae_mm"],
                    "aha/es_mae_mm": summary["aha"]["es_regional_thickness_mae_mm"],
                    "aha/wt_mae_pp": summary["aha"]["wt_regional_mae_pp"],
                    "time/inference_per_patient_mean_s": inf_mean,
                    "time/inference_per_patient_sd_s": inf_sd,
                    "time/eval_runtime_s": summary["runtime_seconds"],
                }
                for phase in ("ED", "ES"):
                    for struct in ("RV", "MYO", "LV"):
                        e = by_phase_structure[phase][struct]
                        pfx = f"seg/{phase}/{struct}"
                        logged[f"{pfx}/global_dice"] = e["global_dice"]
                        logged[f"{pfx}/per_volume_dice"] = e["per_volume_dice_mean"]
                        logged[f"{pfx}/iou"] = e["iou_mean"]
                        logged[f"{pfx}/precision"] = e["precision_mean"]
                        logged[f"{pfx}/recall"] = e["recall_mean"]
                        logged[f"{pfx}/hd95_mm"] = e["hd95_mm_mean"]
                        logged[f"{pfx}/assd_mm"] = e["assd_mm_mean"]
                        logged[f"{pfx}/volume_error_ml_mae"] = e["volume_error_ml_mae"]
                        logged[f"{pfx}/volume_error_ml_bias"] = e["volume_error_ml_mean"]
                for name, detail in paired_errors.items():
                    logged[f"clinical/{name}/mae"] = detail["mae"]
                    logged[f"clinical/{name}/bias"] = detail["bias"]
                    logged[f"clinical/{name}/pearson_r"] = detail.get("pearson_r")
                    if detail.get("loa95"):
                        logged[f"clinical/{name}/loa95_low"] = detail["loa95"][0]
                        logged[f"clinical/{name}/loa95_high"] = detail["loa95"][1]
                for seg_row in aha_seg_rows:
                    sid = int(seg_row["segment_id"])
                    if sid == 17:
                        continue
                    logged[f"aha/seg{sid:02d}/ed_mae_mm"] = seg_row["ed_mae_mm"]
                    logged[f"aha/seg{sid:02d}/es_mae_mm"] = seg_row["es_mae_mm"]
                    logged[f"aha/seg{sid:02d}/wt_mae_pp"] = seg_row["wt_mae_pp"]
                if pred_dis_eval is not None:
                    logged["disease/unet/accuracy"] = pred_dis_eval.get("accuracy")
                    logged["disease/unet/macro_f1"] = pred_dis_eval.get("macro_f1")
                    logged["disease/unet/balanced_accuracy"] = pred_dis_eval.get("balanced_accuracy")
                    ci = pred_dis_eval.get("macro_f1_ci95")
                    if ci:
                        logged["disease/unet/macro_f1_ci95_low"] = ci[0]
                        logged["disease/unet/macro_f1_ci95_high"] = ci[1]
                    for cls, val in (pred_dis_eval.get("per_class_f1") or {}).items():
                        logged[f"disease/unet/f1_{cls}"] = val
                if gt_dis_eval is not None:
                    logged["disease/gt/accuracy"] = gt_dis_eval.get("accuracy")
                    logged["disease/gt/macro_f1"] = gt_dis_eval.get("macro_f1")
                if inner_cv_scores:
                    for kind_name, val in inner_cv_scores.items():
                        logged[f"disease/inner_cv/{kind_name}_macro_f1"] = val

                tracker.log_metrics(logged)
                for fname in (
                    "segmentation_metrics.csv",
                    "segmentation_summary.csv",
                    "clinical_metrics.csv",
                    "clinical_summary.csv",
                    "aha_segment_summary.csv",
                    "disease_candidates.csv",
                    "summary.json",
                ):
                    tracker.log_artifact(final_dest / fname)
                tracker.log_artifacts(final_dest / "figures", artifact_path="figures")
                summary["mlflow_run_id"] = tracker.run_id

        clear_cache(cfg_device)
        return summary
    except BaseException:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        clear_cache(cfg_device)
        raise


def fit_classifier_pipeline(
    acdc_dir: Path | str,
    *,
    out_path: Path | str,
    seed: int = 42,
    outer_folds: int = 5,
    inner_folds: int = 3,
    evaluate_test: bool = True,
    checkpoint_path: Path | str | None = None,
    device_cfg: DeviceConfig | None = None,
    batch_size: int = 8,
    overwrite: bool = False,
    track: bool = True,
    tracking_uri: str | None = None,
    local_root: Path | str | None = None,
    experiment_name: str = "cmr-disease-classifier",
    register: bool = False,
    register_alias: str | None = "champion",
    model_name: str = "cmr-disease-rf",
) -> dict[str, Any]:
    """Fits G11 disease classifier on ACDC training GT masks and saves via joblib."""
    out_file = Path(out_path)
    if out_file.exists() and not overwrite:
        raise FileExistsError(
            f"Classifier already exists: {out_file}. Pass --overwrite to replace it."
        )
    resolved_ckpt: Path | None = None
    if checkpoint_path is not None:
        resolved_ckpt, _ = resolve_model_uri(
            checkpoint_path,
            tracking_uri=tracking_uri,
            local_root=local_root or tracking_root(),
            filename_suffixes=(".pt", ".pth", ".ckpt"),
        )
    cohorts = discover_patients(acdc_dir, splits=("training", "testing"))
    train_dirs = cohorts.get("training", [])
    if not train_dirs:
        raise ValueError(f"No training patients found in {Path(acdc_dir) / 'training'}")

    def _collect_gt_records(pdirs: list[Path]) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for pdir in pdirs:
            meta = read_patient_metadata(pdir)
            group = read_patient_group(pdir)
            paths = get_phase_paths(pdir, meta)
            if paths["ed_mask"] is None or paths["es_mask"] is None:
                raise FileNotFoundError(f"Missing GT masks in {pdir}")
            ed_gt = load_nifti_volume(paths["ed_mask"], is_mask=True)
            es_gt = load_nifti_volume(paths["es_mask"], is_mask=True)
            feats = measure_global(
                ed_gt.data,
                es_gt.data,
                ed_gt.affine,
                height_cm=meta.height_cm,
                weight_kg=meta.weight_kg,
                coverage_complete=False,
            )
            lv_st, rv_st = feats["lv_ef_pct"]["status"], feats["rv_ef_pct"]["status"]
            qc = "fail" if ("fail" in (lv_st, rv_st)) else "warn"
            recs.append(
                {
                    "case_id": meta.patient_id,
                    "features": feats,
                    "label": group,
                    "qc_status": qc,
                }
            )
        return recs

    train_records = _collect_gt_records(train_dirs)
    classifier, cv_report = nested_cv_fit(
        train_records, outer_folds=outer_folds, inner_folds=inner_folds, seed=seed
    )
    saved_path = save_classifier(classifier, out_path)

    result: dict[str, Any] = {
        "saved_path": str(saved_path),
        "selected_kind": cv_report["selected_kind"],
        "mean_inner_macro_f1": cv_report["mean_inner_macro_f1"],
        "oof_evaluation": cv_report["oof_evaluation"],
    }

    test_dirs = cohorts.get("testing", [])
    if evaluate_test and test_dirs:
        test_gt_records = _collect_gt_records(test_dirs)
        gt_preds = [
            {
                **classifier.predict_one(r["features"], qc_status=r["qc_status"], case_id=r["case_id"]),
                "label": r["label"],
            }
            for r in test_gt_records
        ]
        result["test_gt_evaluation"] = evaluate_predictions(gt_preds)

        if resolved_ckpt is not None:
            cfg_device = device_cfg or get_device_config()
            predictor = UNetPredictor(checkpoint=resolved_ckpt, device_cfg=cfg_device, batch_size=batch_size)
            unet_preds: list[dict[str, Any]] = []
            for pdir in test_dirs:
                meta = read_patient_metadata(pdir)
                group = read_patient_group(pdir)
                paths = get_phase_paths(pdir, meta)
                ed_img = load_nifti_volume(paths["ed_image"], is_mask=False)
                es_img = load_nifti_volume(paths["es_image"], is_mask=False)
                ed_pred, _ = predictor.predict(ed_img.data, ed_img.spacing_mm)
                es_pred, _ = predictor.predict(es_img.data, es_img.spacing_mm)
                feats = measure_global(
                    ed_pred,
                    es_pred,
                    ed_img.affine,
                    height_cm=meta.height_cm,
                    weight_kg=meta.weight_kg,
                    coverage_complete=False,
                )
                lv_st, rv_st = feats["lv_ef_pct"]["status"], feats["rv_ef_pct"]["status"]
                qc = "fail" if ("fail" in (lv_st, rv_st)) else "warn"
                unet_preds.append(
                    {
                        **classifier.predict_one(feats, qc_status=qc, case_id=meta.patient_id),
                        "label": group,
                    }
                )
            result["test_unet_evaluation"] = evaluate_predictions(unet_preds)
            clear_cache(cfg_device)

    if track:
        env_tags = collect_environment_tags(
            repo_root=PROJECT_ROOT,
            seed=seed,
            device=str(device_cfg.device) if device_cfg is not None else "cpu",
        )
        fit_tags: dict[str, Any] = {
            **env_tags,
            "cmr.command": "fit-classifier",
            "cmr.selected_kind": cv_report["selected_kind"],
        }
        if resolved_ckpt is not None:
            ckpt_sha = sha256_file(resolved_ckpt)
            if ckpt_sha:
                fit_tags["cmr.checkpoint_sha256"] = ckpt_sha

        with SafeTracker(
            experiment_name,
            run_name=f"classifier-{cv_report['selected_kind']}-seed{seed}",
            tracking_uri=tracking_uri,
            local_root=local_root or tracking_root(),
            tags=fit_tags,
            tag_prefix="cmr",
            enabled=True,
        ) as tracker:
            tracker.log_params(
                {
                    "seed": seed,
                    "outer_folds": outer_folds,
                    "inner_folds": inner_folds,
                    "selected_kind": cv_report["selected_kind"],
                    "selected_params": cv_report["selected_params"],
                    "evaluate_test": evaluate_test,
                }
            )
            logged: dict[str, float | int | None] = {}
            for kind_name, score in (cv_report.get("mean_inner_macro_f1") or {}).items():
                logged[f"inner_cv/{kind_name}_macro_f1"] = score

            for split_key, eval_block in (
                ("oof", result.get("oof_evaluation")),
                ("test_gt", result.get("test_gt_evaluation")),
                ("test_unet", result.get("test_unet_evaluation")),
            ):
                if not isinstance(eval_block, dict):
                    continue
                logged[f"{split_key}/accuracy"] = eval_block.get("accuracy")
                logged[f"{split_key}/macro_f1"] = eval_block.get("macro_f1")
                logged[f"{split_key}/balanced_accuracy"] = eval_block.get("balanced_accuracy")
                ci = eval_block.get("macro_f1_ci95")
                if ci:
                    logged[f"{split_key}/macro_f1_ci95_low"] = ci[0]
                    logged[f"{split_key}/macro_f1_ci95_high"] = ci[1]
                for cls, val in (eval_block.get("per_class_f1") or {}).items():
                    logged[f"{split_key}/f1_{cls}"] = val

            tracker.log_metrics(logged)
            tracker.log_dict(_sanitize_json(result), "fit_report.json")
            if register:
                ver = tracker.register_artifact_model(
                    model_name,
                    saved_path,
                    artifact_path="model",
                    alias=register_alias,
                )
                if ver is not None:
                    tracker.set_tags(
                        {
                            "cmr.registered_model": model_name,
                            "cmr.registered_version": ver,
                            "cmr.registered_alias": register_alias or "",
                        }
                    )
            else:
                tracker.log_artifact(saved_path, artifact_path="model")
            result["mlflow_run_id"] = tracker.run_id

    return result
