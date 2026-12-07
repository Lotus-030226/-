"""Final report of one web case: pipeline outputs plus intake fields, then module 5, then the report files.

The pipeline (run_diagnose) makes every number and every figure. This module only maps them into the inputs of
report.generate_report(). The LLM writes only the module 5 text of section 4.

Identity (MRN, name, birth date) goes into the patient dict of the report. build_module5_input() never copies it,
and nothing in this module logs it.
"""
from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from statistics import fmean
from typing import Any, Callable

from cmr.diagnose.report_html import CLASS_ZH, REASON_ZH
from cmr.web import report as rpt
from cmr.web.freetext import cloud_input

logger = logging.getLogger("cmr.web")

SEG_SOURCE_TEXT = "U-Net 預測遮罩（模型輸出，未經人工校正）"
FIGURE_FILES = {"aha17": "aha17.png", "montage_ed_es": "montage_ed_es.png", "mask_overlay": "mask_overlay.png",
                "volume_curve": "volume_curve.png"}
MEASUREMENT_REASON_ZH = {
    "incomplete_coverage": "心室的切片涵蓋可能不完整（基底或心尖切片可能沒有分割到），容積與質量請複核",
    "empty_structure": "某個結構在舒張末期或收縮末期沒有分割到任何區域，相關指標不輸出",
}
AHA_REASONS = {"case_AHA_QC_warning", "case_AHA_QC_failed"}
M5_NOTE_NONE = "AI 設定為「不使用 AI」，未呼叫語言模型。"
CLS_SOURCE = rpt.CLS_MODEL_METHOD
REVIEW_REASON_ZH = {
    "RESEARCH_CANDIDATE_REQUIRES_REVIEW": "研究候選需醫師複核",
    "QC_WARNING_REQUIRES_REVIEW": "分類用的資料有品質警示",
    "DECISION_POLICY_NOT_VALIDATED": "分類門檻尚未用獨立資料驗證",
    "LOW_TOP_SCORE": "第一候選的研究分數低於模型設定的門檻",
    "CANDIDATES_CLOSE": "第一、第二候選的研究分數差距小於模型設定的門檻",
    "NO_COMPATIBLE_AVAILABLE_PROFILE": "沒有可用的特徵組合（資料不足）",
}


def _val(cm: dict[str, Any], key: str, ndigits: int = 1) -> float | None:
    """Returns the value of one metric, rounded for the report (the report shows 1 decimal), or None."""
    item = cm.get(key)
    val = item.get("value") if isinstance(item, dict) else None
    return round(float(val), ndigits) if isinstance(val, (int, float)) else None


def qc_from_pipeline(case: dict[str, Any], pipeline_report: dict[str, Any]) -> dict[str, Any]:
    """Maps the pipeline QC to the report QC (status PASS, WARN or FAIL plus flags with plain text)."""
    if pipeline_report.get("status") == "not_reliable":
        flags = [{"code": "PIPELINE_NOT_RELIABLE", "level": "FAIL",
                  "message": REASON_ZH.get(str(r).split(":")[0], "分析品質檢查未通過")}
                 for r in pipeline_report.get("reasons") or ["QC_MEASUREMENT_FAIL"]]
        return {"status": "FAIL", "flags": flags}
    status = str((case.get("qc") or {}).get("measurement_status") or "pass").lower()
    cm = case.get("clinical_metrics") or {}
    reasons = sorted({str(i.get("reason")) for i in cm.values() if isinstance(i, dict) and i.get("reason")
                      and i.get("status") in ("warn", "fail") and i.get("reason") not in AHA_REASONS})
    level = "FAIL" if status == "fail" else "WARN"
    flags = [{"code": f"MEASUREMENT_{r.upper()}", "level": level,
              "message": MEASUREMENT_REASON_ZH.get(r, "測量品質檢查有提醒")} for r in reasons]
    if status == "fail":
        return {"status": "FAIL", "flags": flags or [{"code": "MEASUREMENT_FAIL", "level": "FAIL",
                                                      "message": "測量品質檢查未通過"}]}
    if status == "warn":
        return {"status": "WARN", "flags": flags or [{"code": "MEASUREMENT_WARN", "level": "WARN",
                                                      "message": "測量品質檢查有提醒"}]}
    return {"status": "PASS", "flags": []}


def regional_from_pipeline(case: dict[str, Any], pipeline_report: dict[str, Any]) -> dict[str, Any] | None:
    """Maps the AHA 17 rows of case.json to the report regional block (mm, U-Net mask)."""
    rows = [s for s in case.get("aha17") or [] if isinstance(s, dict)]
    if not rows:
        return None
    segs = []
    for s in rows:
        ed = s.get("thickness_ED_mean_mm")
        ok = s.get("status") in ("pass", "warn") and ed is not None
        segs.append({
            "segment_id": s.get("segment_id"), "segment_name": s.get("segment_name"), "level": s.get("level"),
            "status": "pass" if ok else (s.get("status") or "unavailable"),
            "thickness_ed_mean_mm": ed, "thickness_es_mean_mm": s.get("thickness_ES_mean_mm"),
            "wall_thickening_pct": s.get("wall_thickening_pct"), "thickness_ed_max_mm": s.get("thickness_ED_max_mm"),
        })
    good = [s for s in segs if s["status"] == "pass"]

    def mean(key: str) -> float | None:
        vals = [s[key] for s in good if s[key] is not None]
        return round(fmean(vals), 2) if vals else None

    cm = case.get("clinical_metrics") or {}
    ed_max = _val(cm, "ed_local_max_mm")
    if ed_max is None:
        maxes = [s["thickness_ed_max_mm"] for s in good if s["thickness_ed_max_mm"] is not None]
        ed_max = max(maxes) if maxes else None
    aha = str((case.get("qc") or {}).get("aha_status") or "pass").lower()
    breakdown = []
    if aha == "fail":
        breakdown.append({"code": "AHA_CASE_FAIL", "count": 1})
    elif aha == "warn":
        breakdown.append({"code": "AHA_CASE_WARNING", "count": 1})
    if pipeline_report.get("aha_orientation_unverified"):
        breakdown.append({"code": "AHA_ORIENTATION_UNVERIFIED", "count": 1})
    return {
        "scheme": "AHA 17-segment", "segmentation_source": "pred", "thickness_unit": "mm",
        "summary": {"wall_thickness_ed_mean_mm": mean("thickness_ed_mean_mm"), "wall_thickness_ed_max_mm": ed_max,
                    "wall_thickness_es_mean_mm": mean("thickness_es_mean_mm"),
                    "wall_thickening_pct_mean": mean("wall_thickening_pct")},
        "qc": {"case_status": "PASS" if not breakdown else ("FAIL" if aha == "fail" else "WARN"),
               "breakdown": breakdown},
        "segments": segs,
    }


def classification_from_pipeline(case: dict[str, Any], pipeline_report: dict[str, Any]) -> dict[str, Any]:
    """Maps disease_candidates to the report classification. Candidates are research output, never a diagnosis."""
    dc = case.get("disease_candidates") or {}
    top = dc.get("top_candidate")
    if pipeline_report.get("status") == "not_reliable" or not top:
        reasons = dc.get("review_reasons") or pipeline_report.get("reasons") or []
        return {"label": "未分類", "decision_status": dc.get("decision_status"), "top_candidate": None,
                "review_reasons": [REVIEW_REASON_ZH.get(str(r), str(r)) for r in reasons], "mask_source": "pred"}
    decision = dc.get("decision_status")
    zh = CLASS_ZH.get(top, top)
    ranking = list(dc.get("candidate_ranking") or [])
    if decision == "predicted":
        label = f"研究候選：{zh}（需人工審閱）"
    else:
        label = f"需人工審閱（研究候選：{zh}）"
    return {
        "label": label, "confidence": None, "probabilities": None, "is_ground_truth": False,
        "decision_status": decision, "top_candidate": top, "top_candidate_zh": zh,
        "candidate_ranking": ranking, "candidate_ranking_zh": [CLASS_ZH.get(c, c) for c in ranking],
        "research_scores": {k: round(float(v), 4) for k, v in (dc.get("class_scores") or {}).items()},
        "score_semantics": "研究分數（非機率）",
        "review_reasons": [REVIEW_REASON_ZH.get(str(r), str(r)) for r in dc.get("review_reasons") or []],
        "mask_source": "pred", "original_model": False,
        "model": {"kind": dc.get("model_kind"), "profile": dc.get("feature_profile")},
        "_meta": {"source": CLS_SOURCE},
    }


def metrics_from_pipeline(case: dict[str, Any], pipeline_report: dict[str, Any]) -> dict[str, Any]:
    """Maps clinical_metrics of case.json to the report metric keys. Derived values come from the pipeline too."""
    cm = case.get("clinical_metrics") or {}
    v = lambda k: _val(cm, k)  # noqa: E731
    return {
        "lv_edv": v("lv_edv_ml"), "lv_esv": v("lv_esv_ml"), "ef": v("lv_ef_pct"),
        "rv_edv": v("rv_edv_ml"), "rv_esv": v("rv_esv_ml"), "rv_ef": v("rv_ef_pct"),
        "myocardial_mass": v("lv_mass_ed_g"),
        "derived": {"bsa": _val(cm, "bsa_m2", 3), "lv_sv": v("lv_sv_ml"), "rv_sv": v("rv_sv_ml"),
                    "lv_edvi": v("lv_edvi_ml_m2"), "lv_esvi": v("lv_esvi_ml_m2"),
                    "rv_edvi": v("rv_edvi_ml_m2"), "rv_esvi": v("rv_esvi_ml_m2"),
                    "mass_index": v("lv_mass_index_g_m2")},
        "qc": qc_from_pipeline(case, pipeline_report),
        "regional": regional_from_pipeline(case, pipeline_report),
        "_meta": {"segmentation_source": SEG_SOURCE_TEXT},
    }


FRAME_SOURCE_ZH = {"user": "使用者選擇", "auto": "系統自動選擇", "dataset": "資料集提供"}


def frame_source(frames: dict[str, Any] | None, demo: bool) -> str:
    """Returns how the ED and ES frames were chosen: user (DICOM picker), dataset (ACDC Info.cfg) or auto."""
    if frames and frames.get("ed_frame") is not None:
        return "user"
    return "dataset" if demo else "auto"


def exam_facts(out_dir: Path, case: dict[str, Any], frames: dict[str, Any] | None = None, *,
               demo: bool = False) -> dict[str, Any]:
    """Returns sequence facts for the result page: slice count and the ED and ES frames (1-based, as in Info.cfg).

    frame_source says who chose the frames; auto_ed and auto_es are the automatic choice shown on the picker.
    """
    meta = case.get("metadata") or {}
    slices = None
    mask = out_dir / "mask.nii.gz"
    if mask.is_file():
        try:
            import nibabel as nib

            shape = nib.load(str(mask)).shape
            slices = int(shape[2]) if len(shape) >= 3 else None
        except Exception:  # noqa: BLE001 - the slice count is optional
            slices = None
    auto = (frames or {}).get("auto") or {}
    return {"slices": slices, "ed_frame": meta.get("ed_frame"), "es_frame": meta.get("es_frame"),
            "spacing_mm": meta.get("spacing_mm"), "frame_source": frame_source(frames, demo),
            "auto_ed": auto.get("ed"), "auto_es": auto.get("es")}


def figures_from(out_dir: Path) -> dict[str, str]:
    """Returns the pipeline figures as data URIs (the report embeds them; it draws nothing itself)."""
    out: dict[str, str] = {}
    for key, name in FIGURE_FILES.items():
        path = out_dir / name
        if path.is_file() and not path.is_symlink():
            out[key] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    return out


def run_module5(module5_input: dict[str, Any], llm: dict[str, Any], *, generate_fn: Callable[..., dict] | None,
                arms_file: Path | None, index_dir: Path | None, intake: dict[str, Any] | None = None,
                cloud_consent: bool = False) -> dict[str, Any]:
    """Call module 5 with the settings of the web app, or return a skipped result with a plain note.

    Cloud modes (Gemini API, custom cloud endpoint; user decision 2026-12-06): the free text goes to the cloud only
    with consent and a clean scan. llm["deadline_s"] is the time limit of module 5 (web default 300 s).
    """
    if module5_input.get("assessable") is False:
        reasons = module5_input.get("not_assessable_reasons") or []
        return {"status": "skipped", "note": "不可評估：" + ("；".join(map(str, reasons)) or "未提供原因"),
                "text": None, "citations": [], "model": None}
    mode = llm.get("mode")
    if mode == "none":
        return {"status": "skipped", "note": M5_NOTE_NONE, "text": None, "citations": [], "model": None}
    extra = None
    kwargs: dict[str, Any] = {}
    if llm.get("cloud", mode == "gemini"):
        module5_input, skip, extra = cloud_input(module5_input, intake or {}, cloud_consent)
        if skip:
            return {"status": "skipped", "note": skip, "text": None, "citations": [], "model": None}
        kwargs["allow_cloud"] = True
    if llm.get("deadline_s") is not None:
        kwargs["deadline_s"] = float(llm["deadline_s"])
    if llm.get("max_tokens") is not None:
        kwargs["max_tokens"] = int(llm["max_tokens"])
    if generate_fn is None:
        from cmr.module5 import generate as generate_fn
    # Fixed arguments only. No request parameter reaches generate().
    out = generate_fn(module5_input, index_dir=index_dir, arm=llm["arm_name"], client_factory=llm["client_factory"],
                      config_path=arms_file, retrieval="hybrid", **kwargs)
    if extra and isinstance(out, dict):
        out["note"] = "；".join(x for x in (out.get("note"), extra) if x)
    return out


def build_patient(intake: dict[str, Any], case: dict[str, Any], *, demo: bool) -> dict[str, Any]:
    """Returns the patient dict of the report: intake fields plus height and weight from the case when not typed."""
    meta = case.get("metadata") or {}
    patient = dict(intake)
    copied = bool(patient.pop("hw_from_demo", False)) and demo
    for key in ("height_cm", "weight_kg"):
        if patient.get(key) is None and meta.get(key) is not None:
            patient[key] = meta[key]
            patient[f"{key}_source"] = "info_cfg"
        elif copied and patient.get(key) is not None:
            patient[f"{key}_source"] = "info_cfg"
    if demo:
        patient["data_source"] = "acdc_demo"
    return patient


PATIENT_VIEW_KEYS = ("id", "name", "birthdate", "age", "sex", "height_cm", "weight_kg", "bp", "hr", "indication",
                     "history", "exam_date", "height_cm_source", "weight_kg_source", "data_source")


def patient_view(patient: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Returns the patient block of the result page. It goes only into report/report.json of this case."""
    out = {k: patient.get(k) for k in PATIENT_VIEW_KEYS}
    out["bsa"] = (metrics.get("derived") or {}).get("bsa")
    return out


def compose_case(out_dir: Path, report_dir: Path, intake: dict[str, Any], llm: dict[str, Any], *,
                 demo: bool, generate_fn: Callable[..., dict] | None = None, arms_file: Path | None = None,
                 index_dir: Path | None = None, on_step: Callable[[dict], None] | None = None,
                 frames: dict[str, Any] | None = None) -> dict[str, Any]:
    """Writes the final report of one case into report_dir. Returns a small summary (no identity).

    frames is the DICOM frame choice of the user (ed_frame, es_frame, auto), or None.
    """
    import time

    case = json.loads((out_dir / "case.json").read_text(encoding="utf-8"))
    pipe = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    consent = bool(intake.pop("cloud_consent", False))
    patient = build_patient(intake, case, demo=demo)
    facts = exam_facts(out_dir, case, frames, demo=demo)
    if facts["ed_frame"] is not None:
        patient["exam_frames"] = {"ed": facts["ed_frame"], "es": facts["es_frame"], "source": facts["frame_source"],
                                  "auto_ed": facts["auto_ed"], "auto_es": facts["auto_es"]}
    metrics = metrics_from_pipeline(case, pipe)
    cls = classification_from_pipeline(case, pipe)
    figures = figures_from(out_dir)

    t0 = time.perf_counter()
    draft = rpt.generate_report(cls, metrics, patient, out_dir=str(report_dir), make_pdf=False, write_files=False)
    _step(on_step, "report_draft", "ok", t0)

    t0 = time.perf_counter()
    m5 = run_module5(draft["module5_input"], llm, generate_fn=generate_fn, arms_file=arms_file, index_dir=index_dir,
                     intake=intake, cloud_consent=consent)
    _step(on_step, "module5", m5.get("status") or "failed", t0)

    t0 = time.perf_counter()
    final = rpt.generate_report(cls, metrics, patient, out_dir=str(report_dir), make_pdf=True, module5_output=m5,
                                figures=figures)
    extra = {"exam": facts, "pipeline_status": pipe.get("status"),
             "pipeline_reasons": pipe.get("reasons") or [], "figures": sorted(figures),
             "patient_view": patient_view(patient, metrics)}
    path = report_dir / "report.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update(extra)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _step(on_step, "report_final", "ok" if "pdf" in final["report_files"] else "no_pdf", t0)
    return {"module5_status": m5.get("status"), "pdf": "pdf" in final["report_files"],
            "assessable": draft["module5_input"]["assessable"]}


def _step(on_step: Callable[[dict], None] | None, name: str, status: str, t0: float) -> None:
    import time

    if on_step is not None:
        on_step({"step": name, "status": status, "seconds": round(time.perf_counter() - t0, 2)})
