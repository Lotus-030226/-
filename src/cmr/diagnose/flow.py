"""run_diagnose(): input check, cine load, post-processing, metrics, gate, RAG, LLM draft, validation, report."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import secrets as py_secrets
import time
from typing import Any, Callable
import zipfile

import numpy as np
import yaml

from cmr.data.dicom_io import NoCineSeriesError, VolumeBuildError
from cmr.data.phase_select import OrientationError, PhaseChoiceError, choose_ed_es, lv_cavity_volumes_ml
from cmr.data.volume_loader import default_case_id, is_nifti_path
from cmr.diagnose.figures import plot_slice_montage, plot_volume_curve, structure_volumes_ml
from cmr.diagnose.report_html import render_report_html
from cmr.diagnose.validate import NEEDS_REVIEW, OK, validate_reply
from cmr.paths import PROJECT_ROOT
from cmr.pipeline import CineAnalysis, _resolve_predictor, analyze_cine, is_acdc_case, predict_case
from cmr.seg.postproc import largest_component_3d
from cmr.utils.device import get_device_config

SCHEMA_VERSION = "1.0"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "diagnose.yaml"
_SOFT_ERRORS = {
    NoCineSeriesError: "SERIES_CHECK_FAILED",
    VolumeBuildError: "VOLUME_BUILD_FAILED",
    OrientationError: "ORIENTATION_NOT_FOUND",
    PhaseChoiceError: "PHASE_CHOICE_FAILED",
}
DISCLAIMER = (
    "本報告為研究用途的自動分析草稿，疾病項目僅為「候選」，不是臨床診斷。"
    "所有內容須由合格醫師複核與簽核後才能使用。"
)
LIMITS = [
    "分割與測量來自短軸 cine 影像的模型預測，未經人工輪廓校正。",
    "AHA 第 17 節段（心尖帽）無法由短軸 cine 取得，本報告不提供。",
    "疾病候選來自研究用分類器，只依本報告列出的測量值，不含臨床病史、心電圖或其他影像序列。",
    "AI 草稿由語言模型產生，可能出錯；自動檢查只比對字串與數字，不理解語意，也不認得中文數字（例如「五十五%」）。",
    "「完成」只代表自動檢查沒有發現問題，不代表內容正確。",
]


class DiagnoseInputError(ValueError):
    """The input failed the safety check. The message holds a fixed code and never a path."""


def load_diagnose_config(path: Path | str | None = None) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise ValueError("Invalid diagnose config")
    return cfg


# ---------------------------------------------------------------------------
# Step 1: input check
# ---------------------------------------------------------------------------


def _safe_member(name: str) -> bool:
    norm = name.replace("\\", "/")
    parts = norm.split("/")
    return not (norm.startswith("/") or re.match(r"^[A-Za-z]:", norm) or ".." in parts)


def check_input(path: Path | str, limits: dict[str, Any]) -> dict[str, Any]:
    """Checks suffix, size, file count and safe paths. Raises DiagnoseInputError with a fixed code."""
    p = Path(path)
    if not p.exists():
        raise DiagnoseInputError("INPUT_NOT_FOUND")
    max_bytes = int(limits.get("max_bytes", 2 << 30))
    max_files = int(limits.get("max_files", 20000))
    max_unzipped = int(limits.get("max_unzipped_bytes", 4 << 30))
    if p.is_dir():
        root = p.resolve()
        n_files, total = 0, 0
        for dirpath, _dirs, files in os.walk(root, followlinks=False):
            for f in files:
                fp = Path(dirpath) / f
                if fp.is_symlink() and root not in fp.resolve().parents:
                    raise DiagnoseInputError("UNSAFE_PATH")
                n_files += 1
                total += fp.stat().st_size
                if n_files > max_files:
                    raise DiagnoseInputError("TOO_MANY_FILES")
                if total > max_bytes:
                    raise DiagnoseInputError("INPUT_TOO_LARGE")
        if n_files == 0:
            raise DiagnoseInputError("EMPTY_INPUT")
        return {"kind": "folder", "n_files": n_files, "bytes": total}
    name = p.name.lower()
    suffixes = tuple(s.lower() for s in limits.get("file_suffixes", [".zip", ".dcm", ".ima", ".nii", ".nii.gz"]))
    if not name.endswith(suffixes):
        raise DiagnoseInputError("UNSUPPORTED_FILE_TYPE")
    size = p.stat().st_size
    if size > max_bytes:
        raise DiagnoseInputError("INPUT_TOO_LARGE")
    if name.endswith(".zip"):
        try:
            with zipfile.ZipFile(p) as zf:
                infos = zf.infolist()
        except zipfile.BadZipFile as exc:
            raise DiagnoseInputError("BAD_ZIP") from exc
        if len(infos) > max_files:
            raise DiagnoseInputError("TOO_MANY_FILES")
        if not all(_safe_member(i.filename) for i in infos):
            raise DiagnoseInputError("UNSAFE_PATH")
        if sum(i.file_size for i in infos) > max_unzipped:
            raise DiagnoseInputError("INPUT_TOO_LARGE")
        return {"kind": "zip", "n_files": len(infos), "bytes": size}
    return {"kind": "nifti" if is_nifti_path(p) else "file", "n_files": 1, "bytes": size}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _StepLog:
    """Records step name, status and seconds. Details hold fixed codes only."""

    def __init__(self, on_step: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.steps: list[dict[str, Any]] = []
        self._t0 = time.perf_counter()
        self._on_step = on_step

    def add(self, name: str, status: str, seconds: float, detail: str | None = None) -> None:
        item: dict[str, Any] = {"step": name, "status": status, "seconds": round(seconds, 3)}
        if detail:
            item["detail"] = detail
        self.steps.append(item)
        if self._on_step is not None:
            try:
                self._on_step(dict(item))
            except Exception:  # a progress listener must never stop the run
                pass

    def run(self, name: str, fn: Callable[[], Any]) -> Any:
        t = time.perf_counter()
        try:
            out = fn()
        except Exception:
            self.add(name, "error", time.perf_counter() - t)
            raise
        self.add(name, "ok", time.perf_counter() - t)
        return out

    def total(self) -> float:
        return round(time.perf_counter() - self._t0, 3)


class _LccPredictor:
    """Wraps a predictor and keeps the largest 3D component of each class (ACDC path)."""

    def __init__(self, base: Any) -> None:
        self._base = base

    def predict(self, *args: Any, **kwargs: Any):
        mask, extra = self._base.predict(*args, **kwargs)
        return largest_component_3d(mask), extra

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _postprocess(analysis: CineAnalysis, ed_frame: int | None, es_frame: int | None) -> CineAnalysis:
    masks = np.stack(
        [largest_component_3d(analysis.masks[..., t]) for t in range(analysis.masks.shape[3])], axis=3
    ).astype(np.uint8)
    volumes = lv_cavity_volumes_ml(masks, analysis.spacing_mm)
    choice = choose_ed_es(
        volumes,
        ed=None if ed_frame is None else ed_frame - 1,
        es=None if es_frame is None else es_frame - 1,
        strict=False,
    )
    return dataclasses.replace(analysis, masks=masks, choice=choice)


def _make_qc_figures(dest: Path, ipath: Path, acdc: bool, analysis: CineAnalysis | None, case: dict[str, Any],
                     log: _StepLog) -> list[str]:
    """Writes volume_curve.png and montage_ed_es.png. Returns the file names written. Never raise."""
    try:
        cm = case.get("clinical_metrics") or {}
        bsa = (cm.get("bsa_m2") or {}).get("value")
        rv_ef = cm.get("rv_ef_pct") or {}
        rv_ok = rv_ef.get("status") != "fail" and (cm.get("rv_edv_ml") or {}).get("value") is not None
        cid = case.get("case_id")
        if analysis is not None:
            ed, es = analysis.choice.ed, analysis.choice.es
            n_t = analysis.masks.shape[3]
            lv = structure_volumes_ml(analysis.masks, analysis.spacing_mm, 3)
            rv = structure_volumes_ml(analysis.masks, analysis.spacing_mm, 1) if rv_ok else None
            plot_volume_curve(
                dest / "volume_curve.png", phases=list(range(1, n_t + 1)), lv_ml=lv, rv_ml=rv,
                ed_phase=ed + 1, es_phase=None if es is None else es + 1, bsa_m2=bsa, case_id=cid,
            )
            plot_slice_montage(
                dest / "montage_ed_es.png", ed_image=analysis.data[..., ed], ed_mask=analysis.masks[..., ed],
                es_image=None if es is None else analysis.data[..., es],
                es_mask=None if es is None else analysis.masks[..., es],
                spacing_mm=analysis.spacing_mm, ed_phase=ed + 1, es_phase=None if es is None else es + 1, case_id=cid,
            )
        elif acdc:
            import nibabel as nib

            from cmr.data.acdc import find_patient_dir, get_phase_paths, load_nifti_volume, read_patient_metadata

            patient_dir = find_patient_dir(ipath, None)
            meta = read_patient_metadata(patient_dir)
            paths = get_phase_paths(patient_dir, meta)
            ed_img = load_nifti_volume(paths["ed_image"], is_mask=False)
            es_img = load_nifti_volume(paths["es_image"], is_mask=False)
            masks = np.asarray(nib.load(str(dest / "mask.nii.gz")).dataobj).astype(np.uint8)  # frame 0 ED, 1 ES
            sp = ed_img.spacing_mm
            lv = structure_volumes_ml(masks, sp, 3)
            rv = structure_volumes_ml(masks, sp, 1) if rv_ok else None
            plot_volume_curve(
                dest / "volume_curve.png", phases=[meta.ed_frame, meta.es_frame], lv_ml=lv, rv_ml=rv,
                ed_phase=meta.ed_frame, es_phase=meta.es_frame, bsa_m2=bsa, case_id=cid, two_phase=True,
            )
            plot_slice_montage(
                dest / "montage_ed_es.png", ed_image=ed_img.data, ed_mask=masks[..., 0], es_image=es_img.data,
                es_mask=masks[..., 1], spacing_mm=sp, ed_phase=meta.ed_frame, es_phase=meta.es_frame, case_id=cid,
            )
        else:
            return []
        return ["volume_curve.png", "montage_ed_es.png"]
    except Exception as exc:  # the figures are a QC extra; the report must still be written
        for name in ("volume_curve.png", "montage_ed_es.png"):
            (dest / name).unlink(missing_ok=True)
        log.add("figures", "error", 0.0, type(exc).__name__)
        return []


def _sha12(path: Path | str | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _versions() -> dict[str, Any]:
    import torch

    try:
        from importlib.metadata import version

        cmr_v = version("cardiac-mri-diagnosis")
    except Exception:
        cmr_v = None
    return {"cmr": cmr_v, "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__}


def _clean_msg(exc: BaseException) -> str:
    return re.sub(r"\s+", " ", str(exc)).strip()[:600]


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def quality_gate(case: dict[str, Any]) -> list[str]:
    """Returns the reasons why a case is not reliable. An empty list means the case may go to the LLM."""
    reasons: list[str] = []
    qc = case.get("qc") or {}
    meta = case.get("metadata") or {}
    if qc.get("measurement_status") == "fail":
        reasons.append("QC_MEASUREMENT_FAIL")
    if qc.get("aha_status") == "fail":
        reasons.append("QC_AHA_FAIL")
    pc = meta.get("phase_choice")
    if isinstance(pc, dict) and not pc.get("reliable", True):
        reasons.append(f"PHASE_CHOICE_NOT_RELIABLE:{pc.get('reason')}")
    if meta.get("es_frame") is None:
        reasons.append("NO_ES_PHASE")
    return reasons


# ---------------------------------------------------------------------------
# Retrieval and LLM
# ---------------------------------------------------------------------------


def _load_index(index_dir: Path, cfg: dict[str, Any], embedder: Any):
    from cmr.rag.index import VectorIndex, resolve_embedder

    manifest_file = index_dir / "index_manifest.json"
    if not manifest_file.is_file():
        raise FileNotFoundError("INDEX_MISSING")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    emb = embedder or resolve_embedder(
        str(manifest.get("embedding_model") or cfg.get("embedding_model")),
        revision=manifest.get("embedding_revision") or cfg.get("embedding_revision"),
    )
    index = VectorIndex(index_dir, embedder=emb)
    if index.count() == 0:
        raise FileNotFoundError("INDEX_EMPTY")
    return index


def _retrieve(
    index: Any, case: dict[str, Any], top_k: int, min_score: float = 0.0, mode: str = "hybrid"
) -> tuple[list[Any], list[str], str, dict[str, Any]]:
    """Returns (passages, dropped ids, baseline query, trace).

    mode "dense" uses one dense query with the cosine threshold. mode "hybrid" fuses the
    case-aware multi-query dense and BM25 lists by RRF (cmr.rag.retrieve); the RRF score is no cosine,
    so the min_score threshold does not apply there. The trace holds query tags and passage ids only.
    """
    from cmr.rag.clients import get_registered_salts, get_registered_secrets
    from cmr.rag.index import build_query_from_case
    from cmr.rag.prompt import scan_passage_text

    query = build_query_from_case(case)
    salts, secrets = get_registered_salts(), get_registered_secrets()
    if mode == "dense":
        candidates = [p for p in index.query(query, top_k=top_k) if p.score >= min_score]
        trace: dict[str, Any] = {"mode": "dense", "query_tags": ["baseline"]}
    else:
        from cmr.rag.retrieve import RetrievalConfig, retrieve_for_case

        rcfg = RetrievalConfig.from_yaml().with_changes(top_k=top_k)
        candidates, full = retrieve_for_case(case, index, rcfg)
        trace = {"mode": "hybrid", "query_tags": [q["tag"] for q in full["queries"]]}
    kept, dropped = [], []
    for passage in candidates:
        if sum(scan_passage_text(passage, salts=salts, secrets=secrets).values()) > 0:
            dropped.append(passage.passage_id)
        else:
            kept.append(passage)
    trace["passage_ids"] = [p.passage_id for p in candidates]
    return kept, dropped, query, trace


def _draft_with_llm(
    clean_case: dict[str, Any],
    passages: list[Any],
    *,
    arm_name: str,
    arm_cfg: dict[str, Any],
    arms: dict[str, Any],
    cfg: dict[str, Any],
    input_level: str,
    client_factory: Callable[..., Any] | None,
) -> dict[str, Any]:
    from cmr.rag.clients import (
        LLMClientError,
        build_client_for_arm,
        get_registered_salts,
        get_registered_secrets,
        load_rag_env,
        mask_registered_secrets,
        provider_secret_env_names,
    )
    from cmr.rag.prompt import build_messages, parse_and_repair_json
    from cmr.rag.run import _mask_json_value

    defaults, providers = arms.get("defaults") or {}, arms.get("providers") or {}
    arm_run = {**arm_cfg, "timeout_s": float(cfg.get("timeout_s", 300))}
    temperature = float(arm_cfg.get("temperature", defaults.get("temperature", 0.0)))
    max_tokens = int(cfg.get("max_tokens", arm_cfg.get("max_tokens", defaults.get("max_tokens", 1024))))
    model_id = str(arm_cfg["model"])
    prompt = build_messages(clean_case, input_level=input_level, retrieved_passages=passages)
    if client_factory is None:
        load_rag_env(extra_secret_keys=provider_secret_env_names(providers))
        client = build_client_for_arm(arm_run, providers, defaults)
    else:
        client = client_factory(arm_run, providers, defaults)
    out: dict[str, Any] = {"arm": arm_name, "model": model_id, "input_level": input_level, "attempts": 0}
    parsed = resp = None
    error = None
    try:
        for _ in range(1 + max(0, int(cfg.get("retry", 1)))):
            out["attempts"] += 1
            try:
                resp = client.generate(prompt, model=model_id, temperature=temperature, max_tokens=max_tokens)
            except LLMClientError as exc:
                error = type(exc).__name__
                continue
            error = None
            parsed = parse_and_repair_json(resp.text, finish_reason=resp.finish_reason)
            if parsed.schema_valid and not parsed.refused:
                break
    finally:
        if client_factory is None and hasattr(client, "close"):
            client.close()
    if resp is None or error:
        out.update(status="error", error=error or "NO_RESPONSE")
        return out
    secrets = (*get_registered_secrets(), *get_registered_salts())
    raw, _ = mask_registered_secrets(resp.text, secrets, min_len=8)
    safe_data, _ = _mask_json_value(parsed.data, secrets, min_len=8)
    safe_parsed = dataclasses.replace(parsed, data=safe_data)
    validation = validate_reply(safe_parsed, clean_case, passages, raw_text=raw)
    out.update(
        status=validation["status"],
        parsed=safe_data,
        validation=validation,
        finish_reason=resp.finish_reason,
        latency_s=round(resp.latency_s, 3),
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
    )
    if validation["status"] != OK:
        out["raw_response"] = raw  # the raw reply stays in report.json only
    return out


# ---------------------------------------------------------------------------
# Main flow
# ---------------------------------------------------------------------------


def run_diagnose(
    input_path: Path | str,
    out_dir: Path | str,
    *,
    height_cm: float | None = None,
    weight_kg: float | None = None,
    checkpoint: Path | str | None = None,
    classifier: Path | str | None = None,
    arm: str | None = None,
    index_dir: Path | str | None = None,
    postproc: str | None = None,
    series_uid: str | None = None,
    ed_frame: int | None = None,
    es_frame: int | None = None,
    orientation_guard: str = "auto",
    config: dict[str, Any] | None = None,
    pipeline_config: dict[str, Any] | None = None,
    predictor: Any = None,
    classifier_obj: Any = None,
    client_factory: Callable[..., Any] | None = None,
    embedder: Any = None,
    vector_index: Any = None,
    device: str | None = None,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Runs the whole chain and writes all files under out_dir. Returns the report dict.

    on_step gets a copy of each step record (step, status, seconds, detail) when the step ends.
    """
    cfg = config if config is not None else load_diagnose_config()
    arm_name = (arm if arm is not None else str(cfg.get("arm", "D"))).strip()
    use_ai = arm_name.lower() != "none"
    postproc_mode = postproc if postproc is not None else str(cfg.get("postproc", "lcc3d"))
    if postproc_mode not in ("lcc3d", "none"):
        raise ValueError("postproc must be lcc3d or none")

    log = _StepLog(on_step)
    info = log.run("input_check", lambda: check_input(input_path, cfg.get("input") or {}))
    if is_acdc_case(Path(input_path)) and not re.fullmatch(r"patient\d{3}", Path(input_path).resolve().name):
        # The folder name becomes the case id, so only the public ACDC pattern is allowed.
        raise DiagnoseInputError("ACDC_FOLDER_NAME_NOT_PATIENT_ID")
    dest = Path(out_dir)
    if dest.exists() and not dest.is_dir():
        raise DiagnoseInputError("OUT_PATH_NOT_DIRECTORY")
    if dest.exists() and any(dest.iterdir()):
        raise DiagnoseInputError("OUT_DIR_NOT_EMPTY")
    dest.mkdir(parents=True, exist_ok=True)

    arms: dict[str, Any] = {}
    arm_cfg: dict[str, Any] = {}
    if use_ai:
        from cmr.rag.run import load_arms_config

        arms_path = Path(cfg.get("arms_config", "configs/rag_arms.yaml"))
        arms = load_arms_config(arms_path if arms_path.is_absolute() else PROJECT_ROOT / arms_path)
        if arm_name not in (arms.get("arms") or {}):
            raise KeyError(f"Unknown arm {arm_name!r}")
        arm_cfg = arms["arms"][arm_name]
        if arm_cfg.get("rag") is not True:
            raise ValueError("diagnose needs an arm with rag: true")

    cfg_hash = hashlib.sha256(
        json.dumps({"cfg": cfg, "arm": arm_name, "postproc": postproc_mode}, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    run_log: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "versions": _versions(),
        "config_hash": cfg_hash,
        "arm": arm_name if use_ai else "none",
        "postproc": postproc_mode,
        "checkpoint_sha256_12": _sha12(checkpoint),
        "classifier_sha256_12": _sha12(classifier),
        "steps": log.steps,
    }
    try:
        report = _run(
            input_path, dest, info, cfg, log, arm_name, use_ai, arm_cfg, arms, postproc_mode, run_log,
            height_cm=height_cm, weight_kg=weight_kg, checkpoint=checkpoint, classifier=classifier,
            index_dir=index_dir, series_uid=series_uid, ed_frame=ed_frame, es_frame=es_frame,
            orientation_guard=orientation_guard, pipeline_config=pipeline_config, predictor=predictor,
            classifier_obj=classifier_obj, client_factory=client_factory, embedder=embedder,
            vector_index=vector_index, device=device,
        )
    finally:
        run_log["total_seconds"] = log.total()
        _write_json(dest / "run_log.json", run_log)
    return report


def _run(
    input_path, dest: Path, info, cfg, log: _StepLog, arm_name, use_ai, arm_cfg, arms, postproc_mode, run_log,
    *, height_cm, weight_kg, checkpoint, classifier, index_dir, series_uid, ed_frame, es_frame,
    orientation_guard, pipeline_config, predictor, classifier_obj, client_factory, embedder, vector_index, device,
) -> dict[str, Any]:
    cfg_device = get_device_config(device)
    ipath = Path(input_path)
    acdc = is_acdc_case(ipath)
    versions = run_log["versions"]
    base_report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "versions": versions,
        "arm": arm_name if use_ai else "none",
        "input_kind": "acdc" if acdc else info["kind"],
        "require_doctor_review": bool(cfg.get("require_doctor_review", True)),
        "disclaimer": DISCLAIMER,
        "limits": LIMITS,
        "sign_off": {"doctor_name": None, "decision": None, "signature": None, "date": None},
    }

    def not_reliable(case_id: str, reasons: list[str], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        report = {**base_report, "case_id": case_id, "status": "not_reliable", "reasons": reasons,
                  "ai_draft": {"status": "skipped", "reason": "quality_gate"}, **(extra or {})}
        return _finish(dest, report, log)

    # Steps 2 to 4: load, post-process, predict.
    seg_predictor = None
    analysis: CineAnalysis | None = None
    # Only ACDC patient folders keep their id. Every other input gets a salted hash, never a file name.
    safe_case_id = None if acdc else default_case_id(ipath, dicom=True)
    case_id_fallback = ipath.name if acdc else safe_case_id
    try:
        seg_predictor = predictor or _resolve_predictor(None, checkpoint, cfg_device, 8)
        if acdc:
            if postproc_mode == "lcc3d":
                seg_predictor = _LccPredictor(seg_predictor)
            log.add("cine_load", "skipped", 0.0, "acdc_folder")
            log.add("postproc", "ok" if postproc_mode == "lcc3d" else "skipped", 0.0, "inside_predict")
        else:
            analysis = log.run(
                "cine_load",
                lambda: analyze_cine(
                    ipath, seg_predictor, series_uid=series_uid, ed_frame=ed_frame, es_frame=es_frame,
                    orientation_guard=orientation_guard, strict_phases=False, case_id=safe_case_id,
                ),
            )
            if postproc_mode == "lcc3d":
                analysis = log.run("postproc", lambda: _postprocess(analysis, ed_frame, es_frame))
            else:
                log.add("postproc", "skipped", 0.0)
        case = log.run(
            "predict",
            lambda: predict_case(
                ipath, predictor=seg_predictor, classifier_path=classifier, classifier=classifier_obj,
                out_dir=dest, device_cfg=cfg_device, config=pipeline_config, analysis=analysis,
                height_cm=height_cm, weight_kg=weight_kg,
            ),
        )
    except tuple(_SOFT_ERRORS) as exc:
        code = next(c for t, c in _SOFT_ERRORS.items() if isinstance(exc, t))
        return not_reliable(case_id_fallback, [code], {"error_detail": _clean_msg(exc)})
    case = json.loads((dest / "case.json").read_text(encoding="utf-8"))
    case_id = case["case_id"]
    t_fig = time.perf_counter()
    qc_figures = _make_qc_figures(dest, ipath, acdc, analysis, case, log)
    if qc_figures:
        log.add("figures", "ok", time.perf_counter() - t_fig)

    # Step 5: quality gate.
    reasons = quality_gate(case)
    log.add("quality_gate", "ok" if not reasons else "failed", 0.0, ";".join(reasons) or None)
    qc_summary = {**(case.get("qc") or {})}
    orientation_unverified = qc_summary.get("aha_orientation") == "unverified"
    common = {
        "aha_orientation_unverified": orientation_unverified,
        "case_id": case_id,
        "metadata": {k: v for k, v in (case.get("metadata") or {}).items() if k != "mask_file"},
        "qc": qc_summary,
        "clinical_metrics": case["clinical_metrics"],
        "aha17": case["aha17"],
        "figures": {
            "aha17": "aha17.png", "mask_overlay": "mask_overlay.png",
            **({"volume_curve": "volume_curve.png", "montage_ed_es": "montage_ed_es.png"} if qc_figures else {}),
        },
    }
    if reasons:
        # Never keep a disease statement for an unreliable case.
        case["disease_candidates"] = {"decision_status": "withheld", "reason": "quality_gate"}
        _write_json(dest / "case.json", case)
        (dest / "disease_candidates.csv").unlink(missing_ok=True)
        if orientation_unverified:
            reasons = [*reasons, "aha_orientation_unverified"]
        return not_reliable(case_id, reasons, {**common, "disease_candidates": case["disease_candidates"]})
    common["disease_candidates"] = case.get("disease_candidates")

    # Steps 6 to 8: RAG, draft, validation.
    from cmr.rag.clients import register_salt_secret
    from cmr.rag.prompt import deidentify_case
    from cmr.rag.run import _has_classifier_output

    salt = os.environ.get("CMR_RAG_SALT") or py_secrets.token_hex(16)
    register_salt_secret(salt)
    prompt_case = {**case, "aha17": []} if orientation_unverified else case  # segment names would mislead
    _, clean_case = deidentify_case(prompt_case, salt=salt)
    top_k = int(cfg.get("top_k", 4))
    passages: list[Any] = []
    retrieval: dict[str, Any] = {"status": "skipped"}
    t = time.perf_counter()
    try:
        idx = vector_index
        if idx is None:
            ipath_idx = Path(index_dir) if index_dir else Path(cfg.get("index_dir", "data/rag/index"))
            ipath_idx = ipath_idx if ipath_idx.is_absolute() else PROJECT_ROOT / ipath_idx
            idx = _load_index(ipath_idx, cfg, embedder)
        min_score = float(cfg.get("min_retrieval_score", 0.60))
        mode = str(cfg.get("retrieval", "hybrid")).lower()
        if mode not in ("hybrid", "dense"):
            raise ValueError(f"retrieval must be hybrid or dense, got {mode!r}")
        passages, dropped, query, rtrace = _retrieve(idx, clean_case, top_k, min_score, mode)
        retrieval = {
            "status": "ok", "query": query, "dropped_passage_ids": dropped,
            "min_score": min_score if mode == "dense" else None, **rtrace,
        }
        if not passages:
            retrieval["note"] = "NO_PASSAGE_ABOVE_THRESHOLD"
        log.add("retrieve", "ok", time.perf_counter() - t)
    except FileNotFoundError as exc:
        retrieval = {"status": "skipped", "reason": str(exc)}
        log.add("retrieve", "skipped", time.perf_counter() - t, str(exc))
    retrieved_meta = [
        {"passage_id": p.passage_id, "doc_id": p.doc_id, "page": p.page, "heading": p.heading, "score": round(p.score, 4)}
        for p in passages
    ]

    status, ai = "no_ai_draft", {"status": "skipped", "reason": "arm_none"}
    out_reasons: list[str] = ["ARM_NONE"] if not use_ai else []
    if use_ai:
        if retrieval["status"] != "ok":
            ai = {"status": "skipped", "reason": retrieval.get("reason", "RETRIEVAL_FAILED")}
            out_reasons = [ai["reason"]]
            status = "error"
            log.add("llm", "skipped", 0.0, ai["reason"])
        else:
            level = str(cfg.get("input_level", "with_classifier"))
            if level == "with_classifier" and not _has_classifier_output(clean_case):
                level = "measurements_only"
            t = time.perf_counter()
            try:
                ai = _draft_with_llm(
                    clean_case, passages, arm_name=arm_name, arm_cfg=arm_cfg, arms=arms, cfg=cfg,
                    input_level=level, client_factory=client_factory,
                )
            except Exception as exc:  # the report is still written; only the class name is kept
                ai = {"arm": arm_name, "status": "error", "error": type(exc).__name__}
            if level != str(cfg.get("input_level", "with_classifier")):
                ai["input_level_note"] = "NO_CLASSIFIER_OUTPUT"
            log.add("llm", "ok" if ai["status"] != "error" else "error", time.perf_counter() - t)
            log.add("validate", ai["status"] if ai["status"] in (OK, NEEDS_REVIEW) else "skipped", 0.0)
            if ai["status"] == OK:
                status = "complete"
            elif ai["status"] == NEEDS_REVIEW:
                status = "needs_review"
            else:
                out_reasons = [f"LLM_{ai.get('error')}"]
                status = "error"
    if orientation_unverified:
        out_reasons = [*out_reasons, "aha_orientation_unverified"]
        if status == "complete":
            status = "needs_review"
    report = {
        **base_report, **common, "status": status, "reasons": out_reasons,
        "retrieval": {**retrieval, "passages": retrieved_meta}, "ai_draft": ai,
    }
    return _finish(dest, report, log)


def _finish(dest: Path, report: dict[str, Any], log: _StepLog) -> dict[str, Any]:
    t = time.perf_counter()
    _write_json(dest / "report.json", report)
    figures: dict[str, bytes] = {}
    for key, name in (("aha17", "aha17.png"), ("mask_overlay", "mask_overlay.png"),
                      ("volume_curve", "volume_curve.png"), ("montage_ed_es", "montage_ed_es.png")):
        if (dest / name).is_file():
            figures[key] = (dest / name).read_bytes()
    (dest / "report.html").write_text(render_report_html(report, figures), encoding="utf-8")
    log.add("write_report", "ok", time.perf_counter() - t)
    return report
