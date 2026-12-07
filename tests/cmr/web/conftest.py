"""Fixtures for the web app tests: a fake run_diagnose, fake resources and no PDF browser. No model, no network."""
from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

import pytest

from cmr.web.app import create_app

ARMS = {
    "defaults": {"temperature": 0.0, "max_tokens": 64, "timeout_s": 5.0, "max_retries": 0},
    "providers": {
        "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta", "api_key_env": "GEMINI_API_KEY"},
        "omlx": {"base_url_env": "OMLX_BASE_URL", "default_base_url": "http://127.0.0.1:8000/v1", "api_key_env": "OMLX_API_KEY"},
    },
    "arms": {
        "D": {"provider": "omlx", "place": "local_omlx", "model": "template-model", "source_repo": "x/y",
              "revision": "abc", "rag": True, "temperature": 0.0},
    },
}
DCFG = {"input": {"max_bytes": 1 << 20, "max_files": 50}, "arm": "D", "index_dir": "data/rag/index"}

# PNG signature plus a few bytes: enough for the report and the file API.
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def _metric(value: float, unit: str) -> dict[str, Any]:
    return {"value": value, "unit": unit, "status": "pass", "reason": None}


def synthetic_case(height: float | None = 172.0, weight: float | None = 68.0) -> dict[str, Any]:
    """Returns a small case.json with made-up values (no dataset values)."""
    cm = {
        "bsa_m2": _metric(1.802, "m2"), "lv_edv_ml": _metric(150.0, "mL"), "lv_esv_ml": _metric(60.0, "mL"),
        "lv_sv_ml": _metric(90.0, "mL"), "lv_ef_pct": _metric(60.0, "%"), "rv_edv_ml": _metric(160.0, "mL"),
        "rv_esv_ml": _metric(70.0, "mL"), "rv_sv_ml": _metric(90.0, "mL"), "rv_ef_pct": _metric(56.3, "%"),
        "lv_edvi_ml_m2": _metric(83.2, "mL/m2"), "lv_esvi_ml_m2": _metric(33.3, "mL/m2"),
        "rv_edvi_ml_m2": _metric(88.8, "mL/m2"), "rv_esvi_ml_m2": _metric(38.8, "mL/m2"),
        "lv_mass_ed_g": _metric(110.0, "g"), "lv_mass_index_g_m2": _metric(61.0, "g/m2"),
        "ed_local_max_mm": _metric(11.0, "mm"),
    }
    names = ["basal_anterior", "basal_anteroseptal", "basal_inferoseptal", "basal_inferior", "basal_inferolateral",
             "basal_anterolateral", "mid_anterior", "mid_anteroseptal", "mid_inferoseptal", "mid_inferior",
             "mid_inferolateral", "mid_anterolateral", "apical_anterior", "apical_septal", "apical_inferior",
             "apical_lateral", "apex"]
    aha = [{"segment_id": i + 1, "segment_name": n, "level": n.split("_")[0], "status": "pass",
            "thickness_ED_mean_mm": 8.0, "thickness_ES_mean_mm": 11.0, "wall_thickening_pct": 37.5,
            "thickness_ED_max_mm": 10.0} for i, n in enumerate(names)]
    return {
        "schema_version": "1", "case_id": "synthetic",
        "metadata": {"ed_frame": 1, "es_frame": 10, "height_cm": height, "weight_kg": weight,
                     "spacing_mm": [1.5, 1.5, 10.0]},
        "qc": {"measurement_status": "pass", "aha_status": "pass"},
        "clinical_metrics": cm, "aha17": aha,
        "disease_candidates": {"decision_status": "review_required", "top_candidate": "NOR",
                               "candidate_ranking": ["NOR", "DCM", "HCM", "MINF", "RV"],
                               "class_scores": {"NOR": 0.7, "DCM": 0.1, "HCM": 0.1, "MINF": 0.05, "RV": 0.05},
                               "review_reasons": ["RESEARCH_CANDIDATE_REQUIRES_REVIEW"], "model_kind": "rf",
                               "feature_profile": "G11"},
    }


class FakeDiagnose:
    """Writes the files that run_diagnose writes and records the call. An optional gate blocks the run."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.gate: threading.Event | None = None
        self.seen_input: list[list[str]] = []
        self.raise_exc: Exception | None = None

    def __call__(self, input_path, out_dir, **kw):
        if self.gate is not None:
            self.gate.wait(10)
        if self.raise_exc is not None:
            raise self.raise_exc
        p = Path(input_path)
        self.seen_input.append(sorted(x.name for x in (p.iterdir() if p.is_dir() else [p])))
        self.calls.append({"input": p, **kw})
        out = Path(out_dir)
        out.mkdir(parents=True)
        for step in ("input_check", "cine_load", "postproc", "predict", "figures", "quality_gate", "retrieve",
                     "write_report"):
            kw["on_step"]({"step": step, "status": "ok", "seconds": 0.01})
        report = {"status": "no_ai_draft", "case_id": "abc123", "arm": kw["arm"], "reasons": []}
        (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
        (out / "report.html").write_text("<html>pipeline</html>", encoding="utf-8")
        for name in ("aha17.png", "mask_overlay.png", "volume_curve.png", "montage_ed_es.png"):
            (out / name).write_bytes(PNG)
        case = synthetic_case(kw.get("height_cm") or 172.0, kw.get("weight_kg") or 68.0)
        (out / "case.json").write_text(json.dumps(case), encoding="utf-8")
        return report


@pytest.fixture(autouse=True)
def no_pdf_browser(monkeypatch):
    """Writes a small PDF file instead of starting a browser."""
    from cmr.web import report as rpt

    def fake_build_pdf(md_text, html_text, pdf_path, html_path=None):
        Path(pdf_path).write_bytes(b"%PDF-1.4 test\n")
        return True, "PDF test"

    monkeypatch.setattr(rpt, "build_pdf", fake_build_pdf)


@pytest.fixture
def arms() -> dict[str, Any]:
    return ARMS


@pytest.fixture
def fake_diag() -> FakeDiagnose:
    return FakeDiagnose()


@pytest.fixture
def make_app(tmp_path, fake_diag):
    def _make(**kw):
        acdc = tmp_path / "ACDC"
        return create_app(
            cases_dir=tmp_path / "cases", settings_path=tmp_path / "settings" / "settings.json",
            acdc_dir=kw.pop("acdc_dir", acdc), diagnose_fn=kw.pop("diagnose_fn", fake_diag),
            resources=lambda use_ai: {"config": DCFG, "checkpoint": None, "classifier": None},
            diagnose_config=DCFG, arms_config=ARMS, **kw,
        )

    return _make


@pytest.fixture
def client(make_app):
    app = make_app()
    app.testing = True
    return app.test_client()
