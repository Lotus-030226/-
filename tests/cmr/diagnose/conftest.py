"""Shared fixtures for the diagnose tests: synthetic DICOM study, stub predictor, fake LLM client. No network."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # reuse the synthetic cine builder
import test_dicom_input as dicom_fixture  # noqa: E402

from cmr.rag.clients import LLMResponse  # noqa: E402
from cmr.rag.corpus import Passage  # noqa: E402
from cmr.rag.index import HashingEmbedder, VectorIndex  # noqa: E402

FAKE_NAME, FAKE_ID = dicom_fixture.FAKE_NAME, dicom_fixture.FAKE_ID
make_study = dicom_fixture._make_study


class StubPredictor:
    """Returns a clean heart: RV disc, LV ring, LV cavity whose radius follows the phase."""

    def __init__(self, empty: bool = False) -> None:
        self.empty = empty
        self.batch_size, self.slice_context = 8, 1

    def predict(self, image, spacing):
        mask = np.zeros(image.shape, dtype=np.uint8)
        if self.empty:
            return mask, {}
        p = int(round(float(image[0, 0, 0])))
        r = 11.0 - 5.0 * np.sin(np.pi * p / 9.0)
        ii, jj = np.indices(image.shape[:2])
        d = np.hypot(ii - 32, jj - 32)
        rv = (np.hypot(ii - 12, jj - 42) <= 8) & (d > 16.5)
        plane = np.zeros(image.shape[:2], dtype=np.uint8)
        plane[rv] = 1
        plane[d <= r + 5] = 2
        plane[d <= r] = 3
        mask[:] = plane[:, :, None]
        return mask, {}


class StubClassifier:
    def predict_one(self, features, *, qc_status, case_id):
        scores = {"NOR": 0.7, "MINF": 0.1, "DCM": 0.1, "HCM": 0.05, "RV": 0.05}
        return {
            "case_id": case_id, "decision_status": "candidate", "predicted_label": "NOR", "top_candidate": "NOR",
            "candidate_ranking": ["NOR", "MINF", "DCM", "HCM", "RV"], "class_scores": scores, "top_margin": 0.6,
            "entropy": 0.5, "review_reasons": [], "model_kind": "stub", "feature_profile": "G11", "limitations": [],
        }


class FakeClient:
    provider = "fake"

    def __init__(self, text_fn) -> None:
        self.text_fn = text_fn
        self.prompts = []

    def generate(self, prompt, *, model, temperature=0.0, max_tokens=1024):
        self.prompts.append(prompt)
        return LLMResponse(self.text_fn(prompt), model, "fake", 0.01, 10, 10, 20, "STOP", 200)

    def close(self):
        pass


def make_index(passage_text: str = "Normal LV ejection fraction is 57 to 77 percent.") -> VectorIndex:
    idx = VectorIndex(None, embedder=HashingEmbedder())
    idx.upsert_passages([
        Passage("doc1_p001_c01", "doc1", "doc1.pdf", 1, "Reference values", 0, 20, passage_text),
        Passage("doc1_p002_c01", "doc1", "doc1.pdf", 2, "Volumes", 1, 20, "Dilated left ventricle volume index thresholds."),
    ])
    return idx


def good_reply(passage_id: str = "doc1_p001_c01", extra_number: str = "") -> str:
    return json.dumps({
        "candidates": [{
            "name": "NOR",
            "rationale": f"Preserved ejection fraction, above 57 percent.{extra_number}",
            "case_evidence": [],
            "citations": [passage_id],
        }],
        "suggested_followups": ["Clinical correlation."],
        "caveats": ["Research candidates only, not a clinical diagnosis."],
    })


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("CMR_CASE_ID_PRIVATE_DIR", str(tmp_path / "private"))
    monkeypatch.setenv("CMR_RAG_NO_DOTENV", "1")


@pytest.fixture()
def pm():
    return pytest.importorskip("pydicom")


@pytest.fixture()
def study(pm, tmp_path):
    return make_study(pm, tmp_path / "patient_study_x", name=FAKE_NAME)


def factory_for(client):
    return lambda arm_cfg, providers, defaults: client
