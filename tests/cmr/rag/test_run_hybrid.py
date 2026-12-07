"""Tests the run_arm retrieval switch offline (v1 unchanged, hybrid records trace, no overwrite)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cmr.rag.clients import LLMResponse
from cmr.rag.corpus import Passage
from cmr.rag.index import HashingEmbedder, VectorIndex
from cmr.rag.retrieve import RetrievalConfig, clear_retrieval_cache
from cmr.rag.run import hybrid_out_dir, run_arm


def _p(pid: str, doc: str, text: str) -> Passage:
    return Passage(
        passage_id=pid, doc_id=doc, source_file=f"{doc}.pdf", page=1, heading="H",
        chunk_index=0, token_count=len(text.split()), text=text,
    )


CORPUS = [
    _p("dcm_1", "dcm_doc", "Dilated cardiomyopathy diagnosis uses cardiac magnetic resonance LVEF and late gadolinium enhancement."),
    _p("dcm_2", "dcm_doc", "Genetic testing and family screening are recommended in dilated cardiomyopathy."),
    _p("dcm_3", "dcm_doc", "Primary prevention implantable cardioverter-defibrillator is advised when LVEF is 35 percent or less."),
    _p("hcm_1", "hcm_doc", "Hypertrophic cardiomyopathy shows maximal wall thickness 15 mm on cardiac magnetic resonance."),
    _p("minf_1", "mi_doc", "Myocardial infarction scar on late gadolinium enhancement shows viability."),
    _p("nor_1", "ref_doc", "Normal reference values for left ventricular volumes and ejection fraction in cardiac magnetic resonance."),
    _p("acs_1", "acs_2023_esc", "Acute coronary syndromes management with antiplatelet therapy."),
]


def _case() -> dict[str, Any]:
    return {
        "case_id": "case_0123456789ab",
        "clinical_metrics": {
            "lv_ef_pct": {"value": 31.37},
            "lv_edvi_ml_m2": {"value": 143.91},
            "lv_mass_index_g_m2": {"value": 99.77},
            "rv_ef_pct": {"value": 55.0},
        },
        "disease_candidates": {
            "decision_status": "confident",
            "top_candidate": "DCM",
            "candidate_ranking": ["DCM", "MINF", "HCM"],
            "class_scores": {"DCM": 0.5, "MINF": 0.4, "HCM": 0.1},
            "top_margin": 0.1,
        },
    }


class StubClient:
    def generate(self, prompt: Any, *, model: str, temperature: float = 0.0, max_tokens: int = 1024) -> LLMResponse:
        return LLMResponse(
            text="{}", model=model, provider="gemini", latency_s=0.1, input_tokens=1,
            output_tokens=1, total_tokens=2, finish_reason="STOP", status_code=200,
        )

    def list_models(self) -> list[str]:
        return ["m"]


ARMS = {
    "defaults": {"temperature": 0.0, "max_tokens": 64, "top_k": 3},
    "providers": {},
    "arms": {
        "R": {"provider": "gemini", "place": "p", "model": "m", "rag": True},
        "N": {"provider": "gemini", "place": "p", "model": "m", "rag": False},
    },
}


@pytest.fixture()
def setup(tmp_path: Path):
    clear_retrieval_cache()
    idx = VectorIndex(None, embedder=HashingEmbedder())
    idx.upsert_passages(CORPUS)
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps(_case()) + "\n", encoding="utf-8")
    return idx, cases, tmp_path / "runs"


def _run(setup, arm: str = "R", arms: dict[str, Any] | None = None, **kw: Any) -> dict[str, Any]:
    idx, cases, runs = setup
    return run_arm(arm, cases, out_dir=runs, arms_config=arms or ARMS, client=StubClient(),
                   vector_index=idx, use_dotenv=False, env={}, **kw)


def _rows(path: str) -> list[dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def test_v1_default_unchanged(setup) -> None:
    res = _run(setup)
    assert "retrieval" not in res
    assert Path(res["output_path"]).parent == setup[2].resolve()
    row = _rows(res["output_path"])[0]
    assert isinstance(row["query"], str) and row["query"]
    assert "queries" not in row and "retrieval" not in row and "retrieval_trace" not in row
    row2 = _rows(_run(setup, retrieval="v1")["output_path"])[0]
    assert row2["retrieved_passage_ids"] == row["retrieved_passage_ids"]
    assert set(row2) == set(row)


def test_hybrid_records_trace_and_uses_separate_folder(setup) -> None:
    v1 = _run(setup)
    v1_bytes = Path(v1["output_path"]).read_bytes()
    res = _run(setup, retrieval="hybrid", retrieval_config=RetrievalConfig())
    out = Path(res["output_path"])
    assert res["retrieval"] == "hybrid"
    assert out.parent.name == "runs_hybrid"
    assert out.parent == hybrid_out_dir(setup[2]).resolve()
    assert Path(v1["output_path"]).read_bytes() == v1_bytes  # v1 results stay untouched
    row = _rows(out)[0]
    assert "query" not in row and row["retrieval"] == "hybrid"
    assert len(row["queries"]) >= 2 and all({"text", "tag"} <= set(q) for q in row["queries"])
    assert row["retrieval_trace"]["passage_ids"] == row["retrieved_passage_ids"]
    assert 0 < len(row["retrieved_passage_ids"]) <= 3  # top_k from the arms defaults
    assert "acs_1" not in row["retrieved_passage_ids"]  # excluded document


def test_hybrid_from_arm_config_non_rag_and_bad_value(setup) -> None:
    arms = json.loads(json.dumps(ARMS))
    arms["arms"]["R"]["retrieval"] = "hybrid"
    assert Path(_run(setup, arms=arms)["output_path"]).parent.name == "runs_hybrid"
    plain = _run(setup, arm="N", retrieval="hybrid")  # without RAG the flag has no effect
    assert "retrieval" not in plain
    assert Path(plain["output_path"]).parent.name == "runs"
    with pytest.raises(ValueError, match="retrieval"):
        _run(setup, retrieval="bogus")


def test_hybrid_dry_run_reports_separate_path(setup) -> None:
    res = _run(setup, retrieval="hybrid", dry_run=True)
    assert res["retrieval"] == "hybrid"
    assert Path(res["output_path"]).parent.name == "runs_hybrid"
    assert not hybrid_out_dir(setup[2]).joinpath("R_measurements_only.jsonl").exists()
