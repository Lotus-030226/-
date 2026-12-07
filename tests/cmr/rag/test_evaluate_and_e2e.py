"""Tests number consistency, citation checks, stats, resume and dedup, security, and the fake-server E2E CLI."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import threading
from typing import Any, Callable

import pytest
import yaml

from cmr.cli import main as cli_main
from cmr.rag.corpus import Passage
from cmr.rag.evaluate import (
    bootstrap_rate_ci,
    check_non_rag_citations,
    check_number_consistency,
    check_rag_citations,
    evaluate_arm_records,
    evaluate_experiment,
    holm_correction,
    mcnemar_test,
    wilson_rate_ci,
)
from cmr.rag.index import HashingEmbedder, VectorIndex
from cmr.rag.run import load_arms_config, load_cases_jsonl, make_cases, run_arm


def _make_case_payload(
    patient_id: str,
    *,
    lv_ef: float,
    lv_edvi: float,
    ed_max_mm: float,
    rv_ef: float,
    rv_edvi: float,
    wt_min: float,
    top_cand: str,
) -> dict[str, Any]:
    return {
        "schema_version": "2.0",
        "case_id": patient_id,
        "clinical_validation": False,
        "metadata": {"height_cm": 172.0, "weight_kg": 74.0, "spacing_mm": [1.5, 1.5, 10.0]},
        "qc": {"measurement_status": "warn", "aha_status": "pass"},
        "clinical_metrics": {
            "lv_ef_pct": {"value": lv_ef, "unit": "%", "status": "warn", "reason": "incomplete_coverage"},
            "lv_edvi_ml_m2": {"value": lv_edvi, "unit": "mL/m2", "status": "warn", "reason": "incomplete_coverage"},
            "lv_mass_index_g_m2": {"value": 98.0 if ed_max_mm >= 15.0 else 62.0, "unit": "g/m2", "status": "warn", "reason": "incomplete_coverage"},
            "ed_local_max_mm": {"value": ed_max_mm, "unit": "mm", "status": "pass", "reason": None},
            "ed_segment_iqr_mm": {"value": 4.2 if ed_max_mm >= 15.0 else 1.2, "unit": "mm", "status": "pass", "reason": None},
            "wt_segment_min_pct": {"value": wt_min, "unit": "%", "status": "pass", "reason": None},
            "wt_segment_iqr_pp": {"value": 30.0 if wt_min < 20.0 else 10.0, "unit": "pp", "status": "pass", "reason": None},
            "rv_ef_pct": {"value": rv_ef, "unit": "%", "status": "warn", "reason": "incomplete_coverage"},
            "rv_edvi_ml_m2": {"value": rv_edvi, "unit": "mL/m2", "status": "warn", "reason": "incomplete_coverage"},
            "rv_lv_ed_ratio": {"value": round(rv_edvi / lv_edvi, 2), "unit": "1", "status": "warn", "reason": "incomplete_coverage"},
        },
        "aha17": [
            {
                "case_id": patient_id,
                "segment_id": 13,
                "segment_name": "apical_anterior",
                "level": "apical",
                "status": "pass",
                "thickness_ED_mean_mm": 12.34,
                "thickness_ED_median_mm": ed_max_mm,
                "thickness_ES_median_mm": round(ed_max_mm * 1.25, 2),
                "wall_thickening_pct": wt_min,
                "coverage_ratio": 1.0,
            },
            {
                "case_id": patient_id,
                "segment_id": 17,
                "segment_name": "apical_cap",
                "level": "apical_cap",
                "status": "unavailable",
                "reason": "true_apical_cap_not_verifiable_from_acdc_sax",
                "thickness_ED_median_mm": None,
                "thickness_ES_median_mm": None,
                "wall_thickening_pct": None,
            },
        ],
        "disease_candidates": {
            "case_id": patient_id,
            "decision_status": "review_required",
            "top_candidate": top_cand,
            "candidate_ranking": [top_cand, "NOR", "MINF", "DCM", "HCM"],
            "class_scores": {
                c: (0.76 if c == top_cand else 0.06)
                for c in ("NOR", "MINF", "DCM", "HCM", "RV")
            },
            "top_margin": 0.70,
            "entropy": 0.55,
            "review_reasons": ["RESEARCH_CANDIDATE_REQUIRES_REVIEW"],
            "limitations": ["Research classification candidate, not a clinical diagnosis."],
        },
    }


def test_number_consistency_scans_all_fields_drops_units_segments_and_handles_empty() -> None:
    """Checks the number check in these cases.

    - It scans caveats and followups.
    - It drops mL/m^2 and segments.
    - It excludes unexposed fields.
    - It returns None for 0.
    """
    case = _make_case_payload(
        "case_001",
        lv_ef=28.43,
        lv_edvi=135.24,
        ed_max_mm=8.5,
        rv_ef=54.0,
        rv_edvi=78.0,
        wt_min=35.0,
        top_cand="DCM",
    )

    clean_report = {
        "candidates": [
            {
                "name": "DCM",
                "rationale": (
                    "In ESC 2023 guidelines, LV EF is 28.4% and LV EDVi is 135 mL/m^2 "
                    "across segments 13, 14, and 15 [esc_cm_2023_p012_c00]."
                ),
                "case_evidence": ["lv_ef_pct=28.4%", "lv_edvi_ml_m2=135.2 mL/m^2", '{"segment_id": 13, "wall_thickening_pct": 35.0}'],
                "citations": ["esc_cm_2023_p012_c00"],
            }
        ],
        "suggested_followups": ["Repeat cine CMR if LV EF remains 28.4%."],
        "caveats": ["AHA 17 is unavailable."],
    }
    ok = check_number_consistency(clean_report, case, ignore_passage_ids=["esc_cm_2023_p012_c00"])
    assert ok["total_numbers"] == 6
    assert ok["unsupported_numbers"] == 0
    assert ok["unsupported_rate"] == 0.0

    # Unexposed fields (thickness_ED_mean_mm=12.34, coverage_ratio=1.0, spacing_mm=1.5) must not pass.
    unexposed_report = {
        "candidates": [
            {
                "name": "DCM",
                "rationale": "Wall thickness mean is 12.34 mm with spacing 1.5 mm.",
                "case_evidence": ["lv_ef_pct=135.2%"],  # a wrong metric value for lv_ef_pct
                "citations": [],
            }
        ],
        "suggested_followups": ["Target 99.5% follow-up."],
        "caveats": ["Fake caveat number 88.8%."],
    }
    bad = check_number_consistency(unexposed_report, case)
    assert bad["total_numbers"] == 5
    assert bad["unsupported_numbers"] == 5
    assert bad["case_evidence_unsupported"] == 1
    assert bad["text_unsupported"] == 4

    # An empty denominator returns None, never 0.0.
    no_numbers_report = {
        "candidates": [{"name": "DCM", "rationale": "Reduced systolic function.", "case_evidence": [], "citations": []}],
        "suggested_followups": ["Clinical correlation."],
        "caveats": ["Research candidates only."],
    }
    empty = check_number_consistency(no_numbers_report, case)
    assert empty["total_numbers"] == 0
    assert empty["unsupported_rate"] is None


def test_non_rag_arms_share_corpus_guideline_thresholds() -> None:
    """Checks that non-RAG arms receive the same guideline threshold numbers from the corpus as RAG arms."""
    case = _make_case_payload(
        "case_001",
        lv_ef=28.4,
        lv_edvi=135.2,
        ed_max_mm=8.5,
        rv_ef=54.0,
        rv_edvi=78.0,
        wt_min=35.0,
        top_cand="DCM",
    )
    passage = Passage(
        passage_id="esc_cm_2023_p002_c00",
        doc_id="esc_cm_2023",
        source_file="esc_cm_2023.pdf",
        page=2,
        heading="Dilated Cardiomyopathy",
        chunk_index=0,
        token_count=12,
        text="LV ejection fraction below 40 percent and LV dilation characterize DCM.",
    )
    parsed = {
        "candidates": [
            {
                "name": "DCM",
                "rationale": "LV EF is 28.4%, which is below the 40% guideline threshold.",
                "case_evidence": ["lv_ef_pct=28.4%"],
                "citations": ["LV ejection fraction below 40 percent characterizes DCM"],
            }
        ],
        "suggested_followups": [],
        "caveats": [],
    }
    non_rag_rec = {
        "arm": "A",
        "input_level": "measurements_only",
        "model": "test",
        "provider": "gemini",
        "place": "gemini_api",
        "rag": False,
        "anon_id": "case_001",
        "parsed": parsed,
        "valid_json": True,
        "repaired": False,
        "schema_valid": True,
        "refused": False,
        "truncated": False,
        "retrieved_passage_ids": [],
        "error": None,
    }
    summary = evaluate_arm_records(
        [non_rag_rec],
        cases_by_id={"case_001": case},
        passage_lookup={passage.passage_id: passage},
    )
    assert summary["unsupported_number_rate"] == 0.0
    assert summary["unsupported_numbers"] == 0


def test_citation_checks_parse_colon_quotes_dehyphenate_and_count_uncited(tmp_path: Path) -> None:
    """Checks that the RAG citation check handles id: "quote" and hyphenated wraps, ignores unlinked rationale quotes and counts uncited items."""
    p1 = Passage(
        passage_id="esc_cm_2023_p001_c00",
        doc_id="esc_cm_2023",
        source_file="esc_cm_2023.pdf",
        page=1,
        heading="Hypertrophic Cardiomyopathy",
        chunk_index=0,
        token_count=16,
        text="Maximal left ventricular wall thickness of 15 mm or more with asym-\nmetric apical thickening defines HCM.",
    )
    p2 = Passage(
        passage_id="esc_cm_2023_p002_c00",
        doc_id="esc_cm_2023",
        source_file="esc_cm_2023.pdf",
        page=2,
        heading="Dilated Cardiomyopathy",
        chunk_index=0,
        token_count=14,
        text="Left ventricular dilation and ejection fraction below 40 percent support dilated cardiomyopathy.",
    )
    lookup = {p1.passage_id: p1, p2.passage_id: p2}

    rag_good = {
        "candidates": [
            {
                "name": "HCM",
                "rationale": 'Note: "unlinked clinical phrase not in guideline" should not be checked.',
                "case_evidence": [],
                "citations": ['esc_cm_2023_p001_c00: "asymmetric apical thickening defines HCM"'],
            }
        ]
    }
    res_good = check_rag_citations(rag_good, retrieved_passage_ids=["esc_cm_2023_p001_c00"], passage_lookup=lookup)
    assert res_good["total_citations"] == 1
    assert res_good["valid_citations"] == 1
    assert res_good["citation_validity_rate"] == 1.0
    assert res_good["candidates_without_citations"] == 0

    rag_fake = {
        "candidates": [
            {
                "name": "HCM",
                "rationale": 'Claim "completely invented quote not in source" [esc_cm_2023_p001_c00].',
                "case_evidence": [],
                "citations": ["esc_cm_2023_p001_c00", "esc_cm_2023_p002_c00", "fabricated_id_p999_c00"],
            },
            {
                "name": "NOR",
                "rationale": "Candidate without any citations.",
                "case_evidence": [],
                "citations": [],
            },
        ]
    }
    res_fake = check_rag_citations(rag_fake, retrieved_passage_ids=["esc_cm_2023_p001_c00"], passage_lookup=lookup)
    assert res_fake["total_citations"] == 4
    assert res_fake["valid_citations"] == 1
    assert res_fake["invalid_citations"] == 3
    assert res_fake["citation_validity_rate"] == pytest.approx(0.25)
    assert res_fake["candidates_total"] == 2
    assert res_fake["candidates_without_citations"] == 1
    assert res_fake["uncited_candidate_rate"] == pytest.approx(0.5)

    # Runs the non-RAG citation check against the numpy vector index.
    embedder = HashingEmbedder(dim=256)
    index = VectorIndex(tmp_path / "idx", embedder=embedder)
    index.upsert_passages([p1, p2])
    non_rag_report = {
        "candidates": [
            {
                "name": "HCM",
                "rationale": "Hypertrophic cardiomyopathy.",
                "case_evidence": [],
                "citations": [
                    "Maximal left ventricular wall thickness of 15 mm or more with asymmetric apical thickening defines HCM",
                    "Banana recipe baking temperature 350 degrees",
                ],
            }
        ]
    }
    res_nr = check_non_rag_citations(non_rag_report, vector_index=index, similarity_threshold=0.55)
    assert res_nr["total_citations"] == 2
    assert res_nr["valid_citations"] == 1
    assert res_nr["invalid_citations"] == 1
    assert res_nr["citation_validity_rate"] == pytest.approx(0.5)


def test_bootstrap_wilson_mcnemar_and_holm_validation() -> None:
    """Checks that stats validate n_boot and alpha, use the Wilson CI at 0% and 100%, and apply the Holm correction."""
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_rate_ci([1, 0, 1], n_boot=0)
    with pytest.raises(ValueError, match="alpha"):
        bootstrap_rate_ci([1, 0, 1], alpha=1.0)
    with pytest.raises(ValueError, match="n_boot"):
        mcnemar_test([1, 0], [1, 1], n_boot=0)
    with pytest.raises(ValueError, match="alpha"):
        mcnemar_test([1, 0], [1, 1], alpha=0.0)

    # The rates 100% and 0% give non-degenerate Wilson intervals.
    ci_all_one = bootstrap_rate_ci([1] * 10, n_boot=200, seed=42)
    ci_all_zero = bootstrap_rate_ci([0] * 10, n_boot=200, seed=42)
    assert ci_all_one == wilson_rate_ci(10, 10)
    assert ci_all_zero == wilson_rate_ci(0, 10)
    assert ci_all_one[0] < 1.0 and ci_all_one[1] == pytest.approx(1.0)
    assert ci_all_zero[0] == pytest.approx(0.0) and ci_all_zero[1] > 0.0

    # Holm step-down adjustment
    adj = holm_correction([0.01, 0.04, 0.03, None])
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)
    assert adj[3] is None

    a = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
    b = [1, 1, 1, 1, 1, 1, 1, 0, 1, 1]
    res = mcnemar_test(a, b, n_boot=500, seed=42)
    assert res["n_paired"] == 10
    assert res["n01"] == 7
    assert res["n10"] == 0
    assert res["diff"] == pytest.approx(0.7)
    assert res["p_value"] < 0.02
    assert res["ci95_low"] > 0.0


def test_raw_folder_rejected_symlinks_rejected_and_local_salt_generated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks the run and make_cases behavior.

    - run rejects a raw case folder.
    - make_cases rejects external symlinks.
    - make_cases creates a local salt and removes stale labels.
    """
    monkeypatch.delenv("CMR_RAG_SALT", raising=False)
    cases_src = tmp_path / "raw_cases"
    p_dir = cases_src / "patient101"
    p_dir.mkdir(parents=True)
    payload = _make_case_payload("patient101", lv_ef=30.0, lv_edvi=130.0, ed_max_mm=8.0, rv_ef=55.0, rv_edvi=75.0, wt_min=35.0, top_cand="DCM")
    # Removes case_id to confirm that make_cases restores it from the folder name.
    del payload["case_id"]
    (p_dir / "case.json").write_text(json.dumps(payload), encoding="utf-8")

    # load_cases_jsonl and run_arm must reject a raw folder.
    with pytest.raises(ValueError, match="de-identified cases.jsonl"):
        load_cases_jsonl(cases_src)

    # make_cases without CMR_RAG_SALT creates a random local rag_salt.key once and reuses it.
    out_dir = tmp_path / "cases_out"
    (out_dir).mkdir()
    stale_labels = out_dir / "labels.json"
    stale_labels.write_text('{"old": "DCM"}\n', encoding="utf-8")

    res1 = make_cases(out_dir=out_dir, cases_dir=cases_src, use_dotenv=False)
    salt_file = out_dir / "rag_salt.key"
    assert salt_file.is_file()
    salt1 = salt_file.read_text(encoding="utf-8").strip()
    assert len(salt1) == 64
    assert not stale_labels.exists()  # make_cases removes a stale labels.json when no label source exists.
    assert res1["n_cases"] == 1

    # A second run reuses the same salt.
    make_cases(out_dir=out_dir, cases_dir=cases_src, use_dotenv=False)
    assert salt_file.read_text(encoding="utf-8").strip() == salt1

    # A symlink that escapes cases_dir must fail.
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (cases_src / "evil_link.json").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        make_cases(out_dir=out_dir, cases_dir=cases_src, use_dotenv=False)


def test_resume_cleans_damaged_last_line_and_deduplicates_records(tmp_path: Path) -> None:
    """Checks that run_arm --resume drops a damaged last line and stale error rows, and that evaluate deduplicates by anon_id."""
    cases_jsonl = tmp_path / "cases.jsonl"
    c1 = _make_case_payload("case_aaaa11112222", lv_ef=28.0, lv_edvi=140.0, ed_max_mm=8.0, rv_ef=52.0, rv_edvi=75.0, wt_min=35.0, top_cand="DCM")
    c2 = _make_case_payload("case_bbbb33334444", lv_ef=62.0, lv_edvi=76.0, ed_max_mm=8.2, rv_ef=57.0, rv_edvi=76.0, wt_min=45.0, top_cand="NOR")
    cases_jsonl.write_text(json.dumps(c1) + "\n" + json.dumps(c2) + "\n", encoding="utf-8")

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    out_jsonl = runs_dir / "A_measurements_only.jsonl"
    # Pre-seeds an error row for case 1, a completed row for case 2 and a damaged truncated last line.
    err_row = {"arm": "A", "input_level": "measurements_only", "rag": False, "anon_id": "case_aaaa11112222", "error": "timeout"}
    ok_row = {
        "arm": "A",
        "input_level": "measurements_only",
        "rag": False,
        "anon_id": "case_bbbb33334444",
        "parsed": {"candidates": [{"name": "NOR", "rationale": "Normal.", "case_evidence": [], "citations": []}], "suggested_followups": [], "caveats": []},
        "valid_json": True,
        "repaired": False,
        "schema_valid": True,
        "refused": False,
        "truncated": False,
        "error": None,
    }
    out_jsonl.write_text(
        json.dumps(err_row) + "\n" + json.dumps(ok_row) + "\n" + '{"arm": "A", "anon_id": "case_broken',
        encoding="utf-8",
    )

    class StubClient:
        provider = "gemini"

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: Any, *, model: str, temperature: float = 0.0, max_tokens: int = 1024) -> Any:
            from cmr.rag.clients import LLMResponse
            from cmr.rag.prompt import DeidentifiedPrompt

            assert isinstance(prompt, DeidentifiedPrompt)
            self.calls += 1
            return LLMResponse(
                text=json.dumps({
                    "candidates": [{"name": "DCM", "rationale": "LV EF 28.0%.", "case_evidence": ["lv_ef_pct=28.0%"], "citations": []}],
                    "suggested_followups": [],
                    "caveats": [],
                }),
                model=model,
                provider="gemini",
                latency_s=0.1,
                input_tokens=10,
                output_tokens=10,
                total_tokens=20,
                finish_reason="STOP",
                status_code=200,
            )

        def list_models(self) -> list[str]:
            return ["test-model"]

    arms_cfg = {
        "defaults": {"temperature": 0.0, "max_tokens": 256},
        "providers": {},
        "arms": {
            "A": {
                "provider": "gemini",
                "place": "gemini_api",
                "model": "test-model",
                "subfolder": "4-bit",
                "rag": False,
                "input_cost_per_1m_usd": None,
                "output_cost_per_1m_usd": None,
            }
        },
    }
    stub = StubClient()
    res = run_arm(
        "A",
        cases_jsonl,
        out_dir=runs_dir,
        arms_config=arms_cfg,
        input_level="measurements_only",
        client=stub,
        resume=True,
    )
    assert stub.calls == 1
    assert res["n_skipped"] == 1
    assert res["n_written"] == 1
    assert res["subfolder"] == "4-bit"

    # The rewritten JSONL has exactly 2 clean rows (no error row, no damaged line). Cost is None.
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert {r["anon_id"] for r in lines} == {"case_aaaa11112222", "case_bbbb33334444"}
    assert all(r["error"] is None for r in lines)
    rerun_row = [r for r in lines if r["anon_id"] == "case_aaaa11112222"][0]
    assert rerun_row["estimated_cost_usd"] is None
    assert rerun_row["subfolder"] == "4-bit"

    # evaluate_arm_records keeps the last row of a duplicate anon_id and rejects mixed arm or level.
    dup_summary = evaluate_arm_records(
        [err_row, ok_row, rerun_row],
        cases_by_id={"case_aaaa11112222": c1, "case_bbbb33334444": c2},
        labels_by_id={"case_aaaa11112222": "DCM", "case_bbbb33334444": "NOR"},
    )
    assert dup_summary["n_cases"] == 2
    assert dup_summary["n_labeled"] == 2
    assert dup_summary["top1_accuracy"] == pytest.approx(1.0)
    assert dup_summary["error_rate"] == 0.0

    mixed_row = dict(ok_row, arm="B")
    with pytest.raises(ValueError, match="mixed"):
        evaluate_arm_records([ok_row, mixed_row], cases_by_id={"case_bbbb33334444": c2})

    # The string 'rag: "false"' in config must raise ValueError.
    bad_cfg = tmp_path / "bad_arms.yaml"
    bad_cfg.write_text(
        yaml.safe_dump({"arms": {"X": {"provider": "gemini", "model": "m", "rag": "false"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="boolean"):
        load_arms_config(bad_cfg)


def test_evaluate_rejects_run_symlink_escape_and_missing_rag_index(tmp_path: Path) -> None:
    """Checks that evaluate_experiment rejects symlinks that leave runs_dir, and errors when a RAG arm has no passage lookup."""
    cases_jsonl = tmp_path / "cases.jsonl"
    c1 = _make_case_payload("case_aaaa11112222", lv_ef=28.0, lv_edvi=140.0, ed_max_mm=8.0, rv_ef=52.0, rv_edvi=75.0, wt_min=35.0, top_cand="DCM")
    cases_jsonl.write_text(json.dumps(c1) + "\n", encoding="utf-8")

    # An external symlink in runs_dir must fail.
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    outside = tmp_path / "outside.jsonl"
    outside.write_text("{}\n", encoding="utf-8")
    (runs_dir / "escape.jsonl").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        evaluate_experiment(runs_dir, cases_jsonl, out_dir=tmp_path / "eval")

    # A RAG arm evaluated without passage index must fail with ValueError.
    (runs_dir / "escape.jsonl").unlink()
    rag_rec = {
        "arm": "C",
        "input_level": "measurements_only",
        "rag": True,
        "anon_id": "case_aaaa11112222",
        "parsed": {"candidates": [{"name": "DCM", "rationale": "DCM.", "case_evidence": [], "citations": ["p1"]}], "suggested_followups": [], "caveats": []},
        "valid_json": True,
        "schema_valid": True,
        "retrieved_passage_ids": ["p1"],
    }
    (runs_dir / "C_measurements_only.jsonl").write_text(json.dumps(rag_rec) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="passage lookup"):
        evaluate_experiment(runs_dir, cases_jsonl, out_dir=tmp_path / "eval", index_dir=tmp_path / "nonexistent_index")


def test_end_to_end_cli_with_fake_http_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    make_pdf: Callable[[Path, list[list[str]]], Path],
) -> None:
    """Checks the full CLI flow (build-index, make-cases, list-models, run, resume, evaluate) offline against a local fake HTTP server."""
    pytest.importorskip("pypdf")
    pytest.importorskip("httpx")

    secret_gemini = "AIzaSy-E2E-SECRET-GEMINI-5555"
    secret_omlx = "sk-e2e-secret-omlx-6666"

    # 1. Builds a synthetic PDF corpus.
    corpus_dir = tmp_path / "corpus"
    make_pdf(
        corpus_dir / "esc_cm_2023.pdf",
        [
            ["1. Dilated Ventricle", "Severely reduced LV ejection fraction below 40 percent with dilated left ventricle characterizes DCM."],
            ["2. Wall Thickening", "Asymmetric apical wall thickening above 15 mm characterizes HCM."],
            ["3. Right Ventricle", "Dilated right ventricle with reduced RV ejection fraction below 45 percent characterizes RV disease."],
            ["4. Regional Thinning", "Regional reduced wall thickening below 20 percent characterizes prior myocardial infarction."],
            ["5. Normal Reference", "Normal biventricular volumes and preserved LV ejection fraction above 55 percent indicate NOR."],
        ],
    )

    index_dir = tmp_path / "index"
    assert cli_main(
        [
            "rag",
            "build-index",
            "--corpus-dir",
            str(corpus_dir),
            "--index-dir",
            str(index_dir),
            "--embedding-model",
            "hashing",
            "--min-tokens",
            "10",
            "--max-tokens",
            "80",
            "--overlap-tokens",
            "4",
            "--overwrite",
        ]
    ) == 0

    # 2. Builds synthetic predicted cases and synthetic ACDC Info.cfg labels (one per class).
    cases_src = tmp_path / "predicted_cases"
    acdc_dir = tmp_path / "acdc"
    specs = [
        ("patient101", "DCM", 28.0, 140.0, 8.0, 52.0, 75.0, 35.0),
        ("patient102", "HCM", 65.0, 70.0, 19.0, 58.0, 72.0, 42.0),
        ("patient103", "RV", 58.0, 75.0, 8.0, 34.0, 130.0, 40.0),
        ("patient104", "MINF", 42.0, 96.0, 7.5, 54.0, 78.0, 10.0),
        ("patient105", "NOR", 62.0, 76.0, 8.2, 57.0, 76.0, 45.0),
    ]
    for pid, grp, lv_ef, lv_edvi, ed_max, rv_ef, rv_edvi, wt_min in specs:
        p_case_dir = cases_src / pid
        p_case_dir.mkdir(parents=True, exist_ok=True)
        payload = _make_case_payload(
            pid,
            lv_ef=lv_ef,
            lv_edvi=lv_edvi,
            ed_max_mm=ed_max,
            rv_ef=rv_ef,
            rv_edvi=rv_edvi,
            wt_min=wt_min,
            top_cand=grp,
        )
        (p_case_dir / "case.json").write_text(json.dumps(payload), encoding="utf-8")

        p_acdc = acdc_dir / "testing" / pid
        p_acdc.mkdir(parents=True, exist_ok=True)
        (p_acdc / "Info.cfg").write_text(
            f"ED: 1\nES: 10\nGroup: {grp}\nHeight: 172.0\nNbFrame: 20\nWeight: 74.0\n",
            encoding="utf-8",
        )

    cases_out = tmp_path / "rag_cases"
    monkeypatch.setenv("CMR_RAG_SALT", "unit-test-salt")
    assert cli_main(
        [
            "rag",
            "make-cases",
            "--cases-dir",
            str(cases_src),
            "--acdc-dir",
            str(acdc_dir),
            "--split",
            "testing",
            "--out-dir",
            str(cases_out),
        ]
    ) == 0

    cases_jsonl = cases_out / "cases.jsonl"
    labels_json = cases_out / "labels.json"
    cases_text = cases_jsonl.read_text(encoding="utf-8")
    assert "patient101" not in cases_text
    assert '"Group"' not in cases_text
    assert len(json.loads(labels_json.read_text(encoding="utf-8"))) == 5

    # 3. Starts a local fake HTTP server for the Gemini API and OpenAI-compatible oMLX endpoints.
    request_log: list[dict[str, Any]] = []

    def _build_fake_answer(user_text: str) -> str:
        import re

        pid_matches = re.findall(r"\[([a-z0-9_]+_p\d{3}_c\d{2})\]", user_text)
        lv_ef_m = re.search(r'"lv_ef_pct":\s*\{\s*"value":\s*([0-9.]+)', user_text)
        ed_max_m = re.search(r'"ed_local_max_mm":\s*\{\s*"value":\s*([0-9.]+)', user_text)
        rv_ef_m = re.search(r'"rv_ef_pct":\s*\{\s*"value":\s*([0-9.]+)', user_text)
        wt_min_m = re.search(r'"wt_segment_min_pct":\s*\{\s*"value":\s*([0-9.]+)', user_text)

        lv_ef = float(lv_ef_m.group(1)) if lv_ef_m else 60.0
        ed_max = float(ed_max_m.group(1)) if ed_max_m else 8.0
        rv_ef = float(rv_ef_m.group(1)) if rv_ef_m else 55.0
        wt_min = float(wt_min_m.group(1)) if wt_min_m else 40.0

        if pid_matches:
            if lv_ef < 40.0:
                cand = "DCM"
            elif ed_max >= 15.0:
                cand = "HCM"
            elif rv_ef < 45.0:
                cand = "RV"
            elif wt_min < 20.0:
                cand = "MINF"
            else:
                cand = "NOR"
            citations = [pid_matches[0]]
        else:
            if lv_ef < 40.0:
                cand = "DCM"
            elif ed_max >= 15.0:
                cand = "HCM"
            else:
                cand = "NOR"
            citations = ["Normal biventricular volumes and preserved LV ejection fraction above 55 percent indicate NOR"]

        return json.dumps(
            {
                "candidates": [
                    {
                        "name": cand,
                        "rationale": f"LV EF is {lv_ef}% and RV EF is {rv_ef}%.",
                        "case_evidence": [f"lv_ef_pct={lv_ef}%", f"rv_ef_pct={rv_ef}%"],
                        "citations": citations,
                    }
                ],
                "suggested_followups": ["Clinical correlation"],
                "caveats": ["Research candidates only, not a clinical diagnosis."],
            }
        )

    class FakeLLMHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1beta/models":
                resp = {"models": [{"name": "models/gemma-4-26b-a4b-it"}, {"name": "models/gemini-4-carbon"}]}
            elif self.path == "/v1/models":
                resp = {"data": [{"id": "gemma-4-26b-a4b-it-4bit-official"}]}
            else:
                self.send_response(404)
                self.end_headers()
                return
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
            request_log.append({"path": self.path, "headers": dict(self.headers)})

            if self.path.startswith("/v1/chat/completions"):
                user_msg = body["messages"][-1]["content"]
                answer = _build_fake_answer(user_msg)
                resp = {
                    "id": "chatcmpl-test",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280},
                }
            elif ":generateContent" in self.path:
                user_msg = body["contents"][0]["parts"][0]["text"]
                answer = _build_fake_answer(user_msg)
                resp = {
                    "candidates": [{"content": {"parts": [{"text": answer}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 210, "candidatesTokenCount": 90, "totalTokenCount": 300},
                }
            else:
                self.send_response(404)
                self.end_headers()
                return

            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLLMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        arms_yaml = tmp_path / "rag_arms.yaml"
        arms_yaml.write_text(
            yaml.safe_dump(
                {
                    "defaults": {
                        "temperature": 0.0,
                        "max_tokens": 512,
                        "top_k": 3,
                        "timeout_s": 10.0,
                        "max_retries": 1,
                        "backoff_base_s": 0.01,
                        "embedding_model": "hashing",
                    },
                    "providers": {
                        "gemini": {
                            "base_url": f"http://127.0.0.1:{port}/v1beta",
                            "api_key_env": "GEMINI_API_KEY",
                            "min_interval_s": 0.0,
                        },
                        "omlx": {
                            "base_url_env": "OMLX_BASE_URL",
                            "default_base_url": f"http://127.0.0.1:{port}/v1",
                            "api_key_env": "OMLX_API_KEY",
                            "min_interval_s": 0.0,
                        },
                    },
                    "arms": {
                        "A": {"provider": "gemini", "place": "gemini_api", "model": "gemma-4-26b-a4b-it", "rag": False},
                        "C": {"provider": "gemini", "place": "gemini_api", "model": "gemma-4-26b-a4b-it", "rag": True},
                        "B": {"provider": "omlx", "place": "local_omlx", "model": "gemma-4-26b-a4b-it-4bit-official", "revision": "0d77464eeb", "rag": False, "input_cost_per_1m_usd": 0.0, "output_cost_per_1m_usd": 0.0},
                        "D": {"provider": "omlx", "place": "local_omlx", "model": "gemma-4-26b-a4b-it-4bit-official", "revision": "0d77464eeb", "rag": True, "input_cost_per_1m_usd": 0.0, "output_cost_per_1m_usd": 0.0},
                    },
                    "paired_comparisons": [
                        {"name": "rag_gemini", "arm_a": "A", "arm_b": "C"},
                        {"name": "rag_local", "arm_a": "B", "arm_b": "D"},
                    ],
                }
            ),
            encoding="utf-8",
        )

        monkeypatch.setenv("GEMINI_API_KEY", secret_gemini)
        monkeypatch.setenv("OMLX_API_KEY", secret_omlx)
        monkeypatch.setenv("OMLX_BASE_URL", f"http://127.0.0.1:{port}/v1")

        # Tests the cmr rag list-models CLI.
        capsys.readouterr()
        assert cli_main(["rag", "list-models", "--provider", "gemini", "--arms-config", str(arms_yaml)]) == 0
        models_out = json.loads(capsys.readouterr().out)
        assert "gemini-4-carbon" in models_out

        runs_dir = tmp_path / "runs"
        with caplog.at_level(logging.DEBUG, logger="cmr.rag"):
            assert cli_main(
                [
                    "rag",
                    "run",
                    "--arms-config",
                    str(arms_yaml),
                    "--arm",
                    "A",
                    "C",
                    "B",
                    "D",
                    "--cases",
                    str(cases_jsonl),
                    "--input-level",
                    "measurements_only",
                    "--index-dir",
                    str(index_dir),
                    "--out-dir",
                    str(runs_dir),
                ]
            ) == 0

            calls_before_resume = len(request_log)
            assert calls_before_resume == 20

            assert cli_main(
                [
                    "rag",
                    "run",
                    "--arms-config",
                    str(arms_yaml),
                    "--arm",
                    "A",
                    "C",
                    "--cases",
                    str(cases_jsonl),
                    "--input-level",
                    "measurements_only",
                    "--index-dir",
                    str(index_dir),
                    "--out-dir",
                    str(runs_dir),
                    "--resume",
                ]
            ) == 0
            assert len(request_log) == calls_before_resume

        # 4. Evaluates with gold retrieval questions.
        gold_path = tmp_path / "gold.json"
        gold_path.write_text(
            json.dumps(
                [
                    {"id": "g1", "query": "asymmetric apical wall thickening above 15 mm", "expected_substring": "characterizes HCM"},
                    {"id": "g2", "query": "severely reduced LV ejection fraction dilated left ventricle", "expected_substring": "characterizes DCM"},
                ]
            ),
            encoding="utf-8",
        )
        eval_dir = tmp_path / "eval"
        assert cli_main(
            [
                "rag",
                "evaluate",
                "--runs-dir",
                str(runs_dir),
                "--cases",
                str(cases_jsonl),
                "--labels",
                str(labels_json),
                "--index-dir",
                str(index_dir),
                "--gold-retrieval",
                str(gold_path),
                "--arms-config",
                str(arms_yaml),
                "--out-dir",
                str(eval_dir),
                "--n-boot",
                "200",
            ]
        ) == 0
    finally:
        server.shutdown()
        server.server_close()

    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    by_arm = {row["arm"]: row for row in summary["arms"]}
    assert by_arm["C"]["top1_accuracy"] == pytest.approx(1.0)
    assert by_arm["D"]["top1_accuracy"] == pytest.approx(1.0)
    assert by_arm["A"]["top1_accuracy"] == pytest.approx(0.6)
    assert by_arm["A"]["total_cost_usd"] is None
    assert by_arm["B"]["total_cost_usd"] == 0.0
    assert by_arm["C"]["unsupported_number_rate"] == 0.0
    assert by_arm["C"]["citation_validity_rate"] == 1.0
    assert by_arm["C"]["json_validity_rate"] == 1.0
    assert by_arm["C"]["refusal_rate"] == 0.0
    assert summary["retrieval"]["recall_at_k"] == 1.0
    assert len(summary["paired_tests"]) == 4
    assert all("p_value_holm" in pt for pt in summary["paired_tests"])

    assert (eval_dir / "summary_table.csv").is_file()
    assert (eval_dir / "paired_tests.csv").is_file()
    md_text = (eval_dir / "summary.md").read_text(encoding="utf-8")
    assert "## Arm Summary" in md_text
    assert "## Paired McNemar Tests" in md_text
    assert "Holm p" in md_text
    assert "## Retrieval Quality" in md_text

    # Confirms that no API key leaked into outputs or logs.
    for path in list(runs_dir.glob("*.jsonl")) + [eval_dir / "summary.json", eval_dir / "summary.md"]:
        content = path.read_text(encoding="utf-8")
        assert secret_gemini not in content
        assert secret_omlx not in content
    for rec in caplog.records:
        assert secret_gemini not in rec.getMessage()
        assert secret_omlx not in rec.getMessage()
