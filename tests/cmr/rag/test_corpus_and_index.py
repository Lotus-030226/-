"""Tests RAG corpus ingestion, path safety, the numpy cosine vector store and query templates."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

from cmr.rag.corpus import (
    build_corpus,
    chunk_pages,
    discover_corpus_files,
    extract_pdf_pages,
)
from cmr.rag.evaluate import evaluate_retrieval
from cmr.rag.index import HashingEmbedder, VectorIndex, build_index, build_query_from_case


def test_pdf_chunking_keeps_page_heading_and_overlap(
    tmp_path: Path, make_pdf: Callable[[Path, list[list[str]]], Path]
) -> None:
    """Checks that chunking keeps PDF page numbers, section headings and overlap across long sections."""
    pytest.importorskip("pypdf")
    page1 = [
        "1. Dilated Cardiomyopathy Criteria",
        "Dilated cardiomyopathy presents with left ventricular dilation and systolic dysfunction.",
        "Left ventricular ejection fraction below 40 percent with increased end-diastolic volume supports DCM.",
    ]
    long_sentences = [
        f"Hypertrophic cardiomyopathy evaluation sentence {i} notes wall thickness above 15 mm in apical segments."
        for i in range(1, 22)
    ]
    page2 = ["2. Hypertrophic Cardiomyopathy Criteria", *long_sentences]
    pdf_path = make_pdf(tmp_path / "esc_cm_2023.pdf", [page1, page2])

    pages = extract_pdf_pages(pdf_path)
    assert [p.page for p in pages] == [1, 2]

    passages = chunk_pages(pages, min_tokens=40, max_tokens=70, overlap_tokens=15)
    assert len(passages) >= 3

    p1_passages = [p for p in passages if p.page == 1]
    p2_passages = [p for p in passages if p.page == 2]
    assert p1_passages
    assert p2_passages
    assert p1_passages[0].heading == "1. Dilated Cardiomyopathy Criteria"
    assert all(p.heading == "2. Hypertrophic Cardiomyopathy Criteria" for p in p2_passages)

    first_tail = set(p2_passages[0].text.split()[-15:])
    second_head = set(p2_passages[1].text.split()[:25])
    assert len(first_tail & second_head) >= 5


def test_corpus_manifest_controls_document_list(
    tmp_path: Path, make_pdf: Callable[[Path, list[list[str]]], Path]
) -> None:
    """Checks that corpus discovery reads a manifest list, so adding documents needs no code change."""
    pytest.importorskip("pypdf")
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    p1 = make_pdf(corpus_dir / "doc_a.pdf", [["1. Normal Reference", "Normal LV EF exceeds 55 percent."]])
    p2 = make_pdf(corpus_dir / "doc_b.pdf", [["2. Right Ventricle", "RV dilation and reduced RV EF indicate RV disease."]])
    _ = make_pdf(corpus_dir / "doc_unused.pdf", [["3. Unused", "Not listed in manifest."]])

    manifest = tmp_path / "files.txt"
    manifest.write_text("# Active guidelines\ndoc_b.pdf\ndoc_a.pdf\n", encoding="utf-8")

    discovered = discover_corpus_files(corpus_dir, manifest_path=manifest)
    assert [p.name for p in discovered] == [p2.name, p1.name]

    passages, files = build_corpus(corpus_dir, manifest_path=manifest, min_tokens=20, max_tokens=60, overlap_tokens=5)
    assert [f.name for f in files] == ["doc_b.pdf", "doc_a.pdf"]
    assert all(p.doc_id in ("doc_a", "doc_b") for p in passages)


def test_corpus_discovery_rejects_traversal_absolute_and_symlinks(tmp_path: Path) -> None:
    """Checks that corpus discovery refuses absolute paths, '..' and symlinks that escape corpus_dir."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("Outside corpus secret text.", encoding="utf-8")
    inside = corpus_dir / "guide.txt"
    inside.write_text("1. Guideline\nValid guideline text inside corpus.", encoding="utf-8")

    # A manifest with an absolute path must fail.
    abs_manifest = tmp_path / "abs.txt"
    abs_manifest.write_text(f"{outside}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="relative"):
        discover_corpus_files(corpus_dir, manifest_path=abs_manifest)

    # A manifest with '..' traversal must fail.
    dotdot_manifest = tmp_path / "dotdot.txt"
    dotdot_manifest.write_text("../secret.txt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="relative"):
        discover_corpus_files(corpus_dir, manifest_path=dotdot_manifest)

    # An explicit file_list with traversal must fail.
    with pytest.raises(ValueError, match="relative"):
        discover_corpus_files(corpus_dir, file_list=["../secret.txt"])

    # A symlink that escapes corpus_dir must fail in directory scan and in manifest mode.
    link = corpus_dir / "escape.txt"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        discover_corpus_files(corpus_dir)

    sym_manifest = tmp_path / "sym.txt"
    sym_manifest.write_text("escape.txt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        discover_corpus_files(corpus_dir, manifest_path=sym_manifest)


def test_numpy_store_search_returns_planted_passage_and_recall_at_3(tmp_path: Path) -> None:
    """Checks that the numpy cosine store persists index.npz, passages.jsonl and the manifest, and returns the planted passage first."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "esc_guidelines.txt").write_text(
        "\f".join(
            [
                "1. Wall Thickening\nUnexplained maximal left ventricular wall thickness of 15 mm or more with asymmetric apical wall thickening.",
                "2. Ventricular Dilation\nSeverely reduced LV ejection fraction below 40 percent with dilated left ventricle end-diastolic volume.",
                "3. Right Ventricular Findings\nAbnormal dilated right ventricle with RV to LV volume ratio above 1.2 and reduced RV ejection fraction below 45 percent.",
                "4. Regional Wall Motion\nRegional wall thinning and regional reduced wall thickening below 20 percent in a coronary territory.",
            ]
        ),
        encoding="utf-8",
    )

    index_dir = tmp_path / "index"
    embedder = HashingEmbedder(dim=256)
    summary = build_index(
        corpus_dir,
        index_dir,
        embedder=embedder,
        min_tokens=15,
        max_tokens=80,
        overlap_tokens=5,
        overwrite=True,
    )
    assert summary["store_format"] == "numpy_cosine_v1"
    assert summary["n_documents"] == 1
    assert summary["n_passages"] == 4
    assert (index_dir / "index.npz").is_file()
    assert (index_dir / "passages.jsonl").is_file()
    assert (index_dir / "index_manifest.json").is_file()

    index = VectorIndex(index_dir, embedder=embedder)
    hits = index.query("asymmetric apical wall thickening maximal left ventricular wall thickness 15 mm", top_k=3)
    assert hits
    assert hits[0].page == 1
    assert "Wall Thickening" in hits[0].heading

    planted_hcm_id = hits[0].passage_id
    rv_hits = index.query("dilated right ventricle volume ratio reduced RV ejection fraction", top_k=3)
    assert rv_hits[0].page == 3
    planted_rv_id = rv_hits[0].passage_id

    eval_res = evaluate_retrieval(
        index,
        [
            {"id": "q1", "query": "asymmetric apical wall thickening 15 mm", "expected_passage_id": planted_hcm_id},
            {"id": "q2", "query": "reduced RV ejection fraction dilated right ventricle", "expected_passage_id": planted_rv_id},
        ],
        k=3,
    )
    assert eval_res["recall_at_k"] == 1.0
    assert eval_res["mrr_at_k"] == 1.0


def test_atomic_build_index_failure_preserves_old_index(tmp_path: Path) -> None:
    """Checks that the previous index directory stays intact when build_index fails midway."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc1.txt").write_text(
        "1. First Version\nSeverely reduced LV ejection fraction below 40 percent with dilated left ventricle.",
        encoding="utf-8",
    )
    index_dir = tmp_path / "index"
    embedder = HashingEmbedder(dim=128)
    first = build_index(corpus_dir, index_dir, embedder=embedder, min_tokens=5, max_tokens=60, overlap_tokens=2, overwrite=True)
    assert first["n_passages"] == 1
    old_manifest = json.loads((index_dir / "index_manifest.json").read_text(encoding="utf-8"))

    class FailingEmbedder:
        model_name = "broken"

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("Simulated embedder crash")

        def embed_query(self, text: str) -> list[float]:
            raise RuntimeError("Simulated embedder crash")

    (corpus_dir / "doc2.txt").write_text("2. Second Doc\nAnother passage that should never replace old index.", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Simulated embedder crash"):
        build_index(
            corpus_dir,
            index_dir,
            embedder=FailingEmbedder(),
            min_tokens=5,
            max_tokens=60,
            overlap_tokens=2,
            overwrite=True,
        )

    # Verifies that the old index and manifest are untouched and no temp sibling remains.
    current_manifest = json.loads((index_dir / "index_manifest.json").read_text(encoding="utf-8"))
    assert current_manifest == old_manifest
    reloaded = VectorIndex(index_dir, embedder=embedder)
    assert reloaded.count() == 1
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".index.tmp-")] == []


def test_fixed_template_query_builder_uses_measurements_only_without_disease_names() -> None:
    """Checks that the query builder outputs measurement findings only, with no disease names or classifier labels."""
    hcm_case: dict[str, Any] = {
        "case_id": "case_abc123",
        "clinical_metrics": {
            "lv_ef_pct": {"value": 64.0},
            "lv_edvi_ml_m2": {"value": 72.0},
            "lv_mass_index_g_m2": {"value": 108.0},
            "ed_local_max_mm": {"value": 19.2},
            "ed_segment_iqr_mm": {"value": 4.5},
            "rv_ef_pct": {"value": 56.0},
            "rv_edvi_ml_m2": {"value": 74.0},
        },
        "aha17": [
            {"segment_id": 13, "level": "apical", "status": "pass", "thickness_ED_median_mm": 18.4, "wall_thickening_pct": 45.0},
            {"segment_id": 1, "level": "basal", "status": "pass", "thickness_ED_median_mm": 9.2, "wall_thickening_pct": 52.0},
            {"segment_id": 17, "level": "apical_cap", "status": "unavailable", "thickness_ED_median_mm": 99.0},
        ],
        "disease_candidates": {"top_candidate": "DCM", "class_scores": {"DCM": 0.99}},
    }
    q_hcm = build_query_from_case(hcm_case)
    assert "asymmetric apical wall thickening" in q_hcm
    for forbidden in ("cardiomyopathy", "infarction", "DCM", "HCM", "MINF"):
        assert forbidden.lower() not in q_hcm.lower()

    dcm_case: dict[str, Any] = {
        "case_id": "case_def456",
        "clinical_metrics": {
            "lv_ef_pct": {"value": 27.5},
            "lv_edvi_ml_m2": {"value": 142.0},
            "rv_ef_pct": {"value": 52.0},
            "wt_segment_min_pct": {"value": 12.0},
        },
        "aha17": [],
    }
    q_dcm = build_query_from_case(dcm_case)
    assert "severely reduced LV ejection fraction with dilated left ventricle" in q_dcm
    assert "regional reduced wall thickening" in q_dcm
    for forbidden in ("cardiomyopathy", "infarction", "DCM", "HCM", "MINF"):
        assert forbidden.lower() not in q_dcm.lower()
