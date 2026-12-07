"""Tests candidate-aware retrieval (offline: HashingEmbedder, no model, no network)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from cmr.rag.corpus import Passage
from cmr.rag.index import HashingEmbedder, VectorIndex, build_query_from_case
from cmr.rag.retrieve import (
    BM25,
    RetrievalConfig,
    build_queries,
    clear_retrieval_cache,
    is_abbreviation_passage,
    retrieve_for_case,
    retrieve_query,
    rrf_fuse,
    tokenize,
)

ROOT = Path(__file__).resolve().parents[3]

ABBREV_POSITIVE = [
    "FDA US Food and Drug Administration AHA American Heart Association ACC American College of Cardiology "
    "CMR cardiovascular magnetic resonance LGE late gadolinium enhancement LVEF left ventricular ejection fraction "
    "ICD implantable cardioverter-defibrillator HCM hypertrophic cardiomyopathy DCM dilated cardiomyopathy",
    "LVEF left ventricular ejection fraction LV left ventricle RV right ventricle EDV end-diastolic volume "
    "ESV end-systolic volume SV stroke volume CO cardiac output BSA body surface area ECG electrocardiogram "
    "MRI magnetic resonance imaging CT computed tomography",
    "AF atrial fibrillation ACS acute coronary syndrome BNP B-type natriuretic peptide CAD coronary artery disease "
    "CHD congenital heart disease CKD chronic kidney disease COPD chronic obstructive pulmonary disease "
    "EF ejection fraction ESC European Society of Cardiology HF heart failure",
    "ARVC arrhythmogenic right ventricular cardiomyopathy NSVT nonsustained ventricular tachycardia SCD sudden "
    "cardiac death VT ventricular tachycardia VF ventricular fibrillation TFC task force criteria "
    "RVEF right ventricular ejection fraction EMB endomyocardial biopsy",
    "ABBREVIATIONS AND ACRONYMS ACE angiotensin-converting enzyme ARB angiotensin receptor blocker ARNI "
    "angiotensin receptor-neprilysin inhibitor MRA mineralocorticoid receptor antagonist SGLT2i sodium-glucose "
    "cotransporter 2 inhibitor CRT cardiac resynchronization therapy NYHA New York Heart Association",
    "GDMT guideline-directed medical therapy HFrEF heart failure with reduced ejection fraction HFpEF heart failure "
    "with preserved ejection fraction LBBB left bundle branch block LAD left anterior descending LCx left circumflex "
    "RCA right coronary artery MR mitral regurgitation TR tricuspid regurgitation",
]

ABBREV_NEGATIVE = [
    "In patients with HCM, CMR with LGE is recommended to assess the extent of fibrosis when the diagnosis is "
    "uncertain, and LVEF should be reported with LV volumes by a trained reader.",
    "An ICD is recommended in patients with DCM and LVEF of 35 percent or less despite 3 months of optimal "
    "medical therapy, and a life expectancy of more than 1 year.",
    "CMR is the reference standard for LV and RV volumes. The RVEF is below 45 percent in most patients with "
    "ARVC, and the RV end-diastolic volume is often increased in those patients.",
    "Genetic testing and family screening are recommended in first-degree relatives of patients with DCM or HCM, "
    "because the disease can be inherited and early treatment may change the outcome of the patients.",
    "ICD, CMR, LGE and LVEF are covered.",
    "The left ventricular ejection fraction is the stroke volume divided by the end-diastolic volume. Normal "
    "values depend on age and sex, and the reader should use the reference ranges of the laboratory for the "
    "cardiac magnetic resonance study of the patient with suspected cardiomyopathy.",
]


def _p(pid: str, doc: str, text: str, heading: str = "H") -> Passage:
    return Passage(
        passage_id=pid, doc_id=doc, source_file=f"{doc}.pdf", page=1, heading=heading,
        chunk_index=0, token_count=len(text.split()), text=text,
    )


CORPUS = [
    _p("dcm_1", "dcm_doc", "Dilated cardiomyopathy diagnosis uses cardiac magnetic resonance LVEF and late gadolinium enhancement."),
    _p("dcm_2", "dcm_doc", "Genetic testing and family screening are recommended in dilated cardiomyopathy."),
    _p("dcm_3", "dcm_doc", "Primary prevention implantable cardioverter-defibrillator is advised when LVEF is 35 percent or less."),
    _p("hcm_1", "hcm_doc", "Hypertrophic cardiomyopathy shows maximal wall thickness 15 mm on cardiac magnetic resonance."),
    _p("hcm_2", "hcm_doc", "Late gadolinium enhancement in hypertrophic cardiomyopathy relates to sudden cardiac death risk."),
    _p("minf_1", "mi_doc", "Myocardial infarction scar on late gadolinium enhancement shows viability."),
    _p("rv_1", "arvc_doc", "Arrhythmogenic right ventricular cardiomyopathy task force criteria use right ventricular volume and ejection fraction."),
    _p("nor_1", "ref_doc", "Normal reference values for left ventricular volumes and ejection fraction in cardiac magnetic resonance."),
    _p("acs_1", "acs_2023_esc", "Acute coronary syndromes management with antiplatelet therapy."),
    _p("ph_1", "ph_2022_esc_ers", "Pulmonary hypertension right ventricular ejection fraction assessment."),
    _p("glossary_1", "dcm_doc", ABBREV_POSITIVE[0]),
]


@pytest.fixture()
def index() -> VectorIndex:
    clear_retrieval_cache()
    idx = VectorIndex(None, embedder=HashingEmbedder())
    idx.upsert_passages(CORPUS)
    return idx


def _case(**over: Any) -> dict[str, Any]:
    case: dict[str, Any] = {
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
    case.update(over)
    return case


# BM25 -----------------------------------------------------------------------


def test_tokenize_keeps_numbers_and_symbols() -> None:
    toks = tokenize("LVEF ≥ 35% and 15 mm")
    assert {"lvef", "≥", "35", "%", "15", "mm"} <= set(toks)
    assert "and" not in toks


def test_bm25_ranks_matching_doc_first_and_zero_for_miss() -> None:
    bm = BM25(["dilated cardiomyopathy lvef", "hypertrophic wall thickness", "normal values"])
    s = bm.scores("dilated cardiomyopathy")
    assert s[0] > 0 and s[1] == 0 and s[2] == 0
    assert bm.scores("zzz") == [0.0, 0.0, 0.0]


def test_bm25_rare_term_outweighs_common_term_and_length_norm() -> None:
    bm = BM25(["rare common", "common common", "common filler filler filler filler filler"])
    s = bm.scores("rare")
    assert s[0] > 0 and s[1] == 0
    short = BM25(["lvef x", "lvef " + "y " * 30]).scores("lvef")
    assert short[0] > short[1]


def test_bm25_known_value() -> None:
    bm = BM25(["a1 b1", "b1"], k1=1.5, b=0.75)
    # N=2, df(a1)=1: idf = ln(1 + 1.5/1.5) = ln 2; tf=1, len=2, avg=1.5
    import math

    norm = 1 - 0.75 + 0.75 * (2 / 1.5)
    expected = math.log(2) * 2.5 / (1 + 1.5 * norm)
    assert bm.scores("a1")[0] == pytest.approx(expected)


# RRF ------------------------------------------------------------------------


def test_rrf_order_and_scores() -> None:
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], rrf_k=60)
    assert [pid for pid, _ in fused][:2] == ["a", "b"]  # id breaks the tie of a and b
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert {pid for pid, _ in fused} == {"a", "b", "c", "d"}
    assert fused[2][0] == "c"  # c and d tie, so id order decides


def test_rrf_weights_change_order() -> None:
    fused = rrf_fuse([["a", "b"], ["b", "a"]], weights=[1.0, 2.0])
    assert fused[0][0] == "b"


def test_rrf_ties_break_by_id_and_duplicates_count_once() -> None:
    fused = rrf_fuse([["z", "z", "y"]])
    assert [p for p, _ in fused] == ["z", "y"]
    assert rrf_fuse([["b"], ["a"]])[0][0] == "a"
    with pytest.raises(ValueError):
        rrf_fuse([["a"]], weights=[1.0, 2.0])


# Abbreviation detector ------------------------------------------------------


@pytest.mark.parametrize("text", ABBREV_POSITIVE)
def test_abbreviation_positive(text: str) -> None:
    assert is_abbreviation_passage(text)


@pytest.mark.parametrize("text", ABBREV_NEGATIVE)
def test_abbreviation_negative(text: str) -> None:
    assert not is_abbreviation_passage(text)


# Config ---------------------------------------------------------------------


def test_config_defaults() -> None:
    cfg = RetrievalConfig()
    assert cfg.exclude_docs == ["acs_2023_esc", "ph_2022_esc_ers", "udmi4_mi_2018"]
    assert (cfg.top_k, cfg.per_query_k, cfg.rrf_k) == (4, 8, 60)
    assert cfg.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert cfg.rerank_device == "cpu"
    assert cfg.rerank is False and cfg.drop_abbreviation_passages is True
    RetrievalConfig().exclude_docs.append("x")
    assert "x" not in RetrievalConfig().exclude_docs


def test_config_from_yaml_matches_defaults_and_overrides(tmp_path: Path) -> None:
    cfg = RetrievalConfig.from_yaml()
    default = RetrievalConfig()
    for name in ("multi_query", "hybrid_bm25", "rerank", "exclude_docs", "top_k", "per_query_k", "rrf_k", "rerank_model"):
        assert getattr(cfg, name) == getattr(default, name)
    assert set(cfg.candidate_queries or {}) == {"NOR", "MINF", "DCM", "HCM", "RV"}
    path = tmp_path / "q.yaml"
    path.write_text("strategy:\n  top_k: 6\n  rerank: true\n  exclude_docs: []\n", encoding="utf-8")
    small = RetrievalConfig.from_yaml(path)
    assert small.top_k == 6 and small.rerank is True and small.exclude_docs == []
    bad = tmp_path / "bad.yaml"
    bad.write_text("strategy:\n  nonsense: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        RetrievalConfig.from_yaml(bad)


# Query building -------------------------------------------------------------


@pytest.mark.parametrize("code", ["NOR", "MINF", "DCM", "HCM", "RV"])
def test_candidate_templates_are_used(code: str) -> None:
    cfg = RetrievalConfig.from_yaml()
    case = {"disease_candidates": {"top_candidate": code, "candidate_ranking": [code], "top_margin": 0.9}}
    queries = build_queries(case, cfg)
    tags = [t for _, t in queries]
    assert tags[0] == "baseline"
    assert all(t == "baseline" or t.startswith(f"cand1:{code}") for t in tags)
    assert [q for q, t in queries if t.startswith("cand1")] == cfg.candidate_queries[code]


def test_top2_candidates_and_findings_and_small_margin_pair() -> None:
    cfg = RetrievalConfig.from_yaml()
    queries = build_queries(_case(), cfg)
    tags = [t for _, t in queries]
    assert any(t == "cand1:DCM" for t in tags) and any(t == "cand2:MINF" for t in tags)
    assert not any("HCM" in t for t in tags)  # the third rank is ignored
    assert "finding:lv_ef_low" in tags and "finding:lv_dilated" in tags and "finding:lv_mass_high" in tags
    assert "finding:rv_dilated" not in tags
    pair = [q for q, t in queries if t.startswith("pair:")]
    assert pair == cfg.pair_queries["MINF|DCM"]


def test_no_pair_query_with_large_margin_or_reversed_pair_found() -> None:
    cfg = RetrievalConfig.from_yaml()
    big = _case()
    big["disease_candidates"]["top_margin"] = 0.5
    assert not any(t.startswith("pair:") for _, t in build_queries(big, cfg))
    rev = _case()
    rev["disease_candidates"].update(top_candidate="MINF", candidate_ranking=["MINF", "DCM"])
    assert any(t.startswith("pair:") for _, t in build_queries(rev, cfg))


def test_edvi_threshold_depends_on_sex() -> None:
    cfg = RetrievalConfig.from_yaml()
    base = {"clinical_metrics": {"lv_edvi_ml_m2": {"value": 103.0}}}
    tags = lambda c: [t for _, t in build_queries(c, cfg)]  # noqa: E731
    assert "finding:lv_dilated" not in tags(base)
    assert "finding:lv_dilated" not in tags({**base, "sex": "M"})
    assert "finding:lv_dilated" in tags({**base, "sex": "F"})


def test_low_rvef_and_rv_dilation_findings() -> None:
    cfg = RetrievalConfig.from_yaml()
    case = {"clinical_metrics": {"rv_ef_pct": {"value": 40.0}, "rv_edvi_ml_m2": {"value": 130.0}}}
    tags = [t for _, t in build_queries(case, cfg)]
    assert "finding:rv_ef_low" in tags and "finding:rv_dilated" in tags


def test_multi_query_off_gives_only_baseline() -> None:
    cfg = RetrievalConfig.from_yaml().with_changes(multi_query=False)
    queries = build_queries(_case(), cfg)
    assert len(queries) == 1 and queries[0][0] == build_query_from_case(_case())


def test_missing_classifier_gives_baseline_and_findings_only() -> None:
    cfg = RetrievalConfig.from_yaml()
    case = _case()
    case["disease_candidates"] = {"review_reasons": ["CLASSIFIER_NOT_PROVIDED"], "top_candidate": "DCM"}
    tags = [t for _, t in build_queries(case, cfg)]
    assert not any(t.startswith(("cand", "pair")) for t in tags)


def test_no_case_value_or_id_leaks_into_queries(index: VectorIndex) -> None:
    case = _case(case_id="case_deadbeef0042", sex="F")
    case["clinical_metrics"].update(lv_ef_pct={"value": 31.37}, rv_edvi_ml_m2={"value": 187.654})
    cfg = RetrievalConfig.from_yaml()
    passages, trace = retrieve_for_case(case, index, cfg)
    joined = " ".join(q["text"] for q in trace["queries"]) + str(trace)
    for secret in ("31.37", "143.91", "99.77", "187.654", "deadbeef0042", "case_", "31.4", "143.9"):
        assert secret not in joined
    assert len(trace["queries"]) >= 5


# Retrieval ------------------------------------------------------------------


def test_exclusion_by_doc_id(index: VectorIndex) -> None:
    cfg = RetrievalConfig(exclude_docs=[], drop_abbreviation_passages=False)
    ids = [p.passage_id for p in retrieve_query("acute coronary syndromes antiplatelet", index, cfg, top_k=3)]
    assert "acs_1" in ids
    cfg2 = RetrievalConfig(drop_abbreviation_passages=False)
    ids2 = [p.passage_id for p in retrieve_query("acute coronary syndromes antiplatelet", index, cfg2, top_k=11)]
    assert "acs_1" not in ids2 and "ph_1" not in ids2


def test_abbreviation_filter_applied_at_query_time(index: VectorIndex) -> None:
    q = "FDA US Food and Drug Administration AHA American Heart Association"
    with_filter = [p.passage_id for p in retrieve_query(q, index, RetrievalConfig(), top_k=11)]
    without = [p.passage_id for p in retrieve_query(q, index, RetrievalConfig(drop_abbreviation_passages=False), top_k=3)]
    assert "glossary_1" in without and "glossary_1" not in with_filter


def test_modes_dense_bm25_hybrid(index: VectorIndex) -> None:
    cfg = RetrievalConfig()
    q = "hypertrophic cardiomyopathy maximal wall thickness 15 mm"
    for mode in ("dense", "bm25", "hybrid"):
        res = retrieve_query(q, index, cfg, mode=mode, top_k=3)
        assert res[0].passage_id == "hcm_1"
    assert retrieve_query("qqqq zzzz", index, cfg, mode="bm25") == []
    with pytest.raises(ValueError):
        retrieve_query(q, index, cfg, mode="nope")


def test_bm25_is_cached_per_index(index: VectorIndex) -> None:
    from cmr.rag import retrieve as r

    retrieve_query("dilated", index, RetrievalConfig())
    first = r._VIEW_CACHE[index]
    retrieve_query("hypertrophic", index, RetrievalConfig())
    assert r._VIEW_CACHE[index] is first


def test_retrieve_for_case_returns_retrieved_passages(index: VectorIndex) -> None:
    from cmr.rag.index import RetrievedPassage

    passages, trace = retrieve_for_case(_case(), index, RetrievalConfig.from_yaml())
    assert 0 < len(passages) <= 4
    assert all(isinstance(p, RetrievedPassage) for p in passages)
    assert len({p.passage_id for p in passages}) == len(passages)
    assert not {"acs_1", "ph_1", "glossary_1"} & {p.passage_id for p in passages}
    assert trace["reranked"] is False
    assert trace["strategy"]["hybrid_bm25"] is True
    assert any(p.passage_id.startswith("dcm") for p in passages)


def test_rerank_with_injected_reranker_reorders(index: VectorIndex) -> None:
    cfg = RetrievalConfig.from_yaml().with_changes(rerank=True)
    seen: list[str] = []

    def scorer(query: str, texts: list[str]) -> list[float]:
        seen.append(query)
        return [1.0 if "wall thickness" in t else 0.0 for t in texts]

    passages, trace = retrieve_for_case(_case(), index, cfg, reranker=scorer)
    assert trace["reranked"] is True
    assert passages[0].passage_id == "hcm_1"
    assert seen == [build_query_from_case(_case())]  # baseline query


def test_rerank_falls_back_when_unavailable(index: VectorIndex, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    from cmr.rag import retrieve as r

    monkeypatch.setattr(r, "_RERANKER_CACHE", {})
    monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", None)  # the import raises
    cfg = RetrievalConfig.from_yaml().with_changes(rerank=True)
    with caplog.at_level("WARNING", logger="cmr.rag"):
        passages, trace = retrieve_for_case(_case(), index, cfg)
    assert trace["reranked"] is False and passages
    assert any("unavailable" in rec.message for rec in caplog.records)
    plain, _ = retrieve_for_case(_case(), index, cfg.with_changes(rerank=False))
    assert [p.passage_id for p in passages] == [p.passage_id for p in plain]


def test_rerank_failure_inside_scorer_falls_back(index: VectorIndex) -> None:
    def boom(query: str, texts: list[str]) -> list[float]:
        raise RuntimeError("x")

    _, trace = retrieve_for_case(_case(), index, RetrievalConfig.from_yaml().with_changes(rerank=True), reranker=boom)
    assert trace["reranked"] is False


def test_old_retrieval_path_unchanged(index: VectorIndex) -> None:
    res = index.query(build_query_from_case(_case()), top_k=4)
    assert len(res) == 4 and res[0].score >= res[-1].score
    assert set(res[0].to_dict()) == {"passage_id", "doc_id", "source_file", "page", "heading", "text", "score"}
    # A dense-only single query keeps the cosine order and scores.
    cfg = RetrievalConfig(exclude_docs=[], drop_abbreviation_passages=False, hybrid_bm25=False)
    new = retrieve_query("dilated cardiomyopathy", index, cfg, top_k=4)
    old = index.query("dilated cardiomyopathy", top_k=4)
    assert [p.passage_id for p in new] == [p.passage_id for p in old]
    assert [p.score for p in new] == pytest.approx([p.score for p in old])


def test_eval_script_helpers(index: VectorIndex) -> None:
    path = ROOT / "scripts" / "eval_retrieval.py"
    spec = importlib.util.spec_from_file_location("eval_retrieval", path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    gold = [{"id": "q1", "query": "hypertrophic cardiomyopathy wall thickness 15 mm", "expected_passage_id": "hcm_1"}]
    table = mod.strategy_table(index, RetrievalConfig.from_yaml(), rerank=False, reranker_ok=False)
    assert set(table) == {"dense", "dense+filters", "bm25", "hybrid", "hybrid+filters"}
    for fn in table.values():
        assert mod.gold_rank(gold[0], fn(gold[0]["query"])) == 1
