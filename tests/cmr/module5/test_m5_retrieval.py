"""Tests module 5 retrieval: hybrid (default) and dense modes, query building, blocked keys, failure rule. Offline."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

import variants as V
from cmr.module5.generate import generate
from cmr.module5.inputs import prepare_input
from cmr.module5.queries import build_queries
from cmr.rag.corpus import Passage
from cmr.rag.index import HashingEmbedder, VectorIndex
from cmr.rag.retrieve import RetrievalConfig

from conftest import GOOD_A, GOOD_B  # noqa: E402

gen_module = sys.modules["cmr.module5.generate"]
CFG = RetrievalConfig.from_yaml()
TEMPLATES = {
    str(t)
    for group in (CFG.candidate_queries, CFG.finding_queries, CFG.pair_queries)
    for texts in group.values()
    for t in texts
}


def clean_of(data):
    return prepare_input(data)[0]


@pytest.mark.parametrize("name", V.variant_names())
def test_every_query_is_a_fixed_template(name):
    data = V.make_variant(name)
    try:
        clean = clean_of(data)
    except ValueError:
        pytest.skip("input refused")
    queries = build_queries(clean)
    assert all(text in TEMPLATES for text, _, _ in queries)
    assert all(mode == "hybrid" for _, _, mode in queries)


def test_no_value_reaches_a_query(fixture_input):
    base = fixture_input("b_lvef35_findings.json")
    other = deepcopy(base)
    other["patient"].update(age=77, sex="女", height_cm=150.0, weight_kg=95.0, bsa=2.3, hr=111.0, bp="150/95")
    other["patient"]["indication"] = "另一個適應症"
    for m in other["metrics"]:
        if m["value"] is not None:
            m["value"] = round(m["value"] * 1.01 + 0.37, 3)  # status stays, every number changes
    other["retrieval_query"] = "完全不同的中文查詢 999"
    q1, q2 = build_queries(clean_of(base)), build_queries(clean_of(other))
    assert q1 and q1 == q2
    assert all(text in TEMPLATES for text, _, _ in q1)
    joined = " ".join(t for t, _, _ in q1)
    assert "77" not in joined and "0.37" not in joined and "35.0" not in joined
    tags = [tag for _, tag, _ in q1]
    assert any(t.startswith("cand1:DCM") for t in tags) and "finding:lv_ef_low" in tags


def test_blocked_keys_never_make_a_query(fixture_input):
    data = fixture_input("c_rv_blocked.json")
    data["metrics"].append(
        {"key": "rvef", "label": "x", "value": 20.0, "unit": "%", "ref_low": 42, "ref_high": 72, "status": "low",
         "mark": "偏低", "ref_sex": "M", "source": "s"}
    )
    data["metrics"].append(
        {"key": "rv_edv", "label": "x", "value": 300.0, "unit": "mL", "ref_low": 87, "ref_high": 244, "status": "high",
         "mark": "偏高", "ref_sex": "M", "source": "s"}
    )
    data["abnormal_findings"] = [
        {"code": "RV_SYS_DYSFUNCTION", "label": "x"}, {"code": "RV_DILATION", "label": "x"},
    ]
    assert {"rvef", "rv_edv"} <= set(data["blocked_keys"])
    tags = [tag for _, tag, _ in build_queries(clean_of(data))]
    assert not [t for t in tags if t in ("finding:rv_ef_low", "finding:rv_dilated")]
    # the same input without the block does make them
    data["blocked_keys"] = []
    tags = [tag for _, tag, _ in build_queries(clean_of(data))]
    assert "finding:rv_ef_low" in tags and "finding:rv_dilated" in tags


def test_pair_query_only_for_close_scores(fixture_input):
    data = fixture_input("b_lvef35_findings.json")
    data["research_candidate"]["research_scores"] = {"DCM": 0.5, "NOR": 0.45}
    assert any(tag.startswith("pair:") for _, tag, _ in build_queries(clean_of(data)))
    data["research_candidate"]["research_scores"] = {"DCM": 0.9, "NOR": 0.05}
    assert not any(tag.startswith("pair:") for _, tag, _ in build_queries(clean_of(data)))


def test_hybrid_trace_and_top4(fixture_input, index_dir):
    index = gen_module._open_index(index_dir, {})
    clean = clean_of(fixture_input("b_lvef35_findings.json"))
    passages, dropped, trace = gen_module._retrieve_hybrid(index, clean)
    assert trace["mode"] == "hybrid" and trace["tags"][0] == "team"
    assert any(t.startswith("cand1:DCM") for t in trace["tags"]) and "finding:lv_ef_low" in trace["tags"]
    assert trace["passage_ids"] and len(passages) + dropped == len(trace["passage_ids"]) <= 4
    # hybrid mode never returns the excluded guideline documents
    assert not [p for p in passages if p.doc_id in ("acs_2023_esc", "ph_2022_esc_ers", "udmi4_mi_2018")]
    assert "retrieval_query" not in json.dumps(trace)


@pytest.mark.parametrize("mode", ["hybrid", "dense"])
def test_generate_both_modes_give_four_numbered_citations(
    mode, fixture_input, index_dir, arms_config, fake_client_cls, make_factory
):
    client = fake_client_cls(GOOD_B)
    factory, _ = make_factory(client)
    result = generate(
        fixture_input("b_lvef35_findings.json"), index_dir=index_dir, arm="D", client_factory=factory,
        config_path=arms_config, retrieval=mode,
    )
    assert result["status"] == "done", result["note"]
    assert len(result["citations"]) == 4
    assert all(f"[{i}]" in client.prompts[0].user_prompt for i in (1, 2, 3, 4))


def test_default_is_hybrid(monkeypatch, fixture_input, index_dir, arms_config, fake_client_cls, make_factory):
    seen = []
    real = gen_module._retrieve_hybrid
    monkeypatch.setattr(gen_module, "_retrieve_hybrid", lambda i, c: seen.append(1) or real(i, c))
    monkeypatch.setattr(gen_module, "_retrieve", lambda *a: pytest.fail("dense path used by default"))
    factory, _ = make_factory(fake_client_cls(GOOD_A))
    result = generate(
        fixture_input("a_all_normal.json"), index_dir=index_dir, arm="D", client_factory=factory, config_path=arms_config
    )
    assert seen and result["status"] == "done"


def test_cli_and_script_default_to_hybrid():
    import inspect

    from cmr.module5 import cli

    assert inspect.signature(generate).parameters["retrieval"].default == "hybrid"
    assert 'default="hybrid"' in inspect.getsource(cli.main)
    script = Path(__file__).resolve().parents[3] / "scripts" / "run_module5_variants.py"
    assert 'default="hybrid"' in script.read_text(encoding="utf-8")


def test_dense_mode_is_the_old_single_query(monkeypatch, fixture_input, index_dir, arms_config, fake_client_cls, make_factory):
    calls = []
    real = gen_module._retrieve
    monkeypatch.setattr(gen_module, "_retrieve", lambda i, q: calls.append(q) or real(i, q))
    monkeypatch.setattr(gen_module, "_retrieve_hybrid", lambda *a: pytest.fail("hybrid path used in dense mode"))
    data = fixture_input("a_all_normal.json")
    factory, _ = make_factory(fake_client_cls(GOOD_A))
    result = generate(
        data, index_dir=index_dir, arm="D", client_factory=factory, config_path=arms_config, retrieval="dense"
    )
    assert result["status"] == "done" and calls == [data["retrieval_query"]]


def test_bad_retrieval_option_fails(fixture_input, index_dir, arms_config, fake_client_cls, make_factory):
    factory, calls = make_factory(fake_client_cls(GOOD_A))
    result = generate(
        fixture_input("a_all_normal.json"), index_dir=index_dir, arm="D", client_factory=factory,
        config_path=arms_config, retrieval="bm25",
    )
    assert result["status"] == "failed" and calls == []


def test_zero_passages_in_hybrid_still_fails_without_a_call(tmp_path, fixture_input, arms_config, fake_client_cls, make_factory):
    path = tmp_path / "only-excluded"
    index = VectorIndex(path, embedder=HashingEmbedder())
    index.upsert_passages([Passage("x_1", "acs_2023_esc", "x.pdf", 1, "H", 0, 3, "chest pain imaging")])
    (path / "index_manifest.json").write_text(json.dumps({"embedding_model": "hashing-offline"}), encoding="utf-8")
    factory, calls = make_factory(fake_client_cls(GOOD_A))
    result = generate(
        fixture_input("a_all_normal.json"), index_dir=path, arm="D", client_factory=factory, config_path=arms_config,
        retrieval="hybrid",
    )
    assert result["status"] == "failed" and "未檢索到相關指引段落" in result["note"] and calls == []
