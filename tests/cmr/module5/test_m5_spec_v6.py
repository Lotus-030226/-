"""Tests spec revisions 5 and 6: disease names with codes, the system conclusion format and the free-text limit."""
from __future__ import annotations

import pytest

import variants as V
from cmr.module5.check import check_contradiction, check_diagnosis, check_status_unchanged
from cmr.module5.generate import generate
from cmr.module5.inputs import MAX_FREE_TEXT, DeidFailure, prepare_input

from conftest import GOOD_A  # noqa: E402  (conftest of this folder)

A, B, C, D = "a_all_normal.json", "b_lvef35_findings.json", "c_rv_blocked.json", "d_not_assessable.json"


def test_fixtures_follow_the_v6_spec(fixture_input):
    a, b, c, d = (fixture_input(n) for n in (A, B, C, D))
    assert a["system_conclusion"].splitlines()[0] == "定量結果（參考範圍：Kawel-Boehm 2020，依輸入性別：男）："
    assert a["research_candidate"]["candidate_ranking_zh"] == ["正常（NOR）", "心肌梗塞（MINF）"]
    assert "上述結果之臨床意義" not in a["system_conclusion"] + b["system_conclusion"] + c["system_conclusion"]
    assert "候選排序：擴張型心肌病變（DCM） > 正常（NOR）。" in b["system_conclusion"]
    assert b["research_candidate"]["decision_status"] == "review_required"
    assert "疾病分類：需人工審閱（研究候選：擴張型心肌病變（DCM））。" in b["system_conclusion"]
    assert "系統標記之異常發現：左心室收縮功能下降。" in b["system_conclusion"]
    assert "故相關指標不予判讀。" in c["system_conclusion"] and "右心室指標未評估" not in c["system_conclusion"]
    assert set(c["blocked_reasons"].values()) == {"分割品質檢查未通過，不判讀"}
    assert "未產生研究候選（原因見審閱頁的分析狀態）" in c["system_conclusion"]
    assert d["assessable"] is False and "分割品質檢查未通過" in d["not_assessable_reasons"][0]
    for data in (a, b, c):
        assert data["patient"]["hr"] is not None and data["patient"]["bp"]


@pytest.mark.parametrize("name", V.variant_names())
def test_variant_conclusion_lines_have_no_final_period(name):
    lines = V.make_variant(name)["system_conclusion"].splitlines()
    assert lines[0].startswith("定量結果（參考範圍：Kawel-Boehm 2020，依輸入性別：")
    assert any(line.startswith("左心室射出分率 ") for line in lines)
    assert not any("指數" in line or "未評估" in line for line in lines)  # no index values, no 未評估 sentence
    for line in lines[1:]:
        if not line.startswith(("疾病分類", "候選排序", "檢查適應症", "系統標記之異常發現", "分割品質檢查", "定量結果：無")):
            assert not line.endswith("。"), line


@pytest.mark.parametrize(
    "sentence",
    [
        "研究候選為「擴張型心肌病變（DCM）」（非診斷）。",
        "研究候選為「擴張型心肌病變」（非診斷）。",  # plain name without the code
        "研究候選為擴張型心肌病變（DCM）（非診斷）。",
        "疾病分類研究候選：擴張型心肌病變（DCM），非診斷。",
    ],
)
def test_new_and_old_candidate_names_pass(fixture_input, sentence):
    data = fixture_input(B)
    assert check_diagnosis(sentence)["ok"]
    assert check_contradiction(sentence, data)["ok"]


@pytest.mark.parametrize("sentence", ["研究候選為「心肌梗塞（MINF）」（非診斷）。", "研究候選為「心肌梗塞後」（非診斷）。",
                                      "研究候選為（MINF）（非診斷）。"])
def test_other_candidate_in_any_spelling_is_a_contradiction(fixture_input, sentence):
    assert not check_contradiction(sentence, fixture_input(B))["ok"]  # B ranks DCM and NOR only


def test_minf_old_and_new_name_match_the_input():
    data = V.make_variant("minf_candidate")  # names with codes in the input
    for text in ("研究候選為「心肌梗塞（MINF）」（非診斷）。", "研究候選為「心肌梗塞後」（非診斷）。"):
        assert check_contradiction(text, data)["ok"]
        assert check_diagnosis(text)["ok"]


@pytest.mark.parametrize(
    ("name", "text", "ok"),
    [
        ("low_lvef_28", "左心室射出分率 LVEF 為 28.0%，偏低。", True),
        ("low_lvef_28", "左心室射出分率 LVEF 為 28.0%，在參考範圍內。", False),
        ("lv_dilation", "左心室舒張末期容積 LVEDV 為 260.0 mL，高於參考範圍。", True),
        ("lv_dilation", "左心室舒張末期容積 LVEDV 為 260.0 mL，屬正常。", False),
        ("lv_dilation", "左心室收縮末期容積 LVESV 偏低。", False),
        ("high_lv_mass", "左心室心肌質量 LVM 為 190.0 g，偏高。", True),
        ("high_lv_mass", "左心室心肌質量 LVM 正常。", False),
        ("all_normal", "左心室射出分率 LVEF 為 60.0%，正常。", True),
        ("all_normal", "左心室射出分率 LVEF 偏高。", False),
        ("female_patient", "左心室射出分率 LVEF 為 61.5%，正常。", True),
    ],
)
def test_contradiction_rule_reads_the_v6_conclusion(name, text, ok):
    """Checks rule g: the high/low words of 4.1 match the one-line-per-metric conclusion (4.2)."""
    data = V.make_variant(name)
    assert check_contradiction(text, data)["ok"] is ok


def test_v6_conclusion_directions_are_read():
    from cmr.module5.check import metric_claims

    data = V.make_variant("lv_dilation")
    claims = {(c["key"], c["kind"]) for c in metric_claims(data["system_conclusion"], data) if not c["negated"]}
    assert claims == {("lvef", "normal"), ("lv_edv", "high"), ("lv_esv", "high")}
    # The header, the candidate lines and the indication give no direction claim.
    assert not metric_claims("定量結果（參考範圍：Kawel-Boehm 2020，依輸入性別：男）：\n疾病分類研究候選：正常（NOR），非診斷。", data)


def test_status_rule_with_new_conclusion_stays_on_metrics():
    data = V.make_variant("lv_dilation")
    assert check_status_unchanged("左心室舒張末期容積 LVEDV 為 260.0 mL，偏高。", data)["ok"]


@pytest.mark.parametrize("field", ["indication", "history"])
def test_free_text_over_the_limit_fails_with_a_clear_note(field):
    data = V.make_variant("all_normal")
    data["patient"][field] = "胸" * (MAX_FREE_TEXT + 1)
    with pytest.raises(DeidFailure, match=f"超過 {MAX_FREE_TEXT} 字"):
        prepare_input(data)
    result = generate(data, client_factory=lambda *a: pytest.fail("no call expected"))
    assert result["status"] == "failed" and f"patient.{field} 超過 {MAX_FREE_TEXT} 字" in result["note"]
    data["patient"][field] = "胸" * MAX_FREE_TEXT
    assert prepare_input(data)[0]["patient"][field] == "胸" * MAX_FREE_TEXT


@pytest.mark.parametrize("name", ["lv_dilation", "candidate_null"])
def test_prompt_asks_for_threshold_words_units_and_no_generic_disease_words(name):
    from cmr.module5.prompt import PASSAGE_HEADING, build_case_text

    text = build_case_text(prepare_input(V.make_variant(name))[0])
    assert "門檻與分級數字" in text and "一律不要寫出數字" in text
    assert "單位照抄" in text
    assert "「心臟病」「心肌炎」這類泛稱" in text
    assert "門檻數字只供理解" in PASSAGE_HEADING


# --- finding lines and QC lines ---------------------------------------------------------------------


def test_review_required_is_the_real_model_form_and_example_a_keeps_needs_review():
    a = V.make_variant("all_normal")
    assert a["research_candidate"]["decision_status"] == "needs_review" and "候選排序" not in a["system_conclusion"]
    d = V.make_variant("lv_dilation")
    rc = d["research_candidate"]
    assert rc["decision_status"] == "review_required" and rc["label"] == "需人工審閱（研究候選：擴張型心肌病變（DCM））"
    lines = d["system_conclusion"].splitlines()
    i = lines.index("疾病分類：需人工審閱（研究候選：擴張型心肌病變（DCM））。")
    assert lines[i + 1] == "候選排序：擴張型心肌病變（DCM） > 正常（NOR）。"
    assert "系統標記之異常發現：左心室擴大。" in lines


@pytest.mark.parametrize(
    ("name", "text", "ok"),
    [
        ("lv_dilation", "研究候選為「擴張型心肌病變（DCM）」（非診斷）。", True),
        ("lv_dilation", "研究候選為「正常（NOR）」（非診斷）。", True),  # second in the ranking
        ("lv_dilation", "研究候選為「肥厚型心肌病變（HCM）」（非診斷）。", False),
        ("lv_dilation", "左心室舒張末期容積 LVEDV 為 260.0 mL，在參考範圍內。", False),
        ("lv_dilation", "系統標記的異常發現為左心室擴大，左心室容積正常。", False),
        ("low_lvef_28", "系統標記的異常發現為左心室收縮功能下降與心輸出量偏低。", True),
        ("low_lvef_28", "左心室射出分率 LVEF 為 28.0%，正常。", False),
        ("blocked_rv", "左心室射出分率 LVEF 為 60.0%，在參考範圍內。", True),
        ("indication_and_history", "左心室射出分率 LVEF 為 60.0%，在參考範圍內。", True),
    ],
)
def test_contradiction_rule_with_review_required_and_new_lines(name, text, ok):
    assert check_contradiction(text, V.make_variant(name))["ok"] is ok


def test_finding_line_and_qc_lines_give_no_metric_direction():
    from cmr.module5.check import conclusion_metric_lines, metric_claims

    # LOW_CARDIAC_OUTPUT from LVCI only: LVCO is normal. The finding line must not make LVCO "low".
    data = V.build_variant(bsa=3.0, lv_edv=150.0, lv_esv=90.0)
    status = {m["key"]: m["status"] for m in data["metrics"]}
    assert status["co"] == "normal" and status["ci"] == "low"
    assert "心輸出量偏低" in data["system_conclusion"]
    assert check_contradiction("LVCO 為 4.2 L/min，在參考範圍內。", data)["ok"]
    assert not check_contradiction("左心室射出分率 LVEF 為 40.0%，在參考範圍內。", data)["ok"]  # the check still reads the metric line
    # Only LVCI is low: "心輸出量在參考範圍內" is true for LVCO. LVCI itself must still not be called normal.
    assert check_contradiction("左心室心輸出量在參考範圍內，但心臟指數偏低。", data)["ok"]
    rv = V.make_variant("blocked_rv")["system_conclusion"]
    assert "分割品質檢查未通過" not in conclusion_metric_lines(rv)
    assert not [c for c in metric_claims(rv, V.make_variant("blocked_rv")) if c["key"].startswith("rv")]
    warn = V.make_variant("indication_and_history")["system_conclusion"]
    assert "分割品質檢查有警示（心尖切片的分割面積較小）。" in warn


@pytest.mark.parametrize(
    ("state", "line"),
    [
        ("insufficient_data", "疾病分類：資料不足（無法分類）。"),
        ("out_of_scope", "疾病分類：超出範圍（無法分類）。"),
        ("failed", "疾病分類：未產生研究候選（原因見審閱頁的分析狀態）。"),
    ],
)
def test_classification_states_without_candidate(state, line):
    from cmr.module5.prompt import build_case_text

    data = V.build_variant(classification=state)
    assert line in data["system_conclusion"].splitlines() and "候選排序" not in data["system_conclusion"]
    clean, _ = prepare_input(data)
    assert clean["research_candidate"]["top_candidate"] is None
    assert "本次沒有研究候選" in build_case_text(clean)
    assert check_contradiction("本次未產生研究候選。左心室射出分率 LVEF 為 60.0%，在參考範圍內。", data)["ok"]
    assert not check_contradiction("研究候選為「正常（NOR）」（非診斷）。", data)["ok"]
    assert not check_diagnosis("左心室射出分率正常，符合心肌梗塞。")["ok"]


# --- defensive inputs (LVEF blocked gives assessable=false, never module 5) -----------


def test_lvef_blocked_input_does_not_crash_and_lvef_is_never_quoted(fake_client_cls, make_factory, index_dir, arms_config):
    from cmr.module5.check import check_blocked
    data = V.build_variant(blocked={"lvef": V.QC_REASON})
    assert "左心室射出分率" not in data["system_conclusion"]
    clean, _ = prepare_input(data)
    assert all(m["key"] != "lvef" for m in clean["metrics"])
    client = fake_client_cls(GOOD_A)  # GOOD_A quotes LVEF 60.0%
    factory, _ = make_factory(client)
    result = generate(data, index_dir=index_dir, arm="D", client_factory=factory, config_path=arms_config)
    assert result["status"] == "failed" and "blocked_keys" in result["note"]
    measured = client.prompts[0].user_prompt.split("【系統量測")[1].split("【其中")[0]
    assert "左心室射出分率" not in measured
    assert check_blocked("左心室射出分率未評估（品質檢查未通過或無法計算）。", data)["ok"]


def test_all_metrics_blocked_fails_before_any_call(fake_client_cls, make_factory, index_dir, arms_config):
    data = V.build_variant(blocked={k: V.QC_REASON for k in V._META})
    assert data["metrics"] == [] and data["system_conclusion"].startswith("定量結果：無可用之定量結果。")
    factory, calls = make_factory(fake_client_cls(GOOD_A))
    result = generate(data, index_dir=index_dir, arm="D", client_factory=factory, config_path=arms_config)
    assert result["status"] == "failed" and "metrics" in result["note"] and calls == []
