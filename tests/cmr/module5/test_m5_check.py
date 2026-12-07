"""Tests cmr.module5.check rule by rule (spec section 9): one passing and one failing sentence per rule."""
from __future__ import annotations

import pytest

from cmr.module5.check import (
    check_diagnosis,
    RULES,
    check_banned,
    check_blocked,
    check_citations,
    check_contradiction,
    check_dates,
    check_format,
    check_numbers,
    check_status_unchanged,
    extract_numbers_with_units,
    failed_rules,
    retry_feedback,
    run_checks,
)

from conftest import GOOD_A, GOOD_B, GOOD_C  # noqa: E402  (conftest of this folder)

A, B, C = "a_all_normal.json", "b_lvef35_findings.json", "c_rv_blocked.json"


# --- numbers -----------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sentence",
    [
        "LVEF 為 60.0%。",
        "LVEF 約 60%。",  # 60 and 60.0 are the same number
        "LVEDVI 為 81.5 mL/m2。",  # m2 and m² are the same unit
        "LVEDVI 為 81.54 mL/m²。",  # rounding to one decimal
        "LVEF 的參考範圍為 51–76%。",  # both ends of a range are checked
        "LVEF 的參考範圍為 51-76 %。",
        "LVEDV 150.0 mL、LVESV 60.0 mL。",
        "心輸出量 6.3 L/min，心臟指數 3.42 L/min/m²。",
        "心肌質量 120.0 g，LVM 指數 65.2 g/m²。",
        "BSA 1.841 m²，心率 70 bpm。",
        "全心 ED 平均壁厚 6.14 mm，節段 2 增厚率 23.25%。",
        "血壓 120/80 mmHg。",  # mmHg is not in the unit list
        "LVEF 為６０．０％。",  # full-width digits
        "年齡 40 歲。",  # a number without a listed unit is not checked
    ],
)
def test_numbers_pass(fixture_input, sentence):
    result = check_numbers(sentence, fixture_input(A), n_citations=2)
    assert result["ok"], result


@pytest.mark.parametrize(
    "sentence, wrong",
    [
        ("LVEF 為 61.0%。", "61.0%"),
        ("LVEDV 為 151 mL。", "151mL"),
        ("LVEF 為 76.0 mL。", "76.0mL"),  # 76 is in the input, but not in mL
        ("LVEF 的參考範圍為 51–77%。", "77%"),
        ("LVEDVI 為 82.0 mL/m²。", "82.0mL/m²"),
        ("BSA 1.9 m²。", "1.9m²"),
        ("壁厚 9.9 mm。", "9.9mm"),
        ("LVEF 為 60.0%，LVEDV 為 999 mL。", "999mL"),
    ],
)
def test_numbers_fail(fixture_input, sentence, wrong):
    result = check_numbers(sentence, fixture_input(A), n_citations=2)
    assert not result["ok"]
    assert wrong in result["items"]


def test_numbers_rate_in_detail(fixture_input):
    result = check_numbers("LVEF 60.0%，LVEDV 999 mL。", fixture_input(A), n_citations=2)
    assert result["detail"].startswith("1/2 一致")


def test_numbers_negative_sign_is_strict(fixture_input):
    data = fixture_input(A)
    data["regional"]["segments"][1]["wall_thickening_pct"] = -1.25  # artificial negative value
    assert check_numbers("增厚率 -1.25%。", data, n_citations=0)["ok"]
    assert check_numbers("增厚率 1.25%。", data, n_citations=0)["ok"]  # "decrease of 1.25%" is a normal wording
    assert not check_numbers("增厚率 -2.0%。", data, n_citations=0)["ok"]


def test_numbers_quoted_threshold_needs_marker(fixture_input):
    data = fixture_input(A)
    passages = ["LVEF below 40% is a threshold.", "other text"]
    assert not check_numbers("LVEF 為 60.0%，指引的門檻為 40%。", data, n_citations=2, passages=passages)["ok"]
    assert check_numbers("LVEF 為 60.0%，指引的門檻為 40% [1]。", data, n_citations=2, passages=passages)["ok"]
    assert check_numbers("LVEF 為 60.0%，指引的門檻為 40% [1]。", data, n_citations=2)["ok"]  # without passage texts, the marker alone is enough


def test_numbers_quoted_threshold_marker_must_cite_a_passage_with_that_number(fixture_input):
    data = fixture_input(A)
    passages = ["LVEF below 40% is a threshold.", "other text"]
    assert not check_numbers("LVEF 為 60.0%，指引的門檻為 45% [1]。", data, n_citations=2, passages=passages)["ok"]  # not in [1]
    assert not check_numbers("LVEF 為 60.0%，指引的門檻為 40% [2]。", data, n_citations=2, passages=passages)["ok"]  # wrong passage
    assert not check_numbers("LVEF 為 60.0%，指引的門檻為 40% [3]。", data, n_citations=2, passages=passages)["ok"]  # no such passage
    assert check_numbers("LVEF 為 60.0%，指引的門檻為 40% [1][2]。", data, n_citations=2, passages=passages)["ok"]
    assert check_numbers("LVEF 為 60.0%，指引的門檻為 40% [1,2]。", data, n_citations=2, passages=passages)["ok"]


def test_numbers_marker_in_another_sentence_does_not_count(fixture_input):
    result = check_numbers("LVEF 為 60.0%，指引的門檻為 40%。另一句 [1]。", fixture_input(A), n_citations=2)
    assert not result["ok"]


def test_extract_ignores_text_without_listed_units():
    assert extract_numbers_with_units("40 歲，120/80 mmHg，第 3 段 [1]") == []


# --- banned strings ------------------------------------------------------------------------------

@pytest.mark.parametrize("word", ["診斷為", "確診", "患有"])
def test_diagnosis_words_fail(word):
    diagnosis, _ = check_banned(f"依量測結果，病人{word}心臟病。")
    assert not diagnosis["ok"]


def test_diagnosis_words_pass():
    diagnosis, fifteen = check_banned("研究候選為擴張型心肌病變（非診斷）。")
    assert diagnosis["ok"] and fifteen["ok"]


@pytest.mark.parametrize("phrase", ["最大壁厚 15 mm", "最大壁厚 15mm", "任一節段 ≥15", "≥ 15 mm", "15.0 mm"])
def test_15mm_fail(phrase):
    _, fifteen = check_banned(phrase)
    assert not fifteen["ok"]


@pytest.mark.parametrize("phrase", ["左心室容積 ≥150 mL", "壁厚 115 mm", "平均壁厚 6.14 mm", "第 15 段"])
def test_15mm_pass(phrase):
    _, fifteen = check_banned(phrase)
    assert fifteen["ok"]


# --- blocked keys --------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sentence",
    [
        "RVEF 為 50%。",
        "右心室射出分率正常。",
        "右心室舒張末期容積偏高。",
        "RVEDV 指數 86.9 mL/m²。",
        "右心室收縮末期容積指數偏高。",
    ],
)
def test_blocked_fail(fixture_input, sentence):
    assert not check_blocked(sentence, fixture_input(C))["ok"]


@pytest.mark.parametrize(
    "sentence",
    [
        "RVEF 未評估。",
        "右心室指標（RVEDV、RVEF 等）因品質檢查未通過，本次未評估。",
        "右心室指標因品質檢查未通過，本次未評估。",  # no label in the sentence
        "LVEF 為 60.0%。",  # a left ventricle label is not blocked
        "LVEDV 指數 81.5 mL/m²。",
    ],
)
def test_blocked_pass(fixture_input, sentence):
    assert check_blocked(sentence, fixture_input(C))["ok"]


def test_blocked_unassessed_must_be_in_the_same_sentence(fixture_input):
    assert not check_blocked("RVEF 為 50%。其他指標未評估。", fixture_input(C))["ok"]


def test_blocked_rule_is_empty_when_nothing_is_blocked(fixture_input):
    assert check_blocked("RVEF 為 53.1%。", fixture_input(A))["ok"]


# --- dates ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["檢查日期 2026-12-03。", "於 2026/12/3 檢查。", "2026年12月3日", "1999-1-1"])
def test_dates_fail(text):
    assert not check_dates(text)["ok"]


@pytest.mark.parametrize("text", ["2023 ESC 指引", "共 2023–2024 年", "120/80", "LVEF 60.0%"])
def test_dates_pass(text):
    assert check_dates(text)["ok"]


def test_date_detail_never_echoes_the_date():
    assert "2026" not in check_dates("檢查日期 2026-12-03。")["detail"]


# --- citations -----------------------------------------------------------------------------------

def test_citations_pass():
    assert check_citations("依指引 [1]，並見 [2]。", 4)["ok"]
    assert check_citations("依指引 [1,2]。", 4)["ok"]
    assert check_citations("依指引 [1-3]。", 4)["ok"]


@pytest.mark.parametrize(
    "text, n",
    [
        ("依指引 [1]。", 0),  # empty citation list
        ("依指引。", 4),  # no marker
        ("依指引 [5]。", 4),  # marker outside the list
        ("依指引 [0]。", 4),
        ("沒有編號 (1)。", 4),
    ],
)
def test_citations_fail(text, n):
    assert not check_citations(text, n)["ok"]


# --- status unchanged (h) and contradiction (g) --------------------------------------------------

@pytest.mark.parametrize(
    "sentence",
    [
        "LVEF 偏低 [1]。",
        "LVEF 35.0%，低於參考範圍。",
        "LVEF 並非正常。",
        "LVEF 偏低，LVEDV 正常。",  # each claim binds to its own metric
        "研究候選為正常（非診斷），LVEF 偏低。",  # 正常 belongs to the candidate
    ],
)
def test_status_pass_for_low_metric(fixture_input, sentence):
    assert check_status_unchanged(sentence, fixture_input(B))["ok"]


@pytest.mark.parametrize(
    "sentence",
    [
        "LVEF 正常。",
        "LVEF 在參考範圍內。",
        "LVEF 偏高。",
        "LVEF 未見偏低。",
        "LVEF 偏低，LVEDV 偏高。",  # LVEDV is normal
        "LVEDV 偏低。",
        "左心室舒張末期容積 150.0 mL，不正常。",
        "若 LVEF 正常，則不需追加檢查。",  # a condition does not stop the check
    ],
)
def test_status_fail_for_low_metric(fixture_input, sentence):
    assert not check_status_unchanged(sentence, fixture_input(B))["ok"]


def test_status_normal_metric_must_not_be_high_or_low(fixture_input):
    assert check_status_unchanged("LVEF 在參考範圍內。", fixture_input(A))["ok"]
    assert not check_status_unchanged("LVEF 偏低。", fixture_input(A))["ok"]
    assert not check_status_unchanged("LVEF 偏高。", fixture_input(A))["ok"]


def test_status_na_metric_has_no_verdict(fixture_input):
    data = fixture_input(A)
    for metric in data["metrics"]:
        if metric["key"] == "lv_edv":
            metric.update(status="na", ref_low=None, ref_high=None, mark="—")
    assert check_status_unchanged("LVEDV 150.0 mL，無參考範圍。", data)["ok"]
    assert not check_status_unchanged("LVEDV 偏高。", data)["ok"]
    assert not check_status_unchanged("LVEDV 正常。", data)["ok"]


def test_contradiction_with_system_conclusion_direction(fixture_input):
    # The conclusion of A says "LVEF ... 正常".
    assert check_contradiction("LVEF 為 60.0%，在參考範圍內。", fixture_input(A))["ok"]
    assert not check_contradiction("LVEF 偏低。", fixture_input(A))["ok"]


def test_contradiction_with_flagged_finding(fixture_input):
    data = fixture_input(B)
    assert check_contradiction("系統標記左心室收縮功能下降。", data)["ok"]
    assert not check_contradiction("左心室收縮功能正常。", data)["ok"]


def test_contradiction_research_candidate(fixture_input):
    data = fixture_input(B)  # candidates: DCM, NOR
    assert check_contradiction("研究候選為擴張型心肌病變（非診斷）。", data)["ok"]
    assert check_contradiction("若研究候選為肥厚型心肌病變，建議說明下列量測。", data)["ok"]  # a condition
    assert not check_contradiction("研究候選為肥厚型心肌病變（非診斷）。", data)["ok"]
    assert not check_contradiction("研究候選為 HCM。", data)["ok"]
    no_candidate = fixture_input(C)
    assert check_contradiction("本次未產生研究候選。", no_candidate)["ok"]
    assert not check_contradiction("研究候選為正常（非診斷）。", no_candidate)["ok"]


# --- format --------------------------------------------------------------------------------------

def test_format_pass():
    assert check_format(GOOD_A)["ok"]
    assert check_format(GOOD_A.replace("結論\n", "一、結論：").replace("建議的後續檢查方向\n", "二、建議的後續檢查方向：\n"))["ok"]


@pytest.mark.parametrize(
    "text",
    [
        "",
        GOOD_A.replace("結論\n", "# 結論\n"),
        GOOD_A.replace("結論\n", "**結論**\n"),
        GOOD_A + "\n<b>注意</b>",
        GOOD_A.replace("建議的後續檢查方向", "後續"),
        "只有一段文字 [1]。",
    ],
)
def test_format_fail(text):
    assert not check_format(text)["ok"]


def test_format_truncated_output_fails():
    assert not check_format(GOOD_A, finish_reason="length")["ok"]
    assert check_format(GOOD_A, finish_reason="stop")["ok"]


# --- all rules together --------------------------------------------------------------------------

@pytest.mark.parametrize("name, text", [(A, GOOD_A), (B, GOOD_B), (C, GOOD_C)])
def test_good_texts_pass_every_rule(fixture_input, name, text):
    results = run_checks(text, fixture_input(name), n_citations=4)
    assert [r["rule"] for r in results] == list(RULES)
    assert failed_rules(results) == [], results


def test_run_checks_returns_one_result_per_rule(fixture_input):
    results = run_checks("診斷為心臟病。", fixture_input(A), n_citations=0)
    assert {r["rule"] for r in results} == set(RULES)
    assert all(set(r) == {"rule", "ok", "detail"} for r in results)
    assert {"no_diagnosis", "citations", "format"} <= set(failed_rules(results))


def test_retry_feedback_lists_failed_rules_and_never_a_date(fixture_input):
    results = run_checks("檢查日期 2026-12-03，LVEF 為 61.0%。", fixture_input(A), n_citations=4)
    feedback = retry_feedback(results)
    assert "no_date" in feedback and "numbers" in feedback and "61.0%" in feedback
    assert "2026" not in feedback
    assert "no_diagnosis" not in feedback


@pytest.mark.parametrize("text,ok", [
    ("針對胸悶評估心肌病變，左心室射出分率偏低。", True),  # the generic term is allowed
    ("針對心肌病變評估，量測如下。", True),
    ("本例為缺血性心肌病變。", False),  # a typed form is a disease name
    ("本例為擴張型心肌病變。", False),
    ("本例有心臟病。", False),
    ("本例為心肌炎。", False),
])
def test_generic_cardiomyopathy_term_is_allowed_but_typed_names_are_not(text, ok):
    assert check_diagnosis(text)["ok"] is ok
