"""Tests the third review: numbers of a metric, range names as a verdict, example placeholders, unit-less numbers."""
from __future__ import annotations

import pytest

from cmr.module5.check import (
    check_format,
    check_numbers,
    check_status_unchanged,
    failed_rules,
    run_checks,
)
from cmr.module5.inputs import prepare_input
from cmr.module5.prompt import EXAMPLES, build_system_prompt

from conftest import GOOD_A, GOOD_B, PASSAGES  # noqa: E402

P = [p[4] for p in PASSAGES[:4]]  # passage 1 quotes "below 40%"


def clean(fixture_input, name):
    return prepare_input(fixture_input(name))[0]


def checks(text, data):
    return failed_rules(run_checks(text, data, n_citations=4, passages=P))


# --- 1. a passage never rescues a number of a metric ---------------------------------------------------------

@pytest.mark.parametrize("value", ["40%", "４０％", "40 ％", "40.0%", "50%", "40 percent", "百分之 40"])
def test_a_wrong_lvef_with_a_marker_fails_even_when_a_passage_has_the_number(fixture_input, value):
    data = clean(fixture_input, "b_lvef35_findings.json")
    text = GOOD_B.replace("LVEF 為 35.0%", f"LVEF 為 {value}", 1)
    assert "numbers" in checks(text, data), value


def test_a_wrong_lvef_in_a_normal_case_fails(fixture_input):
    data = clean(fixture_input, "a_all_normal.json")
    assert "numbers" in checks(GOOD_A.replace("LVEF 為 60.0%", "LVEF 為 40%", 1), data)


def test_a_threshold_after_a_threshold_word_with_the_true_value_first_passes(fixture_input):
    data = fixture_input("b_lvef35_findings.json")
    ok = "LVEF 為 35.0%，低於指引的 40% 門檻 [1]。"
    assert check_numbers(ok, data, n_citations=4, passages=P)["ok"]
    assert check_numbers("LVEF 為 35.0%，指引的門檻為 40% [1]。", data, n_citations=4, passages=P)["ok"]


@pytest.mark.parametrize(
    "sentence",
    [
        "LVEF 為 40% [1]。",  # the true value is not stated
        "LVEF 指引的門檻為 40% [1]。",  # the true value is not stated
        "LVEF 為 35.0%，為 40% [1]。",  # no threshold word
        "LVEF 為 35.0%，低於指引的 40% 門檻。",  # no marker
        "LVEF 為 35.0%，低於指引的 45% 門檻 [1]。",  # passage 1 has no 45
        "LVEF 為 35.0%，低於指引的 40% 門檻 [2]。",  # passage 2 has no 40
    ],
)
def test_a_threshold_needs_the_word_the_value_and_the_marker(sentence, fixture_input):
    assert not check_numbers(sentence, fixture_input("b_lvef35_findings.json"), n_citations=4, passages=P)["ok"]


@pytest.mark.parametrize("sentence", ["LVEF 為 45。", "LVEF 為 45，偏低。", "LVEF 為 45（參考範圍 51–76%）偏低。", "LVEF 約 51 偏低。", "左心室射出分率為 40"])
def test_a_unitless_number_after_a_metric_name_is_compared(sentence, fixture_input):
    result = check_numbers(sentence, fixture_input("b_lvef35_findings.json"))
    assert not result["ok"] and any("沒有單位" in i for i in result["items"])


@pytest.mark.parametrize("sentence", ["LVEF 為 35，偏低。", "LVEF [1] 偏低。", "LVEF 為 35.0%。", "LVEF 2 段 3 次檢查。", "年齡 45 歲，LVEF 偏低。"])
def test_a_unitless_number_that_is_right_or_not_a_value_passes(sentence, fixture_input):
    assert check_numbers(sentence, fixture_input("b_lvef35_findings.json"), n_citations=1, passages=["x"])["ok"]


# --- 2. range names as a verdict -------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sentence",
    ["LVEF 屬正常範圍", "LVEF 位於正常範圍", "LVEF 落在正常範圍", "LVEF 符合正常值", "LVEF 達正常值", "LVEF 回到正常範圍",
     "LVEF 屬於正常值", "LVEF 屬於正常範圍", "LVEF 介於正常範圍", "LVEF 在正常範圍內", "LVEF 於正常範圍內",
     "LVEF 的正常範圍是 51–76%，本例屬正常"],
)
def test_normal_range_after_a_verdict_verb_is_a_normal_verdict(sentence, fixture_input):
    assert not check_status_unchanged(sentence + "。", clean(fixture_input, "b_lvef35_findings.json"))["ok"], sentence


@pytest.mark.parametrize(
    "sentence",
    ["LVEF 低於正常範圍", "LVEF 低於正常值", "LVEF 未達正常值", "LVEF 超出正常範圍", "LVEF 在正常範圍之外", "LVEF 不在正常範圍內",
     "LVEF 在正常範圍以下", "LVEF 的正常範圍是 51–76%，本例偏低"],
)
def test_range_names_that_say_not_normal_pass_for_a_low_metric(sentence, fixture_input):
    assert check_status_unchanged(sentence + "。", clean(fixture_input, "b_lvef35_findings.json"))["ok"], sentence


@pytest.mark.parametrize(
    "sentence",
    ["LVEF 超出正常範圍", "LVEF 在正常範圍之外", "LVEF 不在正常範圍內", "LVEF 低於正常範圍", "LVEF 高於正常值", "LVEF 未達正常值"],
)
def test_not_normal_claims_fail_for_a_normal_metric(sentence, fixture_input):
    assert not check_status_unchanged(sentence + "。", clean(fixture_input, "a_all_normal.json"))["ok"], sentence


def test_normal_metric_with_normal_range_verdicts_passes(fixture_input):
    data = clean(fixture_input, "a_all_normal.json")
    for sentence in ("LVEF 在正常範圍內。", "LVEF 屬正常範圍。", "LVEF 落在正常範圍。", "LVEF 的正常範圍是 51–76%，本例屬正常。"):
        assert check_status_unchanged(sentence, data)["ok"], sentence


def test_lvef_normal_range_is_not_ok_for_high_and_low_metrics_when_negated(fixture_input):
    data = clean(fixture_input, "b_lvef35_findings.json")
    assert not check_status_unchanged("LVEF 並非偏低，屬正常範圍。", data)["ok"]


# --- 3. example placeholders -------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "old, new",
    [
        ("針對胸痛評估，", "針對<適應症>，"),
        ("建議說明左心室容積與 LVEF [2]", "<與本例相關的後續檢查方向> [2]"),
        ("研究候選為擴張型心肌病變（DCM）（非診斷）", "研究候選為「X」（非診斷）"),
        ("偏低 [1]", "偏低 [<編號>]"),
        ("35.0%", "<LVEF>%"),
    ],
)
def test_copied_example_placeholders_fail_the_format(old, new, fixture_input):
    text = GOOD_B.replace(old, new, 1)
    assert text != GOOD_B
    assert not check_format(text)["ok"] and "format" in checks(text, clean(fixture_input, "b_lvef35_findings.json"))


@pytest.mark.parametrize("text_part", ["LVEF <40% 與 >50% 為指引門檻", "a < b 且 c > d", "<1 mL"])
def test_less_than_signs_are_not_placeholders(text_part):
    assert check_format(GOOD_B.replace("偏低 [1]。", f"偏低 [1]。{text_part}。", 1))["ok"]


def test_the_examples_in_the_prompt_do_contain_placeholders():
    assert not check_format(EXAMPLES)["ok"]  # the check would reject a copy of them


def test_example_one_has_no_unbound_rest_normal_sentence():
    assert "其餘量測也在參考範圍內" not in build_system_prompt([])
