"""Regression tests for the independent review (9 items). Each case is a counterexample that passed before."""
from __future__ import annotations

import sys

import pytest

from cmr.module5.check import (
    check_blocked,
    check_citations,
    check_dates,
    check_diagnosis,
    check_numbers,
    check_out_of_scope,
    check_status_unchanged,
    check_wall_verdict,
    extract_numbers_with_units,
    run_checks,
    failed_rules,
    check_banned,
    check_contradiction,
)
from cmr.module5.inputs import DeidFailure, clean_text, prepare_input
from cmr.rag.prompt import build_report_messages, scan_prompt_text

from conftest import GOOD_A, GOOD_B, GOOD_C, PASSAGES  # noqa: E402

A, B, C = "a_all_normal.json", "b_lvef35_findings.json", "c_rv_blocked.json"
P4 = [p[4] for p in PASSAGES[:4]]
gen_module = sys.modules["cmr.module5.generate"]
NEUTRAL = "［已遮蔽］"


def seal(case_text: str, system: str = "sys") -> object:
    return build_report_messages(
        system, case_text, anon_id="case_0123456789ab", retrieved_passages=[], passage_headers=[], passage_heading="h"
    )


# --- 1. choke point --------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "王小明 0912345678 A123456789 x@y.com",
        "檢查日2023-03-04",
        "於 2023-03-04",
        "２０２３-０３-０４",
        "112年3月4日",
        "民國一一二年三月四日",
        "3月4日胸痛",
        "電話０９１２３４５６７８",
        "test＠example.com",
    ],
)
def test_choke_point_refuses_personal_data_and_dates(text):
    with pytest.raises(ValueError):
        seal(text)
    with pytest.raises(ValueError):
        seal("ok", system=text)


def test_shared_date_scan_sees_dates_next_to_cjk_and_full_width_digits():
    for text in ("檢查日2023-03-04", "２０２３-０３-０４", "日期20230304胸痛"):
        assert scan_prompt_text("", text)["date"] == 1, text
    assert scan_prompt_text("", "LVEF 60.0%，BSA 1.841 m²")["date"] == 0


# --- 2. address, e-mail, titles ----------------------------------------------------------------------

@pytest.mark.parametrize(
    "text, gone",
    [
        ("住址台北市信義路5段7號", "信義路"),
        ("台北市大安區忠孝東路三段1號", "忠孝東路"),
        ("新北市板橋區文化路一段100號5樓", "文化路"),
        ("test＠example.com", "example.com"),
        ("Dr. Lin 轉介", "Lin"),
        ("林醫師轉介", "林"),
        ("陳主任門診", "陳"),
        ("Ａ１２３４５６７８９", "１２３"),
        ("民國一一二年三月四日", "三月"),
        ("3月4日胸痛", "3月"),
        ("2023年3月", "2023"),
    ],
)
def test_free_text_masks_address_email_titles_dates(text, gone):
    clean, n = clean_text(text, field="x")
    assert gone not in clean and n >= 1 and NEUTRAL in clean


@pytest.mark.parametrize("text", ["胸痛評估", "高血壓、糖尿病", "主治醫師建議追蹤", "心臟內科醫師轉介", "由判讀醫師判定", "供醫師參考"])
def test_free_text_keeps_clean_text(text):
    assert clean_text(text, field="x") == (text, 0)


# --- 3. diagnosis words and disease names ---------------------------------------------------------------

@pytest.mark.parametrize(
    "sentence",
    [
        "病史有高血壓，推測為高血壓性心臟病。",
        "本例判定為擴張型心肌病變。",
        "本例屬於擴張型心肌病變。",
        "此病人是 DCM。",
        "影像符合擴張型心肌病變的診斷標準。",
        "診斷：擴張型心肌病變。",
        "病人罹患擴張型心肌病變。",
        "臨床診斷是擴張型心肌病變。",
        "考慮為心肌梗塞後變化。",
        "影像較像肥厚型心肌病變。",
        "研究候選為擴張型心肌病變。",  # a candidate sentence without 非診斷 is not enough
    ],
)
def test_diagnosis_and_disease_names_fail(sentence):
    assert not check_diagnosis(sentence)["ok"]


@pytest.mark.parametrize(
    "sentence",
    [
        "研究候選為擴張型心肌病變（非診斷）。",
        "若研究候選為肥厚型心肌病變，建議說明下列量測。",
        "不可據此推論肥厚型心肌病變。",
        "LVEF 在參考範圍內。",
        "本系統未評估心肌炎。",
    ],
)
def test_diagnosis_wording_pass(sentence):
    assert check_diagnosis(sentence)["ok"]


# --- 4. 15 mm spellings and wall verdicts ------------------------------------------------------------------

@pytest.mark.parametrize(
    "phrase",
    ["最大壁厚≧15", "最大壁厚達15公釐", "最大壁厚達十五毫米", "最大壁厚 1.5 cm", "最大壁厚大於等於15", "最大壁厚 ≧ 15 mm", "最大壁厚＞＝15"],
)
def test_15mm_spellings(phrase):
    assert not check_banned(phrase)[1]["ok"]


@pytest.mark.parametrize(
    "sentence",
    ["節段壁厚顯示心肌肥厚。", "基底下壁變薄。", "最大壁厚提示肥厚型心肌病變。", "室壁厚度異常。", "wall thickness is thickened."],
)
def test_wall_verdicts_fail(sentence):
    assert not check_wall_verdict(sentence)["ok"]


@pytest.mark.parametrize(
    "sentence",
    [
        "全心 ED 平均壁厚 6.14 mm，平均增厚率 29.75%。",
        "節段壁厚未作高低判定，不可判定肥厚或變薄。",
        "最大壁厚是否達診斷門檻（量法不同）本系統未評估。",
    ],
)
def test_wall_values_without_verdict_pass(sentence):
    assert check_wall_verdict(sentence)["ok"]


# --- 5. numbers bound to a metric -------------------------------------------------------------------------

def test_reference_borders_need_a_reference_cue(fixture_input):
    data = fixture_input(B)
    assert not check_numbers("LVEF 為 51%。", data)["ok"]
    assert not check_numbers("LVEF 為 76.0%。", data)["ok"]
    assert check_numbers("LVEF 為 35.0%（參考範圍 51–76%）。", data)["ok"]
    assert check_numbers("LVEF 為 35.0%，參考範圍 51–76%。", data)["ok"]
    assert not check_numbers("LVEF 為 51%（參考範圍 51–76%）。", data)["ok"]


def test_a_number_must_belong_to_its_metric(fixture_input):
    data = fixture_input(B)
    assert not check_numbers("右心室射出分率 RVEF 為 35.0%。", data)["ok"]  # RVEF is not in the metrics
    assert not check_numbers("LVEDV 為 35.0 mL。", data)["ok"]  # 35.0 is the value of LVEF
    assert not check_numbers("心臟指數為 60.0%。", data)["ok"]
    assert check_numbers("LVEF 與 LVEDV 分別為 35.0% 與 150.0 mL。", data)["ok"]  # the unit picks the metric
    assert check_numbers("BSA 1.841 m²，心率 70 bpm。", data)["ok"]


def test_a_score_is_not_a_probability(fixture_input):
    data = fixture_input(A)
    for sentence in (
        "研究候選為正常（非診斷），其機率為 60%。",
        "擴張型心肌病變的可能性約五成。",
        "研究候選的機率為 0.5。",
        "研究分數 0.5，信心 high，confidence 80%。",
    ):
        assert not check_numbers(sentence, data)["ok"], sentence
    assert check_numbers("研究分數（非機率）僅供參考。", data)["ok"]
    assert check_numbers("研究分數不是機率，LVEF 為 60.0%。", data)["ok"]


def test_thousands_separator_is_one_number(fixture_input):
    items = extract_numbers_with_units("LVEDV 1,150.0 mL")
    assert [i["value"] for i in items] == [1150.0]
    assert not check_numbers("左心室舒張末期容積 LVEDV 為 1,150.0 mL。", fixture_input(A))["ok"]


def test_unit_words_are_read(fixture_input):
    data = fixture_input(A)
    assert not check_numbers("LVEDV 為 999 毫升。", data)["ok"]
    assert not check_numbers("心率 120 次/分。", data)["ok"]
    assert not check_numbers("LVEF 為 百分之 41。", data)["ok"]
    assert check_numbers("心率 70 次/分。", data)["ok"]


# --- 6. direction words, conditions, synonyms ---------------------------------------------------------------

@pytest.mark.parametrize(
    "sentence",
    [
        "若依參考範圍，左心室射出分率屬正常。",
        "如果以參考範圍看是正常的。".replace("是正常的", "LVEF 是正常的"),
        "LVEF 不算低。",
        "LVEF 已恢復。",
        "LVEF 尚可。",
        "LVEF 保留。",
        "LVEF within normal limits.",
        "LVEF 落在參考範圍之內。",
        "LVEF 並非偏低。",
        "LVEF is preserved.",
    ],
)
def test_low_metric_cannot_be_called_normal(fixture_input, sentence):
    assert not check_status_unchanged(sentence, fixture_input(B))["ok"]


def test_condition_words_do_not_skip_the_check(fixture_input):
    assert not check_status_unchanged("若 LVEF 偏高，則……", fixture_input(B))["ok"]
    assert not check_contradiction("若依參考範圍，左心室射出分率屬正常。", fixture_input(B))["ok"]


# --- 7. blocked subjects ------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sentence",
    [
        "右心室功能下降。",
        "右心室擴大。",
        "右室EF 偏低。",
        "RV EF 偏低。",
        "right ventricular ejection fraction 偏低。",
        "RVEF 未評估，但看起來偏低。",
        "右心室指標未評估，推測正常。",
        "RV 功能良好。",
    ],
)
def test_blocked_ventricle_is_a_blocked_subject(fixture_input, sentence):
    assert not check_blocked(sentence, fixture_input(C))["ok"]


@pytest.mark.parametrize(
    "sentence",
    ["右心室指標因品質檢查未通過，本次未評估。", "RVEF 未評估。", "右心室指標（RVEDV、RVEF）未評估。", "LVEF 偏低。"],
)
def test_blocked_ventricle_ok_when_only_not_assessed(fixture_input, sentence):
    assert check_blocked(sentence, fixture_input(C))["ok"]


# --- 8. modalities the system cannot measure -------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sentence",
    ["LGE 未見疤痕。", "冠狀動脈無狹窄。", "瓣膜無明顯逆流。", "瓣膜未評估，但冠狀動脈應無狹窄。", "T1 mapping 正常。", "心包無積液。", "灌流正常。", "無纖維化。"],
)
def test_unmeasured_modalities_fail(sentence):
    assert not check_out_of_scope(sentence)["ok"]


@pytest.mark.parametrize(
    "sentence",
    [
        "本系統只有短軸 cine 影像，沒有 LGE、T1／T2、灌流、血流資料，本系統未評估此項。",
        "纖維化需要 LGE，本系統未評估此項。",
        "疤痕與存活心肌（需要 LGE）未評估。",
        "心律不整未評估。",
    ],
)
def test_unmeasured_modalities_pass_when_not_assessed(sentence):
    assert check_out_of_scope(sentence)["ok"]


# --- 9. deadline, cache, thinking, age, dates, citations ----------------------------------------------------------------

def test_deadline_stops_the_retry(monkeypatch, fixture_input, index_dir, arms_config, fake_client_cls, make_factory):
    clock = {"t": 0.0}
    monkeypatch.setattr(gen_module, "_now", lambda: clock["t"])
    bad = GOOD_A.replace(" [1]", "").replace(" [2]", "")

    class Slow(fake_client_cls):
        def generate(self, prompt, **kw):
            clock["t"] += 50.0  # the first call takes 50 seconds
            return super().generate(prompt, **kw)

    client = Slow(bad)
    factory, calls = make_factory(client)
    result = gen_module.generate(fixture_input(A), index_dir=index_dir, client_factory=factory, config_path=arms_config)
    assert result["status"] == "failed" and "時間不足" in result["note"] and "citations" in result["note"]
    assert len(client.prompts) == 1 and result["text"] is None
    assert calls[0][0]["timeout_s"] <= 80.0


def test_each_call_gets_the_remaining_time(monkeypatch, fixture_input, index_dir, arms_config, fake_client_cls, make_factory):
    clock = {"t": 0.0}
    monkeypatch.setattr(gen_module, "_now", lambda: clock["t"])

    class Quick(fake_client_cls):
        def generate(self, prompt, **kw):
            clock["t"] += 10.0
            return super().generate(prompt, **kw)

    client = Quick([GOOD_A.replace(" [1]", "").replace(" [2]", ""), GOOD_A])
    factory, calls = make_factory(client)
    result = gen_module.generate(fixture_input(A), index_dir=index_dir, client_factory=factory, config_path=arms_config)
    assert result["status"] == "done"
    assert [round(c[0]["timeout_s"]) for c in calls] == [80, 70]


def test_no_time_left_means_no_call(monkeypatch, fixture_input, index_dir, arms_config, fake_client_cls, make_factory):
    ticks = iter([0.0] + [79.0] * 50)
    monkeypatch.setattr(gen_module, "_now", lambda: next(ticks))
    client = fake_client_cls(GOOD_A)
    factory, calls = make_factory(client)
    result = gen_module.generate(fixture_input(A), index_dir=index_dir, client_factory=factory, config_path=arms_config)
    assert result["status"] == "failed" and "時間不足" in result["note"]
    assert client.prompts == [] and calls == []


def test_index_is_cached_between_calls(monkeypatch, fixture_input, index_dir, arms_config, fake_client_cls, make_factory):
    built = []
    import cmr.rag.index as rag_index

    real = rag_index.VectorIndex

    def counting(*a, **k):
        built.append(1)
        return real(*a, **k)

    monkeypatch.setattr(rag_index, "VectorIndex", counting)
    gen_module._INDEX_CACHE.clear()
    for _ in range(3):
        factory, _calls = make_factory(fake_client_cls(GOOD_A))
        r = gen_module.generate(fixture_input(A), index_dir=index_dir, client_factory=factory, config_path=arms_config)
        assert r["status"] == "done"
    assert len(built) == 1


def test_thinking_arm_is_refused(tmp_path, fixture_input, index_dir, fake_client_cls, make_factory):
    cfg = tmp_path / "think.yaml"
    cfg.write_text(
        "defaults: {temperature: 0.0}\nproviders: {omlx: {}}\narms:\n"
        "  D-think: {provider: omlx, place: local_omlx, model: m, rag: true, enable_thinking: true}\n",
        encoding="utf-8",
    )
    factory, calls = make_factory(fake_client_cls(GOOD_A))
    result = gen_module.generate(fixture_input(A), index_dir=index_dir, arm="D-think", client_factory=factory, config_path=cfg)
    assert result["status"] == "failed" and "thinking" in result["note"] and calls == []


def test_real_config_refuses_d_think():
    from cmr.rag.run import load_arms_config

    cfg = load_arms_config(None)
    assert gen_module._check_arm("D-think", cfg)[0] is None
    assert gen_module._check_arm("D", cfg)[0] is not None


def test_minor_is_refused(fixture_input):
    data = fixture_input(A)
    data["patient"]["age"] = 17
    with pytest.raises(DeidFailure):
        prepare_input(data)
    data["patient"]["age"] = 18
    prepare_input(data)


@pytest.mark.parametrize(
    "text",
    ["於 112/3/4 檢查", "於 2023.03.04 檢查", "於20230304檢查", "於 3月4日 檢查", "民國一一二年三月四日", "2023年3月4日", "２０２３年３月４日"],
)
def test_more_date_forms_fail(text):
    assert not check_dates(text)["ok"]


@pytest.mark.parametrize("text", ["2023 ESC 指引", "LVEF 60.0%，BSA 1.841 m²", "共 3 段 [1]", "120/80 mmHg"])
def test_dates_no_false_positive(text):
    assert check_dates(text)["ok"]


def test_fabricated_guideline_year_is_flagged():
    titles = ["2023 ESC Guidelines for the management of cardiomyopathies", "2022 AHA/ACC/HFSA Guideline for the Management of Heart Failure"]
    assert not check_citations("依 2019 ESC 指引第 5.2 節建議 [1]。", 2, titles)["ok"]
    assert not check_citations("依 2022 AHA 指引建議 [1]。", 2, titles)["ok"]  # [1] is the 2023 ESC passage
    assert not check_citations("依 SCMR 指引建議 [1]。", 2, titles)["ok"]
    assert check_citations("依 2023 ESC 指引建議 [1]。", 2, titles)["ok"]
    assert check_citations("依 2022 AHA/ACC/HFSA 指引建議 [2]。", 2, titles)["ok"]
    assert check_citations("依指引建議 [1]。", 2, titles)["ok"]


def test_good_texts_still_pass_with_titles(fixture_input):
    titles = ["2023 ESC Guidelines", "2022 AHA/ACC/HFSA Guideline", "SCMR", "SCMR"]
    for name, text in ((A, GOOD_A), (B, GOOD_B), (C, GOOD_C)):
        assert failed_rules(run_checks(text, fixture_input(name), n_citations=4, passages=P4, titles=titles)) == []
